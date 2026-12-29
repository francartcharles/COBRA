!> Contact between SPH particles of different parts (or of different blocks of one part).
!>
!> Within a block, the particles interact through the SPH kernel; between two SPH bodies (two parts, or an SPH part and
!> the particles coming from the erosion of another part), there is no master surface: each particle is a sphere of
!> radius r = (V0 J)^(1/3) / 2 (half spacing). Two particles of different bodies at a distance d < r_i + r_j repel each
!> other:
!>   f_n = k (d_c - d) - c v_n (>= 0), d_c = max(r_i + r_j, 1.5 max(r_i, r_j)), c = 2 xi sqrt(k m_eff)
!>   k = kfac M_eff d_min (M: wave modulus rho c^2 of the materials, d_min: smallest diameter),
!>   independent of the time step (conservative), bounded by 0.25 m_eff / dt^2 (stability)
!> plus a regularised Coulomb friction |f_t| = min(mu f_n, m_eff |v_t| / (2 dt)).
!> Overlaps at the birth of a particle (initial state, particles created by erosion): the radius of the new particle is
!> reduced so that it does not penetrate (no spurious force).
!> Candidate pairs (d < r_i + r_j + margin) searched with a grid, list rebuilt when the relative displacement of both
!> sides (rigid translation removed) exceeds the margin, or when particles appear.
module cobra_pcontact
   use cobra_kinds
   use cobra_model
   use cobra_material, only: mat_wave_modulus
   !$ use omp_lib
   implicit none
   private
   public :: pc_forces, pc_work

   real(dp), allocatable, save :: prs(:), prsn(:)  !< radius scale of each particle (-1: to be set)
   real(dp), allocatable, save :: pmod(:)  !< wave modulus (rho c^2) of the material of each particle

contains

   !> Contact forces between particles added to fa (forces); work added to ework.
   subroutine pc_forces(m, x, dt, fa, ework, nact)
      type(model_t), intent(inout) :: m
      real(dp), intent(in)    :: x(3, *), dt
      real(dp), intent(inout) :: fa(3, *), ework
      integer,  intent(out)   :: nact
      integer :: ip_, nd, k, i, j, nc, b
      logical :: built, rb(m%npc)
      character(len=64) :: envv
      integer :: st
      real(dp), save :: kenv = -1
      real(dp) :: dx(3), d, rr, nrm(3), mi, mj, meff, kk, vr(3), vn, fn, f(3), vt(3), vtn, ft, ew
      nact = 0
      if (m%npc == 0 .or. dt <= 0.0_dp) return
      if (.not. allocated(m%prad)) allocate(m%prad(m%nnode), source=0.0_dp)
      if (.not. allocated(prs)) then
         allocate(prs(m%nnode), source=-1.0_dp)
         allocate(prsn(m%nnode), source=1.0_dp)
         allocate(pmod(m%nnode), source=0.0_dp)
         do b = 1, m%nblock
            if (m%blocks(b)%etype /= ETYPE_SPH) cycle
            pmod(m%blocks(b)%conn(1, :)) = mat_wave_modulus(m%mats(m%blocks(b)%matid))
         end do
      end if
      if (kenv < 0) then
         call get_environment_variable('COBRA_PCK', envv, status=st)
         kenv = 0
         if (st == 0) read(envv, *) kenv
      end if
      if (kenv > 0) m%pcs(:)%kfac = kenv
      call radii(m)
      built = .false.
      do ip_ = 1, m%npc
         rb(ip_) = need_build(m, m%pcs(ip_), x)
         if (rb(ip_)) then
            call build(m, m%pcs(ip_), x)
            built = .true.
         end if
      end do
      if (built) then  ! radii of the new particles set (without overlap)
         do ip_ = 1, m%npc
            if (.not. rb(ip_)) cycle
            associate (pc => m%pcs(ip_))
               do k = 1, size(pc%na)
                  nd = pc%na(k)
                  if (prs(nd) < 0) prs(nd) = prsn(nd)
               end do
               do k = 1, size(pc%nb)
                  nd = pc%nb(k)
                  if (prs(nd) < 0) prs(nd) = prsn(nd)
               end do
            end associate
         end do
         call radii(m)
      end if
      do ip_ = 1, m%npc
         associate (pc => m%pcs(ip_))
            if (pc%np == 0) cycle
            nc = 0; ew = 0
            !$omp parallel do schedule(static) reduction(+:nc) &
            !$omp private(k, i, j, dx, d, rr, nrm, mi, mj, meff, kk, vr, vn, fn, f, vt, vtn, ft)
            do k = 1, pc%np
               i = pc%pi(k); j = pc%pj(k)
               rr = cdist(m%prad(i), m%prad(j))
               dx = x(:, i) - x(:, j)
               d = sqrt(dx(1)**2 + dx(2)**2 + dx(3)**2)
               pc%fp(:, k) = 0
               if (d >= rr .or. d <= 1.0e-12_dp*rr) cycle
               mi = m%mass(i); mj = m%mass(j)
               if (mi <= 0.0_dp .or. mj <= 0.0_dp) cycle
               meff = mi*mj/(mi + mj)
               nrm = dx/d
               ! material stiffness (independent of the step): k = kfac M_eff d_min, M = rho c^2, bounded by the
               ! stability (0.25 m_eff / dt^2)
               kk = min(pc%kfac*2.0_dp*pmod(i)*pmod(j)/max(pmod(i) + pmod(j), tiny(1.0_dp)) &
                        *2.0_dp*min(m%prad(i), m%prad(j)), 0.25_dp*meff/dt**2)
               vr = m%v(:, i) - m%v(:, j)
               vn = vr(1)*nrm(1) + vr(2)*nrm(2) + vr(3)*nrm(3)
               fn = kk*(rr - d) - 2.0_dp*pc%xi*sqrt(kk*meff)*vn
               if (fn <= 0.0_dp) cycle
               f = fn*nrm
               if (pc%mu > 0.0_dp) then
                  vt = vr - vn*nrm
                  vtn = sqrt(vt(1)**2 + vt(2)**2 + vt(3)**2)
                  if (vtn > 0.0_dp) then
                     ft = min(pc%mu*fn, 0.5_dp*meff*vtn/dt)
                     f = f - (ft/vtn)*vt
                  end if
               end if
               !$omp atomic
               fa(1, i) = fa(1, i) + f(1)
               !$omp atomic
               fa(2, i) = fa(2, i) + f(2)
               !$omp atomic
               fa(3, i) = fa(3, i) + f(3)
               !$omp atomic
               fa(1, j) = fa(1, j) - f(1)
               !$omp atomic
               fa(2, j) = fa(2, j) - f(2)
               !$omp atomic
               fa(3, j) = fa(3, j) - f(3)
               if (m%want_fc) then
                  !$omp atomic
                  m%fcon(1, i) = m%fcon(1, i) + f(1)
                  !$omp atomic
                  m%fcon(2, i) = m%fcon(2, i) + f(2)
                  !$omp atomic
                  m%fcon(3, i) = m%fcon(3, i) + f(3)
                  !$omp atomic
                  m%fcon(1, j) = m%fcon(1, j) - f(1)
                  !$omp atomic
                  m%fcon(2, j) = m%fcon(2, j) - f(2)
                  !$omp atomic
                  m%fcon(3, j) = m%fcon(3, j) - f(3)
               end if
               pc%fp(:, k) = f
               nc = nc + 1
            end do
            !$omp end parallel do
            nact = nact + nc
         end associate
      end do
   end subroutine pc_forces

   !> Work of the contact forces between particles over the step: f(t_n) . (v_i - v_j)^{n+1/2} dt (called after the
   !> velocity update, as the external work).
   subroutine pc_work(m, dt, ework)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: dt
      real(dp), intent(inout) :: ework
      integer :: ip_, k, i, j
      real(dp) :: ew
      do ip_ = 1, m%npc
         associate (pc => m%pcs(ip_))
            if (pc%np == 0) cycle
            ew = 0
            !$omp parallel do schedule(static) private(i, j) reduction(+:ew)
            do k = 1, pc%np
               i = pc%pi(k); j = pc%pj(k)
               ew = ew + pc%fp(1, k)*(m%v(1, i) - m%v(1, j)) + pc%fp(2, k)*(m%v(2, i) - m%v(2, j)) &
                  + pc%fp(3, k)*(m%v(3, i) - m%v(3, j))
            end do
            !$omp end parallel do
            ework = ework - dt*ew
         end associate
      end do
   end subroutine pc_work

   !> Current radii of the active SPH particles.
   subroutine radii(m)
      type(model_t), intent(inout) :: m
      integer :: b, e, nd
      real(dp) :: s
      do b = 1, m%nblock
         if (m%blocks(b)%etype /= ETYPE_SPH) cycle
         associate (blk => m%blocks(b))
            !$omp parallel do schedule(static) private(e, nd, s)
            do e = 1, blk%nel
               nd = blk%conn(1, e)
               if (blk%active(e) /= 1) then
                  m%prad(nd) = 0
               else
                  s = prs(nd)
                  if (s < 0.0_dp) s = 1.0_dp
                  m%prad(nd) = 0.5_dp*s*(blk%vol0(e)*blk%sph_j(e))**(1.0_dp/3.0_dp)
               end if
            end do
            !$omp end parallel do
         end associate
      end do
   end subroutine radii

   !> Number of active particles of the blocks bl.
   integer function count_active(m, bl) result(n)
      type(model_t), intent(in) :: m
      integer, intent(in) :: bl(:)
      integer :: k
      n = 0
      do k = 1, size(bl)
         n = n + count(m%blocks(bl(k))%active == 1)
      end do
   end function count_active

   !> List to rebuild: particles appeared, or relative displacement larger than the margin.
   logical function need_build(m, pc, x) result(r)
      type(model_t), intent(in) :: m
      type(pcont_t), intent(in) :: pc
      real(dp), intent(in) :: x(3, *)
      real(dp) :: ma(3), mb(3), da, db
      r = .true.
      if (pc%nact < 0) return
      if (count_active(m, pc%ba) + merge(0, count_active(m, pc%bb), pc%self) /= pc%nact) return
      call drift(m, pc%na, pc%xa, pc%ra, x, ma, da)
      call drift(m, pc%nb, pc%xb, pc%rb, x, mb, db)
      r = da + db + sqrt(sum((ma - mb)**2)) > pc%margin
   end function need_build

   !> Mean displacement of a side since the construction and maximum deviation from this mean displacement (+ growth of
   !> the radii).
   subroutine drift(m, nl, xr, rr, x, mean, dev)
      type(model_t), intent(in) :: m
      integer, intent(in) :: nl(:)
      real(dp), intent(in) :: xr(:, :), rr(:), x(3, *)
      real(dp), intent(out) :: mean(3), dev
      integer :: k, n
      real(dp) :: s1, s2, s3, dd
      n = size(nl)
      mean = 0; dev = 0
      if (n == 0) return
      s1 = 0; s2 = 0; s3 = 0
      !$omp parallel do schedule(static) reduction(+:s1, s2, s3)
      do k = 1, n
         s1 = s1 + x(1, nl(k)) - xr(1, k)
         s2 = s2 + x(2, nl(k)) - xr(2, k)
         s3 = s3 + x(3, nl(k)) - xr(3, k)
      end do
      !$omp end parallel do
      mean = [s1, s2, s3]/n
      !$omp parallel do schedule(static) private(dd) reduction(max:dev)
      do k = 1, n
         dd = sqrt(sum((x(:, nl(k)) - xr(:, k) - mean)**2)) + max(m%prad(nl(k)) - rr(k), 0.0_dp)
         dev = max(dev, dd)
      end do
      !$omp end parallel do
   end subroutine drift

   !> Active particles of the blocks bl (nodes, blocks).
   subroutine gather(m, bl, nl, bk)
      type(model_t), intent(in) :: m
      integer, intent(in) :: bl(:)
      integer, allocatable, intent(out) :: nl(:), bk(:)
      integer :: k, e, n
      n = count_active(m, bl)
      allocate(nl(n), bk(n))
      n = 0
      do k = 1, size(bl)
         associate (blk => m%blocks(bl(k)))
            do e = 1, blk%nel
               if (blk%active(e) /= 1) cycle
               n = n + 1; nl(n) = blk%conn(1, e); bk(n) = bl(k)
            end do
         end associate
      end do
   end subroutine gather

   !> Build the list of candidate pairs of a particle contact (grid search, radii of new particles set).
   subroutine build(m, pc, x)
      type(model_t), intent(inout) :: m
      type(pcont_t), intent(inout) :: pc
      real(dp), intent(in) :: x(3, *)
      integer, allocatable :: bka(:), bkb(:), head(:), nxt(:), cnt(:), off(:)
      real(dp) :: lo(3), hi(3), cs, rmaxb, rq, xi(3), di, ri, rj, dd, gap, alo(3), ahi(3), f
      integer :: nc(3), na, nb, k, j, i, c, ix, iy, iz, ib(3), ie(3), it, kk, ncell, np
      integer(i8) :: ncell8
      pc%nbuild = pc%nbuild + 1
      call gather(m, pc%ba, pc%na, bka)
      if (pc%self) then
         pc%nb = pc%na; bkb = bka
      else
         call gather(m, pc%bb, pc%nb, bkb)
      end if
      na = size(pc%na); nb = size(pc%nb)
      pc%nact = na + merge(0, nb, pc%self)
      if (allocated(pc%xa)) deallocate(pc%xa, pc%xb, pc%ra, pc%rb)
      allocate(pc%xa(3, na), pc%xb(3, nb), pc%ra(na), pc%rb(nb))
      do k = 1, na
         pc%xa(:, k) = x(:, pc%na(k)); pc%ra(k) = m%prad(pc%na(k))
      end do
      do k = 1, nb
         pc%xb(:, k) = x(:, pc%nb(k)); pc%rb(k) = m%prad(pc%nb(k))
      end do
      if (allocated(pc%pi)) deallocate(pc%pi, pc%pj, pc%fp)
      pc%np = 0
      if (na == 0 .or. nb == 0) then
         allocate(pc%pi(0), pc%pj(0), pc%fp(3, 0))
         pc%margin = huge(1.0_dp)
         return
      end if
      pc%skin = 0.3_dp*(sum(pc%ra) + sum(pc%rb))/(na + nb)  ! 30 % of the mean diameter
      rmaxb = maxval(pc%rb)
      lo = minval(pc%xb, dim=2); hi = maxval(pc%xb, dim=2)
      cs = max(2.0_dp*rmaxb + pc%skin, 1.0e-12_dp)
      do it = 1, 60
         nc = max(1, int((hi - lo)/cs) + 1)
         ncell8 = int(nc(1), i8)*nc(2)*nc(3)
         if (ncell8 <= 4_i8*nb + 1000_i8) exit
         cs = cs*1.5_dp
      end do
      ncell = nc(1)*nc(2)*nc(3)
      allocate(head(ncell), source=0)
      allocate(nxt(nb))
      do k = 1, nb
         ib = min(nc - 1, max(0, int((pc%xb(:, k) - lo)/cs)))
         c = 1 + ib(1) + nc(1)*(ib(2) + nc(2)*ib(3))
         nxt(k) = head(c); head(c) = k
      end do
      allocate(cnt(na), off(na + 1))
      do kk = 1, 2  ! 1: counting, 2: filling
         !$omp parallel do schedule(dynamic, 256) private(i, xi, ri, rq, ib, ie, ix, iy, iz, c, j, di, np)
         do i = 1, na
            xi = pc%xa(:, i); ri = pc%ra(i)
            rq = cdist(ri, rmaxb) + pc%skin
            np = 0
            if (any(xi + rq < lo) .or. any(xi - rq > hi)) then
               if (kk == 1) cnt(i) = 0
               cycle
            end if
            ib = min(nc - 1, max(0, int((xi - rq - lo)/cs)))
            ie = min(nc - 1, max(0, int((xi + rq - lo)/cs)))
            do iz = ib(3), ie(3); do iy = ib(2), ie(2); do ix = ib(1), ie(1)
               c = 1 + ix + nc(1)*(iy + nc(2)*iz)
               j = head(c)
               do while (j > 0)
                  if (.not. pc%self .or. bka(i) < bkb(j)) then
                     di = sqrt(sum((pc%xb(:, j) - xi)**2))
                     if (di < cdist(ri, pc%rb(j)) + pc%skin) then
                        np = np + 1
                        if (kk == 2) then
                           pc%pi(off(i) + np - 1) = pc%na(i); pc%pj(off(i) + np - 1) = pc%nb(j)
                        end if
                     end if
                  end if
                  j = nxt(j)
               end do
            end do; end do; end do
            if (kk == 1) cnt(i) = np
         end do
         !$omp end parallel do
         if (kk == 1) then
            off(1) = 1
            do i = 1, na
               off(i + 1) = off(i) + cnt(i)
            end do
            pc%np = off(na + 1) - 1
            allocate(pc%pi(pc%np), pc%pj(pc%np), pc%fp(3, pc%np))
         end if
      end do
      ! new particles (radius not set): radius reduced so as not to be born in penetration
      do k = 1, pc%np
         i = pc%pi(k); j = pc%pj(k)
         if (prs(i) >= 0 .and. prs(j) >= 0) cycle
         ri = m%prad(i); rj = m%prad(j)
         dd = sqrt(sum((x(:, i) - x(:, j))**2))
         if (dd >= cdist(ri, rj)) cycle
         if (prs(i) < 0 .and. prs(j) < 0) then
            f = dd/cdist(ri, rj)
            prsn(i) = min(prsn(i), f); prsn(j) = min(prsn(j), f)
         else if (prs(i) < 0) then
            prsn(i) = min(prsn(i), max(shrink(dd, rj, ri), 0.1_dp))
         else
            prsn(j) = min(prsn(j), max(shrink(dd, ri, rj), 0.1_dp))
         end if
      end do
      ! margin: gap between the boxes of both sides if it is larger than skin
      alo = minval(pc%xa, dim=2) - maxval(pc%ra); ahi = maxval(pc%xa, dim=2) + maxval(pc%ra)
      gap = sqrt(sum(max(0.0_dp, alo - (hi + rmaxb), (lo - rmaxb) - ahi)**2))
      pc%margin = max(pc%skin, gap)
   end subroutine build

   !> Contact distance of two spheres: r_i + r_j, at least 1.5 x the largest radius (a small particle does not pass
   !> between the large particles of a surface: hole of the lattice ~0.71 x spacing).
   pure real(dp) function cdist(ri, rj)
      real(dp), intent(in) :: ri, rj
      cdist = max(ri + rj, 1.5_dp*max(ri, rj))
   end function cdist

   !> Scale s of the radius r (new particle) such that cdist(s r, ro) = d (ro: fixed radius).
   pure real(dp) function shrink(d, ro, r)
      real(dp), intent(in) :: d, ro, r
      real(dp) :: s1, s2
      s1 = (d - ro)/r  ! branch r_i + r_j
      if (cdist(s1*r, ro) <= d*(1.0_dp + 1.0e-12_dp) .and. s1 > 0.0_dp) then
         shrink = s1
      else
         s2 = d/(1.5_dp*r)  ! branch 1.5 x radius of the new particle (if it stays the largest)
         shrink = merge(s2, 0.0_dp, s2*r >= ro)
      end if
      shrink = min(shrink, 1.0_dp)
   end function shrink

end module cobra_pcontact

!> SPH particles (Smoothed Particle Hydrodynamics), solid, Lagrangian.
!>
!> Each particle is a node of the model (mass m = rho0 V0, velocities, boundary conditions, contact as a slave node) and
!> an "element" of an SPH block (stresses, state variables, built-in constitutive law or VUMAT, as the finite elements).
!>
!> Formulation (Libersky-Petschek / Randles-Libersky, cubic spline kernel of support 2h):
!>   - corrected velocity gradient (exact for a linear field):
!>       L_i = [sum_j V_j (v_j - v_i) (x) grad W_ij] . [sum_j V_j (x_j - x_i) (x) grad W_ij]^-1
!>   - strain increment, Hughes-Winget rotation, constitutive law by packets;
!>   - volume from the continuity equation (J <- J exp(tr D dt)), rho = rho0 / J;
!>     smoothing length h = h0 J^(1/3);
!>   - forces (momentum conservation, symmetric form):
!>       m_i a_i = sum_j [V_i V_j (sigma_i + sigma_j) - m_i m_j Pi_ij I] . grad_i W_ij
!>     Pi_ij: Monaghan artificial viscosity (alpha, beta);
!>   - critical time step: 0.5 h / (c + |v|).
!> Failure: a failed particle (material failure, VUMAT deletion, geometric erosion) no longer transmits stress but keeps
!> its mass, its velocity, the artificial viscosity (shock, non-interpenetration) and the contact: the fragments do not
!> disappear.
!> The particles interact within their block (part); between parts: contact.
module cobra_sph
   use cobra_kinds
   use cobra_material
   use cobra_model, only: block_t, control_t
   use cobra_kinematics
   use cobra_vumat
   use cobra_erosion
   !$ use omp_lib
   implicit none
   private
   public :: sph_block, sph_init, sph_swap, sph_fail_start

   real(dp), parameter :: PI = 3.141592653589793_dp
   !> Verlet neighbour lists: radius 2 h (1 + margin), rebuilt when a particle moved (relative to the block) by more
   !> than margin x h / 2 or when its smoothing length grew by more than margin / 2. Margin adapted per block: large if
   !> the rebuilds are frequent (fast fragments), small otherwise (fewer useless pairs); bounds SKIN_MIN, SKIN_MAX.
   real(dp), parameter :: SKIN_MIN = 0.05_dp, SKIN_MAX = 0.3_dp
   !> bound of the volume increment of a particle per step (|ln(J_new / J)|) and of the volume of a failed particle
   !> with a residual behaviour (J <= max(JFAIL_MAX, J_ref))
   real(dp), parameter :: JSTEP_MAX = 0.2_dp, JFAIL_MAX = 4.0_dp
   real(dp), public :: tm_sph(4) = 0  !< times: neighbours, gradients, law, forces

contains

   !> Cubic spline kernel: W(r, h) and dW/dr (support 2h).
   pure subroutine kernel(r, h, w, dw)
      real(dp), intent(in)  :: r, h
      real(dp), intent(out) :: w, dw
      real(dp) :: q, s
      q = r/h
      s = 1.0_dp/(PI*h**3)
      if (q < 1.0_dp) then
         w = s*(1.0_dp - 1.5_dp*q*q + 0.75_dp*q**3)
         dw = s/h*(-3.0_dp*q + 2.25_dp*q*q)
      else if (q < 2.0_dp) then
         w = s*0.25_dp*(2.0_dp - q)**3
         dw = -s/h*0.75_dp*(2.0_dp - q)**2
      else
         w = 0; dw = 0
      end if
   end subroutine kernel

   !> Initialise an SPH block: volumes, smoothing lengths, states and neighbour lists.
   subroutine sph_init(blk)
      type(block_t), intent(inout) :: blk
      integer :: e
      allocate(blk%sph_h(blk%nel), blk%sph_j(blk%nel), blk%sph_f(9, blk%nel), blk%sph_fail(blk%nel))
      allocate(blk%sph_l(9, blk%nel), source=0.0_dp)
      do e = 1, blk%nel
         blk%vol0(e) = blk%sph_v0in(blk%orig(e))
         blk%sph_h(e) = blk%sph_h0in(blk%orig(e))
      end do
      blk%sph_j = 1
      blk%sph_f = 0
      blk%sph_f([1, 5, 9], :) = 1
      blk%sph_fail = 0
   end subroutine sph_init

   !> List of the neighbours (distance < 2 h_ij) by spatial hash table (cells of side 2 h_max).
   subroutine neighbours(blk, n, nt, x, h, on)
      type(block_t), intent(inout) :: blk
      integer,  intent(in) :: n, nt  !< real particles, real + ghost particles (mirror planes)
      real(dp), intent(in) :: x(3, nt), h(nt)  !< positions, smoothing lengths
      logical,  intent(in) :: on(nt)  !< particles present (not in reserve)
      integer :: e, k, j, nb, nh, ic(3), hb(27), nu, l, cnt
      integer, allocatable :: hkey(:), head(:), order(:), ccount(:)
      real(dp) :: cs, hmax, xi(3), r2, hij
      hmax = max(maxval(h, mask=on), tiny(1.0_dp))
      cs = 2.0_dp*hmax*(1.0_dp + blk%sph_skin)
      nh = max(2*nt, 64)
      allocate(hkey(nt), ccount(nh + 2), order(nt), head(nh + 2))
      ccount = 0
      !$omp parallel do private(ic)
      do e = 1, nt
         if (on(e)) then
            ic = floor(x(:, e)/cs)
            hkey(e) = hash(ic, nh)
         else
            hkey(e) = nh  ! extra bucket, never visited
         end if
      end do
      !$omp end parallel do
      do e = 1, nt
         ccount(hkey(e) + 1) = ccount(hkey(e) + 1) + 1
      end do
      head(1) = 1
      do k = 1, nh + 1
         head(k + 1) = head(k) + ccount(k)
      end do
      ccount(1:nh + 1) = head(1:nh + 1)
      do e = 1, nt
         order(ccount(hkey(e) + 1)) = e
         ccount(hkey(e) + 1) = ccount(hkey(e) + 1) + 1
      end do
      if (allocated(blk%sph_np)) then
         if (size(blk%sph_np) /= n + 1) deallocate(blk%sph_np)
      end if
      if (.not. allocated(blk%sph_np)) allocate(blk%sph_np(n + 1))
      ! pass 1: number of neighbours
      ccount(1:nh) = 0
      !$omp parallel do schedule(dynamic, 64) private(ic, hb, nu, l, k, j, xi, r2, hij, cnt)
      do e = 1, n
         cnt = 0
         if (.not. on(e)) then
            ccount(e) = 0; cycle
         end if
         xi = x(:, e)
         ic = floor(xi/cs)
         call cells(ic, nh, hb, nu)
         do l = 1, nu
            do k = head(hb(l) + 1), head(hb(l) + 2) - 1
               j = order(k)
               if (j == e) cycle
               hij = (h(e) + h(j))*(1.0_dp + blk%sph_skin)  ! 2 h_ij + margin
               r2 = sum((x(:, j) - xi)**2)
               if (r2 < hij*hij) cnt = cnt + 1
            end do
         end do
         ccount(e) = cnt
      end do
      !$omp end parallel do
      blk%sph_np(1) = 1
      do e = 1, n
         blk%sph_np(e + 1) = blk%sph_np(e) + ccount(e)
      end do
      nb = blk%sph_np(n + 1) - 1
      if (allocated(blk%sph_nl)) then
         if (size(blk%sph_nl) < nb) deallocate(blk%sph_nl)
      end if
      if (.not. allocated(blk%sph_nl)) allocate(blk%sph_nl(max(nb + nb/4, 1)))
      ! pass 2: filling
      !$omp parallel do schedule(dynamic, 64) private(ic, hb, nu, l, k, j, xi, r2, hij, cnt)
      do e = 1, n
         if (.not. on(e)) cycle
         xi = x(:, e)
         ic = floor(xi/cs)
         call cells(ic, nh, hb, nu)
         cnt = blk%sph_np(e)
         do l = 1, nu
            do k = head(hb(l) + 1), head(hb(l) + 2) - 1
               j = order(k)
               if (j == e) cycle
               hij = (h(e) + h(j))*(1.0_dp + blk%sph_skin)
               r2 = sum((x(:, j) - xi)**2)
               if (r2 < hij*hij) then
                  blk%sph_nl(cnt) = j; cnt = cnt + 1
               end if
            end do
         end do
      end do
      !$omp end parallel do
   contains
      !> Bucket index of the integer cell c in a table of m buckets.
      pure integer function hash(c, m)
         integer, intent(in) :: c(3), m
         integer(i8) :: hh
         hh = ieor(ieor(int(c(1), i8)*73856093_i8, int(c(2), i8)*19349663_i8), int(c(3), i8)*83492791_i8)
         hash = int(modulo(hh, int(m, i8)))
      end function hash

      !> (Distinct) buckets of the 27 neighbouring cells
      pure subroutine cells(c, m, hb, nu)
         integer, intent(in) :: c(3), m
         integer, intent(out) :: hb(27), nu
         integer :: a1, a2, a3, hv, q
         logical :: dup
         nu = 0
         do a1 = -1, 1
            do a2 = -1, 1
               do a3 = -1, 1
                  hv = hash(c + [a1, a2, a3], m)
                  dup = .false.
                  do q = 1, nu
                     if (hb(q) == hv) then
                        dup = .true.; exit
                     end if
                  end do
                  if (.not. dup) then
                     nu = nu + 1; hb(nu) = hv
                  end if
               end do
            end do
         end do
      end subroutine cells
   end subroutine neighbours

   !> Internal forces of an SPH block (stresses, artificial viscosity), constitutive law, critical time step.
   subroutine sph_block(blk, mat, ctrl, x0, u, v, mass, fint, dt, eint, evis, dtmin, nero)
      type(block_t),    intent(inout) :: blk
      type(material_t), intent(in)    :: mat
      type(control_t),  intent(in)    :: ctrl
      real(dp), intent(in)    :: x0(3, *), u(3, *), v(3, *), mass(*)
      real(dp), intent(inout) :: fint(3, *)
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, evis, dtmin
      integer,  intent(inout) :: nero
      real(dp), allocatable :: x(:, :), vp(:, :), vol(:), rh(:), ms(:), ff(:, :), xr(:, :), hx(:), sg(:, :)
      real(dp), allocatable :: bc(:, :)
      integer :: ng, nt, nf
      integer, allocatable :: fl(:), fz(:)
      logical, allocatable :: onl(:)
      integer :: wf(NBLK)
      logical :: resid
      logical :: reb
      real(dp) :: sm(3)
      integer :: n, e, i, j, k, nd, nch, ic, k1, k2, kk
      real(dp) :: xi(3), dxv(3), r, hij, w, dw, gw(3), A(3, 3), G(3, 3), Gi(3, 3), det, vj, dv(3)
      real(dp) :: L(3, 3), R3(3, 3), deps(6, NBLK), sold(6, NBLK), rho(NBLK), trd(NBLK), Fk(3, 3, NBLK)
      real(dp) :: xc(3, NBLK), lch(NBLK), wmod, c, s(6), fi(3), si(6), sj(6), ci, cj, rhoi, rhoj, vij(3)
      real(dp) :: mu, pij, vdx, vi, ew, ev, dtm, vm, Fn(3, 3), t0
      integer :: ej
      n = blk%nel
      if (blk%sph_nlive >= 0) n = blk%sph_nlive  ! reserve (erosion -> SPH): created particles only
      if (n == 0) return
      wmod = mat_wave_modulus(mat)
      allocate(xr(3, n))
      do e = 1, n
         nd = blk%conn(1, e)
         xr(:, e) = x0(:, nd) + u(:, nd)
      end do
      t0 = clk()
      reb = need_rebuild()
      if (reb) call find_ghosts()  ! mirror particles of the symmetry planes
      ng = 0
      if (allocated(blk%sph_gsrc)) ng = size(blk%sph_gsrc)
      nt = n + ng
      allocate(x(3, nt), vp(3, nt), vol(nt), hx(nt), rh(nt), ms(nt), sg(9, nt), ff(3, n), bc(9, nt))
      do e = 1, n
         nd = blk%conn(1, e)
         x(:, e) = xr(:, e)
         vp(:, e) = v(:, nd)
         vol(e) = blk%vol0(e)*blk%sph_j(e)
         hx(e) = blk%sph_h(e)
      end do
      do k = 1, ng  ! ghosts: mirrored position and velocity
         e = blk%sph_gsrc(k)
         x(:, n + k) = x(:, e); vp(:, n + k) = vp(:, e)
         do i = 1, 3
            if (btest(blk%sph_gmask(k), i - 1)) then
               x(i, n + k) = 2.0_dp*blk%sph_pval(i) - x(i, e)
               vp(i, n + k) = -vp(i, e)
            end if
         end do
         vol(n + k) = vol(e); hx(n + k) = hx(e)
      end do
      if (reb) then
         allocate(onl(nt))
         onl(1:n) = blk%sph_fail(1:n) >= 0
         do k = 1, ng
            onl(n + k) = .true.
         end do
         call neighbours(blk, n, nt, x, hx, onl)
         if (.not. allocated(blk%sph_xr)) allocate(blk%sph_xr(3, n), blk%sph_hr(n))
         blk%sph_xr = xr; blk%sph_hr = blk%sph_h
         blk%sph_nbuild = blk%sph_nbuild + 1
         if (blk%sph_nbuild == 1) write(*, '(a,i0,a,f6.1,a)') '  block ', blk%id, ': SPH, ', &
            real(blk%sph_np(n + 1) - 1, dp)/n, ' neighbours per particle (with the Verlet margin)'
         if (allocated(blk%sph_gw)) then
            if (size(blk%sph_gw, 2) < size(blk%sph_nl)) deallocate(blk%sph_gw)
         end if
         if (.not. allocated(blk%sph_gw)) allocate(blk%sph_gw(3, size(blk%sph_nl)))
      end if

      tm_sph(1) = tm_sph(1) + clk() - t0; t0 = clk()
      ! --- 1. corrected velocity gradient (end-of-step configuration) -----------------------
      ! frozen particles (gradient useless): reserve, failed without residual behaviour
      resid = blk%sph_fmode > 0 .and. allocated(blk%sph_jref)
      allocate(fz(n))
      do e = 1, n
         fz(e) = 0
         if (blk%sph_fail(e) < 0 .or. (blk%sph_fail(e) > 0 .and. .not. resid)) fz(e) = 1
      end do
      call grad_pass(n, nt, size(blk%sph_nl), blk%sph_np, blk%sph_nl, x, vp, vol, hx, fz, &
                     blk%sph_gw, blk%sph_l, bc(:, 1:n))

      tm_sph(2) = tm_sph(2) + clk() - t0; t0 = clk()
      ! --- 2. strains, volume, constitutive law (by packets of NBLK) -------------------------
      nch = (n + NBLK - 1)/NBLK
      ew = 0; dtm = huge(1.0_dp)
      !$omp parallel do schedule(dynamic) private(k1, k2, kk, e, L, R3, deps, sold, rho, trd, Fk, xc, lch, &
      !$omp c, ej, vm, Fn, nf, wf) reduction(+:ew, nero) reduction(min:dtm)
      do ic = 0, nch - 1
         k1 = ic*NBLK + 1; k2 = min(k1 + NBLK - 1, n)
         nf = 0
         do kk = 1, k2 - k1 + 1
            e = k1 + kk - 1
            wf(kk) = blk%sph_fail(e)
            if (blk%sph_fail(e) /= 0) nf = nf + 1
            if (fz(e) /= 0) then  ! failed particle: frozen state (volume, h, F)
               deps(:, kk) = 0; trd(kk) = 0; sold(:, kk) = 0
               rho(kk) = mat%rho0/blk%sph_j(e)
               Fk(:, :, kk) = reshape(blk%sph_f(:, e), [3, 3])
               xc(:, kk) = xr(:, e)
               lch(kk) = (blk%vol0(e)*blk%sph_j(e))**(1.0_dp/3.0_dp)
               cycle
            end if
            L = reshape(blk%sph_l(:, e), [3, 3])
            call strain_increment_and_rotation(L, dt, deps(:, kk), R3, trd(kk))
            call rotate_voigt(blk%stress(:, e), R3)
            if (mat_has_network(mat)) call rotate_voigt(blk%statev(SV_NET:SV_NET + 5, e), R3)
            if (mat_is_ortho(mat)) blk%statev(4:12, e) = reshape(matmul(R3, reshape(blk%statev(4:12, e), [3, 3])), [9])
            if (allocated(blk%uax)) blk%uax(1:9, e) = reshape(matmul(R3, reshape(blk%uax(1:9, e), [3, 3])), [9])
            sold(:, kk) = blk%stress(:, e)
            ! volume by continuity, increment bounded to +-20 % per step (guard against a degenerate gradient)
            blk%sph_j(e) = blk%sph_j(e)*exp(min(max(trd(kk)*dt, -JSTEP_MAX), JSTEP_MAX))
            ! failed particle with a residual behaviour (debris): volume bounded to max(JFAIL_MAX, J_ref). An expanded
            ! debris particle carries no stress (p = 0 for J > J_ref) but its volume enters the gradients and forces
            ! of its neighbours: without bound, a particle moving away from a deficient neighbourhood inflates
            ! their divergence, their volume grows in turn and the volume of the cluster diverges exponentially
            ! (density -> 0, wave speed -> infinity, collapse of the time step).
            if (blk%sph_fail(e) > 0) blk%sph_j(e) = min(blk%sph_j(e), max(JFAIL_MAX, blk%sph_jref(e)))
            ! smoothing length: follows the volume, bounded to [0.5; 2] h0 (neighbourhood neither empty nor huge)
            blk%sph_h(e) = blk%sph_h0in(blk%orig(e))*min(max(blk%sph_j(e)**(1.0_dp/3.0_dp), 0.5_dp), 2.0_dp)
            rho(kk) = mat%rho0/blk%sph_j(e)
            Fn = reshape(blk%sph_f(:, e), [3, 3])
            Fn = Fn + dt*matmul(L, Fn)
            blk%sph_f(:, e) = reshape(Fn, [9])
            Fk(:, :, kk) = Fn
            xc(:, kk) = xr(:, e)
            lch(kk) = (blk%vol0(e)*blk%sph_j(e))**(1.0_dp/3.0_dp)
         end do
         if (nf == k2 - k1 + 1) then  ! packet entirely failed: no call to the law
            continue
         else if (mat%usr%on) then  ! failed particles: ignored by the VUMAT
            do kk = 1, k2 - k1 + 1
               if (blk%sph_fail(k1 + kk - 1) /= 0) blk%active(k1 + kk - 1) = 0
            end do
            call vumat_chunk(mat, blk, k1, k2 - k1 + 1, dt, rho(1:k2-k1+1), deps(:, 1:k2-k1+1), Fk(:, :, 1:k2-k1+1), &
                             xc(:, 1:k2-k1+1), lch(1:k2-k1+1))
         else if (mat_needs_F(mat)) then
            call mat_update(mat, k2 - k1 + 1, dt, rho(1:k2-k1+1), deps(:, 1:k2-k1+1), blk%stress(:, k1:k2), &
                            blk%statev(:, k1:k2), Fk(:, :, 1:k2-k1+1), skew=blk%skew)
         else
            call mat_update(mat, k2 - k1 + 1, dt, rho(1:k2-k1+1), deps(:, 1:k2-k1+1), blk%stress(:, k1:k2), &
                            blk%statev(:, k1:k2), skew=blk%skew)
         end if
         do kk = 1, k2 - k1 + 1
            e = k1 + kk - 1
            if (blk%sph_fail(e) < 0) then  ! particle in reserve (finite element not eroded yet)
               blk%active(e) = 0; blk%stress(:, e) = 0; cycle
            end if
            if (blk%sph_fail(e) == 0) then
               if (blk%active(e) == 0) then  ! deletion requested by the VUMAT: failed particle
                  blk%sph_fail(e) = 1; blk%active(e) = 1; nero = nero + 1
               else if (mat_failed(mat, blk%statev(:, e), blk%stress(:, e), blk%skew)) then
                  blk%sph_fail(e) = 1; nero = nero + 1
               end if
            else
               blk%active(e) = 1
            end if
            if (mat%eos%model /= EOS_NONE) then
               c = sqrt(mat_wave_modulus_state(mat, rho(kk), blk%statev(SV_ENER, e))/rho(kk))
               if (allocated(blk%mwv)) then  ! network in parallel: measured tangent (stiffening near locking)
                  blk%mwv(e) = eff_wave_modulus(sold(:, kk), blk%stress(:, e), deps(:, kk), blk%mwv(e), c*c*rho(kk))
                  c = sqrt(blk%mwv(e)/rho(kk))
               end if
            else
               if (allocated(blk%mwv) .and. blk%sph_fail(e) == 0) then  ! VUMAT: effective modulus
                  blk%mwv(e) = eff_wave_modulus(sold(:, kk), blk%stress(:, e), deps(:, kk), blk%mwv(e), wmod)
                  c = sqrt(blk%mwv(e)/rho(kk))
               else if (blk%sph_fail(e) > 0) then  ! debris: wave speed of the solid (density not below rho0)
                  c = sqrt(wmod/max(rho(kk), mat%rho0))
               else
                  c = sqrt(wmod/rho(kk))
               end if
            end if
            vm = norm2(v(:, blk%conn(1, e)))
            blk%edt(e) = 0.5_dp*blk%sph_h(e)/(c + vm)
            if (blk%sph_fail(e) == 0 .and. dt > 0.0_dp) then  ! geometric erosion -> failed particle
               if (erosion_check(blk, e, dt, blk%sph_h(e), c + vm, blk%sph_j(e), blk%stress(:, e)) > 0) then
                  blk%sph_fail(e) = 1; nero = nero + 1
               end if
            else if (dt <= 0.0_dp) then
               ej = erosion_check(blk, e, dt, blk%sph_h(e), c + vm, blk%sph_j(e), blk%stress(:, e))
            end if
            if (blk%sph_fail(e) > 0 .and. resid) then  ! residual behaviour of the failed particles
               if (wf(kk) == 0) then
                  call sph_fail_start(blk, e)  ! failed at this step: continuous pressure
               else
                  call sph_residual(blk, e, sold(:, kk), deps(:, kk))
               end if
            else if (blk%sph_fail(e) /= 0) then
               blk%stress(:, e) = 0
            end if
            blk%lec(1, e) = real(blk%sph_h(e), sp); blk%lec(2, e) = real(c, sp)
            blk%jr(e) = blk%sph_j(e)
            ew = ew + 0.5_dp*blk%vol0(e)*blk%sph_j(e)*(sum((sold(1:3, kk) + blk%stress(1:3, e))*deps(1:3, kk)) &
                 + 2.0_dp*sum((sold(4:6, kk) + blk%stress(4:6, e))*deps(4:6, kk)))
            dtm = min(dtm, blk%edt(e))
         end do
      end do
      !$omp end parallel do
      eint = eint + ew
      dtmin = min(dtmin, dtm)

      tm_sph(3) = tm_sph(3) + clk() - t0; t0 = clk()
      ! --- 3. forces: stresses + artificial viscosity ------------------------------------------
      ! form consistent in energy with the corrected gradient (Bonet-Lok): the power of the internal forces is exactly
      ! sum_i V_i sigma_i : L_i; M_i = sigma_i B_i, B_i = G_i^-T
      do e = 1, n
         rh(e) = mat%rho0/blk%sph_j(e)
         ms(e) = mass(blk%conn(1, e))
         s = blk%stress(:, e)
         Fn = reshape([s(1), s(4), s(6), s(4), s(2), s(5), s(6), s(5), s(3)], [3, 3])
         sg(:, e) = reshape(matmul(Fn, reshape(bc(:, e), [3, 3])), [9])
         vol(e) = blk%vol0(e)*blk%sph_j(e)
         hx(e) = blk%sph_h(e)
      end do
      do k = 1, ng  ! ghosts: mirrored M (M_ab s_a s_b)
         e = blk%sph_gsrc(k)
         rh(n + k) = rh(e); ms(n + k) = ms(e); vol(n + k) = vol(e); hx(n + k) = hx(e)
         sm = 1
         do i = 1, 3
            if (btest(blk%sph_gmask(k), i - 1)) sm(i) = -1
         end do
         do j = 1, 3
            do i = 1, 3
               sg(i + 3*(j - 1), n + k) = sg(i + 3*(j - 1), e)*sm(i)*sm(j)
            end do
         end do
      end do
      ev = 0
      allocate(fl(nt))
      fl(1:n) = blk%sph_fail(1:n)
      do k = 1, ng
         fl(n + k) = blk%sph_fail(blk%sph_gsrc(k))
      end do
      ! residual behaviour: the failed particles carry stresses (compactable continuum), all their pairs must count
      ! (consistency of the power of the forces / sigma : L); without tensile stress, two fragments moving apart
      ! exchange nothing anyway
      if (resid) fl = 0
      call force_pass(n, nt, size(blk%sph_nl), blk%sph_np, blk%sph_nl, x, vp, vol, hx, rh, ms, sg, fl, &
                      blk%sph_gw, sqrt(wmod), blk%sph_alpha, blk%sph_beta, dt, ff, ev)
      do e = 1, n
         nd = blk%conn(1, e)
         fint(:, nd) = fint(:, nd) - ff(:, e)
      end do
      evis = evis + ev
      tm_sph(4) = tm_sph(4) + clk() - t0
   contains
      !> Wall-clock time (s) for the timing statistics.
      real(dp) function clk()
         integer(i8) :: cc, rr
         call system_clock(cc, rr)
         clk = real(cc, dp)/real(rr, dp)
      end function clk
      !> Do the neighbour lists need to be rebuilt (relative displacement or growth of h beyond the margin)?
      logical function need_rebuild()
         integer :: q
         real(dp) :: dmax, drift(3)
         need_rebuild = .not. allocated(blk%sph_xr) .or. .not. allocated(blk%sph_np)
         if (need_rebuild) return
         ! displacement since the last construction, without the rigid translation (only the relative displacements
         ! change the neighbourhoods; with mirror planes: absolute displacement)
         drift = 0
         if (blk%sph_npl == 0) then
            do q = 1, n
               drift = drift + (xr(:, q) - blk%sph_xr(:, q))
            end do
            drift = drift/n
         end if
         dmax = 0
         !$omp parallel do reduction(max:dmax)
         do q = 1, n
            dmax = max(dmax, norm2(xr(:, q) - blk%sph_xr(:, q) - drift)/blk%sph_hr(q), &
                       blk%sph_h(q)/blk%sph_hr(q) - 1.0_dp)
         end do
         !$omp end parallel do
         need_rebuild = dmax > 0.5_dp*blk%sph_skin
         blk%sph_age = blk%sph_age + 1
         if (need_rebuild) then  ! margin adapted to the frequency of the rebuilds
            if (blk%sph_age < 6) blk%sph_skin = min(SKIN_MAX, 1.25_dp*blk%sph_skin)
            if (blk%sph_age > 40) blk%sph_skin = max(SKIN_MIN, 0.8_dp*blk%sph_skin)
            blk%sph_age = 0
         end if
      end function need_rebuild

      !> Ghosts: particles closer than 2 h (1 + SKIN) to one or several planes (all the combinations of planes: faces,
      !> edges and corners of the symmetry regions)
      subroutine find_ghosts()
         integer :: q, msk, a, cnt, pass
         logical :: ok
         real(dp) :: reach
         if (allocated(blk%sph_gsrc)) deallocate(blk%sph_gsrc, blk%sph_gmask)
         if (blk%sph_npl == 0) return
         do pass = 1, 2
            cnt = 0
            do q = 1, n
               if (blk%sph_fail(q) < 0) cycle
               reach = 2.0_dp*blk%sph_h(q)*(1.0_dp + blk%sph_skin)*1.5_dp
               do msk = 1, 7
                  ok = .true.
                  do a = 1, 3
                     if (.not. btest(msk, a - 1)) cycle
                     if (blk%sph_pside(a) == 0) then
                        ok = .false.; exit
                     end if
                     if (abs(xr(a, q) - blk%sph_pval(a)) > reach) then
                        ok = .false.; exit
                     end if
                  end do
                  if (.not. ok) cycle
                  cnt = cnt + 1
                  if (pass == 2) then
                     blk%sph_gsrc(cnt) = q; blk%sph_gmask(cnt) = msk
                  end if
               end do
            end do
            if (pass == 1) allocate(blk%sph_gsrc(cnt), blk%sph_gmask(cnt))
         end do
      end subroutine find_ghosts
   end subroutine sph_block

   !> Corrected velocity gradient of each particle; kernel gradients stored per pair. Particle that has just failed
   !> (residual behaviour): reference volume of the compaction chosen so that the pressure is continuous, J_ref = J (1 +
   !> p / K); deviator kept (granular, capped by the strength) or removed (pressure only); tension (p < 0) cancelled.
   subroutine sph_fail_start(blk, e)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: e
      real(dp) :: p, s(6)
      if (.not. allocated(blk%sph_jref)) return
      p = -(blk%stress(1, e) + blk%stress(2, e) + blk%stress(3, e))/3.0_dp
      blk%sph_jref(e) = blk%sph_j(e)*(1.0_dp + max(p, 0.0_dp)/blk%sph_fpar(1))
      s = blk%stress(:, e)
      s(1:3) = s(1:3) + p
      call residual_stress(blk, max(p, 0.0_dp), s, blk%stress(:, e))
   end subroutine sph_fail_start

   !> Step of a failed particle (residual behaviour): compaction pressure p = K max(J_ref / J - 1, 0), J_ref = largest
   !> volume reached since failure (the opened voids close before any pressure build-up), without tension; granular:
   !> elastic deviator (2 G dev deps) limited by q <= B sigma_HEL (p / P_HEL)^M (<= q_max), without cohesion.
   subroutine sph_residual(blk, e, sold, deps)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: e
      real(dp), intent(in) :: sold(6), deps(6)
      real(dp) :: J, p, s(6), pm, dm
      J = blk%sph_j(e)
      blk%sph_jref(e) = max(blk%sph_jref(e), J)
      p = blk%sph_fpar(1)*max(blk%sph_jref(e)/J - 1.0_dp, 0.0_dp)
      pm = (sold(1) + sold(2) + sold(3))/3.0_dp
      dm = (deps(1) + deps(2) + deps(3))/3.0_dp
      s(1:3) = sold(1:3) - pm + 2.0_dp*blk%sph_fpar(2)*(deps(1:3) - dm)
      s(4:6) = sold(4:6) + 2.0_dp*blk%sph_fpar(2)*deps(4:6)
      call residual_stress(blk, p, s, blk%stress(:, e))
   end subroutine sph_residual

   !> sigma = s' - p I: s' = deviator s capped (granular) or zero (pressure only).
   pure subroutine residual_stress(blk, p, s, sig)
      type(block_t), intent(in) :: blk
      real(dp), intent(in) :: p, s(6)
      real(dp), intent(out) :: sig(6)
      real(dp) :: q, ql, f
      sig = 0
      if (blk%sph_fmode == 2 .and. p > 0.0_dp) then
         q = sqrt(1.5_dp*(s(1)**2 + s(2)**2 + s(3)**2 + 2.0_dp*(s(4)**2 + s(5)**2 + s(6)**2)))
         ql = blk%sph_fpar(3)*blk%sph_fpar(5)*(p/blk%sph_fpar(6))**blk%sph_fpar(4)
         if (blk%sph_fpar(7) > 0.0_dp) ql = min(ql, blk%sph_fpar(7))
         f = 1
         if (q > ql) f = ql/q
         sig = f*s
      end if
      sig(1:3) = sig(1:3) - p
   end subroutine residual_stress

   !> Corrected velocity gradients Lo and correction matrices Bo of the particles; kernel gradients gwo per pair.
   subroutine grad_pass(n, nt, nnb, np, nl, x, vp, vol, h, fail, gwo, Lo, Bo)
      integer,  intent(in)  :: n, nt, nnb, np(n + 1), nl(nnb), fail(n)
      real(dp), intent(in)  :: x(3, nt), vp(3, nt), vol(nt), h(nt)
      real(dp), intent(out) :: gwo(3, nnb), Lo(9, n), Bo(9, n)
      integer  :: e, k, j, i
      real(dp) :: xi(3), d(3), r, hij, q, dw, g(3), A(3, 3), G3(3, 3), Gi(3, 3), det, dv(3), vj, Bm(3, 3), kap, wb
      real(dp), parameter :: KAP_MIN = 3.0_dp, KAP_MAX = 10.0_dp
      !$omp parallel do schedule(dynamic, 64) private(k, j, i, xi, d, r, hij, q, dw, g, A, G3, Gi, det, dv, vj, Bm, kap, wb)
      do e = 1, n
         xi = x(:, e)
         A = 0; G3 = 0
         do k = np(e), np(e + 1) - 1
            j = nl(k)
            d = x(:, j) - xi
            r = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
            hij = 0.5_dp*(h(e) + h(j))
            if (r <= 0.0_dp .or. r >= 2.0_dp*hij) then
               gwo(:, k) = 0; cycle
            end if
            q = r/hij  ! dW/dr of the cubic spline kernel (support 2h)
            if (q < 1.0_dp) then
               dw = (-3.0_dp*q + 2.25_dp*q*q)
            else
               dw = -0.75_dp*(2.0_dp - q)**2
            end if
            dw = dw/(PI*hij*hij*hij*hij)
            g = (-dw/r)*d  ! grad_i W_ij = dW/dr (x_i - x_j)/r
            gwo(:, k) = g
            if (fail(e) /= 0) cycle  ! failed particle: velocity gradient useless
            vj = vol(j)
            dv = (vp(:, j) - vp(:, e))*vj
            d = d*vj
            do i = 1, 3
               A(:, i) = A(:, i) + dv*g(i)
               G3(:, i) = G3(:, i) + d*g(i)
            end do
         end do
         Bo(:, e) = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 1.0_dp]
         if (fail(e) /= 0) then
            Lo(:, e) = 0; cycle
         end if
         call inv3(G3, Gi, det)
         ! correction B = G^-T, blended with the identity (raw form) when the neighbourhood is deficient (fragments,
         ! isolated particles, very different sizes): conditioning kappa = |G| |G^-1| / 3 (1 for a complete
         ! neighbourhood); B = I beyond KAP_MAX. The same matrix is used for the velocity gradient (L = A B^T) and for
         ! the forces: power of the internal forces always equal to the power of the stresses, and bounded B (no huge
         ! forces for an almost singular G).
         wb = 0
         if (det > 1.0e-6_dp) then  ! (G ~ I: det almost zero -> huge G^-1, not used)
            kap = sqrt(sum(G3*G3))*sqrt(sum(Gi*Gi))/3.0_dp
            wb = min(max((KAP_MAX - kap)/(KAP_MAX - KAP_MIN), 0.0_dp), 1.0_dp)
         end if
         Bm = 0
         Bm(1, 1) = 1; Bm(2, 2) = 1; Bm(3, 3) = 1
         if (wb > 0.0_dp) Bm = (1 - wb)*Bm + wb*transpose(Gi)
         Lo(:, e) = reshape(matmul(A, transpose(Bm)), [9])  ! L = sum V_j dv (x) (B grad W)
         Bo(:, e) = reshape(Bm, [9])
      end do
      !$omp end parallel do
   end subroutine grad_pass

   !> Forces of the particles: stresses (symmetric form) and Monaghan artificial viscosity.
   subroutine force_pass(n, nt, nnb, np, nl, x, vp, vol, h, rh, ms, sig, fl, gw, sqm, alpha, beta, dt, f, ev)
      integer,  intent(in)  :: n, nt, nnb, np(n + 1), nl(nnb), fl(nt)
      real(dp), intent(in)  :: x(3, nt), vp(3, nt), vol(nt), h(nt), rh(nt), ms(nt), sig(9, nt), gw(3, nnb)
      real(dp), intent(in)  :: sqm, alpha, beta, dt
      real(dp), intent(out) :: f(3, n)
      real(dp), intent(inout) :: ev
      integer  :: e, k, j
      real(dp) :: fi(3), si(9), s(9), g(3), d(3), vij(3), vdx, r2, hij, mu, pij, ci, cj, vi, evl
      evl = 0
      !$omp parallel do schedule(dynamic, 64) private(k, j, fi, si, s, g, d, vij, vdx, r2, hij, mu, pij, ci, cj, vi) &
      !$omp reduction(+:evl)
      do e = 1, n
         vi = vol(e)
         si = sig(:, e)
         ci = sqm/sqrt(rh(e))
         fi = 0
         do k = np(e), np(e + 1) - 1
            g = gw(:, k)
            if (g(1) == 0.0_dp .and. g(2) == 0.0_dp .and. g(3) == 0.0_dp) cycle
            j = nl(k)
            vij = vp(:, e) - vp(:, j)
            d = x(:, e) - x(:, j)
            vdx = vij(1)*d(1) + vij(2)*d(2) + vij(3)*d(3)
            if (fl(e) /= 0 .and. fl(j) /= 0 .and. vdx >= 0.0_dp) cycle  ! two fragments moving apart
            s = (vi*vol(j))*(si + sig(:, j))
            if (vdx < 0.0_dp .and. dt > 0.0_dp) then  ! artificial viscosity (compression)
               r2 = d(1)*d(1) + d(2)*d(2) + d(3)*d(3)
               hij = 0.5_dp*(h(e) + h(j))
               cj = sqm/sqrt(rh(j))
               mu = hij*vdx/(r2 + 0.01_dp*hij*hij)
               pij = (-alpha*0.5_dp*(ci + cj)*mu + beta*mu*mu)/(0.5_dp*(rh(e) + rh(j)))*ms(e)*ms(j)
               evl = evl + 0.5_dp*pij*(g(1)*vij(1) + g(2)*vij(2) + g(3)*vij(3))*dt  ! dissipated energy
               s(1) = s(1) - pij; s(5) = s(5) - pij; s(9) = s(9) - pij
            end if
            fi(1) = fi(1) + s(1)*g(1) + s(4)*g(2) + s(7)*g(3)  ! (M_i + M_j) . grad W (columns)
            fi(2) = fi(2) + s(2)*g(1) + s(5)*g(2) + s(8)*g(3)
            fi(3) = fi(3) + s(3)*g(1) + s(6)*g(2) + s(9)*g(3)
         end do
         f(:, e) = fi
      end do
      !$omp end parallel do
      ev = ev + evl
   end subroutine force_pass

   !> Swap the particles i and j of a block (all the per-element data), to keep the living particles of a reserve block
   !> first (computation limited to the created particles).
   subroutine sph_swap(blk, i, j)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: i, j
      if (i == j) return
      call sw2i(blk%conn); call sw1i(blk%orig)
      call sw2(blk%stress); call sw2(blk%statev); call sw1(blk%vol0); call sw1i(blk%active)
      if (allocated(blk%edt0)) call sw1(blk%edt0)
      if (allocated(blk%edt)) call sw1(blk%edt)
      if (allocated(blk%jr)) call sw1(blk%jr)
      if (allocated(blk%lec)) call sw2s(blk%lec)
      if (allocated(blk%dt_jc0)) call sw1s(blk%dt_jc0)
      if (allocated(blk%hgr)) call sw1s(blk%hgr)
      if (allocated(blk%hgr6)) call sw2s(blk%hgr6)
      if (allocated(blk%uax)) call sw2(blk%uax)
      if (allocated(blk%hgf)) call sw2(blk%hgf)
      if (allocated(blk%hgo)) call sw1s(blk%hgo)
      if (allocated(blk%kdo)) call sw1s(blk%kdo)
      if (allocated(blk%hgd)) call sw2s(blk%hgd)
      if (allocated(blk%sdv)) call sw2(blk%sdv)
      if (allocated(blk%uen)) call sw2(blk%uen)
      if (allocated(blk%fold)) call sw2(blk%fold)
      if (allocated(blk%uold)) call sw2(blk%uold)
      if (allocated(blk%mwv)) call sw1(blk%mwv)
      if (allocated(blk%sph_jref)) call sw1(blk%sph_jref)
      call sw1(blk%sph_h); call sw1(blk%sph_j); call sw2(blk%sph_f); call sw2(blk%sph_l); call sw1i(blk%sph_fail)
      blk%pos(blk%orig(i)) = i; blk%pos(blk%orig(j)) = j
   contains
      !> Swap the entries i and j of a real(dp) rank-1 array.
      subroutine sw1(a)
         real(dp), intent(inout) :: a(:)
         real(dp) :: t
         t = a(i); a(i) = a(j); a(j) = t
      end subroutine sw1
      !> Swap the entries i and j of a real(sp) rank-1 array.
      subroutine sw1s(a)
         real(sp), intent(inout) :: a(:)
         real(sp) :: t
         t = a(i); a(i) = a(j); a(j) = t
      end subroutine sw1s
      !> Swap the entries i and j of an integer rank-1 array.
      subroutine sw1i(a)
         integer(ip), intent(inout) :: a(:)
         integer(ip) :: t
         t = a(i); a(i) = a(j); a(j) = t
      end subroutine sw1i
      !> Swap the columns i and j of a real(dp) rank-2 array.
      subroutine sw2(a)
         real(dp), intent(inout) :: a(:, :)
         real(dp) :: t(size(a, 1))
         t = a(:, i); a(:, i) = a(:, j); a(:, j) = t
      end subroutine sw2
      !> Swap the columns i and j of a real(sp) rank-2 array.
      subroutine sw2s(a)
         real(sp), intent(inout) :: a(:, :)
         real(sp) :: t(size(a, 1))
         t = a(:, i); a(:, i) = a(:, j); a(:, j) = t
      end subroutine sw2s
      !> Swap the columns i and j of an integer rank-2 array.
      subroutine sw2i(a)
         integer(ip), intent(inout) :: a(:, :)
         integer(ip) :: t(size(a, 1))
         t = a(:, i); a(:, i) = a(:, j); a(:, j) = t
      end subroutine sw2i
   end subroutine sph_swap

end module cobra_sph

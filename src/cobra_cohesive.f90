!> Cohesive interfaces (surface-based cohesive behaviour, keyword *Cohesive Behavior of .inp files): each slave node is
!> attached to a point of a master triangle (initial projection); the separation delta = (x_slave - x_master) - delta0,
!> expressed in the local frame (normal of the master triangle, two tangents), produces a traction t = (1 - D) K delta
!> (uncoupled stiffnesses Knn, Kss, Ktt; no damage in normal compression). Force = t x tributary area of the slave node.
!>  - initiation: MAXS  max(<tn>/tn0, ts/ts0', tt/tt0') = 1  or  QUADS  (<tn>/tn0)^2 + (ts/ts0')^2 + (tt/tt0')^2 = 1
!>    with the shear strengths raised by the normal compression (internal friction, Mohr-Coulomb type):
!>    ts0' = ts0 + mup <-tn>, tt0' = tt0 + mup <-tn>  (mup = 0: usual criteria)
!>    option mupg: shear fracture energy x (ts0'/ts0)^2 (softening slope kept under compression)
!>  - linear evolution: energy (Benzeggagh-Kenane: Gc = GnC + (GsC - GnC) (Gshear/GT)^eta, or mode-independent:
!>    Gc = GnC) or effective displacement at failure deltaf
!>    D = deltaf (deltam - delta0) / (deltam (deltaf - delta0)), irreversible; D = 1: node released (possible contact
!>    afterwards)
!>  - advanced options (optional):
!>    * stiffness from the adjacent elements (kvar): Knn = En / t_i, Kss = Gs / t_i, Ktt = Gt / t_i, t_i assumed
!>      thickness of the interface, En, Gs, Gt the current moduli of the elements on both sides of each spring
!>      (in series), in the frame of the interface: built-in laws from their current elastic state (temperature,
!>      strain rate, material axes), VUMATs from three of their SDVs (cobra_solver: coh_target). The stiffness of a
!>      spring only increases (maximum reached); when it increases, an offset of the separation keeps the traction
!>      continuous (t = K (delta - s)): no energy is created, the energy of the stiffening is dissipated (as the
!>      rate-dependent moduli of the VUMATs); the rise is limited to 5 % per step so that the critical step of the
!>      springs follows. Strength and fracture energy are kept: delta0 and deltaf follow K.
!>    * rate-dependent strengths and energies (ron): rate of separation r = |d delta / dt| filtered (time constant
!>      tau), t0 x [1 + Ct ln(r / r0)], G x [1 + CG ln(r / r0)] for r > r0, r capped at r_cap
module cobra_cohesive
   use cobra_kinds
   implicit none
   private
   public :: coh_t, coh_init, coh_forces, coh_dt, coh_release, coh_frame

   !> Set of cohesive interfaces: slave nodes, master triangles, law parameters and states.
   type :: coh_t
      integer :: ns = 0
      integer(ip), allocatable :: slave(:), mn(:, :)  !< slaves (ns), master triangles (3, ns)
      real(dp), allocatable :: w(:, :), area(:)  !< weights (3, ns), tributary area (ns)
      real(dp), allocatable :: g0(:, :)  !< local initial separation (3, ns)
      real(dp), allocatable :: D(:)  !< damage
      real(dp), allocatable :: dold(:, :), told(:, :)  !< separation and traction of the previous step
      real(dp) :: K(3) = 0, t0(3) = 0, G(3) = 0, eta = 1, dfail = 0
      real(dp) :: mup = 0  !< pressure sensitivity of the shear initiation strengths (ts0 + mup <-tn>)
      logical  :: mupg = .false.  !< mup also raises the shear fracture energy, as the square of the strength ratio
      integer  :: crit = 0  !< 0: no damage, 1: MAXS, 2: QUADS
      integer  :: evol = 1  !< 1: BK energy, 2: mode-independent energy, 3: displacement
      integer  :: nfailed = 0  !< broken springs (D = 1)
      !> "hard" normal compression (usual surface cohesive behaviour, whose compression is handled by a hard normal
      !> contact): compression stiffness raised to the stable penalty 0.5 m_eff / dt^2 (almost no interpenetration)
      !> instead of Knn
      logical  :: hard = .false.
      integer  :: norph = 0, norph_rep = 0  !< springs released on orphan nodes (total, at the last message)
      !> stiffness from the adjacent elements
      logical  :: kvar = .false.
      real(dp) :: tint = 0  !< assumed thickness of the interface (m)
      integer  :: ksdv(3) = 0  !< SDVs of a VUMAT holding En, Gs, Gt (Gt = Gs if 0)
      integer(ip), allocatable :: eref(:, :)  !< (4, ns) block, original element (slave side), block, element (master)
      real(dp), allocatable :: kj(:, :), sof(:, :), ktar(:, :)  !< (3, ns) stiffness, separation offset, target
      real(dp) :: dtk = huge(1.0_dp)  !< critical step of the variable springs (last step)
      !> rate-dependent strengths / energies
      logical  :: ron = .false.
      real(dp) :: rct = 0, rcg = 0, rref = 1, rcap = 0
      real(dp) :: rtau = 0  !< filter time constant (s) of the rates (and of the target stiffness)
      real(dp), allocatable :: rf(:)  !< filtered rate of separation (m/s)
   end type coh_t

contains

   !> Orthonormal frame (normal n, tangents t1, t2) of the triangle x1, x2, x3 (ok = false if degenerate).
   pure subroutine frame(x1, x2, x3, n, t1, t2, ok)
      real(dp), intent(in)  :: x1(3), x2(3), x3(3)
      real(dp), intent(out) :: n(3), t1(3), t2(3)
      logical, intent(out)  :: ok
      real(dp) :: a(3), b(3), l
      a = x2 - x1; b = x3 - x1
      if (model_dim > 0 .and. all(x3 == x2)) then  ! 2D segment (x1, x2, x2): normal (x2 - x1) x e_z, t2 = e_z
         l = norm2(a); ok = l > 0.0_dp
         if (.not. ok) return
         t1 = a/l; n = [t1(2), -t1(1), 0.0_dp]
         t2 = [n(2)*t1(3) - n(3)*t1(2), n(3)*t1(1) - n(1)*t1(3), n(1)*t1(2) - n(2)*t1(1)]
         return
      end if
      n = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
      l = norm2(n); ok = l > 0.0_dp .and. norm2(a) > 0.0_dp
      if (.not. ok) return
      n = n/l; t1 = a/norm2(a)
      t2 = [n(2)*t1(3) - n(3)*t1(2), n(3)*t1(1) - n(1)*t1(3), n(1)*t1(2) - n(2)*t1(1)]
   end subroutine frame

   !> Frame (normal, tangents) of the master triangle of the spring j in the coordinates x.
   subroutine coh_frame(c, j, x, n, t1, t2, ok)
      type(coh_t), intent(in) :: c
      integer, intent(in) :: j
      real(dp), intent(in) :: x(3, *)
      real(dp), intent(out) :: n(3), t1(3), t2(3)
      logical, intent(out) :: ok
      call frame(x(:, c%mn(1, j)), x(:, c%mn(2, j)), x(:, c%mn(3, j)), n, t1, t2, ok)
   end subroutine coh_frame

   !> Local separation dl of the slave node j (current coordinates x) and frame of its master triangle.
   subroutine local_sep(c, j, x, dl, n, t1, t2, ok)
      type(coh_t), intent(in) :: c
      integer, intent(in) :: j
      real(dp), intent(in) :: x(3, *)
      real(dp), intent(out) :: dl(3), n(3), t1(3), t2(3)
      logical, intent(out) :: ok
      real(dp) :: xm(3), d(3)
      integer :: i
      call frame(x(:, c%mn(1, j)), x(:, c%mn(2, j)), x(:, c%mn(3, j)), n, t1, t2, ok)
      if (.not. ok) return
      xm = 0
      do i = 1, 3
         xm = xm + c%w(i, j)*x(:, c%mn(i, j))
      end do
      d = x(:, c%slave(j)) - xm
      dl = [dot_product(d, n), dot_product(d, t1), dot_product(d, t2)]
   end subroutine local_sep

   !> Initial (reference) separations and states.
   subroutine coh_init(c, x0)
      type(coh_t), intent(inout) :: c
      real(dp), intent(in) :: x0(3, *)
      real(dp) :: dl(3), n(3), t1(3), t2(3)
      logical :: ok
      integer :: j
      allocate(c%g0(3, c%ns), c%D(c%ns), c%dold(3, c%ns), c%told(3, c%ns), source=0.0_dp)
      if (c%kvar) allocate(c%kj(3, c%ns), c%sof(3, c%ns), c%ktar(3, c%ns), source=0.0_dp)
      if (c%ron) allocate(c%rf(c%ns), source=0.0_dp)
      do j = 1, c%ns
         call local_sep(c, j, x0, dl, n, t1, t2, ok)
         if (ok) c%g0(:, j) = dl
      end do
   end subroutine coh_init

   !> Critical time step due to the cohesive springs: 2 sqrt(m_eff / k), k = A max(K).
   real(dp) function coh_dt(c, mass) result(dt)
      type(coh_t), intent(in) :: c
      real(dp), intent(in) :: mass(:)
      real(dp) :: ms, mm, k
      integer :: j, i
      dt = huge(1.0_dp)
      do j = 1, c%ns
         ms = mass(c%slave(j)); mm = 0
         do i = 1, 3
            mm = mm + c%w(i, j)*mass(c%mn(i, j))
         end do
         k = c%area(j)*maxval(c%K)
         if (c%kvar) k = c%area(j)*maxval(c%kj(:, j))
         if (k > 0 .and. ms > 0 .and. mm > 0) dt = min(dt, 2.0_dp*sqrt(ms*mm/(ms + mm)/k))
      end do
   end function coh_dt

   !> Springs whose slave node or one of the master triangle nodes is an orphan (all its elements eroded): released
   !> (D = 1, no more force). Such a node has no element left to share the force of the spring: with a strongly
   !> distorted or inverted master triangle, the spring could throw it at any speed. The elastic energy of the spring
   !> stays in the cohesive energy (counted as dissipated). nrel: springs released by this call.
   subroutine coh_release(c, orphan, nrel)
      type(coh_t), intent(inout) :: c
      logical, intent(in) :: orphan(:)
      integer, intent(out) :: nrel
      integer :: j
      nrel = 0
      do j = 1, c%ns
         if (c%D(j) >= 1.0_dp) cycle
         if (orphan(c%slave(j)) .or. orphan(c%mn(1, j)) .or. orphan(c%mn(2, j)) .or. orphan(c%mn(3, j))) then
            c%D(j) = 1.0_dp; c%told(:, j) = 0; nrel = nrel + 1
         end if
      end do
      c%norph = c%norph + nrel
   end subroutine coh_release

   !> Cohesive forces added to f (nodal forces); work of the springs accumulated in ework; nfail: number of broken nodes
   !> (D = 1).
   subroutine coh_forces(c, x, f, ework, nfail, mass, dtn, dts)
      type(coh_t), intent(inout) :: c
      real(dp), intent(in)    :: x(3, *)
      real(dp), intent(in)    :: mass(:), dtn  !< nodal masses, nominal time step (hard compression stiffness)
      real(dp), intent(in)    :: dts  !< time step (rates of separation)
      real(dp), intent(inout) :: f(3, *)
      real(dp), intent(inout) :: ework
      integer,  intent(inout) :: nfail
      real(dp) :: dl(3), n(3), t1(3), t2(3), tr(3), fg(3), te(3), dnp, dsh2, dm, fc, d0, df, keff, gc, msh, Dc
      real(dp) :: tsh, tth, r2, wsh, wtot
      real(dp) :: ms, mm, kc
      real(dp) :: kv(3), t0v(3), gv(3), dfv, dlw(3), rr, ft, fgr, alf, dtmin
      logical :: ok
      integer :: j, i, nf, kk
      real(dp) :: ew
      nf = 0; ew = 0; dtmin = huge(1.0_dp)
      alf = 1.0_dp
      if (c%rtau > 0.0_dp .and. dts > 0.0_dp) alf = dts/(dts + c%rtau)
      !$omp parallel do schedule(static) default(shared) reduction(+:nf, ew) reduction(min:dtmin) &
      !$omp private(j, i, kk, dl, n, t1, t2, tr, fg, te, dnp, dsh2, dm, fc, d0, df, keff, gc, msh, Dc, ok, ms, mm, kc) &
      !$omp private(tsh, tth, r2, wsh, wtot, kv, t0v, gv, dfv, dlw, rr, ft, fgr)
      do j = 1, c%ns
         if (c%D(j) >= 1.0_dp) then
            nf = nf + 1
            cycle
         end if
         call local_sep(c, j, x, dl, n, t1, t2, ok)
         if (.not. ok) cycle
         dl = dl - c%g0(:, j)
         dlw = dl  ! real separation (work of the spring)
         kv = c%K; t0v = c%t0; gv = c%G; dfv = c%dfail
         if (c%kvar) then  ! stiffness from the elements: maximum reached, traction kept continuous
            do i = 1, 3
               if (c%ktar(i, j) > c%kj(i, j)) then
                  ! growth limited to 5 % per step: the critical step (computed with the stiffness of the previous
                  ! step) follows; a sudden rise of the moduli (impact) would make the springs unstable
                  kc = c%ktar(i, j)
                  if (c%kj(i, j) > 0.0_dp) then
                     kc = min(kc, 1.05_dp*c%kj(i, j))
                     c%sof(i, j) = dl(i) - c%kj(i, j)/kc*(dl(i) - c%sof(i, j))
                  end if
                  c%kj(i, j) = kc
               end if
            end do
            kv = c%kj(:, j)
            dl = dl - c%sof(:, j)  ! elastic separation
            ms = mass(c%slave(j)); mm = 0
            do i = 1, 3
               mm = mm + c%w(i, j)*mass(c%mn(i, j))
            end do
            if (ms > 0.0_dp .and. mm > 0.0_dp .and. maxval(kv) > 0.0_dp) &
               dtmin = min(dtmin, 2.0_dp*sqrt(ms*mm/(ms + mm)/(c%area(j)*maxval(kv))))
            if (maxval(kv) <= 0.0_dp) cycle  ! no modulus available yet (element not yet computed)
         end if
         if (c%ron) then  ! rate of separation (filtered), strengths and energies raised
            rr = 0
            if (dts > 0.0_dp) rr = norm2(dlw - c%dold(:, j))/dts
            c%rf(j) = c%rf(j) + alf*(rr - c%rf(j))
            rr = max(c%rf(j), c%rref)
            if (c%rcap > 0.0_dp) rr = min(rr, max(c%rcap, c%rref))
            ft = max(1.0_dp + c%rct*log(rr/c%rref), 1.0e-3_dp)
            fgr = max(1.0_dp + c%rcg*log(rr/c%rref), 1.0e-3_dp)
            t0v = c%t0*ft; gv = c%G*fgr; dfv = c%dfail*fgr/ft
         end if
         te = kv*dl  ! tractions without damage
         if (c%hard .and. dl(1) < 0.0_dp .and. dtn > 0.0_dp) then  ! hard compression (hard contact)
            ms = mass(c%slave(j)); mm = 0
            do i = 1, 3
               mm = mm + c%w(i, j)*mass(c%mn(i, j))
            end do
            if (ms > 0.0_dp .and. mm > 0.0_dp) then
               kc = 0.5_dp*ms*mm/(ms + mm)/(dtn*dtn*c%area(j))  ! per unit area (Pa/m)
               te(1) = max(kv(1), kc)*dl(1)
            end if
         end if
         if (c%crit > 0) then
            dnp = max(dl(1), 0.0_dp)
            ! shear strengths raised by the normal compression (undamaged normal traction te(1) < 0)
            tsh = t0v(2) + c%mup*max(-te(1), 0.0_dp)
            tth = t0v(3) + c%mup*max(-te(1), 0.0_dp)
            if (c%crit == 1) then
               fc = max(max(te(1), 0.0_dp)/t0v(1), abs(te(2))/tsh, abs(te(3))/tth)
            else
               fc = sqrt((max(te(1), 0.0_dp)/t0v(1))**2 + (te(2)/tsh)**2 + (te(3)/tth)**2)
            end if
            if (fc >= 1.0_dp) then  ! damage: linear softening
               dsh2 = dl(2)**2 + dl(3)**2
               dm = sqrt(dnp**2 + dsh2)
               if (dm > 0.0_dp) then
                  d0 = dm/fc
                  keff = (kv(1)*dnp**2 + kv(2)*dl(2)**2 + kv(3)*dl(3)**2)/dm**2
                  wsh = kv(2)*dl(2)**2 + kv(3)*dl(3)**2
                  wtot = max(kv(1)*dnp**2 + wsh, tiny(1.0_dp))
                  msh = wsh/wtot  ! shear fraction of the mode mix
                  ! shear fracture energy raised with the strength (option): G_shear x (ts0'/ts0)^2, which keeps the
                  ! ratio of the failure to the initiation separation (softening not made brittle by the compression)
                  r2 = 1.0_dp
                  if (c%mupg .and. c%mup > 0.0_dp .and. wsh > 0.0_dp) &
                     r2 = (kv(2)*dl(2)**2*(tsh/t0v(2))**2 + kv(3)*dl(3)**2*(tth/t0v(3))**2)/wsh
                  select case (c%evol)
                  case (1)
                     gc = gv(1) + (r2*gv(2) - gv(1))*msh**c%eta
                     df = 2.0_dp*gc/(keff*d0)
                  case (2)  ! single energy: raised on the shear fraction of the mode mix
                     df = 2.0_dp*gv(1)*(1.0_dp + (r2 - 1.0_dp)*msh)/(keff*d0)
                  case default  ! failure separation: x strength ratio (energy x ratio^2)
                     df = dfv*sqrt(1.0_dp + (r2 - 1.0_dp)*msh)
                  end select
                  if (df <= d0) then
                     Dc = 1.0_dp
                  else
                     Dc = df*(dm - d0)/(dm*(df - d0))
                  end if
                  c%D(j) = min(max(c%D(j), Dc), 1.0_dp)
               end if
            end if
         end if
         tr = te
         tr(2:3) = (1.0_dp - c%D(j))*te(2:3)
         if (dl(1) > 0.0_dp) tr(1) = (1.0_dp - c%D(j))*te(1)  ! normal compression: not damaged
         if (c%D(j) >= 1.0_dp) then
            tr = 0; nf = nf + 1
         end if
         ew = ew + 0.5_dp*c%area(j)*dot_product(tr + c%told(:, j), dlw - c%dold(:, j))
         c%dold(:, j) = dlw; c%told(:, j) = tr
         fg = c%area(j)*(tr(1)*n + tr(2)*t1 + tr(3)*t2)
         do kk = 1, 3
            !$omp atomic update
            f(kk, c%slave(j)) = f(kk, c%slave(j)) - fg(kk)
         end do
         do i = 1, 3
            do kk = 1, 3
               !$omp atomic update
               f(kk, c%mn(i, j)) = f(kk, c%mn(i, j)) + c%w(i, j)*fg(kk)
            end do
         end do
      end do
      !$omp end parallel do
      c%nfailed = nf
      if (c%kvar) c%dtk = dtmin
      nfail = nfail + nf
      ework = ework + ew
   end subroutine coh_forces

end module cobra_cohesive

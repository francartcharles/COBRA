!> Phase-field damage (AT1 / AT2 models and Wu's PF-CZM), coupled to the explicit solver through a staggered scheme.
!> Energy splits: total, volumetric / deviatoric (Amor), spectral (Miehe: positive parts of the principal strains, the
!> elastic strain being recovered from the effective stress, K, G).
!> PF-CZM (Wu 2017, J. Mech. Phys. Solids 103): alpha(d) = 2d - d^2, c_alpha = pi,
!>   g(d) = (1-d)^p / ((1-d)^p + a1 d + a1 a2 d^2 + a1 a2 a3 d^3), a1 = 4 E0 Gf / (pi l ft^2)
!>   (linear softening p = 2, a2 = -1/2; exponential p = 2.5, a2 = 2^(5/3) - 3;
!>   Cornelissen p = 2, a2 = 1.3868, a3 = 0.6567), Rankine driving force Y = <sigma_1>^2 / (2 E0),
!>   H = max(H0, max Y), H0 = ft^2 / (2 E0): strength ft and fracture energy Gf are independent of l;
!>   equation g'(d) H + 2Gf/(pi l) (1 - d) - 2 Gf l/pi Lap(d) = 0, nonlinear: solved by Newton (Jacobian
!>   2Gf/(pi l) + g''(d) H, g convex), irreversibility enforced by the projection d >= d_old.
!>
!> Per time step:
!>   1) displacements: explicit scheme; the 'effective' (undamaged) stresses are computed locally by the
!>      constitutive law (built-in or VUMAT); driving energy psi+ (tension) of each element from sigma, K, G:
!>      psi+ = s:s / (4G) + <p>+^2 / (2K) (Amor) or total psi; history H = max(H, psi+) (irreversibility);
!>   2) damage: NODAL, non-local field d, solved IMPLICITLY (parallel preconditioned conjugate gradient,
!>      started from the d of the previous step):
!>        AT2:  (Gc/l + 2H) d - Gc l Lap(d) = 2H
!>        AT1:  2H~ d - 3/4 Gc l Lap(d) = 2 (H~ - psi_c),  H~ = max(H, psi_c),  psi_c = 3 Gc / (16 l)
!>      (reaction terms lumped at the nodes, Laplacian assembled once on the initial geometry, zero flux on
!>      the boundaries, eroded elements removed), then d <- min(max(d, d_old), 1); the element damage is
!>      the average of its nodal values;
!>   3) degradation (local): sigma = g(d) sigma+ + sigma-,  g(d) = (1 - d)^2 (1 - k) + k
!>      (Amor: the compressive pressure is not degraded).
!> The d of step n is applied to the stresses of step n+1 (one explicit step of lag, negligible compared
!> with the time scale of crack growth).
module cobra_phasefield
   use cobra_kinds
   use cobra_model
   use cobra_material, only: mat_wave_modulus
   !$ use omp_lib
   implicit none
   private
   public :: pf_setup, pf_solve, pf_psi, pf_g, pf_gb, pf_drive, pf_degrade, pf_dump, pf_assemble, eig3, &
             pf_assemble_update, edof

   !> Conjugate-gradient work vectors (allocated once).
   real(dp), allocatable, save :: r(:), f(:), x(:), res(:), z(:), p(:), q(:), dg(:), dold(:)
   integer,  allocatable, save :: actv(:)  !< Variational solve: 0 free, -1 at the lower bound d_n, +1 at the upper bound 1.

contains

   !> AT degradation function g(d) = (1-d)^2 (1-k) + k, with residual stiffness k.
   pure real(dp) function pf_g(d, k)
      real(dp), intent(in) :: d, k
      pf_g = (1.0_dp - d)**2*(1.0_dp - k) + k
   end function pf_g

   !> Degradation function of a block (AT: (1-d)^2; PF-CZM: rational function), with residual stiffness k.
   pure real(dp) function pf_gb(blk, d, e)
      type(block_t), intent(in) :: blk
      real(dp), intent(in) :: d
      integer, intent(in), optional :: e
      real(dp) :: g, g1, g2
      if (blk%pf_model == 3) then
         call czm_g(blk, d, g, g1, g2, e)
         pf_gb = g*(1.0_dp - blk%pf_k) + blk%pf_k
      else
         pf_gb = pf_g(d, blk%pf_k)
      end if
   end function pf_gb

   !> PF-CZM: g, g', g'' (without the residual stiffness).
   pure subroutine czm_g(blk, d, g, g1, g2, e)
      type(block_t), intent(in) :: blk
      real(dp), intent(in) :: d
      real(dp), intent(out) :: g, g1, g2
      integer, intent(in), optional :: e
      real(dp) :: dd, u, pp, a, a1_, a2_, q, q1, q2, den, nu_, nu1, a1e
      dd = min(max(d, 0.0_dp), 1.0_dp)
      u = 1.0_dp - dd; pp = blk%pf_p
      a = u**pp
      a1_ = -pp*u**(pp - 1.0_dp)
      a2_ = 0
      if (u > 0.0_dp) a2_ = pp*(pp - 1.0_dp)*u**(pp - 2.0_dp)
      a1e = blk%pf_a1  ! a1 = 4 E0 Gf / (pi l ft^2): element strength (Weibull)
      if (present(e) .and. allocated(blk%pf_fte)) a1e = blk%pf_a1*(blk%pf_ft/blk%pf_fte(e))**2
      q = a1e*dd*(1.0_dp + blk%pf_a2*dd + blk%pf_a2*blk%pf_a3*dd*dd)
      q1 = a1e*(1.0_dp + 2.0_dp*blk%pf_a2*dd + 3.0_dp*blk%pf_a2*blk%pf_a3*dd*dd)
      q2 = a1e*(2.0_dp*blk%pf_a2 + 6.0_dp*blk%pf_a2*blk%pf_a3*dd)
      den = a + q
      if (den <= 0.0_dp) then
         g = 0; g1 = 0; g2 = 0; return
      end if
      g = a/den
      nu_ = a1_*q - a*q1  ! g' = (A' Q - A Q') / D^2
      nu1 = a2_*q - a*q2  ! (A' Q - A Q')' = A'' Q - A Q''
      g1 = nu_/den**2
      g2 = (nu1*den - 2.0_dp*nu_*(a1_ + q1))/den**3
   end subroutine czm_g

   !> Eigenvalues and eigenvectors of a symmetric 3x3 matrix (cyclic Jacobi); eigenvectors are the columns of v.
   pure subroutine eig3(a0, w, v)
      real(dp), intent(in)  :: a0(3, 3)
      real(dp), intent(out) :: w(3), v(3, 3)
      real(dp) :: a(3, 3), th, t, c, sn, tau, apq, off, sc
      integer :: sweep, p_, q_, k
      a = a0
      v = 0; v(1, 1) = 1; v(2, 2) = 1; v(3, 3) = 1
      sc = max(maxval(abs(a)), tiny(1.0_dp))
      do sweep = 1, 30
         off = abs(a(1, 2)) + abs(a(1, 3)) + abs(a(2, 3))
         if (off <= 1.0e-15_dp*sc) exit
         do p_ = 1, 2
            do q_ = p_ + 1, 3
               apq = a(p_, q_)
               if (abs(apq) <= 1.0e-300_dp) cycle
               th = (a(q_, q_) - a(p_, p_))/(2.0_dp*apq)
               t = sign(1.0_dp, th)/(abs(th) + sqrt(th*th + 1.0_dp))
               c = 1.0_dp/sqrt(t*t + 1.0_dp); sn = t*c; tau = sn/(1.0_dp + c)
               a(p_, p_) = a(p_, p_) - t*apq; a(q_, q_) = a(q_, q_) + t*apq
               a(p_, q_) = 0; a(q_, p_) = 0
               do k = 1, 3
                  if (k == p_ .or. k == q_) cycle
                  th = a(k, p_); c = a(k, q_)
                  a(k, p_) = th - sn*(c + tau*th); a(p_, k) = a(k, p_)
                  a(k, q_) = c + sn*(th - tau*c); a(q_, k) = a(k, q_)
               end do
               do k = 1, 3
                  th = v(k, p_); c = v(k, q_)
                  v(k, p_) = th - sn*(c + tau*th)
                  v(k, q_) = c + sn*(th - tau*c)
               end do
            end do
         end do
      end do
      w = [a(1, 1), a(2, 2), a(3, 3)]
   end subroutine eig3

   !> Spectral split (Miehe): principal elastic strains e_i = (s_i - sm)/(2G) + sm/(3K),
   !> psi+ = lambda/2 <tr e>+^2 + G sum <e_i>+^2, tensile stress s+ = lambda <tr e>+ I + 2G sum <e_i>+ n_i n_i.
   pure subroutine spectral(s, bk, gm, psp, sp_)
      real(dp), intent(in)  :: s(6), bk, gm
      real(dp), intent(out) :: psp, sp_(6)
      real(dp) :: a(3, 3), w(3), v(3, 3), sm, ep(3), tr, lam, c
      integer :: i
      a(1, 1) = s(1); a(2, 2) = s(2); a(3, 3) = s(3)
      a(1, 2) = s(4); a(2, 1) = s(4); a(2, 3) = s(5); a(3, 2) = s(5); a(1, 3) = s(6); a(3, 1) = s(6)
      call eig3(a, w, v)
      sm = (w(1) + w(2) + w(3))/3.0_dp
      ep = (w - sm)/(2.0_dp*gm) + sm/(3.0_dp*bk)
      tr = ep(1) + ep(2) + ep(3)
      lam = bk - 2.0_dp*gm/3.0_dp
      psp = 0.5_dp*lam*max(tr, 0.0_dp)**2 + gm*sum(max(ep, 0.0_dp)**2)
      sp_ = 0
      sp_(1:3) = lam*max(tr, 0.0_dp)
      do i = 1, 3
         c = 2.0_dp*gm*max(ep(i), 0.0_dp)
         if (c == 0.0_dp) cycle
         sp_(1) = sp_(1) + c*v(1, i)*v(1, i); sp_(2) = sp_(2) + c*v(2, i)*v(2, i)
         sp_(3) = sp_(3) + c*v(3, i)*v(3, i); sp_(4) = sp_(4) + c*v(1, i)*v(2, i)
         sp_(5) = sp_(5) + c*v(2, i)*v(3, i); sp_(6) = sp_(6) + c*v(1, i)*v(3, i)
      end do
   end subroutine spectral

   !> Driving energy (J/m^3) computed from the effective stress (Voigt order 11 22 33 12 23 31).
   pure real(dp) function pf_psi(s, bk, gm, split, gs)
      real(dp), intent(in) :: s(6), bk, gm
      integer,  intent(in) :: split
      real(dp), intent(in), optional :: gs
      real(dp) :: p, dv(3), ss, sp_(6), tr, g_
      if (split == 2) then
         call spectral(s, bk, gm, pf_psi, sp_)
         return
      end if
      p = (s(1) + s(2) + s(3))/3.0_dp
      dv = s(1:3) - p
      ss = dv(1)**2 + dv(2)**2 + dv(3)**2 + 2.0_dp*(s(4)**2 + s(5)**2 + s(6)**2)
      pf_psi = ss/(4.0_dp*gm)
      if (split == 3) then  ! star-convex: mu |dev e|^2 + K/2 (<tr e>+^2 - g* <tr e>-^2)
         g_ = 0; if (present(gs)) g_ = gs
         tr = p/bk
         pf_psi = pf_psi + 0.5_dp*bk*(max(tr, 0.0_dp)**2 - g_*min(tr, 0.0_dp)**2)
         return
      end if
      if (split == 0 .or. p > 0.0_dp) pf_psi = pf_psi + p*p/(2.0_dp*bk)
   end function pf_psi

   !> Driving force of a block: Rankine <s1>^2 / (2 E0) (PF-CZM) or positive energy of the chosen split.
   pure real(dp) function pf_drive(blk, s)
      type(block_t), intent(in) :: blk
      real(dp), intent(in) :: s(6)
      real(dp) :: a(3, 3), w(3), v(3, 3)
      if (blk%pf_model == 3 .and. blk%pf_rank) then
         a(1, 1) = s(1); a(2, 2) = s(2); a(3, 3) = s(3)
         a(1, 2) = s(4); a(2, 1) = s(4); a(2, 3) = s(5); a(3, 2) = s(5); a(1, 3) = s(6); a(3, 1) = s(6)
         call eig3(a, w, v)
         pf_drive = max(maxval(w), 0.0_dp)**2/(2.0_dp*blk%pf_e0)
      else
         pf_drive = pf_psi(s, blk%pf_bk, blk%pf_gm, blk%pf_split, blk%pf_gst)
      end if
   end function pf_drive

   !> Degraded stress sigma = g sigma+ + sigma- (split 0: everything degraded; 1: compressive pressure kept intact; 2:
   !> only the spectral tensile part degraded; 3: star-convex (Vicentini et al.), sigma+ = dev s + K (<tr e>+ - g* <tr
   !> e>-) I, sigma- = (1 + g*) K <tr e>- I).
   pure function pf_degrade(s, g, split, bk, gm, gs) result(sd)
      real(dp), intent(in) :: s(6), g
      integer,  intent(in) :: split
      real(dp), intent(in) :: bk, gm
      real(dp), intent(in), optional :: gs
      real(dp) :: sd(6), p, psp, sp_(6), g_, pc
      if (split == 0) then
         sd = g*s
      else if (split == 2) then
         call spectral(s, bk, gm, psp, sp_)
         sd = s - (1.0_dp - g)*sp_
      else if (split == 3) then
         g_ = 0; if (present(gs)) g_ = gs
         p = (s(1) + s(2) + s(3))/3.0_dp
         sd = g*s
         sd(1:3) = sd(1:3) - g*p  ! degraded deviatoric part
         if (p >= 0.0_dp) then
            pc = g*p
         else
            pc = -g*g_*p + (1.0_dp + g_)*p  ! K tr e = p
         end if
         sd(1:3) = sd(1:3) + pc
      else
         p = (s(1) + s(2) + s(3))/3.0_dp
         sd = g*s
         if (p < 0.0_dp) sd(1:3) = sd(1:3) + (1.0_dp - g)*p  ! compression: pressure left intact
      end if
   end function pf_degrade

   !> Laplacian coefficient: AT2 Gc l, AT1 3/4 Gc l, PF-CZM 2 Gf l / pi.
   pure real(dp) function lap_coef(blk)
      type(block_t), intent(in) :: blk
      select case (blk%pf_model)
      case (1); lap_coef = 0.75_dp*blk%pf_gc*blk%pf_l
      case (3); lap_coef = 2.0_dp*blk%pf_gc*blk%pf_l/acos(-1.0_dp)
      case default; lap_coef = blk%pf_gc*blk%pf_l
      end select
   end function lap_coef

   !> Unknowns, CSR structure and Laplacian (initial geometry).
   subroutine pf_setup(m)
      type(model_t), intent(inout) :: m
      integer :: ib, e, a, i, nd
      real(dp) :: a1c
      m%pf_nb = count(m%blocks(:)%pf_on)
      if (m%pf_nb == 0) return
      allocate(m%pf_d(m%nnode), source=0.0_dp)
      allocate(m%pf_dof(m%nnode), source=0)
      m%pf_n = 0
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            call pf_moduli(m, blk)
            allocate(blk%pf_h(blk%nel), blk%pf_de(blk%nel), source=0.0_dp)
            allocate(blk%pf_gp(blk%nel), source=1.0_dp)
            if (blk%pf_udeg) allocate(blk%pf_dp(blk%nel), blk%pf_sd(6, blk%nel), source=0.0_dp)
            allocate(blk%pf_was(blk%nel), source=1)
            if (blk%rm_child) then  ! remeshing reserve: all its nodes are unknowns
               do nd = blk%rm_n0, blk%rm_n1
                  if (m%pf_dof(nd) == 0) then
                     m%pf_n = m%pf_n + 1; m%pf_dof(nd) = m%pf_n
                  end if
               end do
               cycle
            end if
            do e = 1, blk%nel
               do a = 1, blk%nnpe
                  nd = blk%conn(a, e)
                  if (m%pf_dof(nd) == 0) then
                     m%pf_n = m%pf_n + 1; m%pf_dof(nd) = m%pf_n
                  end if
               end do
            end do
         end associate
      end do
      allocate(m%pf_node(m%pf_n))
      do i = 1, m%nnode
         if (m%pf_dof(i) > 0) m%pf_node(m%pf_dof(i)) = i
      end do
      m%pf_skip = all(m%blocks(:)%rm_crit == 1 .or. .not. m%blocks(:)%pf_on)
      if (m%pf_skip) then  ! stress-based insertion: d is not solved (stays zero)
         write(*, '(a,i0,a)') '  phase-field: ', m%pf_nb, ' block(s) with stress-based crack insertion '// &
            '(cohesive lips): damage field d not solved'
      else
         call pf_assemble(m)
         write(*, '(a,i0,a,i0,a,i0,a)') '  phase-field damage: ', m%pf_nb, ' block(s), ', m%pf_n, ' nodal unknowns, ', &
            m%pf_rp(m%pf_n + 1) - 1, ' matrix entries (implicit, conjugate gradient)'
      end if
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on .or. blk%rm_child) cycle
            write(*, '(a,i0,a,a,a,es10.3,a,es10.3,a,a,a,es9.2,a,f5.2)') '    block ', ib, ': ', &
               trim(merge('AT1   ', merge('AT2   ', 'PF-CZM', blk%pf_model == 2), blk%pf_model == 1)), &
               '  Gc =', blk%pf_gc, ' J/m2  l =', blk%pf_l, ' m  split ', &
               trim(merge('star-convex', merge('none       ', merge('Amor       ', 'spectral   ', blk%pf_split == 1), &
               blk%pf_split == 0), blk%pf_split == 3)), &
               '  k =', blk%pf_k, '  erosion d >=', merge(0.0_dp, blk%pf_dero, blk%rm_to > 0)
            write(*, '(a,a)') '      irreversibility: ', &
               trim(merge('variational (current energy, d_n <= d <= 1, active set)', &
                          'history variable H = max psi+ (Miehe)                  ', blk%pf_var))
            if (blk%pf_split == 3) write(*, '(a,f8.3)') '      star-convex gamma* = ', blk%pf_gst
            if (blk%pf_model == 3) then
               a1c = blk%pf_p + blk%pf_a2 + 0.5_dp  ! critical a1 (stability of d = 0 at H = h0)
               write(*, '(a,es10.3,a,a,a,es10.3,a,f9.2,a,a)') '      PF-CZM: ft =', blk%pf_ft, ' Pa, softening ', &
                  trim(merge('linear     ', merge('exponential', 'Cornelissen', blk%pf_soft == 2), blk%pf_soft == 1)), &
                  ', E0 =', blk%pf_e0, ' Pa, a1 =', blk%pf_a1, ', driving force ', &
                  trim(merge('Rankine <s1>^2/(2E0)', 'energy split        ', blk%pf_rank))
               if (allocated(blk%pf_fte)) then
                  write(*, '(a,es10.3,a,es10.3,a,es10.3,a,f9.2)') '      Weibull strengths (Pa): min ', &
                     minval(blk%pf_fte), ', mean ', sum(blk%pf_fte)/max(size(blk%pf_fte), 1), ', max ', &
                     maxval(blk%pf_fte), ' ; a1 min ', blk%pf_a1*(blk%pf_ft/maxval(blk%pf_fte))**2
                  if (blk%pf_a1*(blk%pf_ft/maxval(blk%pf_fte))**2 < a1c .and. blk%rm_crit /= 1) &
                     write(*, '(a,i0,a,f5.2,a)') 'WARNING: phase-field CZM, block ', ib, &
                     ': a1 < ', a1c, ' for the strongest elements (reduce l)'
               end if
               if (blk%rm_crit == 1) then  ! stress-based insertion: averaging radius l
                  write(*, '(a,es10.3,a,es10.3,a)') '      stress-based insertion: averaging radius l =', blk%pf_l, &
                     ' m ; theory of critical distances (LEFM-consistent): E0 Gf/(pi ft^2) =', &
                     blk%pf_e0*blk%pf_gc/(acos(-1.0_dp)*blk%pf_ft**2), ' m'
                  if (blk%pf_l > 3.0_dp*blk%pf_e0*blk%pf_gc/(acos(-1.0_dp)*blk%pf_ft**2)) write(*, '(a,i0,a)') &
                     'WARNING: stress-based insertion, block ', ib, ': averaging radius l much larger than '// &
                     'E0 Gf/(pi ft^2): the averaged stress smooths the crack-tip peak (late initiation, '// &
                     'overestimated toughness); l below half the element size gives the local element criterion'
               end if
               ! d = 0 is stable under H = h0 only if a1 > p + a2 + 1/2 (linear 2, exponential 3.17, Cornelissen 3.89);
               ! otherwise d grows over the whole part as soon as it is non-zero (l too large)
               if (blk%pf_a1 < a1c .and. blk%rm_crit /= 1) write(*, '(a,i0,a,f5.2,a,es10.3,a)') &
                  'WARNING: phase-field CZM, block ', ib, ': l too large compared to the material length '// &
                  'E0 Gf/ft^2 (a1 < ', a1c, '): unstable, d grows everywhere; reduce l (l < ', &
                  4.0_dp*blk%pf_e0*blk%pf_gc/(acos(-1.0_dp)*a1c*blk%pf_ft**2), &
                  ' m) or use the stress-based crack insertion with cohesive lips (local remeshing)'
            end if
         end associate
      end do
   end subroutine pf_setup

   !> Unknown d of node a of element e: the 'healed material' copy for a healed element (restored stiffness) at a node
   !> on the healed / unhealed boundary, otherwise the node's own unknown.
   pure integer function edof(m, blk, e, a)
      type(model_t), intent(in) :: m
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e, a
      integer :: nd
      nd = blk%conn(a, e)
      edof = m%pf_dof(nd)
      if (.not. allocated(m%pf_hdof)) return
      if (.not. allocated(blk%pf_lk)) return
      if (blk%pf_lk(e) /= 0 .and. m%pf_hdof(nd) > 0) edof = m%pf_hdof(nd)
   end function edof

   !> Laplacian (CSR) assembled on the active elements of the phase-field blocks (initial configuration); rebuilt after
   !> a local remeshing (new elements, duplicated nodes). pf_was = active state that was assembled.
   subroutine pf_assemble(m)
      type(model_t), intent(inout) :: m
      integer :: ib, e
      real(dp) :: ke(8, 8), coef
      call pf_pattern(m)
      ! Laplacian assembly (serial per block / colour: no write conflict within one colour)
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            coef = lap_coef(blk)
            do e = 1, blk%nel
               if (blk%active(e) == 0) cycle
               call elem_lap(m, blk, e, ke)
               call add_elem(m, blk, e, coef, ke)
            end do
         end associate
      end do
      call diag(m)
   end subroutine pf_assemble

   !> Incremental Laplacian update after a local remeshing: contributions of modified or replaced elements are removed
   !> (old unknowns rd, count rn), the new structure is built, values are carried over, then contributions of created or
   !> modified elements are added (current unknowns). Without a matrix: full assembly.
   subroutine pf_assemble_update(m, nrm, rb, re, rd, rn, nad, ab, ae)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: nrm, nad, rb(:), re(:), rd(:, :), rn(:), ab(:), ae(:)
      integer, allocatable :: rp0(:), ci0(:), pi(:), pj(:), cr(:), cs(:), fl(:)
      real(sp), allocatable :: kv0(:)
      real(dp) :: ke(8, 8), coef
      integer :: k, n0, nn, i, j, a, c, np, q, q1, u, u1, nc, t, tmp, dd(8)
      if (.not. allocated(m%pf_kv)) then
         call pf_assemble(m); return
      end if
      do k = 1, nrm  ! removal (previous structure and unknowns)
         associate (blk => m%blocks(rb(k)))
            coef = lap_coef(blk)
            call elem_lap(m, blk, re(k), ke)
            call add_dofs(m, rd(1:rn(k), k), rn(k), -coef, ke)
            blk%pf_was(re(k)) = blk%active(re(k))
         end associate
      end do
      ! structure: rows unchanged outside the added elements (removed couplings remain, with zero value); columns of the
      ! added elements and diagonals of the new unknowns are merged in
      n0 = size(m%pf_rp) - 1; nn = m%pf_n
      allocate(pi(64*nad + nn - n0 + 1), pj(64*nad + nn - n0 + 1))
      np = 0
      do k = 1, nad
         associate (blk => m%blocks(ab(k)))
            if (blk%active(ae(k)) == 0) cycle
            do a = 1, blk%nnpe
               dd(a) = edof(m, blk, ae(k), a)
            end do
            do a = 1, blk%nnpe
               do c = 1, blk%nnpe
                  np = np + 1; pi(np) = dd(a); pj(np) = dd(c)
               end do
            end do
         end associate
      end do
      do i = n0 + 1, nn
         np = np + 1; pi(np) = i; pj(np) = i
      end do
      allocate(cr(nn + 1), source=0)  ! group by row (counting), sort, remove duplicates
      do k = 1, np
         cr(pi(k) + 1) = cr(pi(k) + 1) + 1
      end do
      cr(1) = 1
      do i = 1, nn
         cr(i + 1) = cr(i + 1) + cr(i)
      end do
      allocate(cs(max(np, 1)), fl(nn), source=0)
      do k = 1, np
         i = pi(k); cs(cr(i) + fl(i)) = pj(k); fl(i) = fl(i) + 1
      end do
      do i = 1, nn
         if (fl(i) == 0) cycle
         q = cr(i)
         do t = q + 1, q + fl(i) - 1
            tmp = cs(t); j = t - 1
            do while (j >= q)
               if (cs(j) <= tmp) exit
               cs(j + 1) = cs(j); j = j - 1
            end do
            cs(j + 1) = tmp
         end do
         nc = 1  ! remove duplicates
         do t = q + 1, q + fl(i) - 1
            if (cs(t) /= cs(q + nc - 1)) then
               nc = nc + 1; cs(q + nc - 1) = cs(t)
            end if
         end do
         fl(i) = nc
      end do
      call move_alloc(m%pf_rp, rp0); call move_alloc(m%pf_ci, ci0); call move_alloc(m%pf_kv, kv0)
      allocate(m%pf_rp(nn + 1))
      m%pf_rp(1) = 1
      do i = 1, nn  ! lengths of the merged rows
         nc = 0
         if (i <= n0) nc = rp0(i + 1) - rp0(i)
         if (fl(i) > 0) then
            nc = 0
            q = 1; q1 = 0
            if (i <= n0) then
               q = rp0(i); q1 = rp0(i + 1) - 1
            end if
            u = cr(i); u1 = cr(i) + fl(i) - 1
            do while (q <= q1 .or. u <= u1)
               nc = nc + 1
               if (q > q1) then
                  u = u + 1
               else if (u > u1) then
                  q = q + 1
               else if (ci0(q) < cs(u)) then
                  q = q + 1
               else if (ci0(q) > cs(u)) then
                  u = u + 1
               else
                  q = q + 1; u = u + 1
               end if
            end do
         end if
         m%pf_rp(i + 1) = m%pf_rp(i) + nc
      end do
      allocate(m%pf_ci(m%pf_rp(nn + 1) - 1), m%pf_kv(m%pf_rp(nn + 1) - 1))
      !$omp parallel do schedule(dynamic, 4096) private(nc, q, q1, u, u1)
      do i = 1, nn  ! copy / merge (values carried over)
         q = 1; q1 = 0
         if (i <= n0) then
            q = rp0(i); q1 = rp0(i + 1) - 1
         end if
         if (fl(i) == 0) then
            m%pf_ci(m%pf_rp(i):m%pf_rp(i + 1) - 1) = ci0(q:q1)
            m%pf_kv(m%pf_rp(i):m%pf_rp(i + 1) - 1) = kv0(q:q1)
            cycle
         end if
         u = cr(i); u1 = cr(i) + fl(i) - 1
         nc = m%pf_rp(i)
         do while (q <= q1 .or. u <= u1)
            if (q > q1) then
               m%pf_ci(nc) = cs(u); m%pf_kv(nc) = 0; u = u + 1
            else if (u > u1) then
               m%pf_ci(nc) = ci0(q); m%pf_kv(nc) = kv0(q); q = q + 1
            else if (ci0(q) < cs(u)) then
               m%pf_ci(nc) = ci0(q); m%pf_kv(nc) = kv0(q); q = q + 1
            else if (ci0(q) > cs(u)) then
               m%pf_ci(nc) = cs(u); m%pf_kv(nc) = 0; u = u + 1
            else
               m%pf_ci(nc) = ci0(q); m%pf_kv(nc) = kv0(q); q = q + 1; u = u + 1
            end if
            nc = nc + 1
         end do
      end do
      !$omp end parallel do
      do k = 1, nad  ! addition (current unknowns)
         associate (blk => m%blocks(ab(k)))
            blk%pf_was(ae(k)) = blk%active(ae(k))
            if (blk%active(ae(k)) == 0) cycle
            coef = lap_coef(blk)
            call elem_lap(m, blk, ae(k), ke)
            call add_elem(m, blk, ae(k), coef, ke)
         end associate
      end do
      call diag(m)
      block  ! check (COBRA_PF_CHECK): difference from a full assembly
         character(len=8) :: ev_
         integer :: st_
         real(sp), allocatable :: kv1(:)
         call get_environment_variable('COBRA_PF_CHECK', ev_, status=st_)
         if (st_ == 0) then
            block
               real(dp), allocatable :: xv(:), y1(:), y2(:)
               integer :: ii_, pp_
               allocate(xv(m%pf_n), y1(m%pf_n), y2(m%pf_n), source=0.0_dp)
               do ii_ = 1, m%pf_n
                  xv(ii_) = sin(1.37_dp*ii_) + 0.3_dp*cos(0.11_dp*ii_)
               end do
               do ii_ = 1, m%pf_n
                  do pp_ = m%pf_rp(ii_), m%pf_rp(ii_ + 1) - 1
                     y1(ii_) = y1(ii_) + m%pf_kv(pp_)*xv(m%pf_ci(pp_))
                  end do
               end do
               kv1 = m%pf_kv
               call pf_assemble(m)
               do ii_ = 1, m%pf_n
                  do pp_ = m%pf_rp(ii_), m%pf_rp(ii_ + 1) - 1
                     y2(ii_) = y2(ii_) + m%pf_kv(pp_)*xv(m%pf_ci(pp_))
                  end do
               end do
               write(*, '(a,es10.3,a,es10.3,a,i0,a,i0)') '  [pfchk] max |K x incr - K x full| = ', &
                  maxval(abs(y1 - y2)), ' / max |K x| = ', maxval(abs(y2)), ' nnz ', size(kv1), ' / ', size(m%pf_kv)
            end block
         end if
      end block
   end subroutine pf_assemble_update

   !> CSR structure of the Laplacian (active elements, per-element unknowns from edof); values set to zero.
   subroutine pf_pattern(m)
      type(model_t), intent(inout) :: m
      integer :: ib, e, a, i, k, nn, nnz
      integer, allocatable :: cnt(:), lst(:), ptr(:), fill(:)
      real(dp), save :: tpa(3) = 0
      integer(i8) :: c0_, c1_, cr_
      logical :: dbga_
      character(len=8) :: ev_
      integer :: st_
      call get_environment_variable('COBRA_PF_TIME', ev_, status=st_); dbga_ = st_ == 0
      call system_clock(c0_, cr_)
      if (allocated(m%pf_rp)) deallocate(m%pf_rp, m%pf_ci, m%pf_kv)
      nn = m%pf_n
      allocate(cnt(nn + 1), source=0)
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            do e = 1, blk%nel
               blk%pf_was(e) = blk%active(e)
               if (blk%active(e) == 0) cycle
               do a = 1, blk%nnpe
                  i = edof(m, blk, e, a); cnt(i) = cnt(i) + 1
               end do
            end do
         end associate
      end do
      allocate(ptr(nn + 1)); ptr(1) = 1
      do i = 1, nn
         ptr(i + 1) = ptr(i) + cnt(i)
      end do
      allocate(lst(max(2*(ptr(nn + 1) - 1), 1)))  ! (block, element) of each node
      allocate(fill(nn), source=0)
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            do e = 1, blk%nel
               if (blk%active(e) == 0) cycle
               do a = 1, blk%nnpe
                  i = edof(m, blk, e, a)
                  k = ptr(i) + fill(i); fill(i) = fill(i) + 1
                  lst(2*k - 1) = ib; lst(2*k) = e
               end do
            end do
         end associate
      end do
      call system_clock(c1_)
      tpa(1) = tpa(1) + real(c1_ - c0_, dp)/real(cr_, dp); c0_ = c1_
      allocate(m%pf_rp(nn + 1))
      ! count the unique columns of each row (two parallel passes); isolated node: diagonal only
      cnt = 0
      call columns(.false.)
      m%pf_rp(1) = 1
      do i = 1, nn
         m%pf_rp(i + 1) = m%pf_rp(i) + cnt(i)
      end do
      nnz = m%pf_rp(nn + 1) - 1
      allocate(m%pf_ci(nnz), m%pf_kv(nnz))
      call columns(.true.)
      m%pf_kv = 0
      call system_clock(c1_)
      tpa(2) = tpa(2) + real(c1_ - c0_, dp)/real(cr_, dp); c0_ = c1_
      if (dbga_) write(*, '(a,3f8.2)') '  [pf] pattern times: lists, columns ', tpa(1:2)
   contains
      !> Counts (store = .false.) or stores (store = .true.) the sorted unique column indices of each CSR row.
      subroutine columns(store)
         logical, intent(in) :: store
         integer, allocatable :: mark(:), loc(:)
         integer :: r, q, c, aa, ee, bb, nc, t, tmp
         !$omp parallel private(mark, loc, r, q, c, aa, ee, bb, nc, t, tmp)
         allocate(mark(nn), source=0)
         allocate(loc(64*8))
         !$omp do schedule(dynamic, 1024)
         do r = 1, nn
            nc = 1
            loc(1) = r; mark(r) = r  ! diagonal always present
            do q = ptr(r), ptr(r + 1) - 1
               bb = lst(2*q - 1); ee = lst(2*q)
               do aa = 1, m%blocks(bb)%nnpe
                  c = edof(m, m%blocks(bb), ee, aa)
                  if (mark(c) == r) cycle
                  mark(c) = r
                  nc = nc + 1
                  if (nc > size(loc)) then  ! (explicit allocation: OpenMP private array)
                     block
                        integer, allocatable :: t_(:)
                        allocate(t_(2*size(loc))); t_(1:size(loc)) = loc; call move_alloc(t_, loc)
                     end block
                  end if
                  loc(nc) = c
               end do
            end do
            if (.not. store) then
               cnt(r) = nc
            else
               do t = 2, nc  ! insertion sort (a few tens of columns)
                  tmp = loc(t); q = t - 1
                  do while (q >= 1)
                     if (loc(q) <= tmp) exit
                     loc(q + 1) = loc(q); q = q - 1
                  end do
                  loc(q + 1) = tmp
               end do
               m%pf_ci(m%pf_rp(r):m%pf_rp(r) + nc - 1) = loc(1:nc)
            end if
         end do
         !$omp end do
         deallocate(mark, loc)
         !$omp end parallel
      end subroutine columns
   end subroutine pf_pattern

   !> Moduli used by the split and the driving force (material elasticity, otherwise from the wave modulus with nu =
   !> 0.3) and the PF-CZM coefficients.
   subroutine pf_moduli(m, blk)
      type(model_t), intent(in) :: m
      type(block_t), intent(inout) :: blk
      real(dp) :: wm
      blk%pf_bk = m%mats(blk%matid)%el%K; blk%pf_gm = m%mats(blk%matid)%el%G
      if (blk%pf_bk <= 0.0_dp .or. blk%pf_gm <= 0.0_dp) then
         wm = mat_wave_modulus(m%mats(blk%matid))
         blk%pf_gm = wm*0.4_dp/1.4_dp; blk%pf_bk = wm*1.3_dp/2.1_dp
      end if
      blk%pf_e0 = 9.0_dp*blk%pf_bk*blk%pf_gm/(3.0_dp*blk%pf_bk + blk%pf_gm)
      if (blk%pf_model == 3) then
         if (blk%pf_ft <= 0.0_dp) error stop 'Phase-field CZM: tensile strength ft must be > 0'
         blk%pf_a1 = 4.0_dp*blk%pf_e0*blk%pf_gc/(acos(-1.0_dp)*blk%pf_l*blk%pf_ft**2)
         select case (blk%pf_soft)
         case (2); blk%pf_p = 2.5_dp; blk%pf_a2 = 2.0_dp**(5.0_dp/3.0_dp) - 3.0_dp; blk%pf_a3 = 0
         case (3); blk%pf_p = 2.0_dp; blk%pf_a2 = 1.3868_dp; blk%pf_a3 = 0.6567_dp
         case default; blk%pf_p = 2.0_dp; blk%pf_a2 = -0.5_dp; blk%pf_a3 = 0
         end select
      end if
   end subroutine pf_moduli

   !> Diagonal of the Laplacian (Jacobi preconditioner).
   subroutine diag(m)
      type(model_t), intent(inout) :: m
      integer :: i, k
      if (allocated(m%pf_kd)) then
         if (size(m%pf_kd) /= m%pf_n) deallocate(m%pf_kd)
      end if
      if (.not. allocated(m%pf_kd)) allocate(m%pf_kd(m%pf_n))
      !$omp parallel do schedule(static) private(k)
      do i = 1, m%pf_n
         m%pf_kd(i) = 0
         do k = m%pf_rp(i), m%pf_rp(i + 1) - 1
            if (m%pf_ci(k) == i) m%pf_kd(i) = real(m%pf_kv(k), dp)
         end do
      end do
      !$omp end parallel do
   end subroutine diag

   !> Element Laplacian matrix int grad N . grad N dV (initial geometry): hexahedron with 2x2x2 Gauss points (no
   !> spurious modes), tetrahedron integrated exactly.
   subroutine elem_lap(m, blk, e, ke)
      type(model_t), intent(in) :: m
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e
      real(dp), intent(out) :: ke(8, 8)
      real(dp), parameter :: XI(8) = [-1, 1, 1, -1, -1, 1, 1, -1], ET(8) = [-1, -1, 1, 1, -1, -1, 1, 1], &
                             ZE(8) = [-1, -1, -1, -1, 1, 1, 1, 1]
      real(dp) :: xe(3, 8), dn(8, 3), J(3, 3), Ji(3, 3), det, g(8, 3), gp, q(3), t(3, 4), bt(3, 4), vol
      integer :: a, i1, i2, i3
      ke = 0
      if (etype_is_2d(blk%etype)) then
         call elem_lap_2d(m, blk, e, ke)
         return
      end if
      if (blk%nnpe == 8) then
         do a = 1, 8
            xe(:, a) = m%x0(:, blk%conn(a, e))
         end do
         gp = 1.0_dp/sqrt(3.0_dp)
         do i1 = -1, 1, 2; do i2 = -1, 1, 2; do i3 = -1, 1, 2
            q = gp*[real(i1, dp), real(i2, dp), real(i3, dp)]
            do a = 1, 8
               dn(a, 1) = XI(a)*(1 + ET(a)*q(2))*(1 + ZE(a)*q(3))/8
               dn(a, 2) = ET(a)*(1 + XI(a)*q(1))*(1 + ZE(a)*q(3))/8
               dn(a, 3) = ZE(a)*(1 + XI(a)*q(1))*(1 + ET(a)*q(2))/8
            end do
            J = matmul(xe, dn)  ! J(i, k) = dx_i / dxi_k
            call inv3(J, Ji, det)
            if (det <= 0.0_dp) cycle
            g = matmul(dn, Ji)  ! dN_a / dx_i
            ke = ke + det*matmul(g, transpose(g))
         end do; end do; end do
      else if (blk%nnpe == 4) then
         do a = 1, 4
            t(:, a) = m%x0(:, blk%conn(a, e))
         end do
         J(:, 1) = t(:, 2) - t(:, 1); J(:, 2) = t(:, 3) - t(:, 1); J(:, 3) = t(:, 4) - t(:, 1)
         call inv3(J, Ji, det)
         vol = abs(det)/6.0_dp
         bt(:, 2:4) = transpose(Ji)  ! gradients of the shape functions N2, N3, N4
         bt(:, 1) = -(bt(:, 2) + bt(:, 3) + bt(:, 4))
         ke(1:4, 1:4) = vol*matmul(transpose(bt), bt)
      end if
   end subroutine elem_lap

   !> Laplacian of a 2D element (initial configuration): integral of grad N_a . grad N_b over the body (weight thickness
   !> or 2 pi r per unit area); triangle: 1 point (exact), quadrilaterals (reduced or not): 2 x 2 points (no zero-energy
   !> mode of d).
   subroutine elem_lap_2d(m, blk, e, ke)
      type(model_t), intent(in) :: m
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e
      real(dp), intent(inout) :: ke(8, 8)
      real(dp), parameter :: XQ(4) = [-1, 1, 1, -1], EQ(4) = [-1, -1, 1, 1], TWOPI = 6.283185307179586_dp
      real(dp) :: x(2, 4), g(4, 2), det, w, gq, s, t, dxi(4), deta(4), j11, j12, j21, j22, r, ar
      integer :: a, b, ip_, ap, am
      do a = 1, blk%nnpe
         x(:, a) = m%x0(1:2, blk%conn(a, e))
      end do
      if (blk%nnpe == 3) then
         ar = 0.5_dp*((x(1, 2) - x(1, 1))*(x(2, 3) - x(2, 1)) - (x(1, 3) - x(1, 1))*(x(2, 2) - x(2, 1)))
         if (ar <= 0.0_dp) return
         do a = 1, 3
            ap = mod(a, 3) + 1; am = mod(a + 1, 3) + 1
            g(a, 1) = 0.5_dp*(x(2, ap) - x(2, am))/ar
            g(a, 2) = 0.5_dp*(x(1, am) - x(1, ap))/ar
         end do
         w = ar*blk%thick
         if (blk%pmode == 3) w = TWOPI*ar*sum(x(1, 1:3))/3.0_dp
         do a = 1, 3
            do b = 1, 3
               ke(a, b) = ke(a, b) + w*(g(a, 1)*g(b, 1) + g(a, 2)*g(b, 2))
            end do
         end do
         return
      end if
      gq = 1.0_dp/sqrt(3.0_dp)
      do ip_ = 1, 4
         s = XQ(ip_)*gq; t = EQ(ip_)*gq
         j11 = 0; j12 = 0; j21 = 0; j22 = 0; r = 0
         do a = 1, 4
            dxi(a) = 0.25_dp*XQ(a)*(1.0_dp + EQ(a)*t)
            deta(a) = 0.25_dp*EQ(a)*(1.0_dp + XQ(a)*s)
            j11 = j11 + x(1, a)*dxi(a); j12 = j12 + x(1, a)*deta(a)
            j21 = j21 + x(2, a)*dxi(a); j22 = j22 + x(2, a)*deta(a)
            r = r + 0.25_dp*(1.0_dp + XQ(a)*s)*(1.0_dp + EQ(a)*t)*x(1, a)
         end do
         det = j11*j22 - j12*j21
         if (det <= 0.0_dp) cycle
         do a = 1, 4
            g(a, 1) = (j22*dxi(a) - j21*deta(a))/det
            g(a, 2) = (-j12*dxi(a) + j11*deta(a))/det
         end do
         w = det*blk%thick
         if (blk%pmode == 3) w = TWOPI*r*det
         do a = 1, 4
            do b = 1, 4
               ke(a, b) = ke(a, b) + w*(g(a, 1)*g(b, 1) + g(a, 2)*g(b, 2))
            end do
         end do
      end do
   end subroutine elem_lap_2d

   !> Adds coef * ke to the matrix (coef < 0: removal of an eroded element).
   subroutine add_elem(m, blk, e, coef, ke)
      type(model_t), intent(inout) :: m
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e
      real(dp), intent(in) :: coef, ke(8, 8)
      integer :: a, b, i, j, lo, hi, md
      do a = 1, blk%nnpe
         i = edof(m, blk, e, a)
         do b = 1, blk%nnpe
            j = edof(m, blk, e, b)
            lo = m%pf_rp(i); hi = m%pf_rp(i + 1) - 1  ! binary search for column j
            do while (lo < hi)
               md = (lo + hi)/2
               if (m%pf_ci(md) < j) then
                  lo = md + 1
               else
                  hi = md
               end if
            end do
            m%pf_kv(lo) = m%pf_kv(lo) + real(coef*ke(a, b), sp)
         end do
      end do
   end subroutine add_elem

   !> Adds coef * ke on the given unknowns dofs (n) (existing structure; missing entries are ignored).
   subroutine add_dofs(m, dofs, n, coef, ke)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: n, dofs(n)
      real(dp), intent(in) :: coef, ke(8, 8)
      integer :: a, b, i, j, lo, hi, md
      do a = 1, n
         i = dofs(a)
         if (i < 1 .or. i > size(m%pf_rp) - 1) cycle
         do b = 1, n
            j = dofs(b)
            lo = m%pf_rp(i); hi = m%pf_rp(i + 1) - 1
            do while (lo < hi)
               md = (lo + hi)/2
               if (m%pf_ci(md) < j) then
                  lo = md + 1
               else
                  hi = md
               end if
            end do
            if (m%pf_ci(lo) == j) m%pf_kv(lo) = m%pf_kv(lo) + real(coef*ke(a, b), sp)
         end do
      end do
   end subroutine add_dofs

   !> Inverse Ai and determinant det of a 3x3 matrix A (cofactors).
   pure subroutine inv3(A, Ai, det)
      real(dp), intent(in) :: A(3, 3)
      real(dp), intent(out) :: Ai(3, 3), det
      det = A(1, 1)*(A(2, 2)*A(3, 3) - A(2, 3)*A(3, 2)) - A(1, 2)*(A(2, 1)*A(3, 3) - A(2, 3)*A(3, 1)) &
          + A(1, 3)*(A(2, 1)*A(3, 2) - A(2, 2)*A(3, 1))
      if (abs(det) <= tiny(1.0_dp)) then
         Ai = 0; return
      end if
      Ai(1, 1) = A(2, 2)*A(3, 3) - A(2, 3)*A(3, 2); Ai(1, 2) = A(1, 3)*A(3, 2) - A(1, 2)*A(3, 3)
      Ai(1, 3) = A(1, 2)*A(2, 3) - A(1, 3)*A(2, 2); Ai(2, 1) = A(2, 3)*A(3, 1) - A(2, 1)*A(3, 3)
      Ai(2, 2) = A(1, 1)*A(3, 3) - A(1, 3)*A(3, 1); Ai(2, 3) = A(1, 3)*A(2, 1) - A(1, 1)*A(2, 3)
      Ai(3, 1) = A(2, 1)*A(3, 2) - A(2, 2)*A(3, 1); Ai(3, 2) = A(1, 2)*A(3, 1) - A(1, 1)*A(3, 2)
      Ai(3, 3) = A(1, 1)*A(2, 2) - A(1, 2)*A(2, 1)
      Ai = Ai/det
   end subroutine inv3

   !> Stage 2: nodal damage (implicit, non-local), then element damage.
   !> Incremental form: (R + K) dx = b, b = f - R x - K x (AT1 / AT2: linear, a single solve;
   !> PF-CZM: Newton, R = local Jacobian, f = - local residual + R x).
   subroutine pf_solve(m, nstep)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: nstep
      real(dp) :: ke(8, 8), coef, rn, dr, s
      integer :: ib, e, i, nn, nrem, inw, nnw, it, a, nd
      logical :: czm, var
      if (m%pf_nb == 0 .or. m%pf_skip) return
      if (mod(nstep, max(m%pf_every, 1)) /= 0) return
      nn = m%pf_n
      nrem = 0
      ! newly eroded elements: their contribution is removed from the Laplacian (free crack faces)
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            coef = lap_coef(blk)
            do e = 1, blk%nel
               if (blk%pf_was(e) == 1 .and. blk%active(e) == 0) then
                  call elem_lap(m, blk, e, ke)
                  call add_elem(m, blk, e, -coef, ke)
                  blk%pf_was(e) = 0
                  nrem = nrem + 1
               end if
            end do
         end associate
      end do
      if (nrem > 0) call diag(m)
      ! history unchanged, no newly eroded element, Newton converged: d unchanged
      if (nrem == 0 .and. .not. m%pf_pend .and. .not. any(m%blocks(:)%pf_on .and. m%blocks(:)%pf_chg)) return
      m%blocks(:)%pf_chg = .false.
      czm = any(m%blocks(:)%pf_on .and. m%blocks(:)%pf_model == 3)
      if (allocated(r)) then  ! unknowns added (healed material): arrays rebuilt
         if (size(r) /= nn) deallocate(r, f, x, res, z, p, q, dg, dold)
      end if
      if (allocated(actv)) then
         if (size(actv) /= nn) deallocate(actv)
      end if
      if (.not. allocated(r)) allocate(r(nn), f(nn), x(nn), res(nn), z(nn), p(nn), q(nn), dg(nn), dold(nn))
      if (.not. allocated(actv)) allocate(actv(nn), source=0)
      var = any(m%blocks(:)%pf_on .and. m%blocks(:)%pf_var)
      !$omp parallel do schedule(static)
      do i = 1, nn
         if (m%pf_node(i) > 0) then
            x(i) = m%pf_d(m%pf_node(i))
         else
            x(i) = m%pf_dh(-m%pf_node(i))  ! healed copy of a node
         end if
         dold(i) = x(i)
      end do
      !$omp end parallel do
      nnw = 1
      if (czm) nnw = 6  ! Newton (PF-CZM); AT1 / AT2: a single exact solve
      m%pf_pend = .false.
      do inw = 1, nnw
         call local_terms()
         ! right-hand side b = f - R x - K x (in res), zero initial correction (q holds the product K x)
         call matvec(x, q)  ! (R + K) x
         rn = 0
         !$omp parallel do reduction(max:rn)
         do i = 1, nn
            dg(i) = r(i) + m%pf_kd(i)
            if (dg(i) > 0.0_dp) then
               res(i) = f(i) - q(i)
               rn = max(rn, abs(res(i)/dg(i)))
            else
               res(i) = 0
            end if
         end do
         !$omp end parallel do
         if (rn <= m%pf_tol) exit  ! residual (as a correction of d) negligible: converged
         if (var) then  ! minimisation under the constraints d_n <= d <= 1 (active set)
            call bounded(it, rn)
         else
            call pcg(it)
            rn = 0
            !$omp parallel do reduction(max:rn)
            do i = 1, nn  ! correction, irreversibility, upper bound d <= 1
               z(i) = min(max(x(i) + p(i), dold(i)), 1.0_dp)
               rn = max(rn, abs(z(i) - x(i)))
               x(i) = z(i)
            end do
            !$omp end parallel do
         end if
         m%pf_iter = m%pf_iter + it; m%pf_nsolve = m%pf_nsolve + 1
         if (.not. czm .or. rn <= 10.0_dp*m%pf_tol) exit
         if (inw == nnw) m%pf_pend = .true.
      end do
      !$omp parallel do
      do i = 1, nn
         if (m%pf_node(i) > 0) then
            m%pf_d(m%pf_node(i)) = x(i)
         else
            m%pf_dh(-m%pf_node(i)) = x(i)
         end if
      end do
      !$omp end parallel do
      ! stage 3 (preparation): element damage = nodal average
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. blk%pf_on) cycle
            !$omp parallel do schedule(static)
            do e = 1, blk%nel
               blk%pf_de(e) = sum(m%pf_d(blk%conn(1:blk%nnpe, e)))/blk%nnpe
            end do
            !$omp end parallel do
            if (allocated(blk%pf_lk) .and. allocated(m%pf_hdof)) then
               ! healed material (restored stiffness): its own d field (copies at the nodes of the healed / unhealed
               ! boundary, fully healed nodes reset to zero), decoupled from the former damage band
               !$omp parallel do schedule(static) private(a, nd, s)
               do e = 1, blk%nel
                  if (blk%pf_lk(e) == 0) cycle
                  s = 0
                  do a = 1, blk%nnpe
                     nd = blk%conn(a, e)
                     if (m%pf_hdof(nd) > 0) then
                        s = s + m%pf_dh(nd)
                     else
                        s = s + m%pf_d(nd)
                     end if
                  end do
                  blk%pf_de(e) = s/blk%nnpe
               end do
               !$omp end parallel do
            end if
         end associate
      end do
   contains
      !> Jacobian R (diagonal, lumped at the nodes) and f = R x - local residual, at the current d = x.
      subroutine local_terms()
         integer :: ib_, c, kb, ke_, e_, a, ii
         real(dp) :: vn, h, psic, h0, cc, g, g1, g2, di, gk, h0e
         !$omp parallel do schedule(static)
         do ii = 1, nn
            r(ii) = 0; f(ii) = 0
         end do
         !$omp end parallel do
         do ib_ = 1, m%nblock
            associate (blk => m%blocks(ib_))
               if (.not. blk%pf_on) cycle
               psic = 3.0_dp*blk%pf_gc/(16.0_dp*blk%pf_l)
               cc = 2.0_dp*blk%pf_gc/(acos(-1.0_dp)*blk%pf_l)
               h0 = 0
               if (blk%pf_model == 3) h0 = blk%pf_ft**2/(2.0_dp*blk%pf_e0)
               gk = 1.0_dp - blk%pf_k
               do c = 1, blk%ncolor
                  kb = blk%cptr(c); ke_ = blk%cptr(c + 1) - 1
                  !$omp parallel do schedule(static) private(e_, vn, h, a, ii, di, g, g1, g2, h0e)
                  do e_ = kb, ke_
                     if (blk%active(e_) == 0) cycle
                     vn = blk%vol0(e_)/blk%nnpe
                     h = blk%pf_h(e_)  ! (locked elements: frozen history, the d field stays continuous)
                     do a = 1, blk%nnpe
                        ii = edof(m, blk, e_, a)
                        select case (blk%pf_model)
                        case (1)
                           if (blk%pf_var) then  ! variational AT1: 2 psi d = 2 (psi - psi_c), d >= d_n (bounds)
                              r(ii) = r(ii) + 2.0_dp*h*vn
                              f(ii) = f(ii) + 2.0_dp*(h - psic)*vn
                           else  ! AT1 (history): 2 H~ d = 2 (H~ - psi_c)
                              r(ii) = r(ii) + 2.0_dp*max(h, psic)*vn
                              f(ii) = f(ii) + 2.0_dp*max(h - psic, 0.0_dp)*vn
                           end if
                        case (3)  ! PF-CZM: residual g'(d) H + cc (1 - d), Jacobian cc + g'' H
                           di = x(ii)
                           call czm_g(blk, di, g, g1, g2, e_)
                           h0e = h0
                           if (allocated(blk%pf_fte)) h0e = blk%pf_fte(e_)**2/(2.0_dp*blk%pf_e0)
                           h = max(h, h0e)
                           r(ii) = r(ii) + (cc + gk*max(g2, 0.0_dp)*h)*vn
                           f(ii) = f(ii) + ((cc + gk*max(g2, 0.0_dp)*h)*di - (gk*g1*h + cc*(1.0_dp - di)))*vn
                        case default  ! AT2: (Gc/l + 2H) d = 2H
                           r(ii) = r(ii) + (blk%pf_gc/blk%pf_l + 2.0_dp*h)*vn
                           f(ii) = f(ii) + 2.0_dp*h*vn
                        end select
                     end do
                  end do
                  !$omp end parallel do
               end do
            end associate
         end do
      end subroutine local_terms

      !> Jacobi-preconditioned conjugate gradient: (R + K) p = res, starting from p = 0; isolated nodes (zero diagonal)
      !> get a zero correction. Convergence: Jacobi correction max |r_i / K_ii| <= tol.
      subroutine pcg(nit)
         integer, intent(out) :: nit
         real(dp) :: rz, rz0, alpha, beta, pq, rmax
         integer :: ii
         real(dp), allocatable :: dx(:)
         allocate(dx(nn))
         rz = 0; rmax = 0
         !$omp parallel do reduction(+:rz) reduction(max:rmax)
         do ii = 1, nn
            dx(ii) = 0
            if (dg(ii) > 0.0_dp .and. actv(ii) == 0) then
               z(ii) = res(ii)/dg(ii)
            else
               z(ii) = 0; res(ii) = 0
            end if
            p(ii) = z(ii)
            rz = rz + res(ii)*z(ii); rmax = max(rmax, abs(z(ii)))
         end do
         !$omp end parallel do
         nit = 0
         do while (rmax > m%pf_tol .and. nit < m%pf_maxit)
            nit = nit + 1
            call matvec(p, q)
            pq = 0
            !$omp parallel do reduction(+:pq)
            do ii = 1, nn
               pq = pq + p(ii)*q(ii)
            end do
            !$omp end parallel do
            if (pq <= 0.0_dp) exit
            alpha = rz/pq
            rz0 = rz; rz = 0; rmax = 0
            !$omp parallel do reduction(+:rz) reduction(max:rmax)
            do ii = 1, nn
               dx(ii) = dx(ii) + alpha*p(ii)
               res(ii) = res(ii) - alpha*q(ii)
               if (dg(ii) > 0.0_dp .and. actv(ii) == 0) then
                  z(ii) = res(ii)/dg(ii)
               else
                  z(ii) = 0
               end if
               rz = rz + res(ii)*z(ii); rmax = max(rmax, abs(z(ii)))
            end do
            !$omp end parallel do
            beta = rz/rz0
            !$omp parallel do
            do ii = 1, nn
               p(ii) = z(ii) + beta*p(ii)
            end do
            !$omp end parallel do
         end do
         if (nit >= m%pf_maxit .and. mod(m%pf_nsolve, 1000_i8) == 1) write(*, '(a,i0,a,es10.3)') &
            'WARNING: phase-field solver: no convergence in ', nit, ' iterations, max correction on d ', rmax
         !$omp parallel do
         do ii = 1, nn
            p(ii) = dx(ii)  ! correction returned in p
         end do
         !$omp end parallel do
      end subroutine pcg

      !> Obstacle problem d_n <= d <= 1 (variational solve) by an active-set method: conjugate gradient on the free
      !> unknowns, unknowns outside the bounds are clamped and released when the optimality condition requires it
      !> (residual pointing inwards). it: cumulated iterations, rn: maximum change.
      subroutine bounded(it, rn)
         integer, intent(out) :: it
         real(dp), intent(out) :: rn
         integer :: outer, ii, nch, itk
         real(dp) :: ri
         real(dp), allocatable :: xb(:)
         it = 0; rn = 0
         allocate(xb(nn))
         !$omp parallel do
         do ii = 1, nn
            actv(ii) = 0
            xb(ii) = x(ii)  ! (start)
         end do
         !$omp end parallel do
         do outer = 1, 40
            call matvec(x, q)
            !$omp parallel do
            do ii = 1, nn
               res(ii) = f(ii) - q(ii)
            end do
            !$omp end parallel do
            call pcg(itk); it = it + itk
            nch = 0
            !$omp parallel do reduction(+:nch)
            do ii = 1, nn
               if (actv(ii) /= 0) cycle
               x(ii) = x(ii) + p(ii)
               if (x(ii) < dold(ii)) then
                  x(ii) = dold(ii); actv(ii) = -1; nch = nch + 1
               else if (x(ii) > 1.0_dp) then
                  x(ii) = 1.0_dp; actv(ii) = 1; nch = nch + 1
               end if
            end do
            !$omp end parallel do
            call matvec(x, q)
            !$omp parallel do private(ri) reduction(+:nch)
            do ii = 1, nn  ! release: -dE/dd points into the admissible domain
               if (actv(ii) == 0 .or. dg(ii) <= 0.0_dp) cycle
               ri = (f(ii) - q(ii))/dg(ii)
               if ((actv(ii) == -1 .and. ri > m%pf_tol) .or. (actv(ii) == 1 .and. ri < -m%pf_tol)) then
                  actv(ii) = 0; nch = nch + 1
               end if
            end do
            !$omp end parallel do
            if (nch == 0) exit
         end do
         !$omp parallel do reduction(max:rn)
         do ii = 1, nn
            rn = max(rn, abs(x(ii) - xb(ii)))
            actv(ii) = 0
         end do
         !$omp end parallel do
      end subroutine bounded

      !> Matrix-vector product yv = (R + K) xv (diagonal R plus the CSR Laplacian K), OpenMP-parallel over rows.
      subroutine matvec(xv, yv)
         real(dp), intent(in)  :: xv(:)
         real(dp), intent(out) :: yv(:)
         integer :: ii, kk
         real(dp) :: acc
         !$omp parallel do schedule(static) private(kk, acc)
         do ii = 1, nn
            acc = r(ii)*xv(ii)
            do kk = m%pf_rp(ii), m%pf_rp(ii + 1) - 1
               acc = acc + real(m%pf_kv(kk), dp)*xv(m%pf_ci(kk))
            end do
            yv(ii) = acc
         end do
         !$omp end parallel do
      end subroutine matvec
   end subroutine pf_solve

   !> Diagnostic output (COBRA_PF_DUMP=file): nodal d and element history H at the end of the run.
   subroutine pf_dump(m)
      type(model_t), intent(in) :: m
      character(len=512) :: fn
      integer :: st, u, ib, e, i
      if (m%pf_nb == 0) return
      call get_environment_variable('COBRA_PF_DUMP', fn, status=st)
      if (st /= 0) return
      open(newunit=u, file=trim(fn), status='replace', action='write')
      do i = 1, m%nnode
         if (m%pf_dof(i) > 0) write(u, '(a,i0,es24.15)') 'N ', i, m%pf_d(i)
      end do
      do ib = 1, m%nblock
         if (.not. m%blocks(ib)%pf_on) cycle
         do e = 1, m%blocks(ib)%nel
            write(u, '(a,2i9,es24.15,i3)') 'E ', ib, m%blocks(ib)%orig(e), m%blocks(ib)%pf_h(e), m%blocks(ib)%active(e)
         end do
      end do
      close(u)
   end subroutine pf_dump

end module cobra_phasefield

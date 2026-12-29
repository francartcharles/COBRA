!> "Elasticity" module of the constitutive laws.
!>
!>   ISOTROPIC    : isotropic hypoelasticity (E, nu)                         - metals, polymers, ceramics
!>                  optional temperature dependence (Tm, theta*): E(T) = E0 {1 - T/Tm exp[theta* (1 - Tm/T)]},
!>                  nu constant (G, K and lambda scaled by E(T)/E0, increments of stress at the current T)
!>   NEO_HOOKE    : compressible neo-Hookean hyperelasticity (mu, K)         - elastomers
!>   MOONEY       : compressible Mooney-Rivlin hyperelasticity (C10, C01, K)
!>   YEOH         : W = C10 (I1b-3) + C20 (I1b-3)^2 + C30 (I1b-3)^3                 (C10, C20, C30, K)
!>   GENT         : W = -mu Jm/2 ln(1 - (I1b-3)/Jm)                                (mu, Jm, K)
!>   ARRUDA_BOYCE : eight-chain model, 5-term series                               (mu, lambda_m, K)
!>   OGDEN        : W = sum 2 mu_i/alpha_i^2 (l1b^a_i + l2b^a_i + l3b^a_i - 3), 3 terms (mu_i, alpha_i, K)
!>   TABULAR      : W(I1b) from a tabulated uniaxial master curve (tension or compression branch, power trend
!>                  beyond the data)                                               (curve, K)
!>   (all: volumetric part K (J - 1), total Cauchy stress from F)
!>   ORTHOTROPIC  : orthotropic hypoelasticity in a material frame rotating with the material
!>                  (E1, E2, E3, nu12, nu13, nu23, G12, G13, G23, axis 1, vector of plane 1-2) - composites
!>                  optional E(T) (p(16) = Tm, p(17) = theta*): stiffness C scaled by E(T)/E0 (all the moduli
!>                  E1, E2, E3, G12, G13, G23; Poisson ratios constant)
!>
!>   RICHETON     : isotropic hypoelasticity of amorphous polymers, Young's modulus function of the temperature and of
!>                  the strain rate across the beta, glass and flow transitions (Richeton, Schlatter, Vecchio, Remond,
!>                  Ahzi, Polymer 46 (2005) 8194): E = (E1 - E2) exp[-(T/Tb)^m1] + (E2 - E3) exp[-(T/Tg)^m2]
!>                  + E3 exp[-(T/Tf)^m3], Ei = Ei_ref (1 + s log(rate/rate_ref)), 1/Tb = 1/Tb_ref + R/dHb ln(rate_ref/rate)
!>                  (Arrhenius), Tg = Tg_ref - c2 x / (c1 + x), x = log(rate_ref/rate) (WLF), Tf = Tf_ref (1 + 0.01
!>                  log(rate/rate_ref)); nu constant; rate = largest absolute principal strain rate of the step
!>                  (uniaxial test rate), bounded to [rate_min, rate_max]; C scaled by E / E_max, E_max = E1 at rate_max
!>                  (wave speed, time step)
!>
!> The hyperelastic models compute the total Cauchy stress from the deformation gradient F (provided by the element);
!> the others are incremental (elastic predictor). To add a model: an ELAS_xxx code, its initialisation and its
!> evaluation here, then its declaration in python/cobra/materials.py.
module cobra_mat_elastic
   use cobra_kinds
   implicit none
   private
   public :: elastic_t, ELAS_ISOTROPIC, ELAS_NEO_HOOKE, ELAS_MOONEY, ELAS_ORTHOTROPIC
   public :: ELAS_YEOH, ELAS_GENT, ELAS_ARRUDA_BOYCE, ELAS_OGDEN, ELAS_TABULAR
   public :: elastic_init, elastic_trial, elastic_wave_modulus, elastic_is_hyper, elastic_hyper_stress
   public :: elastic_ortho_trial, elastic_initial_axes, sym_to_mat, mat_to_sym, inv33, inv6
   public :: elastic_temp_factor, modulus_temp_factor, ELAS_RICHETON, elastic_rate_factor, richeton_modulus

   integer, parameter :: ELAS_ISOTROPIC   = 1
   integer, parameter :: ELAS_NEO_HOOKE   = 2
   integer, parameter :: ELAS_MOONEY      = 3
   integer, parameter :: ELAS_ORTHOTROPIC = 4
   integer, parameter :: ELAS_YEOH        = 5
   integer, parameter :: ELAS_GENT        = 6
   integer, parameter :: ELAS_ARRUDA_BOYCE = 7
   integer, parameter :: ELAS_OGDEN       = 8
   !> W(I1b) from a tabulated uniaxial master curve: p = branch (+1 tension, -1 compression), b (power trend), n,
   !> u(1:n) = |lambda - 1| (u(1) = 0), t(1:n) = |nominal stress|, K; dW/dI1b = T(lambda) / 2(lambda - lambda^-2)
   !> with lambda the stretch of the branch such that lambda^2 + 2/lambda = I1b
   integer, parameter :: ELAS_TABULAR     = 9
   integer, parameter :: ELAS_RICHETON    = 10
   real(dp), parameter :: RGAS = 8.314462618_dp  !< gas constant (J/mol/K)
   integer, parameter :: HT_MAX           = 1001  !< max points of the master curve (TABLE_MAX + 1 in materials.py)
   !> coefficients of the Arruda-Boyce series: W = mu sum C_i / lm^(2i-2) (I1b^i - 3^i)
   real(dp), parameter :: AB_C(5) = [0.5_dp, 1.0_dp/20.0_dp, 11.0_dp/1050.0_dp, 19.0_dp/7000.0_dp, &
                                     519.0_dp/673750.0_dp]

   !> Elasticity model: code, parameters and derived moduli (orthotropic stiffness C).
   type :: elastic_t
      integer  :: model = 0
      real(dp) :: p(20) = 0
      real(dp) :: E = 0, nu = 0
      real(dp) :: G = 0, K = 0, lam = 0  !< derived quantities (equivalent moduli)
      real(dp) :: C(6, 6) = 0  !< orthotropic stiffness (Voigt, engineering shears)
      real(dp) :: wmax = 0  !< orthotropic: maximum wave modulus over all the propagation directions (Christoffel)
      integer  :: nt = 0  !< tabulated hyperelasticity: number of points of the master curve
      real(dp) :: tu(HT_MAX) = 0, tt(HT_MAX) = 0  !< |lambda - 1| and |nominal stress| of the master curve
   end type elastic_t

contains

   !> Initialise the elasticity model from its code and np parameters p (derived moduli computed).
   subroutine elastic_init(el, model, np, p)
      type(elastic_t), intent(inout) :: el
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      real(dp) :: S(6, 6), E1, E2, E3, n12, n13, n23
      integer :: i
      el%model = model
      if (model == ELAS_TABULAR) then  ! branch, b, n, u(1:n), t(1:n), K
         if (np < 3) error stop 'Tabulated hyperelasticity: not enough parameters'
         el%nt = nint(p(3))
         if (el%nt < 2 .or. el%nt > HT_MAX) error stop 'Tabulated hyperelasticity: 2 to HT_MAX points required'
         if (np < 4 + 2*el%nt) error stop 'Tabulated hyperelasticity: table incomplete'
         el%tu(1:el%nt) = p(4:3 + el%nt); el%tt(1:el%nt) = p(4 + el%nt:3 + 2*el%nt)
         do i = 2, el%nt
            if (el%tu(i) <= el%tu(i - 1) .or. el%tt(i) <= 0.0_dp) &
               error stop 'Tabulated hyperelasticity: |strain| increasing and stress of the branch sign required'
         end do
         el%p(1) = p(1); el%p(2) = p(2)
         el%K = p(4 + 2*el%nt)
         el%G = el%tt(2)/el%tu(2)/3.0_dp  ! mu0 = E0 / 3
         el%lam = el%K - 2.0_dp/3.0_dp*el%G
         return
      end if
      el%p(1:np) = p(1:np)
      select case (model)
      case (ELAS_ISOTROPIC)
         if (np < 2) error stop 'Isotropic elasticity: 2 parameters expected (E, nu)'
         el%E = p(1); el%nu = p(2)
         el%G   = el%E/(2.0_dp*(1.0_dp + el%nu))
         el%K   = el%E/(3.0_dp*(1.0_dp - 2.0_dp*el%nu))
         if (np >= 4) then  ! E(T): p(3) = Tm (0: E independent of T), p(4) = theta*
            if (p(3) < 0.0_dp) error stop 'Isotropic elasticity: E(T) melting temperature Tm >= 0 required'
         end if
      case (ELAS_RICHETON)
         ! p: E1, E2, E3, nu, Tb, Tg, Tf, m1, m2, m3, s, dHb (J/mol), c1, c2 (K), rate_ref, rate_min, rate_max
         if (np < 17) error stop 'Richeton elasticity: 17 parameters expected'
         if (p(1) <= 0 .or. p(2) <= 0 .or. p(3) <= 0) error stop 'Richeton elasticity: moduli E1, E2, E3 > 0 required'
         if (p(5) <= 0 .or. p(6) <= 0 .or. p(7) <= 0) error stop 'Richeton elasticity: Tb, Tg, Tf > 0 required'
         if (p(12) <= 0 .or. p(13) <= 0 .or. p(15) <= 0 .or. p(16) <= 0 .or. p(17) < p(16)) &
            error stop 'Richeton elasticity: dHb, c1, reference / minimum rates > 0 and rate_max >= rate_min required'
         el%nu = p(4)
         el%E = p(1)*max(1.0_dp, 1.0_dp + p(11)*log10(p(17)/p(15)))  ! E_max: glassy modulus at rate_max
         el%G = el%E/(2.0_dp*(1.0_dp + el%nu))
         el%K = el%E/(3.0_dp*(1.0_dp - 2.0_dp*el%nu))
      case (ELAS_NEO_HOOKE)
         if (np < 2) error stop 'Neo-Hooke: 2 parameters expected (mu, K)'
         el%G = p(1); el%K = p(2)
      case (ELAS_MOONEY)
         if (np < 3) error stop 'Mooney-Rivlin: 3 parameters expected (C10, C01, K)'
         el%G = 2.0_dp*(p(1) + p(2)); el%K = p(3)
      case (ELAS_YEOH)
         if (np < 4) error stop 'Yeoh: 4 parameters expected (C10, C20, C30, K)'
         el%G = 2.0_dp*p(1); el%K = p(4)
      case (ELAS_GENT)
         if (np < 3) error stop 'Gent: 3 parameters expected (mu, Jm, K)'
         if (p(2) <= 0) error stop 'Gent: Jm > 0 required'
         el%G = p(1); el%K = p(3)
      case (ELAS_ARRUDA_BOYCE)
         if (np < 3) error stop 'Arruda-Boyce: 3 parameters expected (mu, lambda_m, K)'
         if (p(2) <= 1) error stop 'Arruda-Boyce: lambda_m > 1 required'
         el%G = 0
         do i = 1, 5  ! mu0 = mu (1 + 3/(5 lm^2) + 99/(175 lm^4) + ...)
            el%G = el%G + 2.0_dp*p(1)*i*AB_C(i)*3.0_dp**(i - 1)/p(2)**(2*i - 2)
         end do
         el%K = p(3)
      case (ELAS_OGDEN)
         if (np < 7) error stop 'Ogden: 7 parameters expected (mu1, alpha1, mu2, alpha2, mu3, alpha3, K)'
         if (p(2) == 0 .or. p(4) == 0 .or. p(6) == 0) error stop 'Ogden: alpha_i /= 0 required'
         el%G = p(1) + p(3) + p(5); el%K = p(7)
      case (ELAS_ORTHOTROPIC)
         if (np < 15) error stop 'Orthotropic: 15 parameters expected'
         if (np >= 17) then  ! E(T): p(16) = Tm (0: moduli independent of T), p(17) = theta*
            if (p(16) < 0.0_dp) error stop 'Orthotropic elasticity: E(T) melting temperature Tm >= 0 required'
         end if
         E1 = p(1); E2 = p(2); E3 = p(3); n12 = p(4); n13 = p(5); n23 = p(6)
         S = 0
         S(1, 1) = 1/E1; S(2, 2) = 1/E2; S(3, 3) = 1/E3
         S(1, 2) = -n12/E1; S(2, 1) = S(1, 2)
         S(1, 3) = -n13/E1; S(3, 1) = S(1, 3)
         S(2, 3) = -n23/E2; S(3, 2) = S(2, 3)
         S(4, 4) = 1/p(7); S(5, 5) = 1/p(9); S(6, 6) = 1/p(8)  ! Voigt order 12, 23, 31
         el%C = inv6(S)
         do i = 1, 3
            if (el%C(i, i) <= 0) error stop 'Orthotropic: inadmissible constants (stiffness not positive)'
         end do
         el%G = max(p(7), p(8), p(9)); el%K = (sum(el%C(1:3, 1:3)))/9.0_dp
         el%wmax = christoffel_max(el%C)
      case default
         error stop 'Unknown elasticity model'
      end select
      el%lam = el%K - 2.0_dp/3.0_dp*el%G
   end subroutine elastic_init

   !> Is the model hyperelastic (total stress from F)?
   pure logical function elastic_is_hyper(el)
      type(elastic_t), intent(in) :: el
      elastic_is_hyper = el%model == ELAS_NEO_HOOKE .or. el%model == ELAS_MOONEY .or. &
                         (el%model >= ELAS_YEOH .and. el%model <= ELAS_TABULAR)
   end function elastic_is_hyper

   !> E(T)/E0 = 1 - T/Tm exp[theta* (1 - Tm/T)] (0 at and above Tm; 1 if Tm <= 0 or T <= 0).
   pure real(dp) function modulus_temp_factor(Tm, ths, T) result(f)
      real(dp), intent(in) :: Tm, ths, T
      real(dp) :: x
      f = 1.0_dp
      if (Tm <= 0.0_dp .or. T <= 0.0_dp) return
      x = T/Tm
      if (x >= 1.0_dp) then
         f = 0.0_dp
      else
         f = max(1.0_dp - x*exp(ths*(1.0_dp - 1.0_dp/x)), 0.0_dp)
      end if
   end function modulus_temp_factor

   !> Factor E(T)/E0 of the linear elasticity at the temperature T, applied to all the moduli (isotropic: E, G, K
   !> with p(3) = Tm, p(4) = theta*; orthotropic: E1, E2, E3, G12, G13, G23 with p(16) = Tm, p(17) = theta*);
   !> 1 without temperature dependence; bounded below by 1e-6 so that a molten point keeps a tiny stiffness.
   pure real(dp) function elastic_temp_factor(el, T) result(f)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in) :: T
      f = 1.0_dp
      if (el%model == ELAS_ISOTROPIC) then
         if (el%p(3) > 0.0_dp) f = max(modulus_temp_factor(el%p(3), el%p(4), T), 1.0e-6_dp)
      else if (el%model == ELAS_ORTHOTROPIC) then
         if (el%p(16) > 0.0_dp) f = max(modulus_temp_factor(el%p(16), el%p(17), T), 1.0e-6_dp)
      end if
   end function elastic_temp_factor

   !> Young's modulus of the Richeton model at the temperature T (K) and the strain rate rate (1/s, bounded to
   !> [rate_min, rate_max]).
   pure real(dp) function richeton_modulus(p, T, rate) result(E)
      real(dp), intent(in) :: p(:), T, rate
      real(dp) :: r, x, e1, e2, e3, ib, tb, tg, tf, fr
      r = min(max(rate, p(16)), p(17))
      fr = max(1.0_dp + p(11)*log10(r/p(15)), 0.05_dp)  ! instantaneous moduli Ei = Ei_ref (1 + s log(rate/rate_ref))
      e1 = p(1)*fr; e2 = p(2)*fr; e3 = p(3)*fr
      ib = max(1.0_dp/p(5) + RGAS/p(12)*log(p(15)/r), 1.0e-6_dp)  ! beta transition (Arrhenius)
      tb = 1.0_dp/ib
      x = log10(p(15)/r)                                           ! glass transition (WLF)
      tg = p(6) - p(14)*x/max(p(13) + x, 1.0e-3_dp)
      tg = max(tg, 1.0_dp)
      tf = max(p(7)*(1.0_dp + 0.01_dp*log10(r/p(15))), 1.0_dp)    ! flow
      E = (e1 - e2)*exp(-(max(T, 0.0_dp)/tb)**p(8)) + (e2 - e3)*exp(-(max(T, 0.0_dp)/tg)**p(9)) &
          + e3*exp(-(max(T, 0.0_dp)/tf)**p(10))
   end function richeton_modulus

   !> Factor E(T, rate)/E_max of the Richeton elasticity (1 for the other models), bounded below by 1e-6.
   pure real(dp) function elastic_rate_factor(el, T, rate) result(f)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in) :: T, rate
      f = 1.0_dp
      if (el%model == ELAS_RICHETON) f = min(max(richeton_modulus(el%p, T, rate)/el%E, 1.0e-6_dp), 1.0_dp)
   end function elastic_rate_factor

   !> Isotropic elastic predictor: stress <- stress + C : deps (tensorial Voigt)
   pure subroutine elastic_trial(el, deps, stress)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in)    :: deps(6)
      real(dp), intent(inout) :: stress(6)
      real(dp) :: tr, g2
      g2 = 2.0_dp*el%G
      tr = deps(1) + deps(2) + deps(3)
      stress(1:3) = stress(1:3) + g2*deps(1:3) + el%lam*tr
      stress(4:6) = stress(4:6) + g2*deps(4:6)
   end subroutine elastic_trial

   !> Longitudinal wave modulus (c_d^2 = M / rho)
   pure real(dp) function elastic_wave_modulus(el)
      type(elastic_t), intent(in) :: el
      if (el%model == ELAS_ORTHOTROPIC) then
         elastic_wave_modulus = max(el%C(1, 1), el%C(2, 2), el%C(3, 3), el%wmax)
      else
         elastic_wave_modulus = el%K + 4.0_dp/3.0_dp*el%G
      end if
   end function elastic_wave_modulus

   !> Maximum wave modulus rho c^2 of the stiffness C (Voigt, order 11 22 33 12 23 31) over all the propagation
   !> directions n: largest eigenvalue of the Christoffel tensor G_ik = C_ijkl n_j n_l (4000 directions on a Fibonacci
   !> spiral). It can exceed max(C11, C22, C33) when the shear moduli are high (quasi-longitudinal wave off the axes):
   !> the stable time step is computed with it.
   pure real(dp) function christoffel_max(C) result(w)
      real(dp), intent(in) :: C(6, 6)
      integer, parameter :: IV(3, 3) = reshape([1, 4, 6, 4, 2, 5, 6, 5, 3], [3, 3])
      integer, parameter :: ND = 4000
      real(dp) :: n(3), g(3, 3), ct, st, phi, p1, q, p2, p, B(3, 3), r
      integer :: i, j, k, l, it
      w = max(C(1, 1), C(2, 2), C(3, 3))
      do it = 0, ND - 1
         ct = 1.0_dp - (2.0_dp*it + 1.0_dp)/ND
         st = sqrt(max(1.0_dp - ct*ct, 0.0_dp))
         phi = it*2.399963229728653_dp
         n = [st*cos(phi), st*sin(phi), ct]
         g = 0
         do i = 1, 3
            do k = 1, 3
               do j = 1, 3
                  do l = 1, 3
                     g(i, k) = g(i, k) + C(IV(i, j), IV(k, l))*n(j)*n(l)
                  end do
               end do
            end do
         end do
         ! largest eigenvalue of the symmetric g (trigonometric method)
         p1 = g(1, 2)**2 + g(2, 3)**2 + g(1, 3)**2
         q = (g(1, 1) + g(2, 2) + g(3, 3))/3.0_dp
         if (p1 <= 1.0e-30_dp*max(1.0_dp, q*q)) then
            w = max(w, g(1, 1), g(2, 2), g(3, 3))
            cycle
         end if
         p2 = (g(1, 1) - q)**2 + (g(2, 2) - q)**2 + (g(3, 3) - q)**2 + 2.0_dp*p1
         p = sqrt(p2/6.0_dp)
         B = g
         do i = 1, 3
            B(i, i) = B(i, i) - q
         end do
         B = B/p
         r = 0.5_dp*(B(1, 1)*(B(2, 2)*B(3, 3) - B(2, 3)*B(3, 2)) - B(1, 2)*(B(2, 1)*B(3, 3) - B(2, 3)*B(3, 1)) &
                     + B(1, 3)*(B(2, 1)*B(3, 2) - B(2, 2)*B(3, 1)))
         r = min(max(r, -1.0_dp), 1.0_dp)
         w = max(w, q + 2.0_dp*p*cos(acos(r)/3.0_dp))
      end do
   end function christoffel_max

   !> Voigt 6-vector -> symmetric 3x3 matrix.
   pure function sym_to_mat(s) result(m)
      real(dp), intent(in) :: s(6)
      real(dp) :: m(3, 3)
      m(1, 1) = s(1); m(2, 2) = s(2); m(3, 3) = s(3)
      m(1, 2) = s(4); m(2, 1) = s(4); m(2, 3) = s(5); m(3, 2) = s(5); m(3, 1) = s(6); m(1, 3) = s(6)
   end function sym_to_mat

   !> Symmetric 3x3 matrix -> Voigt 6-vector.
   pure function mat_to_sym(m) result(s)
      real(dp), intent(in) :: m(3, 3)
      real(dp) :: s(6)
      s = [m(1, 1), m(2, 2), m(3, 3), 0.5_dp*(m(1, 2) + m(2, 1)), 0.5_dp*(m(2, 3) + m(3, 2)), 0.5_dp*(m(3, 1) + m(1, 3))]
   end function mat_to_sym

   !> Hyperelastic (total) Cauchy stress from F.
   !>   neo-Hooke     : sigma = mu/J dev(Bb) + K (J - 1) I,             Bb = J^(-2/3) F F^T
   !>   Mooney-Rivlin : sigma = 2/J dev[(C10 + I1b C01) Bb - C01 Bb^2] + K (J - 1) I
   pure subroutine elastic_hyper_stress(el, F, stress)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in)  :: F(3, 3)
      real(dp), intent(out) :: stress(6)
      real(dp) :: J, B(3, 3), Bb(3, 3), T(3, 3), i1, tr, w1, x, lb(3), V(3, 3), ta(3), la
      integer :: i, k
      J = F(1,1)*(F(2,2)*F(3,3) - F(2,3)*F(3,2)) - F(1,2)*(F(2,1)*F(3,3) - F(2,3)*F(3,1)) &
        + F(1,3)*(F(2,1)*F(3,2) - F(2,2)*F(3,1))
      if (J <= 0) then
         stress = 0; return
      end if
      B = matmul(F, transpose(F))
      Bb = B*J**(-2.0_dp/3.0_dp)
      i1 = Bb(1, 1) + Bb(2, 2) + Bb(3, 3)
      select case (el%model)
      case (ELAS_NEO_HOOKE)
         T = el%p(1)*Bb
      case (ELAS_MOONEY)
         T = 2.0_dp*((el%p(1) + i1*el%p(2))*Bb - el%p(2)*matmul(Bb, Bb))
      case (ELAS_OGDEN)  ! spectral decomposition of Bb = sum lb_a^2 n_a n_a
         call eig_sym3(Bb, lb, V)
         lb = sqrt(max(lb, 1.0e-30_dp))
         ta = 0
         do k = 1, 3
            la = (lb(1)**el%p(2*k) + lb(2)**el%p(2*k) + lb(3)**el%p(2*k))/3.0_dp
            ta = ta + 2.0_dp*el%p(2*k - 1)/el%p(2*k)*(lb**el%p(2*k) - la)
         end do
         T = 0
         do k = 1, 3
            T = T + ta(k)*spread(V(:, k), 2, 3)*spread(V(:, k), 1, 3)
         end do
      case default  ! models in I1b only: T = 2 dW/dI1b Bb
         x = i1 - 3.0_dp
         select case (el%model)
         case (ELAS_YEOH)
            w1 = el%p(1) + 2.0_dp*el%p(2)*x + 3.0_dp*el%p(3)*x*x
         case (ELAS_TABULAR)
            w1 = tabular_w1(el, i1)
         case (ELAS_GENT)  ! chain locking: I1b - 3 -> Jm
            w1 = 0.5_dp*el%p(1)/max(1.0_dp - x/el%p(2), 1.0e-4_dp)
         case default  ! Arruda-Boyce
            w1 = 0
            do k = 1, 5
               w1 = w1 + el%p(1)*k*AB_C(k)*i1**(k - 1)/el%p(2)**(2*k - 2)
            end do
         end select
         T = 2.0_dp*w1*Bb
      end select
      tr = (T(1, 1) + T(2, 2) + T(3, 3))/3.0_dp
      do i = 1, 3
         T(i, i) = T(i, i) - tr
      end do
      T = T/J
      do i = 1, 3
         T(i, i) = T(i, i) + el%K*(J - 1.0_dp)
      end do
      stress = mat_to_sym(T)
   end subroutine elastic_hyper_stress

   !> |T|(u) of the master curve: linear interpolation, power trend t_n (u/u_n)^b beyond the last point.
   pure real(dp) function tabular_t(el, u) result(t)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in) :: u
      integer :: lo, hi, mid
      if (u <= el%tu(1)) then
         t = el%tt(1)
      else if (u >= el%tu(el%nt)) then
         t = el%tt(el%nt)*(u/el%tu(el%nt))**el%p(2)
      else
         lo = 1; hi = el%nt
         do while (hi - lo > 1)
            mid = (lo + hi)/2
            if (el%tu(mid) <= u) then
               lo = mid
            else
               hi = mid
            end if
         end do
         t = el%tt(lo) + (el%tt(hi) - el%tt(lo))*(u - el%tu(lo))/(el%tu(hi) - el%tu(lo))
      end if
   end function tabular_t

   !> dW/dI1b of the tabulated hyperelasticity: uniaxial stretch lambda of the branch with lambda^2 + 2/lambda = I1b
   !> (Newton safeguarded by bisection), then T(lambda) / 2(lambda - lambda^-2); E0/6 at I1b = 3.
   pure real(dp) function tabular_w1(el, i1) result(w1)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in) :: i1
      real(dp) :: lam, lo, hi, f, df, nl
      integer :: it
      logical :: tens
      w1 = el%tt(2)/el%tu(2)/6.0_dp
      if (i1 <= 3.0_dp) return
      tens = el%p(1) > 0.0_dp
      if (tens) then
         lo = 1.0_dp; hi = sqrt(i1); lam = hi
      else
         lo = 2.0_dp/i1; hi = 1.0_dp; lam = lo
      end if
      do it = 1, 100
         f = lam*lam + 2.0_dp/lam - i1
         if ((f > 0.0_dp) .eqv. tens) then
            hi = lam
         else
            lo = lam
         end if
         df = 2.0_dp*lam - 2.0_dp/(lam*lam)
         if (df /= 0.0_dp) then
            nl = lam - f/df
         else
            nl = 0.5_dp*(lo + hi)
         end if
         if (.not. (nl > lo .and. nl < hi)) nl = 0.5_dp*(lo + hi)
         if (abs(nl - lam) <= 1.0e-15_dp*max(lam, 1.0_dp)) then
            lam = nl
            exit
         end if
         lam = nl
      end do
      if (abs(lam - 1.0_dp) <= 1.0e-9_dp) return
      ! T and (lambda - lambda^-2) have the sign of the branch: w1 > 0
      w1 = tabular_t(el, abs(lam - 1.0_dp))/(2.0_dp*abs(lam - 1.0_dp/(lam*lam)))
   end function tabular_w1

   !> Eigenvalues w and eigenvectors (columns of V) of a symmetric 3x3 matrix (cyclic Jacobi)
   pure subroutine eig_sym3(A, w, V)
      real(dp), intent(in)  :: A(3, 3)
      real(dp), intent(out) :: w(3), V(3, 3)
      real(dp) :: M(3, 3), th, t, c, s, off, sc, tau, g, h
      integer :: sweep, p, q, r
      M = A
      V = 0; V(1, 1) = 1; V(2, 2) = 1; V(3, 3) = 1
      sc = max(abs(M(1, 1)), abs(M(2, 2)), abs(M(3, 3)), tiny(1.0_dp))
      do sweep = 1, 50
         off = abs(M(1, 2)) + abs(M(1, 3)) + abs(M(2, 3))
         if (off <= 1.0e-15_dp*sc) exit
         do p = 1, 2
            do q = p + 1, 3
               if (abs(M(p, q)) <= 1.0e-300_dp) cycle
               th = (M(q, q) - M(p, p))/(2.0_dp*M(p, q))
               t = sign(1.0_dp, th)/(abs(th) + sqrt(th*th + 1.0_dp))
               c = 1.0_dp/sqrt(t*t + 1.0_dp); s = t*c; tau = s/(1.0_dp + c)
               h = t*M(p, q)
               M(p, p) = M(p, p) - h; M(q, q) = M(q, q) + h; M(p, q) = 0; M(q, p) = 0
               do r = 1, 3
                  if (r == p .or. r == q) cycle
                  g = M(r, p); h = M(r, q)
                  M(r, p) = g - s*(h + g*tau); M(p, r) = M(r, p)
                  M(r, q) = h + s*(g - h*tau); M(q, r) = M(r, q)
               end do
               do r = 1, 3
                  g = V(r, p); h = V(r, q)
                  V(r, p) = g - s*(h + g*tau)
                  V(r, q) = h + s*(g - h*tau)
               end do
            end do
         end do
      end do
      w = [M(1, 1), M(2, 2), M(3, 3)]
   end subroutine eig_sym3

   !> Initial material axes (columns of Q): e1 = axis 1, e2 in the plane (axis 1, vector 2).
   pure function elastic_initial_axes(el) result(Q)
      type(elastic_t), intent(in) :: el
      real(dp) :: Q(3, 3), a(3), b(3), c(3)
      Q = 0; Q(1, 1) = 1; Q(2, 2) = 1; Q(3, 3) = 1
      if (el%model /= ELAS_ORTHOTROPIC) return
      a = el%p(10:12); b = el%p(13:15)
      if (norm2(a) == 0) return
      a = a/norm2(a)
      c = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
      if (norm2(c) == 0) return
      c = c/norm2(c)
      b = [c(2)*a(3) - c(3)*a(2), c(3)*a(1) - c(1)*a(3), c(1)*a(2) - c(2)*a(1)]
      Q(:, 1) = a; Q(:, 2) = b; Q(:, 3) = c
   end function elastic_initial_axes

   !> Orthotropic predictor: in the material frame Q (columns = axes), sigma_m += C : deps_m. Orthotropic elastic
   !> increment in the axes Q (columns = axes 1, 2, 3). Non-orthonormal (skew) frame: projected strains e_l = Q^T e Q,
   !> conjugate stresses s_l = Q^-1 sigma Q^-T, sigma = Q s_l Q^T.
   pure subroutine elastic_ortho_trial(el, Q, deps, stress, skew)
      type(elastic_t), intent(in) :: el
      real(dp), intent(in)    :: Q(3, 3), deps(6)
      real(dp), intent(inout) :: stress(6)
      logical, intent(in), optional :: skew
      real(dp) :: sm(3, 3), em(3, 3), e(6), ds(6), Qi(3, 3)
      if (present(skew)) then
         if (skew) then
            Qi = inv33(Q)
            sm = matmul(Qi, matmul(sym_to_mat(stress), transpose(Qi)))
         else
            sm = matmul(transpose(Q), matmul(sym_to_mat(stress), Q))
         end if
      else
         sm = matmul(transpose(Q), matmul(sym_to_mat(stress), Q))
      end if
      em = matmul(transpose(Q), matmul(sym_to_mat(deps), Q))
      e = mat_to_sym(em)
      e(4:6) = 2.0_dp*e(4:6)  ! engineering shears
      ds = matmul(el%C, e)
      sm = sm + sym_to_mat(ds)
      stress = mat_to_sym(matmul(Q, matmul(sm, transpose(Q))))
   end subroutine elastic_ortho_trial

   !> Inverse of a 3x3 matrix.
   pure function inv33(A) result(B)
      real(dp), intent(in) :: A(3, 3)
      real(dp) :: B(3, 3), d
      B(1, 1) = A(2, 2)*A(3, 3) - A(2, 3)*A(3, 2); B(1, 2) = A(1, 3)*A(3, 2) - A(1, 2)*A(3, 3)
      B(1, 3) = A(1, 2)*A(2, 3) - A(1, 3)*A(2, 2); B(2, 1) = A(2, 3)*A(3, 1) - A(2, 1)*A(3, 3)
      B(2, 2) = A(1, 1)*A(3, 3) - A(1, 3)*A(3, 1); B(2, 3) = A(1, 3)*A(2, 1) - A(1, 1)*A(2, 3)
      B(3, 1) = A(2, 1)*A(3, 2) - A(2, 2)*A(3, 1); B(3, 2) = A(1, 2)*A(3, 1) - A(1, 1)*A(3, 2)
      B(3, 3) = A(1, 1)*A(2, 2) - A(1, 2)*A(2, 1)
      d = A(1, 1)*B(1, 1) + A(1, 2)*B(2, 1) + A(1, 3)*B(3, 1)
      B = B/d
   end function inv33

   !> Inverse of a 6x6 matrix (Gauss-Jordan).
   pure function inv6(A) result(B)
      real(dp), intent(in) :: A(6, 6)
      real(dp) :: B(6, 6), M(6, 12), f
      integer :: i, j, piv
      M(:, 1:6) = A; M(:, 7:12) = 0
      do i = 1, 6
         M(i, 6 + i) = 1
      end do
      do i = 1, 6
         piv = i - 1 + maxloc(abs(M(i:6, i)), dim=1)
         if (piv /= i) M([i, piv], :) = M([piv, i], :)
         M(i, :) = M(i, :)/M(i, i)
         do j = 1, 6
            if (j /= i) then
               f = M(j, i); M(j, :) = M(j, :) - f*M(i, :)
            end if
         end do
      end do
      B = M(:, 7:12)
   end function inv6

end module cobra_mat_elastic

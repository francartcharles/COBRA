!> "Plasticity" modules: hardening H(eps_p) and rate sensitivity R(epsdot_p).
!>
!> The flow stress is the product  sigma_y = H(eps_p) * R(epsdot_p) * Theta(T) (Theta: thermal softening, module
!> cobra_mat_thermal). The generic J2 radial return (cobra_material) only needs these functions and their derivatives:
!> adding a model = adding a "case" here and its declaration on the Python side.
module cobra_mat_plastic
   use cobra_kinds
   implicit none
   private
   public :: hardening_t, rate_t, hardening_init, rate_init, hardening_eval, rate_eval
   public :: HARD_NONE, HARD_PERFECT, HARD_LINEAR, HARD_LUDWIK, HARD_VOCE, HARD_GSELL, HARD_JH2
   public :: HARD_JH1, HARD_JHB, HARD_DP, hard_is_ceramic, HARD_ZA_BCC, HARD_ZA_FCC, za_stress, HARD_TABULAR
   public :: HARD_COOP, coop_stress, coop_softening, MAXP
   public :: RATE_NONE, RATE_JOHNSON_COOK, RATE_COWPER_SYMONDS, RATE_POWER, RATE_JC_POWER

   integer, parameter :: MAXP = 24
   integer, parameter :: TABLE_MAX = 1000  !< max points of the piecewise-linear hardening (TABLE_MAX in materials.py)

   integer, parameter :: HARD_NONE    = 0  !< no plasticity
   integer, parameter :: HARD_PERFECT = 1  !< sy0
   integer, parameter :: HARD_LINEAR  = 2  !< sy0 + H eps
   integer, parameter :: HARD_LUDWIK  = 3  !< A + B eps^n (hardening part of Johnson-Cook)
   integer, parameter :: HARD_VOCE    = 4  !< sy0 + Q (1 - exp(-b eps))
   integer, parameter :: HARD_GSELL   = 5  !< G'Sell-Jonas (polymers): K (1 - exp(-w eps)) exp(h eps^2)
   !> Johnson-Holmquist 2 (ceramics): strength function of the pressure and of the damage
   !>   sigma = sHEL [ s_i - D (s_i - s_f) ],  s_i = A (P* + T*)^N,  s_f = min(B P*^M, SFMAX)
   !>   p = A, B, N, M, sHEL, pHEL, T (hydrostatic tensile strength), SFMAX, D1, D2
   integer, parameter :: HARD_JH2     = 6
   !> Johnson-Holmquist 1 (1992): piecewise linear intact strength in pressure, linear failed strength, sudden failure
   !> (D = 1: failed strength):
   !>   intact  S = S1 (P + T)/(P1 + T) for P < P1,  S1 + (S2 - S1)(P - P1)/(P2 - P1) beyond
   !>   failed  S = min(alpha P, SFMAX)
   !>   eps_f(P) = EPFMIN + (EPFMAX - EPFMIN) min(max((P + T)/(DP1 + T), 0), 1)
   !>   p = S1, P1, S2, P2, T, alpha, SFMAX, EPFMIN, EPFMAX, DP1
   integer, parameter :: HARD_JH1     = 7
   !> Johnson-Holmquist-Beissel (2003): sudden failure (D = 1: failed strength)
   !>   intact  P < Pi: S = Si (P + T)/(Pi + T);  P >= Pi: S = Si + (Simax - Si)[1 - exp(-ai (P - Pi))]
   !>   failed  P < Pf: S = Sf P / Pf          ;  P >= Pf: S = Sf + (Sfmax - Sf)[1 - exp(-af (P - Pf))]
   !>   ai, af (1/Pa): 0 = slope continuity at Pi / Pf: ai = Si / ((Simax - Si)(Pi + T)),
   !>   af = Sf / ((Sfmax - Sf) Pf);  eps_f = D1 ((P + T) / Pn)^D2
   !>   p = Si, Pi, Simax, ai, Sf, Pf, Sfmax, af, T, D1, D2, Pn; p(15), p(16) = ai, af used
   integer, parameter :: HARD_JHB     = 8
   !> Drucker-Prager:  q = min(max(d0 + H eps_p + P tan(beta), 0), qmax)
   !>   p = d0, beta (deg), H, qmax (0: none), psi (dilatancy angle, deg); potential G = q - P tan(psi)
   !>   (psi = 0: no dilatancy, pressure unchanged by the flow; psi = beta: associated)
   integer, parameter :: HARD_DP      = 9
   !> Zerilli-Armstrong (rate and temperature included: rate / softening modules "none"):
   !>   BCC: sigma = C0 + C1 exp(-C3 T + C4 T ln(epsdot/epsdot0)) + C5 eps^n    p = C0, C1, C3, C4, C5, n, epsdot0
   !>   FCC: sigma = C0 + C2 eps^(1/2) exp(-C3 T + C4 T ln(epsdot/epsdot0))     p = C0, C2, C3, C4, epsdot0
   integer, parameter :: HARD_ZA_BCC  = 10
   integer, parameter :: HARD_ZA_FCC  = 11
   !> Piecewise linear: sigma_y(eps_p) interpolated in a table (eps_i, sigma_i), sigma_1 below eps_1, power-law
   !> trend sigma_n (eps_p/eps_n)^b beyond the last point (b: log-log least-squares slope, computed on the Python
   !> side). Record p = R scope, T scope, b, n, eps_1..eps_n, sigma_1..sigma_n; stored as p(1) = sigma_1 (initial
   !> term H0), p(2) = b, p(3:4) = scopes of R and Theta, table in te / ts.
   integer, parameter :: HARD_TABULAR = 12
   !> Cooperative model of the yield stress of amorphous polymers (Richeton, Ahzi, Daridon, Remond, Polymer 46 (2005)
   !> 6035; rate and temperature included: rate / softening modules "none"), uniaxial yield stress
   !>   T < Tg : sy = si(0) - m T + (2 kB T / V) asinh[(epsdot / epsdot*)^(1/n)],  epsdot* = epsdot0 exp(-dHb / (R T))
   !>   (the k of the paper in the Arrhenius term is the gas constant R, dHb in J/mol; kB Boltzmann in 2 kB T / V)
   !>   T >= Tg: sy = (2 kB T / V) asinh[(epsdot / epsdot*)^(1/n)],
   !>            epsdot* = epsdot0 exp(-dHb / (R Tg)) exp(ln 10 c1 (T - Tg) / (c2 + T - Tg))
   !> times the strain softening M(eps_p) = alpha exp(beta eps_p) + gamma exp(delta eps_p) (Francart 2017; 1 when
   !> alpha = 1, gamma = 0); the hyperelastic network in parallel (total stress) is the category CAT_NETWORK of
   !> cobra_material (M also applied to it).
   !>   p = si0, m, V, n, epsdot0, dHb, Tg, c1, c2, alpha, beta, gamma, delta (former format: + mu_R, N0, kN, TN)
   integer, parameter :: HARD_COOP    = 13

   integer, parameter :: RATE_NONE           = 0
   integer, parameter :: RATE_JOHNSON_COOK   = 1  !< 1 + C ln(epsdot/epsdot0) (if epsdot > epsdot0)
   integer, parameter :: RATE_COWPER_SYMONDS = 2  !< 1 + (epsdot/D)^(1/p)
   integer, parameter :: RATE_POWER          = 3  !< (epsdot/epsdot0)^m (if epsdot > epsdot0)
   !> Johnson-Cook + power law: 1 + C ln(x) + q x^p, x = epsdot/epsdot0 (log term only for x > 1); p = C, q, p, epsdot0
   integer, parameter :: RATE_JC_POWER       = 4

   !> Hardening model: code and parameters.
   type :: hardening_t
      integer  :: model = HARD_NONE
      real(dp) :: p(MAXP) = 0
      integer  :: nt = 0  !< number of points of the piecewise-linear table
      real(dp) :: te(TABLE_MAX) = 0, ts(TABLE_MAX) = 0  !< plastic strains and yield stresses of the table
   end type hardening_t

   !> Rate sensitivity model: code and parameters.
   type :: rate_t
      integer  :: model = RATE_NONE
      real(dp) :: p(MAXP) = 0
   end type rate_t

contains

   !> Initialise the hardening model from its code and np parameters p.
   subroutine hardening_init(h, model, np, p)
      type(hardening_t), intent(inout) :: h
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      integer, parameter :: NREQ(0:13) = [0, 1, 2, 3, 3, 3, 10, 10, 12, 5, 7, 5, 6, 13]
      integer :: n, i
      if (model < 0 .or. model > 13) error stop 'Unknown hardening model'
      if (np < NREQ(model)) error stop 'Hardening: not enough parameters'
      h%model = model
      if (model == HARD_TABULAR) then  ! R scope, T scope, b, n, eps(1:n), sigma(1:n)
         n = nint(p(4))
         if (n < 1 .or. n > TABLE_MAX) error stop 'Piecewise-linear hardening: 1 to TABLE_MAX points required'
         if (np < 4 + 2*n) error stop 'Piecewise-linear hardening: table incomplete'
         h%nt = n
         h%te(1:n) = p(5:4 + n); h%ts(1:n) = p(5 + n:4 + 2*n)
         if (h%te(1) < 0.0_dp) error stop 'Piecewise-linear hardening: eps_p >= 0 required'
         do i = 2, n
            if (h%te(i) <= h%te(i - 1)) error stop 'Piecewise-linear hardening: eps_p strictly increasing required'
         end do
         if (any(h%ts(1:n) <= 0.0_dp)) error stop 'Piecewise-linear hardening: sigma_y > 0 required'
         h%p(1) = h%ts(1); h%p(2) = p(3); h%p(3) = p(1); h%p(4) = p(2)
         return
      end if
      h%p(1:np) = p(1:np)
      if (model == HARD_COOP) then
         if (p(3) <= 0 .or. p(4) <= 0 .or. p(5) <= 0 .or. p(6) < 0 .or. p(7) <= 0) &
            error stop 'Cooperative yield: V, n, epsdot0, Tg > 0 and dHb >= 0 required'
         if (p(8) <= 0 .or. p(9) <= 0) error stop 'Cooperative yield: WLF c1, c2 > 0 required'
      end if
      if (model == HARD_JH1) then
         if (p(2) <= -p(5) .or. p(4) <= p(2)) error stop 'JH-1: P1 > -T and P2 > P1 required'
      else if (model == HARD_JHB) then
         if (p(1) <= 0 .or. p(3) <= p(1)) error stop 'JHB: 0 < sigma_i < sigma_i max required'
         if (p(5) <= 0 .or. p(7) <= p(5)) error stop 'JHB: 0 < sigma_f < sigma_f max required'
         if (p(2) + p(9) <= 0 .or. p(6) <= 0 .or. p(12) <= 0) error stop 'JHB: Pi + T > 0, Pf > 0, Pn > 0 required'
         h%p(15) = p(4); h%p(16) = p(8)
         if (h%p(15) <= 0) h%p(15) = p(1)/((p(3) - p(1))*(p(2) + p(9)))
         if (h%p(16) <= 0) h%p(16) = p(5)/((p(7) - p(5))*p(6))
      end if
   end subroutine hardening_init

   !> Initialise the rate sensitivity model from its code and np parameters p.
   subroutine rate_init(r, model, np, p)
      type(rate_t), intent(inout) :: r
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      integer, parameter :: NREQ(0:4) = [0, 2, 2, 2, 4]
      if (model < 0 .or. model > 4) error stop 'Unknown rate sensitivity model'
      if (np < NREQ(model)) error stop 'Rate: not enough parameters'
      r%model = model
      r%p(1:np) = p(1:np)
      if (model == RATE_JC_POWER) then
         if (p(4) <= 0.0_dp) error stop 'Rate (JC + power law): epsdot0 > 0 required'
         if (p(3) < 0.0_dp) error stop 'Rate (JC + power law): exponent p >= 0 required'
         if (p(2) < 0.0_dp) error stop 'Rate (JC + power law): coefficient q >= 0 required'
      end if
   end subroutine rate_init

   !> H(e) and dH/de
   !> p: pressure (positive in compression), dmg: damage (JH-2)
   pure subroutine hardening_eval(hd, e_in, p, dmg, hv, dhv)
      type(hardening_t), intent(in) :: hd
      real(dp), intent(in)  :: e_in, p, dmg
      real(dp), intent(out) :: hv, dhv
      real(dp) :: e, en, ex, eh, ps, ts, si, sf
      integer  :: lo, hi, mid
      select case (hd%model)
      case (HARD_TABULAR)  ! table te / ts, p(2) = trend exponent b
         if (hd%nt == 1 .or. e_in <= hd%te(1)) then
            hv = hd%ts(1); dhv = 0
         else if (e_in >= hd%te(hd%nt)) then
            if (hd%te(hd%nt) <= 0.0_dp) then
               hv = hd%ts(hd%nt); dhv = 0
            else
               hv = hd%ts(hd%nt)*(e_in/hd%te(hd%nt))**hd%p(2)
               dhv = hd%p(2)*hv/e_in
            end if
         else  ! bisection: te(lo) <= e < te(hi)
            lo = 1; hi = hd%nt
            do while (hi - lo > 1)
               mid = (lo + hi)/2
               if (hd%te(mid) <= e_in) then
                  lo = mid
               else
                  hi = mid
               end if
            end do
            dhv = (hd%ts(hi) - hd%ts(lo))/(hd%te(hi) - hd%te(lo))
            hv = hd%ts(lo) + dhv*(e_in - hd%te(lo))
         end if
      case (HARD_PERFECT)
         hv = hd%p(1); dhv = 0
      case (HARD_LINEAR)
         hv = hd%p(1) + hd%p(2)*e_in; dhv = hd%p(2)
      case (HARD_LUDWIK)
         e = max(e_in, 1.0e-12_dp)
         en = exp(hd%p(3)*log(e))  ! e**n with a single transcendental call
         hv = hd%p(1) + hd%p(2)*en
         dhv = hd%p(2)*hd%p(3)*en/e
      case (HARD_VOCE)
         ex = exp(-hd%p(3)*e_in)
         hv = hd%p(1) + hd%p(2)*(1.0_dp - ex)
         dhv = hd%p(2)*hd%p(3)*ex
      case (HARD_GSELL)  ! p = K, w, h
         ex = exp(-hd%p(2)*e_in)
         eh = exp(hd%p(3)*e_in*e_in)
         hv = hd%p(1)*(1.0_dp - ex)*eh
         dhv = hd%p(1)*(hd%p(2)*ex*eh + (1.0_dp - ex)*2.0_dp*hd%p(3)*e_in*eh)
      case (HARD_JH2)  ! p = A, B, N, M, sHEL, pHEL, T, SFMAX, D1, D2
         ps = p/hd%p(6); ts = hd%p(7)/hd%p(6)
         si = 0
         if (ps + ts > 0) si = hd%p(1)*(ps + ts)**hd%p(3)
         sf = 0
         if (ps > 0) sf = min(hd%p(2)*ps**hd%p(4), hd%p(8))
         hv = hd%p(5)*max(si - min(max(dmg, 0.0_dp), 1.0_dp)*(si - sf), 0.0_dp)
         dhv = 0
      case (HARD_JH1)  ! p = S1, P1, S2, P2, T, alpha, SFMAX, ...
         if (dmg >= 1.0_dp) then
            hv = 0
            if (p > 0) hv = min(hd%p(6)*p, hd%p(7))
         else if (p < hd%p(2)) then
            hv = max(hd%p(1)*(p + hd%p(5))/(hd%p(2) + hd%p(5)), 0.0_dp)
         else
            hv = hd%p(1) + (hd%p(3) - hd%p(1))*(p - hd%p(2))/(hd%p(4) - hd%p(2))
         end if
         dhv = 0
      case (HARD_JHB)  ! p = Si, Pi, Simax, ai, Sf, Pf, Sfmax, af, T, D1, D2, Pn
         if (dmg >= 1.0_dp) then
            if (p <= 0) then
               hv = 0
            else if (p < hd%p(6)) then
               hv = hd%p(5)*p/hd%p(6)
            else
               hv = hd%p(5) + (hd%p(7) - hd%p(5))*(1.0_dp - exp(-hd%p(16)*(p - hd%p(6))))
            end if
         else if (p < hd%p(2)) then
            hv = max(hd%p(1)*(p + hd%p(9))/(hd%p(2) + hd%p(9)), 0.0_dp)
         else
            hv = hd%p(1) + (hd%p(3) - hd%p(1))*(1.0_dp - exp(-hd%p(15)*(p - hd%p(2))))
         end if
         dhv = 0
      case (HARD_DP)  ! p = d0, beta (deg), H, qmax
         hv = max(hd%p(1) + hd%p(3)*e_in + p*tan(hd%p(2)*3.141592653589793_dp/180.0_dp), 0.0_dp)
         dhv = hd%p(3)
         if (hv <= 0.0_dp) dhv = 0
         if (hd%p(4) > 0 .and. hv > hd%p(4)) then
            hv = hd%p(4); dhv = 0
         end if
      case default
         hv = huge(1.0_dp); dhv = 0
      end select
   end subroutine hardening_eval

   !> Zerilli-Armstrong: flow stress and derivatives with respect to eps and to the rate
   pure subroutine za_stress(hd, e_in, rate, T, sy, dse, dsr)
      type(hardening_t), intent(in) :: hd
      real(dp), intent(in)  :: e_in, rate, T
      real(dp), intent(out) :: sy, dse, dsr
      real(dp) :: e, x, ex, r0
      e = max(e_in, 1.0e-12_dp)
      if (hd%model == HARD_ZA_BCC) then  ! C0, C1, C3, C4, C5, n, epsdot0
         r0 = hd%p(7)
         x = max(rate/r0, 1.0e-6_dp)
         ex = exp(-hd%p(3)*T + hd%p(4)*T*log(x))
         sy = hd%p(1) + hd%p(2)*ex + hd%p(5)*e**hd%p(6)
         dse = hd%p(5)*hd%p(6)*e**(hd%p(6) - 1.0_dp)
         dsr = 0
         if (rate/r0 > 1.0e-6_dp) dsr = hd%p(2)*ex*hd%p(4)*T/rate
      else  ! C0, C2, C3, C4, epsdot0
         r0 = hd%p(5)
         x = max(rate/r0, 1.0e-6_dp)
         ex = exp(-hd%p(3)*T + hd%p(4)*T*log(x))
         sy = hd%p(1) + hd%p(2)*sqrt(e)*ex
         dse = 0.5_dp*hd%p(2)*ex/sqrt(e)
         dsr = 0
         if (rate/r0 > 1.0e-6_dp) dsr = hd%p(2)*sqrt(e)*ex*hd%p(4)*T/rate
      end if
   end subroutine za_stress

   !> Cooperative yield stress of amorphous polymers (before the softening M) and derivative with respect to the
   !> plastic strain rate.
   pure subroutine coop_base(hd, rate, T, sy, dsr)
      type(hardening_t), intent(in) :: hd
      real(dp), intent(in)  :: rate, T
      real(dp), intent(out) :: sy, dsr
      real(dp), parameter :: KB = 1.380649e-23_dp, RG = 8.314462618_dp
      real(dp) :: Tk, rstar, si, a, x, r, dT
      Tk = max(T, 1.0_dp)
      if (Tk < hd%p(7)) then
         rstar = hd%p(5)*exp(-hd%p(6)/(RG*Tk))
         si = max(hd%p(1) - hd%p(2)*Tk, 0.0_dp)
      else
         dT = Tk - hd%p(7)
         rstar = hd%p(5)*exp(-hd%p(6)/(RG*hd%p(7)))*exp(log(10.0_dp)*hd%p(8)*dT/(hd%p(9) + dT))
         si = 0
      end if
      a = 2.0_dp*KB*Tk/hd%p(3)
      r = max(rate, 1.0e-12_dp*rstar)
      x = (r/rstar)**(1.0_dp/hd%p(4))
      sy = si + a*asinh(x)
      dsr = a*x/(hd%p(4)*r*sqrt(1.0_dp + x*x))
   end subroutine coop_base

   !> Strain softening M(eps_p) = alpha exp(beta eps) + gamma exp(delta eps) and its derivative.
   pure subroutine coop_softening(hd, e, M, dM)
      type(hardening_t), intent(in) :: hd
      real(dp), intent(in)  :: e
      real(dp), intent(out) :: M, dM
      real(dp) :: x1, x2
      x1 = hd%p(10)*exp(hd%p(11)*e); x2 = hd%p(12)*exp(hd%p(13)*e)
      M = x1 + x2
      dM = hd%p(11)*x1 + hd%p(13)*x2
   end subroutine coop_softening

   !> Cooperative yield stress with softening: sy(eps, rate, T), derivatives with respect to eps and to the rate.
   pure subroutine coop_stress(hd, e, rate, T, sy, dse, dsr)
      type(hardening_t), intent(in) :: hd
      real(dp), intent(in)  :: e, rate, T
      real(dp), intent(out) :: sy, dse, dsr
      real(dp) :: s0, d0, M, dM
      call coop_base(hd, rate, T, s0, d0)
      call coop_softening(hd, max(e, 0.0_dp), M, dM)
      sy = s0*M; dse = s0*dM; dsr = d0*M
   end subroutine coop_stress

   !> Pressure-dependent strength (ceramics, geomaterials)
   pure logical function hard_is_ceramic(hd)
      type(hardening_t), intent(in) :: hd
      hard_is_ceramic = hd%model == HARD_JH2 .or. hd%model == HARD_JH1 .or. hd%model == HARD_JHB &
                        .or. hd%model == HARD_DP
   end function hard_is_ceramic

   !> R(rate) and dR/drate (rate = equivalent plastic strain rate)
   pure subroutine rate_eval(r, rate, R_, dR)
      type(rate_t), intent(in) :: r
      real(dp), intent(in)  :: rate
      real(dp), intent(out) :: R_, dR
      real(dp) :: x
      R_ = 1.0_dp; dR = 0.0_dp
      if (rate <= 0.0_dp) return
      select case (r%model)
      case (RATE_JOHNSON_COOK)
         x = rate/r%p(2)
         if (x > 1.0_dp) then
            R_ = 1.0_dp + r%p(1)*log(x)
            dR = r%p(1)/rate
         end if
      case (RATE_COWPER_SYMONDS)
         x = (rate/r%p(1))**(1.0_dp/r%p(2))
         R_ = 1.0_dp + x
         dR = x/(r%p(2)*rate)
      case (RATE_POWER)  ! p = m, epsdot0
         x = rate/r%p(2)
         if (x > 1.0_dp) then
            R_ = x**r%p(1)
            dR = r%p(1)*R_/rate
         end if
      case (RATE_JC_POWER)  ! p = C, q, p, epsdot0: 1 + C ln(x) (x > 1) + q x^p
         x = rate/r%p(4)
         R_ = 1.0_dp + r%p(2)*x**r%p(3)
         dR = r%p(2)*r%p(3)*x**r%p(3)/rate
         if (x > 1.0_dp) then
            R_ = R_ + r%p(1)*log(x)
            dR = dR + r%p(1)/rate
         end if
      end select
   end subroutine rate_eval

end module cobra_mat_plastic

!> "Equation of state" module: pressure as a function of the compression mu = rho/rho0 - 1 (and of the internal
!> energy E per unit initial volume for Mie-Grueneisen).
!>   NONE       : incremental elastic pressure (bulk modulus of the elasticity)
!>   POLYNOMIAL : P = K1 mu + K2 mu^2 + K3 mu^3 in compression, K1 mu in tension, limited in tension to -T (T > 0)
!>                - ceramics (JH-2), etc.
!>   GRUNEISEN  : Mie-Grueneisen, Hugoniot reference Us = C0 + S1 Up + S2 Up^2/Us + S3 Up^3/Us^2
!>                (LS-DYNA *EOS_GRUNEISEN form):
!>       compression  P = rho0 C0^2 mu [1 + (1 - g0/2) mu - a/2 mu^2]
!>                        / [1 - (S1 - 1) mu - S2 mu^2/(mu+1) - S3 mu^3/(mu+1)^2]^2  + (g0 + a mu) E
!>       tension      P = rho0 C0^2 mu + (g0 + a mu) E
!>       p = C0, S1, S2, S3, gamma0, a, T (tensile pressure limit, 0 = none)
module cobra_mat_eos
   use cobra_kinds
   implicit none
   private
   public :: eos_t, EOS_NONE, EOS_POLYNOMIAL, EOS_GRUNEISEN, eos_init, eos_pressure, eos_bulk
   public :: eos_split

   integer, parameter :: EOS_NONE = 0, EOS_POLYNOMIAL = 1, EOS_GRUNEISEN = 2

   !> Equation of state: model code and parameters.
   type :: eos_t
      integer  :: model = EOS_NONE
      real(dp) :: p(8) = 0
      real(dp) :: rho0 = 0  !< reference density (Grueneisen)
   end type eos_t

contains

   !> Initialise the equation of state from its model code and np parameters p.
   subroutine eos_init(e, model, np, p)
      type(eos_t), intent(inout) :: e
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      if (model < 0 .or. model > 2) error stop 'Unknown equation of state'
      if (model == EOS_POLYNOMIAL .and. np < 4) error stop 'Polynomial EOS: 4 parameters (K1, K2, K3, T)'
      if (model == EOS_GRUNEISEN .and. np < 7) &
         error stop 'Mie-Gruneisen EOS: 7 parameters (C0, S1, S2, S3, gamma0, a, T)'
      if (model == EOS_GRUNEISEN .and. p(1) <= 0) error stop 'Mie-Gruneisen EOS: C0 must be > 0'
      e%model = model
      e%p(1:np) = p(1:np)
   end subroutine eos_init

   !> P(mu, E) = A(mu) + B(mu) E  (B = 0 except Mie-Grueneisen), without the tensile limit
   pure subroutine eos_split(e, mu, A, B)
      type(eos_t), intent(in) :: e
      real(dp), intent(in)  :: mu
      real(dp), intent(out) :: A, B
      real(dp) :: rc2, den, g0, aa
      B = 0
      select case (e%model)
      case (EOS_POLYNOMIAL)
         if (mu >= 0) then
            A = e%p(1)*mu + e%p(2)*mu*mu + e%p(3)*mu**3
         else
            A = e%p(1)*mu
         end if
      case (EOS_GRUNEISEN)
         rc2 = e%rho0*e%p(1)**2; g0 = e%p(5); aa = e%p(6)
         if (mu > 0) then
            den = 1.0_dp - (e%p(2) - 1.0_dp)*mu - e%p(3)*mu*mu/(mu + 1.0_dp) - e%p(4)*mu**3/(mu + 1.0_dp)**2
            den = max(den, 1.0e-3_dp)  ! beyond the compression limit of the Hugoniot
            A = rc2*mu*(1.0_dp + (1.0_dp - 0.5_dp*g0)*mu - 0.5_dp*aa*mu*mu)/den**2
         else
            A = rc2*mu
         end if
         B = g0 + aa*mu
      case default
         A = 0
      end select
   end subroutine eos_split

   !> Pressure P(mu, E) with the tensile limit -T applied.
   pure real(dp) function eos_pressure(e, mu, en) result(pr)
      type(eos_t), intent(in) :: e
      real(dp), intent(in) :: mu, en
      real(dp) :: A, B, T
      call eos_split(e, mu, A, B)
      pr = A + B*en
      T = e%p(4)
      if (e%model == EOS_GRUNEISEN) T = e%p(7)
      if (T > 0) pr = max(pr, -T)
   end function eos_pressure

   !> Tangent modulus (1 + mu) dP/dmu, for the wave speed (E fixed).
   pure real(dp) function eos_bulk(e, mu, en) result(k)
      type(eos_t), intent(in) :: e
      real(dp), intent(in) :: mu, en
      real(dp) :: h, a1, b1, a2, b2
      h = 1.0e-4_dp
      call eos_split(e, mu + h, a1, b1)
      call eos_split(e, mu - h, a2, b2)
      k = max((1.0_dp + mu)*((a1 + b1*en) - (a2 + b2*en))/(2*h), 0.0_dp)
   end function eos_bulk

end module cobra_mat_eos

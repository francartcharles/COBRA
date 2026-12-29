!> "Thermal" modules: softening Theta(T) and heating (temperature change).
module cobra_mat_thermal
   use cobra_kinds
   use cobra_mat_elastic, only: modulus_temp_factor
   implicit none
   private
   public :: softening_t, heating_t, softening_init, heating_init, softening_eval, heating_increment
   public :: SOFT_NONE, SOFT_JOHNSON_COOK, SOFT_JC_MODIFIED, SOFT_MODULUS, HEAT_NONE, HEAT_ADIABATIC

   integer, parameter :: MAXP = 8

   integer, parameter :: SOFT_NONE         = 0
   integer, parameter :: SOFT_JOHNSON_COOK = 1  !< 1 - T*^m, T* = (T - Tref)/(Tmelt - Tref)
   integer, parameter :: SOFT_POWER        = 2  !< (T/Tref)^(-m), 0 beyond Tmelt (Tmelt <= 0: none)
   integer, parameter :: SOFT_JC_MODIFIED  = 3  !< modified Johnson-Cook (1 - T*)^m
   !> E(T)/E0 = 1 - T/Tm exp[theta* (1 - Tm/T)] (p = theta*, Tm)
   integer, parameter :: SOFT_MODULUS      = 4

   integer, parameter :: HEAT_NONE      = 0
   integer, parameter :: HEAT_ADIABATIC = 1  !< dT = chi sigma_y deps_p / (rho Cp)

   !> Thermal softening model: code and parameters.
   type :: softening_t
      integer  :: model = SOFT_NONE
      real(dp) :: p(MAXP) = 0
   end type softening_t

   !> Heating model: code and parameters.
   type :: heating_t
      integer  :: model = HEAT_NONE
      real(dp) :: p(MAXP) = 0
   end type heating_t

contains

   !> Initialise the softening model from its code and np parameters p.
   subroutine softening_init(s, model, np, p)
      type(softening_t), intent(inout) :: s
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      integer, parameter :: NREQ(0:4) = [0, 3, 3, 3, 2]
      if (model < 0 .or. model > 4) error stop 'Unknown thermal softening model'
      if (model == SOFT_MODULUS) then
         if (np >= 2) then
            if (p(2) <= 0.0_dp) error stop 'Softening E(T)/E0: melting temperature Tm > 0 required'
         end if
      end if
      if (np < NREQ(model)) error stop 'Softening: not enough parameters'
      if (model == SOFT_JOHNSON_COOK .or. model == SOFT_JC_MODIFIED) then
         if (p(3) <= p(2)) error stop 'Softening (Johnson-Cook): melting temperature Tmelt > Tref required'
      end if
      s%model = model
      s%p(1:np) = p(1:np)
   end subroutine softening_init

   !> Initialise the heating model from its code and np parameters p.
   subroutine heating_init(h, model, np, p)
      type(heating_t), intent(inout) :: h
      integer,  intent(in) :: model, np
      real(dp), intent(in) :: p(:)
      integer, parameter :: NREQ(0:1) = [0, 2]
      if (model < 0 .or. model > 1) error stop 'Unknown heating model'
      if (np < NREQ(model)) error stop 'Heating: not enough parameters'
      h%model = model
      h%p(1:np) = p(1:np)
   end subroutine heating_init

   !> Softening factor Theta(T) in [0, 1]
   pure real(dp) function softening_eval(s, T) result(theta)
      type(softening_t), intent(in) :: s
      real(dp), intent(in) :: T
      real(dp) :: th
      select case (s%model)
      case (SOFT_JOHNSON_COOK)  ! p = m, Tref, Tmelt
         th = min(max((T - s%p(2))/(s%p(3) - s%p(2)), 0.0_dp), 1.0_dp)
         theta = 1.0_dp - th**s%p(1)
      case (SOFT_JC_MODIFIED)  ! p = m, Tref, Tmelt: (1 - T*)^m
         th = min(max((T - s%p(2))/(s%p(3) - s%p(2)), 0.0_dp), 1.0_dp)
         theta = (1.0_dp - th)**s%p(1)
      case (SOFT_MODULUS)  ! p = theta*, Tm: E(T)/E0
         theta = modulus_temp_factor(s%p(2), s%p(1), T)
      case (SOFT_POWER)  ! p = m, Tref, Tmelt
         theta = (max(T, 1.0e-6_dp)/s%p(2))**(-s%p(1))
         if (s%p(3) > 0 .and. T >= s%p(3)) theta = 0
      case default
         theta = 1.0_dp
      end select
   end function softening_eval

   !> Temperature change due to a plastic increment dgam under sigma_y
   pure real(dp) function heating_increment(h, sy, dgam, rho) result(dT)
      type(heating_t), intent(in) :: h
      real(dp), intent(in) :: sy, dgam, rho
      select case (h%model)
      case (HEAT_ADIABATIC)  ! p = Cp, chi
         dT = h%p(2)*sy*dgam/(rho*h%p(1))
      case default
         dT = 0.0_dp
      end select
   end function heating_increment

end module cobra_mat_thermal

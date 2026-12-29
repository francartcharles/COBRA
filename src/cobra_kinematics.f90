!> Kinematic tools shared by all the elements: strain rate, objective rotation, bulk viscosity, critical time
!> step.
module cobra_kinematics
   use cobra_kinds
   implicit none
   private
   public :: strain_increment_and_rotation, rotate_voigt, bulk_viscosity, crit_dt, inv3, eff_wave_modulus

contains

   !> Effective wave modulus (K + 4/3 G) estimated from the response of the law over the step, for the VUMATs:
   !> 3K = dp/(deps_v / 1) ... K = d(sigma_m)/d(eps_v), 2G = ds:de / de:de. A law that stiffens (polynomial equation
   !> of state in compression: JH-2, Mie-Grueneisen...) has a wave speed much higher than the initial elastic one: the
   !> critical time step must account for it, otherwise the integration becomes unstable (energy creation). Smoothed
   !> value: decreasing maximum (5 % per step) towards the elastic modulus wel, never below; capped at 1000 wel.
   pure real(dp) function eff_wave_modulus(sold, snew, deps, mprev, wel) result(m)
      real(dp), intent(in) :: sold(6), snew(6), deps(6), mprev, wel
      real(dp) :: dv, dsm, bk, gm, num, den, dem
      integer :: i
      dv = deps(1) + deps(2) + deps(3)
      dsm = (snew(1) + snew(2) + snew(3) - sold(1) - sold(2) - sold(3))/3.0_dp
      bk = 0
      if (abs(dv) > 1.0e-6_dp) bk = max(dsm/dv, 0.0_dp)
      dem = dv/3.0_dp
      num = 0; den = 0
      do i = 1, 3
         num = num + (snew(i) - sold(i) - dsm)*(deps(i) - dem)
         den = den + (deps(i) - dem)**2
      end do
      do i = 4, 6
         num = num + 2.0_dp*(snew(i) - sold(i))*deps(i)
         den = den + 2.0_dp*deps(i)**2
      end do
      gm = 0
      if (den > 1.0e-12_dp) gm = max(num/(2.0_dp*den), 0.0_dp)
      m = min(bk + 4.0_dp/3.0_dp*gm, 1000.0_dp*wel)
      m = max(m, wel + 0.95_dp*(max(mprev, wel) - wel), wel)
   end function eff_wave_modulus

   !> From the velocity gradient L (at mid-step):
   !>   deps = sym(L)*dt  (tensorial Voigt 11,22,33,12,23,31)
   !>   R    = Hughes-Winget incremental rotation (I - W dt/2)^-1 (I + W dt/2)
   pure subroutine strain_increment_and_rotation(L, dt, deps, R, trd)
      real(dp), intent(in)  :: L(3, 3), dt
      real(dp), intent(out) :: deps(6), R(3, 3), trd
      real(dp) :: W(3, 3), Am(3, 3), Ap(3, 3), Ainv(3, 3), det
      integer :: i
      deps(1) = L(1,1)*dt
      deps(2) = L(2,2)*dt
      deps(3) = L(3,3)*dt
      deps(4) = 0.5_dp*(L(1,2) + L(2,1))*dt
      deps(5) = 0.5_dp*(L(2,3) + L(3,2))*dt
      deps(6) = 0.5_dp*(L(3,1) + L(1,3))*dt
      trd = L(1,1) + L(2,2) + L(3,3)
      W = 0.5_dp*(L - transpose(L))*dt
      Am = -0.5_dp*W; Ap = 0.5_dp*W
      do i = 1, 3
         Am(i,i) = Am(i,i) + 1.0_dp
         Ap(i,i) = Ap(i,i) + 1.0_dp
      end do
      call inv3(Am, Ainv, det)
      R = matmul(Ainv, Ap)
   end subroutine strain_increment_and_rotation

   !> s <- R s R^T for a symmetric tensor in Voigt notation.
   pure subroutine rotate_voigt(s, R)
      real(dp), intent(inout) :: s(6)
      real(dp), intent(in)    :: R(3, 3)
      real(dp) :: S3(3, 3), T(3, 3)
      S3(1,1) = s(1); S3(2,2) = s(2); S3(3,3) = s(3)
      S3(1,2) = s(4); S3(2,1) = s(4)
      S3(2,3) = s(5); S3(3,2) = s(5)
      S3(3,1) = s(6); S3(1,3) = s(6)
      T = matmul(R, matmul(S3, transpose(R)))
      s = [T(1,1), T(2,2), T(3,3), T(1,2), T(2,3), T(3,1)]
   end subroutine rotate_voigt

   !> Bulk viscosity pressure (classical linear + quadratic form):
   !>   q = b1 rho c Le (-trd)  +  rho (b2 Le min(trd,0))^2
   !> q > 0 in compression; it is added to the pressure: sigma_eff = sigma - q I.
   pure real(dp) function bulk_viscosity(rho, c, le, trd, b1, b2)
      real(dp), intent(in) :: rho, c, le, trd, b1, b2
      real(dp) :: tc
      tc = min(trd, 0.0_dp)
      bulk_viscosity = -b1*rho*c*le*trd + rho*(b2*le*tc)**2
   end function bulk_viscosity

   !> Critical time step of an element, reduced by the bulk viscosity:
   !>   dt = Le / c * (sqrt(1 + xi^2) - xi),  xi = b1 - b2^2 Le/c min(trd,0)
   pure real(dp) function crit_dt(le, c, trd, b1, b2)
      real(dp), intent(in) :: le, c, trd, b1, b2
      real(dp) :: xi
      xi = b1 - b2*b2*le/c*min(trd, 0.0_dp)
      crit_dt = le/c*(sqrt(1.0_dp + xi*xi) - xi)
   end function crit_dt

   !> Inverse Ainv and determinant det of a 3x3 matrix A (Ainv = 0 if A is singular).
   pure subroutine inv3(A, Ainv, det)
      real(dp), intent(in)  :: A(3, 3)
      real(dp), intent(out) :: Ainv(3, 3), det
      Ainv(1,1) =   A(2,2)*A(3,3) - A(2,3)*A(3,2)
      Ainv(1,2) = -(A(1,2)*A(3,3) - A(1,3)*A(3,2))
      Ainv(1,3) =   A(1,2)*A(2,3) - A(1,3)*A(2,2)
      Ainv(2,1) = -(A(2,1)*A(3,3) - A(2,3)*A(3,1))
      Ainv(2,2) =   A(1,1)*A(3,3) - A(1,3)*A(3,1)
      Ainv(2,3) = -(A(1,1)*A(2,3) - A(1,3)*A(2,1))
      Ainv(3,1) =   A(2,1)*A(3,2) - A(2,2)*A(3,1)
      Ainv(3,2) = -(A(1,1)*A(3,2) - A(1,2)*A(3,1))
      Ainv(3,3) =   A(1,1)*A(2,2) - A(1,2)*A(2,1)
      det = A(1,1)*Ainv(1,1) + A(1,2)*Ainv(2,1) + A(1,3)*Ainv(3,1)
      if (det /= 0.0_dp) then
         Ainv = Ainv/det
      else
         Ainv = 0
      end if
   end subroutine inv3

end module cobra_kinematics

!> External loads and time amplitudes.
!>
!> - Amplitude: table (t, a) interpolated linearly, constant value outside the interval (analytic functions are
!>   sampled into a table by the Python interface).
!> - Pressure: on faces (quadrangles or triangles) oriented outwards of their element; follower load recomputed
!>   at each step on the current geometry: f_node = -p a(t) S / nn, S = outward area vector (p > 0: compression of
!>   the surface). The face of an eroded element no longer receives pressure.
!> - Surface traction: same support as the pressure, force t a(t) |S| along a fixed direction (unit vector);
!>   only the area follows the current geometry.
!> - Concentrated force: vector per node multiplied by a(t); variant "vectors per node" (moment distributed as a
!>   couple of forces); gravity: f = m_node g a(t).
module cobra_loads
   use cobra_kinds
   implicit none
   private
   public :: amplitude_t, pload_t, cload_t, amp_value, pressure_forces, nodal_forces

   !> Tabulated amplitude: times t and values a.
   type :: amplitude_t
      integer :: n = 0
      real(dp), allocatable :: t(:), a(:)
   end type amplitude_t

   !> Pressure or surface traction on a set of faces.
   type :: pload_t
      integer  :: nf = 0, amp = 0  !< amp = 0: constant amplitude 1
      real(dp) :: p = 0
      integer  :: mode = 0  !< 0: pressure (follower normal), 1: traction (fixed direction)
      real(dp) :: dir(3) = 0  !< unit direction of the traction
      integer(ip), allocatable :: fn(:, :)  !< (4, nf) nodes (fn(4) = 0: triangle)
      integer(ip), allocatable :: own(:, :)  !< (2, nf) block, element (original index)
      real(dp), allocatable :: fac(:)  !< (nf) spatial amplitude of each face (1 by default)
   end type pload_t

   !> Concentrated force, distributed vectors or gravity on a set of nodes.
   type :: cload_t
      integer  :: nn = 0, amp = 0
      integer  :: mode = 0  !< 0: same f on each node, 1: fv per node,
                                                 !< 2: gravity (f = acceleration, multiplied by the mass)
      real(dp) :: f(3) = 0
      real(dp), allocatable :: fv(:, :)  !< (3, nn) mode 1
      integer(ip), allocatable :: nodes(:)
   end type cload_t

contains

   !> Value of the amplitude id at time t (1 if id = 0; linear interpolation, constant outside the table).
   pure real(dp) function amp_value(amps, id, t) result(a)
      type(amplitude_t), intent(in) :: amps(:)
      integer,  intent(in) :: id
      real(dp), intent(in) :: t
      integer :: lo, hi, mid
      a = 1.0_dp
      if (id <= 0) return
      associate (am => amps(id))
         if (am%n == 0) return
         if (t <= am%t(1)) then
            a = am%a(1); return
         end if
         if (t >= am%t(am%n)) then
            a = am%a(am%n); return
         end if
         lo = 1; hi = am%n
         do while (hi - lo > 1)  ! binary search
            mid = (lo + hi)/2
            if (am%t(mid) <= t) then
               lo = mid
            else
               hi = mid
            end if
         end do
         if (am%t(hi) > am%t(lo)) then
            a = am%a(lo) + (am%a(hi) - am%a(lo))*(t - am%t(lo))/(am%t(hi) - am%t(lo))
         else
            a = am%a(hi)
         end if
      end associate
   end function amp_value

   !> Add the pressure / traction forces to fext (current geometry x).
   !> active(f): 1 if the element owning the face is active.
   subroutine pressure_forces(pl, scale, x, active, fext)
      type(pload_t), intent(in) :: pl
      real(dp), intent(in)    :: scale, x(3, *)
      integer,  intent(in)    :: active(:)
      real(dp), intent(inout) :: fext(3, *)
      real(dp) :: s(3), d1(3), d2(3), fn(3)
      integer :: f, k, nn
      if (scale == 0.0_dp) return
      do f = 1, pl%nf
         if (active(f) == 0) cycle
         associate (q => pl%fn(:, f))
            if (q(3) == 0) then  ! 2D edge (a, b): outward normal (b - a) x e_z, length x thickness / 2 pi r
               call edge_forces(q(1), q(2), pl%p*pl%fac(f)*scale)
               cycle
            else if (q(4) == 0) then
               d1 = x(:, q(2)) - x(:, q(1)); d2 = x(:, q(3)) - x(:, q(1)); nn = 3
            else
               d1 = x(:, q(3)) - x(:, q(1)); d2 = x(:, q(4)) - x(:, q(2)); nn = 4
            end if
            s = 0.5_dp*[d1(2)*d2(3) - d1(3)*d2(2), d1(3)*d2(1) - d1(1)*d2(3), d1(1)*d2(2) - d1(2)*d2(1)]
            if (pl%mode == 1) then
               fn = scale*pl%p*pl%fac(f)*sqrt(sum(s*s))*pl%dir/nn
            else
               fn = -scale*pl%p*pl%fac(f)*s/nn
            end if
            do k = 1, nn
               fext(:, q(k)) = fext(:, q(k)) + fn
            end do
         end associate
      end do
   contains
      !> Forces of the pressure (or traction) ps on the 2D edge (na, nb) of the element (counter-clockwise): planar:
      !> thickness included in the spatial factor (per unit thickness here), half per node; axisymmetric: consistent
      !> integration over the ring, f_a = ps L 2 pi (2 r_a + r_b) / 6 (full circumference).
      subroutine edge_forces(na, nb, ps)
         integer(ip), intent(in) :: na, nb
         real(dp), intent(in) :: ps
         real(dp) :: sv(3), w1, w2, ln
         sv = [x(2, nb) - x(2, na), x(1, na) - x(1, nb), 0.0_dp]  ! outward normal x length
         ln = sqrt(sv(1)**2 + sv(2)**2)
         if (model_dim == 2) then
            w1 = 6.283185307179586_dp*(2.0_dp*x(1, na) + x(1, nb))/6.0_dp
            w2 = 6.283185307179586_dp*(x(1, na) + 2.0_dp*x(1, nb))/6.0_dp
         else
            w1 = 0.5_dp; w2 = 0.5_dp
         end if
         if (pl%mode == 1) then
            fext(:, na) = fext(:, na) + ps*ln*w1*pl%dir
            fext(:, nb) = fext(:, nb) + ps*ln*w2*pl%dir
         else
            fext(:, na) = fext(:, na) - ps*w1*sv
            fext(:, nb) = fext(:, nb) - ps*w2*sv
         end if
      end subroutine edge_forces
   end subroutine pressure_forces

   !> Add the concentrated forces, distributed vectors and gravity forces to fext.
   subroutine nodal_forces(cl, scale, mass, fext)
      type(cload_t), intent(in) :: cl
      real(dp), intent(in)    :: scale, mass(:)
      real(dp), intent(inout) :: fext(3, *)
      integer :: i
      if (scale == 0.0_dp) return
      select case (cl%mode)
      case (1)
         do i = 1, cl%nn
            fext(:, cl%nodes(i)) = fext(:, cl%nodes(i)) + scale*cl%fv(:, i)
         end do
      case (2)
         do i = 1, cl%nn
            fext(:, cl%nodes(i)) = fext(:, cl%nodes(i)) + scale*mass(cl%nodes(i))*cl%f
         end do
      case default
         do i = 1, cl%nn
            fext(:, cl%nodes(i)) = fext(:, cl%nodes(i)) + scale*cl%f
         end do
      end select
   end subroutine nodal_forces

end module cobra_loads

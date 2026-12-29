!> Numerical precisions and global constants of the solver.
module cobra_kinds
   use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
   implicit none
   private
   public :: ip, i8, dp, sp
   public :: ETYPE_C3D8R, ETYPE_C3D4, ETYPE_SPH, ETYPE_C3D8, NGP8, NBLK, MAX_COLORS, etype_name, etype_nnpe, VOL_ERODE
   public :: ETYPE_TRI3, ETYPE_QUAD4R, ETYPE_QUAD4, etype_is_2d, model_dim

   !> Dimension of the model: 0 = 3D, 1 = planar (plane strain / plane stress), 2 = axisymmetric (x = radius r,
   !> y = axis). 2D models keep the 3D node arrays with z = 0 and the z velocity blocked.
   integer, save :: model_dim = 0

   integer, parameter :: ip = int32
   integer, parameter :: i8 = int64
   integer, parameter :: dp = real64
   integer, parameter :: sp = real32

   !> Element type codes (must match ELEMENT_TYPES in python/cobra/model.py)
   !> Materials with failure: an element whose volume falls below VOL_ERODE * V0 (crushed or inverted) is deleted
   !> instead of stopping the run on a negative volume.
   real(dp), parameter :: VOL_ERODE = 0.01_dp
   integer(ip), parameter :: ETYPE_C3D8R = 1
   integer(ip), parameter :: ETYPE_C3D4  = 2
   integer(ip), parameter :: ETYPE_SPH   = 3  !< SPH particle (1 node)
   integer(ip), parameter :: ETYPE_C3D8  = 4  !< 8-node hexahedron, full 2x2x2 integration (selective B-bar)
   integer(ip), parameter :: ETYPE_TRI3   = 5  !< 2D linear triangle, 1 point (CPE3 / CPS3 / CAX3)
   integer(ip), parameter :: ETYPE_QUAD4R = 6  !< 2D bilinear quadrilateral, 1 point + hourglass (CPE4R / CPS4R / CAX4R)
   integer(ip), parameter :: ETYPE_QUAD4  = 7  !< 2D bilinear quadrilateral, 2x2 points, B-bar (CPE4 / CPS4 / CAX4)
   !> Number of integration points of the fully integrated hexahedron (C3D8)
   integer, parameter :: NGP8 = 8

   !> Number of elements processed together in one chunk (the "nblock" of the VUMATs)
   integer, parameter :: NBLK = 32  ! tune for the processor (32 to 128)

   !> Maximum number of colours for the conflict-free assembly (2 words of 64 bits)
   integer, parameter :: MAX_COLORS = 128

contains

   !> Short name of an element type code (C3D8R, C3D4, SPH, C3D8; '???' if unknown).
   pure function etype_name(et) result(s)
      integer(ip), intent(in) :: et
      character(len=8) :: s
      select case (et)
      case (ETYPE_C3D8R); s = 'C3D8R'
      case (ETYPE_C3D4);  s = 'C3D4'
      case (ETYPE_SPH);   s = 'SPH'
      case (ETYPE_C3D8);  s = 'C3D8'
      case (ETYPE_TRI3);  s = 'TRI3'
      case (ETYPE_QUAD4R); s = 'QUAD4R'
      case (ETYPE_QUAD4); s = 'QUAD4'
      case default;       s = '???'
      end select
   end function etype_name

   !> Number of nodes per element of an element type code.
   pure integer function etype_nnpe(et)
      integer(ip), intent(in) :: et
      select case (et)
      case (ETYPE_C3D8R); etype_nnpe = 8
      case (ETYPE_C3D4);  etype_nnpe = 4
      case (ETYPE_SPH);   etype_nnpe = 1
      case (ETYPE_C3D8);  etype_nnpe = 8
      case (ETYPE_TRI3);  etype_nnpe = 3
      case (ETYPE_QUAD4R, ETYPE_QUAD4); etype_nnpe = 4
      case default;       etype_nnpe = 0
      end select
   end function etype_nnpe

   !> Is the element type a 2D (planar or axisymmetric) continuum element?
   pure logical function etype_is_2d(et)
      integer(ip), intent(in) :: et
      etype_is_2d = et == ETYPE_TRI3 .or. et == ETYPE_QUAD4R .or. et == ETYPE_QUAD4
   end function etype_is_2d

end module cobra_kinds

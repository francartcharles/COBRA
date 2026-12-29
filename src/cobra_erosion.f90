!> Geometric erosion, independent of the constitutive law (equivalent of the ERODE / TSMIN criteria and of
!> *MAT_ADD_EROSION in LS-DYNA):
!>   1: geometric critical time step of the element (le / c, without the transient bulk viscosity term)
!>      < ero_dtr x its initial value (crushed / distorted element);
!>   2: volume ratio V/V0 < ero_jmin or > ero_jmax;
!>   3: Mises stress or |pressure| > ero_smax (diverging law);
!>   4: shape of the hexahedron: minimum normalised corner Jacobian < ero_jc (shear distortion or constant-volume
!>      hourglass mode, which V/V0 and the critical time step do not see).
module cobra_erosion
   use cobra_kinds
   use cobra_model, only: block_t
   use cobra_vumat, only: vumat_time
   implicit none
   private
   public :: erosion_check

contains

   !> Returns the triggered criterion (0: none) for the element e (critical time step edt, V/V0 jr, stresses s);
   !> the first triggering of each criterion is reported once per block.
   integer function erosion_check(blk, e, dt, le, c, jr, s, jc) result(r)
      type(block_t), intent(inout) :: blk
      integer,  intent(in) :: e
      real(dp), intent(in) :: dt, le, c, jr, s(6)
      real(dp), intent(in), optional :: jc  !< minimum normalised corner Jacobian (hexahedra)
      real(dp) :: p, vm, edt
      character(len=48), parameter :: LAB(4) = [character(len=48) :: 'critical step < ratio x initial step', &
         'volume ratio V/V0 out of limits', 'maximum stress exceeded', 'distorted shape (minimum corner Jacobian)']
      r = 0
      edt = le/c
      blk%jr(e) = jr
      blk%lec(1, e) = real(le, sp); blk%lec(2, e) = real(c, sp)  ! characteristic length, wave speed (diagnostic)
      if (dt <= 0.0_dp) then
         blk%edt0(e) = edt  ! initial pass: reference time step
         blk%lec(3, e) = real(le, sp); blk%lec(4, e) = real(c, sp)
         return
      end if
      if (blk%edt0(e) >= huge(1.0_dp)) then
         blk%edt0(e) = edt
         blk%lec(3, e) = real(le, sp); blk%lec(4, e) = real(c, sp)
      end if
      if (blk%ero_dtr > 0.0_dp) then
         if (.not. (edt >= blk%ero_dtr*blk%edt0(e))) r = 1
      end if
      if (r == 0 .and. blk%ero_jmin > 0.0_dp) then
         if (jr < blk%ero_jmin) r = 2
      end if
      if (r == 0 .and. blk%ero_jmax > 0.0_dp) then
         if (jr > blk%ero_jmax) r = 2
      end if
      if (r == 0 .and. blk%ero_smax > 0.0_dp) then
         p = (s(1) + s(2) + s(3))/3.0_dp
         vm = sqrt(1.5_dp*((s(1) - p)**2 + (s(2) - p)**2 + (s(3) - p)**2 + 2.0_dp*sum(s(4:6)**2)))
         if (.not. (vm <= blk%ero_smax .and. abs(p) <= blk%ero_smax)) r = 3
      end if
      if (r == 0 .and. blk%ero_jc > 0.0_dp .and. present(jc)) then
         if (.not. (jc >= blk%ero_jc)) r = 4
      end if
      if (r == 0) return
      !$omp atomic update
      blk%nego(r) = blk%nego(r) + 1
      if (.not. blk%wego(r)) then
         !$omp critical (ero_msg)
         if (.not. blk%wego(r)) then
            blk%wego(r) = .true.
            write(*, '(a,i0,a,a,a,a,a,es11.4,a,i0)') '  geometric erosion (block ', blk%id, ' = ', &
               trim(blk%name), ') : ', trim(LAB(r)), ', first element at time ', vumat_time, &
               ' : element ', blk%orig(e)
            write(*, '(a,es11.4,a,es11.4,a,f8.4)') '    critical step ', edt, ' (initial ', blk%edt0(e), ')   V/V0 = ', jr
            if (present(jc)) write(*, '(a,f8.4)') '    minimum corner Jacobian ', jc
         end if
         !$omp end critical (ero_msg)
      end if
   end function erosion_check

end module cobra_erosion

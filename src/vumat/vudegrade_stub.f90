!> vudegrade dispatcher without a user subroutine: the "user" phase-field degradation requires an executable
!> compiled with a file that defines "subroutine vudegrade".
subroutine vudegrade_dispatch(ifile, nblock, ndir, nshr, nstatev, nprops, cmname, props, dmg, stressEff, &
                              stateNew, stressNew, gHg)
   implicit none
   integer :: ifile, nblock, ndir, nshr, nstatev, nprops
   character(len=80) :: cmname
   double precision :: props(*), dmg(*), stressEff(*), stateNew(*), stressNew(*), gHg(*)
   write(*, '(a)') 'ERROR: phase-field degradation "user" for material "'//trim(cmname)// &
      '" but no subroutine vudegrade is linked (define it in the VUMAT file or give a degradation file).'
   error stop 1
end subroutine vudegrade_dispatch

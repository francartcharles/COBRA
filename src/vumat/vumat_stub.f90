!> Default VUMAT: the standard executable does not contain any. A "VUMAT" material requires an executable
!> compiled with the user file (CMake option COBRA_VUMAT, done automatically by the interface: build_vumat/
!> directory).
subroutine vumat(nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, &
                 coordMp, charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, &
                 fieldOld, stressOld, stateOld, enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, &
                 fieldNew, stressNew, stateNew, enerInternNew, enerInelasNew)
   implicit none
   integer :: nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
   double precision :: stepTime, totalTime, dt
   character(len=80) :: cmname
   double precision :: coordMp(*), charLength(*), props(*), density(*), strainInc(*), relSpinInc(*), &
                       tempOld(*), stretchOld(*), defgradOld(*), fieldOld(*), stressOld(*), stateOld(*), &
                       enerInternOld(*), enerInelasOld(*), tempNew(*), stretchNew(*), defgradNew(*), &
                       fieldNew(*), stressNew(*), stateNew(*), enerInternNew(*), enerInelasNew(*)
   write(*, '(a)') 'ERREUR : materiau VUMAT "'//trim(cmname)//'" mais cet executable ne contient pas de VUMAT.'
   write(*, '(a)') '  Recompiler avec : cmake -S . -B build_vumat -DCOBRA_VUMAT=mon_fichier.for'
   error stop 1
end subroutine vumat

!> Dispatcher for a single VUMAT file: calls "vumat" (the interface and the stub depend on it).
subroutine vumat_dispatch(ifile, nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, &
                 coordMp, charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, &
                 fieldOld, stressOld, stateOld, enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, &
                 fieldNew, stressNew, stateNew, enerInternNew, enerInelasNew)
   implicit none
   integer :: ifile, nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
   double precision :: stepTime, totalTime, dt
   character(len=80) :: cmname
   double precision :: coordMp(*), charLength(*), props(*), density(*), strainInc(*), relSpinInc(*), &
                       tempOld(*), stretchOld(*), defgradOld(*), fieldOld(*), stressOld(*), stateOld(*), &
                       enerInternOld(*), enerInelasOld(*), tempNew(*), stretchNew(*), defgradNew(*), &
                       fieldNew(*), stressNew(*), stateNew(*), enerInternNew(*), enerInelasNew(*)
   external :: vumat
   call vumat(nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, &
              coordMp, charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, &
              fieldOld, stressOld, stateOld, enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, &
              fieldNew, stressNew, stateNew, enerInternNew, enerInelasNew)
end subroutine vumat_dispatch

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

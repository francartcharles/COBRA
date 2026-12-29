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

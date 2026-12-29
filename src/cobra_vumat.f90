!> Bridge to a VUMAT ("vumat" subroutine compiled with the solver).
!>
!> Standard 3D VUMAT conventions: nblock points per call, arrays (nblock, components), order 11, 22, 33, 12, 23, 31,
!> TENSORIAL strain increments, stresses in the rotating frame (here: Hughes-Winget objective rotation), deformation
!> gradient F11, F22, F33, F12, F23, F31, F21, F32, F13 and stretch tensor U (F = R U). stepTime = totalTime = time at
!> the end of the increment; a first call at t = 0 and dt = 0 allows the initialisation (standard initialisation call of
!> the VUMATs). stateNew is initialised with stateOld. Erosion: the element is deleted when the designated SDV equals 0
!> (equivalent of *DEPVAR, DELETE=n).
module cobra_vumat
   use, intrinsic :: ieee_exceptions
   use cobra_kinds
   !$ use omp_lib, only: omp_get_wtime
   use cobra_material
   use cobra_model, only: block_t
   use cobra_mat_elastic, only: sym_to_mat, mat_to_sym, inv33
   use cobra_phasefield, only: pf_gb, pf_degrade
   implicit none
   private
   public :: vumat_chunk, vumat_time, vumat_trace_init, tm_vumat, pf_stress

   real(dp) :: tm_vumat = 0  !< accumulated time spent in the VUMATs (sum over the threads)
   real(dp) :: vumat_time = 0  !< time at the end of the current increment
   logical  :: warned_nan = .false., warned_del = .false., warned_init = .false.
   !> Trace (environment variable COBRA_VUMAT_TRACE = element number[,number of calls]): complete inputs and outputs of
   !> the VUMAT for this element at the first calls (diagnostic).
   integer  :: trace_elem = 0, trace_max = 0, trace_count = 0
   !> COBRA_VUMAT_MARK=1 (single-element test): markers around each call, to isolate in the log the writes (print /
   !> write) of the VUMAT itself
   logical  :: mark_calls = .false.
   !> COBRA_VUMAT_FPE=1 (diagnostic build of the VUMAT): invalid operations and divisions by zero trapped during the
   !> calls to the VUMAT (except the initialisation call): the computation stops on the faulty line of the source
   !> (compiler traceback)
   logical  :: fpe_trap = .false.
   real(dp), allocatable, target :: wbuf(:)  !< buffer of the VUMAT arrays (one per thread)
   !$omp threadprivate(wbuf)

contains

   !> Read COBRA_VUMAT_TRACE, COBRA_VUMAT_MARK and COBRA_VUMAT_FPE (diagnostic options).
   subroutine vumat_trace_init()
      character(len=64) :: v
      integer :: st, ic
      call get_environment_variable('COBRA_VUMAT_FPE', v, status=st)
      if (st == 0 .and. len_trim(v) > 0 .and. v(1:1) /= '0') then
         fpe_trap = ieee_support_halting(ieee_invalid) .and. ieee_support_halting(ieee_divide_by_zero)
         if (fpe_trap) then
            write(*, '(a)') '  VUMAT debug mode: invalid operations and divisions by zero inside the VUMAT stop '// &
               'the job at the faulty source line (see the traceback)'
         else
            write(*, '(a)') '  VUMAT debug mode: floating-point trapping not supported on this machine'
         end if
      end if
      call get_environment_variable('COBRA_VUMAT_MARK', v, status=st)
      mark_calls = st == 0 .and. len_trim(v) > 0 .and. v(1:1) /= '0'
      call get_environment_variable('COBRA_VUMAT_TRACE', v, status=st)
      if (st /= 0 .or. len_trim(v) == 0) return
      ic = index(v, ',')
      trace_max = 6
      if (ic > 0) then
         read(v(:ic - 1), *, iostat=st) trace_elem
         read(v(ic + 1:), *, iostat=st) trace_max
      else
         read(v, *, iostat=st) trace_elem
      end if
      if (trace_elem > 0) write(*, '(a,i0,a,i0,a)') '  VUMAT trace: element ', trace_elem, ', ', trace_max, ' calls'
   end subroutine vumat_trace_init

   !> Stop on invalid operation / division by zero (current thread), without pending exception.
   subroutine set_traps(on)
      logical, intent(in) :: on
      call ieee_set_flag(ieee_invalid, .false.); call ieee_set_flag(ieee_divide_by_zero, .false.)
      call ieee_set_halting_mode(ieee_invalid, on)
      call ieee_set_halting_mode(ieee_divide_by_zero, on)
   end subroutine set_traps

   !> Stretch tensor U = sqrt(F^T F) (F = R U): eigenvalues of C by the trigonometric method, then formula of Hoger and
   !> Carlson (1984) in terms of the invariants of U:
   !>   U = [ -C^2 + (i1^2 - i2) C + i1 i3 I ] / (i1 i2 - i3)
   !> (without eigenvectors nor iterations; i1 i2 - i3 = (l1+l2)(l2+l3)(l3+l1) > 0).
   pure subroutine stretch_tensor(F, U)
      real(dp), intent(in)  :: F(3, 3)
      real(dp), intent(out) :: U(3, 3)
      real(dp) :: C(3, 3), C2(3, 3), q, p1, p2, p, r, phi, e1, e2, e3, l1, l2, l3, i1, i2, i3, d, B(3, 3)
      integer :: k
      C = matmul(transpose(F), F)
      p1 = C(1, 2)**2 + C(1, 3)**2 + C(2, 3)**2
      q = (C(1, 1) + C(2, 2) + C(3, 3))/3.0_dp
      p2 = (C(1, 1) - q)**2 + (C(2, 2) - q)**2 + (C(3, 3) - q)**2 + 2.0_dp*p1
      if (p2 <= 1.0e-30_dp*q*q) then  ! isotropic C: U = sqrt(q) I
         e1 = q; e2 = q; e3 = q
      else
         p = sqrt(p2/6.0_dp)
         B = C
         do k = 1, 3
            B(k, k) = B(k, k) - q
         end do
         B = B/p
         r = 0.5_dp*(B(1, 1)*(B(2, 2)*B(3, 3) - B(2, 3)*B(3, 2)) - B(1, 2)*(B(2, 1)*B(3, 3) - B(2, 3)*B(3, 1)) &
                     + B(1, 3)*(B(2, 1)*B(3, 2) - B(2, 2)*B(3, 1)))
         r = min(max(r, -1.0_dp), 1.0_dp)
         phi = acos(r)/3.0_dp
         e1 = q + 2.0_dp*p*cos(phi)
         e3 = q + 2.0_dp*p*cos(phi + 2.0_dp*acos(-1.0_dp)/3.0_dp)
         e2 = 3.0_dp*q - e1 - e3
      end if
      l1 = sqrt(max(e1, 0.0_dp)); l2 = sqrt(max(e2, 0.0_dp)); l3 = sqrt(max(e3, 0.0_dp))
      i1 = l1 + l2 + l3; i2 = l1*l2 + l2*l3 + l3*l1; i3 = l1*l2*l3
      d = i1*i2 - i3
      if (d <= tiny(1.0_dp)) then
         U = 0; U(1, 1) = 1; U(2, 2) = 1; U(3, 3) = 1; return
      end if
      C2 = matmul(C, C)
      U = (-C2 + (i1*i1 - i2)*C)/d
      do k = 1, 3
         U(k, k) = U(k, k) + i1*i3/d
      end do
   end subroutine stretch_tensor

   !> 3x3 matrix F -> VUMAT 9-vector order (F11, F22, F33, F12, F23, F31, F21, F32, F13).
   pure function f_to_v9(F) result(v)
      real(dp), intent(in) :: F(3, 3)
      real(dp) :: v(9)
      v = [F(1, 1), F(2, 2), F(3, 3), F(1, 2), F(2, 3), F(3, 1), F(2, 1), F(3, 2), F(1, 3)]
   end function f_to_v9

   !> VUMAT 9-vector order -> 3x3 matrix F.
   pure function v9_to_f(v) result(F)
      real(dp), intent(in) :: v(9)
      real(dp) :: F(3, 3)
      F(1, 1) = v(1); F(2, 2) = v(2); F(3, 3) = v(3)
      F(1, 2) = v(4); F(2, 3) = v(5); F(3, 1) = v(6)
      F(2, 1) = v(7); F(3, 2) = v(8); F(1, 3) = v(9)
   end function v9_to_f

   !> Call the VUMAT for the elements k1 .. k1+n-1 of the block.
   !> deps (6,n) tensorial increments, Fk (3,3,n) gradients at the end of the increment, xc (3,n) centres, lch (n)
   !> characteristic lengths; updates blk%stress, blk%statev, blk%sdv.
   subroutine vumat_chunk(mat, blk, k1, n, dt, rho, deps, Fk, xc, lch)
      type(material_t), intent(in) :: mat
      type(block_t), intent(inout) :: blk
      integer,  intent(in) :: k1, n
      real(dp), intent(in) :: dt, rho(n), deps(6, n), Fk(3, 3, n), xc(3, n), lch(n)
      ! arrays of the VUMAT: slices of a buffer specific to each thread, allocated only once, passed to vumat_core as
      ! explicit-shape arrays (no allocation nor copy per packet)
      integer, parameter :: W(21) = [3, 1, 1, 6, 3, 1, 1, 6, 6, 9, 9, 1, 1, 6, 6, 1, 1, 1, 1, 0, 0]
      integer :: o(22), ns, i
      ns = max(mat%usr%nstatev, 1)
      if (.not. allocated(wbuf)) allocate(wbuf(0))
      if (size(wbuf) < n*(66 + 2*ns)) then
         deallocate(wbuf); allocate(wbuf(max(n, NBLK)*(66 + 2*ns)))
      end if
      o(1) = 1
      do i = 1, 21
         if (i <= 19) then
            o(i + 1) = o(i) + n*W(i)
         else
            o(i + 1) = o(i) + n*ns
         end if
      end do
      call vumat_core(mat, blk, k1, n, ns, dt, rho, deps, Fk, xc, lch, &
         wbuf(o(1)), wbuf(o(2)), wbuf(o(3)), wbuf(o(4)), wbuf(o(5)), wbuf(o(6)), wbuf(o(7)), &
         wbuf(o(8)), wbuf(o(9)), wbuf(o(10)), wbuf(o(11)), wbuf(o(12)), wbuf(o(13)), wbuf(o(14)), &
         wbuf(o(15)), wbuf(o(16)), wbuf(o(17)), wbuf(o(18)), wbuf(o(19)), wbuf(o(20)), wbuf(o(21)))
   end subroutine vumat_chunk

   !> Call of the VUMAT on n points with explicit-shape work arrays (initialisation call, units, orientation, erosion
   !> and diagnostics).
   subroutine vumat_core(mat, blk, k1, n, ns, dt, rho, deps, Fk, xc, lch, coordMp, charLength, density, &
                         strainInc, relSpinInc, tempOld, tempNew, stretchOld, stretchNew, defgradOld, defgradNew, &
                         fieldOld, fieldNew, stressOld, stressNew, enerInternOld, enerInelasOld, enerInternNew, &
                         enerInelasNew, stateOld, stateNew)
      type(material_t), intent(in) :: mat
      type(block_t), intent(inout) :: blk
      integer,  intent(in) :: k1, n, ns
      real(dp), intent(in) :: dt, rho(n), deps(6, n), Fk(3, 3, n), xc(3, n), lch(n)
      real(dp), intent(inout) :: coordMp(n, 3), charLength(n), density(n), strainInc(n, 6), relSpinInc(n, 3)
      real(dp), intent(inout) :: tempOld(n), tempNew(n), stretchOld(n, 6), stretchNew(n, 6)
      real(dp), intent(inout) :: defgradOld(n, 9), defgradNew(n, 9), fieldOld(n, 1), fieldNew(n, 1)
      real(dp), intent(inout) :: stressOld(n, 6), stressNew(n, 6)
      real(dp), intent(inout) :: enerInternOld(n), enerInelasOld(n), enerInternNew(n), enerInelasNew(n)
      real(dp), intent(inout) :: stateOld(n, ns), stateNew(n, ns)
      external :: vumat_dispatch
      integer :: nstatev, nprops, k, e, ndir, nshr, nfieldv, lanneal, it
      real(dp) :: tv0
      real(dp) :: unew(6, NBLK)  ! U of Fn (global frame), kept for the next step
      real(dp) :: U(3, 3), stepTime, totalTime, p, Fo(3, 3), dtv, Q(3, 3), Qi(3, 3), Fn(3, 3), Un(3, 3), Q0(3, 3)
      logical  :: loc
      logical  :: initcall
      integer  :: nfix
      character(len=80) :: cmname

      nstatev = mat%usr%nstatev; nprops = mat%usr%nprops
      ndir = 3; nshr = 3; nfieldv = 1; lanneal = 0
      stepTime = vumat_time; totalTime = vumat_time
      ! Initialisation call (data check): t = 0, small fictitious strains and non-zero dt (estimated stable step), so
      ! that the strain rates computed by the VUMAT stay finite. The stresses of this call are ignored.
      initcall = dt <= 0.0_dp .and. vumat_time <= 0.0_dp  ! (a collapsed step at t > 0 is not one)
      if (initcall .and. mat%usr%initmode == 2) return  ! initialisation call disabled
      dtv = dt
      if (initcall) dtv = 0.5_dp*max(minval(lch), tiny(1.0_dp))/sqrt(mat_wave_modulus(mat)/mat%rho0)
      cmname = mat%name
      loc = allocated(blk%uax)  ! local orientation: tensors in the material axes
      do k = 1, n
         e = k1 + k - 1
         coordMp(k, :) = xc(:, k)*mat%usr%ul  ! conversion to the units of the VUMAT
         charLength(k) = lch(k)*mat%usr%ul
         density(k) = rho(k)*mat%usr%ur
         strainInc(k, :) = deps(:, k)
         if (initcall) strainInc(k, :) = 1.0e-8_dp*[1.0_dp, -0.3_dp, -0.3_dp, 0.2_dp, 0.1_dp, 0.1_dp]
         relSpinInc(k, :) = 0
         tempOld(k) = blk%statev(2, e); tempNew(k) = blk%statev(2, e)
         Fo = v9_to_f(blk%fold(:, e))
         Fn = Fk(:, :, k)
         U = sym_to_mat(blk%uold(:, e))  ! U of Fo: computed at the previous step
         call stretch_tensor(Fn, Un)
         unew(:, k) = [Un(1, 1), Un(2, 2), Un(3, 3), Un(1, 2), Un(2, 3), Un(3, 1)]
         if (loc) then
            ! U and F are tensors of the reference configuration: they are expressed in the INITIAL material axes
            ! Q0 = R^T Q (Q: current axes, rotated with the material; R = F U^-1: rotation of the polar decomposition),
            ! not in the current axes (after a rotation of 90 degrees a stretch along the axis 1 would otherwise
            ! appear on the axis 2). The stresses and the strain increments stay in the current axes (corotational).
            Q = reshape(blk%uax(1:9, e), [3, 3])
            Q0 = Q
            p = Un(1, 1)*(Un(2, 2)*Un(3, 3) - Un(2, 3)*Un(3, 2)) - Un(1, 2)*(Un(2, 1)*Un(3, 3) - Un(2, 3)*Un(3, 1)) &
                + Un(1, 3)*(Un(2, 1)*Un(3, 2) - Un(2, 2)*Un(3, 1))
            if (p > 1.0e-12_dp) Q0 = matmul(transpose(matmul(Fn, inv33(Un))), Q)
            U = matmul(transpose(Q0), matmul(U, Q0)); Un = matmul(transpose(Q0), matmul(Un, Q0))
            Fo = matmul(transpose(Q0), matmul(Fo, Q0)); Fn = matmul(transpose(Q0), matmul(Fn, Q0))
         end if
         stretchOld(k, :) = [U(1, 1), U(2, 2), U(3, 3), U(1, 2), U(2, 3), U(3, 1)]
         stretchNew(k, :) = [Un(1, 1), Un(2, 2), Un(3, 3), Un(1, 2), Un(2, 3), Un(3, 1)]
         defgradOld(k, :) = f_to_v9(Fo)
         defgradNew(k, :) = f_to_v9(Fn)
         if (initcall) then  ! consistent fictitious strain: F = U = I + strainInc
            U = sym_to_mat(strainInc(k, :))
            U(1, 1) = U(1, 1) + 1; U(2, 2) = U(2, 2) + 1; U(3, 3) = U(3, 3) + 1
            stretchOld(k, :) = [1.0_dp, 1.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
            stretchNew(k, :) = [U(1, 1), U(2, 2), U(3, 3), U(1, 2), U(2, 3), U(3, 1)]
            defgradOld(k, :) = [1.0_dp, 1.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
            defgradNew(k, :) = f_to_v9(U)
         end if
         stressOld(k, :) = blk%stress(:, e)*mat%usr%us
         if (loc) then  ! projected strains, stresses (conjugate if non-orthonormal)
            if (.not. initcall) &  ! (fictitious strain: already expressed in the axes)
               strainInc(k, :) = mat_to_sym(matmul(transpose(Q), matmul(sym_to_mat(strainInc(k, :)), Q)))
            if (blk%skew) then
               Qi = inv33(Q)
               stressOld(k, :) = mat_to_sym(matmul(Qi, matmul(sym_to_mat(stressOld(k, :)), transpose(Qi))))
            else
               stressOld(k, :) = mat_to_sym(matmul(transpose(Q), matmul(sym_to_mat(stressOld(k, :)), Q)))
            end if
         end if
         stressNew(k, :) = stressOld(k, :)
         do it = 1, ns
            stateOld(k, it) = blk%sdv(it, e)
         end do
         enerInternOld(k) = blk%uen(1, e)*mat%usr%ue; enerInelasOld(k) = blk%uen(2, e)*mat%usr%ue
      end do
      stateNew = stateOld
      enerInternNew = enerInternOld; enerInelasNew = enerInelasOld
      fieldOld = 0; fieldNew = 0
      if (blk%pf_on) then  ! phase-field: current damage d (field number 1)
         do k = 1, n
            e = k1 + k - 1
            fieldOld(k, 1) = blk%pf_de(e); fieldNew(k, 1) = blk%pf_de(e)
         end do
      end if

      ! explicit-shape arrays (views on the buffer of the thread): passed without copy
      tv0 = 0
      !$ tv0 = omp_get_wtime()
      if (mat%usr%serial) then
         ! persistent local variables (SAVE) shared between threads: one call at a time
         !$omp critical (vumat_call)
         if (mark_calls) write(*, '(a,es14.6,a,es12.4,a,i0)') 'VUMAT>> stepTime = ', stepTime, '  dt = ', dtv, &
            '  nblock = ', n
         if (fpe_trap .and. .not. initcall) call set_traps(.true.)
         call vumat_dispatch(mat%usr%ifile, n, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
                    stepTime, totalTime, dtv, cmname, coordMp, charLength, &
                    mat%usr%props, density, strainInc, relSpinInc, &
                    tempOld, stretchOld, defgradOld, fieldOld, &
                    stressOld, stateOld, enerInternOld, enerInelasOld, &
                    tempNew, stretchNew, defgradNew, fieldNew, &
                    stressNew, stateNew, enerInternNew, enerInelasNew)
         if (fpe_trap .and. .not. initcall) call set_traps(.false.)
         if (mark_calls) write(*, '(a)') 'VUMAT<<'
         !$omp end critical (vumat_call)
      else
         if (mark_calls) write(*, '(a,es14.6,a,es12.4,a,i0)') 'VUMAT>> stepTime = ', stepTime, '  dt = ', dtv, &
            '  nblock = ', n
         if (fpe_trap .and. .not. initcall) call set_traps(.true.)
         call vumat_dispatch(mat%usr%ifile, n, ndir, nshr, nstatev, nfieldv, nprops, lanneal, &
                    stepTime, totalTime, dtv, cmname, coordMp, charLength, &
                    mat%usr%props, density, strainInc, relSpinInc, &
                    tempOld, stretchOld, defgradOld, fieldOld, &
                    stressOld, stateOld, enerInternOld, enerInelasOld, &
                    tempNew, stretchNew, defgradNew, fieldNew, &
                    stressNew, stateNew, enerInternNew, enerInelasNew)
         if (fpe_trap .and. .not. initcall) call set_traps(.false.)
         if (mark_calls) write(*, '(a)') 'VUMAT<<'
      end if
      !$ tv0 = omp_get_wtime() - tv0
      !$omp atomic update
      tm_vumat = tm_vumat + tv0

      if (trace_elem > 0) then
         do k = 1, n
            e = k1 + k - 1
            if (blk%orig(e) /= trace_elem .or. blk%active(e) == 0) cycle
            !$omp critical (vumat_msg)
            if (trace_count < trace_max) then
               trace_count = trace_count + 1
               write(*, '(a,i0,a,es13.5,a,es12.4,a,i0)') 'TRACE call ', trace_count, '  stepTime = ', stepTime, &
                  '  dt = ', dtv, '  element ', trace_elem
               write(*, '(a,6es13.5)') 'TRACE   strainInc  = ', strainInc(k, :)
               write(*, '(a,6es13.5)') 'TRACE   stressOld  = ', stressOld(k, :)
               write(*, '(a,6es13.5)') 'TRACE   stressNew  = ', stressNew(k, :)
               write(*, '(a,2es13.5,a,es13.5)') 'TRACE   tempOld/New = ', tempOld(k), tempNew(k), '  density = ', density(k)
               write(*, '(a,es13.5,a,3es13.5)') 'TRACE   charLength = ', charLength(k), '  coordMp = ', coordMp(k, :)
               write(*, '(a,6es13.5)') 'TRACE   stretchOld = ', stretchOld(k, :)
               write(*, '(a,6es13.5)') 'TRACE   stretchNew = ', stretchNew(k, :)
               write(*, '(a,9es13.5)') 'TRACE   defgradOld = ', defgradOld(k, :)
               write(*, '(a,9es13.5)') 'TRACE   defgradNew = ', defgradNew(k, :)
               write(*, '(a,2es13.5,a,i0,a,i0,a,2i3)') 'TRACE   enerIntern/Inelas new = ', enerInternNew(k), &
                  enerInelasNew(k), '  nblock = ', n, '  nprops = ', nprops, '  ndir/nshr = ', ndir, nshr
               do it = 1, ns
                  write(*, '(a,i4,a,es15.7,a,es15.7)') 'TRACE   SDV', it, ' : old = ', stateOld(k, it), &
                     '   new = ', stateNew(k, it)
               end do
            end if
            !$omp end critical (vumat_msg)
         end do
      end if
      if (initcall) then  ! fictitious results: stresses and energies ignored
         if (.not. all(abs(stressNew) <= huge(1.0_dp)) .and. .not. warned_init) then
            !$omp critical (vumat_msg)
            if (.not. warned_init) write(*, '(a,a,a)') 'WARNING: VUMAT ', trim(mat%name), ': stresses '// &
               'non-finite at the initialisation call (ignored): check the PROPS and the stepTime = 0 branch.'
            !$omp end critical (vumat_msg)
         end if
         stressNew = stressOld
         enerInternNew = enerInternOld; enerInelasNew = enerInelasOld
         if (mat%usr%initmode == 1) stateNew = stateOld  ! SDVs of the fictitious call ignored
         nfix = count(.not. (abs(stateNew) <= huge(1.0_dp)))
         if (nfix > 0) then
            where (.not. (abs(stateNew) <= huge(1.0_dp))) stateNew = 0
            if (.not. warned_init) then
               !$omp critical (vumat_msg)
               if (.not. warned_init) then
                  warned_init = .true.
                  write(*, '(a,a,a)') 'WARNING: VUMAT ', trim(mat%name), ': non-finite SDVs (NaN / Inf) after '// &
                     'the initialisation call (t = 0) -> reset to 0; check the computations of the '// &
                     'stepTime = 0 branch (divisions by dt, log of zero rates...), or set "Initialisation '// &
                     'call" to "SDVs discarded" / "No init call" in the material.'
                  call sdv_list(blk, stateNew, n, ns, k1, mat%usr%idel)
               end if
               !$omp end critical (vumat_msg)
            end if
         end if
      end if
      if (.not. initcall .and. .not. blk%wsdv) then  ! non-finite SDVs during the computation (active elements)
         nfix = 0
         do k = 1, n
            if (blk%active(k1 + k - 1) == 0) cycle
            if (mat%usr%idel > 0) then
               if (stateNew(k, mat%usr%idel) == 0.0_dp) cycle  ! element deleted by the VUMAT at this step
            end if
            do it = 1, ns
               if (.not. (abs(stateNew(k, it)) <= huge(1.0_dp))) then
                  nfix = nfix + 1; exit
               end if
            end do
         end do
         if (nfix > 0) then
            !$omp critical (vumat_msg)
            if (.not. blk%wsdv) then
               blk%wsdv = .true.
               write(*, '(a,a,a,es11.4,a,es10.3,a)') 'WARNING: VUMAT ', trim(mat%name), &
                  ': non-finite SDVs (NaN / Inf) at time ', vumat_time, ' (dt = ', dt, ')'
               call sdv_list(blk, stateNew, n, ns, k1, mat%usr%idel)
            end if
            !$omp end critical (vumat_msg)
         end if
      end if
      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) cycle
         if (loc) then  ! material axes -> global frame (corotational)
            Q = reshape(blk%uax(1:9, e), [3, 3])
            stressNew(k, :) = mat_to_sym(matmul(Q, matmul(sym_to_mat(stressNew(k, :)), transpose(Q))))
         end if
         blk%stress(:, e) = stressNew(k, :)/mat%usr%us  ! back to SI
         do it = 1, ns
            blk%sdv(it, e) = stateNew(k, it)
         end do
         blk%uen(:, e) = [enerInternNew(k), enerInelasNew(k)]/mat%usr%ue
         blk%fold(:, e) = f_to_v9(Fk(:, :, k))  ! global F (frame of the model)
         blk%uold(:, e) = unew(:, k)
         blk%statev(2, e) = tempNew(k)
         blk%statev(SV_RHO, e) = rho(k)
         if (mat%usr%ipeeq > 0) then
            if (dt > 0) blk%statev(SV_EPDOT, e) = max(stateNew(k, mat%usr%ipeeq) - blk%statev(1, e), 0.0_dp)/dt
            blk%statev(1, e) = stateNew(k, mat%usr%ipeeq)
         end if
         if (mat%usr%idmg > 0) blk%statev(3, e) = stateNew(k, mat%usr%idmg)
         if (mat%usr%idel > 0 .and. dt > 0) then  ! VUMAT convention: 0 = failed point
            if (stateNew(k, mat%usr%idel) == 0.0_dp) then
               blk%statev(4, e) = 1.0_dp
               if (.not. warned_del) then
                  !$omp critical (vumat_msg)
                  if (.not. warned_del) then
                     warned_del = .true.
                     write(*, '(a,a,a,i0,a,es11.4,a,i0,a,i0,a,a,a)') '  VUMAT ', trim(mat%name), &
                        ': first element deletion (SDV ', mat%usr%idel, ' = 0) at time ', &
                        vumat_time, ' (element ', blk%orig(e), ' of block ', blk%id, ' = ', trim(blk%name), ')'
                  end if
                  !$omp end critical (vumat_msg)
               end if
            end if
         end if
         if (any(abs(stressNew(k, :)) > huge(1.0_dp)) .or. any(stressNew(k, :) /= stressNew(k, :))) then
            blk%statev(4, e) = 1.0_dp  ! NaN / infinite stresses: element deleted
            blk%stress(:, e) = 0
            if (.not. blk%wnan) then
               !$omp critical (vumat_msg)
               if (.not. blk%wnan) then
                  blk%wnan = .true.
                  write(*, '(a,a,a,es11.4,a,i0,a,i0,a,a,a)') 'WARNING: VUMAT ', trim(mat%name), &
                     ': non-finite stresses (NaN / Inf) at time ', vumat_time, ' (element ', blk%orig(e), &
                     ' of block ', blk%id, ' = ', trim(blk%name), ') -> element deleted.'
                  write(*, '(a,es10.3)') '  dt = ', dt
                  if (dt <= 0.0_dp) write(*, '(a)') '  from the initialisation call (t = 0, dt = 0): check the PROPS '// &
                     '(valeurs manquantes ou nulles -> divisions par zero), NSTATEV et le cas stepTime = 0 de la VUMAT.'
                  write(*, '(a,6es12.4)') '  stressNew = ', stressNew(k, :)
                  write(*, '(a,6es12.4)') '  strainInc = ', strainInc(k, :)
                  write(*, '(a,es12.4,a,es12.4,a,es12.4)') '  tempOld = ', tempOld(k), '  density = ', density(k), &
                     '  charLength = ', charLength(k)
                  write(*, '(a,i0,a)') '  PROPS received (', nprops, ') :'
                  do it = 1, nprops
                     write(*, '(a,i4,a,es16.8)') '    props(', it, ') = ', mat%usr%props(it)
                  end do
               end if
               !$omp end critical (vumat_msg)
            end if
         end if
         ! accumulated effective strain (eps_max criterion)
         p = (deps(1, k) + deps(2, k) + deps(3, k))/3.0_dp
         blk%statev(SV_EEFF, e) = blk%statev(SV_EEFF, e) + sqrt(2.0_dp/3.0_dp*((deps(1, k) - p)**2 &
            + (deps(2, k) - p)**2 + (deps(3, k) - p)**2 + 2.0_dp*sum(deps(4:6, k)**2)))
         if (dt > 0) blk%statev(SV_EEDOT, e) = sqrt(2.0_dp/3.0_dp*((deps(1, k) - p)**2 + (deps(2, k) - p)**2 &
            + (deps(3, k) - p)**2 + 2.0_dp*sum(deps(4:6, k)**2)))/dt
      end do
   end subroutine vumat_core

   !> Phase-field: degraded stress sd (global frame, SI) of the effective stress s for the damage d, and factor g
   !> applied to the hourglass stiffness. Degradation of the solver (g(d), split) or user subroutine vudegrade (block
   !> pf_udeg):
   !>    subroutine vudegrade(nblock, ndir, nshr, nstatev, nprops, cmname, props, dmg,
   !>                         stressEff, stateNew, stressNew, gHg)
   !> stressEff / stressNew (nblock, 6) in the frame and units of the VUMAT, stateNew the SDVs of the step (read only),
   !> gHg (nblock) degradation factor of the hourglass (default: (1-d)^2, unchanged if left negative).
   subroutine pf_stress(mat, blk, e, d, s, sd, g)
      type(material_t), intent(in) :: mat
      type(block_t), intent(in) :: blk
      integer,  intent(in) :: e
      real(dp), intent(in) :: d, s(6)
      real(dp), intent(out) :: sd(6), g
      external :: vudegrade_dispatch
      real(dp) :: se(1, 6), sn(1, 6), dm(1), gh(1), Q(3, 3), Qi(3, 3)
      integer :: ns, nstatev, nprops, ndir, nshr
      character(len=80) :: cmname
      if (.not. blk%pf_udeg) then
         g = pf_gb(blk, d, e); sd = pf_degrade(s, g, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
         return
      end if
      ns = 0
      if (allocated(blk%sdv)) ns = size(blk%sdv, 1)
      if (ns == 0) error stop 'Phase-field vudegrade: the material of the block is not a VUMAT'
      nstatev = mat%usr%nstatev; nprops = mat%usr%nprops
      ndir = 3; nshr = 3; cmname = mat%name
      se(1, :) = s*mat%usr%us
      if (allocated(blk%uax)) then
         Q = reshape(blk%uax(1:9, e), [3, 3])
         if (blk%skew) then
            Qi = inv33(Q)
            se(1, :) = mat_to_sym(matmul(Qi, matmul(sym_to_mat(se(1, :)), transpose(Qi))))
         else
            se(1, :) = mat_to_sym(matmul(transpose(Q), matmul(sym_to_mat(se(1, :)), Q)))
         end if
      end if
      sn = se; dm(1) = d; gh(1) = -1
      if (mat%usr%serial) then
         !$omp critical (vumat_call)
         call vudegrade_dispatch(mat%usr%ifile, 1, ndir, nshr, nstatev, nprops, cmname, mat%usr%props, dm, &
                                 se, blk%sdv(:, e), sn, gh)
         !$omp end critical (vumat_call)
      else
         call vudegrade_dispatch(mat%usr%ifile, 1, ndir, nshr, nstatev, nprops, cmname, mat%usr%props, dm, &
                                 se, blk%sdv(:, e), sn, gh)
      end if
      if (allocated(blk%uax)) sn(1, :) = mat_to_sym(matmul(Q, matmul(sym_to_mat(sn(1, :)), transpose(Q))))
      sd = sn(1, :)/mat%usr%us
      g = gh(1)
      if (.not. (g >= 0.0_dp)) g = pf_gb(blk, d, e)
      g = min(g, 1.0_dp)
      if (.not. all(abs(sd) <= huge(1.0_dp))) then  ! non-finite result: degradation of the solver
         g = pf_gb(blk, d, e); sd = pf_degrade(s, g, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
      end if
   end subroutine pf_stress

   !> Block / part concerned and, for the first element hit, indices of the non-finite SDVs.
   subroutine sdv_list(blk, st, n, ns, k1, idel)
      type(block_t), intent(in) :: blk
      integer, intent(in) :: n, ns, k1, idel
      real(dp), intent(in) :: st(n, ns)
      integer :: k, j, nel, nb
      character(len=600) :: lst
      character(len=12) :: w
      nel = 0; lst = ''; nb = 0
      do k = 1, n
         if (blk%active(k1 + k - 1) == 0) cycle
         if (idel > 0 .and. idel <= ns) then
            if (st(k, idel) == 0.0_dp) cycle
         end if
         if (all(abs(st(k, :)) <= huge(1.0_dp))) cycle
         nel = nel + 1
         if (nel > 1) cycle
         do j = 1, ns
            if (abs(st(k, j)) <= huge(1.0_dp)) cycle
            nb = nb + 1
            if (len_trim(lst) < 560) then
               write(w, '(i0)') j
               lst = trim(lst)//' '//trim(w)
            end if
            if (nb == 1) write(*, '(a,i0,a,a)') '  block ', blk%id, ' = ', trim(blk%name)
         end do
         write(*, '(a,i0,a,i0,a,a)') '  element ', blk%orig(k1 + k - 1), ' of the block: non-finite SDVs (', nb, ') :', &
            trim(lst)
      end do
      if (nel > 1) write(*, '(a,i0,a)') '  (', nel, ' elements affected in this chunk)'
   end subroutine sdv_list

end module cobra_vumat

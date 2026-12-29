!> Initialisation and explicit time loop (central differences).
module cobra_solver
   use cobra_kinds
   use cobra_material
   use cobra_model
   use cobra_hex8r
   use cobra_hex8
   use cobra_tet4
   use cobra_el2d
   use cobra_sph
   use cobra_pcontact
   use cobra_phasefield
   use cobra_io
   use cobra_contact
   use cobra_kinematics, only: inv3
   use cobra_interaction
   use cobra_loads
   use cobra_vumat
   use cobra_cohesive
   use cobra_restart
   use cobra_remesh
   use cobra_mat_elastic, only: elastic_temp_factor, elastic_rate_factor, elastic_is_hyper, inv6, &
                                ELAS_ORTHOTROPIC, ELAS_RICHETON
   !$ use omp_lib
   implicit none
   private
   public :: setup_model, run_simulation

   !> Breakdown of the computing time (s): elements, contact (detection + forces), cohesive interfaces, surface rebuild
   !> after erosion, output.
   real(dp) :: tm_elem = 0, tm_cont = 0, tm_coh = 0, tm_rebuild = 0, tm_out = 0, tm_int = 0, tm_acc = 0, tm_ld = 0, &
               tm_asm = 0, tm_tie = 0, &
                tm_cupd = 0, tm_cneed = 0, tm_cdet = 0, tm_ckin = 0, tm_pf = 0

   !> Tracking of the element with the smallest critical time step once the step has dropped (< 0.5 x the initial step):
   !> a history of the last steps (time, step, V/V0, le, c, stresses, SDV) is printed with the step-collapse diagnostic,
   !> to show what drifted (geometry, wave speed, SDV...).
   integer, parameter :: HN = 10
   integer  :: hb = 0, he = 0, hn_ = 0, hi_ = 0
   real(dp) :: ht(HN), hdt(HN), hjr(HN), hle(HN), hcw(HN), hst(6, HN)
   real(dp), allocatable :: hsdv(:, :)

contains

   !> Largest |amplitude| reached by each boundary condition (1 without amplitude).
   function bc_amp_max(m) result(f)
      type(model_t), intent(in) :: m
      real(dp) :: f(m%nbc)
      integer :: i
      f = 1
      do i = 1, m%nbc
         if (m%bc_amp(i) > 0) f(i) = maxval(abs(m%amps(m%bc_amp(i))%a))
      end do
   end function bc_amp_max

   !> Current moduli (Pa) of the element eo (original index) of block ib in the frame of an interface (normal n,
   !> tangents t1, t2): En (normal), G1, G2 (shear along t1, t2), undamaged. Built-in laws: elastic state (temperature,
   !> strain rate of Richeton, material axes of the orthotropic laws; hyperelastic laws: initial moduli); VUMAT: SDVs
   !> ksdv (in the units of the VUMAT). ok = .false. if the element is eroded or the moduli are not available.
   subroutine elem_moduli(m, ib, eo, ksdv, n, t1, t2, En, G1, G2, ok)
      type(model_t), intent(in) :: m
      integer, intent(in) :: ib, eo, ksdv(3)
      real(dp), intent(in) :: n(3), t1(3), t2(3)
      real(dp), intent(out) :: En, G1, G2
      logical, intent(out) :: ok
      real(dp) :: sv(NSV), f, S(6, 6), Q(3, 3), sd(3)
      integer :: e, g, k, ks(3)
      ok = .false.; En = 0; G1 = 0; G2 = 0
      if (ib < 1 .or. ib > m%nblock) return
      associate (blk => m%blocks(ib), mat => m%mats(m%blocks(ib)%matid))
         if (eo < 1 .or. eo > size(blk%pos)) return
         e = blk%pos(eo)
         if (blk%active(e) == 0) return
         if (mat%usr%on) then  ! VUMAT: SDVs (average of the points of a C3D8)
            ks = ksdv
            if (ks(3) < 1) ks(3) = ks(2)
            if (any(ks < 1) .or. any(ks > mat%usr%nstatev)) return
            sd = 0
            if (associated(blk%gp)) then
               do g = 1, NGP8
                  sd = sd + blk%gp%sdv(ks, NGP8*(e - 1) + g)
               end do
               sd = sd/NGP8
            else
               sd = blk%sdv(ks, e)
            end if
            sd = sd/mat%usr%us
            En = sd(1); G1 = sd(2); G2 = sd(3)
            ok = En > 0.0_dp .and. G1 > 0.0_dp .and. G2 > 0.0_dp
            if (ok .or. any(sd /= 0.0_dp)) return
            ! SDVs not yet written by the VUMAT (start of the computation): reference stiffness of the material
            if (mat%usr%oref) then  ! orthotropic reference (material axes taken as the global axes)
               S = mat%usr%Sref
               call dir_moduli(S, n, t1, t2, En, G1, G2)
            else
               En = mat%el%E; G1 = mat%el%G; G2 = G1
            end if
            ok = En > 0.0_dp .and. G1 > 0.0_dp .and. G2 > 0.0_dp
            return
         end if
         if (associated(blk%gp)) then
            sv = blk%gp%statev(:, NGP8*(e - 1) + 1)
         else
            sv = blk%statev(:, e)
         end if
         if (elastic_is_hyper(mat%el)) then  ! initial small-strain moduli
            G1 = mat%el%G; G2 = G1
            En = 9.0_dp*mat%el%K*mat%el%G/max(3.0_dp*mat%el%K + mat%el%G, tiny(1.0_dp))
         else if (mat%el%model == ELAS_ORTHOTROPIC) then  ! directional moduli in the material axes
            f = elastic_temp_factor(mat%el, sv(2))
            S = inv6(mat%el%C)/f
            Q = reshape(sv(4:12), [3, 3])
            call dir_moduli(S, matmul(transpose(Q), n), matmul(transpose(Q), t1), matmul(transpose(Q), t2), &
                            En, G1, G2)
         else  ! isotropic (E(T)), Richeton E(T, rate)
            f = elastic_temp_factor(mat%el, sv(2))
            if (mat%el%model == ELAS_RICHETON) f = elastic_rate_factor(mat%el, sv(2), sv(SV_EEDOT))
            En = mat%el%E*f; G1 = mat%el%G*f; G2 = G1
         end if
         ok = En > 0.0_dp .and. G1 > 0.0_dp
      end associate
   end subroutine elem_moduli

   !> Directional moduli of a compliance S (material axes): En = 1/(n.S.n) for a normal stress on the plane of
   !> normal n, G1, G2 = shear moduli on that plane in the directions t1, t2 (all in the material axes).
   pure subroutine dir_moduli(S, nm, t1, t2, En, G1, G2)
      real(dp), intent(in) :: S(6, 6), nm(3), t1(3), t2(3)
      real(dp), intent(out) :: En, G1, G2
      real(dp) :: sg(6), ep(6), am(3), f
      integer :: k
      sg = [nm(1)**2, nm(2)**2, nm(3)**2, nm(1)*nm(2), nm(2)*nm(3), nm(3)*nm(1)]
      ep = matmul(S, sg)
      En = 1.0_dp/max(ep(1)*nm(1)**2 + ep(2)*nm(2)**2 + ep(3)*nm(3)**2 + ep(4)*nm(1)*nm(2) &
                      + ep(5)*nm(2)*nm(3) + ep(6)*nm(3)*nm(1), tiny(1.0_dp))
      do k = 1, 2
         if (k == 1) then
            am = t1
         else
            am = t2
         end if
         sg = [2*nm(1)*am(1), 2*nm(2)*am(2), 2*nm(3)*am(3), nm(1)*am(2) + nm(2)*am(1), &
               nm(2)*am(3) + nm(3)*am(2), nm(3)*am(1) + nm(1)*am(3)]
         ep = matmul(S, sg)
         f = 2.0_dp*(ep(1)*nm(1)*am(1) + ep(2)*nm(2)*am(2) + ep(3)*nm(3)*am(3)) &
             + ep(4)*(nm(1)*am(2) + nm(2)*am(1)) + ep(5)*(nm(2)*am(3) + nm(3)*am(2)) &
             + ep(6)*(nm(3)*am(1) + nm(1)*am(3))
         if (k == 1) then
            G1 = 1.0_dp/max(f, tiny(1.0_dp))
         else
            G2 = 1.0_dp/max(f, tiny(1.0_dp))
         end if
      end do
   end subroutine dir_moduli

   !> Target stiffnesses of the springs of an interface with stiffness from the adjacent elements: K = M / t_i, M the
   !> moduli of the two elements in series (harmonic mean; one side only if the other is not available), filtered
   !> with the time constant of the interface (tau > 0).
   subroutine coh_target(m, c, dt)
      type(model_t), intent(in) :: m
      type(coh_t), intent(inout) :: c
      real(dp), intent(in) :: dt
      real(dp) :: n(3), t1(3), t2(3), a(3), b(3), kt(3), alf
      logical :: ok, oka, okb
      integer :: j
      alf = 1.0_dp
      if (c%rtau > 0.0_dp .and. dt > 0.0_dp) alf = dt/(dt + c%rtau)
      !$omp parallel do schedule(static) default(shared) private(j, n, t1, t2, a, b, kt, ok, oka, okb)
      do j = 1, c%ns
         call coh_frame(c, j, m%xc, n, t1, t2, ok)
         if (.not. ok) cycle
         call elem_moduli(m, int(c%eref(1, j)), int(c%eref(2, j)), c%ksdv, n, t1, t2, a(1), a(2), a(3), oka)
         call elem_moduli(m, int(c%eref(3, j)), int(c%eref(4, j)), c%ksdv, n, t1, t2, b(1), b(2), b(3), okb)
         if (oka .and. okb) then
            kt = 2.0_dp*a*b/(a + b)
         else if (oka) then
            kt = a
         else if (okb) then
            kt = b
         else
            cycle  ! both eroded or not available: stiffness kept
         end if
         kt = kt/c%tint
         if (all(c%ktar(:, j) <= 0.0_dp)) then
            c%ktar(:, j) = kt
         else
            c%ktar(:, j) = c%ktar(:, j) + alf*(kt - c%ktar(:, j))
         end if
      end do
      !$omp end parallel do
   end subroutine coh_target

   !> Active element with the smallest critical time step; appends its state to the history.
   subroutine watch_critical(m, t)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: t
      real(dp) :: bmin, dmin
      integer :: ib, e, eb, ee, ns, k
      dmin = huge(1.0_dp); eb = 0
      do ib = 1, m%nblock
         if (.not. allocated(m%blocks(ib)%edt)) cycle
         bmin = huge(1.0_dp)
         !$omp parallel do schedule(static) reduction(min:bmin)
         do e = 1, m%blocks(ib)%nel
            if (m%blocks(ib)%active(e) /= 0) bmin = min(bmin, m%blocks(ib)%edt(e))
         end do
         !$omp end parallel do
         if (bmin < dmin) then
            dmin = bmin; eb = ib
         end if
      end do
      if (eb == 0) return
      ee = 0
      do e = 1, m%blocks(eb)%nel
         if (m%blocks(eb)%active(e) /= 0 .and. m%blocks(eb)%edt(e) <= dmin) then
            ee = e; exit
         end if
      end do
      if (ee == 0) return
      if (eb /= hb .or. ee /= he) then  ! different element: start a new history
         hb = eb; he = ee; hn_ = 0; hi_ = 0
      end if
      hi_ = mod(hi_, HN) + 1; hn_ = min(hn_ + 1, HN)
      associate (blk => m%blocks(eb))
         ht(hi_) = t; hdt(hi_) = blk%edt(ee); hjr(hi_) = blk%jr(ee)
         hle(hi_) = blk%lec(1, ee); hcw(hi_) = blk%lec(2, ee); hst(:, hi_) = blk%stress(:, ee)
         if (allocated(blk%sdv)) then
            ns = min(m%mats(blk%matid)%usr%nstatev, size(blk%sdv, 1))
            if (allocated(hsdv)) then
               if (size(hsdv, 1) /= ns) deallocate(hsdv)
            end if
            if (.not. allocated(hsdv)) allocate(hsdv(max(ns, 1), HN), source=0.0_dp)
            do k = 1, ns
               hsdv(k, hi_) = blk%sdv(k, ee)
            end do
         end if
      end associate
   end subroutine watch_critical


   !> Wall-clock time in seconds (system_clock).
   real(dp) function wall() result(t)
      integer(i8) :: c, r
      call system_clock(c, r)
      t = real(c, dp)/real(r, dp)
   end function wall

   !> Colouring, initial volumes, lumped nodal masses, initial states.
   subroutine setup_model(m)
      type(model_t), intent(inout), target :: m
      character(len=16) :: envw
      integer :: iew
      integer :: ib, e, a, nd, i
      real(dp) :: xe8(3, 8), xe4(3, 4), b8(3, 8), b4(3, 4), vol, me, me4(4)

      call get_environment_variable('COBRA_DCK', envw, status=iew)
      if (iew == 0 .and. len_trim(envw) > 0) read(envw, *, iostat=iew) dc_kfac
      call get_environment_variable('COBRA_HGREC', envw, status=iew)
      if (iew == 0 .and. len_trim(envw) > 0) read(envw, *, iostat=iew) hg_rec
      call get_environment_variable('COBRA_BVDIR', envw, status=iew)
      if (iew == 0) bv_dir = trim(envw) /= '0'
      call get_environment_variable('COBRA_C3D8_BBAR', envw, status=iew)
      if (iew == 0) hex8_bbar = trim(envw) /= '0'
      allocate(m%u(3, m%nnode), source=0.0_dp)
      allocate(m%a(3, m%nnode), m%fint(3, m%nnode), m%fext(3, m%nnode), source=0.0_dp)
      allocate(m%fcon(3, m%nnode), source=0.0_dp)
      allocate(m%mass(m%nnode), m%inv_mass(m%nnode), source=0.0_dp)

      if (m%nblock > 0) then
         if (len_trim(m%blocks(1)%name) > 0) then  ! block -> part mapping (messages)
            write(*, '(a)') '  blocks:'
            do ib = 1, m%nblock
               write(*, '(a,i4,a,a)') '    block', ib, ' : ', trim(m%blocks(ib)%name)
            end do
         end if
      end if
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib), mat => m%mats(m%blocks(ib)%matid))
            if (blk%rm_child) then  ! local remeshing reserve: slots per colour
               call rm_child_init(blk)
            else
               call color_block(blk, m%nnode)
               ! Weibull strengths (PF-CZM) read in file order: colour order
               if (allocated(blk%pf_fte)) blk%pf_fte = blk%pf_fte(blk%orig)
            end if
            blk%id = ib
            allocate(blk%edt(blk%nel), blk%edt0(blk%nel), source=huge(1.0_dp))
            allocate(blk%lec(4, blk%nel), source=1.0_sp)
            if (blk%ero_jc > 0.0_dp) allocate(blk%dt_jc0(blk%nel), source=0.0_sp)
            allocate(blk%jr(blk%nel), source=1.0_dp)
            allocate(blk%stress(6, blk%nel), source=0.0_dp)
            allocate(blk%statev(NSV, blk%nel), source=0.0_dp)
            allocate(blk%vol0(blk%nel))
            if (blk%etype == ETYPE_SPH) then
               call sph_init(blk)
               if (blk%sph_link > 0) then  ! reserve particles: eroded elements of the linked block
                  if (blk%sph_link > m%nblock) error stop 'SPH: invalid linked block'
                  if (m%blocks(blk%sph_link)%nel /= blk%nel) error stop 'SPH: linked block size mismatch'
                  blk%sph_fail = -1; blk%active = 0; blk%sph_nlive = 0
                  m%blocks(blk%sph_link)%sph_to = ib
                  if (blk%sph_fmode > 0) allocate(m%blocks(blk%sph_link)%ero_st(7, blk%nel), source=0.0_sp)
                  write(*, '(a,i0,a,i0,a)') '  block ', ib, ': eroded elements of block ', blk%sph_link, &
                     ' converted to SPH particles'
               end if
               if (blk%sph_fmode > 0) then  ! failed particles: residual behaviour
                  if (blk%sph_fpar(1) <= 0.0_dp) blk%sph_fpar(1) = mat%el%K
                  if (blk%sph_fpar(2) <= 0.0_dp) blk%sph_fpar(2) = mat%el%G
                  if (blk%sph_fpar(1) <= 0.0_dp) blk%sph_fpar(1) = mat_wave_modulus(mat)/3.0_dp
                  if (blk%sph_fpar(2) <= 0.0_dp) blk%sph_fpar(2) = 0.3_dp*blk%sph_fpar(1)
                  if (blk%sph_fmode == 2 .and. (blk%sph_fpar(5) <= 0.0_dp .or. blk%sph_fpar(6) <= 0.0_dp)) &
                     error stop 'SPH failed particles (granular): sigma_HEL and P_HEL must be > 0'
                  allocate(blk%sph_jref(blk%nel), source=0.0_dp)
                  if (blk%sph_fmode == 1) then
                     write(*, '(a,i0,a,es10.3,a)') '  block ', ib, ': failed particles keep a compaction pressure ' &
                        //'(no tension, no shear), K = ', blk%sph_fpar(1), ' Pa'
                  else
                     write(*, '(a,i0,a,es10.3,a,es10.3,a,f6.3,a,f6.3,a,es10.3,a,es10.3,a,es10.3)') '  block ', ib, &
                        ': failed particles granular (comminuted): K = ', blk%sph_fpar(1), ', G = ', blk%sph_fpar(2), &
                        ', q <= B sHEL (p/PHEL)^M, B = ', blk%sph_fpar(3), ', M = ', blk%sph_fpar(4), &
                        ', sHEL = ', blk%sph_fpar(5), ', PHEL = ', blk%sph_fpar(6), ', q_max = ', blk%sph_fpar(7)
                  end if
               end if
               write(*, '(a,i0,a,i0,a,es10.3,a,es10.3,a,f5.2,a,f5.2)') '  block ', ib, ': SPH, ', blk%nel, &
                  ' particles, smoothing length ', minval(blk%sph_h), ' - ', maxval(blk%sph_h), &
                  ' m, artificial viscosity alpha = ', blk%sph_alpha, ', beta = ', blk%sph_beta
               do e = 1, 3
                  if (blk%sph_pside(e) /= 0) write(*, '(a,i0,a,a,a,es11.4,a)') '  block ', ib, &
                     ': SPH symmetry plane (mirror particles) ', 'xyz'(e:e), ' = ', blk%sph_pval(e), ' m'
               end do
            end if
            blk%statev(2, :) = mat%T0
            do e = 1, blk%nel
               call mat_init_state(mat, blk%statev(:, e))
            end do
            if (allocated(blk%temp0)) then  ! initial temperature field (per element)
               do e = 1, blk%nel
                  blk%statev(2, e) = blk%temp0(blk%orig(e))
               end do
            end if
            if (allocated(blk%axes0) .and. mat_is_ortho(mat)) then  ! per-element axes (composite plies)
               do e = 1, blk%nel
                  blk%statev(4:12, e) = blk%axes0(:, blk%orig(e))
               end do
               write(*, '(a,i0,a,a)') '  block ', ib, ': material axes defined per element', &
                  merge(' (non-orthonormal frame)', '                        ', blk%skew)
            end if
            if (allocated(blk%axes0) .and. mat%usr%on) then  ! VUMAT: local orientation (*ORIENTATION)
               allocate(blk%uax(9, blk%nel))
               do e = 1, blk%nel
                  blk%uax(:, e) = blk%axes0(:, blk%orig(e))
               end do
               write(*, '(a,i0,a,a)') '  block ', ib, ': VUMAT in local material axes', &
                  merge(' (non-orthonormal frame)', '                        ', blk%skew)
            end if
            if (blk%pf_on .and. (blk%pf_drv > 0 .or. blk%pf_udeg)) then  ! phase field driven by the VUMAT
               if (.not. mat%usr%on) error stop 'Phase-field: SDV driving energy / vudegrade need a VUMAT material'
               if (blk%pf_drv > mat%usr%nstatev) error stop 'Phase-field: driving-energy SDV > NSTATEV'
               if (blk%pf_drv > 0) write(*, '(a,i0,a,i0,a)') '  block ', ib, ': phase-field driving energy = SDV ', &
                  blk%pf_drv, ' of the VUMAT'
               if (blk%pf_udeg) write(*, '(a,i0,a)') '  block ', ib, ': phase-field degradation by the user '// &
                  'subroutine vudegrade'
            end if
            if (mat%usr%on) then  ! VUMAT: SDV, energies, F of the previous step
               allocate(blk%sdv(max(mat%usr%nstatev, 1), blk%nel), blk%uen(2, blk%nel), source=0.0_dp)
               allocate(blk%fold(9, blk%nel), source=0.0_dp)
               blk%fold(1:3, :) = 1.0_dp
               allocate(blk%uold(6, blk%nel), source=0.0_dp)
               blk%uold(1:3, :) = 1.0_dp
               call get_environment_variable('COBRA_EFFWAVE', envw, status=iew)
               if (iew /= 0 .or. trim(envw) /= '0') &  ! (COBRA_EFFWAVE=0: elastic modulus only)
                  allocate(blk%mwv(blk%nel), source=mat_wave_modulus(mat))  ! effective wave speed (critical time step)
               write(*, '(a,i0,a,a,a,i0,a,i0)') '  block ', ib, ': VUMAT, material ', trim(mat%name), &
                  ', NSTATEV = ', mat%usr%nstatev, ', NPROPS = ', mat%usr%nprops
               if (mat%usr%serial) write(*, '(a)') '         WARNING: persistent local variables -> serial VUMAT '// &
                  'calls (one thread at a time, much slower)'
            end if
            if (mat_has_network(mat) .and. .not. allocated(blk%mwv)) &  ! network in parallel: tangent measured
               allocate(blk%mwv(blk%nel), source=mat_wave_modulus(mat))  ! (stiffening near locking, time step)
            if (blk%etype == ETYPE_C3D8R .and. (blk%hg_type == HG_STIFFNESS .or. blk%hg_type == HG_COMBINED &
                                                .or. blk%hg_type == HG_ENHANCED)) then
               allocate(blk%hgf(12, blk%nel), source=0.0_dp)
               allocate(blk%hgo(blk%nel), source=1.0_sp)
            end if
            if (blk%etype == ETYPE_QUAD4R .and. (blk%hg_type == HG_STIFFNESS .or. blk%hg_type == HG_COMBINED &
                                                 .or. blk%hg_type == HG_ENHANCED)) &
               allocate(blk%hgf(12, blk%nel), source=0.0_dp)
            if (etype_is_2d(blk%etype)) then  ! 2D block: formulation, thickness, hourglass
               if (blk%pmode == PM_STRESS) allocate(blk%thr(blk%nel), source=1.0_dp)
               if (blk%pmode == PM_AXI) then
                  write(*, '(a,i0,a,a,a)') '  block ', ib, ': ', trim(el2d_name(blk%etype, blk%pmode)), &
                     ', axisymmetric (x = radius, y = axis; forces and masses of the full ring)'
               else
                  write(*, '(a,i0,a,a,a,a,es10.3,a)') '  block ', ib, ': ', trim(el2d_name(blk%etype, blk%pmode)), &
                     merge(', plane stress, ', ', plane strain, ', blk%pmode == PM_STRESS), 'thickness ', blk%thick, ' m'
               end if
               if (blk%etype == ETYPE_QUAD4R) then
                  select case (blk%hg_type)
                  case (HG_VISCOUS)
                     write(*, '(a,i0,a,f6.3)') '  block ', ib, ': viscous hourglass  qv=', blk%qhv
                  case (HG_STIFFNESS, HG_ENHANCED)
                     if (blk%hg_type == HG_ENHANCED) write(*, '(a,i0,a)') '  block ', ib, &
                        ': enhanced hourglass not available in 2D -> stiffness hourglass'
                     write(*, '(a,i0,a,f6.3)') '  block ', ib, ': stiffness hourglass  qs=', blk%qhs
                  case (HG_COMBINED)
                     write(*, '(a,i0,a,f6.3,a,f6.3)') '  block ', ib, ': combined hourglass  qv=', blk%qhv, '  qs=', blk%qhs
                  case default
                     write(*, '(a,i0,a)') '  block ', ib, ': no hourglass control'
                  end select
               end if
               if (blk%etype == ETYPE_QUAD4) then
                  if (blk%pmode /= PM_STRESS) then
                     write(*, '(a,i0,a)') '  block ', ib, ': full integration (2x2 points, selective B-bar volumetric '// &
                        'part), no hourglass control'
                  else
                     write(*, '(a,i0,a)') '  block ', ib, ': full integration (2x2 points), no hourglass control'
                  end if
               end if
            end if
            if (blk%etype == ETYPE_C3D8R .and. blk%dc) then
               allocate(blk%hgd(12, blk%nel), source=0.0_sp)
               allocate(blk%kdo(blk%nel), source=0.0_sp)
            end if
            if (blk%etype == ETYPE_C3D8R) then  ! only the coefficients actually used are printed
               select case (blk%hg_type)
               case (HG_VISCOUS)
                  write(*, '(a,i0,a,f6.3)') '  block ', ib, ': viscous hourglass  qv=', blk%qhv
               case (HG_STIFFNESS)
                  write(*, '(a,i0,a,f6.3)') '  block ', ib, ': stiffness hourglass  qs=', blk%qhs
               case (HG_ENHANCED)
                  write(*, '(a,i0,a)') '  block ', ib, ': enhanced hourglass (assumed strain, exact bending)'
               case (HG_COMBINED)
                  write(*, '(a,i0,a,f6.3,a,f6.3)') '  block ', ib, ': combined hourglass (viscous + stiffness)  qv=', &
                     blk%qhv, '  qs=', blk%qhs
               case default
                  write(*, '(a,i0,a)') '  block ', ib, ': no hourglass control'
               end select
            end if
            if (mat%usr%oref) then
               write(*, '(a,i0,a,es10.3,a,3es10.3,a)') '  block ', ib, &
                  ': VUMAT orthotropic reference stiffness (replaces E, nu): wave modulus ', mat%usr%wref, &
                  ' Pa (C11, C22, C33 =', mat%usr%Cref(1, 1), mat%usr%Cref(2, 2), mat%usr%Cref(3, 3), ')'
               if (blk%etype == ETYPE_C3D8R .and. blk%hg_type == HG_ENHANCED) &
                  write(*, '(a,i0,a)') '  block ', ib, ': enhanced hourglass in the material axes (orthotropic stiffness)'
            end if
            if (blk%etype == ETYPE_C3D8R .and. blk%hg_tan .and. blk%hg_type == HG_ENHANCED .and. mat%usr%oref) then
               allocate(blk%hgr6(6, blk%nel), source=1.0_sp)
               write(*, '(a,i0,a,f6.3,a)') '  block ', ib, ': hourglass stiffness scaled by the tangent moduli, per ' &
                  //'material direction (min ratio', blk%hg_rmin, ')'
            else if (blk%etype == ETYPE_C3D8R .and. blk%hg_tan .and. (blk%hg_type == HG_STIFFNESS .or. &
                blk%hg_type == HG_COMBINED .or. blk%hg_type == HG_ENHANCED)) then
               allocate(blk%hgr(blk%nel), source=1.0_sp)
               write(*, '(a,i0,a,f6.3,a)') '  block ', ib, ': hourglass stiffness scaled by the tangent shear modulus' &
                  //' (min ratio', blk%hg_rmin, ')'
            end if
            if (blk%etype == ETYPE_C3D8) then
               if (hex8_bbar) then
                  write(*, '(a,i0,a)') '  block ', ib, ': C3D8 full integration (2x2x2 points, selective B-bar ' &
                     //'volumetric part), no hourglass control'
               else
                  write(*, '(a,i0,a)') '  block ', ib, ': C3D8 plain full integration (2x2x2 points, no B-bar: ' &
                     //'volumetric locking possible), no hourglass control'
               end if
               if (blk%del_all) then
                  write(*, '(a,i0,a)') '  block ', ib, ': C3D8 element deletion when all 8 points have failed ' &
                     //'(failed points carry no stress)'
                  if (blk%hg_part) write(*, '(a,i0,a,f6.3,a)') '  block ', ib, &
                     ': viscous hourglass control of the partly failed elements (qv =', &
                     merge(blk%qhv, 0.1_dp, blk%qhv > 0.0_dp), ' x failed fraction)'
               else if (.not. blk%split) then
                  write(*, '(a,i0,a)') '  block ', ib, ': C3D8 element deletion at the first failed point'
               end if
            end if
            if (blk%dc) write(*, '(a,i0,a,f6.3)') '  block ', ib, ': distortion control, limit ratio ', blk%dcr
            if (blk%ero_jc > 0) write(*, '(a,i0,a,f6.3)') '  block ', ib, &
               ': geometric erosion  minimum corner Jacobian (shape) < ', blk%ero_jc
            if (blk%ero_dtr + blk%ero_jmin + blk%ero_jmax + blk%ero_smax > 0) &
               write(*, '(a,i0,a,g10.3,a,g10.3,a,g10.3,a,es10.3,a)') '  block ', ib, &
               ': geometric erosion  dt/dt0 <', blk%ero_dtr, '  V/V0 <', blk%ero_jmin, '  V/V0 >', blk%ero_jmax, &
               '  stress >', blk%ero_smax, ' Pa  (0 = off)'
         end associate
      end do

      ! Interactions: slave nodes of the Ties, contact surfaces, initial overlaps
      allocate(m%tie_slave(m%nnode), source=0)
      do i = 1, m%ntie
         m%tie_slave(m%ties(i)%slave) = 1
      end do
      call rm_setup(m)  ! local remeshing (phase-field fracture)
      call rm_contacts_setup(m)  ! contact between crack faces, faces on the reserve sides
      if (m%ncont > 0) then
         call contacts_rebuild(m)
         call contacts_adjust_initial(m)
      end if

      do ib = 1, m%nblock
         if (m%blocks(ib)%rm_child) then  ! reserve: volumes and masses at creation
            m%blocks(ib)%vol0 = 1
            write(*, '(a,i0,a,i0,a,a,a)') '  block ', ib, ' : reserve of ', m%blocks(ib)%nel, ' ', &
               trim(merge('triangles ', 'C3D4      ', etype_is_2d(m%blocks(ib)%etype))), ' (local remeshing)'
            cycle
         end if
         associate (blk => m%blocks(ib), mat => m%mats(m%blocks(ib)%matid))
            do e = 1, blk%nel
               select case (blk%etype)
               case (ETYPE_SPH)
                  vol = blk%vol0(e)
                  if (blk%sph_link > 0) cycle  ! reserve: mass transferred at creation
               case (ETYPE_C3D8R, ETYPE_C3D8)
                  do a = 1, 8; xe8(:, a) = m%x0(:, blk%conn(a, e)); end do
                  call hex_bvec(xe8, b8, vol)
               case (ETYPE_C3D4)
                  do a = 1, 4; xe4(:, a) = m%x0(:, blk%conn(a, e)); end do
                  call tet_bvec(xe4, b4, vol)
               case (ETYPE_TRI3, ETYPE_QUAD4R, ETYPE_QUAD4)
                  xe4 = 0
                  do a = 1, blk%nnpe; xe4(:, a) = m%x0(:, blk%conn(a, e)); end do
                  vol = el2d_volume(blk%etype, blk%pmode, blk%thick, xe4)
                  if (vol > 0.0_dp .and. minval(el2d_point_areas(blk%etype, xe4)) <= 0.0_dp) vol = -1
                  if (vol > 0.0_dp) then  ! lumped masses (axisymmetric: row sums, more mass outwards)
                     call el2d_mass(blk%etype, blk%pmode, blk%thick, mat%rho0, xe4, me4)
                     blk%vol0(e) = vol
                     do a = 1, blk%nnpe
                        nd = blk%conn(a, e)
                        m%mass(nd) = m%mass(nd) + me4(a)
                     end do
                     cycle
                  end if
               end select
               if (vol <= 0.0_dp) then
                  write(*, '(a,i0,a,i0,a)') 'ERROR: negative initial volume, block ', ib, &
                     ', element ', blk%orig(e), ' (check the connectivity orientation)'
                  error stop 1
               end if
               blk%vol0(e) = vol
               ! Lumped (diagonal) mass matrix: mass shared equally between the element nodes
               me = mat%rho0*vol/blk%nnpe
               do a = 1, blk%nnpe
                  nd = blk%conn(a, e)
                  m%mass(nd) = m%mass(nd) + me
               end do
            end do
            write(*, '(a,i0,a,a,a,i0,a,i0,a)') '  block ', ib, ' : ', trim(etype_name(blk%etype)), ', ', &
               blk%nel, ' elements, ', blk%ncolor, ' colours'
         end associate
      end do

      ! 'Inversion' of the mass matrix: just a 1/m vector, computed once
      ! Tie: the mass of the slave nodes is carried by the master nodes
      allocate(m%mass_aug(m%nnode))
      m%mass_aug = m%mass
      do i = 1, m%ntie
         call tie_add_mass(m%ties(i), m%mass, m%mass_aug)
      end do
      if (m%ntie > 0) write(*, '(a,i0,a,i0,a)') '  ', m%ntie, ' Tie constraint(s), ', sum(m%ties(:)%ns), ' slave nodes'
      do i = 1, m%ncoh
         call coh_init(m%cohs(i), m%x0)
         if (m%cohs(i)%kvar) then  ! stiffness from the adjacent elements: initial moduli
            m%xc = m%x0
            call coh_target(m, m%cohs(i), 0.0_dp)
            m%cohs(i)%kj = m%cohs(i)%ktar
            write(*, '(a,i0,a,es10.3,a,3es10.3,a)') '  cohesive interface ', i, &
               ': stiffness from the adjacent elements (t_i = ', m%cohs(i)%tint, ' m), mean initial K =', &
               sum(m%cohs(i)%kj, dim=2)/max(m%cohs(i)%ns, 1), ' Pa/m'
            if (any(sum(m%cohs(i)%kj, dim=1) <= 0.0_dp)) write(*, '(a,i0,a)') '  WARNING: cohesive interface ', i, &
               ': no modulus for some springs (VUMAT without the SDVs of the moduli?): those springs carry no force'
         else
            m%dt_coh0 = min(m%dt_coh0, coh_dt(m%cohs(i), m%mass))
         end if
         m%dt_coh = min(m%dt_coh, coh_dt(m%cohs(i), m%mass))
         if (m%cohs(i)%ron) write(*, '(a,i0,a,f7.4,a,f7.4,a,es10.3,a)') '  cohesive interface ', i, &
            ': rate-dependent strengths (Ct = ', m%cohs(i)%rct, ') and energies (CG = ', m%cohs(i)%rcg, &
            '), reference rate ', m%cohs(i)%rref, ' m/s'
      end do
      if (m%ncoh > 0) write(*, '(a,i0,a,i0,a,es11.4,a)') '  ', m%ncoh, ' cohesive interface(s), ', &
         sum(m%cohs(:)%ns), ' slave nodes (spring critical step ', m%dt_coh, ' s)'
      if (m%ncont > 0) write(*, '(a,i0,a)') '  ', m%ncont, ' contact pair(s)'
      do i = 1, m%nhs
         write(*, '(a,i0,a,i0,a,i0,a,es10.3,a)') '  set history ', i, ': ', m%hsets(i)%nn, ' nodes, ', &
            m%hsets(i)%ne, ' elements, output every ', m%hsets(i)%dt, ' s'
      end do
      if (m%npc > 0) write(*, '(a,i0,a)') '  ', m%npc, ' SPH particle contact(s) (between SPH bodies)'
      where (m%mass_aug > 0.0_dp)
         m%inv_mass = 1.0_dp/m%mass_aug
      elsewhere
         m%inv_mass = 0.0_dp
      end where
      call pf_setup(m)  ! phase-field damage (if some blocks request it)
      do ib = 1, m%nblock  ! fully integrated hexahedra: state of the integration points
         if (m%blocks(ib)%etype == ETYPE_C3D8) call hex8_setup(m%blocks(ib))
         if (m%blocks(ib)%etype == ETYPE_QUAD4) call el2d_setup(m%blocks(ib))
      end do
      if (model_dim > 0) then  ! 2D model: plane z = 0, no out-of-plane motion
         m%x0(3, :) = 0; m%v(3, :) = 0
         if (model_dim == 2) then
            write(*, '(a)') '  2D axisymmetric model (x = radius, y = axis)'
         else
            write(*, '(a)') '  2D planar model'
         end if
      end if
      call rigid_setup(m)
   end subroutine setup_model

   !> Rigid bodies: nodes (union of the blocks of the part); translations / rotation are locked by the boundary
   !> conditions applied to its nodes (a BC on one dof of one node imposes that dof on the whole body; any BC locks the
   !> rotation).
   subroutine rigid_setup(m)
      type(model_t), intent(inout) :: m
      logical, allocatable :: mk(:)
      integer :: r, j, b, e, a, n, i
      if (m%nrb == 0) return
      allocate(mk(m%nnode))
      do r = 1, m%nrb
         associate (rb => m%rbs(r))
            if (rb%coupling) then  ! rigid coupling: given nodes, given locked dofs
               n = size(rb%nodes)
               allocate(rb%xold(3, n))
               rb%fixv = 0
               rb%mass = sum(m%mass(rb%nodes))
               if (.not. allocated(m%irb)) allocate(m%irb(m%nnode), source=0)
               if (any(m%irb(rb%nodes) /= 0)) error stop 'Coupling: node already in a rigid body or coupling'
               m%irb(rb%nodes) = r
               write(*, '(a,i0,a,i0,a,es11.4,a,3l2,a,3l2)') '  rigid coupling ', r, ': ', n, &
                  ' nodes tied to their centre of mass (', rb%mass, ' kg), translations blocked', rb%fix, &
                  ', rotations blocked', rb%lockr
               cycle
            end if
            mk = .false.
            do j = 1, rb%nb
               associate (blk => m%blocks(rb%blocks(j)))
                  do e = 1, blk%nel
                     do a = 1, blk%nnpe
                        mk(blk%conn(a, e)) = .true.
                     end do
                  end do
               end associate
            end do
            n = count(mk)
            allocate(rb%nodes(n), rb%xold(3, n))
            rb%nodes = pack([(i, i = 1, m%nnode)], mk)
            do i = 1, m%nbc
               if (.not. mk(m%bc_node(i))) cycle
               rb%fix(m%bc_dof(i)) = .true.; rb%fixv(m%bc_dof(i)) = m%bc_val(i); rb%fixbc(m%bc_dof(i)) = i
               rb%lockrot = .true.
            end do
            if (rb%lockrot) rb%lockr = .true.
            if (model_dim == 1) then  ! planar: rotation about z only, no out-of-plane translation
               rb%lockr(1:2) = .true.; rb%fix(3) = .true.; rb%fixv(3) = 0
            else if (model_dim == 2) then  ! axisymmetric: translation along the axis only
               rb%lockrot = .true.; rb%lockr = .true.
               rb%fix(1) = .true.; rb%fixv(1) = 0; rb%fix(3) = .true.; rb%fixv(3) = 0
            end if
            rb%mass = sum(m%mass(rb%nodes))
            if (.not. allocated(m%irb)) allocate(m%irb(m%nnode), source=0)
            m%irb(rb%nodes) = r
            write(*, '(a,i0,a,i0,a,i0,a,es11.4,a,3l2,a,l2)') '  rigid body ', r, ': ', rb%nb, ' block(s), ', n, &
               ' nodes, mass ', rb%mass, ' kg, translations imposed', rb%fix, ', rotation locked', rb%lockrot
            do j = 1, rb%nb
               b = rb%blocks(j)
               if (m%blocks(b)%name /= ' ') write(*, '(a,a)') '    block ', trim(m%blocks(b)%name)
            end do
         end associate
      end do
      if (allocated(m%invm)) call build_invm(m)  ! masses seen by the contact: those of the bodies
   end subroutine rigid_setup

   !> Rigid projection of the velocities: linear and angular momentum of the nodes are conserved, v_i = v_c + w x (x_i -
   !> c). store: positions and centre are saved (start of the step, before the update). dke: kinetic energy change
   !> (dissipated by the projection, counted with the contact).
   subroutine rigid_sync(m, store, dke)
      type(model_t), intent(inout) :: m
      logical, intent(in) :: store
      real(dp), intent(inout) :: dke
      integer :: r, k, nd
      real(dp) :: x(3), rr(3), Iq(3, 3), Ii(3, 3), det, mm, ke0, ke1, vn(3), dv(3), P(3), Pi(3), Li(3)
      do r = 1, m%nrb
         associate (rb => m%rbs(r))
            if (rb%coupling) rb%mass = sum(m%mass(rb%nodes))  ! (masses recomputed after remeshing)
            if (rb%mass <= 0.0_dp) cycle
            if (.not. allocated(rb%vlast)) allocate(rb%vlast(3, size(rb%nodes)))
            rb%c = 0; ke0 = 0
            do k = 1, size(rb%nodes)
               nd = rb%nodes(k); mm = m%mass(nd)
               rb%c = rb%c + mm*(m%x0(:, nd) + m%u(:, nd))
               ke0 = ke0 + 0.5_dp*mm*sum(m%v(:, nd)**2)
            end do
            rb%c = rb%c/rb%mass
            Iq = 0
            do k = 1, size(rb%nodes)
               nd = rb%nodes(k); mm = m%mass(nd)
               rr = m%x0(:, nd) + m%u(:, nd) - rb%c
               Iq = Iq - mm*rb_outer(rr, rr)
               Iq(1, 1) = Iq(1, 1) + mm*sum(rr*rr); Iq(2, 2) = Iq(2, 2) + mm*sum(rr*rr)
               Iq(3, 3) = Iq(3, 3) + mm*sum(rr*rr)
            end do
            if (.not. rb%init) then  ! first step: state taken from the nodal velocities
               P = 0; rb%L = 0
               do k = 1, size(rb%nodes)
                  nd = rb%nodes(k); P = P + m%mass(nd)*m%v(:, nd)
               end do
               rb%vc = P/rb%mass
               do k = 1, size(rb%nodes)
                  nd = rb%nodes(k)
                  rr = m%x0(:, nd) + m%u(:, nd) - rb%c
                  rb%L = rb%L + m%mass(nd)*rb_cross(rr, m%v(:, nd) - rb%vc)
               end do
               rb%init = .true.
            else  ! impulses received since the last projection
               P = rb%mass*rb%vc; Pi = 0; Li = 0
               do k = 1, size(rb%nodes)
                  nd = rb%nodes(k); mm = m%mass(nd)
                  if (.not. store) mm = rb%mass  ! contact impulses computed with the mass of the body
                  dv = m%v(:, nd) - rb%vlast(:, k)
                  rr = m%x0(:, nd) + m%u(:, nd) - rb%c
                  P = P + mm*dv
                  rb%L = rb%L + mm*rb_cross(rr, dv)
                  Pi = Pi + mm*dv; Li = Li + mm*rb_cross(rr, dv)
               end do
               rb%vc = P/rb%mass
            end if
            where (rb%fix) rb%vc = rb%fixv
            rb%w = 0
            if (all(rb%lockr)) then
               rb%L = 0
            else if (.not. any(rb%lockr)) then
               call inv3(Iq, Ii, det)
               if (abs(det) > 1.0e-30_dp*max(Iq(1, 1)*Iq(2, 2)*Iq(3, 3), tiny(1.0_dp))) rb%w = matmul(Ii, rb%L)
            else  ! rotations locked about some axes: w_b = 0,
               call partial_omega(Iq, rb%L, rb%lockr, rb%w)  ! I_ff w_f = L_f
               rb%L = matmul(Iq, rb%w)  ! compatible angular momentum (reactions of the locked axes)
            end if
            ke1 = 0
            do k = 1, size(rb%nodes)
               nd = rb%nodes(k)
               x = m%x0(:, nd) + m%u(:, nd)
               if (store) rb%xold(:, k) = x
               vn = rb%vc + rb_cross(rb%w, x - rb%c)
               m%v(:, nd) = vn
               rb%vlast(:, k) = vn
               ke1 = ke1 + 0.5_dp*m%mass(nd)*sum(vn**2)
            end do
            if (store) then  ! projection after the forces: kinetic energy difference
               dke = dke + (ke1 - ke0)
            else  ! contact impulses: work = impulse . final velocity
               dke = dke + sum(Pi*rb%vc) + sum(Li*rb%w)
            end if
         end associate
      end do
   end subroutine rigid_sync

   !> Rigid positions at the end of the step: x_i = c + dt v_c + R(w dt) (x_i^n - c), from the positions saved at the
   !> start of the step (exact Rodrigues rotation, no drift of the shape).
   subroutine rigid_move(m, dt)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: dt
      integer :: r, k, nd
      real(dp) :: c0(3), th(3), a, Kx(3, 3), Rm(3, 3), mm
      do r = 1, m%nrb
         associate (rb => m%rbs(r))
            if (rb%mass <= 0.0_dp) cycle
            c0 = 0
            do k = 1, size(rb%nodes)
               mm = m%mass(rb%nodes(k)); c0 = c0 + mm*rb%xold(:, k)
            end do
            c0 = c0/rb%mass
            th = rb%w*dt; a = norm2(th)
            Rm = 0; Rm(1, 1) = 1; Rm(2, 2) = 1; Rm(3, 3) = 1
            if (a > 0.0_dp) then
               Kx = 0
               Kx(1, 2) = -th(3)/a; Kx(1, 3) = th(2)/a; Kx(2, 1) = th(3)/a
               Kx(2, 3) = -th(1)/a; Kx(3, 1) = -th(2)/a; Kx(3, 2) = th(1)/a
               Rm = Rm + sin(a)*Kx + (1.0_dp - cos(a))*matmul(Kx, Kx)
            end if
            do k = 1, size(rb%nodes)
               nd = rb%nodes(k)
               m%u(:, nd) = c0 + dt*rb%vc + matmul(Rm, rb%xold(:, k) - c0) - m%x0(:, nd)
            end do
         end associate
      end do
   end subroutine rigid_move

   !> Rotation of a body with some rotations locked (lk): w = 0 about the locked axes, I_ff w_f = L_f about the free
   !> axes (1 or 2 axes).
   pure subroutine partial_omega(Iq, L, lk, w)
      real(dp), intent(in) :: Iq(3, 3), L(3)
      logical, intent(in) :: lk(3)
      real(dp), intent(out) :: w(3)
      integer :: f(3), nf, i
      real(dp) :: det
      w = 0; nf = 0
      do i = 1, 3
         if (.not. lk(i)) then
            nf = nf + 1; f(nf) = i
         end if
      end do
      if (nf == 1) then
         if (Iq(f(1), f(1)) > 0.0_dp) w(f(1)) = L(f(1))/Iq(f(1), f(1))
      else if (nf == 2) then
         det = Iq(f(1), f(1))*Iq(f(2), f(2)) - Iq(f(1), f(2))*Iq(f(2), f(1))
         if (abs(det) > 1.0e-30_dp*max(Iq(f(1), f(1))*Iq(f(2), f(2)), tiny(1.0_dp))) then
            w(f(1)) = (Iq(f(2), f(2))*L(f(1)) - Iq(f(1), f(2))*L(f(2)))/det
            w(f(2)) = (Iq(f(1), f(1))*L(f(2)) - Iq(f(2), f(1))*L(f(1)))/det
         end if
      end if
   end subroutine partial_omega

   !> Cross product a x b.
   pure function rb_cross(a, b) result(c)
      real(dp), intent(in) :: a(3), b(3)
      real(dp) :: c(3)
      c = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
   end function rb_cross

   !> Outer product a b^T (3x3).
   pure function rb_outer(a, b) result(c)
      real(dp), intent(in) :: a(3), b(3)
      real(dp) :: c(3, 3)
      integer :: i
      do i = 1, 3
         c(i, :) = a(i)*b
      end do
   end function rb_outer

   !> 1/mass per dof (0: prescribed dof) for the kinematic contact.
   subroutine build_invm(m)
      type(model_t), intent(inout) :: m
      integer :: i
      if (.not. allocated(m%invm)) allocate(m%invm(3, m%nnode))
      if (.not. allocated(m%bcfix)) then
         allocate(m%bcfix(3, m%nnode), source=.false.)
         do i = 1, m%nbc
            m%bcfix(m%bc_dof(i), m%bc_node(i)) = .true.
         end do
      end if
      if (.not. allocated(m%cinv)) allocate(m%cinv(m%nnode))
      do i = 1, m%nnode
         call set_invm(m, i)
      end do
   end subroutine build_invm

   !> Sets the per-dof inverse mass of node nd (0 on prescribed dofs; rigid-body nodes use the body mass).
   subroutine set_invm(m, nd)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: nd
      integer :: r
      if (.not. allocated(m%invm)) return
      m%cinv(nd) = m%inv_mass(nd)
      m%invm(:, nd) = merge(0.0_dp, m%inv_mass(nd), m%bcfix(:, nd))
      if (allocated(m%irb)) then  ! node of a rigid body: mass of the body (contact impulses)
         r = m%irb(nd)
         if (r > 0) then
            m%cinv(nd) = 1.0_dp/max(m%rbs(r)%mass, tiny(1.0_dp))
            m%invm(:, nd) = merge(0.0_dp, m%cinv(nd), m%rbs(r)%fix)
         end if
      end if
   end subroutine set_invm

   !> Eroded elements of the blocks linked to an SPH block: each newly eroded element becomes its own particle (element
   !> centre and mean velocity, mass rho0 V0 removed from its nodes, material state: stresses, state variables, VUMAT
   !> SDV). The eroded matter thus stays in the computation.
   subroutine spawn_particles(m, t)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: t
      integer :: ib, e, p, a, nd, ns, np_, nnew
      real(dp) :: xc(3), vc(3), me, Jv
      do ib = 1, m%nblock
         if (m%blocks(ib)%sph_to == 0) cycle
         associate (fe => m%blocks(ib), sb => m%blocks(m%blocks(ib)%sph_to), mat => m%mats(m%blocks(ib)%matid))
            if (.not. allocated(fe%was_on)) allocate(fe%was_on(fe%nel), source=1)
            nnew = 0
            do e = 1, fe%nel
               if (fe%was_on(e) == 0 .or. fe%active(e) /= 0) cycle
               fe%was_on(e) = 0
               p = sb%pos(fe%orig(e))
               if (sb%sph_fail(p) >= 0) cycle
               if (sb%sph_nlive >= 0) then  ! stored first: only the particles already created are computed
                  call sph_swap(sb, p, sb%sph_nlive + 1)
                  p = sb%sph_nlive + 1; sb%sph_nlive = p
               end if
               xc = 0; vc = 0
               do a = 1, fe%nnpe
                  nd = fe%conn(a, e)
                  xc = xc + m%x0(:, nd) + m%u(:, nd); vc = vc + m%v(:, nd)
               end do
               xc = xc/fe%nnpe; vc = vc/fe%nnpe
               me = mat%rho0*fe%vol0(e)
               do a = 1, fe%nnpe  ! element mass removed from its nodes
                  nd = fe%conn(a, e)
                  m%mass(nd) = max(m%mass(nd) - me/fe%nnpe, 0.0_dp)
                  m%mass_aug(nd) = max(m%mass_aug(nd) - me/fe%nnpe, 0.0_dp)
                  if (m%mass_aug(nd) > 1.0e-9_dp*me) then
                     m%inv_mass(nd) = 1.0_dp/m%mass_aug(nd)
                  else
                     m%inv_mass(nd) = 0  ! orphan node: no element left
                  end if
                  call set_invm(m, nd)
               end do
               np_ = sb%conn(1, p)
               m%u(:, np_) = xc - m%x0(:, np_); m%v(:, np_) = vc
               m%mass(np_) = me; m%mass_aug(np_) = me; m%inv_mass(np_) = 1.0_dp/me
               call set_invm(m, np_)
               Jv = max(fe%jr(e), 1.0e-3_dp)
               sb%sph_j(p) = Jv
               sb%sph_h(p) = sb%sph_h0in(sb%orig(p))*min(max(Jv**(1.0_dp/3.0_dp), 0.5_dp), 2.0_dp)
               sb%stress(:, p) = fe%stress(:, e)
               if (fe%pf_on) then
                  if (fe%pf_udeg) then
                     sb%stress(:, p) = fe%pf_sd(:, e)  ! last degraded stress (vudegrade)
                  else
                     sb%stress(:, p) = pf_degrade(fe%stress(:, e), pf_gb(fe, fe%pf_de(e), e), fe%pf_split, &
                                                  fe%pf_bk, fe%pf_gm, fe%pf_gst)
                  end if
               end if
               sb%statev(:, p) = fe%statev(:, e)
               if (allocated(fe%sdv) .and. allocated(sb%sdv)) then
                  ns = min(size(fe%sdv, 1), size(sb%sdv, 1))
                  sb%sdv(1:ns, p) = fe%sdv(1:ns, e); sb%uen(:, p) = fe%uen(:, e)
                  sb%fold(:, p) = fe%fold(:, e); sb%uold(:, p) = fe%uold(:, e)
                  sb%sph_f(:, p) = fe%fold(:, e)
               end if
               if (allocated(fe%uax) .and. allocated(sb%uax)) sb%uax(:, p) = fe%uax(:, e)
               if (allocated(fe%mwv) .and. allocated(sb%mwv)) sb%mwv(p) = fe%mwv(e)
               sb%sph_fail(p) = 0; sb%active(p) = 1
               if (allocated(fe%ero_st)) then  ! material failure: particle failed from the start,
                  if (fe%ero_st(7, e) > 0.5_sp) then  ! stress at failure (continuous pressure)
                     sb%stress(:, p) = real(fe%ero_st(1:6, e), dp)
                     sb%sph_fail(p) = 1
                     call sph_fail_start(sb, p)
                  end if
               end if
               sb%edt0(p) = huge(1.0_dp)
               nnew = nnew + 1
            end do
            if (nnew > 0) then
               if (sb%sph_nspawn == 0) write(*, '(a,i0,a,i0,a,es11.4)') '  block ', ib, &
                  ': first eroded elements converted to SPH particles (block ', fe%sph_to, ') at time ', t
               sb%sph_nspawn = sb%sph_nspawn + nnew
               if (allocated(sb%sph_xr)) deallocate(sb%sph_xr, sb%sph_hr)  ! neighbours to rebuild
            end if
         end associate
      end do
   end subroutine spawn_particles

   !> Internal forces of all blocks. Loop over colours: elements of the same colour share no node, so the assembly is
   !> conflict-free.
   subroutine internal_forces(m, dt, eint, ehg, evis, dtmin, nneg, nero)
      type(model_t), intent(inout) :: m
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, ehg, evis
      real(dp), intent(out)   :: dtmin
      integer,  intent(out)   :: nneg, nero
      integer :: ib, c, ic, nch, k1, k2, kb, ke, i
      real(dp) :: ei0, eh0, dts

      !$omp parallel do schedule(static)
      do i = 1, m%nnode
         m%fint(1, i) = 0.0_dp
         m%fint(2, i) = 0.0_dp
         m%fint(3, i) = 0.0_dp
      end do
      !$omp end parallel do

      dtmin = huge(1.0_dp); nneg = 0; nero = 0
      do ib = 1, m%nblock
         ei0 = eint; eh0 = ehg
         associate (blk => m%blocks(ib))
            if (blk%etype == ETYPE_SPH) then
               call sph_block(blk, m%mats(blk%matid), m%ctrl, m%x0, m%u, m%v, m%mass, m%fint, dt, &
                              eint, evis, dtmin, nero)
               m%blocks(ib)%eint_b = m%blocks(ib)%eint_b + (eint - ei0)
               cycle
            end if
            if (blk%rigid .and. blk%rigid_dt > 0.0_dp) then  ! rigid body: neither stresses nor forces
               dtmin = min(dtmin, blk%rigid_dt)
               cycle
            end if
            dts = dtmin
            if (blk%rigid) dtmin = huge(1.0_dp)
            do c = 1, blk%ncolor
               kb = blk%cptr(c); ke = blk%cptr(c + 1) - 1
               if (blk%rm_child) ke = min(ke, kb + blk%rm_fill(c) - 1)  ! reserve: slots in use
               if (ke < kb) cycle
               nch = (ke - kb + NBLK)/NBLK
               !$omp parallel do schedule(dynamic) private(k1, k2) &
               !$omp reduction(+:eint, ehg, evis, nneg, nero) reduction(min:dtmin)
               do ic = 0, nch - 1
                  k1 = kb + ic*NBLK
                  k2 = min(k1 + NBLK - 1, ke)
                  select case (blk%etype)
                  case (ETYPE_C3D8R)
                     call hex8r_chunk(blk, m%mats(blk%matid), m%ctrl, m%x0, m%u, m%v, m%fint, &
                                      k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, m%mass)
                  case (ETYPE_C3D4)
                     call tet4_chunk(blk, m%mats(blk%matid), m%ctrl, m%x0, m%u, m%v, m%fint, &
                                     k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero)
                  case (ETYPE_C3D8)
                     call hex8_chunk(blk, m%mats(blk%matid), m%ctrl, m%x0, m%u, m%v, m%fint, &
                                     k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, m%mass)
                  case (ETYPE_TRI3, ETYPE_QUAD4R, ETYPE_QUAD4)
                     call el2d_chunk(blk, m%mats(blk%matid), m%ctrl, m%x0, m%u, m%v, m%fint, &
                                     k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, m%mass)
                  end select
               end do
               !$omp end parallel do
            end do
            if (blk%rigid) then  ! elastic time step of the initial geometry (kept)
               blk%rigid_dt = dtmin
               blk%stress = 0
               dtmin = min(dts, dtmin)
            end if
         end associate
         m%blocks(ib)%eint_b = m%blocks(ib)%eint_b + (eint - ei0)
         m%blocks(ib)%ehg_b = m%blocks(ib)%ehg_b + (ehg - eh0)
      end do
   end subroutine internal_forces

   !> External loads at time t on the current geometry x: m%fext.
   subroutine external_loads(m, t, x)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: t, x(3, *)
      integer, allocatable :: act(:)
      integer :: i, f
      !$omp parallel do
      do i = 1, m%nnode
         m%fext(1, i) = 0
         m%fext(2, i) = 0
         m%fext(3, i) = 0
      end do
      !$omp end parallel do
      do i = 1, m%npl
         associate (pl => m%ploads(i))
            allocate(act(pl%nf))
            do f = 1, pl%nf
               associate (blk => m%blocks(pl%own(1, f)))
                  act(f) = blk%active(blk%pos(pl%own(2, f)))
               end associate
            end do
            call pressure_forces(pl, amp_value(m%amps, pl%amp, t), x, act, m%fext)
            deallocate(act)
         end associate
      end do
      do i = 1, m%ncl
         call nodal_forces(m%cloads(i), amp_value(m%amps, m%cloads(i)%amp, t), m%mass, m%fext)
      end do
   end subroutine external_loads

   !> Accelerations a = M^-1 (f_ext - f_int + f_contact): penalty contact, cohesive springs, SPH contacts, Tie transfer,
   !> diagonal mass.
   subroutine compute_acceleration(m, dt, t, econt, nact)
      type(model_t), intent(inout) :: m
      real(dp), intent(in)    :: dt, t
      real(dp), intent(inout) :: econt
      integer,  intent(out)   :: nact
      real(dp) :: tw
      integer :: i, na
      logical :: lpen
      real(dp), allocatable :: apen(:, :)
      if (m%ncont > 0 .or. m%npc > 0 .or. m%npl > 0 .or. m%ncoh > 0) then
         if (.not. allocated(m%xc)) allocate(m%xc(3, m%nnode))
         !$omp parallel do
         do i = 1, m%nnode
            m%xc(1, i) = m%x0(1, i) + m%u(1, i)
            m%xc(2, i) = m%x0(2, i) + m%u(2, i)
            m%xc(3, i) = m%x0(3, i) + m%u(3, i)
         end do
         !$omp end parallel do
         m%xstamp = m%xstamp + 1
      end if
      tw = wall()
      if (m%npl > 0) then
         call external_loads(m, t, m%xc)
      else if (m%ncl > 0) then
         call external_loads(m, t, m%x0)
      end if
      tm_ld = tm_ld + (wall() - tw)
      tw = wall()
      !$omp parallel do
      do i = 1, m%nnode
         m%a(1, i) = m%fext(1, i) - m%fint(1, i)
         m%a(2, i) = m%fext(2, i) - m%fint(2, i)
         m%a(3, i) = m%fext(3, i) - m%fint(3, i)
      end do
      !$omp end parallel do
      tm_asm = tm_asm + (wall() - tw)
      nact = 0
      if (m%ncoh > 0) then  ! cohesive interfaces: spring forces
         tw = wall()
         m%ncoh_failed = 0
         do i = 1, m%ncoh
            if (m%cohs(i)%kvar) call coh_target(m, m%cohs(i), dt)
            call coh_forces(m%cohs(i), m%xc, m%a, m%ecoh, m%ncoh_failed, m%mass, max(dt, m%dtn), dt)
         end do
         if (any(m%cohs(:)%kvar)) then  ! critical step of the variable springs
            m%dt_coh = m%dt_coh0
            do i = 1, m%ncoh
               if (m%cohs(i)%kvar) m%dt_coh = min(m%dt_coh, m%cohs(i)%dtk)
            end do
         end if
         tm_coh = tm_coh + (wall() - tw)
      end if
      if (m%rm_nlc > 0) then  ! cohesive crack faces (remeshing, stress-based insertion)
         tw = wall()
         call rm_lip_forces(m, m%a, m%ecoh, dt)
         tm_coh = tm_coh + (wall() - tw)
      end if
      if (m%ncont > 0) then
         tw = wall()
         lpen = m%want_fc .and. .not. all(m%contacts(:)%kinematic)
         if (lpen) then  ! not an output step: isolated penalty forces
            allocate(apen(3, m%nnode))
            apen = m%a
         end if
         if (.not. all(m%contacts(:)%kinematic)) call contact_search_update(m, m%xc)
         do i = 1, m%ncont
            if (m%contacts(i)%kinematic) cycle  ! handled in kinematic_contact
            if (.not. contact_needed(m, m%contacts(i))) cycle
            call contact_detect(m, m%contacts(i), m%xc, m%xstamp)
            call contact_forces(m%contacts(i), m%xc, m%v, m%mass, dt, m%a, econt, na)
            call report_released(m, i)
            nact = nact + na
         end do
         if (lpen) then
            m%fcon = m%fcon + (m%a - apen)
            deallocate(apen)
         end if
         tm_cont = tm_cont + (wall() - tw)
      end if
      if (m%npc > 0) then  ! contacts between SPH particles
         tw = wall()
         call pc_forces(m, m%xc, dt, m%a, econt, na)
         nact = nact + na
         tm_cont = tm_cont + (wall() - tw)
      end if
      tw = wall()
      do i = 1, m%ntie
         call tie_transfer_force(m%ties(i), m%a)
      end do
      tm_tie = tm_tie + (wall() - tw)
      tw = wall()
      !$omp parallel do
      do i = 1, m%nnode
         m%a(1, i) = m%inv_mass(i)*m%a(1, i)
         m%a(2, i) = m%inv_mass(i)*m%a(2, i)
         m%a(3, i) = m%inv_mass(i)*m%a(3, i)
      end do
      !$omp end parallel do
      tm_asm = tm_asm + (wall() - tw)
      tw = wall()
      do i = 1, m%ntie
         call tie_interpolate(m%ties(i), m%a)
      end do
      tm_tie = tm_tie + (wall() - tw)
   end subroutine compute_acceleration

   !> 'Hard' contact: kinematic correction of the predicted configuration u^{n+1}.
   subroutine kinematic_contact(m, dt, econt, nact)
      type(model_t), intent(inout) :: m
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: econt
      integer,  intent(inout) :: nact
      real(dp), allocatable :: vs_old(:, :), vt_old(:, :)
      real(dp) :: dke, dkd, tw, tw2
      integer :: i, j, na
      if (.not. any(m%contacts(:)%kinematic) .or. dt <= 0.0_dp) return
      if (.not. allocated(m%xc)) allocate(m%xc(3, m%nnode))
      if (.not. allocated(m%invm)) call build_invm(m)
      !$omp parallel do
      do i = 1, m%nnode
         m%xc(1, i) = m%x0(1, i) + m%u(1, i)
         m%xc(2, i) = m%x0(2, i) + m%u(2, i)
         m%xc(3, i) = m%x0(3, i) + m%u(3, i)
      end do
      !$omp end parallel do
      m%xstamp = m%xstamp + 1
      tw = wall()
      call contact_search_update(m, m%xc)
      tm_cupd = tm_cupd + (wall() - tw)
      dke = 0
      ! velocities before corrections: work of the impulses (and contact forces on output steps)
      allocate(vs_old(3, m%nnode))
      !$omp parallel do
      do i = 1, m%nnode
         vs_old(1, i) = m%v(1, i); vs_old(2, i) = m%v(2, i); vs_old(3, i) = m%v(3, i)
      end do
      !$omp end parallel do
      do i = 1, m%ncont
         if (.not. m%contacts(i)%kinematic) cycle
         tw = wall()
         if (.not. contact_needed(m, m%contacts(i))) then
            tm_cneed = tm_cneed + (wall() - tw); cycle
         end if
         tw2 = wall(); tm_cneed = tm_cneed + (tw2 - tw)
         if (pair_needs_full(m%contacts(i))) m%nfull_pair = m%nfull_pair + 1
         call contact_detect(m, m%contacts(i), m%xc, m%xstamp)
         tw = wall(); tm_cdet = tm_cdet + (tw - tw2)
         call contact_kinematic(m%contacts(i), m%x0, m%u, m%v, m%invm, m%cinv, m%mass, dt, na, dkd)
         tm_ckin = tm_ckin + (wall() - tw)
         call report_released(m, i)
         nact = nact + na
      end do
      if (m%want_fc) then  ! contact force = m dv / dt (impulses of the corrections)
         !$omp parallel do
         do i = 1, m%nnode
            m%fcon(1, i) = m%fcon(1, i) + m%mass(i)*(m%v(1, i) - vs_old(1, i))/dt
            m%fcon(2, i) = m%fcon(2, i) + m%mass(i)*(m%v(2, i) - vs_old(2, i))/dt
            m%fcon(3, i) = m%fcon(3, i) + m%mass(i)*(m%v(3, i) - vs_old(3, i))/dt
         end do
         !$omp end parallel do
      end if
      ! slave nodes of the Ties: follow the possibly corrected master nodes
      do i = 1, m%ntie
         allocate(vt_old(3, m%ties(i)%ns))
         do j = 1, m%ties(i)%ns
            vt_old(:, j) = m%v(:, m%ties(i)%slave(j))
         end do
         call tie_interpolate(m%ties(i), m%v)
         do j = 1, m%ties(i)%ns
            m%u(:, m%ties(i)%slave(j)) = m%u(:, m%ties(i)%slave(j)) + dt*(m%v(:, m%ties(i)%slave(j)) - vt_old(:, j))
         end do
         deallocate(vt_old)
      end do
      ! work of the impulses over the step: sum m (v - v_before) . v (displacement dt v final), evaluated once on the
      ! final state (successive corrections of one master node by several slaves made a correction-by-correction
      ! estimate largely overestimated)
      dke = 0
      !$omp parallel do reduction(+:dke)
      do i = 1, m%nnode
         if (allocated(m%irb)) then
            if (m%irb(i) > 0) cycle  ! rigid bodies: work counted in rigid_sync
         end if
         dke = dke + m%mass(i)*((m%v(1, i) - vs_old(1, i))*m%v(1, i) + (m%v(2, i) - vs_old(2, i))*m%v(2, i) &
                                + (m%v(3, i) - vs_old(3, i))*m%v(3, i))
      end do
      !$omp end parallel do
      deallocate(vs_old)
      econt = econt - dke  ! (without recomputing the kinetic energy of the whole model)
   end subroutine kinematic_contact

   !> Nodes too deeply penetrated and ignored by a contact: reported whenever their count reaches a new maximum (1, 10,
   !> 100... nodes).
   subroutine report_released(m, i)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: i
      character(len=96) :: a, b
      associate (c => m%contacts(i))
         if (c%nrel <= 0) return
         if (c%nrel_max > 0 .and. c%nrel < 10*c%nrel_max) return
         c%nrel_max = max(c%nrel, 1)
         a = '?'; b = '?'
         if (associated(c%ms)) then
            if (c%ms%nblk > 0) a = m%blocks(c%ms%blocks(1))%name
         end if
         if (associated(c%ss)) then
            if (c%ss%nblk > 0) b = m%blocks(c%ss%blocks(1))%name
         end if
         write(*, '(a,i0,a,a,a,a,a,i0,a,es11.4)') '  contact ', i, ' (master ', trim(a), ' / slave ', trim(b), &
            ') : ', c%nrel, ' node(s) deeper than half a facet ignored (surface '// &
            'uncovered by erosion?) at time ', vumat_time
      end associate
   end subroutine report_released

   !> Critical step with cohesive springs: smaller of the element step dte and of the spring step dts, or (comb) their
   !> combination 1/dt^2 = 1/dte^2 + 1/dts^2 (a node carries the stiffness of its elements and of its springs: the
   !> squared frequencies add up; rigorous bound, at most 29 % below the smaller one).
   pure real(dp) function coh_step(dte, dts, comb) result(dt)
      real(dp), intent(in) :: dte, dts
      logical, intent(in) :: comb
      dt = min(dte, dts)
      if (comb .and. dte < huge(1.0_dp) .and. dts < huge(1.0_dp) .and. dt > 0.0_dp) &
         dt = dt/sqrt(1.0_dp + (dt/max(dte, dts))**2)
   end function coh_step

   !> Imposes the prescribed velocities and interpolates the velocities of the Tie slave nodes. work (time loop): the
   !> work of the reactions of the non-zero prescribed velocities is added to the external work: over the step the
   !> constraint changes the velocity from the free value v_f to the prescribed v (constant: also the previous one),
   !> impulse m (v - v_f) times the mean velocity v.
   subroutine apply_velocity_bc(m, work, tamp)
      type(model_t), intent(inout) :: m
      logical, intent(in), optional :: work
      real(dp), intent(in), optional :: tamp  !< time of the amplitudes (velocities at mid-step: t + dt/2)
      integer :: i, r, k
      if (present(tamp) .and. m%bc_hasamp) then  ! amplitudes: current prescribed velocities
         do i = 1, m%nbc
            if (m%bc_amp(i) > 0) m%bc_val(i) = m%bc_v0(i)*amp_value(m%amps, int(m%bc_amp(i)), tamp)
         end do
         do r = 1, m%nrb  ! rigid bodies driven by a condition with an amplitude
            do k = 1, 3
               if (m%rbs(r)%fixbc(k) > 0) m%rbs(r)%fixv(k) = m%bc_val(m%rbs(r)%fixbc(k))
            end do
         end do
      end if
      if (present(work)) then
         if (work) then
            do i = 1, m%nbc
               if (m%bc_val(i) /= 0.0_dp) m%wext = m%wext + m%mass(m%bc_node(i))*m%bc_val(i) &
                                                    *(m%bc_val(i) - m%v(m%bc_dof(i), m%bc_node(i)))
            end do
         end if
      end if
      do i = 1, m%nbc
         m%v(m%bc_dof(i), m%bc_node(i)) = m%bc_val(i)
      end do
      if (model_dim > 0) then  ! 2D: no out-of-plane velocity
         !$omp parallel do schedule(static)
         do i = 1, m%nnode
            m%v(3, i) = 0
         end do
         !$omp end parallel do
      end if
      do i = 1, m%ntie  ! slave nodes: interpolated motion
         call tie_interpolate(m%ties(i), m%v)
      end do
   end subroutine apply_velocity_bc

   !> Total kinetic energy of the nodes, 1/2 sum m v^2.
   real(dp) function kinetic_energy(m) result(ke)
      type(model_t), intent(in) :: m
      integer :: i
      ke = 0
      !$omp parallel do reduction(+:ke)
      do i = 1, m%nnode
         ke = ke + 0.5_dp*m%mass(i)*(m%v(1, i)**2 + m%v(2, i)**2 + m%v(3, i)**2)
      end do
      !$omp end parallel do
   end function kinetic_energy

   !> Progress line: step, simulated time (progress), time step, elapsed computing time and estimated remaining time,
   !> energy balance, contacts, erosion, failed cohesive springs. t0: simulated time at the start of this run (restart:
   !> restart time), cpu: computing time of this run; the remaining time is extrapolated from the simulated time
   !> covered by this run only.
   subroutine progress_line(nstep, t, t0, dt, cpu, t_end, ekin0, ebal, wext, nact, nero, ncohf)
      use, intrinsic :: iso_fortran_env, only: output_unit
      integer, intent(in) :: nstep, nact, nero, ncohf
      real(dp), intent(in) :: t, t0, dt, cpu, t_end, ekin0, ebal, wext
      real(dp) :: frac, rest
      character(len=16) :: srest, scpu
      frac = min(max(t/max(t_end, tiny(1.0_dp)), 0.0_dp), 1.0_dp)
      rest = 0
      if (t > t0) rest = cpu*max(t_end - t, 0.0_dp)/(t - t0)
      call hms(cpu, scpu); call hms(rest, srest)
      if (ekin0 > 0.0_dp) then
         write(*, '(a,i9,a,es11.4,a,f5.1,a,es10.3,a,f9.2,a,a,a,a,a,g11.4,a,i0,a,i0,a,i0)') '  step ', nstep, '  t=', t, &
            ' (', 100*frac, ' %)  dt=', dt, '  cpu=', cpu, 's (', trim(scpu), ', left ~', trim(srest), &
            ')  balance (E-Wext)/E0=', (ebal - wext)/ekin0, '  contacts=', nact, '  eroded=', nero, '  coh. failed=', ncohf
      else
         write(*, '(a,i9,a,es11.4,a,f5.1,a,es10.3,a,f9.2,a,a,a,a,a,es10.3,a,es10.3)') '  step ', nstep, '  t=', t, &
            ' (', 100*frac, ' %)  dt=', dt, '  cpu=', cpu, 's (', trim(scpu), ', left ~', trim(srest), &
            ')  E=', ebal, '  Wext=', wext
      end if
      flush(output_unit)  ! flush immediately (output redirected to the GUI)
   end subroutine progress_line

   !> Orphan nodes (nodes whose elements have all been eroded): active elements counted per node (incrementally from
   !> the changes of the active states, full count at the first call or with local remeshing), cohesive springs on
   !> orphan nodes released (message at the first release of an interface, then each time the count doubles).
   subroutine update_orphans(m, t)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: t
      integer :: ib, e, a, i, nr
      logical :: full
      full = .not. allocated(m%nae) .or. m%rm_on
      if (.not. allocated(m%nae)) allocate(m%nae(m%nnode), m%inel(m%nnode), m%orphan(m%nnode))
      if (full) then
         m%nae = 0; m%inel = .false.
         do ib = 1, m%nblock
            associate (b => m%blocks(ib))
               if (allocated(b%act_o)) deallocate(b%act_o)
               allocate(b%act_o(b%nel))
               b%act_o = b%active
               do e = 1, b%nel
                  do a = 1, b%nnpe
                     i = b%conn(a, e)
                     if (i <= 0 .or. i > m%nnode) cycle
                     m%inel(i) = .true.
                     if (b%active(e) == 1) m%nae(i) = m%nae(i) + 1
                  end do
               end do
            end associate
         end do
      else
         do ib = 1, m%nblock
            associate (b => m%blocks(ib))
               do e = 1, b%nel
                  if (b%act_o(e) == b%active(e)) cycle
                  do a = 1, b%nnpe
                     i = b%conn(a, e)
                     if (i <= 0 .or. i > m%nnode) cycle
                     m%inel(i) = .true.
                     if (b%active(e) == 1) then
                        m%nae(i) = m%nae(i) + 1
                     else
                        m%nae(i) = max(m%nae(i) - 1, 0)
                     end if
                  end do
                  b%act_o(e) = b%active(e)
               end do
            end associate
         end do
      end if
      nr = m%norphan
      m%orphan = m%inel .and. m%nae == 0
      m%norphan = count(m%orphan)
      if (m%norphan == nr .and. .not. full) return  ! no new orphan
      do i = 1, m%ncoh
         call coh_release(m%cohs(i), m%orphan, nr)
         if (nr > 0 .and. m%cohs(i)%norph >= 2*m%cohs(i)%norph_rep) then
            write(*, '(a,i0,a,i0,a,es11.4,a)') '  cohesive interface ', i, ': ', m%cohs(i)%norph, &
               ' spring(s) released so far on orphan nodes (all their elements eroded), time ', t, ' s'
            m%cohs(i)%norph_rep = max(m%cohs(i)%norph, 1)
         end if
      end do
   end subroutine update_orphans

   !> Abnormal nodal speeds (diagnostic): a node faster than vfac x the reference speed (maximum initial or prescribed
   !> speed) is reported once, with the possible sources of the impulse. stage 1: after the nodal forces of the step
   !> (elements, cohesive springs, penalty contact), 2: after the kinematic contact impulses.
   subroutine check_speeds(m, t, stage)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: t
      integer, intent(in) :: stage
      real(dp) :: vl2, v2
      integer :: i, nbad
      if (m%vref <= 0.0_dp .or. m%vfac <= 0.0_dp) return
      if (.not. allocated(m%vrep)) allocate(m%vrep(m%nnode), source=.false.)
      vl2 = (m%vfac*m%vref)**2
      nbad = 0
      !$omp parallel do private(v2) reduction(+:nbad)
      do i = 1, m%nnode
         v2 = m%v(1, i)**2 + m%v(2, i)**2 + m%v(3, i)**2
         if (.not. (v2 <= vl2)) then
            if (.not. m%vrep(i)) nbad = nbad + 1
         end if
      end do
      !$omp end parallel do
      if (nbad == 0) return
      do i = 1, m%nnode
         if (m%vrep(i)) cycle
         v2 = m%v(1, i)**2 + m%v(2, i)**2 + m%v(3, i)**2
         if (v2 <= vl2) cycle
         m%vrep(i) = .true.
         m%nvrep = m%nvrep + 1
         if (m%nvrep <= 20) call report_fast_node(m, i, t, stage, sqrt(v2))
         if (m%nvrep == 20) write(*, '(a)') '  (further abnormal nodal speeds not reported)'
      end do
   end subroutine check_speeds

   !> Message of an abnormal nodal speed: node, block, elements (active / eroded, orphan), cohesive springs and contact
   !> pairs acting on the node (possible sources of the impulse).
   subroutine report_fast_node(m, nd, t, stage, vn)
      type(model_t), intent(in) :: m
      integer, intent(in) :: nd, stage
      real(dp), intent(in) :: t, vn
      integer :: ib, e, nel_, nact_, b1, i, j, ns_, nm_, l
      real(dp) :: dmx
      character(len=64) :: tail
      nel_ = 0; nact_ = 0; b1 = 0
      do ib = 1, m%nblock
         do e = 1, m%blocks(ib)%nel
            if (.not. any(m%blocks(ib)%conn(:, e) == nd)) cycle
            nel_ = nel_ + 1
            if (m%blocks(ib)%active(e) == 1) nact_ = nact_ + 1
            if (b1 == 0) b1 = ib
         end do
      end do
      write(*, '(a,es11.4,a,i0,a,es10.3,a,f5.1,a,es10.3,a)') 'WARNING: abnormal nodal speed at t = ', t, ' s: node ', &
         nd, ', |v| = ', vn, ' m/s (> ', m%vfac, ' x reference speed ', m%vref, ' m/s)'
      if (b1 > 0) then
         tail = ''
         if (nact_ == 0) tail = ' -> ORPHAN node (all its elements eroded)'
         write(*, '(a,i0,a,a,a,es10.3,a,i0,a,i0,a)') '      block ', b1, ' (', trim(m%blocks(b1)%name), '), mass ', &
            m%mass(nd), ' kg, ', nact_, ' active element(s) out of ', nel_, trim(tail)
      else
         write(*, '(a,es10.3,a)') '      node without element, mass ', m%mass(nd), ' kg'
      end if
      if (stage == 1) then
         write(*, '(a)') '      impulse from the nodal forces of the step: element (stress, hourglass, distortion), '// &
            'cohesive springs, penalty contact, loads'
      else
         write(*, '(a)') '      impulse from the kinematic contact corrections of the step'
      end if
      do i = 1, m%ncoh
         ns_ = 0; nm_ = 0; dmx = 0
         do j = 1, m%cohs(i)%ns
            if (m%cohs(i)%slave(j) == nd) then
               ns_ = ns_ + 1; dmx = max(dmx, m%cohs(i)%D(j))
            else if (any(m%cohs(i)%mn(:, j) == nd)) then
               nm_ = nm_ + 1; dmx = max(dmx, m%cohs(i)%D(j))
            end if
         end do
         if (ns_ + nm_ > 0) write(*, '(a,i0,a,i0,a,i0,a,f6.3)') '      cohesive interface ', i, ': slave of ', ns_, &
            ' spring(s), node of ', nm_, ' master triangle(s), max damage ', dmx
      end do
      do i = 1, m%ncont
         associate (c => m%contacts(i))
            if (.not. associated(c%ss) .or. .not. allocated(c%nactive)) cycle
            if (nd < c%ss%nlo .or. nd > c%ss%nhi) cycle
            if (.not. allocated(c%ss%loc)) cycle
            l = c%ss%loc(nd)
            if (l <= 0 .or. l > size(c%nactive)) cycle
            if (c%nactive(l) /= 1) cycle
            if (.not. associated(c%ms)) cycle
            if (c%ms%nblk < 1 .or. c%ss%nblk < 1) cycle
            write(*, '(a,i0,a,a,a,a,a)') '      contact ', i, ' (master ', trim(m%blocks(c%ms%blocks(1))%name), &
               ' / slave ', trim(m%blocks(c%ss%blocks(1))%name), '): node in contact'
         end associate
      end do
   end subroutine report_fast_node

   !> Growing energy balance (energy creation): kinetic energy per block and fastest node, to locate the instability
   !> (contact, particles, interface, element...).
   subroutine report_energy_growth(m, ekin0)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: ekin0
      integer, allocatable, save :: nb(:)
      real(dp), allocatable :: kb(:)
      integer :: ib, e, a, i, imax, top(3), k
      real(dp) :: v2, vmax
      if (.not. allocated(nb)) then  ! block of each node (first block containing it)
         allocate(nb(m%nnode), source=0)
         do ib = m%nblock, 1, -1
            do e = 1, m%blocks(ib)%nel
               do a = 1, m%blocks(ib)%nnpe
                  nb(m%blocks(ib)%conn(a, e)) = ib
               end do
            end do
         end do
      end if
      allocate(kb(0:m%nblock), source=0.0_dp)
      vmax = -1; imax = 1
      do i = 1, m%nnode
         v2 = m%v(1, i)**2 + m%v(2, i)**2 + m%v(3, i)**2
         kb(nb(i)) = kb(nb(i)) + 0.5_dp*m%mass(i)*v2
         if (m%mass(i) > 0.0_dp .and. v2 > vmax) then
            vmax = v2; imax = i
         end if
      end do
      do k = 1, 3
         top(k) = maxloc(kb(1:), dim=1)
         if (k > 1) then
            if (any(top(1:k-1) == top(k))) exit
         end if
         write(*, '(a,i0,a,a,a,f8.3)') '      kinetic energy / E0, block ', top(k), ' (', trim(m%blocks(top(k))%name), &
            ') :', kb(top(k))/ekin0
         kb(top(k)) = -1
      end do
      write(*, '(a,es10.3,a,i0,a,i0,a,a,a,es10.3,a)') '      fastest node: |v| = ', sqrt(vmax), ' m/s, node ', imax, &
         ' (block ', nb(imax), ' ', trim(m%blocks(max(nb(imax), 1))%name), ', mass ', m%mass(imax), ' kg)'
      ! elements of the node: active / eroded, V/V0 ratio and critical step (distorted, inverted element...)
      k = 0
      do ib = 1, m%nblock
         do e = 1, m%blocks(ib)%nel
            if (.not. any(m%blocks(ib)%conn(:, e) == imax)) cycle
            k = k + 1
            if (k > 8) exit
            write(*, '(a,i0,a,i0,a,i0,a,f8.4,a,es10.3,a,es10.3)') '        element ', m%blocks(ib)%orig(e), ' of block ', ib, &
               '  active ', m%blocks(ib)%active(e), '  V/V0 ', m%blocks(ib)%jr(e), '  dt ', m%blocks(ib)%edt(e), &
               '  (initial ', m%blocks(ib)%edt0(e), ')'
         end do
      end do
      if (k == 0) write(*, '(a)') '        (no element: node moved only by contact / cohesive springs)'
      if (allocated(m%orphan)) then
         if (m%orphan(imax)) write(*, '(a)') '        ORPHAN node (all its elements eroded): excluded from the '// &
            'contact surfaces, cohesive springs released'
      end if
   end subroutine report_energy_growth

   !> Time-step collapse diagnostic: most critical element (block / part, element number within the block, critical
   !> step, centre, stresses and VUMAT SDV).
   subroutine report_critical(m, t, dtc, dtc0)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: t, dtc, dtc0
      integer :: ib, e, eb, ee, j, ns, nbad
      real(dp) :: dmin, xc(3)
      character(len=16) :: lab
      dmin = huge(1.0_dp); eb = 0; ee = 0
      do ib = 1, m%nblock
         if (.not. allocated(m%blocks(ib)%edt)) cycle
         do e = 1, m%blocks(ib)%nel
            if (m%blocks(ib)%active(e) == 0) cycle
            if (m%blocks(ib)%edt(e) < dmin .or. m%blocks(ib)%edt(e) /= m%blocks(ib)%edt(e)) then
               dmin = m%blocks(ib)%edt(e); eb = ib; ee = e
               if (dmin /= dmin) exit
            end if
         end do
         if (dmin /= dmin) exit
      end do
      write(*, '(a,es11.4,a,es11.4,a,es10.3,a)') 'WARNING: critical time step collapsed at time ', t, ' : ', dtc, &
         ' s (', dtc/dtc0, ' x the initial step)'
      if (eb == 0) then
         if (dtc >= m%dt_coh*(1.0_dp - 1.0e-12_dp)) write(*, '(a)') '  step governed by the cohesive springs'
         return
      end if
      associate (blk => m%blocks(eb))
         xc = 0
         do j = 1, blk%nnpe
            xc = xc + m%x0(:, blk%conn(j, ee)) + m%u(:, blk%conn(j, ee))
         end do
         xc = xc/blk%nnpe
         write(*, '(a,i0,a,a)') '  most critical element: block ', eb, ' = ', trim(blk%name)
         if (m%rm_nlc > 0) call rm_debug_elem(m, eb, ee)
         write(*, '(a,i0,a,es11.4,a,3es12.4,a)') '    element ', blk%orig(ee), ' of the block, critical step ', dmin, &
            ' s, centre (', xc, ') m'
         write(*, '(a,g11.4,a,g11.4,a,es11.4,a)') '    V/V0 = ', blk%jr(ee), '   step / initial step of the element = ', &
            dmin/blk%edt0(ee), '   (initial ', blk%edt0(ee), ' s)'
         if (blk%jr(ee) < 0.3_dp .or. blk%jr(ee) > 3.0_dp) then
            write(*, '(a)') '    -> element highly compressed / expanded: geometric erosion (V/V0 or critical step) recommended'
         else if (dmin/blk%edt0(ee) < 0.3_dp) then
            write(*, '(a)') '    -> volume barely changed but element highly distorted (hourglass, shear) or compressed very fast'
         end if
         ! critical step ~ le / c: share of the geometry (le) and of the material (wave speed c)
         write(*, '(a,es11.4,a,es11.4,a,f8.4,a)') '    characteristic length le = ', blk%lec(1, ee), ' m (initial ', &
            blk%lec(3, ee), ' m, ratio ', blk%lec(1, ee)/max(blk%lec(3, ee), tiny(1.0_sp)), ')'
         write(*, '(a,es11.4,a,es11.4,a,f8.4,a)') '    wave speed c = ', blk%lec(2, ee), ' m/s (initial ', &
            blk%lec(4, ee), ' m/s, ratio ', blk%lec(2, ee)/max(blk%lec(4, ee), tiny(1.0_sp)), ')'
         if (blk%lec(1, ee) < 0.5_sp*blk%lec(3, ee) .and. blk%lec(2, ee) < 1.5_sp*blk%lec(4, ee)) then
            write(*, '(a)') '    -> the step dropped because the element is flattened / distorted (le), not because of '// &
               'the material stiffness (the law may still be too soft in compression: see the stresses)'
         else if (blk%lec(2, ee) >= 1.5_sp*blk%lec(4, ee)) then
            write(*, '(a)') '    -> the wave speed increased (density / EOS / distortion control): check the material '// &
               'response under compression'
         end if
         write(*, '(a,6es12.4)') '    stresses (Pa) = ', blk%stress(:, ee)
         if (allocated(blk%sdv)) then
            ns = min(m%mats(blk%matid)%usr%nstatev, size(blk%sdv, 1))
            nbad = count(.not. (abs(blk%sdv(1:ns, ee)) <= huge(1.0_dp)))
            write(*, '(a,i0,a,i0,a)') '    SDVs of this element (', ns, ' of which ', nbad, ' non-finite):'
            do j = 1, ns
               write(lab, '(a,i0,a)') 'SDV', j, ' ='
               write(*, '(a,a,es13.5)', advance='no') '  ', lab(1:9), blk%sdv(j, ee)
               if (mod(j, 4) == 0 .or. j == ns) write(*, *)
            end do
            if (nbad > 0) then
               write(*, '(a)', advance='no') '    non-finite SDV numbers:'
               do j = 1, ns
                  if (.not. (abs(blk%sdv(j, ee)) <= huge(1.0_dp))) write(*, '(a,i0)', advance='no') ' ', j
               end do
               write(*, *)
            end if
            associate (u => m%mats(blk%matid)%usr)
               if (u%idel > 0) write(*, '(a,i0,a,es12.4,a)') '    deletion SDV', u%idel, ' = ', blk%sdv(u%idel, ee), &
                  '  (the element is deleted when it equals 0)'
            end associate
         end if
         call report_history(m, eb, ee)
      end associate
      flush(6)
   end subroutine report_critical

   !> History of the last steps of the critical element; SDV that changed the most.
   subroutine report_history(m, eb, ee)
      type(model_t), intent(in) :: m
      integer, intent(in) :: eb, ee
      integer :: k, j, i0, idx(HN), ns, top(6), nt, jj
      real(dp) :: ch(1000), a, b
      character(len=24) :: lab
      if (eb /= hb .or. ee /= he .or. hn_ < 2) return
      do k = 1, hn_  ! chronological order
         idx(k) = mod(hi_ - hn_ + k - 1 + HN, HN) + 1
      end do
      ns = 0
      if (allocated(hsdv) .and. allocated(m%blocks(eb)%sdv)) ns = min(size(hsdv, 1), 1000)
      nt = 0
      if (ns > 0) then  ! relative change between the first and last tracked steps
         do j = 1, ns
            a = hsdv(j, idx(1)); b = hsdv(j, idx(hn_))
            if (.not. (abs(a) <= huge(1.0_dp) .and. abs(b) <= huge(1.0_dp))) then
               ch(j) = huge(1.0_dp)
            else
               ch(j) = abs(b - a)/max(abs(a), abs(b), 1.0e-30_dp)
               if (abs(b - a) <= 1.0e-12_dp*max(abs(a), abs(b))) ch(j) = 0
            end if
         end do
         do k = 1, 6
            j = maxloc(ch(1:ns), 1)
            if (ch(j) <= 0) exit
            nt = nt + 1; top(nt) = j; ch(j) = -1
         end do
      end if
      write(*, '(a,i0,a)') '    evolution of this element over its last ', hn_, ' steps (most varying SDVs):'
      write(*, '(4x,a12,a12,a8,a12,a12)', advance='no') adjustr('time (s)    '), adjustr('dt (s)    '), &
         adjustr('V/V0  '), adjustr('le (m)    '), adjustr('c (m/s)   ')
      do jj = 1, nt
         write(lab, '(a,i0,a)') 'SDV', top(jj), '    '
         write(*, '(a12)', advance='no') adjustr(lab(1:12))
      end do
      write(*, *)
      do k = 1, hn_
         i0 = idx(k)
         write(*, '(4x,es12.4,es12.4,f8.4,es12.4,es12.4)', advance='no') ht(i0), hdt(i0), hjr(i0), hle(i0), hcw(i0)
         do jj = 1, nt
            write(*, '(es12.4)', advance='no') hsdv(top(jj), i0)
         end do
         write(*, *)
      end do
      if (ns > 0 .and. nt == 0) write(*, '(a)') '    (no SDV changed over these steps)'
   end subroutine report_history

   !> Parts whose hourglass energy exceeds 10 % of the internal energy (usual criterion: < 5-10 %).
   subroutine report_hourglass(m)
      type(model_t), intent(in) :: m
      integer :: ib, nb
      nb = 0
      do ib = 1, m%nblock
         associate (b => m%blocks(ib))
            if (b%hg_type == HG_ENHANCED) cycle  ! enhanced: genuine bending energy, not an artefact
            if (b%ehg_b <= 0.1_dp*max(b%eint_b, 0.0_dp) .or. b%ehg_b <= 1.0e-6_dp*max(abs(b%eint_b), 1.0e-30_dp)) cycle
            if (nb == 0) write(*, '(a)') '      hourglass > 10 % of the internal energy:'
            nb = nb + 1
            write(*, '(a,i0,a,a,a,f7.1,a,es10.3,a)') '        block ', ib, ' (', trim(b%name), ') : ', &
               100*b%ehg_b/max(b%eint_b, tiny(1.0_dp)), ' %  (', b%ehg_b, ' J)'
         end associate
      end do
   end subroutine report_hourglass

   !> Step shortened to land exactly on tt: remainder r <= dt -> dt = r; dt < r < 2 dt -> dt = r/2.
   pure subroutine land_on(dt, t, tt)
      real(dp), intent(inout) :: dt
      real(dp), intent(in) :: t, tt
      real(dp) :: r
      r = tt - t
      if (r <= 0.0_dp) return
      if (r <= dt) then
         dt = r
      else if (r < 2.0_dp*dt) then
         dt = 0.5_dp*r
      end if
   end subroutine land_on

   !> Formats a duration in seconds as 'XhMMmSSs'.
   subroutine hms(sec, s)
      real(dp), intent(in) :: sec
      character(len=*), intent(out) :: s
      integer :: h, mn, sc
      h = int(sec/3600); mn = int(mod(sec, 3600.0_dp)/60); sc = int(mod(sec, 60.0_dp))
      write(s, '(i0,"h",i2.2,"m",i2.2,"s")') h, mn, sc
   end subroutine hms

   !> Runs the explicit simulation of model m and writes results to outdir: initial pass, time loop (internal forces,
   !> contact, erosion, phase field, remeshing, output, restart files), final report.
   subroutine run_simulation(m, outdir)
      type(model_t), intent(inout) :: m
      character(len=*), intent(in) :: outdir
      real(dp) :: ewk, ebal
      real(dp) :: t, dt, dt_old, dtm, dtc, dtc_last, eint, ehg, evis, ekin, ekin0, t_next_out, econt
      real(dp) :: t_last_out, drb
      integer :: nact, nkin, nero, nmass
      integer  :: nstep, nneg, ures, uhist, i, nframe, nthreads
      integer(i8) :: c0, c1, crate
      real(dp) :: tw0, cpu_prev
      integer  :: nst_prev
      real(dp) :: next_print, tw, ttot, next_wall, wall_interval, dtc0, dt_ratio
      integer :: sp_nslow = 20, sp_nmax = 5000
      real(dp) :: sp_fac = 0.5_dp, sp_rthr = 0.005_dp
      logical :: lipdt = .true.
      character(len=32) :: envv
      character(len=1024) :: rfrom
      integer :: ios
      logical :: resumed, rst_on, stopped, failed, ex
      real(dp) :: rst_dt, rst_next, sc(NSC), t_start, vref_rst
      integer :: rst_k, ust, nstep0

      nthreads = 1
      !$ nthreads = omp_get_max_threads()
      write(*, '(a,i0)') '  OpenMP threads: ', nthreads

      ! restart of a run ('Continue simulation'): COBRA_RESTART_FROM = restart file, COBRA_T_END = new end time; restart
      ! files are written at the end of the run (COBRA_RESTART=0: not written) and every COBRA_RESTART_DT s of simulated
      ! time (0: only at the end of the run)
      call get_environment_variable('COBRA_T_END', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) then
         read(envv, *, iostat=ios) t
         if (ios == 0 .and. t > 0) m%ctrl%t_end = t
      end if
      call get_environment_variable('COBRA_RESTART', envv, status=ios)
      rst_on = .not. (ios == 0 .and. trim(envv) == '0')
      rst_dt = 0
      call get_environment_variable('COBRA_RESTART_DT', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) then
         read(envv, *, iostat=ios) rst_dt
         if (ios /= 0) rst_dt = 0
      end if
      call get_environment_variable('COBRA_RESTART_FROM', rfrom, status=ios)
      resumed = ios == 0 .and. len_trim(rfrom) > 0
      rst_k = 0; stopped = .false.; failed = .false.
      inquire(file=trim(outdir)//'/STOP', exist=ex)  ! stop request left by a previous run
      if (ex) then
         open(newunit=ust, file=trim(outdir)//'/STOP'); close(ust, status='delete')
      end if

      call vumat_trace_init()
      nst_prev = 0; cpu_prev = 0; vref_rst = 0
      if (resumed) then
         call restart_read(m, trim(rfrom), t, sc)
         dt_old = sc(1); nstep = nint(sc(2)); eint = sc(3); ehg = sc(4); evis = sc(5); econt = sc(6)
         nmass = nint(sc(7)); dtc = sc(8); dtc_last = sc(9); dtc0 = sc(10); dt_ratio = sc(11); ekin0 = sc(12)
         nframe = nint(sc(13)); vref_rst = sc(14)
         if (index(rfrom, 'restart_2.bin') > 0) rst_k = 2
         if (index(rfrom, 'restart_1.bin') > 0) rst_k = 1
         call open_results(trim(outdir)//'/results.bin', m, ures, append=.true.)
         call rm_open_output(m, trim(outdir)//'/remesh.bin', append=.true.)
         open(newunit=uhist, file=trim(outdir)//'/history.csv', status='old', position='append', action='write')
         call open_sethist(trim(outdir)//'/sethist.bin', m, append=.true.)
         write(*, '(a,es12.5,a,i0,a,es12.5,a)') '  RESTART at t = ', t, ' s (step ', nstep, '), new end time ', &
            m%ctrl%t_end, ' s'
         nst_prev = nstep
         if (m%ctrl%out_interval > 0) then  ! same (cumulated) output times as the direct run
            t_next_out = m%ctrl%out_interval
            do while (t >= t_next_out*(1.0_dp - 1.0e-9_dp))
               t_next_out = t_next_out + m%ctrl%out_interval
            end do
         else
            t_next_out = huge(1.0_dp)
         end if
         t_last_out = t
         next_print = t + 0.1_dp*(m%ctrl%t_end - t)
         flush(6)
      else
      call open_results(trim(outdir)//'/results.bin', m, ures)
      call rm_open_output(m, trim(outdir)//'/remesh.bin', append=.false.)
      open(newunit=uhist, file=trim(outdir)//'/history.csv', status='replace', action='write')
      write(uhist, '(a)') 'step,time,dt,kinetic,internal,hourglass,bulk_viscosity,contact,total,contact_nodes,eroded,' &
                          //'external_work,cohesive,cohesive_failed'

      t = 0; dt_old = 0; nstep = 0; eint = 0; ehg = 0; evis = 0; econt = 0; nmass = 0
      call apply_velocity_bc(m, tamp=0.0_dp)

      ! Initial pass (dt = 0): critical time step and initial accelerations
      call internal_forces(m, 0.0_dp, eint, ehg, evis, dtc, nneg, nero)
      m%want_fc = (m%ncont > 0 .or. m%npc > 0) .and. iand(out_mask_any(m), ishft(7, OUT_CF1)) /= 0
      call compute_acceleration(m, 0.0_dp, 0.0_dp, econt, nact)
      m%want_fc = .false.
      ekin0 = kinetic_energy(m)
      dtc = coh_step(dtc, m%dt_coh, m%ctrl%coh_comb)
      if (dtc >= huge(1.0_dp)) dtc = m%ctrl%t_end*1.0e-3_dp
      dtc_last = dtc
      dtc0 = dtc; dt_ratio = 0.1_dp
      write(*, '(a,es12.4,a,es12.4)') '  initial critical step: ', dtc, '   kinetic energy: ', ekin0
      if (dtc > 0) write(*, '(a,es10.3,a)') '  estimated number of steps: ', m%ctrl%t_end/(m%ctrl%dt_scale*dtc), &
         ' (at the initial critical step)'
      flush(6)

      call write_frame(ures, m, t); nframe = 1
      call open_sethist(trim(outdir)//'/sethist.bin', m)  ! sets with their own output frequency
      call write_sethist(m, t, .false.)
      t_next_out = m%ctrl%out_interval
      t_last_out = 0
      next_print = 0.1_dp*m%ctrl%t_end
      end if
      t_start = t; nstep0 = nstep  ! restart: time and step at the start of this run
      m%rm_dt0 = dtc0  ! remeshing: target critical step of the created elements (x rm_dtr)
      rst_next = huge(1.0_dp)
      if (rst_on .and. rst_dt > 0) rst_next = t + rst_dt
      wall_interval = 60.0_dp
      call get_environment_variable('COBRA_PRINT_INTERVAL', envv, status=ios)
      if (ios == 0) then
         read(envv, *, iostat=ios) wall_interval
         if (ios /= 0 .or. wall_interval <= 0) wall_interval = 60.0_dp
      end if
      next_wall = wall_interval
      call system_clock(c0, crate)
      call get_environment_variable('COBRA_EXC', envv, status=ios)
      if (ios == 0) then
         do i = 1, m%ncont
            read(envv, *, iostat=ios) m%contacts(i)%exc_kin
         end do
      end if
      ! COBRA_PENREL: depth (x size of the master facet) beyond which a penetrated slave node is ignored by the contact
      ! (0.5 by default; larger: buried debris are pushed back)
      call get_environment_variable('COBRA_PENREL', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) then
         read(envv, *, iostat=ios) drb
         if (ios == 0 .and. drb > 0 .and. m%ncont > 0) then
            m%contacts(:)%pen_rel = drb
            write(*, '(a,f6.2,a)') '  contact: nodes deeper than ', drb, ' x facet size ignored (COBRA_PENREL)'
         end if
      end if

      ! orphan nodes (restart: springs of the orphans already released, D stored) and reference speed of the abnormal
      ! speed diagnostic (COBRA_VFAC: threshold factor, 0 = off)
      call update_orphans(m, t)
      m%vref = 0
      do i = 1, m%nnode
         m%vref = max(m%vref, sqrt(m%v(1, i)**2 + m%v(2, i)**2 + m%v(3, i)**2))
      end do
      if (allocated(m%bc_val)) then
         if (size(m%bc_val) > 0) m%vref = max(m%vref, maxval(abs(m%bc_v0)*bc_amp_max(m)))
      end if
      if (vref_rst > 0.0_dp) m%vref = vref_rst  ! restart: reference speed of the initial run (not the current speeds)
      sp_nslow = 20; sp_nmax = 5000; sp_fac = 0.5_dp; sp_rthr = 0.005_dp
      call get_environment_variable('COBRA_LIPDT', envv, status=ios)
      lipdt = .not. (ios == 0 .and. envv(1:1) == '0')
      call get_environment_variable('COBRA_SPR', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) read(envv, *, iostat=ios) sp_rthr
      call get_environment_variable('COBRA_SPMAX', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) read(envv, *, iostat=ios) sp_nmax
      call get_environment_variable('COBRA_SPFAC', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) read(envv, *, iostat=ios) sp_fac
      call get_environment_variable('COBRA_SPN', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) read(envv, *, iostat=ios) sp_nslow
      call get_environment_variable('COBRA_VFAC', envv, status=ios)
      if (ios == 0 .and. len_trim(envv) > 0) then
         read(envv, *, iostat=ios) drb
         if (ios == 0 .and. drb >= 0) m%vfac = drb
      end if
      if (m%vref > 0.0_dp .and. m%vfac > 0.0_dp) write(*, '(a,es10.3,a,f6.1,a,es10.3,a)') &
         '  abnormal nodal speeds reported beyond ', m%vfac*m%vref, ' m/s (', m%vfac, ' x reference speed ', m%vref, &
         ' m/s; COBRA_VFAC)'

      do while (t < m%ctrl%t_end*(1.0_dp - 1.0e-12_dp))
         dt = min(m%ctrl%dt_scale*dtc, m%ctrl%dt_max)
         m%dt_nom = dt
         if (m%sp_ph > 0) dt = min(dt, sp_fac*dtc)  ! node splitting: release resolved with a reduced step
         m%dtn = dt
         do i = 1, m%ncont
            m%contacts(i)%dtn = dt
         end do
         ! output at exact times: the step is shortened to land on the next output, in two equal steps if the remainder
         ! is between 1 and 2 steps (never a tiny step)
         call land_on(dt, t, m%ctrl%t_end)
         if (abs(m%ctrl%t_end - t_next_out) < 1.0e-6_dp*m%ctrl%out_interval) t_next_out = m%ctrl%t_end  ! cumulated
         if (m%ctrl%out_interval > 0 .and. t_next_out - t > 1.0e-9_dp*m%ctrl%out_interval) &
            call land_on(dt, t, t_next_out)
         dtm = 0.5_dp*(dt_old + dt)
         ! output step: contact forces recorded (CFORCE field)
         m%want_fc = (m%ncont > 0 .or. m%npc > 0) .and. iand(out_mask_any(m), ishft(7, OUT_CF1)) /= 0 &
            .and. (t + dt >= m%ctrl%t_end*(1.0_dp - 1.0e-12_dp) .or. sethist_due(m, t + dt) .or. &
                     (m%ctrl%out_interval > 0 .and. t + dt >= t_next_out*(1.0_dp - 1.0e-9_dp)))
         if (m%want_fc) m%fcon = 0
         tw = wall()
         !$omp parallel do
         do i = 1, m%nnode
            m%v(1, i) = m%v(1, i) + dtm*m%a(1, i)
            m%v(2, i) = m%v(2, i) + dtm*m%a(2, i)
            m%v(3, i) = m%v(3, i) + dtm*m%a(3, i)
         end do
         !$omp end parallel do
         call apply_velocity_bc(m, .true., t + 0.5_dp*dt)
         if (m%sp_ph > 0) call split_watch()
         if (m%nrb > 0) then  ! rigid bodies: rigid-body velocities
            drb = 0
            call rigid_sync(m, .true., drb)
            econt = econt - drb
         end if
         call check_speeds(m, t + dt, 1)
         if (m%npl + m%ncl > 0) then  ! external work: f_ext(t_n) . v^{n+1/2} dt
            ewk = 0
            !$omp parallel do reduction(+:ewk)
            do i = 1, m%nnode
               ewk = ewk + (m%fext(1, i)*m%v(1, i) + m%fext(2, i)*m%v(2, i) + m%fext(3, i)*m%v(3, i))
            end do
            !$omp end parallel do
            m%wext = m%wext + dt*ewk
         end if
         if (m%npc > 0) call pc_work(m, dt, econt)  ! contacts between SPH particles
         do i = 1, m%ncont  ! penalty contacts: work over the step
            if (.not. m%contacts(i)%kinematic) call contact_pen_work(m%contacts(i), m%v, dt, econt)
         end do
         !$omp parallel do
         do i = 1, m%nnode
            m%u(1, i) = m%u(1, i) + dt*m%v(1, i)
            m%u(2, i) = m%u(2, i) + dt*m%v(2, i)
            m%u(3, i) = m%u(3, i) + dt*m%v(3, i)
         end do
         !$omp end parallel do
         if (m%nrb > 0) call rigid_move(m, dt)
         nkin = 0
         tm_int = tm_int + (wall() - tw)
         tw = wall()
         if (m%ncont > 0) call kinematic_contact(m, dt, econt, nkin)
         if (m%nrb > 0 .and. m%ncont > 0) then  ! contact impulses: rigid projection redone
            drb = 0
            call rigid_sync(m, .false., drb)
            econt = econt - drb
            call rigid_move(m, dt)
         end if
         if (m%ncont > 0) call check_speeds(m, t + dt, 2)
         tm_cont = tm_cont + (wall() - tw)

         vumat_time = t + dt
         tw = wall()
         call internal_forces(m, dt, eint, ehg, evis, dtc, nneg, nero)
         tm_elem = tm_elem + (wall() - tw)
         if (nero > 0) then  ! erosion: contact surfaces updated
            m%neroded = m%neroded + nero
            if (nero > max(1000, m%nelem/1000) .and. nmass < 20) then
               nmass = nmass + 1
               write(*, '(a,i0,a,es11.4,a,es10.3,a)') 'WARNING: massive erosion: ', nero, &
                  ' elements deleted in one step at time ', t + dt, ' (dt = ', dt, ')'
               do i = 1, m%nblock
                  if (sum(m%blocks(i)%nego) > 0) write(*, '(a,i0,a,a,a,4(i0,a))') '    block ', i, ' (', &
                     trim(m%blocks(i)%name), ') cumulative geometric erosion: ', m%blocks(i)%nego(1), &
                     ' (critical step), ', m%blocks(i)%nego(2), ' (V/V0), ', m%blocks(i)%nego(3), ' (stress), ', &
                     m%blocks(i)%nego(4), ' (shape)'
               end do
               write(*, '(a)') '    -> an instability (contact impulse, diverging law) often precedes '// &
                  'this message: see the energies / E0 lines and the previous messages.'
            end if
            tw = wall()
            call spawn_particles(m, t + dt)  ! eroded elements -> SPH particles (selected parts)
            if (m%ncont > 0) call contacts_rebuild(m, changed_only=.true.)
            call update_orphans(m, t + dt)  ! nodes left without element: cohesive springs released
            tm_rebuild = tm_rebuild + (wall() - tw)
         end if
         if (m%pf_nb > 0) then  ! stage 2: implicit non-local damage (phase field)
            tw = wall()
            call pf_solve(m, nstep + 1)
            tm_pf = tm_pf + (wall() - tw)
         end if
         dtc = coh_step(dtc, m%dt_coh, m%ctrl%coh_comb)
         if (m%rm_nlc > 0 .and. lipdt) dtc = coh_step(dtc, m%dt_lip, .true.)  ! cohesive lips: combined with the element step
         if (dtc >= huge(1.0_dp)) dtc = dtc_last  ! all elements eroded: initial critical step
         if (dtc < 0.5_dp*dtc0 .and. dtc0 > 0.0_dp) call watch_critical(m, t + dt)
         if (.not. (dtc >= dt_ratio*dtc0)) then  ! step divided by 10, 100... (or NaN): offending element
            call report_critical(m, t + dt, dtc, dtc0)
            do while (dtc < dt_ratio*dtc0 .and. dt_ratio > 1.0e-30_dp)
               dt_ratio = 0.1_dp*dt_ratio
            end do
            if (.not. (dtc >= 1.0e-6_dp*dtc0)) then
               write(*, '(a)') 'ERROR: time step collapsed (< 1e-6 x the initial step): job stopped. '// &
                  'Probable cause: highly distorted element or diverging material law (see the element above).'
               call write_frame(ures, m, t + dt)
               t_last_out = huge(1.0_dp); failed = .true.
               exit
            end if
         end if
         if (nneg > 0) then
            write(*, '(a,i0,a,es12.4)') 'ERROR: ', nneg, ' element(s) with negative volume at time ', t + dt
            write(*, '(a)') '  -> add a failure model (with erosion eps_max) to the materials concerned,'
            write(*, '(a)') '     or a stiffness hourglass control, or refine the mesh.'
            call write_frame(ures, m, t + dt)
            t_last_out = huge(1.0_dp); failed = .true.
            exit
         end if

         ! Accelerations: no system to solve, the mass matrix is diagonal
         tw = wall(); tw0 = tm_cont + tm_coh
         call compute_acceleration(m, dt, t + dt, econt, nact)
         tm_acc = tm_acc + (wall() - tw) - (tm_cont + tm_coh - tw0)
         nact = nact + nkin

         t = t + dt; dt_old = dt; nstep = nstep + 1

         if (m%sp_on) then  ! failure by node splitting
            tw = wall()
            call split_check(m, t, i)
            if (i > 0) m%sp_ph = 1  ! (re)start of the reduced-step phase
            tm_rebuild = tm_rebuild + (wall() - tw)
         end if
         if (m%rm_on .and. mod(nstep, m%rm_every) == 0) then  ! phase-field fracture: local remeshing
            tw = wall()
            call rm_check(m, t, drb, i)
            if (i > 0) dtc = min(dtc, drb)
            tm_rebuild = tm_rebuild + (wall() - tw)
         end if

         if (mod(nstep, 10) == 0 .or. t >= t_next_out*(1.0_dp - 1.0e-9_dp)) then
            ekin = kinetic_energy(m)
            write(uhist, '(i0,8(",",es15.7),2(",",i0),2(",",es15.7),",",i0)') nstep, t, dt, ekin, eint, ehg, evis, &
               econt, ekin + eint + ehg + evis + econt + m%ecoh - m%wext, nact, m%neroded, m%wext, m%ecoh, m%ncoh_failed
         end if
         if (m%nhs > 0) then
            tw = wall()
            call write_sethist(m, t, t >= m%ctrl%t_end*(1.0_dp - 1.0e-12_dp))
            tm_out = tm_out + (wall() - tw)
         end if
         if (m%ctrl%out_interval > 0 .and. t >= t_next_out*(1.0_dp - 1.0e-9_dp)) then
            tw = wall()
            call write_frame(ures, m, t); nframe = nframe + 1; t_last_out = t
            tm_out = tm_out + (wall() - tw)
            t_next_out = t_next_out + m%ctrl%out_interval
         end if
         if (t >= rst_next .and. t < m%ctrl%t_end*(1.0_dp - 1.0e-12_dp)) then  ! periodic restart file
            call dump_restart()
            do while (rst_next <= t)
               rst_next = rst_next + rst_dt
            end do
         end if
         if (mod(nstep, 20) == 0) then  ! stop requested (STOP file in the output folder)
            inquire(file=trim(outdir)//'/STOP', exist=ex)
            if (ex) then
               open(newunit=ust, file=trim(outdir)//'/STOP'); close(ust, status='delete')
               write(*, '(a,es12.5,a)') '  STOP requested: job stopped at t = ', t, &
                  ' s (last frame and restart file written; use Continue simulation to resume)'
               stopped = .true.
               exit
            end if
         end if
         ! progress: every 10 % of the simulated time, and every COBRA_PRINT_INTERVAL seconds of computing time (60 s)
         call system_clock(c1)
         if (t >= next_print .or. real(c1 - c0, dp)/crate >= next_wall) then
            ekin = kinetic_energy(m)
            ebal = ekin + eint + ehg + evis + econt + m%ecoh
            call progress_line(nstep, t, t_start, dt, real(c1 - c0, dp)/crate, m%ctrl%t_end, ekin0, ebal, m%wext, &
                               nact, m%neroded, m%ncoh_failed)
            if (ekin0 > 0.0_dp) then
               if ((ebal - m%wext)/ekin0 > 1.02_dp) call report_energy_growth(m, ekin0)
            end if
            tw = real(c1 - c0, dp)/crate
            if (nstep > nst_prev) write(*, '(a,f5.1,a,i0,a,3(a,f5.1))') '      of which VUMAT ', &
               100*tm_vumat/max(tw*nthreads, 1.0e-9_dp), ' % of the total time (', nthreads, ' threads)', &
               '   accelerations: loads', 100*tm_ld/max(tw, 1.0e-9_dp), '  assembly', &
               100*tm_asm/max(tw, 1.0e-9_dp), '  Tie', 100*tm_tie/max(tw, 1.0e-9_dp)
            if (nstep > nst_prev) write(*, '(a,f8.3,a,6(a,f5.1))') '      time per step: ', (tw - cpu_prev)/(nstep - nst_prev), &
               ' s   breakdown (%):', ' elements', 100*tm_elem/max(tw, 1.0e-9_dp), '  contact', &
               100*tm_cont/max(tw, 1.0e-9_dp), '  cohesive', 100*tm_coh/max(tw, 1.0e-9_dp), '  integration', &
               100*tm_int/max(tw, 1.0e-9_dp), '  accelerations', 100*tm_acc/max(tw, 1.0e-9_dp), '  erosion', &
               100*tm_rebuild/max(tw, 1.0e-9_dp)
            if (m%pf_nb > 0 .and. nstep > nst_prev) write(*, '(a,f5.1,a,f8.1,a)') '      phase-field damage: ', &
               100*tm_pf/max(tw, 1.0e-9_dp), ' % of the time, ', real(m%pf_iter, dp)/max(m%pf_nsolve, 1_i8), &
               ' CG iterations / solve'
            if (m%ncont > 0) write(*, '(a,4(a,f5.1),a,f7.1,a)') '      contact (% of total):', ' tracking', &
               100*tm_cupd/max(tw, 1.0e-9_dp), '  cohesive filter', 100*tm_cneed/max(tw, 1.0e-9_dp), &
               '  detection', 100*tm_cdet/max(tw, 1.0e-9_dp), '  corrections', 100*tm_ckin/max(tw, 1.0e-9_dp), &
               '   full searches / step:', real(m%nfull_pair, dp)/max(nstep - nstep0, 1), ' pairs'
            nst_prev = nstep; cpu_prev = tw
            if (ekin0 > 0.0_dp) write(*, '(a,7(a,g10.3))') '      energies / E0:', ' kin=', ekin/ekin0, &
               ' int=', eint/ekin0, ' hourglass=', ehg/ekin0, ' visc=', evis/ekin0, ' contact=', econt/ekin0, &
               ' cohesive=', m%ecoh/ekin0, ' Wext=', m%wext/ekin0
            if (t >= next_print) then
               call report_hourglass(m)
               next_print = next_print + 0.1_dp*m%ctrl%t_end
            end if
            do while (next_wall <= real(c1 - c0, dp)/crate)
               next_wall = next_wall + wall_interval
            end do
         end if
      end do

      if (t > t_last_out*(1.0_dp + 1.0e-12_dp) .and. nframe > 0) then  ! last frame at t_end
         call write_frame(ures, m, t); nframe = nframe + 1; t_last_out = t
      end if
      if (rst_on .and. .not. failed .and. t > t_start) call dump_restart()
      call system_clock(c1)
      call close_results(ures)
      call rm_close_output(m)
      call rm_report(m)
      do i = 1, m%ncoh  ! interfaces with stiffness from the elements: final stiffnesses
         if (.not. m%cohs(i)%kvar) cycle
         write(*, '(a,i0,a,3es10.3,a,3es10.3,a)') '  cohesive interface ', i, ': stiffness from the elements, mean ', &
            sum(m%cohs(i)%kj, dim=2)/max(m%cohs(i)%ns, 1), ' Pa/m, max ', maxval(m%cohs(i)%kj, dim=2), ' Pa/m'
      end do
      call close_sethist()
      call pf_dump(m)
      close(uhist)
      write(*, '(a,i0,a,i0,a)') '  completed: ', nstep, ' steps, ', nframe, ' frames written'
      if (m%ncont > 0) write(*, '(a,i0,a,i0,a,es10.3,a)') '  contact search: ', m%nfull_srch, &
         ' part update(s), ', m%nincr_srch, ' unchanged (base margin ', m%cdelta, ' m)'
      if (m%ncont > 0) then
         do i = 1, m%nside
            if (m%sides(i)%nep <= 0 .or. m%sides(i)%nblk <= 0) cycle
            write(*, '(a,i8,a,es10.3,a,i6,a,a)') '    ', m%sides(i)%nep, ' epochs (allowed displacement ', &
               m%sides(i)%dallow, ' m, grids ', m%sides(i)%ngrid, ') : ', trim(m%blocks(m%sides(i)%blocks(1))%name)
         end do
      end if
      do i = 1, m%nblock
         if (sum(m%blocks(i)%nego) > 0) write(*, '(a,i0,a,a,a,i0,a,i0,a,i0,a,i0,a)') '  geometric erosion block ', i, &
            ' (', trim(m%blocks(i)%name), ') : ', m%blocks(i)%nego(1), ' (critical step), ', m%blocks(i)%nego(2), &
            ' (V/V0), ', m%blocks(i)%nego(3), ' (max stress), ', m%blocks(i)%nego(4), ' (shape) elements'
      end do
      write(*, '(a,f10.3,a,es10.3,a)') '  computing time: ', real(c1 - c0, dp)/crate, ' s  (', &
         real(c1 - c0, dp)/crate/max(nstep - nstep0, 1)/max(m%nelem, 1)*1.0e9_dp, ' ns / element / step)'
      ttot = max(real(c1 - c0, dp)/crate, 1.0e-12_dp)
      write(*, '(a)') '  computing time breakdown:'
      write(*, '(a,f10.2,a,f5.1,a)') '    elements (laws, forces)      : ', tm_elem, ' s (', 100*tm_elem/ttot, ' %)'
      if (sum(tm_sph) > 0) write(*, '(a,4f9.2,a)') '      SPH (neighbours, gradients, laws, forces): ', tm_sph, ' s'
      write(*, '(a,f10.2,a,f5.1,a)') '    contact (detection, forces)  : ', tm_cont, ' s (', 100*tm_cont/ttot, ' %)'
      write(*, '(a,f10.2,a,f5.1,a)') '    cohesive interfaces          : ', tm_coh, ' s (', 100*tm_coh/ttot, ' %)'
      write(*, '(a,f10.2,a,f5.1,a)') '    erosion / local remeshing    : ', tm_rebuild, ' s (', 100*tm_rebuild/ttot, ' %)'
      if (m%pf_nb > 0) write(*, '(a,f10.2,a,f5.1,a,f8.1,a)') '    phase-field damage (implicit): ', tm_pf, ' s (', &
         100*tm_pf/ttot, ' %),', real(m%pf_iter, dp)/max(m%pf_nsolve, 1_i8), ' CG iterations / solve'
      write(*, '(a,f10.2,a,f5.1,a)') '    outputs                      : ', tm_out, ' s (', 100*tm_out/ttot, ' %)'
      write(*, '(a,f10.2,a,f5.1,a)') '    integration (v, u, BC)       : ', tm_int, ' s (', 100*tm_int/ttot, ' %)'
      write(*, '(a,f10.2,a,f5.1,a)') '    accelerations (forces, Tie)  : ', tm_acc, ' s (', 100*tm_acc/ttot, ' %)'
      write(*, '(a,f10.2,a,f5.1,a)') '    other (energies, tracking...): ', &
         ttot - tm_elem - tm_cont - tm_coh - tm_rebuild - tm_out - tm_int - tm_acc - tm_pf, ' s (', &
         100*(ttot - tm_elem - tm_cont - tm_coh - tm_rebuild - tm_out - tm_int - tm_acc - tm_pf)/ttot, ' %)'
      call report_hourglass(m)
   contains
      !> Node splitting: end of the reduced-step phase when the release of the split nodes has settled, i.e. when
      !> their velocity no longer alternates from one step to the next (highest mesh modes damped): ratio
      !> R = sum m |v - v_prev|^2 / sum m (|v|^2 + |v_prev|^2 + (0.05 v_max)^2) below COBRA_SPR (0.005), after at least
      !> COBRA_SPN (20) steps and at most COBRA_SPMAX (5000) steps after the last event.
      subroutine split_watch()
         integer :: k_, n_
         real(dp) :: num_, den_, w_, vm_
         num_ = 0; den_ = 0; w_ = 0
         do k_ = 1, m%sp_nw
            n_ = m%sp_w(k_)
            num_ = num_ + m%mass(n_)*sum((m%v(:, n_) - m%sp_vw(:, k_))**2)
            den_ = den_ + m%mass(n_)*(sum(m%v(:, n_)**2) + sum(m%sp_vw(:, k_)**2))
            w_ = w_ + m%mass(n_)
            vm_ = norm2(m%v(:, n_))
            if (vm_ > m%sp_vmax) m%sp_vmax = vm_
            m%sp_vw(:, k_) = m%v(:, n_)
         end do
         den_ = den_ + w_*(0.05_dp*m%sp_vmax)**2
         m%sp_ph = m%sp_ph + 1; m%sp_nred = m%sp_nred + 1
         if (m%sp_ph > sp_nmax .or. (m%sp_ph > sp_nslow .and. num_ <= sp_rthr*den_)) then
            m%sp_ph = 0; m%sp_nw = 0; m%sp_vmax = 0
         end if
      end subroutine split_watch

      !> Restart file (alternating restart_1.bin / restart_2.bin: the previous one stays valid if writing is
      !> interrupted).
      subroutine dump_restart()
         real(dp) :: tw_
         character(len=16) :: nm
         tw_ = wall()
         sc = 0
         sc(1) = dt_old; sc(2) = nstep; sc(3) = eint; sc(4) = ehg; sc(5) = evis; sc(6) = econt
         sc(7) = nmass; sc(8) = dtc; sc(9) = dtc_last; sc(10) = dtc0; sc(11) = dt_ratio; sc(12) = ekin0
         sc(13) = nframe; sc(14) = m%vref
         rst_k = merge(2, 1, rst_k == 1)
         write(nm, '(a,i0,a)') 'restart_', rst_k, '.bin'
         call restart_write(m, trim(outdir)//'/'//trim(nm), t, sc)
         write(*, '(a,a,a,es12.5,a,f7.1,a)') '  restart file ', trim(nm), ' written (t = ', t, ' s, ', &
            wall() - tw_, ' s)'
         flush(6)
         tm_out = tm_out + (wall() - tw_)
      end subroutine dump_restart
   end subroutine run_simulation

end module cobra_solver

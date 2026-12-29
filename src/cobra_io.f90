!> Binary inputs / outputs ("stream" access, without external dependency).
!>
!> The format is written by python/cobra/model.py and read back by python/cobra/results.py. Both sides use the native
!> byte order of the machine.
module cobra_io
   use cobra_kinds
   use cobra_material
   use cobra_model
   use cobra_contact
   use cobra_phasefield, only: pf_degrade, pf_gb
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
   implicit none
   private
   public :: read_input, open_results, write_frame, close_results, open_sethist, write_sethist, close_sethist, sethist_due
   public :: out_mask_any

   character(len=8), parameter :: MAGIC_IN  = 'COBRAIN2'
   character(len=8), parameter :: MAGIC_OUT = 'COBRARS7'

   integer, save :: ucoh = -1  !< cohesive.bin file (if cohesive interfaces)
   logical, save :: coh_open = .false.
   !> insertion on stress (d not resolved): nodal damage of the cohesive lips (dm / dc, 1 = open), output in the damage
   !> field instead of d
   real(sp), allocatable, save :: lipd(:)
   integer, save :: uhs = -1  !< sethist.bin file (sets with their own output)
   logical, save :: hs_open = .false.

contains

   !> Read the input file fname (written by python/cobra/model.py) into the model m: control, nodes, materials, blocks,
   !> conditions, loads, interactions, phase-field, sets, rigid bodies and couplings.
   subroutine read_input(fname, m)
      character(len=*), intent(in) :: fname
      type(model_t), intent(inout), target :: m  !< target: shared contact sides (pointers)
      type(side_t) :: sd
      integer :: k
      integer :: u, ios, i, ib, nn
      integer(ip) :: ver, i4, mt, np, et, nel, mid, nmod, cat, hast
      real(dp) :: cpar(8), pcpar(4), pfg(3), pfp(24)
      integer :: ios_pc
      logical :: hsmask
      integer :: j
      real(dp) :: rt(2), rmode, fr8(8)
      real(dp), allocatable :: pbuf(:)
      character(len=80) :: mname
      character(len=8) :: magic
      real(dp) :: c(12), hg(13), cohp(16), p2d(2), spr(4), cadv(12)

      open(newunit=u, file=fname, access='stream', form='unformatted', status='old', &
           action='read', iostat=ios)
      if (ios /= 0) then
         write(*, '(a)') 'ERROR: cannot open '//trim(fname)
         error stop 1
      end if
      read(u) magic, ver
      if (magic /= MAGIC_IN) error stop 'Invalid input file (magic)'
      if (ver /= 24) error stop 'Unsupported input file version (expected: 24) : rebuild the solver (build/)'

      read(u) c
      m%ctrl%t_end = c(1); m%ctrl%dt_scale = c(2); m%ctrl%out_interval = c(3)
      m%ctrl%qhg = c(4); m%ctrl%bv1 = c(5); m%ctrl%bv2 = c(6); m%ctrl%dt_max = c(7)
      m%ctrl%hg_type = nint(c(8)); m%ctrl%qhs = c(9)
      m%ctrl%outmask = ior(ior(nint(c(10)), ibset(0, OUT_U)), ibset(0, OUT_STATUS))
      m%ctrl%coh_comb = c(11) > 0.5_dp
      model_dim = nint(c(12))  ! 0: 3D, 1: planar, 2: axisymmetric
      if (model_dim < 0 .or. model_dim > 2) error stop 'Unknown model dimension'

      read(u) i4; m%nnode = i4; nn = m%nnode
      allocate(m%x0(3, nn), m%v(3, nn))
      read(u) m%x0
      read(u) m%v

      read(u) i4; m%nmat = i4
      allocate(m%mats(m%nmat))
      ! Material = rho, T0, then a list of modules (category, model, parameters)
      do i = 1, m%nmat
         read(u) mname
         m%mats(i)%name = mname
         read(u) rt
         m%mats(i)%rho0 = rt(1); m%mats(i)%T0 = rt(2)
         read(u) nmod
         do j = 1, nmod
            read(u) cat, mt, np
            if (allocated(pbuf)) deallocate(pbuf)
            allocate(pbuf(max(np, 1)))
            if (np > 0) read(u) pbuf(1:np)
            call mat_add_module(m%mats(i), int(cat), int(mt), int(np), pbuf)
         end do
         call mat_check(m%mats(i))
      end do

      read(u) i4; m%nblock = i4
      allocate(m%blocks(m%nblock))
      m%nelem = 0
      do ib = 1, m%nblock
         read(u) et, nel, mid
         associate (blk => m%blocks(ib))
            blk%etype = et
            blk%nnpe = etype_nnpe(et)
            if (blk%nnpe == 0) error stop 'Unknown element type'
            blk%nel = nel
            blk%matid = mid
            if (mid < 1 .or. mid > m%nmat) error stop 'Invalid material number'
            allocate(blk%conn(blk%nnpe, nel))
            read(u) blk%conn
            read(u) hast
            if (hast == 1) then
               allocate(blk%temp0(nel))
               read(u) blk%temp0
            end if
            read(u) hast  ! initial material axes per element (composites)
            if (hast == 1 .or. hast == 2) then  ! 2: non-orthonormal frame
               allocate(blk%axes0(9, nel))
               read(u) blk%axes0
               blk%skew = hast == 2
            end if
            read(u) hg  ! hourglass: type, qv, qs; distortion: active, ratio
            blk%hg_type = nint(hg(1)); blk%qhv = hg(2); blk%qhs = hg(3)
            blk%dc = hg(4) > 0.5_dp; blk%dcr = hg(5)
            blk%ero_dtr = hg(6); blk%ero_jmin = hg(7); blk%ero_jmax = hg(8); blk%ero_smax = hg(9)
            blk%ero_jc = hg(12)
            blk%del_all = hg(13) > 0.5_dp .and. hg(13) < 2.5_dp .and. (et == ETYPE_C3D8 .or. et == ETYPE_QUAD4)
            ! (C3D8, CPE4 / CPS4 / CAX4: deletion at the last failed point); 3: node splitting
            blk%split = hg(13) > 2.5_dp
            blk%hg_part = hg(13) > 1.5_dp .and. blk%del_all      ! + hourglass control of partly failed elements
            blk%hg_tan = hg(10) > 0.5_dp; blk%hg_rmin = min(max(hg(11), 1.0e-4_dp), 1.0_dp)
            if (blk%dc .and. (blk%dcr <= 0.0_dp .or. blk%dcr >= 1.0_dp)) &
               error stop 'Distortion control: ratio expected in ]0, 1['
            if (blk%hg_type < HG_NONE .or. blk%hg_type > HG_ENHANCED) error stop 'Unknown hourglass control'
            if (any(blk%conn < 1) .or. any(blk%conn > nn)) error stop 'Connectivity out of bounds'
            if (etype_is_2d(et)) then  ! 2D block: formulation, out-of-plane thickness
               read(u) p2d
               blk%pmode = nint(p2d(1)); blk%thick = p2d(2)
               if (model_dim == 0) error stop '2D elements in a 3D model'
               if (blk%pmode < 1 .or. blk%pmode > 3) error stop '2D block: unknown formulation'
               if ((blk%pmode == 3) .neqv. (model_dim == 2)) &
                  error stop '2D block: axisymmetric elements only (and all) in an axisymmetric model'
               if (blk%pmode /= 3 .and. blk%thick <= 0.0_dp) error stop '2D block: thickness must be > 0'
               if (blk%pmode == 3) blk%thick = 1
            else if (model_dim /= 0 .and. et /= ETYPE_SPH) then
               error stop '3D elements in a 2D model'
            end if
            if (blk%split) then  ! node splitting: reserve nodes
               if (et /= ETYPE_C3D8 .and. et /= ETYPE_QUAD4) &
                  error stop 'Node splitting: fully integrated C3D8 / CPE4 / CPS4 / CAX4 elements only'
               read(u) spr
               blk%sp_n0 = nint(spr(1)); blk%sp_n1 = nint(spr(2)); blk%sp_next = blk%sp_n0; blk%sp_gf = max(spr(3), 0.0_dp)
               if (blk%sp_n0 < 1 .or. blk%sp_n1 > nn) error stop 'Node splitting: reserve nodes out of bounds'
               m%sp_on = .true.; m%rm_on = .true.
            end if
            if (model_dim /= 0 .and. et == ETYPE_SPH) error stop 'SPH particles are not available in 2D models'
            if (et == ETYPE_SPH) then  ! particles: volumes, smoothing lengths, viscosity
               allocate(blk%sph_v0in(nel), blk%sph_h0in(nel))
               read(u) blk%sph_v0in
               read(u) blk%sph_h0in
               read(u) rt
               blk%sph_alpha = rt(1); blk%sph_beta = rt(2)
               read(u) i4; blk%sph_link = i4
               read(u) i4; blk%sph_npl = i4
               do j = 1, blk%sph_npl
                  read(u) rt
                  if (nint(rt(1)) < 0 .or. nint(rt(1)) > 2) error stop 'SPH: invalid symmetry plane'
                  blk%sph_pside(nint(rt(1)) + 1) = 2  ! side determined at initialisation
                  blk%sph_pval(nint(rt(1)) + 1) = rt(2)
               end do
               read(u) fr8  ! failed particles: mode, K, G, B, M, sigma_HEL, P_HEL, q_max
               blk%sph_fmode = nint(fr8(1)); blk%sph_fpar = fr8(2:8)
               if (blk%sph_fmode < 0 .or. blk%sph_fmode > 2) error stop 'SPH: unknown failed-particle mode'
               if (any(blk%sph_v0in <= 0.0_dp) .or. any(blk%sph_h0in <= 0.0_dp)) &
                  error stop 'SPH: particle volumes and smoothing lengths must be > 0'
            end if
            blk%eoffset = m%nelem
            m%nelem = m%nelem + nel
         end associate
      end do

      read(u) i4; m%nbc = i4
      allocate(m%bc_node(m%nbc), m%bc_dof(m%nbc), m%bc_val(m%nbc), m%bc_v0(m%nbc), m%bc_amp(m%nbc))
      if (m%nbc > 0) then
         read(u) m%bc_node
         read(u) m%bc_dof
         read(u) m%bc_val
         read(u) m%bc_amp
      end if
      m%bc_v0 = m%bc_val
      m%bc_hasamp = any(m%bc_amp > 0)

      ! Tie constraints
      read(u) i4; m%ntie = i4
      allocate(m%ties(m%ntie))
      do i = 1, m%ntie
         associate (t => m%ties(i))
            read(u) i4; t%ns = i4
            allocate(t%slave(t%ns), t%mn(3, t%ns), t%w(3, t%ns))
            read(u) t%slave
            read(u) t%mn
            read(u) t%w
         end associate
      end do
      ! Cohesive interfaces
      read(u) i4; m%ncoh = i4
      allocate(m%cohs(m%ncoh))
      do i = 1, m%ncoh
         associate (cz => m%cohs(i))
            read(u) cohp
            cz%K = cohp(1:3); cz%t0 = cohp(4:6); cz%G = cohp(7:9); cz%eta = cohp(10); cz%dfail = cohp(11)
            cz%crit = nint(cohp(12)); cz%evol = nint(cohp(13)); cz%hard = cohp(14) > 0.5_dp
            cz%mup = cohp(15); cz%mupg = cohp(16) > 0.5_dp
            read(u) i4; cz%ns = i4
            allocate(cz%slave(cz%ns), cz%mn(3, cz%ns), cz%w(3, cz%ns), cz%area(cz%ns))
            read(u) cz%slave
            read(u) cz%mn
            read(u) cz%w
            read(u) cz%area
            read(u) cadv  ! advanced options: stiffness from the elements, rate-dependent strengths / energies
            cz%kvar = cadv(1) > 0.5_dp; cz%tint = cadv(2); cz%ksdv = nint(cadv(3:5))
            cz%ron = cadv(6) > 0.5_dp; cz%rct = cadv(7); cz%rcg = cadv(8); cz%rref = max(cadv(9), 1.0e-30_dp)
            cz%rcap = cadv(10); cz%rtau = cadv(11)
            if (cz%kvar) then
               allocate(cz%eref(4, cz%ns))
               read(u) cz%eref
            end if
         end associate
      end do
      ! Contact pairs
      read(u) i4; m%ncont = i4
      allocate(m%contacts(m%ncont), m%sides(max(2*m%ncont, 1)))
      m%nside = 0
      do i = 1, m%ncont
         associate (c => m%contacts(i))
            read(u) cpar
            c%mu = cpar(1); c%kfac = cpar(2); c%xi = cpar(3); c%ktfac = cpar(4)
            c%kinematic = cpar(5) > 0.5_dp; c%adjust = cpar(6) > 0.5_dp; c%self = cpar(7) > 0.5_dp
            c%coh = nint(cpar(8))
            if (c%self) c%adjust = .false.
            call read_side(u, sd)
            k = shared_side(m, sd)  ! (separate call: the function modifies m)
            c%ms => m%sides(k)
            call read_side(u, sd)
            k = shared_side(m, sd)
            c%ss => m%sides(k)
         end associate
      end do
      ! Amplitudes, pressures, concentrated forces
      read(u) i4; m%namp = i4
      allocate(m%amps(m%namp))
      do i = 1, m%namp
         read(u) i4; m%amps(i)%n = i4
         allocate(m%amps(i)%t(i4), m%amps(i)%a(i4))
         read(u) m%amps(i)%t
         read(u) m%amps(i)%a
      end do
      read(u) i4; m%npl = i4
      allocate(m%ploads(m%npl))
      do i = 1, m%npl
         associate (pl => m%ploads(i))
            read(u) nel, mt
            pl%nf = nel; pl%amp = mt
            read(u) pl%p, rmode, pl%dir
            pl%mode = nint(rmode)
            allocate(pl%fn(4, pl%nf), pl%own(2, pl%nf))
            read(u) pl%fn
            read(u) pl%own
            allocate(pl%fac(pl%nf))
            read(u) i4  ! spatial amplitude (factor per face)
            if (i4 == 1) then
               read(u) pl%fac
            else
               pl%fac = 1
            end if
            if (pl%amp < 0 .or. pl%amp > m%namp) error stop 'Pressure: unknown amplitude'
            if (any(pl%fn(1:2, :) < 1) .or. any(pl%fn > nn)) error stop 'Pressure: nodes out of bounds'
            if (model_dim == 0 .and. any(pl%fn(3, :) < 1)) error stop 'Pressure: nodes out of bounds'  ! (2D: edges)
         end associate
      end do
      read(u) i4; m%ncl = i4
      allocate(m%cloads(m%ncl))
      do i = 1, m%ncl
         associate (cl => m%cloads(i))
            read(u) nel, mt, i4
            cl%nn = nel; cl%amp = mt; cl%mode = i4
            if (cl%mode == 1) then
               allocate(cl%fv(3, cl%nn))
               read(u) cl%fv
            else
               read(u) cl%f
            end if
            allocate(cl%nodes(cl%nn))
            read(u) cl%nodes
            if (cl%amp < 0 .or. cl%amp > m%namp) error stop 'Force: unknown amplitude'
            if (any(cl%nodes < 1) .or. any(cl%nodes > nn)) error stop 'Force: nodes out of bounds'
         end associate
      end do
      ! Contacts between SPH particles (optional: missing from older files)
      read(u, iostat=ios_pc) i4
      if (ios_pc /= 0) i4 = 0
      m%npc = i4
      allocate(m%pcs(m%npc))
      do i = 1, m%npc
         associate (pc => m%pcs(i))
            read(u) pcpar
            pc%kfac = pcpar(1); pc%xi = pcpar(2); pc%mu = pcpar(3); pc%self = pcpar(4) > 0.5_dp
            read(u) i4
            allocate(pc%ba(i4))
            read(u) pc%ba
            read(u) i4
            allocate(pc%bb(i4))
            read(u) pc%bb
            if (any(pc%ba < 1) .or. any(pc%ba > m%nblock) .or. any(pc%bb < 1) .or. any(pc%bb > m%nblock)) &
               error stop 'SPH contact: blocks out of bounds'
         end associate
      end do
      ! Phase-field damage (optional): global settings then the blocks concerned
      read(u, iostat=ios_pc) i4
      if (ios_pc /= 0) i4 = 0
      if (i4 > 0) then
         read(u) pfg
         m%pf_tol = pfg(1); m%pf_maxit = max(nint(pfg(2)), 1); m%pf_every = max(nint(pfg(3)), 1)
         do i = 1, i4
            read(u) ib
            if (ib < 1 .or. ib > m%nblock) error stop 'Phase-field: block out of bounds'
            read(u) pfp
            associate (blk => m%blocks(ib))
               blk%pf_on = .true.
               blk%pf_model = nint(pfp(1)); blk%pf_gc = pfp(2); blk%pf_l = pfp(3); blk%pf_k = pfp(4)
               blk%pf_split = nint(pfp(5)); blk%pf_dero = pfp(6)
               blk%pf_drv = nint(pfp(7)); blk%pf_udeg = pfp(8) > 0.5_dp
               blk%pf_ft = pfp(9); blk%pf_soft = max(1, min(3, nint(pfp(10)))); blk%pf_rank = pfp(11) > 0.5_dp
               blk%pf_gst = pfp(22); blk%pf_var = pfp(23) > 0.5_dp
               if (blk%pf_split == 3 .and. blk%pf_gst < -1.0_dp) error stop 'Phase-field star-convex: gamma* >= -1 expected'
               if (nint(pfp(13)) == 1) then  ! fracture by local remeshing (instead of erosion)
                  blk%rm_dc = pfp(14); blk%rm_rest = pfp(15) > 0.5_dp; blk%rm_lip = pfp(16) > 0.5_dp
                  if (pfp(24) > 0.0_dp) blk%rm_rr = pfp(24)
                  blk%rm_crit = nint(pfp(12))
                  if (blk%rm_crit == 1 .and. blk%pf_model /= 3) &
                     error stop 'Remeshing: stress-based insertion requires the PF-CZM model (strength ft)'
                  if (blk%rm_crit == 1) blk%rm_rest = .false.
                  m%rm_every = max(1, nint(pfp(17))); blk%rm_dtr = max(pfp(18), 0.0_dp)
                  m%rm_on = .true.
                  if (nint(pfp(19)) > 0) then  ! block of the part: number of its reserve block
                     blk%rm_to = nint(pfp(19))
                  else  ! reserve block: range of its nodes
                     blk%rm_child = .true.; blk%rm_to = ib
                     blk%rm_n0 = nint(pfp(20)); blk%rm_n1 = nint(pfp(21)); blk%rm_nnext = blk%rm_n0
                     if (blk%etype /= merge(ETYPE_TRI3, ETYPE_C3D4, model_dim > 0)) &
                        error stop 'Remeshing: the reserve block must be C3D4 (2D: triangles)'
                     if (blk%rm_n0 < 1 .or. blk%rm_n1 > nn .or. blk%rm_n1 < blk%rm_n0) &
                        error stop 'Remeshing: invalid reserve node range'
                  end if
                  if (blk%rm_dc <= 0.0_dp .or. blk%rm_dc > 1.0_dp) error stop 'Remeshing: cut threshold in ]0, 1]'
               end if
               if (blk%pf_model == 3 .and. blk%pf_ft <= 0.0_dp) error stop 'Phase-field CZM: ft must be > 0' 
               read(u) i4  ! PF-CZM: strength of each element (Weibull distribution)
               if (i4 == 1) then
                  allocate(blk%pf_fte(blk%nel))
                  read(u) blk%pf_fte
                  if (any(blk%pf_fte <= 0.0_dp)) error stop 'Phase-field CZM: element strengths must be > 0'
               end if
               if (blk%pf_gc <= 0.0_dp .or. blk%pf_l <= 0.0_dp) error stop 'Phase-field: Gc and l must be > 0'
               if (blk%etype == ETYPE_SPH) error stop 'Phase-field: not available for SPH blocks'
            end associate
         end do
      end if
      ! Sets with their own history output (optional)
      read(u, iostat=ios_pc) i4
      if (ios_pc /= 0) i4 = 0
      hsmask = i4 < 0  ! negative count: output fields given per set
      m%nhs = abs(i4)
      allocate(m%hsets(m%nhs))
      do i = 1, m%nhs
         associate (hs => m%hsets(i))
            read(u) hs%dt
            read(u) i4; hs%nn = i4
            allocate(hs%nodes(hs%nn)); read(u) hs%nodes
            read(u) i4; hs%ne = i4
            allocate(hs%eg(hs%ne), hs%eb(hs%ne), hs%ep(hs%ne)); read(u) hs%eg
            hs%mask = m%ctrl%outmask
            if (hsmask) then
               read(u) i4; hs%mask = i4
            end if
            hs%mask = ior(ior(hs%mask, ibset(0, OUT_U)), ibset(0, OUT_STATUS))  ! always written
            if (any(hs%nodes < 1) .or. any(hs%nodes > nn)) error stop 'Set history: nodes out of bounds'
            if (any(hs%eg < 1) .or. any(hs%eg > m%nelem)) error stop 'Set history: elements out of bounds'
            if (hs%dt <= 0.0_dp) error stop 'Set history: output interval must be > 0'
         end associate
      end do
      ! Rigid bodies (optional): blocks of each rigid part
      read(u, iostat=ios_pc) i4
      if (ios_pc /= 0) i4 = 0
      m%nrb = i4
      allocate(m%rbs(m%nrb))
      do i = 1, m%nrb
         read(u) i4
         m%rbs(i)%nb = i4
         allocate(m%rbs(i)%blocks(i4))
         do j = 1, int(i4)
            read(u) ib
            if (ib < 1 .or. ib > m%nblock) error stop 'Rigid body: block out of bounds'
            m%rbs(i)%blocks(j) = int(ib)
            if (m%blocks(ib)%etype == ETYPE_SPH) error stop 'Rigid body: not available for SPH particles'
            m%blocks(ib)%rigid = .true.
         end do
      end do
      ! Rigid couplings ("displacement / rotation" BC with blocked rotation): node sets bound to their centre of mass,
      ! translations and rotations free or blocked per axis
      read(u, iostat=ios_pc) i4
      if (ios_pc /= 0) i4 = 0
      if (i4 > 0) then
         block
            type(rigid_t), allocatable :: tmp(:)
            integer(ip) :: fl6(6)
            allocate(tmp(m%nrb + i4))
            if (m%nrb > 0) tmp(1:m%nrb) = m%rbs
            do i = m%nrb + 1, m%nrb + int(i4)
               read(u) nel, fl6
               allocate(tmp(i)%nodes(nel))
               read(u) tmp(i)%nodes
               if (any(tmp(i)%nodes < 1) .or. any(tmp(i)%nodes > nn)) error stop 'Coupling: nodes out of bounds'
               tmp(i)%coupling = .true.
               tmp(i)%fix = fl6(1:3) == 1
               tmp(i)%lockr = fl6(4:6) == 1
            end do
            m%nrb = m%nrb + int(i4)
            call move_alloc(tmp, m%rbs)
         end block
      end if
      close(u)
      call read_block_names(fname, m)
   end subroutine read_input

   !> Names of the blocks (part, material) written by the interface next to input.bin (blocks.txt, optional):
   !> "number<TAB>text" per line. Used only in the messages.
   subroutine read_block_names(fname, m)
      character(len=*), intent(in) :: fname
      type(model_t), intent(inout) :: m
      character(len=512) :: line
      integer :: u, ios, k, ib, j
      k = max(index(fname, '/', back=.true.), index(fname, char(92), back=.true.))
      open(newunit=u, file=fname(1:k)//'blocks.txt', status='old', action='read', iostat=ios)
      if (ios /= 0) return
      do
         read(u, '(a)', iostat=ios) line
         if (ios /= 0) exit
         j = index(line, char(9))
         if (j <= 1) cycle
         read(line(1:j-1), *, iostat=ios) ib
         if (ios /= 0 .or. ib < 1 .or. ib > m%nblock) cycle
         m%blocks(ib)%name = adjustl(line(j+1:))
      end do
      close(u)
   end subroutine read_block_names

   !> Index of the identical contact side (same blocks) already read, or of the new side (sd is moved into it).
   integer function shared_side(m, sd) result(k)
      type(model_t), intent(inout) :: m
      type(side_t), intent(inout) :: sd
      integer :: j
      do j = 1, m%nside
         if (m%sides(j)%nblk == sd%nblk .and. m%sides(j)%nf == sd%nf) then
            if (all(m%sides(j)%blocks == sd%blocks)) then
               k = j
               deallocate(sd%blocks, sd%fn, sd%own)
               return
            end if
         end if
      end do
      m%nside = m%nside + 1
      k = m%nside
      m%sides(k)%nblk = sd%nblk; m%sides(k)%nf = sd%nf
      call move_alloc(sd%blocks, m%sides(k)%blocks)
      call move_alloc(sd%fn, m%sides(k)%fn)
      call move_alloc(sd%own, m%sides(k)%own)
      if (m%sides(k)%nf > 0) then
         m%sides(k)%nlo = int(minval(m%sides(k)%fn, mask=m%sides(k)%fn > 0))
         m%sides(k)%nhi = int(maxval(m%sides(k)%fn))
      end if
      do j = 1, m%sides(k)%nblk  ! SPH particles (without faces): range of their nodes
         associate (b => m%blocks(m%sides(k)%blocks(j)))
            if (b%etype == ETYPE_SPH .and. b%nel > 0) then
               if (m%sides(k)%nf > 0 .or. j > 1) then
                  m%sides(k)%nlo = min(m%sides(k)%nlo, int(minval(b%conn)))
                  m%sides(k)%nhi = max(m%sides(k)%nhi, int(maxval(b%conn)))
               else
                  m%sides(k)%nlo = int(minval(b%conn)); m%sides(k)%nhi = int(maxval(b%conn))
               end if
            end if
         end associate
      end do
   end function shared_side

   !> Side of a contact pair: blocks of the part, faces (4 nodes, 0 for a triangle) and owners (block, original element)
   !> x 2.
   subroutine read_side(u, sd)
      integer, intent(in) :: u
      type(side_t), intent(inout) :: sd
      integer(ip) :: i4
      read(u) i4; sd%nblk = i4
      allocate(sd%blocks(sd%nblk))
      read(u) sd%blocks
      read(u) i4; sd%nf = i4
      allocate(sd%fn(4, sd%nf), sd%own(4, sd%nf))
      read(u) sd%fn
      read(u) sd%own
   end subroutine read_side

   !> Open the results file (and cohesive.bin) and write its header; append: restart (frames appended).
   subroutine open_results(fname, m, u, append)
      character(len=*), intent(in) :: fname
      type(model_t), intent(in) :: m
      integer, intent(out) :: u
      logical, intent(in), optional :: append
      integer :: ib
      logical :: app
      app = .false.
      if (present(append)) app = append
      if (app) then  ! restart: frames appended (files truncated at the restart time by the interface)
         open(newunit=u, file=fname, access='stream', form='unformatted', status='old', position='append', &
              action='readwrite')
         if (m%ncoh > 0 .and. btest(m%ctrl%outmask, OUT_CSDMG)) then
            open(newunit=ucoh, file=fname(1:index(fname, 'results.bin', back=.true.) - 1)//'cohesive.bin', &
                 access='stream', form='unformatted', status='old', position='append', action='readwrite')
            coh_open = .true.
         end if
         return
      end if
      open(newunit=u, file=fname, access='stream', form='unformatted', status='replace', action='write')
      write(u) MAGIC_OUT, 1_ip, int(m%nnode, ip), int(m%nelem, ip), int(m%nblock, ip)
      do ib = 1, m%nblock
         write(u) m%blocks(ib)%etype, int(m%blocks(ib)%nel, ip)
      end do
      write(u) int(nsdv_out(m), ip)  ! number of VUMAT state variables in the output
      write(u) int(m%ctrl%outmask, ip)  ! fields written in each frame
      if (m%ncoh > 0 .and. btest(m%ctrl%outmask, OUT_CSDMG)) then  ! damage of the cohesive interfaces (slave nodes)
         open(newunit=ucoh, file=fname(1:index(fname, 'results.bin', back=.true.) - 1)//'cohesive.bin', &
              access='stream', form='unformatted', status='replace', action='write')
         coh_open = .true.
         write(ucoh) 'COBRACZ2', int(m%ncoh, ip)  ! per interface: slaves, master triangles, weights
         do ib = 1, m%ncoh
            write(ucoh) int(m%cohs(ib)%ns, ip)
            write(ucoh) m%cohs(ib)%slave - 1_ip
            write(ucoh) m%cohs(ib)%mn - 1_ip
            write(ucoh) m%cohs(ib)%w
         end do
      end if
   end subroutine open_results

   !> Output fields of the job and of all the sets with their own history (bits OUT_*): fields that must be computed.
   integer function out_mask_any(m) result(mk)
      type(model_t), intent(in) :: m
      integer :: i
      mk = m%ctrl%outmask
      do i = 1, m%nhs
         mk = ior(mk, m%hsets(i)%mask)
      end do
   end function out_mask_any

   !> Largest NSTATEV of the VUMAT blocks (0 if none).
   integer function nsdv_out(m) result(ns)
      type(model_t), intent(in) :: m
      integer :: ib
      ns = 0
      do ib = 1, m%nblock
         if (allocated(m%blocks(ib)%sdv)) ns = max(ns, m%mats(m%blocks(ib)%matid)%usr%nstatev)
      end do
   end function nsdv_out

   !> Write a frame: displacements, velocities (nodes), stresses, PEEQ, temperature (elements, in the original order).
   !> Single precision to limit the size.
   subroutine write_frame(u, m, t)
      integer, intent(in) :: u
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: t
      real(sp), allocatable :: w1(:), we(:), sv(:, :)
      integer :: ib, e, ns, nk, mk, b, bb, c
      mk = m%ctrl%outmask
      ns = nsdv_out(m)
      call update_lipd(m)
      write(u) 1_ip, t
      write(u) real(m%u, sp)
      allocate(w1(m%nnode))
      do b = OUT_V1, OUT_CF1 + 2  ! chosen nodal components: V, A, CF
         if (.not. btest(mk, b)) cycle
         c = mod(b - OUT_V1, 3) + 1
         w1 = 0
         select case ((b - OUT_V1)/3)
         case (0); w1 = real(m%v(c, :), sp)
         case (1); if (allocated(m%a)) w1 = real(m%a(c, :), sp)
         case (2); if (allocated(m%fcon)) w1 = real(m%fcon(c, :), sp)
         end select
         write(u) w1
      end do
      deallocate(w1)
      allocate(we(m%nelem))
      do bb = OUT_S11, OUT_EEFF + 3  ! chosen scalar element fields (+ rates)
         b = bb
         if (bb > OUT_EEFF) b = OUT_EPDOT + bb - OUT_EEFF - 1
         if (.not. btest(mk, b)) cycle
         do ib = 1, m%nblock
            associate (blk => m%blocks(ib))
               do e = 1, blk%nel
                  we(blk%eoffset + blk%orig(e)) = elem_channel(blk, e, b)
               end do
            end associate
         end do
         write(u) we
      end do
      deallocate(we)
      if (ns > 0 .and. btest(mk, OUT_SDV)) then
         allocate(sv(ns, m%nelem))
         sv = ieee_value(1.0_sp, ieee_quiet_nan)  ! elements without VUMAT: undefined SDVs
         do ib = 1, m%nblock
            associate (blk => m%blocks(ib))
               if (allocated(blk%sdv)) then
                  nk = min(size(blk%sdv, 1), m%mats(blk%matid)%usr%nstatev, ns)
                  do e = 1, blk%nel
                     sv(1:nk, blk%eoffset + blk%orig(e)) = real(blk%sdv(1:nk, e), sp)
                  end do
               end if
            end associate
         end do
         write(u) sv
         deallocate(sv)
      end if
      flush(u)
      if (coh_open) then
         write(ucoh) t
         do ib = 1, m%ncoh
            write(ucoh) real(m%cohs(ib)%D, sp)
         end do
         flush(ucoh)
      end if
   end subroutine write_frame

   !> Close the results file (and cohesive.bin).
   subroutine close_results(u)
      integer, intent(in) :: u
      write(u) 0_ip
      close(u)
      if (coh_open) close(ucoh)
      coh_open = .false.
   end subroutine close_results

   !> sethist.bin: definition of the sets (nodes, elements) then records (set, time, fields of the output mask
   !> restricted to the set). The positions (block, element) are resolved here (after colouring).
   subroutine open_sethist(fname, m, append)
      character(len=*), intent(in) :: fname
      type(model_t), intent(inout) :: m
      logical, intent(in), optional :: append
      integer :: i, k, ib, o
      logical :: app
      real(dp), allocatable :: tn(:)
      app = .false.
      if (present(append)) app = append
      if (m%nhs == 0) return
      allocate(tn(m%nhs))
      tn = m%hsets(:)%tnext
      do i = 1, m%nhs
         associate (hs => m%hsets(i))
            do k = 1, hs%ne
               do ib = 1, m%nblock
                  o = hs%eg(k) - m%blocks(ib)%eoffset
                  if (o >= 1 .and. o <= m%blocks(ib)%nel) then
                     hs%eb(k) = ib; hs%ep(k) = o; exit  ! original index (variable positions)
                  end if
               end do
            end do
            hs%tnext = 0
         end associate
      end do
      if (app) then  ! restart: due times read again, records appended
         m%hsets(:)%tnext = tn
         open(newunit=uhs, file=fname, access='stream', form='unformatted', status='old', position='append', &
              action='readwrite')
         hs_open = .true.
         return
      end if
      open(newunit=uhs, file=fname, access='stream', form='unformatted', status='replace', action='write')
      write(uhs) 'COBRASH3', int(m%nhs, ip), int(m%ctrl%outmask, ip), int(nsdv_out(m), ip)
      do i = 1, m%nhs  ! (COBRASH3: output fields of each set)
         write(uhs) m%hsets(i)%dt, int(m%hsets(i)%nn, ip), int(m%hsets(i)%ne, ip), int(m%hsets(i)%mask, ip)
         write(uhs) int(m%hsets(i)%nodes - 1, ip)
         write(uhs) int(m%hsets(i)%eg - 1, ip)
      end do
      hs_open = .true.
   end subroutine open_sethist

   !> At least one set to write at time t (contact forces to compute at this step)?
   logical function sethist_due(m, t)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: t
      integer :: i
      sethist_due = .false.
      do i = 1, m%nhs
         if (t >= m%hsets(i)%tnext*(1.0_dp - 1.0e-9_dp)) sethist_due = .true.
      end do
   end function sethist_due

   !> Write the sets that are due (force: all of them, e.g. at the last time).
   subroutine write_sethist(m, t, force)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: t
      logical, intent(in) :: force
      real(sp), allocatable :: w(:, :)
      integer :: i, k, ns, nk, mk, b, bb, c
      if (.not. hs_open) return
      ns = nsdv_out(m)
      do i = 1, m%nhs
         associate (hs => m%hsets(i))
            if (.not. force .and. t < hs%tnext*(1.0_dp - 1.0e-9_dp)) cycle
            mk = hs%mask  ! output fields chosen for the set
            call update_lipd(m)
            do while (hs%tnext <= t*(1.0_dp + 1.0e-9_dp))
               hs%tnext = hs%tnext + hs%dt
            end do
            write(uhs) int(i, ip), t
            write(uhs) real(m%u(:, hs%nodes), sp)
            do b = OUT_V1, OUT_CF1 + 2
               if (.not. btest(mk, b)) cycle
               c = mod(b - OUT_V1, 3) + 1
               allocate(w(1, hs%nn))
               w = 0
               select case ((b - OUT_V1)/3)
               case (0); w(1, :) = real(m%v(c, hs%nodes), sp)
               case (1); if (allocated(m%a)) w(1, :) = real(m%a(c, hs%nodes), sp)
               case (2); if (allocated(m%fcon)) w(1, :) = real(m%fcon(c, hs%nodes), sp)
               end select
               write(uhs) w
               deallocate(w)
            end do
            do bb = OUT_S11, OUT_EEFF + 3
               b = bb
               if (bb > OUT_EEFF) b = OUT_EPDOT + bb - OUT_EEFF - 1
               if (.not. btest(mk, b)) cycle
               allocate(w(1, hs%ne))
               do k = 1, hs%ne
                  w(1, k) = elem_channel(m%blocks(hs%eb(k)), m%blocks(hs%eb(k))%pos(hs%ep(k)), b)
               end do
               write(uhs) w
               deallocate(w)
            end do
            if (ns > 0 .and. btest(mk, OUT_SDV)) then
               allocate(w(ns, hs%ne))
               w = ieee_value(1.0_sp, ieee_quiet_nan)
               do k = 1, hs%ne
                  associate (blk => m%blocks(hs%eb(k)))
                     if (allocated(blk%sdv)) then
                        nk = min(size(blk%sdv, 1), m%mats(blk%matid)%usr%nstatev, ns)
                        w(1:nk, k) = real(blk%sdv(1:nk, blk%pos(hs%ep(k))), sp)
                     end if
                  end associate
               end do
               write(uhs) w
               deallocate(w)
            end if
         end associate
      end do
      flush(uhs)
   end subroutine write_sethist

   !> Close sethist.bin.
   subroutine close_sethist()
      if (hs_open) then
         write(uhs) 0_ip
         close(uhs)
      end if
      hs_open = .false.
   end subroutine close_sethist

   !> Output stress of an element: real stress (degraded for the phase-field).
   function out_stress(blk, e) result(s)
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e
      real(dp) :: s(6)
      s = blk%stress(:, e)
      if (blk%pf_on) then
         if (blk%pf_udeg) then
            s = blk%pf_sd(:, e)  ! last stress degraded by vudegrade
         else
            s = pf_degrade(s, pf_gb(blk, blk%pf_de(e), e), blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
         end if
      end if
   end function out_stress

   !> Value of an output field (bit OUT_S11 .. OUT_EEFF) for the element e (see elem_channel).
   !> Nodal damage of the cohesive lips: max over the pairs of the node of dm / dc (0: closed, 1: open beyond the
   !> critical opening), nodes without a pair: 0.
   subroutine update_lipd(m)
      type(model_t), intent(in) :: m
      integer :: j
      real(sp) :: dj
      if (.not. m%pf_skip) return
      if (allocated(lipd)) then
         if (size(lipd) /= m%nnode) deallocate(lipd)
      end if
      if (.not. allocated(lipd)) allocate(lipd(m%nnode))
      lipd = 0
      do j = 1, m%rm_nlc
         dj = real(min(m%rm_ldm(j)/max(m%rm_ldc(j), tiny(1.0_dp)), 1.0_dp), sp)
         lipd(m%rm_lc(1, j)) = max(lipd(m%rm_lc(1, j)), dj)
         lipd(m%rm_lc(2, j)) = max(lipd(m%rm_lc(2, j)), dj)
      end do
   end subroutine update_lipd

   !> Value of the output channel b (stress component, invariant, scalar field, rate, density) of the element e.
   real(sp) function elem_channel(blk, e, b) result(v)
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e, b
      real(dp) :: s(6), q, p, eta, mu, thb
      if (b >= OUT_S11 .and. b <= OUT_S11 + 5) then
         s = out_stress(blk, e)
         v = real(s(b - OUT_S11 + 1), sp)
      else if (b >= OUT_MISES .and. b <= OUT_LODET) then
         s = out_stress(blk, e)
         call stress_invariants(s, q, p, eta, mu, thb)
         select case (b)
         case (OUT_MISES); v = real(q, sp)
         case (OUT_PRESS); v = real(p, sp)
         case (OUT_TRIAX); v = real(eta, sp)
         case (OUT_LODE);  v = real(mu, sp)
         case default;     v = real(thb, sp)
         end select
      else if (b == OUT_EPDOT) then
         v = real(blk%statev(SV_EPDOT, e), sp)
      else if (b == OUT_EEDOT) then
         v = real(blk%statev(SV_EEDOT, e), sp)
      else if (b == OUT_DENS) then
         v = real(blk%statev(SV_RHO, e), sp)
      else
         call elem_scalar(blk, e, b - OUT_PEEQ + 1, v)
      end if
   end function elem_channel

   !> Stress invariants: Mises q, pressure p = -tr/3, triaxiality eta = sigma_m / q, Lode parameter mu = (2 s2 - s1 -
   !> s3)/(s1 - s3) (s1 >= s2 >= s3: -1 tension, 0 shear, +1 compression), normalised Lode angle thb = 1 - 6 theta / pi,
   !> cos(3 theta) = 27 J3 / (2 q^3) (Bai-Wierzbicki: +1 tension, 0 shear, -1 compression). eta, mu, thb: NaN if q ~ 0.
   pure subroutine stress_invariants(s, q, p, eta, mu, thb)
      real(dp), intent(in)  :: s(6)
      real(dp), intent(out) :: q, p, eta, mu, thb
      real(dp), parameter :: PIV = 3.141592653589793_dp
      real(dp) :: sm, d1, d2, d3, j2, j3, xi, th, c1, c2, c3
      sm = (s(1) + s(2) + s(3))/3.0_dp
      p = -sm
      d1 = s(1) - sm; d2 = s(2) - sm; d3 = s(3) - sm
      j2 = 0.5_dp*(d1*d1 + d2*d2 + d3*d3) + s(4)**2 + s(5)**2 + s(6)**2
      q = sqrt(3.0_dp*max(j2, 0.0_dp))
      if (.not. (q > 1.0e-9_dp*max(abs(sm), 1.0_dp))) then
         eta = ieee_value(1.0_dp, ieee_quiet_nan); mu = eta; thb = eta
         return
      end if
      j3 = d1*d2*d3 + 2.0_dp*s(4)*s(5)*s(6) - d1*s(5)**2 - d2*s(6)**2 - d3*s(4)**2
      xi = min(max(13.5_dp*j3/q**3, -1.0_dp), 1.0_dp)
      th = acos(xi)/3.0_dp
      thb = 1.0_dp - 6.0_dp*th/PIV
      c1 = cos(th); c2 = cos(th - 2.0_dp*PIV/3.0_dp); c3 = cos(th + 2.0_dp*PIV/3.0_dp)
      mu = (2.0_dp*c2 - c1 - c3)/(c1 - c3)
      eta = sm/q
   end subroutine stress_invariants

   !> Scalar element fields: 1 PEEQ, 2 temperature, 3 status, 4 damage, 5 effective strain.
   subroutine elem_scalar(blk, e, kk, v)
      type(block_t), intent(in) :: blk
      integer, intent(in) :: e, kk
      real(sp), intent(out) :: v
      select case (kk)
      case (1); v = real(blk%statev(1, e), sp)
      case (2); v = real(blk%statev(2, e), sp)
      case (3); v = real(blk%active(e), sp)
      case (4)
         if (blk%pf_on .and. blk%rm_crit == 1 .and. allocated(lipd)) then  ! cohesive lips
            v = maxval(lipd(blk%conn(1:blk%nnpe, e)))
         else if (blk%pf_on) then
            v = real(blk%pf_de(e), sp)
         else if (blk%statev(SV_DINI, e) > 0.5_dp) then  ! evolution law initiated: evolution damage D
            v = real(blk%statev(SV_DEVO, e), sp)
         else
            v = real(blk%statev(3, e), sp)
         end if
      case default; v = real(blk%statev(SV_EEFF, e), sp)
      end select
   end subroutine elem_scalar

end module cobra_io

!> Data structures of the model: nodes, homogeneous element blocks, materials, boundary conditions, control parameters.
!>
!> "Structure of arrays" organisation: each field is a contiguous array, the elements of a block are reordered by colour
!> so that the assembly of the nodal forces is parallel without write conflict.
module cobra_model
   use cobra_kinds
   use cobra_material
   use cobra_contact
   use cobra_cohesive
   use cobra_loads
   implicit none
   private
   public :: control_t, block_t, model_t, pcont_t, hset_t, rigid_t, color_block
   public :: HG_NONE, HG_VISCOUS, HG_STIFFNESS, HG_COMBINED, HG_ENHANCED
   public :: OUT_U, OUT_V1, OUT_A1, OUT_CF1, OUT_S11, OUT_MISES, OUT_PRESS, OUT_TRIAX, OUT_LODE, OUT_LODET, &
             OUT_PEEQ, OUT_TEMP, OUT_STATUS, OUT_DMG, OUT_EEFF, OUT_SDV, OUT_CSDMG, OUT_ALL, OUT_EPDOT, OUT_EEDOT, OUT_DENS

   !> Hourglass control (C3D8R), Flanagan-Belytschko modes:
   !>   viscous  : f = qv rho c V^(2/3)/4 q_dot           (dissipative, suited to short impacts)
   !>   stiffness: f_dot = qs (lambda+2mu) (b.b)/(3V) q_dot (elastic, forces accumulated and rotated with the material;
   !>              limits the spurious modes over long durations / low velocities)
   !>   combined : sum of both
   !>   enhanced : assumed strain (LS-DYNA type 6): stiffness of the modes computed in the frame of the element from E,
   !>   nu
   !>              to reproduce exactly the bending of a rectangular element (without shear locking)
   !> Output fields (bits of the mask, one per component): U and STATUS always written.
   !>   1-3 V1..V3, 4-6 A1..A3, 7-9 CF1..CF3, 10-15 S11 S22 S33 S12 S23 S31, 16 Mises, 17 pressure,
   !>   18 triaxiality, 19 Lode parameter, 20 normalised Lode angle, 21 PEEQ, 22 TEMP, 23 STATUS,
   !>   24 DAMAGE, 25 EEFF, 26 SDV (all), 27 CSDMG
   integer, parameter :: OUT_U = 0, OUT_V1 = 1, OUT_A1 = 4, OUT_CF1 = 7, OUT_S11 = 10, OUT_MISES = 16, &
                         OUT_PRESS = 17, OUT_TRIAX = 18, OUT_LODE = 19, OUT_LODET = 20, OUT_PEEQ = 21, &
                         OUT_TEMP = 22, OUT_STATUS = 23, OUT_DMG = 24, OUT_EEFF = 25, OUT_SDV = 26, OUT_CSDMG = 27, &
                         OUT_EPDOT = 28, OUT_EEDOT = 29, &  !< strain rates (written before the SDVs)
                         OUT_DENS = 30  !< density
   integer, parameter :: OUT_ALL = 2147483647
   integer, parameter :: HG_NONE = 0, HG_VISCOUS = 1, HG_STIFFNESS = 2, HG_COMBINED = 3, HG_ENHANCED = 4

   !> Control parameters of the computation (end time, time step factor, outputs, hourglass, bulk viscosity).
   type :: control_t
      real(dp) :: t_end        = 0  !< end time
      real(dp) :: dt_scale     = 0.9_dp  !< safety factor on the critical time step
      real(dp) :: out_interval = 0  !< interval between two field outputs
      real(dp) :: qhg          = 0.1_dp  !< viscous hourglass coefficient (C3D8R)
      real(dp) :: bv1          = 0.06_dp  !< linear bulk viscosity
      real(dp) :: bv2          = 1.2_dp  !< quadratic bulk viscosity
      real(dp) :: dt_max       = huge(1.0_dp)
      integer  :: hg_type      = HG_VISCOUS
      real(dp) :: qhs          = 0.05_dp  !< stiffness hourglass coefficient
      integer  :: outmask      = OUT_ALL  !< output fields (bits OUT_*)
      logical  :: coh_comb     = .false.  !< cohesive spring step combined with the element step (1/dt^2 summed)
   end type control_t

   !> Homogeneous block of elements (one type, one material) with all its per-element arrays and options.
   type :: block_t
      integer(ip) :: etype = 0
      integer     :: nnpe = 0, nel = 0, matid = 0
      !> 2D blocks: formulation (1 plane strain, 2 plane stress, 3 axisymmetric), out-of-plane thickness (m, planar),
      !> current thickness ratio of each element (plane stress)
      integer     :: pmode = 0
      real(dp)    :: thick = 1
      real(dp), allocatable :: thr(:)
      integer     :: eoffset = 0  !< offset in the global output numbering
      integer(ip), allocatable :: conn(:, :)  !< (nnpe, nel), 1-based, reordered by colour
      integer(ip), allocatable :: orig(:)  !< original index (in the block) of each element
      integer     :: ncolor = 0
      integer, allocatable :: cptr(:)  !< elements of colour c: cptr(c) .. cptr(c+1)-1
      real(dp), allocatable :: stress(:, :)  !< (6, nel) Cauchy, rotated frame
      real(dp), allocatable :: statev(:, :)  !< (NSV, nel)
      real(dp), allocatable :: vol0(:)  !< initial volume
      integer,  allocatable :: active(:)  !< 1 = active element, 0 = eroded (reordered order)
      integer,  allocatable :: act_o(:)  !< active state at the last update of the orphan nodes
      integer  :: nact = -1  !< number of active elements at the last count
      integer  :: id = 0  !< number of the block (messages)
      character(len=96) :: name = ''  !< part / material of the block (blocks.txt, messages)
      logical  :: wsdv = .false., wnan = .false.  !< messages on non-finite SDVs / stresses already issued
      ! geometric erosion (independent of the law; 0 = criterion off)
      real(dp) :: ero_dtr = 0  !< critical time step < ero_dtr x initial critical time step of the element
      real(dp) :: ero_jmin = 0, ero_jmax = 0  !< V/V0 outside [jmin, jmax]
      real(dp) :: ero_smax = 0  !< equivalent (Mises) stress or |pressure| > smax (Pa)
      real(dp), allocatable :: edt0(:)  !< initial critical time step of each element
      real(sp), allocatable :: lec(:, :)  !< (4, nel) current then initial le, c (diagnostic of the critical time step)
      real(dp), allocatable :: jr(:)  !< V/V0 at the last step (diagnostic)
      real(dp) :: eint_b = 0, ehg_b = 0  !< accumulated internal / hourglass energies of the block
      real(sp), allocatable :: dt_jc0(:)  !< (nel) initial minimum corner Jacobian (shape erosion)
      real(dp) :: ero_jc = 0  !< minimum normalised corner Jacobian (shape of the hexahedron)
      integer  :: nego(4) = 0  !< elements eroded per criterion (step, volume, stress, shape)
      logical  :: wego(4) = .false.
      real(dp), allocatable :: edt(:)  !< critical time step of each element at the last step (diagnostic)
      integer,  allocatable :: pos(:)  !< reordered position of an element of given original index
      real(dp), allocatable :: temp0(:)  !< initial temperature per element (original order, optional)
      real(dp), allocatable :: axes0(:, :)  !< (9, nel) initial material axes [a1, a2, a3] (original order)
      logical  :: skew = .false.  !< non-orthonormal axes (conjugate stresses, more expensive)
      real(dp), allocatable :: uax(:, :)  !< (9, nel) material axes of a VUMAT (local orientation)
      integer  :: hg_type = HG_VISCOUS  !< hourglass control of the block
      real(dp) :: qhv = 0.1_dp, qhs = 0.05_dp  !< viscous / stiffness coefficients
      real(dp), allocatable :: hgf(:, :)  !< (12, nel) accumulated hourglass forces (stiffness)
      logical  :: hg_tan = .false.  !< hourglass stiffness proportional to the tangent stiffness
      real(dp) :: hg_rmin = 0.05_dp  !< minimum ratio G_t / G
      real(sp), allocatable :: hgr(:)  !< (nel) current ratio G_t / G (smoothed)
      real(sp), allocatable :: hgr6(:, :)  !< (6, nel) tangent ratios per component (material axes)
      logical  :: dc = .false.  !< distortion control
      real(dp) :: dcr = 0.1_dp  !< limit ratio (volume, corner Jacobians)
      logical  :: del_all = .false.  !< C3D8: failed points carry no stress, element deleted when all have failed
      logical  :: hg_part = .false.  !< C3D8 (del_all): viscous hourglass control of the partly failed elements
      !> NODE SPLITTING instead of erosion (C3D8, fully integrated quadrilaterals): the failure of a point duplicates
      !> the node nearest to it (crack along the element faces, plane normal to its max principal stress); point
      !> flags sp_gp (0: intact, 1: consumed, 2: failed, split pending); reserve nodes sp_n0..sp_n1, next free sp_next
      logical  :: split = .false.
      logical  :: sp_pend = .false.
      integer  :: sp_n0 = 0, sp_n1 = -1, sp_next = 0, sp_nsplit = 0
      real(dp) :: sp_gf = 0  !< node splitting: energy Gf (J/m2) of the cohesive release of the lips (0: free at once)
      integer, allocatable :: sp_gp(:)
      real(sp), allocatable :: hgd(:, :)  !< (12, nel) accumulated forces of the distortion control
      real(sp), allocatable :: kdo(:)  !< (nel) distortion stiffness of the previous step
      real(sp), allocatable :: hgo(:)  !< (nel) hourglass stiffness ratio of the previous step
      ! VUMAT material
      real(dp), allocatable :: sdv(:, :)  !< (NSTATEV, nel) state variables of the VUMAT
      real(dp), allocatable :: uen(:, :)  !< (2, nel) specific internal / inelastic energies
      real(dp), allocatable :: fold(:, :)  !< (9, nel) deformation gradient of the previous step
      real(dp), allocatable :: uold(:, :)  !< (6, nel) stretch U of fold (global frame), reused
      real(dp), allocatable :: mwv(:)  !< (nel) effective wave modulus of the VUMAT (critical time step)
      ! SPH particles (etype = ETYPE_SPH)
      real(dp), allocatable :: sph_v0in(:), sph_h0in(:)  !< initial volume, smoothing length (original order)
      real(dp), allocatable :: sph_h(:), sph_j(:)  !< current smoothing length, V/V0
      real(dp), allocatable :: sph_f(:, :), sph_l(:, :)  !< (9, nel) deformation gradient, velocity gradient
      integer,  allocatable :: sph_fail(:)  !< 1: failed particle (stress-free)
      integer,  allocatable :: sph_np(:), sph_nl(:)  !< neighbours (CSR)
      real(dp), allocatable :: sph_xr(:, :), sph_hr(:)  !< positions, h at the last construction of the neighbours
      real(dp), allocatable :: sph_gw(:, :)  !< (3, neighbours) kernel gradients of the step
      real(dp) :: sph_skin = 0.1_dp  !< margin of the Verlet lists (adapted)
      integer  :: sph_age = 0  !< steps since the last construction
      integer  :: sph_nbuild = 0  !< number of constructions of the neighbour lists
      real(dp) :: sph_alpha = 1.0_dp, sph_beta = 2.0_dp  !< Monaghan artificial viscosity
      integer  :: sph_link = 0  !< finite element block whose eroded elements
                                                           !< become these particles (0: ordinary SPH block)
      integer  :: sph_to = 0  !< (FE block) SPH block receiving its eroded elements
      integer,  allocatable :: was_on(:)  !< (FE block) active state at the last count
      integer  :: sph_nspawn = 0  !< (SPH block) particles created by erosion
      integer  :: sph_nlive = -1  !< (reserve) living particles, stored first
      !> residual behaviour of the failed particles: 0 stress-free, 1 pressure only (compaction), 2 granular (pressure +
      !> limited shear q <= B sigma_HEL (p / P_HEL)^M, capped)
      integer  :: sph_fmode = 0
      real(dp) :: sph_fpar(7) = 0  !< K, G, B, M, sigma_HEL, P_HEL, q_max (SI)
      real(dp), allocatable :: sph_jref(:)  !< (nel) reference volume of the compaction
      real(sp), allocatable :: ero_st(:, :)  !< (FE block, 7, nel) stress at failure, flag
                                                           !< of the block (only those computed); -1: all
      integer  :: sph_npl = 0  !< symmetry (mirror) planes: at most one per axis
      integer  :: sph_pside(3) = 0  !< side of the material (+1 / -1), 0: no plane
      real(dp) :: sph_pval(3) = 0  !< position of the plane normal to each axis
      integer,  allocatable :: sph_gsrc(:), sph_gmask(:)  !< ghosts: source particle, mirror axes (bits)
      ! phase-field damage (nodal field d solved implicitly, non-local)
      logical  :: pf_on = .false.
      integer  :: pf_model = 2  !< 1: AT1, 2: AT2, 3: PF-CZM (Wu)
      integer  :: pf_split = 1  !< 0: total energy, 1: Amor (vol./dev.), 2: spectral,
                                                           !< 3: star-convex
      real(dp) :: pf_gst = 0  !< star-convex: parameter gamma* (0: Amor)
      logical  :: pf_var = .false.  !< variational solve (current energy, d_n <= d <= 1)
                                                           !< instead of the history variable H = max psi+
      real(dp) :: pf_bk = 0, pf_gm = 0, pf_e0 = 0  !< moduli K, G, E of the split and of the driving force
      ! PF-CZM (Wu 2017): g(d) = (1-d)^p / ((1-d)^p + a1 d (1 + a2 d + a2 a3 d^2)), alpha = 2d - d^2, a1 = 4 E0 Gf / (pi
      ! l ft^2), threshold H0 = ft^2 / (2 E0); Rankine driving force <s1>^2 / (2 E0)
      real(dp) :: pf_ft = 0  !< tensile strength (Pa)
      real(dp), allocatable :: pf_fte(:)  !< (PF-CZM, Weibull) strength of each element (Pa)
      integer  :: pf_soft = 1  !< softening: 1 linear, 2 exponential, 3 Cornelissen
      logical  :: pf_rank = .true.  !< Rankine driving force (otherwise energy of the split)
      real(dp) :: pf_a1 = 0, pf_a2 = 0, pf_a3 = 0, pf_p = 2
      real(dp) :: pf_gc = 0, pf_l = 0  !< toughness Gc (J/m^2), internal length l (m)
      real(dp) :: pf_k = 1.0e-6_dp  !< residual stiffness g(1) = k
      real(dp) :: pf_dero = 0  !< erosion of the element for d >= pf_dero (0: no)
      integer  :: pf_drv = 0  !< > 0: driving energy = SDV number pf_drv of the VUMAT
      logical  :: pf_udeg = .false.  !< degradation by the vudegrade subroutine
      real(dp), allocatable :: pf_dp(:)  !< (vudegrade) d applied at the previous step
      real(dp), allocatable :: pf_sd(:, :)  !< (vudegrade) last degraded stress (outputs)
      real(dp), allocatable :: pf_h(:)  !< history of the driving energy psi+ (J/m^3)
      real(dp), allocatable :: pf_de(:)  !< damage of the element (nodal mean)
      real(dp), allocatable :: pf_gp(:)  !< degradation g applied at the previous step
      integer, allocatable :: pf_was(:)  !< active state at the last update
      logical  :: pf_chg = .true.  !< history H modified since the last solve
      integer,  allocatable :: pf_lk(:)  !< (remeshing, restored stiffness) 1: locked element
                                                           !< (d = 0, frozen history) near the inserted crack
      ! fracture by local remeshing (phase-field): crack inserted along the ridge of d, crossed elements re-cut into
      ! tetrahedra (reserve block of the part), nodes duplicated on the lips
      integer  :: rm_to = 0  !< reserve block of the part (0: no remeshing)
      logical  :: rm_child = .false.  !< reserve block (tetrahedra created during the computation)
      real(dp) :: rm_dc = 0.95_dp  !< cut threshold on d (element)
      logical  :: rm_rest = .false.  !< stiffness restored around the crack (otherwise d kept)
      real(dp) :: rm_rr = 2.0_dp  !< stiffness restored up to rm_rr x l from the crack
      integer  :: rm_crit = 0  !< insertion: 0 = ridge of d, 1 = principal stress
                                                           !< non-local >= ft (cohesive lips, PF not resolved)
      logical  :: rm_lip = .true.  !< contact between the lips
      real(dp) :: rm_dtr = 0.3_dp  !< minimum critical time step of the created elements (x initial step)
      integer  :: rm_n0 = 0, rm_n1 = -1, rm_nnext = 0  !< (reserve) range of the reserve nodes, next free one
      integer  :: rm_cap = 0  !< (reserve) slots per colour
      integer,  allocatable :: rm_fill(:)  !< (reserve) slots used per colour
      integer,  allocatable :: rm_gone(:)  !< 1: replaced element (or free slot of the reserve)
      integer,  allocatable :: rm_cc(:)  !< (reserve) 1: child of a cut element (already cracked)
      real(sp), allocatable :: rm_dl(:)  !< maximum d at the last examination (not cut)
      real(dp), allocatable :: rm_ms(:)  !< (reserve) mass factor (minimum critical time step)
      integer  :: rm_nev = 0, rm_ncut = 0, rm_nsplit = 0  !< events, cut elements, duplicated nodes
      logical  :: rm_full = .false.  !< reserve exhausted (message issued)
      real(dp) :: rm_sig(3) = -1  !< candidates of the last search without cut
      real(dp) :: rm_madd = 0  !< added mass (kg)
      logical  :: rigid = .false.  !< block of a rigid body (no internal forces)
      real(dp) :: rigid_dt = -1  !< elastic critical time step of the block (computed once)
      !> Fully integrated hexahedra (C3D8): material state of the NGP8 integration points, held in a companion
      !> "point block" (one column per point, point g of element e at index NGP8*(e-1)+g: stress, statev, active,
      !> orig and, for a VUMAT, sdv, uen, fold, uold, uax). The per-element arrays of this block hold the
      !> volume-weighted average of the points (outputs, erosion criteria, phase field, SPH conversion, remeshing).
      type(block_t), pointer :: gp => null()
   end type block_t

   !> Rigid body (part): solid motion (translation of the centre of mass, rotation) obtained by projection of the
   !> momentum and of the angular momentum of the nodes at each step.
   type :: rigid_t
      integer, allocatable  :: nodes(:)
      integer  :: nb = 0
      integer, allocatable  :: blocks(:)
      logical  :: fix(3) = .false.  !< prescribed translations (BCs on its nodes)
      real(dp) :: fixv(3) = 0
      integer :: fixbc(3) = 0  !< boundary condition giving fixv (amplitude: updated at each step)
      logical  :: lockrot = .false.  !< blocked rotation (BCs on its nodes)
      logical  :: lockr(3) = .false.  !< rotations blocked about x, y, z
      logical  :: coupling = .false.  !< rigid coupling of a set of nodes (BC)
      real(dp) :: mass = 0, c(3) = 0, vc(3) = 0, w(3) = 0
      real(dp) :: L(3) = 0  !< angular momentum (about the centre of mass)
      logical  :: init = .false.  !< rigid state initialised
      real(dp), allocatable :: xold(:, :)  !< positions at the start of the step
      real(dp), allocatable :: vlast(:, :)  !< nodal velocities imposed at the last projection
   end type rigid_t

   !> Particle-particle contact between SPH blocks of two parts (or different blocks of one part): spheres of radius (V0
   !> J)^(1/3) / 2, normal penalty (kfac m_eff / dt^2, damping xi), regularised Coulomb friction. List of candidate
   !> pairs (skin margin), rebuilt from the relative displacement of both sides or when particles appear (erosion ->
   !> SPH).
   type :: pcont_t
      integer, allocatable :: ba(:), bb(:)  !< SPH blocks of both sides
      real(dp) :: kfac = 0.5_dp, xi = 0.1_dp, mu = 0.0_dp
      logical  :: self = .false.  !< same part: pairs between different blocks
      integer  :: np = 0  !< candidate pairs
      integer, allocatable :: pi(:), pj(:)  !< particle nodes of the pairs
      real(dp), allocatable :: fp(:, :)  !< (3, np) force of the pair on pi (current step)
      integer, allocatable :: na(:), nb(:)  !< active particles of each side (construction)
      real(dp), allocatable :: xa(:, :), xb(:, :), ra(:), rb(:)  !< positions, radii at the construction
      real(dp) :: margin = 0, skin = 0
      integer  :: nact = -1  !< number of active particles at the construction
      integer  :: nbuild = 0
   end type pcont_t

   !> History output of a set (own frequency, finer than the frames): nodes and elements (with their neighbours needed
   !> by the derived fields) written to sethist.bin.
   type :: hset_t
      real(dp) :: dt = 0, tnext = 0
      integer  :: nn = 0, ne = 0
      integer  :: mask = 0  !< output fields of the set (bits OUT_*; default: those of the job)
      integer, allocatable :: nodes(:), eg(:), eb(:), ep(:)  !< nodes; elements: global number, block, position
   end type hset_t

   !> Whole model: nodes, masses, velocities, blocks, materials, conditions, loads, interactions, phase-field and
   !> remeshing data.
   type :: model_t
      integer :: nnode = 0, nmat = 0, nblock = 0, nbc = 0, nelem = 0
      real(dp), allocatable :: x0(:, :)  !< (3, nnode) initial coordinates
      real(dp), allocatable :: u(:, :), v(:, :), a(:, :)
      !> nodal contact forces (N), computed only at the output steps (want_fc): penalty (forces) + kinematic contact
      !> (impulses / dt)
      real(dp), allocatable :: fcon(:, :)
      logical :: want_fc = .false.
      real(dp), allocatable :: fint(:, :), fext(:, :)
      real(dp), allocatable :: mass(:), inv_mass(:)
      real(dp), allocatable :: invm(:, :)  !< (3, nnode) 1/mass per dof, 0 if prescribed dof (contact)
      logical,  allocatable :: bcfix(:, :)  !< (3, nnode) dofs with prescribed velocity
      !> orphan nodes: nodes of elements that have all been eroded. They keep their mass (momentum conserved) but no
      !> longer belong to any surface (contact) and their cohesive springs are released.
      integer,  allocatable :: nae(:)  !< (nnode) number of active elements of the node
      logical,  allocatable :: inel(:)  !< (nnode) node of at least one element
      logical,  allocatable :: orphan(:)  !< (nnode) inel and nae = 0
      integer :: norphan = 0
      !> abnormal nodal speeds (diagnostic): reference speed (maximum initial or prescribed speed), threshold factor
      !> (COBRA_VFAC, 10 by default), nodes already reported
      real(dp) :: vref = 0, vfac = 10
      logical,  allocatable :: vrep(:)
      integer :: nvrep = 0
      type(material_t), allocatable :: mats(:)
      type(block_t),    allocatable :: blocks(:)
      integer(ip), allocatable :: bc_node(:), bc_dof(:)
      real(dp),    allocatable :: bc_val(:)  !< prescribed velocity (current value: bc_v0 x amplitude)
      real(dp),    allocatable :: bc_v0(:)   !< nominal prescribed velocity
      integer(ip), allocatable :: bc_amp(:)  !< amplitude of the condition (0: constant)
      logical :: bc_hasamp = .false.
      type(tie_t),     allocatable :: ties(:)
      type(contact_t), allocatable :: contacts(:)
      integer :: ntie = 0, ncont = 0
      type(pcont_t), allocatable :: pcs(:)  !< contacts between SPH particles
      integer :: npc = 0
      type(hset_t), allocatable :: hsets(:)  !< sets with their own history output
      integer :: nhs = 0
      type(rigid_t), allocatable :: rbs(:)  !< rigid bodies
      integer, allocatable :: irb(:)  !< rigid body of each node (0: none)
      real(dp), allocatable :: cinv(:)  !< 1/mass seen by the kinematic contact (rigid body: 1/M)
      integer :: nrb = 0
      ! phase-field: system (K + R(H)) d = F(H), Laplacian K assembled (CSR) on the nodes of the blocks concerned
      integer :: pf_nb = 0  !< phase-field blocks
      integer :: pf_n = 0  !< unknowns (nodes)
      real(dp), allocatable :: pf_d(:)  !< (nnode) nodal damage
      integer,  allocatable :: pf_dof(:), pf_node(:), pf_rp(:), pf_ci(:)
      real(sp), allocatable :: pf_kv(:)  !< values of the Laplacian (single precision: bandwidth)
      real(dp), allocatable :: pf_kd(:)  !< diagonal of the Laplacian
      real(dp) :: pf_tol = 1.0e-4_dp
      integer  :: pf_maxit = 2000, pf_every = 1
      logical  :: pf_pend = .false.  !< PF-CZM: Newton not converged (solve redone at the next step)
      integer(i8) :: pf_iter = 0, pf_nsolve = 0  !< statistics (conjugate gradient)
      logical,  allocatable :: pf_fix(:)  !< (pf_n) d imposed to zero (stiffness restored near an inserted crack)
      ! local remeshing (phase-field fracture)
      logical :: rm_on = .false.
      logical :: sp_on = .false.  !< node splitting blocks (failure mode instead of erosion)
      integer :: sp_ph = 0  !< reduced-step phase after a node splitting: 0 off, else 1 + steps since the last event
      real(dp) :: sp_vmax = 0  !< max speed of the watched nodes during the phase
      integer :: sp_nred = 0  !< steps run with the reduced step
      integer :: sp_nw = 0  !< nodes watched after a node splitting (reduced step until their release has settled)
      integer, allocatable :: sp_w(:)
      real(dp), allocatable :: sp_vw(:, :)  !< (3, :) their velocity at the previous step
      real(dp) :: dt_lip = huge(1.0_dp)  !< critical step of the cohesive lip springs
      real(dp) :: dt_nom = 0  !< nominal step (dt_scale x critical step, before the node-splitting reduction)
      integer :: rm_every = 5  !< search of the elements to cut every rm_every steps
      integer, allocatable :: rm_twin(:)  !< (nnode) 1: duplicated node (crack lip)
      integer, allocatable :: rm_crk(:)  !< (nnode) 1: node of a crack face (lip or front)
      logical, allocatable :: rm_forb(:)  !< (nnode) node that cannot be cut (Tie, cohesive interface)
      integer(i8), allocatable :: rm_cmask(:, :)  !< (2, nnode) colours of the reserve elements of the node
      logical,  allocatable :: rm_hph(:)  !< (nnode) stored level-set field (vertex of a cut element)
      real(dp), allocatable :: rm_dref(:)  !< (nnode) reference d of the healed material (< 0: node not healed)
      integer,  allocatable :: pf_hdof(:)  !< (nnode) d unknown of the healed material of a node on the boundary
                                                 !< healed / not healed (0: none); pf_node < 0: healed copy
      real(dp), allocatable :: pf_dh(:)  !< (nnode) d of the healed material at these nodes
      real(dp), allocatable :: rm_phi(:)  !< (nnode) level-set field phi at the cut
      real(sp), allocatable :: rm_nrm(:, :)  !< (3, nnode) band normal at the cut
      integer :: rm_ncf = 0  !< crack faces (one side), initial configuration
      integer, allocatable :: rm_cf(:, :)  !< (3, :) nodes of the crack faces
      logical :: pf_skip = .false.  !< all the phase-field blocks in stress insertion: d not resolved
      ! cohesive lips (stress insertion): pairs of duplicated nodes (node, copy), extrinsic traction-opening law with
      ! linear softening (ft, Gf), tributary area, initial normal
      integer :: rm_nlc = 0
      integer,  allocatable :: rm_lc(:, :)  !< (2, :) original node, copy
      real(dp), allocatable :: rm_la(:), rm_lft(:), rm_ldc(:), rm_ldm(:)  !< area, ft, critical opening, max
      real(dp), allocatable :: rm_lk(:)  !< initial (stable) stiffness per unit area
      integer :: rm_nlred = 0  !< pairs of reduced strength (critical opening not resolved)
      real(dp), allocatable :: rm_ln(:, :)  !< (3, :) normal (from the node side towards the copy)
      real(dp), allocatable :: rm_lt(:, :), rm_lo(:, :)  !< (3, :) traction and opening of the previous step
      integer :: rm_unit = -1  !< remesh.bin file
      real(dp) :: rm_dt0 = 0  !< initial critical time step (added mass of the created elements)
      real(dp) :: rm_ekin = 0  !< change of kinetic energy due to the remeshings
      real(dp), allocatable :: prad(:)  !< current radius of the active SPH particle nodes (0 otherwise)
      type(side_t), allocatable :: sides(:)  !< contact sides (shared between the pairs)
      integer :: nside = 0
      real(dp) :: dtn = 0  !< nominal stable time step (dt_scale x critical time step)
      real(dp), allocatable :: xref(:, :)  !< positions at the last full contact search
      integer  :: cfull = 0  !< number of full searches done
      logical  :: cfull_now = .true., cforce = .true.
      real(dp) :: cdelta = 0  !< search margin (m)
      integer  :: nsupd = 0  !< calls of the displacement tracking (contact)
      integer  :: nfull_srch = 0, nincr_srch = 0  !< statistics (log)
      integer  :: nfull_pair = 0  !< full searches of pairs (statistics)
      integer :: xstamp = 0  !< incremented at each new configuration x (contact cache)
      real(dp), allocatable :: xc(:, :)  !< (3, nnode) current configuration (work array)
      type(coh_t), allocatable :: cohs(:)  !< cohesive interfaces (delamination)
      integer :: ncoh = 0, ncoh_failed = 0
      real(dp) :: ecoh = 0, dt_coh = huge(1.0_dp)  !< work of the cohesive springs, associated critical time step
      real(dp) :: dt_coh0 = huge(1.0_dp)  !< critical step of the springs of constant stiffness
      real(dp), allocatable :: mass_aug(:)  !< augmented mass of the master nodes (Tie)
      integer,  allocatable :: tie_slave(:)  !< 1 if the node is a slave of a Tie constraint
      integer :: neroded = 0  !< total number of eroded elements
      ! external loads
      type(amplitude_t), allocatable :: amps(:)
      type(pload_t),     allocatable :: ploads(:)
      type(cload_t),     allocatable :: cloads(:)
      integer :: namp = 0, npl = 0, ncl = 0
      real(dp) :: wext = 0  !< work of the external forces
      type(control_t) :: ctrl
   end type model_t

contains

   !> Greedy colouring: two elements sharing a node never have the same colour. The elements are then reordered by
   !> colour.
   subroutine color_block(blk, nnode)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: nnode
      integer(i8), allocatable :: used(:, :)
      integer, allocatable :: col(:), cnt(:), pos(:)
      integer(ip), allocatable :: conn2(:, :)
      integer :: e, a, nd, c, w, b, ncol
      integer(i8) :: forb(2)

      allocate(used(2, nnode), source=0_i8)
      allocate(col(blk%nel))
      ncol = 0
      do e = 1, blk%nel
         forb = 0_i8
         do a = 1, blk%nnpe
            nd = blk%conn(a, e)
            forb = ior(forb, used(:, nd))
         end do
         c = 0
         do w = 1, 2
            if (forb(w) /= -1_i8) then
               do b = 0, 63
                  if (.not. btest(forb(w), b)) then
                     c = (w - 1)*64 + b + 1
                     exit
                  end if
               end do
               if (c > 0) exit
            end if
         end do
         if (c == 0) error stop 'Colouring: more than MAX_COLORS colours needed'
         col(e) = c
         ncol = max(ncol, c)
         w = (c - 1)/64 + 1; b = mod(c - 1, 64)
         do a = 1, blk%nnpe
            nd = blk%conn(a, e)
            used(w, nd) = ibset(used(w, nd), b)
         end do
      end do

      ! Counting sort
      allocate(cnt(ncol), source=0)
      do e = 1, blk%nel
         cnt(col(e)) = cnt(col(e)) + 1
      end do
      allocate(blk%cptr(ncol + 1))
      blk%cptr(1) = 1
      do c = 1, ncol
         blk%cptr(c + 1) = blk%cptr(c) + cnt(c)
      end do
      allocate(pos(ncol)); pos = blk%cptr(1:ncol)
      allocate(conn2(blk%nnpe, blk%nel), blk%orig(blk%nel))
      do e = 1, blk%nel
         c = col(e)
         conn2(:, pos(c)) = blk%conn(:, e)
         blk%orig(pos(c)) = e
         pos(c) = pos(c) + 1
      end do
      call move_alloc(conn2, blk%conn)
      blk%ncolor = ncol
      allocate(blk%pos(blk%nel), blk%active(blk%nel))
      do e = 1, blk%nel
         blk%pos(blk%orig(e)) = e
      end do
      blk%active = 1
   end subroutine color_block

end module cobra_model

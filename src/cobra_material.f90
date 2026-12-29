!> Constitutive law made of independent modules:
!>
!>   elasticity        (cobra_mat_elastic)  : isotropic, hyperelastic (neo-Hooke, Mooney-Rivlin...), orthotropic
!>   equation of state (cobra_mat_eos)      : pressure function of the density (polynomial, Mie-Grueneisen)
!>   hardening         (cobra_mat_plastic)  : H(eps_p, p, D) - Ludwik, Voce, G'Sell-Jonas, JH-2...
!>   rate              (cobra_mat_plastic)  : R(epsdot_p)    - Johnson-Cook, Cowper-Symonds, power law
!>   softening         (cobra_mat_thermal)  : Theta(T)
!>   heating           (cobra_mat_thermal)  : dT(sigma_y, dgam)
!>   failure           (this module)        : criterion -> erosion of the element
!>
!> sigma_y = H * R * Theta; generic J2 radial return (safeguarded Newton).
!>
!> State variables per integration point (NSV):
!>   1 = accumulated plastic strain, 2 = temperature, 3 = damage D,
!>   4..12 = material axes Q (columns, orthotropic materials; rotated with the material),
!>   13 = accumulated effective strain (erosion criterion eps_max, as MAT_ADD_EROSION/EFFEPS):
!>        eps_eff = sum sqrt(2/3 dev(deps):dev(deps)), whatever the elasticity model,
!>   14 = internal energy per unit initial volume (Mie-Grueneisen equation of state)
!>   15 = damage initiated (1: the failure criterion was reached; evolution law active),
!>   16 = energy absorbed since initiation W = sum sigma_eff : deps (J/m^3, positive increments),
!>   17 = evolution damage D (real stress = (1 - D) sigma_eff; erosion for D = 1)
!>   18 = equivalent plastic strain rate (d_eps_p / dt of the last step),
!>   19 = effective strain rate sqrt(2/3 dev(D):dev(D)) of the last step
!>   20 = plastic volumetric strain (Drucker-Prager dilatancy; elastic density of the EOS)
!>   21 = current density (DENS output)
!>
!> Damage evolution (category CAT_DAMAGE, optional): the failure criterion becomes an INITIATION criterion; D = f(W /
!> Wf), Wf such that the energy absorbed by the degraded stress from initiation to erosion equals G_v: int_0^Wf (1 - D)
!> dW = G_v.
!>   linear       D = x                                     (Wf = 2 G_v)
!>   exponential  D = (1 - exp(-a x)) / (1 - exp(-a))       (a > 0: fast then slow drop;
!>                                                            a < 0, "inverse": slow then fast)
!> The stored stress is the real (degraded) stress; the effective stress is recovered by division before the
!> constitutive law (scalar, objective degradation). Option: compressive pressure not degraded (only the deviator and
!> the hydrostatic tension are degraded).
!>
!> Convention (same as the 3D VUMATs):
!>   - Voigt order: 11, 22, 33, 12, 23, 31; TENSORIAL strain increments
!>   - stresses already expressed in the rotated frame; packets of n points
module cobra_material
   use cobra_kinds
   use cobra_mat_elastic
   use cobra_mat_eos
   use cobra_mat_plastic
   use cobra_mat_thermal
   implicit none
   private
   public :: SV_NET, mat_has_network
   public :: material_t, NSV, CAT_ELASTIC, CAT_HARDENING, CAT_RATE, CAT_SOFTENING, CAT_HEATING, CAT_EOS
   public :: CAT_FAILURE, FAIL_NONE, FAIL_PEEQ, FAIL_JOHNSON_COOK, FAIL_PRINCIPAL, FAIL_HASHIN, FAIL_DAMAGE
   public :: FAIL_MAX_STRAIN, mat_has_failure, SV_EEFF, SV_ENER, mat_wave_modulus_state
   public :: SV_DINI, SV_WD, SV_DEVO, CAT_DAMAGE, DMG_NONE, mat_criterion, SV_EPDOT, SV_EEDOT, mat_rates, SV_RHO
   public :: mat_add_module, mat_check, mat_update, mat_wave_modulus, mat_failed, mat_needs_F, mat_is_ortho
   public :: mat_init_state, EOS_NONE, EOS_GRUNEISEN, CAT_USER, MAXUPROPS, user_t

   integer, parameter :: NSV = 27
   integer, parameter :: SV_EEFF = 13  !< accumulated effective strain
   integer, parameter :: SV_ENER = 14  !< internal energy per unit initial volume (Mie-Grueneisen)
   integer, parameter :: SV_DINI = 15  !< damage initiated (0 / 1)
   integer, parameter :: SV_WD   = 16  !< energy absorbed since initiation (J/m^3)
   integer, parameter :: SV_DEVO = 17  !< evolution damage D
   integer, parameter :: SV_EPDOT = 18  !< equivalent plastic strain rate
   integer, parameter :: SV_EEDOT = 19  !< effective strain rate
   integer, parameter :: SV_EVP = 20  !< plastic volumetric strain (dilatancy)
   integer, parameter :: SV_RHO = 21  !< current density
   integer, parameter :: SV_NET = 22  !< 22-27: stress of the hyperelastic network in parallel (rotated with the stress)

   !> Module categories (codes shared with python/cobra/materials.py)
   integer, parameter :: CAT_ELASTIC   = 1
   integer, parameter :: CAT_HARDENING = 2
   integer, parameter :: CAT_RATE      = 3
   integer, parameter :: CAT_SOFTENING = 4
   integer, parameter :: CAT_HEATING   = 5
   integer, parameter :: CAT_EOS       = 6
   integer, parameter :: CAT_FAILURE   = 7
   !> User material (VUMAT compiled with the solver):
   !>   p = E, nu (time step, hourglass), NSTATEV, erosion SDV (0 = none), SDV shown as PEEQ,
   !>       SDV shown as damage, erosion eps_max, then the PROPS of the VUMAT
   integer, parameter :: CAT_USER      = 8
   integer, parameter :: CAT_DAMAGE    = 9  !< damage evolution after initiation
   !> hyperelastic network in parallel (polymers, total stress): 1 = Gent with locking N(T) (mu_R, N0, kN, T_N),
   !> 5-9 = deviatoric part of the hyperelastic elasticity models (same codes and parameters, K = 0)
   integer, parameter :: CAT_NETWORK   = 10
   integer, parameter :: NET_NONE = 0, NET_GENT_T = 1
   integer, parameter :: DMG_NONE = 0, DMG_LINEAR = 1, DMG_EXP = 2, DMG_INV_EXP = 3
   integer, parameter :: MAXUPROPS     = 1000

   !> User material (VUMAT): file number, units, call options, NSTATEV / SDV roles, reference stiffness and PROPS.
   type :: user_t
      logical  :: on = .false.
      integer  :: nprops = 0, nstatev = 0, idel = 0, ipeeq = 0, idmg = 0
      !> units of the VUMAT (model 1 = SI, 2 = mm-t-s-MPa): factors SI -> VUMAT units
      real(dp) :: ul = 1, us = 1, ur = 1, ue = 1  !< length, stress, density, specific energy
      logical  :: serial = .false.  !< persistent local variables: serial calls (no race)
      integer  :: ifile = 1  !< VUMAT file (several VUMATs per computation: vumat_dispatch)
      !> initialisation call (t = 0): 0 = SDVs kept (non-finite -> 0), 1 = SDVs of this call ignored (stateNew =
      !> stateOld), 2 = no initialisation call
      integer  :: initmode = 0
      real(dp) :: props(MAXUPROPS) = 0
      !> orthotropic reference stiffness (optional, material axes, SI, Voigt 11 22 33 12 23 31 engineering shears):
      !> critical time step, orthotropic enhanced hourglass, tangent stiffness per direction
      logical  :: oref = .false.
      real(dp) :: Cref(6, 6) = 0, Sref(6, 6) = 0
      real(dp) :: wref = 0  !< maximum wave modulus (Christoffel, all directions)
   end type user_t

   integer, parameter :: FAIL_NONE         = 0
   integer, parameter :: FAIL_PEEQ         = 1  !< eps_p >= eps_f
   !> Johnson-Cook: D = sum(dgam / eps_f), failure at D >= 1, with
   !>   eps_f = [D1 + D2 exp(D3 sigma*)] [1 + D4 ln(epsdot*)] [1 + D5 T*],  sigma* = -p / sigma_eq
   !>   p = D1, D2, D3, D4, D5, epsdot0, Tref, Tmelt
   integer, parameter :: FAIL_JOHNSON_COOK = 2
   integer, parameter :: FAIL_PRINCIPAL    = 3  !< maximum principal stress >= sigma_t
   !> Hashin 3D (composites), in the material axes: p = Xt, Xc, Yt, Yc, S12, S23
   integer, parameter :: FAIL_HASHIN       = 4
   integer, parameter :: FAIL_DAMAGE       = 5  !< damage D >= Dc (JH-2...)
   integer, parameter :: FAIL_MAX_STRAIN   = 6  !< maximum effective strain only
   !> All the failure models receive eps_max as last parameter: accumulated effective strain beyond which the element is
   !> deleted whatever the physical criterion (avoids very distorted elements, then negative volumes, which stop the
   !> computation).

   !> Failure model: code and parameters (eps_max last).
   type :: failure_t
      integer  :: model = FAIL_NONE
      real(dp) :: p(8) = 0
      real(dp) :: epsmax = huge(1.0_dp)
   end type failure_t

   !> Type without allocatable component: copyable at no cost (and usable on GPU)
   type :: damage_t
      integer  :: model = DMG_NONE
      real(dp) :: gv = 0  !< energy absorbed from initiation to erosion (J/m^3)
      real(dp) :: alpha = 0  !< exponential shape (signed: < 0 for the inverse shape)
      real(dp) :: wf = 0  !< effective energy at erosion (D = 1)
      !> Fracture energy per unit area / shape area (J/m^2; 0: G_v used): Wf = wfc / element size, so that the energy
      !> dissipated per unit crack area does not depend on the mesh (crack band regularisation).
      real(dp) :: wfc = 0
      logical  :: keep_p = .false.  !< compressive pressure not degraded
   end type damage_t

   !> Material: density, initial temperature and its modules (elasticity, EOS, hardening, rate, softening, heating,
   !> failure, damage, VUMAT).
   type :: material_t
      real(dp) :: rho0 = 0, T0 = 293.0_dp
      type(elastic_t)   :: el
      type(eos_t)       :: eos
      type(hardening_t) :: hard
      type(rate_t)      :: rate
      type(softening_t) :: soft
      type(heating_t)   :: heat
      type(failure_t)   :: fail
      type(damage_t)    :: dmg
      type(user_t)      :: usr
      integer           :: net = NET_NONE  !< network in parallel: NET_GENT_T or the elastic model code
      real(dp)          :: netp(4) = 0     !< Gent N(T): mu_R, N0, kN, T_N
      type(elastic_t)   :: netel           !< hyperelastic network models (K = 0)
      character(len=80) :: name = ' '
   end type material_t

contains

   !> Add a module (category cat, model code, np parameters p) to the material.
   subroutine mat_add_module(mat, cat, model, np, p)
      type(material_t), intent(inout) :: mat
      integer,  intent(in) :: cat, model, np
      real(dp), intent(in) :: p(:)
      integer, parameter :: NREQ(0:6) = [0, 1, 8, 1, 6, 1, 0]
      integer :: mc, no
      select case (cat)
      case (CAT_ELASTIC);   call elastic_init(mat%el, model, np, p)
      case (CAT_HARDENING)
         call hardening_init(mat%hard, model, np, p)
         if (model == HARD_COOP .and. np >= 17) then  ! former format: Gent network in the cooperative parameters
            if (p(14) > 0.0_dp) then
               mat%net = NET_GENT_T; mat%netp = p(14:17)
            end if
         end if
      case (CAT_NETWORK)
         if (model == NET_GENT_T) then
            if (np < 4) error stop 'Network Gent N(T): 4 parameters expected (mu_R, N0, kN, T_N)'
            if (p(1) <= 0 .or. p(2) <= 0) error stop 'Network Gent N(T): mu_R > 0 and N0 > 0 required'
            mat%net = NET_GENT_T; mat%netp = p(1:4)
         else if (model >= ELAS_YEOH .and. model <= ELAS_TABULAR) then
            call elastic_init(mat%netel, model, np, p)
            mat%net = model
         else if (model /= NET_NONE) then
            error stop 'Unknown network model'
         end if
      case (CAT_RATE);      call rate_init(mat%rate, model, np, p)
      case (CAT_SOFTENING); call softening_init(mat%soft, model, np, p)
      case (CAT_HEATING);   call heating_init(mat%heat, model, np, p)
      case (CAT_EOS)
         call eos_init(mat%eos, model, np, p)
         mat%eos%rho0 = mat%rho0
      case (CAT_USER)
         if (np < 7) error stop 'VUMAT: not enough parameters'
         if (np - 7 > MAXUPROPS) error stop 'VUMAT: too many PROPS'
         call elastic_init(mat%el, ELAS_ISOTROPIC, 2, p(1:2))
         mat%usr%on = .true.
         ! code = units + 10 (persistent variables) + 100 x (number of the VUMAT file - 1)
         !        + 100000 (orthotropic reference stiffness: 9 constants before the PROPS)
         !        + 1000000 x mode of the initialisation call (0 SDVs kept, 1 ignored, 2 no call)
         mat%usr%initmode = model/1000000
         if (mat%usr%initmode > 2) error stop 'VUMAT: unknown initialisation-call mode'
         mat%usr%oref = mod(model, 1000000) >= 100000
         mc = mod(model, 100000)
         mat%usr%serial = mod(mc, 100) >= 10
         mat%usr%ifile = mc/100 + 1
         no = 0
         if (mat%usr%oref) then
            no = 9
            if (np < 16) error stop 'VUMAT: orthotropic reference stiffness incomplete'
            call user_ortho_ref(mat, p(8:16))
         end if
         if (mod(mc, 10) == 2) then  ! mm, t, s, MPa, mJ (usual units of .inp models)
            mat%usr%ul = 1.0e3_dp; mat%usr%us = 1.0e-6_dp; mat%usr%ur = 1.0e-12_dp; mat%usr%ue = 1.0e6_dp
         else if (mod(mc, 10) /= 1) then
            error stop 'VUMAT: unknown unit system'
         end if
         mat%usr%nstatev = nint(p(3)); mat%usr%idel = nint(p(4))
         mat%usr%ipeeq = nint(p(5)); mat%usr%idmg = nint(p(6))
         mat%fail%model = FAIL_MAX_STRAIN
         mat%fail%epsmax = p(7)
         if (p(7) <= 0) mat%fail%epsmax = huge(1.0_dp)
         mat%usr%nprops = np - 7 - no
         mat%usr%props(1:np - 7 - no) = p(8 + no:np)
         if (mat%usr%nstatev < 0 .or. max(mat%usr%idel, mat%usr%ipeeq, mat%usr%idmg) > mat%usr%nstatev) &
            error stop 'VUMAT: SDV number greater than NSTATEV'
      case (CAT_FAILURE)
         if (model < 0 .or. model > 6) error stop 'Unknown failure model'
         if (np < NREQ(model) + 1) error stop 'Failure: not enough parameters (erosion eps_max required)'
         mat%fail%model = model
         mat%fail%p(1:NREQ(model)) = p(1:NREQ(model))
         mat%fail%epsmax = p(NREQ(model) + 1)
         if (mat%fail%epsmax <= 0.0_dp) error stop 'Failure: erosion eps_max must be > 0'
      case (CAT_DAMAGE)  ! p = G_v, [alpha,] compressive pressure kept (0 / 1), [Gc per unit area (0: G_v)]
         if (model < 1 .or. model > 3) error stop 'Unknown damage evolution model'
         if (np < merge(2, 3, model == DMG_LINEAR)) error stop 'Damage evolution: not enough parameters'
         mat%dmg%model = model
         mat%dmg%gv = p(1)
         if (mat%dmg%gv <= 0.0_dp) error stop 'Damage evolution: G_v must be > 0'
         if (model == DMG_LINEAR) then
            mat%dmg%alpha = 0; mat%dmg%keep_p = p(2) > 0.5_dp
         else
            mat%dmg%alpha = abs(p(2))
            if (mat%dmg%alpha <= 1.0e-6_dp) error stop 'Damage evolution: exponential shape alpha must be > 0'
            if (model == DMG_INV_EXP) mat%dmg%alpha = -mat%dmg%alpha
            mat%dmg%keep_p = p(3) > 0.5_dp
         end if
         mat%dmg%wf = mat%dmg%gv/dmg_area(mat%dmg%alpha)
         mat%dmg%wfc = 0
         if (np >= merge(3, 4, model == DMG_LINEAR)) then
            mat%dmg%wfc = p(merge(3, 4, model == DMG_LINEAR))/dmg_area(mat%dmg%alpha)
            if (mat%dmg%wfc < 0.0_dp) error stop 'Damage evolution: fracture energy Gc must be >= 0'
         end if
      case default
         error stop 'Unknown material module category'
      end select
   end subroutine mat_add_module

   !> Area under 1 - D(x) over [0, 1] (1/2 for linear): Wf = G_v / area.
   pure real(dp) function dmg_area(a) result(g)
      real(dp), intent(in) :: a
      if (abs(a) < 1.0e-6_dp) then
         g = 0.5_dp
      else
         g = 1.0_dp - 1.0_dp/(1.0_dp - exp(-a)) + 1.0_dp/a
      end if
   end function dmg_area

   !> D(x), x = W / Wf in [0, 1]
   pure real(dp) function dmg_shape(d, x) result(dd)
      type(damage_t), intent(in) :: d
      real(dp), intent(in) :: x
      real(dp) :: xc
      xc = min(max(x, 0.0_dp), 1.0_dp)
      if (abs(d%alpha) < 1.0e-6_dp) then
         dd = xc
      else
         dd = (1.0_dp - exp(-d%alpha*xc))/(1.0_dp - exp(-d%alpha))
      end if
   end function dmg_shape

   !> Real stress = degradation of the effective stress (keep: hydrostatic compression intact)
   pure subroutine dmg_degrade(d, dm, s)
      type(damage_t), intent(in) :: d
      real(dp), intent(in) :: dm
      real(dp), intent(inout) :: s(6)
      real(dp) :: m
      m = (s(1) + s(2) + s(3))/3.0_dp
      s = (1.0_dp - dm)*s
      if (d%keep_p .and. m < 0.0_dp) s(1:3) = s(1:3) + dm*m
   end subroutine dmg_degrade

   !> Effective stress from the real stress (inverse of dmg_degrade)
   pure subroutine dmg_restore(d, dm, s)
      type(damage_t), intent(in) :: d
      real(dp), intent(in) :: dm
      real(dp), intent(inout) :: s(6)
      real(dp) :: m, f
      f = 1.0_dp/max(1.0_dp - dm, 1.0e-6_dp)
      m = (s(1) + s(2) + s(3))/3.0_dp
      if (d%keep_p .and. m < 0.0_dp) then
         s(1:3) = s(1:3) - m
         s = s*f
         s(1:3) = s(1:3) + m
      else
         s = s*f
      end if
   end subroutine dmg_restore

   !> Orthotropic reference stiffness of a VUMAT: C, S = C^-1, maximum wave modulus over all the propagation directions
   !> (largest eigenvalue of the Christoffel tensor C_ijkl n_j n_l), and equivalent isotropic Voigt modulus (K_V, G_V)
   !> for the scalar uses (penalties, phase-field).
   !>   o = E1, E2, E3, nu12, nu13, nu23, G12, G13, G23
   subroutine user_ortho_ref(mat, o)
      type(material_t), intent(inout) :: mat
      real(dp), intent(in) :: o(9)
      type(elastic_t) :: eo
      real(dp) :: pp(15), w, kv, gv
      pp = 0
      pp(1:9) = o
      pp(10) = 1; pp(14) = 1  ! arbitrary axes (only C is used)
      call elastic_init(eo, ELAS_ORTHOTROPIC, 15, pp)
      mat%usr%Cref = eo%C
      mat%usr%Sref = inv6(eo%C)
      w = elastic_wave_modulus(eo)  ! maximum over all the propagation directions (Christoffel)
      mat%usr%wref = w
      kv = (eo%C(1, 1) + eo%C(2, 2) + eo%C(3, 3) + 2.0_dp*(eo%C(1, 2) + eo%C(1, 3) + eo%C(2, 3)))/9.0_dp
      gv = (eo%C(1, 1) + eo%C(2, 2) + eo%C(3, 3) - (eo%C(1, 2) + eo%C(1, 3) + eo%C(2, 3)) &
            + 3.0_dp*(eo%C(4, 4) + eo%C(5, 5) + eo%C(6, 6)))/15.0_dp
      mat%el%K = kv; mat%el%G = gv
      mat%el%E = 9.0_dp*kv*gv/(3.0_dp*kv + gv)
      mat%el%nu = (3.0_dp*kv - 2.0_dp*gv)/(2.0_dp*(3.0_dp*kv + gv))
      mat%el%lam = kv - 2.0_dp/3.0_dp*gv
   end subroutine user_ortho_ref

   !> Check the consistency of the modules of the material (stops with a message if invalid).
   subroutine mat_check(mat)
      type(material_t), intent(in) :: mat
      if (mat%el%model == 0) error stop 'Material without an elasticity module'
      if (mat%rho0 <= 0.0_dp) error stop 'Zero or negative density'
      if (elastic_is_hyper(mat%el) .and. mat%hard%model /= HARD_NONE) &
         error stop 'Hyperelastic material: no associated J2 plasticity'
      if (mat%usr%on .and. (mat%hard%model /= HARD_NONE .or. mat%eos%model /= EOS_NONE)) &
         error stop 'VUMAT material: no other module allowed'
   end subroutine mat_check

   !> Does the material have a failure model?
   pure logical function mat_has_failure(mat)
      type(material_t), intent(in) :: mat
      mat_has_failure = mat%fail%model /= FAIL_NONE
   end function mat_has_failure

   !> Does the material need the deformation gradient F (hyperelasticity)?
   pure logical function mat_needs_F(mat)
      type(material_t), intent(in) :: mat
      mat_needs_F = elastic_is_hyper(mat%el) .or. mat%usr%on .or. mat_has_network(mat)
   end function mat_needs_F

   !> Has the material a hyperelastic network stress in parallel (category CAT_NETWORK)?
   pure logical function mat_has_network(mat)
      type(material_t), intent(in) :: mat
      mat_has_network = mat%net /= NET_NONE
   end function mat_has_network

   !> Is the elasticity of the material orthotropic?
   pure logical function mat_is_ortho(mat)
      type(material_t), intent(in) :: mat
      mat_is_ortho = mat%el%model == ELAS_ORTHOTROPIC
   end function mat_is_ortho

   !> Initial state of a point: material axes.
   pure subroutine mat_init_state(mat, statev)
      type(material_t), intent(in) :: mat
      real(dp), intent(inout) :: statev(NSV)
      statev(3) = 0
      statev(SV_EEFF) = 0
      statev(SV_ENER) = 0
      statev(SV_DINI) = 0; statev(SV_WD) = 0; statev(SV_DEVO) = 0; statev(SV_EVP) = 0
      statev(SV_RHO) = mat%rho0
      statev(SV_NET:SV_NET + 5) = 0
      statev(4:12) = reshape(elastic_initial_axes(mat%el), [9])
      if (mat%usr%on) statev(4:12) = 0  ! VUMAT: statev(4) = deletion flag
   end subroutine mat_init_state

   !> Wave modulus rho c^2 in the current state (compression mu, energy E): with an equation of state, the tangent bulk
   !> modulus increases with the compression.
   pure real(dp) function mat_wave_modulus_state(mat, rho, en) result(wm)
      type(material_t), intent(in) :: mat
      real(dp), intent(in) :: rho, en
      if (mat%eos%model == EOS_NONE) then
         wm = mat_wave_modulus(mat)
      else
         wm = max(eos_bulk(mat%eos, rho/mat%rho0 - 1.0_dp, en), mat%el%K) + 4.0_dp/3.0_dp*mat%el%G &
              + 4.0_dp/3.0_dp*network_shear(mat)
      end if
   end function mat_wave_modulus_state

   !> Wave modulus rho c^2 of the initial state (maximum over the directions for orthotropic laws).
   pure real(dp) function mat_wave_modulus(mat)
      type(material_t), intent(in) :: mat
      if (mat%usr%oref) then  ! VUMAT with orthotropic reference stiffness
         mat_wave_modulus = mat%usr%wref
      else if (mat%eos%model == EOS_POLYNOMIAL) then
         mat_wave_modulus = max(mat%eos%p(1), mat%el%K) + 4.0_dp/3.0_dp*mat%el%G
      else if (mat%eos%model == EOS_GRUNEISEN) then
         mat_wave_modulus = max(mat%rho0*mat%eos%p(1)**2, mat%el%K) + 4.0_dp/3.0_dp*mat%el%G
      else
         mat_wave_modulus = elastic_wave_modulus(mat%el)
      end if
      mat_wave_modulus = mat_wave_modulus + 4.0_dp/3.0_dp*network_shear(mat)
   end function mat_wave_modulus

   !> Initial shear modulus of the network in parallel (x M(0), x 4 margin for the stiffening of the locking).
   pure real(dp) function network_shear(mat) result(g)
      type(material_t), intent(in) :: mat
      real(dp) :: M, dM
      g = 0
      if (mat%net == NET_NONE) return
      M = 1
      if (mat%hard%model == HARD_COOP) call coop_softening(mat%hard, 0.0_dp, M, dM)
      if (mat%net == NET_GENT_T) then
         g = 4.0_dp*M*mat%netp(1)/3.0_dp
      else
         g = 4.0_dp*M*mat%netel%G
      end if
   end function network_shear

   !> Largest eigenvalue of a symmetric tensor (Voigt) - trigonometric method.
   pure real(dp) function max_principal(s) result(lmax)
      real(dp), intent(in) :: s(6)
      real(dp) :: p1, q, p2, p, B(3, 3), r, phi, A(3, 3)
      integer :: i
      A = sym_to_mat(s)
      p1 = s(4)**2 + s(5)**2 + s(6)**2
      q = (s(1) + s(2) + s(3))/3.0_dp
      if (p1 <= 1.0e-30_dp*max(1.0_dp, q*q)) then
         lmax = maxval(s(1:3)); return
      end if
      p2 = (s(1) - q)**2 + (s(2) - q)**2 + (s(3) - q)**2 + 2*p1
      p = sqrt(p2/6.0_dp)
      B = A
      do i = 1, 3
         B(i, i) = B(i, i) - q
      end do
      B = B/p
      r = 0.5_dp*(B(1,1)*(B(2,2)*B(3,3) - B(2,3)*B(3,2)) - B(1,2)*(B(2,1)*B(3,3) - B(2,3)*B(3,1)) &
                + B(1,3)*(B(2,1)*B(3,2) - B(2,2)*B(3,1)))
      r = min(max(r, -1.0_dp), 1.0_dp)
      phi = acos(r)/3.0_dp
      lmax = q + 2*p*cos(phi)
   end function max_principal

   !> True if the integration point reaches the failure criterion (the element is then eroded). Physical failure
   !> criterion (without eps_max): failure, or damage initiation when an evolution law is defined.
   pure logical function mat_criterion(mat, statev, stress, skew) result(mat_failed)
      type(material_t), intent(in) :: mat
      real(dp), intent(in) :: statev(NSV), stress(6)
      logical, intent(in), optional :: skew
      real(dp) :: Q(3, 3), sm(3, 3), s11, s22, s33, s12, s13, s23, i2, xt, xc, yt, yc, sl, st
      mat_failed = .false.
      select case (mat%fail%model)
      case (FAIL_PEEQ)
         mat_failed = statev(1) >= mat%fail%p(1)
      case (FAIL_JOHNSON_COOK)
         mat_failed = statev(3) >= 1.0_dp
      case (FAIL_DAMAGE)
         mat_failed = statev(3) >= mat%fail%p(1)
      case (FAIL_PRINCIPAL)
         mat_failed = max_principal(stress) >= mat%fail%p(1)
      case (FAIL_HASHIN)
         Q = reshape(statev(4:12), [3, 3])
         sm = matmul(transpose(Q), matmul(sym_to_mat(stress), Q))
         if (present(skew)) then  ! non-orthonormal frame: conjugate stresses
            if (skew) then
               Q = inv33(Q)
               sm = matmul(Q, matmul(sym_to_mat(stress), transpose(Q)))
            end if
         end if
         s11 = sm(1, 1); s22 = sm(2, 2); s33 = sm(3, 3); s12 = sm(1, 2); s13 = sm(1, 3); s23 = sm(2, 3)
         xt = mat%fail%p(1); xc = mat%fail%p(2); yt = mat%fail%p(3); yc = mat%fail%p(4)
         sl = mat%fail%p(5); st = mat%fail%p(6)
         i2 = s22 + s33
         if (s11 >= 0) then
            mat_failed = (s11/xt)**2 + (s12**2 + s13**2)/sl**2 >= 1
         else
            mat_failed = (s11/xc)**2 >= 1
         end if
         if (mat_failed) return
         if (i2 >= 0) then
            mat_failed = (i2/yt)**2 + (s23**2 - s22*s33)/st**2 + (s12**2 + s13**2)/sl**2 >= 1
         else
            mat_failed = ((yc/(2*st))**2 - 1)*i2/yc + i2**2/(4*st**2) + (s23**2 - s22*s33)/st**2 &
                         + (s12**2 + s13**2)/sl**2 >= 1
         end if
      case default
         mat_failed = .false.
      end select
   end function mat_criterion

   !> Should the integration point be eroded (physical criterion, eps_max, VUMAT erosion SDV, evolution damage D = 1)?
   pure logical function mat_failed(mat, statev, stress, skew)
      type(material_t), intent(in) :: mat
      real(dp), intent(in) :: statev(NSV), stress(6)
      logical, intent(in), optional :: skew
      mat_failed = .false.
      if (mat%fail%model == FAIL_NONE) return
      if (statev(SV_EEFF) >= mat%fail%epsmax) then
         mat_failed = .true.
         return
      end if
      if (mat%usr%on) then  ! VUMAT: erosion SDV set to 0
         mat_failed = statev(4) > 0.5_dp
         return
      end if
      if (mat%dmg%model /= DMG_NONE) then  ! evolution law: erosion for D = 1
         mat_failed = statev(SV_DEVO) >= 1.0_dp - 1.0e-9_dp
         return
      end if
      mat_failed = mat_criterion(mat, statev, stress, skew)
   end function mat_failed

   !> sigma_y(ep + dgam, dgam/dt, T, p, D) and its derivative with respect to dgam
   pure subroutine flow_stress(mat, ep, dgam, dt, theta, pr, dmg, sy, dsy)
      type(material_t), intent(in) :: mat
      real(dp), intent(in)  :: ep, dgam, dt, theta, pr, dmg
      real(dp), intent(out) :: sy, dsy
      real(dp) :: H, dH, R, dR, dse, dsr, H0, R0, dR0, Re, dRe, T0, Te
      integer  :: ia, rs, ts
      if (mat%hard%model == HARD_COOP) then  ! cooperative polymer yield: rate and T inside the law (theta = T)
         R = 0
         if (dt > 0.0_dp) R = dgam/dt
         call coop_stress(mat%hard, ep + dgam, R, theta, sy, dse, dsr)
         dsy = dse
         if (dt > 0.0_dp) dsy = dse + dsr/dt
         return
      end if
      if (mat%hard%model == HARD_ZA_BCC .or. mat%hard%model == HARD_ZA_FCC) then
         ! Zerilli-Armstrong: rate and temperature inside the law; theta carries the temperature T here
         R = 0
         if (dt > 0.0_dp) R = dgam/dt
         call za_stress(mat%hard, ep + dgam, R, theta, sy, dse, dsr)
         dsy = dse
         if (dt > 0.0_dp) dsy = dse + dsr/dt
         return
      end if
      call hardening_eval(mat%hard, ep + dgam, pr, dmg, H, dH)
      if (dt > 0.0_dp) then
         call rate_eval(mat%rate, dgam/dt, R, dR)
         dR = dR/dt
      else
         R = 1.0_dp; dR = 0.0_dp
      end if
      select case (mat%hard%model)
      case (HARD_LINEAR, HARD_LUDWIK, HARD_VOCE, HARD_TABULAR)
         ! scope of the factors R and Theta: 0 = both terms (whole H), 1 = ep term only (H - H0), 2 = initial term H0
         ! only
         if (mat%hard%model == HARD_LINEAR .or. mat%hard%model == HARD_TABULAR) then
            ia = 3
         else
            ia = 4
         end if
         H0 = mat%hard%p(1)
         rs = nint(mat%hard%p(ia)); ts = nint(mat%hard%p(ia+1))
         R0 = R; dR0 = dR; Re = R; dRe = dR; T0 = theta; Te = theta
         if (rs == 1) then
            R0 = 1.0_dp; dR0 = 0.0_dp
         else if (rs == 2) then
            Re = 1.0_dp; dRe = 0.0_dp
         end if
         if (ts == 1) T0 = 1.0_dp
         if (ts == 2) Te = 1.0_dp
         sy  = H0*R0*T0 + (H - H0)*Re*Te
         dsy = dH*Re*Te + H0*dR0*T0 + (H - H0)*dRe*Te
      case default
         sy  = H*R*theta
         dsy = (dH*R + H*dR)*theta
      end select
   end subroutine flow_stress

   !> Stress update for a packet of n points.
   !> F (3,3,n): deformation gradient, required only if mat_needs_F(mat).
   subroutine mat_update(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
      type(material_t), intent(in) :: mat
      integer,  intent(in)    :: n
      real(dp), intent(in)    :: dt
      real(dp), intent(in)    :: rho(n)
      real(dp), intent(in)    :: deps(6, n)
      real(dp), intent(inout) :: stress(6, n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp), intent(in), optional :: F(3, 3, *)
      logical, intent(in), optional :: skew
      real(dp), intent(in), optional :: lch(n)  !< element sizes (damage evolution with Gc per unit area)
      integer  :: k
      if (n > NBLK) error stop 'mat_update: chunk too large'
      statev(SV_RHO, 1:n) = rho(1:n)
      if (mat_has_network(mat) .and. present(F)) then  ! network stress in parallel: removed, law, added back
         stress(:, 1:n) = stress(:, 1:n) - statev(SV_NET:SV_NET + 5, 1:n)
         call mat_update_inner(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
         do k = 1, n
            statev(SV_NET:SV_NET + 5, k) = network_stress(mat, F(:, :, k), statev(1, k), statev(2, k))
            stress(:, k) = stress(:, k) + statev(SV_NET:SV_NET + 5, k)
         end do
         return
      end if
      call mat_update_inner(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
   end subroutine mat_update

   !> Stress (Voigt) of the hyperelastic network in parallel, M(eps_p) sigma_R(F) (M: softening of the cooperative
   !> yield, 1 otherwise). Gent N(T) (Francart): sigma_R = mu_R / (3 J) dev(Bbar) / (1 - (I1bar - 3) / N(T)),
   !> Bbar = J^(-2/3) F F^T, N = N0 + kN (min(T, Tg) - T_N); other models: deviatoric part of the hyperelastic
   !> stress of the elasticity model with the same code.
   pure function network_stress(mat, F, ep, T) result(sv)
      type(material_t), intent(in) :: mat
      real(dp), intent(in) :: F(3, 3), ep, T
      real(dp) :: sv(6), B(3, 3), J, i1, Nl, M, dM, fac, Tg, tr
      J = F(1,1)*(F(2,2)*F(3,3) - F(2,3)*F(3,2)) - F(1,2)*(F(2,1)*F(3,3) - F(2,3)*F(3,1)) &
          + F(1,3)*(F(2,1)*F(3,2) - F(2,2)*F(3,1))
      sv = 0
      if (J <= 0.0_dp) return
      M = 1; Tg = huge(1.0_dp)
      if (mat%hard%model == HARD_COOP) then  ! softening M(eps_p) and Tg of the cooperative yield
         call coop_softening(mat%hard, max(ep, 0.0_dp), M, dM)
         Tg = mat%hard%p(7)
      end if
      if (mat%net == NET_GENT_T) then
         B = matmul(F, transpose(F))*J**(-2.0_dp/3.0_dp)
         i1 = B(1, 1) + B(2, 2) + B(3, 3)
         Nl = max(mat%netp(2) + mat%netp(3)*(min(T, Tg) - mat%netp(4)), 1.0e-3_dp)
         fac = M*mat%netp(1)/(3.0_dp*J*max(1.0_dp - (i1 - 3.0_dp)/Nl, 0.01_dp))
         sv = fac*[B(1, 1) - i1/3.0_dp, B(2, 2) - i1/3.0_dp, B(3, 3) - i1/3.0_dp, B(1, 2), B(2, 3), B(3, 1)]
      else  ! deviatoric part of the hyperelastic model (K = 0)
         call elastic_hyper_stress(mat%netel, F, sv)
         tr = (sv(1) + sv(2) + sv(3))/3.0_dp
         sv(1:3) = sv(1:3) - tr
         sv = M*sv
      end if
   end function network_stress

   !> Stress update of the constitutive law (without the network stress in parallel).
   subroutine mat_update_inner(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
      type(material_t), intent(in) :: mat
      integer,  intent(in)    :: n
      real(dp), intent(in)    :: dt
      real(dp), intent(in)    :: rho(n)
      real(dp), intent(in)    :: deps(6, n)
      real(dp), intent(inout) :: stress(6, n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp), intent(in), optional :: F(3, 3, *)
      logical, intent(in), optional :: skew
      real(dp), intent(in), optional :: lch(n)
      real(dp) :: sold(6, NBLK), e0(NBLK), vr, pold, wd, tr
      real(dp) :: ep0(NBLK)
      integer  :: k
      ep0(1:n) = statev(1, 1:n)
      if (mat%eos%model /= EOS_GRUNEISEN) then
         call mat_update_core(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
         call mat_rates(n, dt, deps, ep0, statev)
         return
      end if
      ! Mie-Grueneisen: internal energy E (per unit initial volume) as a state variable
      if (n > NBLK) error stop 'mat_update: chunk too large'
      sold(:, 1:n) = stress
      do k = 1, n
         vr = mat%rho0/rho(k)
         e0(k) = statev(SV_ENER, k)
         tr = (deps(1, k) + deps(2, k) + deps(3, k))/3.0_dp
         pold = -(sold(1, k) + sold(2, k) + sold(3, k))/3.0_dp
         wd = (sum((sold(1:3, k) + pold)*(deps(1:3, k) - tr)) + 2.0_dp*sum(sold(4:6, k)*deps(4:6, k)))*vr
         statev(SV_ENER, k) = e0(k) + wd - 0.5_dp*pold*3.0_dp*tr*vr  ! E* (predictor)
      end do
      call mat_update_core(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
      do k = 1, n  ! E^{n+1} = E^n + (sigma_n + sigma_n+1)/2 : deps V/V0
         vr = mat%rho0/rho(k)
         statev(SV_ENER, k) = e0(k) + 0.5_dp*vr*(sum((sold(1:3, k) + stress(1:3, k))*deps(1:3, k)) &
                              + 2.0_dp*sum((sold(4:6, k) + stress(4:6, k))*deps(4:6, k)))
      end do
      call mat_rates(n, dt, deps, ep0, statev)
   end subroutine mat_update_inner

   !> Strain rates (outputs): equivalent plastic and effective (deviatoric) rates of the step.
   pure subroutine mat_rates(n, dt, deps, ep0, statev)
      integer,  intent(in) :: n
      real(dp), intent(in) :: dt, deps(6, n), ep0(n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp) :: p
      integer :: k
      if (dt <= 0.0_dp) return
      do k = 1, n
         statev(SV_EPDOT, k) = max(statev(1, k) - ep0(k), 0.0_dp)/dt
         p = (deps(1, k) + deps(2, k) + deps(3, k))/3.0_dp
         statev(SV_EEDOT, k) = sqrt(2.0_dp/3.0_dp*((deps(1, k) - p)**2 + (deps(2, k) - p)**2 &
                               + (deps(3, k) - p)**2 + 2.0_dp*sum(deps(4:6, k)**2)))/dt
      end do
   end subroutine mat_rates

   !> Constitutive law with, when defined, the damage evolution: effective stress recovered, "effective" law, initiation
   !> (failure criterion on the effective state), absorbed energy, D, degradation.
   subroutine mat_update_core(mat, n, dt, rho, deps, stress, statev, F, skew, lch)
      type(material_t), intent(in) :: mat
      integer,  intent(in)    :: n
      real(dp), intent(in)    :: dt
      real(dp), intent(in)    :: rho(n)
      real(dp), intent(in)    :: deps(6, n)
      real(dp), intent(inout) :: stress(6, n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp), intent(in), optional :: F(3, 3, *)
      logical, intent(in), optional :: skew
      real(dp), intent(in), optional :: lch(n)
      real(dp) :: seo(6, NBLK), dw, dm, wf
      integer  :: k
      if (mat%dmg%model == DMG_NONE) then
         call mat_update_eff(mat, n, dt, rho, deps, stress, statev, F, skew)
         call jc_nonplastic(mat, n, dt, deps, stress, statev)
         return
      end if
      if (n > NBLK) error stop 'mat_update: chunk too large'
      do k = 1, n
         if (statev(SV_DEVO, k) > 0.0_dp) call dmg_restore(mat%dmg, statev(SV_DEVO, k), stress(:, k))
         seo(:, k) = stress(:, k)
      end do
      call mat_update_eff(mat, n, dt, rho, deps, stress, statev, F, skew)
      call jc_nonplastic(mat, n, dt, deps, stress, statev)
      do k = 1, n
         if (statev(SV_DINI, k) < 0.5_dp) then
            if (mat_criterion(mat, statev(:, k), stress(:, k), skew)) statev(SV_DINI, k) = 1.0_dp
         end if
         if (statev(SV_DINI, k) > 0.5_dp) then
            dw = 0.5_dp*(sum((seo(1:3, k) + stress(1:3, k))*deps(1:3, k)) &
                 + 2.0_dp*sum((seo(4:6, k) + stress(4:6, k))*deps(4:6, k)))
            statev(SV_WD, k) = statev(SV_WD, k) + max(dw, 0.0_dp)
            wf = mat%dmg%wf
            if (mat%dmg%wfc > 0.0_dp .and. present(lch)) then  ! Gc per unit area: G_v = Gc / element size
               if (lch(k) > 0.0_dp) wf = mat%dmg%wfc/lch(k)
            end if
            dm = max(dmg_shape(mat%dmg, statev(SV_WD, k)/wf), statev(SV_DEVO, k))
            if (statev(SV_WD, k) >= wf) dm = 1.0_dp
            statev(SV_DEVO, k) = dm
         end if
         if (statev(SV_DEVO, k) > 0.0_dp) call dmg_degrade(mat%dmg, statev(SV_DEVO, k), stress(:, k))
      end do
   end subroutine mat_update_core

   !> Johnson-Cook failure without plasticity (hyperelasticity, elasticity only): D = sum d_eps_eff / eps_f, the
   !> effective strain d_eps_eff = sqrt(2/3 dev(d_eps):dev(d_eps)) replacing the plastic strain; sigma* = -p/q of the
   !> effective stress, rate d_eps_eff / (dt epsdot0).
   pure subroutine jc_nonplastic(mat, n, dt, deps, stress, statev)
      type(material_t), intent(in) :: mat
      integer,  intent(in) :: n
      real(dp), intent(in) :: dt, deps(6, n), stress(6, n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp) :: tr, de, p, q, sstar, rate, tstar, efail, s(6)
      integer :: k
      if (mat%fail%model /= FAIL_JOHNSON_COOK .or. mat%hard%model /= HARD_NONE) return
      do k = 1, n
         tr = (deps(1, k) + deps(2, k) + deps(3, k))/3.0_dp
         de = sqrt(2.0_dp/3.0_dp*((deps(1, k) - tr)**2 + (deps(2, k) - tr)**2 + (deps(3, k) - tr)**2 &
                   + 2.0_dp*sum(deps(4:6, k)**2)))
         if (de <= 0.0_dp) cycle
         p = -(stress(1, k) + stress(2, k) + stress(3, k))/3.0_dp
         s(1:3) = stress(1:3, k) + p; s(4:6) = stress(4:6, k)
         q = sqrt(1.5_dp*(s(1)**2 + s(2)**2 + s(3)**2 + 2.0_dp*(s(4)**2 + s(5)**2 + s(6)**2)))
         if (q <= 0.0_dp) cycle
         sstar = -p/q
         rate = 1.0_dp
         if (dt > 0) rate = max(de/(dt*mat%fail%p(6)), 1.0_dp)
         tstar = 0
         if (mat%fail%p(8) > mat%fail%p(7)) &
            tstar = min(max((statev(2, k) - mat%fail%p(7))/(mat%fail%p(8) - mat%fail%p(7)), 0.0_dp), 1.0_dp)
         efail = (mat%fail%p(1) + mat%fail%p(2)*exp(min(mat%fail%p(3)*sstar, 700.0_dp))) &
                 *(1.0_dp + mat%fail%p(4)*log(rate))*(1.0_dp + mat%fail%p(5)*tstar)
         statev(3, k) = statev(3, k) + de/max(efail, 1.0e-6_dp)
      end do
   end subroutine jc_nonplastic

   !> Update of the effective stresses (without damage evolution): elasticity, equation of state, plastic correction,
   !> damage, failure.
   subroutine mat_update_eff(mat, n, dt, rho, deps, stress, statev, F, skew)
      type(material_t), intent(in) :: mat
      integer,  intent(in)    :: n
      real(dp), intent(in)    :: dt
      real(dp), intent(in)    :: rho(n)
      real(dp), intent(in)    :: deps(6, n)
      real(dp), intent(inout) :: stress(6, n)
      real(dp), intent(inout) :: statev(NSV, n)
      real(dp), intent(in), optional :: F(3, 3, *)
      logical, intent(in), optional :: skew
      integer  :: k, it
      real(dp) :: g3, p, s(6), q, ep, T, theta, dmg, mu, ts, ea, eb, dvol, pe
      real(dp) :: sy, dsy, dgam, lo, hi, gfun, step, efail, sstar, rate, tstar, ps, tpsi
      real(dp) :: tapex, papex
      real(dp) :: fe(NBLK), ds(6)  ! E(T)/E0 of the points (temperature-dependent linear elasticity)

      if (n > NBLK) error stop 'mat_update: chunk too large'
      fe(1:n) = 1.0_dp
      ! 0) Accumulated effective strain (erosion criterion eps_max)
      if (mat%fail%model /= FAIL_NONE) then
         do k = 1, n
            p = (deps(1, k) + deps(2, k) + deps(3, k))/3.0_dp
            statev(SV_EEFF, k) = statev(SV_EEFF, k) + sqrt(2.0_dp/3.0_dp*((deps(1, k) - p)**2 &
               + (deps(2, k) - p)**2 + (deps(3, k) - p)**2 + 2.0_dp*sum(deps(4:6, k)**2)))
         end do
      end if

      ! 1) Elasticity
      if (elastic_is_hyper(mat%el)) then
         do k = 1, n
            call elastic_hyper_stress(mat%el, F(:, :, k), stress(:, k))
         end do
         ! equation of state: hyperelastic deviator kept, pressure K (J - 1) replaced (step 2)
         if (mat%eos%model == EOS_NONE) return
      else if (mat%el%model == ELAS_ORTHOTROPIC) then
         do k = 1, n
            fe(k) = elastic_temp_factor(mat%el, statev(2, k))
            if (fe(k) == 1.0_dp) then
               call elastic_ortho_trial(mat%el, reshape(statev(4:12, k), [3, 3]), deps(:, k), stress(:, k), skew)
            else  ! E(T): increment (linear in C) with the moduli at the current temperature
               ds = 0.0_dp
               call elastic_ortho_trial(mat%el, reshape(statev(4:12, k), [3, 3]), deps(:, k), ds, skew)
               stress(:, k) = stress(:, k) + fe(k)*ds
            end if
         end do
         if (mat%eos%model == EOS_NONE .and. mat%hard%model == HARD_NONE) return
      else
         do k = 1, n
            fe(k) = elastic_temp_factor(mat%el, statev(2, k))
            if (mat%el%model == ELAS_RICHETON .and. dt > 0.0_dp) &  ! E(T, rate): largest principal strain rate
               fe(k) = elastic_rate_factor(mat%el, statev(2, k), &
                                           max(abs(max_principal(deps(:, k))), abs(max_principal(-deps(:, k))))/dt)
            if (fe(k) == 1.0_dp) then
               call elastic_trial(mat%el, deps(:, k), stress(:, k))
            else  ! E(T): increment with the moduli at the current temperature
               ds = 0.0_dp
               call elastic_trial(mat%el, deps(:, k), ds)
               stress(:, k) = stress(:, k) + fe(k)*ds
            end if
         end do
      end if

      ! 2) Equation of state: the pressure is recomputed from the density (and the energy)
      if (mat%eos%model == EOS_GRUNEISEN) then
         do k = 1, n
            mu = rho(k)*exp(statev(SV_EVP, k))/mat%rho0 - 1.0_dp  ! (plastic dilatancy removed)
            call eos_split(mat%eos, mu, ea, eb)
            ! E1 = E* - P1 dV/2 (statev(SV_ENER) holds E*): semi-implicit solve in P1
            dvol = (deps(1, k) + deps(2, k) + deps(3, k))*mat%rho0/rho(k)
            pe = (ea + eb*statev(SV_ENER, k))/max(1.0_dp + 0.5_dp*eb*dvol, 1.0e-6_dp)
            if (mat%eos%p(7) > 0) pe = max(pe, -mat%eos%p(7))
            p = (stress(1, k) + stress(2, k) + stress(3, k))/3.0_dp
            stress(1:3, k) = stress(1:3, k) - p - pe
         end do
      else if (mat%eos%model /= EOS_NONE) then
         do k = 1, n
            mu = rho(k)*exp(statev(SV_EVP, k))/mat%rho0 - 1.0_dp
            p = (stress(1, k) + stress(2, k) + stress(3, k))/3.0_dp
            stress(1:3, k) = stress(1:3, k) - p - eos_pressure(mat%eos, mu, 0.0_dp)
         end do
      end if
      if (mat%hard%model == HARD_NONE) return

      ! 3) J2 plastic correction
      do k = 1, n
         g3 = 3.0_dp*mat%el%G*fe(k)
         p = -(stress(1,k) + stress(2,k) + stress(3,k))/3.0_dp  ! pressure (> 0 in compression)
         s(1:3) = stress(1:3,k) + p
         s(4:6) = stress(4:6,k)
         q = sqrt(1.5_dp*(s(1)**2 + s(2)**2 + s(3)**2 + 2.0_dp*(s(4)**2 + s(5)**2 + s(6)**2)))

         ep = statev(1,k); T = statev(2,k); dmg = statev(3,k)
         theta = softening_eval(mat%soft, T)
         if (mat%hard%model == HARD_ZA_BCC .or. mat%hard%model == HARD_ZA_FCC .or. mat%hard%model == HARD_COOP) &
            theta = max(T, 1.0e-6_dp)
         if (theta <= 0.0_dp) then  ! molten material: deviator cancelled
            stress(1:3,k) = -p; stress(4:6,k) = 0.0_dp
            cycle
         end if
         if (mat%hard%model == HARD_DP) then  ! tension cut-off at the apex of the cone (q = 0): P >= -(d0 + H eps_p)/tan(beta)
            tapex = tan(mat%hard%p(2)*3.141592653589793_dp/180.0_dp)
            if (tapex > 0.0_dp) then
               papex = -(mat%hard%p(1) + mat%hard%p(3)*ep)/tapex
               if (p < papex) then  ! beyond the apex: hydrostatic state at the apex pressure
                  stress(1:3,k) = -papex; stress(4:6,k) = 0.0_dp
                  cycle
               end if
            end if
         end if

         call flow_stress(mat, ep, 0.0_dp, dt, theta, p, dmg, sy, dsy)
         if (q <= sy) cycle  ! elastic

         if (mat%el%model == ELAS_ORTHOTROPIC) then  ! anisotropic elasticity: generalised return
            call ortho_return(mat, fe(k), reshape(statev(4:12, k), [3, 3]), stress(:, k), ep, dt, theta, p, dmg, &
                              dgam, sy)
            statev(1,k) = ep + dgam
            statev(2,k) = T + heating_increment(mat%heat, sy, dgam, rho(k))
            go to 400
         end if
         if (mat%hard%model == HARD_DP .and. mat%hard%p(5) > 0.0_dp) then  ! Drucker-Prager with dilatancy
            call dp_dilatant(mat, fe(k), q, p, ep, dt, theta, dmg, dgam, sy, tpsi)
            if (q > 0.0_dp) s = s*max(1.0_dp - g3*dgam/q, 0.0_dp)
            p = p + mat%el%K*fe(k)*dgam*tpsi  ! restrained dilatancy: increased pressure
            stress(1:3,k) = s(1:3) - p
            stress(4:6,k) = s(4:6)
            statev(1,k) = ep + dgam
            statev(SV_EVP,k) = statev(SV_EVP,k) + dgam*tpsi
            statev(2,k) = T + heating_increment(mat%heat, sy, dgam, rho(k))
            go to 400
         end if
         lo = 0.0_dp; hi = q/g3
         dgam = (q - sy)/(g3 + dsy)
         do it = 1, 60
            if (dgam <= lo .or. dgam >= hi) dgam = 0.5_dp*(lo + hi)
            call flow_stress(mat, ep, dgam, dt, theta, p, dmg, sy, dsy)
            gfun = q - g3*dgam - sy
            if (gfun > 0.0_dp) then
               lo = dgam
            else
               hi = dgam
            end if
            step = gfun/(g3 + dsy)
            dgam = dgam + step
            if (abs(step) <= 1.0e-12_dp*max(dgam, 1.0e-10_dp) .or. (hi - lo) <= 1.0e-14_dp) exit
         end do
         dgam = min(max(dgam, 0.0_dp), q/g3)

         s = s*(1.0_dp - g3*dgam/q)
         stress(1:3,k) = s(1:3) - p
         stress(4:6,k) = s(4:6)
         statev(1,k) = ep + dgam
         statev(2,k) = T + heating_increment(mat%heat, sy, dgam, rho(k))

         ! 4) Damage
400      continue
         if (dgam <= 0.0_dp) cycle
         if (mat%hard%model == HARD_JH2) then  ! JH-2: eps_pf = D1 (P* + T*)^D2
            ps = p/mat%hard%p(6); ts = mat%hard%p(7)/mat%hard%p(6)
            if (ps + ts <= 0) then
               statev(3,k) = 1.0_dp
            else
               efail = max(mat%hard%p(9)*(ps + ts)**mat%hard%p(10), 1.0e-12_dp)
               statev(3,k) = min(dmg + dgam/efail, 1.0_dp)
            end if
         end if
         if (mat%hard%model == HARD_JHB) then  ! JHB: eps_f = D1 ((P + T)/Pn)^D2, sudden failure
            ps = (p + mat%hard%p(9))/mat%hard%p(12)
            if (ps <= 0) then
               statev(3,k) = 1.0_dp
            else
               efail = max(mat%hard%p(10)*ps**mat%hard%p(11), 1.0e-12_dp)
               statev(3,k) = min(dmg + dgam/efail, 1.0_dp)
            end if
         end if
         if (mat%hard%model == HARD_JH1) then  ! JH-1: eps_f linear in pressure, sudden failure
            if (p + mat%hard%p(5) <= 0) then
               statev(3,k) = 1.0_dp
            else
               efail = mat%hard%p(8) + (mat%hard%p(9) - mat%hard%p(8)) &
                       *min(max((p + mat%hard%p(5))/(mat%hard%p(10) + mat%hard%p(5)), 0.0_dp), 1.0_dp)
               statev(3,k) = min(dmg + dgam/max(efail, 1.0e-12_dp), 1.0_dp)
            end if
         end if
         if (mat%fail%model == FAIL_JOHNSON_COOK) then
            sstar = -p/max(sy, tiny(1.0_dp))
            rate = 1.0_dp
            if (dt > 0) rate = max(dgam/(dt*mat%fail%p(6)), 1.0_dp)
            tstar = 0
            if (mat%fail%p(8) > mat%fail%p(7)) &
               tstar = min(max((T - mat%fail%p(7))/(mat%fail%p(8) - mat%fail%p(7)), 0.0_dp), 1.0_dp)
            efail = (mat%fail%p(1) + mat%fail%p(2)*exp(mat%fail%p(3)*sstar)) &
                    *(1.0_dp + mat%fail%p(4)*log(rate))*(1.0_dp + mat%fail%p(5)*tstar)
            statev(3,k) = dmg + dgam/max(efail, 1.0e-6_dp)
         end if
      end do
   end subroutine mat_update_eff

   !> J2 plasticity with orthotropic elasticity: closest point return (in the material axes Q),
   !>   sigma = sigma_tr - dgam C : N(sigma),  q(sigma) = sigma_y(eps_p + dgam),  N = 3/2 dev(sigma) / q
   !> (fixed point on the direction N, scalar equation in dgam with N fixed; a single iteration when isotropic: radial
   !> return). Pressure of the flow rule (JH-2...) taken at the trial state.
   pure subroutine ortho_return(mat, fe, Qa, sig, ep, dt, theta, pr, dmg, dgam, sy)
      type(material_t), intent(in) :: mat
      real(dp), intent(in)    :: fe  !< E(T)/E0: scale of the stiffness C
      real(dp), intent(in)    :: Qa(3, 3), ep, dt, theta, pr, dmg
      real(dp), intent(inout) :: sig(6)
      real(dp), intent(out)   :: dgam, sy
      real(dp) :: st(6), sk(6), sn(6), cn(6), ne(6), dv(6), qq, ncn, lo, hi, d, g, dsy, m, cv, m0
      integer :: outer, it
      logical :: eos
      st = mat_to_sym(matmul(transpose(Qa), matmul(sym_to_mat(sig), Qa)))
      sk = st; dgam = 0; sy = 0; cv = 0
      ! the correction d C:N has a volumetric part (anisotropic C): the pressure varies during the return, p(d) = pr + d
      ! tr(C:N)/3, accounted for in sigma_y(p); with an EOS, the pressure stays that of the EOS
      eos = mat%eos%model /= EOS_NONE
      m0 = (st(1) + st(2) + st(3))/3.0_dp
      do outer = 1, 30
         m = (sk(1) + sk(2) + sk(3))/3.0_dp
         dv = sk; dv(1:3) = dv(1:3) - m
         qq = sqrt(1.5_dp*(dv(1)**2 + dv(2)**2 + dv(3)**2 + 2.0_dp*(dv(4)**2 + dv(5)**2 + dv(6)**2)))
         if (qq <= 0.0_dp) exit
         ne(1:3) = 1.5_dp*dv(1:3)/qq
         ne(4:6) = 3.0_dp*dv(4:6)/qq  ! engineering shears of the direction N
         cn = fe*matmul(mat%el%C, ne)
         ncn = sum(ne(1:3)*cn(1:3)) + sum(ne(4:6)*cn(4:6))
         cv = 0
         if (.not. eos) cv = (cn(1) + cn(2) + cn(3))/3.0_dp
         if (ncn <= 0.0_dp) exit
         ! q(st - d cn) is minimum at d = <st, cn> / <cn, cn> (Mises inner product): root searched before this minimum
         ! (beyond, q increases again)
         lo = 0.0_dp; hi = mdot6(st, cn)/max(mdot6(cn, cn), tiny(1.0_dp))
         if (hi <= 0.0_dp) exit
         d = dgam
         do it = 1, 80
            if (d <= lo .or. d >= hi) d = 0.5_dp*(lo + hi)
            call flow_stress(mat, ep, d, dt, theta, pr + d*cv, dmg, sy, dsy)
            g = mises6(st - d*cn) - sy
            if (g > 0.0_dp) then
               lo = d
            else
               hi = d
            end if
            d = 0.5_dp*(lo + hi)
            if (hi - lo <= 1.0e-13_dp*max(hi, 1.0e-12_dp)) exit
         end do
         sn = st - d*cn
         dgam = d
         if (maxval(abs(sn - sk)) <= 1.0e-10_dp*max(maxval(abs(st)), 1.0_dp)) then
            sk = sn
            exit
         end if
         sk = sn
      end do
      call flow_stress(mat, ep, dgam, dt, theta, pr + dgam*cv, dmg, sy, dsy)
      if (eos) then  ! isochoric flow: pressure of the EOS kept
         m = (sk(1) + sk(2) + sk(3))/3.0_dp
         sk(1:3) = sk(1:3) - m + m0
      end if
      sig = mat_to_sym(matmul(Qa, matmul(sym_to_mat(sk), transpose(Qa))))
   end subroutine ortho_return

   !> Drucker-Prager return with dilatancy (isotropic elasticity): d_gamma such that
   !>   q_tr - 3G d_gamma = sigma_y(eps_p + d_gamma, P_tr + K d_gamma tan(psi)); beyond, return to the apex (zero
   !>   deviator).
   pure subroutine dp_dilatant(mat, fe, q, ptr, ep, dt, theta, dmg, dgam, sy, tpsi)
      type(material_t), intent(in) :: mat
      real(dp), intent(in)  :: fe  !< E(T)/E0 (temperature-dependent elasticity)
      real(dp), intent(in)  :: q, ptr, ep, dt, theta, dmg
      real(dp), intent(out) :: dgam, sy, tpsi
      real(dp) :: lo, hi, g3, dsy, g, kf
      integer :: it
      g3 = 3.0_dp*mat%el%G*fe
      kf = mat%el%K*fe
      tpsi = tan(mat%hard%p(5)*3.141592653589793_dp/180.0_dp)
      lo = 0.0_dp; hi = q/g3
      call flow_stress(mat, ep, hi, dt, theta, ptr + kf*hi*tpsi, dmg, sy, dsy)
      if (q - g3*hi - sy >= 0.0_dp) then  ! apex of the cone: deviator cancelled
         dgam = hi
         return
      end if
      do it = 1, 100
         dgam = 0.5_dp*(lo + hi)
         call flow_stress(mat, ep, dgam, dt, theta, ptr + kf*dgam*tpsi, dmg, sy, dsy)
         g = q - g3*dgam - sy
         if (g > 0.0_dp) then
            lo = dgam
         else
            hi = dgam
         end if
         if (hi - lo <= 1.0e-14_dp*max(hi, 1.0e-12_dp)) exit
      end do
      dgam = 0.5_dp*(lo + hi)
      call flow_stress(mat, ep, dgam, dt, theta, ptr + kf*dgam*tpsi, dmg, sy, dsy)
   end subroutine dp_dilatant

   !> Mises inner product: 3/2 dev(a) : dev(b) (q^2 = mdot6(s, s))
   pure real(dp) function mdot6(a, b) result(v)
      real(dp), intent(in) :: a(6), b(6)
      real(dp) :: ma, mb
      ma = (a(1) + a(2) + a(3))/3.0_dp; mb = (b(1) + b(2) + b(3))/3.0_dp
      v = 1.5_dp*((a(1) - ma)*(b(1) - mb) + (a(2) - ma)*(b(2) - mb) + (a(3) - ma)*(b(3) - mb) &
          + 2.0_dp*(a(4)*b(4) + a(5)*b(5) + a(6)*b(6)))
   end function mdot6

   !> Mises stress of a Voigt 6-vector.
   pure real(dp) function mises6(s) result(q)
      real(dp), intent(in) :: s(6)
      real(dp) :: m
      m = (s(1) + s(2) + s(3))/3.0_dp
      q = sqrt(1.5_dp*((s(1) - m)**2 + (s(2) - m)**2 + (s(3) - m)**2 + 2.0_dp*(s(4)**2 + s(5)**2 + s(6)**2)))
   end function mises6

end module cobra_material

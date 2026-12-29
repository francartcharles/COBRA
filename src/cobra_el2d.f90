!> Two-dimensional continuum elements: plane strain, plane stress and axisymmetric.
!>
!> Element types (local numbering counter-clockwise in the (x, y) plane; axisymmetric: x = radius r >= 0, y = axis):
!>   ETYPE_TRI3   (CPE3 / CPS3 / CAX3)    : linear triangle, 1 point (constant strain), no hourglass mode;
!>   ETYPE_QUAD4R (CPE4R / CPS4R / CAX4R) : bilinear quadrilateral, 1 point (uniform gradient of Flanagan-Belytschko,
!>                                          b_a = dA/dx_a), viscous / stiffness hourglass control (1 mode, 2 dofs);
!>   ETYPE_QUAD4  (CPE4 / CPS4 / CAX4)    : bilinear quadrilateral, 2 x 2 Gauss points with their own material state
!>                                          (companion point block blk%gp, point g of element e at index 4(e-1)+g),
!>                                          selective (B-bar) volumetric integration in plane strain and axisymmetry.
!> The formulation of a block is blk%pmode: PM_STRAIN (eps_33 = 0), PM_STRESS (sigma_33 = 0: the thickness strain
!> increment is solved at each point, the current thickness ratio is kept per element in blk%thr) or PM_AXI (hoop
!> strain rate v_r / r, volumes and forces over the full circumference: dV = 2 pi r dA). The out-of-plane thickness of
!> the planar blocks is blk%thick (m): the nodal forces, masses and energies are those of that thickness; in
!> axisymmetry they are those of the whole ring (360 degrees).
!>
!> Every point works with the 3D tensors of the solver (stress (6), L (3x3)): out-of-plane shears are zero, the
!> rotation is about z only. The material laws and the VUMATs are thus called unchanged (6 components, ndir = nshr = 3);
!> in plane stress they are called up to PS_MAXIT times per step (state restored between the calls, secant iteration
!> on the thickness strain increment until |sigma_33| <= 1e-6 x |sigma|), the last call is kept.
!>
!> Element integral of a point g: weight W_g = A_g t (planar; t = thickness x thickness ratio) or 2 pi r_g A_g
!> (axisymmetric), b(:, a, g) = A_g grad N_a; the internal forces are
!>   f_a = sum_g W_g / A_g (sigma_11 b_1 + sigma_12 b_2, sigma_12 b_1 + sigma_22 b_2) + [axi] W_g sigma_33 N_a / r_g e_r.
module cobra_el2d
   use cobra_kinds
   use cobra_material
   use cobra_model, only: block_t, control_t, HG_NONE, HG_VISCOUS, HG_STIFFNESS, HG_COMBINED, HG_ENHANCED
   use cobra_kinematics
   use cobra_vumat
   use cobra_erosion
   use cobra_phasefield, only: pf_drive, pf_gb, pf_degrade
   implicit none
   private
   public :: el2d_points, el2d_point_areas, el2d_volume, el2d_mass, el2d_setup, el2d_chunk, el2d_char_length, el2d_bcast, &
             NGP4, el2d_name

   integer, parameter, public :: PM_STRAIN = 1, PM_STRESS = 2, PM_AXI = 3
   integer, parameter :: NGP4 = 4  !< Gauss points of the fully integrated quadrilateral
   integer, parameter :: PS_MAXIT = 6  !< plane stress: maximum number of material calls per step
   real(dp), parameter :: TWOPI = 6.283185307179586_dp
   !> Gauss point g of the fully integrated quadrilateral lies at (XI(g), ETA(g)) / sqrt(3), next to node g
   real(dp), parameter :: XI(4) = [-1._dp, 1._dp, 1._dp, -1._dp], ETA(4) = [-1._dp, -1._dp, 1._dp, 1._dp]
   !> Hourglass base vector of the quadrilateral (xi eta)
   real(dp), parameter :: GAM2(4) = [1._dp, -1._dp, 1._dp, -1._dp]

contains

   !> Name of a 2D block (CPE4R, CPS3, CAX4...).
   pure function el2d_name(et, pmode) result(s)
      integer(ip), intent(in) :: et
      integer, intent(in) :: pmode
      character(len=8) :: s
      character(len=3) :: pre
      select case (pmode)
      case (PM_STRESS); pre = 'CPS'
      case (PM_AXI);    pre = 'CAX'
      case default;     pre = 'CPE'
      end select
      select case (et)
      case (ETYPE_TRI3);   s = pre//'3'
      case (ETYPE_QUAD4R); s = pre//'4R'
      case (ETYPE_QUAD4);  s = pre//'4'
      case default;        s = '???'
      end select
   end function el2d_name

   !> Integration points of an element of type et (nodal coordinates x(3, :), only x and y used): number ng, shape
   !> values N(a, g), weighted gradients b(:, a, g) = A_g grad N_a(g), areas A_g (sum = element area) and radii
   !> r_g = sum_a N_a x_a. One-point quadrilateral: b = dA/dx_a (exact area), N_a = 1/4, r = area centroid radius
   !> (computed with 2 x 2 points: 2 pi r A is the exact volume of revolution).
   pure subroutine el2d_points(et, x, ng, N, b, ag, rg)
      integer(ip), intent(in) :: et
      real(dp), intent(in) :: x(3, *)
      integer, intent(out) :: ng
      real(dp), intent(out) :: N(4, 4), b(2, 4, 4), ag(4), rg(4)
      real(dp) :: gq, dxi(4), deta(4), j11, j12, j21, j22, det, s, t, ra
      integer :: a, g, ap, am
      N = 0; b = 0; ag = 0; rg = 0
      select case (et)
      case (ETYPE_TRI3)
         ng = 1
         do a = 1, 3
            ap = mod(a, 3) + 1; am = mod(a + 1, 3) + 1
            b(1, a, 1) = 0.5_dp*(x(2, ap) - x(2, am))
            b(2, a, 1) = 0.5_dp*(x(1, am) - x(1, ap))
            N(a, 1) = 1.0_dp/3.0_dp
         end do
         ag(1) = 0.5_dp*((x(1, 2) - x(1, 1))*(x(2, 3) - x(2, 1)) - (x(1, 3) - x(1, 1))*(x(2, 2) - x(2, 1)))
         rg(1) = (x(1, 1) + x(1, 2) + x(1, 3))/3.0_dp
      case (ETYPE_QUAD4R)
         ng = 1
         do a = 1, 4
            ap = mod(a, 4) + 1; am = mod(a + 2, 4) + 1
            b(1, a, 1) = 0.5_dp*(x(2, ap) - x(2, am))
            b(2, a, 1) = 0.5_dp*(x(1, am) - x(1, ap))
            N(a, 1) = 0.25_dp
         end do
         ag(1) = 0.5_dp*((x(1, 3) - x(1, 1))*(x(2, 4) - x(2, 2)) - (x(1, 4) - x(1, 2))*(x(2, 3) - x(2, 1)))
         ! radius of the area centroid (2 x 2 Gauss): 2 pi r A = exact volume of revolution
         gq = 1.0_dp/sqrt(3.0_dp); ra = 0; t = 0
         do g = 1, 4
            call quad_jac(x, XI(g)*gq, ETA(g)*gq, dxi, deta, j11, j12, j21, j22, det)
            s = 0
            do a = 1, 4
               s = s + 0.25_dp*(1.0_dp + XI(a)*XI(g)*gq)*(1.0_dp + ETA(a)*ETA(g)*gq)*x(1, a)
            end do
            ra = ra + s*det; t = t + det
         end do
         if (t /= 0.0_dp) then
            rg(1) = ra/t
         else
            rg(1) = 0.25_dp*sum(x(1, 1:4))
         end if
      case default  ! ETYPE_QUAD4
         ng = 4
         gq = 1.0_dp/sqrt(3.0_dp)
         do g = 1, 4
            call quad_jac(x, XI(g)*gq, ETA(g)*gq, dxi, deta, j11, j12, j21, j22, det)
            ag(g) = det
            do a = 1, 4
               N(a, g) = 0.25_dp*(1.0_dp + XI(a)*XI(g)*gq)*(1.0_dp + ETA(a)*ETA(g)*gq)
               b(1, a, g) = j22*dxi(a) - j21*deta(a)
               b(2, a, g) = -j12*dxi(a) + j11*deta(a)
               rg(g) = rg(g) + N(a, g)*x(1, a)
            end do
         end do
      end select
   end subroutine el2d_points

   !> Jacobian of the bilinear quadrilateral at (s, t): shape derivatives dN/dxi, dN/deta, J = [dx/dxi dx/deta;
   !> dy/dxi dy/deta] and its determinant.
   pure subroutine quad_jac(x, s, t, dxi, deta, j11, j12, j21, j22, det)
      real(dp), intent(in) :: x(3, *), s, t
      real(dp), intent(out) :: dxi(4), deta(4), j11, j12, j21, j22, det
      integer :: a
      j11 = 0; j12 = 0; j21 = 0; j22 = 0
      do a = 1, 4
         dxi(a) = 0.25_dp*XI(a)*(1.0_dp + ETA(a)*t)
         deta(a) = 0.25_dp*ETA(a)*(1.0_dp + XI(a)*s)
         j11 = j11 + x(1, a)*dxi(a); j12 = j12 + x(1, a)*deta(a)
         j21 = j21 + x(2, a)*dxi(a); j22 = j22 + x(2, a)*deta(a)
      end do
      det = j11*j22 - j12*j21
   end subroutine quad_jac

   !> Areas A_g of the integration points (all > 0 for a valid, counter-clockwise element).
   pure function el2d_point_areas(et, x) result(a)
      integer(ip), intent(in) :: et
      real(dp), intent(in) :: x(3, *)
      real(dp) :: a(4)
      real(dp) :: N(4, 4), b(2, 4, 4), rg(4)
      integer :: ng
      call el2d_points(et, x, ng, N, b, a, rg)
      if (ng == 1) a(2:4) = a(1)
   end function el2d_point_areas

   !> Point weights W_g (volumes) of the points of an element: A_g t (planar) or 2 pi r_g A_g (axisymmetric).
   pure subroutine point_weights(pmode, ng, ag, rg, thick, w)
      integer, intent(in) :: pmode, ng
      real(dp), intent(in) :: ag(4), rg(4), thick
      real(dp), intent(out) :: w(4)
      integer :: g
      w = 0
      do g = 1, ng
         if (pmode == PM_AXI) then
            w(g) = TWOPI*rg(g)*ag(g)
         else
            w(g) = thick*ag(g)
         end if
      end do
   end subroutine point_weights

   !> Volume of an element (planar: area x thickness; axisymmetric: volume of the ring).
   pure real(dp) function el2d_volume(et, pmode, thick, x) result(vol)
      integer(ip), intent(in) :: et
      integer, intent(in) :: pmode
      real(dp), intent(in) :: thick, x(3, *)
      real(dp) :: N(4, 4), b(2, 4, 4), ag(4), rg(4), w(4)
      integer :: ng
      call el2d_points(et, x, ng, N, b, ag, rg)
      call point_weights(pmode, ng, ag, rg, thick, w)
      vol = sum(w(1:ng))
   end function el2d_volume

   !> Lumped nodal masses of an element (row sums): planar: equal shares; axisymmetric: rho 2 pi integral of N_a r dA
   !> (more mass on the outer nodes, the nodes of the axis keep a mass), exact for the triangle and the quadrilateral.
   pure subroutine el2d_mass(et, pmode, thick, rho, x, me)
      integer(ip), intent(in) :: et
      integer, intent(in) :: pmode
      real(dp), intent(in) :: thick, rho, x(3, *)
      real(dp), intent(out) :: me(4)
      real(dp) :: N(4, 4), b(2, 4, 4), ag(4), rg(4), gq, dxi(4), deta(4), j11, j12, j21, j22, det, na, r
      integer :: ng, nn, a, g, c
      nn = merge(3, 4, et == ETYPE_TRI3)
      me = 0
      if (pmode /= PM_AXI) then
         me(1:nn) = rho*el2d_volume(et, pmode, thick, x)/nn
         return
      end if
      if (et == ETYPE_TRI3) then
         call el2d_points(et, x, ng, N, b, ag, rg)
         do a = 1, 3
            me(a) = rho*TWOPI*ag(1)*(x(1, 1) + x(1, 2) + x(1, 3) + x(1, a))/12.0_dp
         end do
      else
         gq = 1.0_dp/sqrt(3.0_dp)
         do g = 1, 4
            call quad_jac(x, XI(g)*gq, ETA(g)*gq, dxi, deta, j11, j12, j21, j22, det)
            r = 0
            do c = 1, 4
               r = r + 0.25_dp*(1.0_dp + XI(c)*XI(g)*gq)*(1.0_dp + ETA(c)*ETA(g)*gq)*x(1, c)
            end do
            do a = 1, 4
               na = 0.25_dp*(1.0_dp + XI(a)*XI(g)*gq)*(1.0_dp + ETA(a)*ETA(g)*gq)
               me(a) = me(a) + rho*TWOPI*na*r*det
            end do
         end do
      end if
   end subroutine el2d_mass

   !> Characteristic length: triangle 2A / longest edge (smallest height), quadrilateral A / longest edge.
   pure real(dp) function el2d_char_length(et, x, area) result(le)
      integer(ip), intent(in) :: et
      real(dp), intent(in) :: x(3, *), area
      real(dp) :: lmax
      integer :: a, nn
      nn = merge(3, 4, et == ETYPE_TRI3)
      lmax = 0
      do a = 1, nn
         lmax = max(lmax, (x(1, mod(a, nn) + 1) - x(1, a))**2 + (x(2, mod(a, nn) + 1) - x(2, a))**2)
      end do
      lmax = sqrt(lmax)
      if (et == ETYPE_TRI3) then
         le = 2.0_dp*abs(area)/max(lmax, tiny(1.0_dp))
      else
         le = abs(area)/max(lmax, tiny(1.0_dp))
      end if
   end function el2d_char_length

   !> Creates the point block of a fully integrated quadrilateral block (CPE4 / CPS4 / CAX4): the initial element
   !> state is copied to its 4 points (as hex8_setup for the C3D8).
   subroutine el2d_setup(blk)
      type(block_t), intent(inout) :: blk
      integer :: e, g, p, np
      if (associated(blk%gp)) return
      allocate(blk%gp)
      np = NGP4*blk%nel
      if (blk%split) allocate(blk%sp_gp(np), source=0)  ! node splitting: state of the points
      associate (gp => blk%gp)
         gp%etype = ETYPE_QUAD4; gp%nnpe = 4; gp%nel = np; gp%matid = blk%matid
         gp%id = blk%id; gp%name = blk%name; gp%skew = blk%skew
         gp%pmode = blk%pmode; gp%thick = blk%thick
         gp%pf_on = blk%pf_on; gp%pf_udeg = blk%pf_udeg; gp%pf_drv = blk%pf_drv; gp%pf_model = blk%pf_model
         gp%pf_split = blk%pf_split; gp%pf_gst = blk%pf_gst; gp%pf_bk = blk%pf_bk; gp%pf_gm = blk%pf_gm
         gp%pf_e0 = blk%pf_e0; gp%pf_k = blk%pf_k; gp%pf_rank = blk%pf_rank; gp%pf_ft = blk%pf_ft
         gp%pf_a1 = blk%pf_a1; gp%pf_a2 = blk%pf_a2; gp%pf_a3 = blk%pf_a3; gp%pf_p = blk%pf_p
         allocate(gp%stress(6, np), gp%statev(NSV, np), gp%active(np), gp%orig(np))
         if (allocated(blk%sdv)) then
            allocate(gp%sdv(size(blk%sdv, 1), np), gp%uen(2, np), gp%fold(9, np), gp%uold(6, np))
         end if
         if (allocated(blk%uax)) allocate(gp%uax(9, np))
         if (blk%pf_on) allocate(gp%pf_de(np), source=0.0_dp)
         do e = 1, blk%nel
            do g = 1, NGP4
               p = NGP4*(e - 1) + g
               gp%stress(:, p) = blk%stress(:, e)
               gp%statev(:, p) = blk%statev(:, e)
               gp%active(p) = blk%active(e)
               gp%orig(p) = blk%orig(e)
               if (allocated(blk%sdv)) then
                  gp%sdv(:, p) = blk%sdv(:, e); gp%uen(:, p) = blk%uen(:, e)
                  gp%fold(:, p) = blk%fold(:, e); gp%uold(:, p) = blk%uold(:, e)
               end if
               if (allocated(blk%uax)) gp%uax(:, p) = blk%uax(:, e)
            end do
         end do
      end associate
   end subroutine el2d_setup

   !> Copies the stress of element e to its integration points (fully integrated quadrilateral).
   subroutine el2d_bcast(blk, e)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: e
      integer :: g
      if (.not. associated(blk%gp)) return
      do g = 1, NGP4
         blk%gp%stress(:, NGP4*(e - 1) + g) = blk%stress(:, e)
      end do
   end subroutine el2d_bcast

   !> Material update of nq points of the block sb (indices i1 .. i1+nq-1): built-in law or VUMAT. Plane stress: the
   !> thickness strain increment deps(3) is solved so that sigma_33 = 0 (secant iteration, state restored between the
   !> calls; F33 follows the thickness ratio thr0 x exp(deps33)).
   subroutine mat_points(sb, mat, pmode, i1, nq, dt, rho, deps, F, needF, xcp, lch, thr0)
      type(block_t), intent(inout) :: sb
      type(material_t), intent(in) :: mat
      integer, intent(in) :: pmode, i1, nq
      real(dp), intent(in) :: dt, rho(nq), xcp(3, nq), lch(nq), thr0(nq)
      real(dp), intent(inout) :: deps(6, nq), F(3, 3, nq)
      logical, intent(in) :: needF
      real(dp) :: st0(6, nq), sv0(NSV, nq), x1(nq), s1(nq), x0(nq), s0(nq), sl, mel, lam, tol
      real(dp), allocatable :: sd0(:, :), ue0(:, :), fo0(:, :), uo0(:, :)
      integer :: k, it, i2
      logical :: conv
      i2 = i1 + nq - 1
      if (pmode /= PM_STRESS) then
         call call_law()
         return
      end if
      ! plane stress: elastic guess of the thickness strain increment, then secant iteration on sigma_33
      lam = mat%el%K - 2.0_dp*mat%el%G/3.0_dp; mel = mat%el%K + 4.0_dp*mat%el%G/3.0_dp
      if (mat%el%K <= 0.0_dp .or. mat%el%G <= 0.0_dp) then  ! (modulus unknown: nu = 0.3)
         mel = mat_wave_modulus(mat); lam = mel*0.3_dp/0.7_dp
      end if
      st0 = sb%stress(:, i1:i2); sv0 = sb%statev(:, i1:i2)
      if (allocated(sb%sdv)) then
         allocate(sd0(size(sb%sdv, 1), nq), ue0(2, nq), fo0(9, nq), uo0(6, nq))
         sd0 = sb%sdv(:, i1:i2); ue0 = sb%uen(:, i1:i2); fo0 = sb%fold(:, i1:i2); uo0 = sb%uold(:, i1:i2)
      end if
      do k = 1, nq
         x1(k) = -lam/mel*(deps(1, k) + deps(2, k))
      end do
      x0 = 0; s0 = 0
      do it = 1, PS_MAXIT
         if (it > 1) then  ! restore the state of the start of the step
            sb%stress(:, i1:i2) = st0; sb%statev(:, i1:i2) = sv0
            if (allocated(sd0)) then
               sb%sdv(:, i1:i2) = sd0; sb%uen(:, i1:i2) = ue0; sb%fold(:, i1:i2) = fo0; sb%uold(:, i1:i2) = uo0
            end if
         end if
         do k = 1, nq
            deps(3, k) = x1(k)
            if (needF) F(3, 3, k) = thr0(k)*exp(x1(k))
         end do
         call call_law()
         conv = .true.
         do k = 1, nq
            s1(k) = sb%stress(3, i1 + k - 1)
            tol = 1.0e-6_dp*maxval(abs(sb%stress(:, i1 + k - 1))) + 1.0e-3_dp
            if (abs(s1(k)) > tol .and. sb%active(i1 + k - 1) /= 0) conv = .false.
         end do
         if (conv .or. it == PS_MAXIT) exit
         do k = 1, nq  ! next increment: secant slope (elastic modulus at the first iteration), bounded
            sl = mel
            if (it > 1 .and. abs(x1(k) - x0(k)) > 1.0e-30_dp) sl = (s1(k) - s0(k))/(x1(k) - x0(k))
            sl = min(max(sl, 1.0e-3_dp*mel), 10.0_dp*mel)
            x0(k) = x1(k); s0(k) = s1(k)
            x1(k) = x1(k) - s1(k)/sl
         end do
      end do
      sb%stress(3, i1:i2) = 0  ! residual of the iteration removed
   contains
      !> One call of the law (or of the VUMAT) on the nq points.
      subroutine call_law()
         if (mat%usr%on) then
            call vumat_chunk(mat, sb, i1, nq, dt, rho, deps, F, xcp, lch)
         else if (needF) then
            call mat_update(mat, nq, dt, rho, deps, sb%stress(:, i1:i2), sb%statev(:, i1:i2), F, skew=sb%skew, lch=lch)
         else
            call mat_update(mat, nq, dt, rho, deps, sb%stress(:, i1:i2), sb%statev(:, i1:i2), skew=sb%skew, lch=lch)
         end if
      end subroutine call_law
   end subroutine mat_points

   !> Internal forces of a chunk of 2D elements (elements k1..k2 of the block, same colour): kinematics at the points
   !> (mid-step geometry), material update (plane stress solved), failure / erosion, phase field, forces on the
   !> end-of-step geometry, hourglass (one-point quadrilateral), energies and critical time step.
   subroutine el2d_chunk(blk, mat, ctrl, x0, u, v, fint, k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, mass)
      type(block_t),    intent(inout) :: blk
      type(material_t), intent(in)    :: mat
      type(control_t),  intent(in)    :: ctrl
      real(dp), intent(in)    :: x0(3, *), u(3, *), v(3, *)
      real(dp), intent(inout) :: fint(3, *)
      integer,  intent(in)    :: k1, k2
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, ehg, evis, dtmin
      integer,  intent(inout) :: nneg, nero
      real(dp), intent(in)    :: mass(*)

      integer, parameter :: NPMAX = NGP4*NBLK
      real(dp) :: xc(3, 4, NBLK), vc(3, 4, NBLK), volm(NBLK), trd(NBLK), trp(NBLK), wgt(4, NBLK), thr0(NPMAX), rt(2, 2, NBLK)
      real(dp) :: deps(6, NPMAX), sold(6, NPMAX), rhop(NPMAX), Fp(3, 3, NPMAX), xcp(3, NPMAX), lchp(NPMAX)
      real(dp) :: xm(3, 4), xe0(3, 4), shp(4, 4), bg(2, 4, 4), ag(4), rg(4), wg(4), L(3, 3), Lb(3, 3), R(3, 3)
      real(dp) :: shp0(4, 4), b0(2, 4, 4), a0(4), r0(4), w0(4)
      !> radius interpolated at the points (sum N_a x_a): hoop strain v_r / r, hoop force and F33 (consistent with the
      !> interpolated v_r; rg / r0: area-weighted radius of the volume weights)
      real(dp) :: rnn(4), rn0(4)
      real(dp) :: sn(6, 4), s(6), f(2, 4), sa(6), da(6), vol, rh, c, cdt, le, q, wmod, trb, tr, tdum, thk, area, darea
      real(dp) :: gk, psv, sdp(6), gdum, pg, pbar, jcm, ed1(2), ed2(2), hgc, kap, minv, hgam(4), hq(2), hx(2), hf(2)
      real(dp) :: dth(NBLK), lchk, xg(3)
      logical  :: needF, rotq, hasfail, pfon, fail, bbar, full, axi, pstress, stiff, visc
      integer  :: n, ng, nn, np, p0, k, e, a, g, p, pp, nd, i, q1, nq, nfp, ndv, ii

      n = k2 - k1 + 1
      full = blk%etype == ETYPE_QUAD4
      ng = merge(NGP4, 1, full)
      nn = merge(3, 4, blk%etype == ETYPE_TRI3)
      np = ng*n
      p0 = ng*(k1 - 1)
      axi = blk%pmode == PM_AXI
      pstress = blk%pmode == PM_STRESS
      bbar = full .and. .not. pstress  ! volumetric part integrated at the element level (plane strain, axisymmetric)
      ndv = merge(3, 2, axi)  ! normal components of the volumetric part (plane strain: in-plane only)
      wmod = mat_wave_modulus(mat)
      needF = mat_needs_F(mat)
      rotq = mat_is_ortho(mat)
      hasfail = mat_has_failure(mat)
      pfon = blk%pf_on
      visc = blk%etype == ETYPE_QUAD4R .and. (blk%hg_type == HG_VISCOUS .or. blk%hg_type == HG_COMBINED)
      stiff = blk%etype == ETYPE_QUAD4R .and. allocated(blk%hgf) .and. &
              (blk%hg_type == HG_STIFFNESS .or. blk%hg_type == HG_COMBINED .or. blk%hg_type == HG_ENHANCED)

      ! --- Phase 1: kinematics at mid-step -------------------------------------
      do k = 1, n
         e = k1 + k - 1
         xc(:, 4, k) = 0; vc(:, 4, k) = 0
         do a = 1, nn
            nd = blk%conn(a, e)
            vc(:, a, k) = v(:, nd)
            xc(:, a, k) = x0(:, nd) + u(:, nd)
         end do
         thk = blk%thick
         if (pstress) thk = blk%thick*blk%thr(e)
         rt(:, :, k) = 0; rt(1, 1, k) = 1; rt(2, 2, k) = 1
         if (blk%active(e) == 0) then
            do g = 1, ng
               pp = ng*(k - 1) + g
               deps(:, pp) = 0; sold(:, pp) = 0; rhop(pp) = mat%rho0; thr0(pp) = 1
               Fp(:, :, pp) = 0; Fp(1, 1, pp) = 1; Fp(2, 2, pp) = 1; Fp(3, 3, pp) = 1
               xcp(:, pp) = 0; lchp(pp) = 1
               if (full) then
                  blk%gp%stress(:, p0 + pp) = 0; blk%gp%active(p0 + pp) = 0
               end if
            end do
            blk%stress(:, e) = 0; volm(k) = 1; trd(k) = 0; trp(k) = 0; wgt(:, k) = 1.0_dp/ng
            cycle
         end if
         xm(:, 1:nn) = xc(:, 1:nn, k) - 0.5_dp*dt*vc(:, 1:nn, k)
         call el2d_points(blk%etype, xm, ng, shp, bg, ag, rg)
         rnn(1:ng) = matmul(xm(1, 1:nn), shp(1:nn, 1:ng))
         call point_weights(blk%pmode, ng, ag, rg, thk, wg)
         volm(k) = sum(wg(1:ng))
         if (volm(k) > 0.0_dp) then
            wgt(1:ng, k) = wg(1:ng)/volm(k)
         else
            wgt(1:ng, k) = 1.0_dp/ng
         end if
         ! element-mean velocity gradient (B-bar volumetric rate, rotation of the one-point quantities)
         Lb = 0; trb = 0
         do g = 1, ng
            call point_L(g, L)
            Lb = Lb + wgt(g, k)*L
         end do
         trb = Lb(1, 1) + Lb(2, 2) + Lb(3, 3)
         lchk = sqrt(abs(sum(ag(1:ng))))
         do g = 1, ng
            pp = ng*(k - 1) + g
            call point_L(g, L)
            if (bbar) then  ! volumetric rate of the element
               tr = L(1, 1) + L(2, 2) + merge(L(3, 3), 0.0_dp, axi)
               do i = 1, ndv
                  L(i, i) = L(i, i) + (trb - tr)/ndv
               end do
            end if
            call strain_increment_and_rotation(L, dt, deps(:, pp), R, tdum)
            if (g == 1) rt(:, :, k) = R(1:2, 1:2)
            if (full) then
               p = p0 + pp
               call rotate_voigt(blk%gp%stress(:, p), R)
               if (mat_has_network(mat)) call rotate_voigt(blk%gp%statev(SV_NET:SV_NET + 5, p), R)
               if (rotq) blk%gp%statev(4:12, p) = reshape(matmul(R, reshape(blk%gp%statev(4:12, p), [3, 3])), [9])
               if (allocated(blk%gp%uax)) &
                  blk%gp%uax(1:9, p) = reshape(matmul(R, reshape(blk%gp%uax(1:9, p), [3, 3])), [9])
               sold(:, pp) = blk%gp%stress(:, p)
               if (.not. blk%del_all) blk%gp%active(p) = 1
               if (pfon) blk%gp%pf_de(p) = blk%pf_de(e)
            else
               call rotate_voigt(blk%stress(:, e), R)
               if (mat_has_network(mat)) call rotate_voigt(blk%statev(SV_NET:SV_NET + 5, e), R)
               if (rotq) blk%statev(4:12, e) = reshape(matmul(R, reshape(blk%statev(4:12, e), [3, 3])), [9])
               if (allocated(blk%uax)) blk%uax(1:9, e) = reshape(matmul(R, reshape(blk%uax(1:9, e), [3, 3])), [9])
               sold(:, pp) = blk%stress(:, e)
            end if
            rhop(pp) = mat%rho0*blk%vol0(e)/volm(k)
            thr0(pp) = 1
            if (pstress) thr0(pp) = blk%thr(e)
            xg = 0
            do a = 1, nn
               xg = xg + shp(a, g)*xc(:, a, k)
            end do
            xcp(:, pp) = xg; lchp(pp) = lchk
         end do
         trd(k) = trb
         trp(k) = trb  ! in-plane (and hoop) rate: power of the bulk viscosity (plane stress: trd + D33)
      end do

      ! --- Phase 2: constitutive law -------------------------------------------
      if (mat%eos%model /= EOS_NONE .and. .not. pstress) then  ! equation of state: density at the end of the step
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            vol = el2d_volume(blk%etype, blk%pmode, blk%thick, xc(:, :, k))
            if (vol > 0.0_dp) rhop(ng*(k - 1) + 1:ng*k) = mat%rho0*blk%vol0(e)/vol
         end do
      end if
      if (needF) then  ! deformation gradient at each point (F33: 1, r / r0 or thickness ratio)
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            do a = 1, nn
               xe0(:, a) = x0(:, blk%conn(a, e))
            end do
            call el2d_points(blk%etype, xe0, ng, shp0, b0, a0, r0)
            call el2d_points(blk%etype, xc(:, :, k), ng, shp, bg, ag, rg)
            rn0(1:ng) = matmul(xe0(1, 1:nn), shp0(1:nn, 1:ng))
            rnn(1:ng) = matmul(xc(1, 1:nn, k), shp(1:nn, 1:ng))
            do g = 1, ng
               pp = ng*(k - 1) + g
               Fp(:, :, pp) = 0
               if (a0(g) /= 0.0_dp) then
                  do a = 1, nn
                     Fp(1, 1, pp) = Fp(1, 1, pp) + xc(1, a, k)*b0(1, a, g)/a0(g)
                     Fp(1, 2, pp) = Fp(1, 2, pp) + xc(1, a, k)*b0(2, a, g)/a0(g)
                     Fp(2, 1, pp) = Fp(2, 1, pp) + xc(2, a, k)*b0(1, a, g)/a0(g)
                     Fp(2, 2, pp) = Fp(2, 2, pp) + xc(2, a, k)*b0(2, a, g)/a0(g)
                  end do
               else
                  Fp(1, 1, pp) = 1; Fp(2, 2, pp) = 1
               end if
               Fp(3, 3, pp) = 1
               if (axi .and. rn0(g) > 0.0_dp) Fp(3, 3, pp) = rnn(g)/rn0(g)
               if (pstress) Fp(3, 3, pp) = thr0(pp)
            end do
         end do
      end if
      do q1 = 1, np, NBLK
         nq = min(NBLK, np - q1 + 1)
         if (full) then
            call mat_points(blk%gp, mat, blk%pmode, p0 + q1, nq, dt, rhop(q1:q1 + nq - 1), deps(:, q1:q1 + nq - 1), &
                            Fp(:, :, q1:q1 + nq - 1), needF, xcp(:, q1:q1 + nq - 1), lchp(q1:q1 + nq - 1), &
                            thr0(q1:q1 + nq - 1))
         else
            call mat_points(blk, mat, blk%pmode, k1 + q1 - 1, nq, dt, rhop(q1:q1 + nq - 1), deps(:, q1:q1 + nq - 1), &
                            Fp(:, :, q1:q1 + nq - 1), needF, xcp(:, q1:q1 + nq - 1), lchp(q1:q1 + nq - 1), &
                            thr0(q1:q1 + nq - 1))
         end if
      end do
      if (pstress) then  ! thickness: mean thickness strain increment of the points
         do k = 1, n
            e = k1 + k - 1
            dth(k) = 0
            if (blk%active(e) == 0) cycle
            do g = 1, ng
               dth(k) = dth(k) + wgt(g, k)*deps(3, ng*(k - 1) + g)
            end do
            blk%thr(e) = blk%thr(e)*exp(dth(k))
            trd(k) = trd(k) + dth(k)/max(dt, tiny(1.0_dp))
         end do
      end if

      ! --- Phase 3: element state, failure, forces ------------------------------
      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            blk%stress(:, e) = 0
            if (stiff) blk%hgf(1:2, e) = 0
            cycle
         end if
         pp = ng*(k - 1)
         fail = .false.; nfp = 0
         if (full) then
            if (blk%del_all) then
               do g = 1, ng
                  p = p0 + pp + g
                  if (blk%gp%active(p) /= 0) then
                     if (mat_failed(mat, blk%gp%statev(:, p), blk%gp%stress(:, p), blk%skew)) blk%gp%active(p) = 0
                  end if
                  if (blk%gp%active(p) == 0) then
                     blk%gp%stress(:, p) = 0; nfp = nfp + 1
                  end if
               end do
               fail = nfp == ng
            else if (blk%split) then  ! node splitting: failed point -> split of its node pending (element kept)
               do g = 1, ng
                  p = p0 + pp + g
                  if (blk%sp_gp(p) /= 0) cycle
                  if (mat_failed(mat, blk%gp%statev(:, p), blk%gp%stress(:, p), blk%skew)) then
                     blk%sp_gp(p) = 2; blk%sp_pend = .true.
                  end if
               end do
            else
               do g = 1, ng
                  if (mat_failed(mat, blk%gp%statev(:, p0 + pp + g), blk%gp%stress(:, p0 + pp + g), blk%skew)) &
                     fail = .true.
               end do
            end if
            call avg_points(e, p0 + pp + 1, wgt(:, k))
         else
            fail = mat_failed(mat, blk%statev(:, e), blk%stress(:, e), blk%skew)
         end if
         if (fail) then
            if (allocated(blk%ero_st)) then
               blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
            end if
            call kill(e); nero = nero + 1
            cycle
         end if
         sa = 0; da = 0
         do g = 1, ng
            sa = sa + wgt(g, k)*sold(:, pp + g)
            da = da + wgt(g, k)*deps(:, pp + g)
         end do
         gk = 1
         if (pfon) then
            psv = 0
            do g = 1, ng
               if (full) then
                  if (blk%pf_drv > 0) then
                     psv = psv + wgt(g, k)*max(blk%gp%sdv(blk%pf_drv, p0 + pp + g), 0.0_dp)/mat%usr%us
                  else
                     psv = psv + wgt(g, k)*pf_drive(blk, blk%gp%stress(:, p0 + pp + g))
                  end if
               else
                  if (blk%pf_drv > 0) then
                     psv = max(blk%sdv(blk%pf_drv, e), 0.0_dp)/mat%usr%us
                  else
                     psv = pf_drive(blk, blk%stress(:, e))
                  end if
               end if
            end do
            if (blk%pf_var) then
               if (psv /= blk%pf_h(e)) then
                  blk%pf_h(e) = psv; blk%pf_chg = .true.
               end if
            else if (psv > blk%pf_h(e)) then
               blk%pf_h(e) = psv; blk%pf_chg = .true.
            end if
            gk = pf_gb(blk, blk%pf_de(e), e)
            if (blk%pf_dero > 0.0_dp .and. blk%pf_de(e) >= blk%pf_dero .and. blk%rm_to == 0) then
               call kill(e); nero = nero + 1
               cycle
            end if
         end if
         ! geometry at the end of the step
         thk = blk%thick
         if (pstress) thk = blk%thick*blk%thr(e)
         call el2d_points(blk%etype, xc(:, :, k), ng, shp, bg, ag, rg)
         rnn(1:ng) = matmul(xc(1, 1:nn, k), shp(1:nn, 1:ng))
         call point_weights(blk%pmode, ng, ag, rg, thk, wg)
         vol = sum(wg(1:ng)); area = sum(ag(1:ng))
         if (vol <= VOL_ERODE*blk%vol0(e) .or. minval(ag(1:ng)) <= 0.0_dp) then
            if (hasfail .or. blk%rm_to > 0) then
               call kill(e); nero = nero + 1
               cycle
            else if (vol <= 0.0_dp .or. minval(ag(1:ng)) <= 0.0_dp) then
               nneg = nneg + 1
               cycle
            end if
         end if
         rh = mat%rho0*blk%vol0(e)/vol
         if (mat%eos%model /= EOS_NONE) then
            c = sqrt(mat_wave_modulus_state(mat, rh, blk%statev(SV_ENER, e))/rh)
            if (allocated(blk%mwv)) then  ! network in parallel: measured tangent (stiffening near locking)
               blk%mwv(e) = eff_wave_modulus(sa, blk%stress(:, e), da, blk%mwv(e), c*c*rh)
               c = sqrt(blk%mwv(e)/rh)
            end if
         else if (allocated(blk%mwv)) then
            blk%mwv(e) = eff_wave_modulus(sa, blk%stress(:, e), da, blk%mwv(e), wmod)
            c = sqrt(blk%mwv(e)/rh)
         else
            c = sqrt(wmod/rh)
         end if
         if (allocated(blk%rm_ms)) c = c/sqrt(blk%rm_ms(e))  ! element created by remeshing: added mass
         le = el2d_char_length(blk%etype, xc(:, :, k), area)
         q = bulk_viscosity(rh, c, le, trd(k), ctrl%bv1, ctrl%bv2)
         do g = 1, ng
            p = p0 + pp + g
            if (full) then
               if (pfon) then
                  if (blk%pf_udeg) then
                     call pf_stress(mat, blk%gp, p, blk%pf_de(e), blk%gp%stress(:, p), sn(:, g), gdum)
                     call pf_stress(mat, blk%gp, p, blk%pf_dp(e), sold(:, pp + g), sdp, gdum)
                     sold(:, pp + g) = sdp
                  else
                     sn(:, g) = pf_degrade(blk%gp%stress(:, p), gk, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
                     sold(:, pp + g) = pf_degrade(sold(:, pp + g), blk%pf_gp(e), blk%pf_split, blk%pf_bk, &
                                                  blk%pf_gm, blk%pf_gst)
                  end if
               else
                  sn(:, g) = blk%gp%stress(:, p)
               end if
            else
               if (pfon) then
                  if (blk%pf_udeg) then
                     call pf_stress(mat, blk, e, blk%pf_de(e), blk%stress(:, e), sn(:, g), gk)
                     call pf_stress(mat, blk, e, blk%pf_dp(e), sold(:, pp + g), sdp, gdum)
                     sold(:, pp + g) = sdp
                  else
                     sn(:, g) = pf_degrade(blk%stress(:, e), gk, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
                     sold(:, pp + g) = pf_degrade(sold(:, pp + g), blk%pf_gp(e), blk%pf_split, blk%pf_bk, &
                                                  blk%pf_gm, blk%pf_gst)
                  end if
               else
                  sn(:, g) = blk%stress(:, e)
               end if
            end if
         end do
         if (pfon) then
            if (blk%pf_udeg) then
               blk%pf_dp(e) = blk%pf_de(e)
               blk%pf_sd(:, e) = matmul(sn(:, 1:ng), wgt(1:ng, k))
            end if
            blk%pf_gp(e) = gk
         end if
         ! fully integrated quadrilateral (2 x 2 points): highest frequency 2 sqrt(2 K2/rho)/l_e of the square element,
         ! K2 = lambda + mu (in-plane bulk modulus), above 2 c_d/l_e as soon as nu > 0 (plain 2 x 2 square, plane strain:
         ! dt_crit = l_e/c_d sqrt((lambda + 2 mu)/(2 (lambda + mu))) = 0.89 l_e/c_d at nu = 0.2, 0.74 at 0.45; plane
         ! stress below): c of the step = c_d sqrt(2 (1 - G/M)) bounded to [1, 2] (as the C3D8: sqrt(3K/M))
         if (full) then
            cdt = c*sqrt(min(max(2.0_dp*(1.0_dp - merge(mat%el%G/(rh*c*c), 0.0_dp, &
                                                       mat%el%G > 0.0_dp .and. rh*c*c > 0.0_dp)), 1.0_dp), 2.0_dp))
         else
            cdt = c
         end if
         blk%edt(e) = crit_dt(le, cdt, trd(k), ctrl%bv1, ctrl%bv2)
         jcm = 1
         if (blk%ero_jc > 0.0_dp .and. nn == 4) then  ! shape: minimum normalised corner sine (quadrilateral)
            jcm = huge(1.0_dp)
            do a = 1, 4
               ed1 = xc(1:2, mod(a, 4) + 1, k) - xc(1:2, a, k)
               ed2 = xc(1:2, mod(a + 2, 4) + 1, k) - xc(1:2, a, k)
               jcm = min(jcm, (ed1(1)*ed2(2) - ed1(2)*ed2(1))/max(norm2(ed1)*norm2(ed2), tiny(1.0_dp)))
            end do
            if (blk%dt_jc0(e) <= 0.0_sp) blk%dt_jc0(e) = real(max(jcm, 1.0e-6_dp), sp)
            jcm = jcm/blk%dt_jc0(e)
         end if
         if (erosion_check(blk, e, dt, le, c, vol/blk%vol0(e), blk%stress(:, e), jcm) > 0) then
            call kill(e); nero = nero + 1
            cycle
         end if
         if (pstress .and. pfon) then  ! plane stress: sigma_33 = 0 (the split of the degradation may leave a sigma_33
            sn(3, 1:ng) = 0; sold(3, pp + 1:pp + ng) = 0  ! that would work on the thickness strain: spurious energy)
         end if
         do g = 1, ng
            eint = eint + 0.5_dp*wgt(g, k)*volm(k)*( sum((sold(1:3, pp + g) + sn(1:3, g))*deps(1:3, pp + g)) &
                                       + 2.0_dp*sum((sold(4:6, pp + g) + sn(4:6, g))*deps(4:6, pp + g)) )
         end do
         evis = evis - q*trp(k)*dt*vol
         if (mat%eos%model == EOS_GRUNEISEN) then  ! shock heating: work of the bulk viscosity
            if (full) then
               do g = 1, ng
                  blk%gp%statev(SV_ENER, p0 + pp + g) = blk%gp%statev(SV_ENER, p0 + pp + g) &
                                                         - q*trp(k)*dt*vol/blk%vol0(e)
               end do
            else
               blk%statev(SV_ENER, e) = blk%statev(SV_ENER, e) - q*trp(k)*dt*vol/blk%vol0(e)
            end if
         end if
         dtmin = min(dtmin, blk%edt(e))

         ! forces: stress at the points (deviatoric part when B-bar), element mean volumetric stress on the exact volume
         ! gradient, bulk viscosity
         f = 0; pbar = 0
         do g = 1, ng
            s = sn(:, g)
            if (bbar) then
               pg = (s(1) + s(2) + merge(s(3), 0.0_dp, axi))/ndv
               pbar = pbar + wg(g)*pg
               s(1) = s(1) - pg; s(2) = s(2) - pg
               if (axi) s(3) = s(3) - pg
            else  ! bulk viscosity on the in-plane (and hoop) normal stresses
               s(1) = s(1) - q; s(2) = s(2) - q
               if (axi) s(3) = s(3) - q
            end if
            call add_point_forces(g, s, wg(g), 1.0_dp)
         end do
         if (bbar) then
            pbar = pbar/vol - q
            s = 0; s(1) = pbar; s(2) = pbar
            if (axi) s(3) = pbar
            do g = 1, ng
               call add_point_forces(g, s, wg(g), 1.0_dp)
            end do
         end if
         ! hourglass of the one-point quadrilateral: gamma = Gamma - (Gamma . x) b / A, q = v . gamma
         if (blk%etype == ETYPE_QUAD4R .and. blk%hg_type /= HG_NONE) then
            darea = max(area, tiny(1.0_dp))
            hx = [dot_product(GAM2, xc(1, 1:4, k)), dot_product(GAM2, xc(2, 1:4, k))]/darea
            do a = 1, 4
               hgam(a) = GAM2(a) - (hx(1)*bg(1, a, 1) + hx(2)*bg(2, a, 1))
            end do
            hq = [dot_product(vc(1, 1:4, k), hgam), dot_product(vc(2, 1:4, k), hgam)]
            hgc = 0; kap = 0
            if (visc) then
               hgc = blk%qhv*rh*c*vol/sqrt(darea)/2.0_dp
               if (dt > 0.0_dp) then  ! stability of the explicit damper (as the C3D8R)
                  minv = 0
                  do a = 1, 4
                     minv = minv + 1.0_dp/max(mass(blk%conn(a, e)), 0.25_dp*mat%rho0*blk%vol0(e))
                  end do
                  hgc = min(hgc, 0.5_dp/(dt*minv))
               end if
               ehg = ehg + dt*hgc*sum(hq**2)
            end if
            hf = 0
            if (stiff) then  ! accumulated elastic forces, rotated with the element
               kap = blk%qhs*wmod*(vol/darea)*sum(bg(:, 1:4, 1)**2)/(2.0_dp*darea)*gk
               hf = matmul(rt(:, :, k), blk%hgf(1:2, e))
               blk%hgf(1:2, e) = hf + kap*hq*dt
               ehg = ehg + 0.5_dp*dot_product(hf + blk%hgf(1:2, e), hq)*dt
               hf = blk%hgf(1:2, e)
            end if
            do a = 1, 4
               f(:, a) = f(:, a) + (hgc*hq + hf)*hgam(a)
            end do
         end if
         do a = 1, nn
            nd = blk%conn(a, e)
            fint(1, nd) = fint(1, nd) + f(1, a)
            fint(2, nd) = fint(2, nd) + f(2, a)
         end do
      end do

   contains

      !> Velocity gradient at the point g (mid-step geometry: shp, bg, ag, rg of the caller): in-plane part, hoop rate
      !> v_r / r (axisymmetric).
      subroutine point_L(gg, Lg)
         integer, intent(in) :: gg
         real(dp), intent(out) :: Lg(3, 3)
         integer :: aa
         real(dp) :: vr
         Lg = 0
         if (ag(gg) == 0.0_dp) return
         vr = 0
         do aa = 1, nn
            Lg(1, 1) = Lg(1, 1) + vc(1, aa, k)*bg(1, aa, gg)
            Lg(1, 2) = Lg(1, 2) + vc(1, aa, k)*bg(2, aa, gg)
            Lg(2, 1) = Lg(2, 1) + vc(2, aa, k)*bg(1, aa, gg)
            Lg(2, 2) = Lg(2, 2) + vc(2, aa, k)*bg(2, aa, gg)
            vr = vr + shp(aa, gg)*vc(1, aa, k)
         end do
         Lg(1:2, 1:2) = Lg(1:2, 1:2)/ag(gg)
         if (axi .and. rnn(gg) > 0.0_dp) Lg(3, 3) = vr/rnn(gg)
      end subroutine point_L

      !> Forces of the stress ss at the point gg of weight ww (end-of-step geometry), scaled by sc.
      subroutine add_point_forces(gg, ss, ww, sc)
         integer, intent(in) :: gg
         real(dp), intent(in) :: ss(6), ww, sc
         integer :: aa
         real(dp) :: wa
         if (ag(gg) == 0.0_dp) return
         wa = sc*ww/ag(gg)
         do aa = 1, nn
            f(1, aa) = f(1, aa) + wa*(ss(1)*bg(1, aa, gg) + ss(4)*bg(2, aa, gg))
            f(2, aa) = f(2, aa) + wa*(ss(4)*bg(1, aa, gg) + ss(2)*bg(2, aa, gg))
            if (axi .and. rnn(gg) > 0.0_dp) f(1, aa) = f(1, aa) + sc*ww*ss(3)*shp(aa, gg)/rnn(gg)
         end do
      end subroutine add_point_forces

      !> Element state = weighted average of its points (fully integrated quadrilateral).
      subroutine avg_points(ee, pa, w)
         integer, intent(in) :: ee, pa
         real(dp), intent(in) :: w(4)
         integer :: gg
         blk%stress(:, ee) = 0; blk%statev(:, ee) = 0
         do gg = 1, NGP4
            blk%stress(:, ee) = blk%stress(:, ee) + w(gg)*blk%gp%stress(:, pa + gg - 1)
            blk%statev(:, ee) = blk%statev(:, ee) + w(gg)*blk%gp%statev(:, pa + gg - 1)
         end do
         if (rotq) blk%statev(4:12, ee) = blk%gp%statev(4:12, pa)
         if (mat%usr%on) blk%statev(4, ee) = maxval(blk%gp%statev(4, pa:pa + NGP4 - 1))
         if (allocated(blk%sdv) .and. allocated(blk%gp%sdv)) then
            blk%sdv(:, ee) = 0; blk%uen(:, ee) = 0; blk%fold(:, ee) = 0; blk%uold(:, ee) = 0
            do gg = 1, NGP4
               blk%sdv(:, ee) = blk%sdv(:, ee) + w(gg)*blk%gp%sdv(:, pa + gg - 1)
               blk%uen(:, ee) = blk%uen(:, ee) + w(gg)*blk%gp%uen(:, pa + gg - 1)
               blk%fold(:, ee) = blk%fold(:, ee) + w(gg)*blk%gp%fold(:, pa + gg - 1)
               blk%uold(:, ee) = blk%uold(:, ee) + w(gg)*blk%gp%uold(:, pa + gg - 1)
            end do
         end if
         if (allocated(blk%uax) .and. allocated(blk%gp%uax)) blk%uax(:, ee) = blk%gp%uax(:, pa)
      end subroutine avg_points

      !> Element ee eroded: stresses (and point stresses) set to zero.
      subroutine kill(ee)
         integer, intent(in) :: ee
         integer :: gg
         blk%active(ee) = 0; blk%stress(:, ee) = 0
         if (stiff) blk%hgf(1:2, ee) = 0
         if (full) then
            do gg = 1, NGP4
               blk%gp%stress(:, NGP4*(ee - 1) + gg) = 0
               blk%gp%active(NGP4*(ee - 1) + gg) = 0
            end do
         end if
      end subroutine kill
   end subroutine el2d_chunk

end module cobra_el2d

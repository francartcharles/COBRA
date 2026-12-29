!> 8-node hexahedron with full integration, 2 x 2 x 2 Gauss points (C3D8 equivalent).
!>
!> - Every integration point carries its own material state (stress, state variables, VUMAT SDVs...), stored in the
!>   companion "point block" blk%gp (point g of element e at index NGP8*(e-1) + g). The per-element arrays of the
!>   block hold the volume-weighted average of the points: outputs, erosion criteria, phase-field driving energy,
!>   conversion to SPH particles and remeshing read the element average.
!> - Selective reduced integration of the volumetric part (B-bar, Hughes 1980): at each point, the volumetric strain
!>   rate is replaced by the element average (exact volume rate of the trilinear hexahedron), the deviatoric part is
!>   integrated with the 8 points. The internal forces are
!>       f_a = sum_g V_g s_g . grad N_a(g) + p_bar b_a,     b_a = dV/dx_a,  p_bar = sum_g V_g p_g / V,
!>   with s_g the deviatoric stress of point g. No volumetric locking (plasticity, nearly incompressible materials,
!>   equations of state) and no zero-energy mode: no hourglass control is needed. Like any fully integrated linear
!>   element, it is stiff in bending (parasitic shear): several elements through the thickness are required.
!>   COBRA_C3D8_BBAR=0: plain full integration of the whole strain (diagnostic only, locks in plasticity).
!> - Hyperelastic laws / VUMATs: F-bar at each point, F_g <- (J_bar / J_g)^(1/3) F_g, J_bar = V / V0.
!> - Material failure: by default the element is deleted as soon as one of its points has failed. With the block
!>   option del_all (part "point_deletion": "all"), a failed point is deactivated instead (zero stress, state frozen:
!>   VUMAT results no longer stored) and the element is deleted when its 8 points have failed.
!> - The critical time step uses the characteristic length of the C3D8R (V / area of the largest face): the highest
!>   frequency of the fully integrated element is within about 1 % of that of the one-point element.
!>
!> Local numbering: same as the C3D8R (nodes 1-4 lower face, 5-8 upper face).
module cobra_hex8
   use cobra_kinds
   use cobra_material
   use cobra_model, only: block_t, control_t
   use cobra_kinematics
   use cobra_vumat
   use cobra_erosion
   use cobra_hex8r, only: hex_char_length, GAM0
   use cobra_phasefield, only: pf_drive, pf_gb, pf_degrade
   implicit none
   private
   public :: hex8_grad, hex8_setup, hex8_chunk, hex8_bcast
   logical, public :: hex8_bbar = .true.  !< selective (B-bar) volumetric integration (COBRA_C3D8_BBAR=0: off)

   !> Natural coordinates of the nodes; Gauss point g lies at (XI(g), ETA(g), ZET(g)) / sqrt(3), next to node g.
   real(dp), parameter :: XI(8)  = [-1._dp, 1._dp, 1._dp, -1._dp, -1._dp, 1._dp, 1._dp, -1._dp]
   real(dp), parameter :: ETA(8) = [-1._dp, -1._dp, 1._dp, 1._dp, -1._dp, -1._dp, 1._dp, 1._dp]
   real(dp), parameter :: ZET(8) = [-1._dp, -1._dp, -1._dp, -1._dp, 1._dp, 1._dp, 1._dp, 1._dp]
   !> Edge neighbours of each corner (right-handed frame), for the corner Jacobians
   integer, parameter :: NB(3, 8) = reshape([2, 4, 5, 3, 1, 6, 4, 2, 7, 1, 3, 8, 8, 6, 1, 5, 7, 2, &
                                             6, 8, 3, 7, 5, 4], [3, 8])

contains

   !> Adjugate A = det(J) J^-1 and determinant of a 3x3 matrix (defined even for a singular or inverted J).
   pure subroutine adj3(J, A, det)
      real(dp), intent(in)  :: J(3, 3)
      real(dp), intent(out) :: A(3, 3), det
      A(1, 1) =   J(2, 2)*J(3, 3) - J(2, 3)*J(3, 2)
      A(1, 2) = -(J(1, 2)*J(3, 3) - J(1, 3)*J(3, 2))
      A(1, 3) =   J(1, 2)*J(2, 3) - J(1, 3)*J(2, 2)
      A(2, 1) = -(J(2, 1)*J(3, 3) - J(2, 3)*J(3, 1))
      A(2, 2) =   J(1, 1)*J(3, 3) - J(1, 3)*J(3, 1)
      A(2, 3) = -(J(1, 1)*J(2, 3) - J(1, 3)*J(2, 1))
      A(3, 1) =   J(2, 1)*J(3, 2) - J(2, 2)*J(3, 1)
      A(3, 2) = -(J(1, 1)*J(3, 2) - J(1, 2)*J(3, 1))
      A(3, 3) =   J(1, 1)*J(2, 2) - J(1, 2)*J(2, 1)
      det = J(1, 1)*A(1, 1) + J(1, 2)*A(2, 1) + J(1, 3)*A(3, 1)
   end subroutine adj3

   !> Gradients of the shape functions at the 8 Gauss points, weighted by the Jacobian (unit Gauss weights):
   !> bg(:, a, g) = det J_g grad N_a(g) = dV_g / dx_a, dj(g) = det J_g = volume of point g. sum_g bg(:, a, g) = b_a
   !> (exact dV/dx_a of the trilinear hexahedron) and sum_g dj(g) = V.
   pure subroutine hex8_grad(x, bg, dj)
      real(dp), intent(in)  :: x(3, 8)
      real(dp), intent(out) :: bg(3, 8, NGP8), dj(NGP8)
      real(dp) :: gq, s(3), dn(8, 3), Jm(3, 3), Aj(3, 3)
      integer :: ig, a
      gq = 1.0_dp/sqrt(3.0_dp)
      do ig = 1, NGP8
         s = [XI(ig), ETA(ig), ZET(ig)]*gq
         do a = 1, 8
            dn(a, 1) = 0.125_dp*XI(a)*(1.0_dp + ETA(a)*s(2))*(1.0_dp + ZET(a)*s(3))
            dn(a, 2) = 0.125_dp*ETA(a)*(1.0_dp + XI(a)*s(1))*(1.0_dp + ZET(a)*s(3))
            dn(a, 3) = 0.125_dp*ZET(a)*(1.0_dp + XI(a)*s(1))*(1.0_dp + ETA(a)*s(2))
         end do
         Jm = matmul(x, dn)  ! Jm(i, j) = dx_i / dxi_j
         call adj3(Jm, Aj, dj(ig))
         bg(:, :, ig) = transpose(matmul(dn, Aj))  ! det J dN_a/dx_i = sum_j dN_a/dxi_j adj(J)(j, i)
      end do
   end subroutine hex8_grad

   !> Shape function values N_a at the Gauss point g.
   pure real(dp) function nshape(a, g)
      integer, intent(in) :: a, g
      real(dp) :: gq
      gq = 1.0_dp/sqrt(3.0_dp)
      nshape = 0.125_dp*(1.0_dp + XI(a)*XI(g)*gq)*(1.0_dp + ETA(a)*ETA(g)*gq)*(1.0_dp + ZET(a)*ZET(g)*gq)
   end function nshape

   !> Creates the point block of a C3D8 block: the initial element state (stresses, state variables, initial
   !> temperature, material axes, VUMAT arrays) is copied to its 8 integration points. Called once, after the
   !> initialisation of the element state and of the phase field (setup_model).
   subroutine hex8_setup(blk)
      type(block_t), intent(inout) :: blk
      integer :: e, g, p, np
      if (associated(blk%gp)) return
      allocate(blk%gp)
      np = NGP8*blk%nel
      if (blk%split) allocate(blk%sp_gp(np), source=0)  ! node splitting: state of the points
      associate (gp => blk%gp)
         gp%etype = ETYPE_C3D8; gp%nnpe = 8; gp%nel = np; gp%matid = blk%matid
         gp%id = blk%id; gp%name = blk%name; gp%skew = blk%skew
         ! phase-field settings read by the VUMAT bridge and by the user degradation (vudegrade)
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
            do g = 1, NGP8
               p = NGP8*(e - 1) + g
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
   end subroutine hex8_setup

   !> Copies the stress of element e (modified outside the element routine, e.g. stiffness restored after a crack
   !> insertion) to its integration points.
   subroutine hex8_bcast(blk, e)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: e
      integer :: g
      if (.not. associated(blk%gp)) return
      do g = 1, NGP8
         blk%gp%stress(:, NGP8*(e - 1) + g) = blk%stress(:, e)
      end do
   end subroutine hex8_bcast

   !> Element state = volume-weighted average of its integration points (pa: index of its first point, w: weights).
   !> Material axes (orthotropic built-in law, VUMAT orientation): those of the first point; VUMAT deletion flag:
   !> maximum of the points.
   subroutine hex8_avg(blk, mat, e, pa, w)
      type(block_t), intent(inout) :: blk
      type(material_t), intent(in) :: mat
      integer, intent(in) :: e, pa
      real(dp), intent(in) :: w(NGP8)
      integer :: g
      blk%stress(:, e) = 0; blk%statev(:, e) = 0
      do g = 1, NGP8
         blk%stress(:, e) = blk%stress(:, e) + w(g)*blk%gp%stress(:, pa + g - 1)
         blk%statev(:, e) = blk%statev(:, e) + w(g)*blk%gp%statev(:, pa + g - 1)
      end do
      if (mat_is_ortho(mat)) blk%statev(4:12, e) = blk%gp%statev(4:12, pa)
      if (mat%usr%on) blk%statev(4, e) = maxval(blk%gp%statev(4, pa:pa + NGP8 - 1))
      if (allocated(blk%sdv) .and. allocated(blk%gp%sdv)) then
         blk%sdv(:, e) = 0; blk%uen(:, e) = 0; blk%fold(:, e) = 0; blk%uold(:, e) = 0
         do g = 1, NGP8
            blk%sdv(:, e) = blk%sdv(:, e) + w(g)*blk%gp%sdv(:, pa + g - 1)
            blk%uen(:, e) = blk%uen(:, e) + w(g)*blk%gp%uen(:, pa + g - 1)
            blk%fold(:, e) = blk%fold(:, e) + w(g)*blk%gp%fold(:, pa + g - 1)
            blk%uold(:, e) = blk%uold(:, e) + w(g)*blk%gp%uold(:, pa + g - 1)
         end do
      end if
      if (allocated(blk%uax) .and. allocated(blk%gp%uax)) blk%uax(:, e) = blk%gp%uax(:, pa)
   end subroutine hex8_avg

   !> Removes element e (erosion): element and point stresses set to zero.
   subroutine hex8_kill(blk, e)
      type(block_t), intent(inout) :: blk
      integer, intent(in) :: e
      integer :: g
      blk%active(e) = 0; blk%stress(:, e) = 0
      do g = 1, NGP8
         blk%gp%stress(:, NGP8*(e - 1) + g) = 0
         blk%gp%active(NGP8*(e - 1) + g) = 0
      end do
   end subroutine hex8_kill

   !> Internal forces of a chunk of C3D8 elements (elements k1..k2 of the block, same colour): strain increments and
   !> rotations at the 8 points (B-bar), material update of the points (built-in law or VUMAT), point failure ->
   !> element erosion, phase-field degradation, forces, energies, critical time step and geometric erosion.
   !> On input: u = u^{n+1}, v = v^{n+1/2}. The forces are added to fint.
   subroutine hex8_chunk(blk, mat, ctrl, x0, u, v, fint, k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, mass)
      type(block_t),    intent(inout) :: blk
      type(material_t), intent(in)    :: mat
      type(control_t),  intent(in)    :: ctrl
      real(dp), intent(in)    :: x0(3, *), u(3, *), v(3, *)
      real(dp), intent(inout) :: fint(3, *)
      integer,  intent(in)    :: k1, k2
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, ehg, evis, dtmin
      integer,  intent(inout) :: nneg, nero
      real(dp), intent(in)    :: mass(*)  !< nodal masses (stability limit of the hourglass of partly failed elements)

      integer, parameter :: NPMAX = NGP8*NBLK
      real(dp) :: xc(3, 8, NBLK), vc(3, 8, NBLK), wgt(NGP8, NBLK), volm(NBLK), trd(NBLK)
      real(dp) :: bge(3, 8, NGP8, NBLK), dje(NGP8, NBLK)
      real(dp) :: deps(6, NPMAX), sold(6, NPMAX), rhop(NPMAX), Fp(3, 3, NPMAX), xcp(3, NPMAX), lchp(NPMAX)
      real(dp) :: xm(3, 8), x0e(3, 8), bg(3, 8, NGP8), dj(NGP8), bv(3, 8), Lb(3, 3), Lg(3, 3), R(3, 3)
      real(dp) :: sn(6, NGP8), s(6), f(3, 8), sa(6), da(6), vol, v0, rh, c, cdt, le, q, pdc, wmod, trb, tr, tdum
      real(dp) :: gk, psv, sdp(6), gdum, pg, pbar, jg, jbar, jcm, ed(3, 3), lch, xg(3)
      real(dp) :: hgc, minv, hgam(8), hq(3), xh(3)
      logical  :: needF, rotq, hasfail, pfon, fail, bbar
      integer  :: n, np, p0, k, e, a, g, p, pp, nd, i, j, q1, nq, nfp

      n = k2 - k1 + 1
      np = NGP8*n
      p0 = NGP8*(k1 - 1)  ! point index of the chunk = p0 + local point index
      wmod = mat_wave_modulus(mat)
      needF = mat_needs_F(mat)
      rotq = mat_is_ortho(mat)
      hasfail = mat_has_failure(mat)
      pfon = blk%pf_on
      bbar = hex8_bbar

      ! --- Phase 1: kinematics at mid-step, rotation of the point stresses ----
      do k = 1, n
         e = k1 + k - 1
         do a = 1, 8
            nd = blk%conn(a, e)
            vc(:, a, k) = v(:, nd)
            xc(:, a, k) = x0(:, nd) + u(:, nd)
         end do
         if (blk%active(e) == 0) then  ! eroded element: no more contribution
            do g = 1, NGP8
               pp = NGP8*(k - 1) + g
               deps(:, pp) = 0; sold(:, pp) = 0; rhop(pp) = mat%rho0
               Fp(:, :, pp) = 0; Fp(1, 1, pp) = 1; Fp(2, 2, pp) = 1; Fp(3, 3, pp) = 1
               xcp(:, pp) = 0; lchp(pp) = 1
               blk%gp%stress(:, p0 + pp) = 0; blk%gp%active(p0 + pp) = 0
            end do
            blk%stress(:, e) = 0; volm(k) = 1; trd(k) = 0; wgt(:, k) = 1.0_dp/NGP8
            bge(:, :, :, k) = 0; dje(:, k) = 1
            cycle
         end if
         xm = xc(:, :, k) - 0.5_dp*dt*vc(:, :, k)
         call hex8_grad(xm, bg, dj)
         volm(k) = sum(dj)
         bv = sum(bg, dim=3)  ! dV/dx_a of the element
         Lb = 0; trb = 0
         if (volm(k) > 0.0_dp) then
            Lb = matmul(vc(:, :, k), transpose(bv))/volm(k)
            trb = Lb(1, 1) + Lb(2, 2) + Lb(3, 3)
            wgt(:, k) = dj/volm(k)
         else
            wgt(:, k) = 1.0_dp/NGP8
         end if
         trd(k) = trb
         lch = abs(volm(k))**(1.0_dp/3.0_dp)
         do g = 1, NGP8
            pp = NGP8*(k - 1) + g
            p = p0 + pp
            if (dj(g) > 0.0_dp) then
               Lg = matmul(vc(:, :, k), transpose(bg(:, :, g)))/dj(g)
            else  ! inverted point (element handled at the end of the step): uniform gradient
               Lg = Lb
            end if
            if (bbar) then  ! volumetric rate of the element (selective integration)
               tr = Lg(1, 1) + Lg(2, 2) + Lg(3, 3)
               do i = 1, 3
                  Lg(i, i) = Lg(i, i) + (trb - tr)/3.0_dp
               end do
            end if
            call strain_increment_and_rotation(Lg, dt, deps(:, pp), R, tdum)
            call rotate_voigt(blk%gp%stress(:, p), R)
            if (mat_has_network(mat)) call rotate_voigt(blk%gp%statev(SV_NET:SV_NET + 5, p), R)
            if (rotq) blk%gp%statev(4:12, p) = reshape(matmul(R, reshape(blk%gp%statev(4:12, p), [3, 3])), [9])
            if (allocated(blk%gp%uax)) &
               blk%gp%uax(1:9, p) = reshape(matmul(R, reshape(blk%gp%uax(1:9, p), [3, 3])), [9])
            sold(:, pp) = blk%gp%stress(:, p)
            rhop(pp) = mat%rho0*blk%vol0(e)/volm(k)
            if (.not. blk%del_all) blk%gp%active(p) = 1  ! (del_all: a failed point stays inactive)
            if (pfon) blk%gp%pf_de(p) = blk%pf_de(e)
            xg = 0
            do a = 1, 8
               xg = xg + nshape(a, g)*xc(:, a, k)
            end do
            xcp(:, pp) = xg; lchp(pp) = lch
         end do
         ! geometry at the end of the step (forces, volume, density of the equations of state)
         call hex8_grad(xc(:, :, k), bge(:, :, :, k), dje(:, k))
      end do

      ! --- Phase 2: constitutive law of all the points of the chunk ------------
      if (mat%eos%model /= EOS_NONE) then  ! equation of state: density at the END of the step
         do k = 1, n
            e = k1 + k - 1
            vol = sum(dje(:, k))
            if (blk%active(e) == 1 .and. vol > 0.0_dp) rhop(NGP8*(k - 1) + 1:NGP8*k) = mat%rho0*blk%vol0(e)/vol
         end do
      end if
      if (needF) then  ! deformation gradient at each point (F-bar)
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            do a = 1, 8
               x0e(:, a) = x0(:, blk%conn(a, e))
            end do
            call hex8_grad(x0e, bg, dj)
            v0 = sum(dj)
            jbar = sum(dje(:, k))/v0
            bv = sum(bg, dim=3)
            do g = 1, NGP8
               pp = NGP8*(k - 1) + g
               if (dj(g) > 0.0_dp) then
                  Fp(:, :, pp) = matmul(xc(:, :, k), transpose(bg(:, :, g)))/dj(g)
               else  ! (degenerate initial point: mean gradient of the element)
                  Fp(:, :, pp) = matmul(xc(:, :, k), transpose(bv))/v0
               end if
               if (bbar) then
                  jg = Fp(1, 1, pp)*(Fp(2, 2, pp)*Fp(3, 3, pp) - Fp(2, 3, pp)*Fp(3, 2, pp)) &
                     - Fp(1, 2, pp)*(Fp(2, 1, pp)*Fp(3, 3, pp) - Fp(2, 3, pp)*Fp(3, 1, pp)) &
                     + Fp(1, 3, pp)*(Fp(2, 1, pp)*Fp(3, 2, pp) - Fp(2, 2, pp)*Fp(3, 1, pp))
                  if (jg > 0.0_dp .and. jbar > 0.0_dp) Fp(:, :, pp) = Fp(:, :, pp)*(jbar/jg)**(1.0_dp/3.0_dp)
               end if
            end do
         end do
      end if
      ! (the laws and the VUMAT bridge work on packets of at most NBLK points)
      do q1 = 1, np, NBLK
         nq = min(NBLK, np - q1 + 1)
         if (needF) then
            if (mat%usr%on) then  ! VUMAT material
               call vumat_chunk(mat, blk%gp, p0 + q1, nq, dt, rhop(q1:q1 + nq - 1), deps(:, q1:q1 + nq - 1), &
                                Fp(:, :, q1:q1 + nq - 1), xcp(:, q1:q1 + nq - 1), lchp(q1:q1 + nq - 1))
            else
               call mat_update(mat, nq, dt, rhop(q1:q1 + nq - 1), deps(:, q1:q1 + nq - 1), &
                               blk%gp%stress(:, p0 + q1:p0 + q1 + nq - 1), blk%gp%statev(:, p0 + q1:p0 + q1 + nq - 1), &
                               Fp(:, :, q1:q1 + nq - 1), skew=blk%skew, lch=lchp(q1:q1 + nq - 1))
            end if
         else
            call mat_update(mat, nq, dt, rhop(q1:q1 + nq - 1), deps(:, q1:q1 + nq - 1), &
                            blk%gp%stress(:, p0 + q1:p0 + q1 + nq - 1), blk%gp%statev(:, p0 + q1:p0 + q1 + nq - 1), &
                            skew=blk%skew, lch=lchp(q1:q1 + nq - 1))
         end if
      end do

      ! --- Phase 3: element state, failure, forces ----------------------------
      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            blk%stress(:, e) = 0
            cycle
         end if
         pp = NGP8*(k - 1)  ! local index of the point before the first one of the element
         fail = .false.; nfp = 0
         if (blk%del_all) then  ! failed point: no more stress, frozen state; element deleted when all have failed
            nfp = 0
            do g = 1, NGP8
               p = p0 + pp + g
               if (blk%gp%active(p) /= 0) then
                  if (mat_failed(mat, blk%gp%statev(:, p), blk%gp%stress(:, p), blk%skew)) blk%gp%active(p) = 0
               end if
               if (blk%gp%active(p) == 0) then
                  blk%gp%stress(:, p) = 0; nfp = nfp + 1
               end if
            end do
            fail = nfp == NGP8
         else if (blk%split) then  ! node splitting: failed point -> split of its node pending (element kept)
            do g = 1, NGP8
               p = p0 + pp + g
               if (blk%sp_gp(p) /= 0) cycle
               if (mat_failed(mat, blk%gp%statev(:, p), blk%gp%stress(:, p), blk%skew)) then
                  blk%sp_gp(p) = 2; blk%sp_pend = .true.
               end if
            end do
         else
            do g = 1, NGP8
               if (mat_failed(mat, blk%gp%statev(:, p0 + pp + g), blk%gp%stress(:, p0 + pp + g), blk%skew)) fail = .true.
            end do
         end if
         call hex8_avg(blk, mat, e, p0 + pp + 1, wgt(:, k))
         if (fail) then  ! material failure at one point: element eroded
            if (allocated(blk%ero_st)) then  ! stress at failure (residual SPH particle)
               blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
            end if
            call hex8_kill(blk, e); nero = nero + 1
            cycle
         end if
         ! mean old stress and strain increment of the element (effective modulus, tangent quantities)
         sa = 0; da = 0
         do g = 1, NGP8
            sa = sa + wgt(g, k)*sold(:, pp + g)
            da = da + wgt(g, k)*deps(:, pp + g)
         end do
         gk = 1
         if (pfon) then  ! phase-field: driving energy (mean of the points), degradation
            psv = 0
            do g = 1, NGP8
               if (blk%pf_drv > 0) then  ! driving energy computed by the VUMAT (SDV)
                  psv = psv + wgt(g, k)*max(blk%gp%sdv(blk%pf_drv, p0 + pp + g), 0.0_dp)/mat%usr%us
               else
                  psv = psv + wgt(g, k)*pf_drive(blk, blk%gp%stress(:, p0 + pp + g))
               end if
            end do
            if (blk%pf_var) then  ! variational: current energy (irreversibility d >= d_n)
               if (psv /= blk%pf_h(e)) then
                  blk%pf_h(e) = psv; blk%pf_chg = .true.
               end if
            else if (psv > blk%pf_h(e)) then  ! history variable H = max psi+
               blk%pf_h(e) = psv; blk%pf_chg = .true.  ! (concurrent write without consequence)
            end if
            gk = pf_gb(blk, blk%pf_de(e), e)
            if (blk%pf_dero > 0.0_dp .and. blk%pf_de(e) >= blk%pf_dero .and. blk%rm_to == 0) then
               call hex8_kill(blk, e); nero = nero + 1
               cycle
            end if
         end if
         vol = sum(dje(:, k))
         if (vol <= VOL_ERODE*blk%vol0(e) .or. minval(dje(:, k)) <= 0.0_dp) then
            if (hasfail .or. blk%rm_to > 0) then  ! crushed / inverted element of a material with failure: deleted
               call hex8_kill(blk, e); nero = nero + 1
               cycle
            else if (vol <= 0.0_dp .or. minval(dje(:, k)) <= 0.0_dp) then  ! negative Jacobian: run stopped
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
         else if (allocated(blk%mwv)) then  ! VUMAT: effective modulus (stiffening in compression)
            blk%mwv(e) = eff_wave_modulus(sa, blk%stress(:, e), da, blk%mwv(e), wmod)
            c = sqrt(blk%mwv(e)/rh)
         else
            c = sqrt(wmod/rh)
         end if
         if (blk%dc) then  ! stiffness of the distortion penalty: critical time step
            if (vol < blk%dcr*blk%vol0(e)) c = c*sqrt(1.0_dp + blk%dcr*blk%vol0(e)/vol)
         end if
         le = hex_char_length(xc(:, :, k), vol)
         q = bulk_viscosity(rh, c, le, trd(k), ctrl%bv1, ctrl%bv2)
         ! critical step of the 2 x 2 x 2 element: its highest frequency (bending / hourglass-like modes of a cube,
         ! B-bar) is 2 sqrt(3K/rho)/l_e, above 2 c_d/l_e as soon as nu > 0 (cube: dt_crit = l_e/c_d sqrt((1-nu)/(1+nu)),
         ! flatter elements closer to l_e/c_d): c of the step = c_d max(1, sqrt(3K/M)), K = M - 4G/3 (G unknown: K = M)
         cdt = c*sqrt(min(max(3.0_dp*(1.0_dp - merge(4.0_dp/3.0_dp*mat%el%G/(rh*c*c), 0.0_dp, &
                                                       mat%el%G > 0.0_dp .and. rh*c*c > 0.0_dp)), 1.0_dp), 3.0_dp))
         ! degraded (phase field) or effective stresses of the points
         do g = 1, NGP8
            p = p0 + pp + g
            if (pfon) then
               if (blk%pf_udeg) then  ! user degradation (vudegrade)
                  call pf_stress(mat, blk%gp, p, blk%pf_de(e), blk%gp%stress(:, p), sn(:, g), gdum)
                  call pf_stress(mat, blk%gp, p, blk%pf_dp(e), sold(:, pp + g), sdp, gdum)
                  sold(:, pp + g) = sdp
               else
                  sn(:, g) = pf_degrade(blk%gp%stress(:, p), gk, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
                  sold(:, pp + g) = pf_degrade(sold(:, pp + g), blk%pf_gp(e), blk%pf_split, blk%pf_bk, blk%pf_gm, &
                                               blk%pf_gst)
               end if
            else
               sn(:, g) = blk%gp%stress(:, p)
            end if
         end do
         if (pfon) then
            if (blk%pf_udeg) then
               blk%pf_dp(e) = blk%pf_de(e)
               blk%pf_sd(:, e) = matmul(sn, wgt(:, k))
            end if
            blk%pf_gp(e) = gk
         end if
         pdc = 0
         if (blk%dc) then  ! distortion control: compression penalty
            if (vol < blk%dcr*blk%vol0(e)) then
               pdc = wmod*(blk%dcr*blk%vol0(e)/vol - 1.0_dp)
               ehg = ehg - pdc*trd(k)*dt*vol
            end if
         end if

         blk%edt(e) = crit_dt(le, cdt, trd(k), ctrl%bv1, ctrl%bv2)
         jcm = 1
         if (blk%ero_jc > 0.0_dp) then  ! shape: minimum normalised corner Jacobian
            jcm = huge(1.0_dp)
            do a = 1, 8
               do j = 1, 3
                  ed(:, j) = xc(:, NB(j, a), k) - xc(:, a, k)
               end do
               jcm = min(jcm, (ed(1, 1)*(ed(2, 2)*ed(3, 3) - ed(3, 2)*ed(2, 3)) &
                             - ed(1, 2)*(ed(2, 1)*ed(3, 3) - ed(3, 1)*ed(2, 3)) &
                             + ed(1, 3)*(ed(2, 1)*ed(3, 2) - ed(3, 1)*ed(2, 2))) &
                             /max(norm2(ed(:, 1))*norm2(ed(:, 2))*norm2(ed(:, 3)), tiny(1.0_dp)))
            end do
            if (blk%dt_jc0(e) <= 0.0_sp) blk%dt_jc0(e) = real(max(jcm, 1.0e-6_dp), sp)
            jcm = jcm/blk%dt_jc0(e)  ! relative to the initial shape (already distorted mesh)
         end if
         if (erosion_check(blk, e, dt, le, c, vol/blk%vol0(e), blk%stress(:, e), jcm) > 0) then
            call hex8_kill(blk, e); nero = nero + 1  ! geometric erosion
            cycle
         end if
         ! internal energy: sum over the points of V_g (sigma_old + sigma_new) : deps / 2 (mid-step volumes)
         do g = 1, NGP8
            eint = eint + 0.5_dp*wgt(g, k)*volm(k)*( sum((sold(1:3, pp + g) + sn(1:3, g))*deps(1:3, pp + g)) &
                                       + 2.0_dp*sum((sold(4:6, pp + g) + sn(4:6, g))*deps(4:6, pp + g)) )
         end do
         evis = evis - q*trd(k)*dt*vol
         if (mat%eos%model == EOS_GRUNEISEN) then  ! shock heating: work of the bulk viscosity (per unit initial volume)
            do g = 1, NGP8
               blk%gp%statev(SV_ENER, NGP8*(e - 1) + g) = blk%gp%statev(SV_ENER, NGP8*(e - 1) + g) &
                                                          - q*trd(k)*dt*vol/blk%vol0(e)
            end do
         end if
         dtmin = min(dtmin, blk%edt(e))

         ! forces: deviatoric part at the points, mean pressure (B-bar), bulk viscosity and distortion penalty on the
         ! exact volume gradient b_a = dV/dx_a
         f = 0; pbar = 0
         do g = 1, NGP8
            s = sn(:, g)
            if (bbar) then
               pg = (s(1) + s(2) + s(3))/3.0_dp
               pbar = pbar + dje(g, k)*pg
               s(1:3) = s(1:3) - pg
            end if
            do a = 1, 8
               f(1, a) = f(1, a) + s(1)*bge(1, a, g, k) + s(4)*bge(2, a, g, k) + s(6)*bge(3, a, g, k)
               f(2, a) = f(2, a) + s(4)*bge(1, a, g, k) + s(2)*bge(2, a, g, k) + s(5)*bge(3, a, g, k)
               f(3, a) = f(3, a) + s(6)*bge(1, a, g, k) + s(5)*bge(2, a, g, k) + s(3)*bge(3, a, g, k)
            end do
         end do
         pbar = pbar/vol - q - pdc
         bv = sum(bge(:, :, :, k), dim=3)
         f = f + pbar*bv
         if (blk%hg_part .and. nfp > 0) then
            ! Partly failed element (del_all): its failed points carry no stress, so the 2x2x2 integration no longer
            ! restrains the hourglass modes. Viscous Flanagan-Belytschko control (as the C3D8R), coefficient scaled by
            ! the failed fraction nfp/8 (smooth activation):
            !   gamma = Gamma - (Gamma . x) b / V,  q = v . gamma,  f = coef q gamma,  coef = qv rho c V^(2/3) / 4
            ! with the same stability cap as the C3D8R (coef <= 0.5 / (dt sum 1/m_a)).
            hgc = merge(blk%qhv, 0.1_dp, blk%qhv > 0.0_dp)*(real(nfp, dp)/NGP8)*rh*c*vol**(2.0_dp/3.0_dp)/4.0_dp
            if (dt > 0.0_dp) then
               minv = 0
               do a = 1, 8
                  minv = minv + 1.0_dp/max(mass(blk%conn(a, e)), 0.125_dp*mat%rho0*blk%vol0(e))
               end do
               hgc = min(hgc, 0.5_dp/(dt*minv))
            end if
            xm = xc(:, :, k) - 0.5_dp*dt*vc(:, :, k)  ! mid-step geometry (that of bv)
            do i = 1, 4
               xh = matmul(xm, GAM0(:, i))/vol
               do a = 1, 8
                  hgam(a) = GAM0(a, i) - dot_product(xh, bv(:, a))
               end do
               hq = matmul(vc(:, :, k), hgam)
               ehg = ehg + dt*hgc*sum(hq**2)
               do a = 1, 8
                  f(:, a) = f(:, a) + hgc*hq*hgam(a)
               end do
            end do
         end if
         do a = 1, 8
            nd = blk%conn(a, e)
            fint(:, nd) = fint(:, nd) + f(:, a)
         end do
      end do
   end subroutine hex8_chunk

end module cobra_hex8

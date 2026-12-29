!> Linear 4-node tetrahedron, 1 integration point (C3D4 equivalent).
!> Constant strain: no hourglass mode.
!> Warning: element stiff in bending and prone to volumetric locking in isochoric plasticity (see README, variant with
!> averaged nodal pressure).
module cobra_tet4
   use cobra_kinds
   use cobra_material
   use cobra_model, only: block_t, control_t
   use cobra_kinematics
   use cobra_vumat
   use cobra_erosion
   use cobra_phasefield, only: pf_drive, pf_gb, pf_degrade
   implicit none
   private
   public :: tet_bvec, tet_char_length, tet4_chunk

contains

   !> Cross product of two 3-vectors.
   pure function cross(p, q) result(r)
      real(dp), intent(in) :: p(3), q(3)
      real(dp) :: r(3)
      r = [p(2)*q(3) - p(3)*q(2), p(3)*q(1) - p(1)*q(3), p(1)*q(2) - p(2)*q(1)]
   end function cross

   !> b(:,a) = dV/dx_a and signed volume.
   pure subroutine tet_bvec(x, b, vol)
      real(dp), intent(in)  :: x(3, 4)
      real(dp), intent(out) :: b(3, 4), vol
      real(dp) :: d1(3), d2(3), d3(3)
      d1 = x(:, 2) - x(:, 1); d2 = x(:, 3) - x(:, 1); d3 = x(:, 4) - x(:, 1)
      b(:, 2) = cross(d2, d3)/6.0_dp
      b(:, 3) = cross(d3, d1)/6.0_dp
      b(:, 4) = cross(d1, d2)/6.0_dp
      b(:, 1) = -(b(:, 2) + b(:, 3) + b(:, 4))
      vol = dot_product(d1, b(:, 2))
   end subroutine tet_bvec

   !> Smallest height: 3V / area of the largest face.
   pure real(dp) function tet_char_length(x, vol)
      real(dp), intent(in) :: x(3, 4), vol
      integer, parameter :: F(3, 4) = reshape([2,3,4, 1,3,4, 1,2,4, 1,2,3], [3, 4])
      real(dp) :: amax
      integer :: i
      amax = 0
      do i = 1, 4
         amax = max(amax, 0.5_dp*norm2(cross(x(:, F(2, i)) - x(:, F(1, i)), x(:, F(3, i)) - x(:, F(1, i)))))
      end do
      tet_char_length = 3.0_dp*vol/amax
   end function tet_char_length

   !> Internal forces of a chunk of C3D4 elements (elements k1..k2 of the block): strain increment, material update
   !> (built-in law or VUMAT, phase-field degradation), forces, energies, critical time step and erosion.
   subroutine tet4_chunk(blk, mat, ctrl, x0, u, v, fint, k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero)
      type(block_t),    intent(inout) :: blk
      type(material_t), intent(in)    :: mat
      type(control_t),  intent(in)    :: ctrl
      real(dp), intent(in)    :: x0(3, *), u(3, *), v(3, *)
      real(dp), intent(inout) :: fint(3, *)
      integer,  intent(in)    :: k1, k2
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, ehg, evis, dtmin
      integer,  intent(inout) :: nneg, nero

      real(dp) :: xc(3, 4, NBLK), vc(3, 4, NBLK)
      real(dp) :: deps(6, NBLK), sold(6, NBLK), rho(NBLK), trdv(NBLK), volm(NBLK)
      real(dp) :: xm(3, 4), b(3, 4), vol, L(3, 3), R(3, 3), s(6), f(3, 4), Fk(3, 3, NBLK), x0e(3, 4), v0
      logical  :: needF
      real(dp) :: rh, c, le, q, wmod, xcen(3, NBLK), lch(NBLK), pdc
      integer  :: n, k, e, a, nd
      real(dp) :: gk, pbk, pgm, sn(6), psv, sdp(6), gdum

      n = k2 - k1 + 1
      wmod = mat_wave_modulus(mat)
      pbk = mat%el%K; pgm = mat%el%G
      if (pbk <= 0.0_dp .or. pgm <= 0.0_dp) then
         pgm = wmod*0.4_dp/1.4_dp; pbk = wmod*1.3_dp/2.1_dp  ! nu = 0.3
      end if

      do k = 1, n
         e = k1 + k - 1
         do a = 1, 4
            nd = blk%conn(a, e)
            vc(:, a, k) = v(:, nd)
            xc(:, a, k) = x0(:, nd) + u(:, nd)
         end do
         if (blk%active(e) == 0) then
            deps(:, k) = 0; trdv(k) = 0; sold(:, k) = 0; blk%stress(:, e) = 0
            rho(k) = mat%rho0; volm(k) = 1
            cycle
         end if
         xm = xc(:, :, k) - 0.5_dp*dt*vc(:, :, k)
         call tet_bvec(xm, b, vol)
         volm(k) = vol
         L = matmul(vc(:, :, k), transpose(b))/vol
         call strain_increment_and_rotation(L, dt, deps(:, k), R, trdv(k))
         call rotate_voigt(blk%stress(:, e), R)
         if (mat_has_network(mat)) call rotate_voigt(blk%statev(SV_NET:SV_NET + 5, e), R)
         if (mat_is_ortho(mat)) blk%statev(4:12, e) = reshape(matmul(R, reshape(blk%statev(4:12, e), [3, 3])), [9])
         if (allocated(blk%uax)) blk%uax(1:9, e) = reshape(matmul(R, reshape(blk%uax(1:9, e), [3, 3])), [9])
         sold(:, k) = blk%stress(:, e)
         rho(k) = mat%rho0*blk%vol0(e)/vol
      end do

      if (mat%eos%model /= EOS_NONE) then  ! equation of state: density at the end of the step
         do k = 1, n
            e = k1 + k - 1
            call tet_bvec(xc(:, :, k), b, vol)
            if (blk%active(e) == 1 .and. vol > 0.0_dp) rho(k) = mat%rho0*blk%vol0(e)/vol
         end do
      end if
      needF = mat_needs_F(mat)
      if (needF) then
         do k = 1, n
            e = k1 + k - 1
            do a = 1, 4
               x0e(:, a) = x0(:, blk%conn(a, e))
            end do
            call tet_bvec(x0e, b, v0)
            Fk(:, :, k) = matmul(xc(:, :, k), transpose(b))/v0
         end do
         if (mat%usr%on) then  ! VUMAT material
            do k = 1, n
               e = k1 + k - 1
               xcen(:, k) = sum(xc(:, :, k), dim=2)/4.0_dp
               lch(k) = (mat%rho0*blk%vol0(e)/rho(k))**(1.0_dp/3.0_dp)
            end do
            call vumat_chunk(mat, blk, k1, n, dt, rho(1:n), deps(:, 1:n), Fk(:, :, 1:n), xcen(:, 1:n), lch(1:n))
         else
            if (mat%dmg%wfc > 0.0_dp) then  ! initial element sizes (damage evolution with Gc per unit area)
               do k = 1, n
                  lch(k) = abs(blk%vol0(k1 + k - 1))**(1.0_dp/3.0_dp)
               end do
            end if
            call mat_update(mat, n, dt, rho(1:n), deps(:, 1:n), blk%stress(:, k1:k2), blk%statev(:, k1:k2), &
                            Fk(:, :, 1:n), skew=blk%skew, lch=lch(1:n))
         end if
      else
         if (mat%dmg%wfc > 0.0_dp) then
            do k = 1, n
               lch(k) = abs(blk%vol0(k1 + k - 1))**(1.0_dp/3.0_dp)
            end do
         end if
         call mat_update(mat, n, dt, rho(1:n), deps(:, 1:n), blk%stress(:, k1:k2), blk%statev(:, k1:k2), &
                         skew=blk%skew, lch=lch(1:n))
      end if

      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            ! deletion requested by the VUMAT at this step: stress kept as stress at failure (residual SPH particle)
            if (allocated(blk%ero_st)) then
               if (blk%ero_st(7, e) < 0.5_sp .and. any(blk%stress(:, e) /= 0.0_dp)) then
                  blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
               end if
            end if
            blk%stress(:, e) = 0
            cycle
         else if (mat_failed(mat, blk%statev(:, e), blk%stress(:, e), blk%skew)) then
            if (allocated(blk%ero_st)) then  ! stress at failure (residual SPH particle)
               blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
            end if
            blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1
            cycle
         end if
         gk = 1
         if (blk%pf_on) then  ! phase-field: driving energy, degradation
            if (blk%pf_drv > 0) then  ! driving energy computed by the VUMAT (SDV)
               psv = max(blk%sdv(blk%pf_drv, e), 0.0_dp)/mat%usr%us
            else
               psv = pf_drive(blk, blk%stress(:, e))
            end if
            if (blk%pf_var) then  ! variational: current energy (irreversibility d >= d_n)
               if (psv /= blk%pf_h(e)) then
                  blk%pf_h(e) = psv; blk%pf_chg = .true.
               end if
            else if (psv > blk%pf_h(e)) then  ! history variable H = max psi+
               blk%pf_h(e) = psv; blk%pf_chg = .true.  ! (concurrent write without consequence)
            end if
            gk = pf_gb(blk, blk%pf_de(e), e)
            if (blk%pf_dero > 0.0_dp .and. blk%pf_de(e) >= blk%pf_dero .and. blk%rm_to == 0) then
               blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1
               cycle
            end if
         end if
         call tet_bvec(xc(:, :, k), b, vol)
         if (vol <= VOL_ERODE*blk%vol0(e) .and. (mat_has_failure(mat) .or. blk%rm_to > 0)) then
            blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1  ! crushed / inverted: deleted
            cycle
         else if (vol <= 0.0_dp) then
            nneg = nneg + 1
            cycle
         end if
         rh = mat%rho0*blk%vol0(e)/vol
         if (mat%eos%model /= EOS_NONE) then
            c = sqrt(mat_wave_modulus_state(mat, rh, blk%statev(SV_ENER, e))/rh)
            if (allocated(blk%mwv)) then  ! network in parallel: measured tangent (stiffening near locking)
               blk%mwv(e) = eff_wave_modulus(sold(:, k), blk%stress(:, e), deps(:, k), blk%mwv(e), c*c*rh)
               c = sqrt(blk%mwv(e)/rh)
            end if
         else
            if (allocated(blk%mwv)) then  ! VUMAT: effective modulus
               blk%mwv(e) = eff_wave_modulus(sold(:, k), blk%stress(:, e), deps(:, k), blk%mwv(e), wmod)
               c = sqrt(blk%mwv(e)/rh)
            else
               c = sqrt(wmod/rh)
            end if
         end if
         if (blk%dc) then
            if (vol < blk%dcr*blk%vol0(e)) c = c*sqrt(1.0_dp + blk%dcr*blk%vol0(e)/vol)
         end if
         if (allocated(blk%rm_ms)) c = c/sqrt(blk%rm_ms(e))  ! element created by remeshing: added mass
         le = tet_char_length(xc(:, :, k), vol)
         q  = bulk_viscosity(rh, c, le, trdv(k), ctrl%bv1, ctrl%bv2)
         if (blk%pf_on) then
            if (blk%pf_udeg) then  ! user degradation (vudegrade)
               call pf_stress(mat, blk, e, blk%pf_de(e), blk%stress(:, e), sn, gk)
               call pf_stress(mat, blk, e, blk%pf_dp(e), sold(:, k), sdp, gdum)
               sold(:, k) = sdp
               blk%pf_dp(e) = blk%pf_de(e); blk%pf_sd(:, e) = sn
            else
               sn = pf_degrade(blk%stress(:, e), gk, blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
               sold(:, k) = pf_degrade(sold(:, k), blk%pf_gp(e), blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
            end if
            blk%pf_gp(e) = gk
         else
            sn = blk%stress(:, e)
         end if
         s = sn
         s(1:3) = s(1:3) - q
         if (blk%dc) then  ! distortion control: compression penalty
            if (vol < blk%dcr*blk%vol0(e)) then
               pdc = wmod*(blk%dcr*blk%vol0(e)/vol - 1.0_dp)
               s(1:3) = s(1:3) - pdc
               ehg = ehg - pdc*trdv(k)*dt*vol
            end if
         end if
         f(1, :) = s(1)*b(1, :) + s(4)*b(2, :) + s(6)*b(3, :)
         f(2, :) = s(4)*b(1, :) + s(2)*b(2, :) + s(5)*b(3, :)
         f(3, :) = s(6)*b(1, :) + s(5)*b(2, :) + s(3)*b(3, :)

         blk%edt(e) = crit_dt(le, c, trdv(k), ctrl%bv1, ctrl%bv2)
         if (erosion_check(blk, e, dt, le, c, vol/blk%vol0(e), blk%stress(:, e)) > 0) then
            blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1  ! geometric erosion
            cycle
         end if
         eint = eint + 0.5_dp*volm(k)*( sum((sold(1:3, k) + sn(1:3))*deps(1:3, k)) &
                              + 2.0_dp*sum((sold(4:6, k) + sn(4:6))*deps(4:6, k)) )
         evis = evis - q*trdv(k)*dt*vol
         ! Mie-Grueneisen: the work of the bulk viscosity heats the material (shock heating; per unit initial volume)
         if (mat%eos%model == EOS_GRUNEISEN) &
            blk%statev(SV_ENER, e) = blk%statev(SV_ENER, e) - q*trdv(k)*dt*vol/blk%vol0(e)
         dtmin = min(dtmin, blk%edt(e))

         do a = 1, 4
            nd = blk%conn(a, e)
            fint(:, nd) = fint(:, nd) + f(:, a)
         end do
      end do
      if (.false.) ehg = ehg  ! no hourglass for this element
   end subroutine tet4_chunk

end module cobra_tet4

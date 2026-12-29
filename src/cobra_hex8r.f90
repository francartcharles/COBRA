!> 8-node hexahedron, reduced integration with 1 point (C3D8R equivalent).
!>
!> - Uniform gradient of Flanagan & Belytschko (1981): b_a = dV/dx_a, which gives the EXACT volume of the trilinear
!>   hexahedron, V = (1/3) sum_a x_a.b_a.
!> - Viscous hourglass control of Flanagan-Belytschko (gamma vectors orthogonalised with respect to the linear
!>   modes); stiffness, combined and enhanced (assumed strain) variants.
!>
!> Local numbering: nodes 1-4 lower face (counter-clockwise seen from local +z), nodes 5-8 upper face (standard
!> numbering of .inp files).
module cobra_hex8r
   use cobra_kinds
   use cobra_material
   use cobra_mat_elastic, only: sym_to_mat, mat_to_sym
   use cobra_model, only: block_t, control_t, HG_NONE, HG_VISCOUS, HG_STIFFNESS, HG_COMBINED, HG_ENHANCED
   use cobra_kinematics
   use cobra_vumat
   use cobra_erosion
   use cobra_phasefield, only: pf_drive, pf_gb, pf_degrade
   implicit none
   private
   public :: hex_bvec, hex_bvec_perm, hex_bvec_gauss, hex_char_length, hex8r_chunk, GAM0
   logical, public :: bv_dir = .true.  !< orthotropic: bulk viscosity on M(n) (COBRA_BVDIR=0: maximum modulus)
   real(dp), public :: dc_kfac = 1.0_dp  !< factor of the distortion control stiffness (COBRA_DCK)
   !> Tangent hourglass stiffness: fast follow-up of the decreases (softening), slow recovery. Each decrease dissipates
   !> part of the stored hourglass energy (secant rule): a tangent stiffness oscillating at each cycle (rate-dependent
   !> law, alternating plasticity) damped the bending of the elements (growing hourglass energy). Recovery limited to
   !> hg_rec per step (COBRA_HGREC).
   real(dp), public :: hg_rec = 1.0e-3_dp  !< recovery of the tangent hourglass stiffness per step (COBRA_HGREC)

   !> Node permutations giving b_a from the formula of node 1
   integer, parameter :: PERM(8, 8) = reshape([ &
      1, 2, 3, 4, 5, 6, 7, 8, &
      2, 3, 4, 1, 6, 7, 8, 5, &
      3, 4, 1, 2, 7, 8, 5, 6, &
      4, 1, 2, 3, 8, 5, 6, 7, &
      5, 8, 7, 6, 1, 4, 3, 2, &
      6, 5, 8, 7, 2, 1, 4, 3, &
      7, 6, 5, 8, 3, 2, 1, 4, &
      8, 7, 6, 5, 4, 3, 2, 1], [8, 8])

   !> Base vectors of the hourglass modes: eta*zeta, xi*zeta, xi*eta, xi*eta*zeta
   real(dp), parameter :: GAM0(8, 4) = reshape([ &
       1._dp,  1._dp, -1._dp, -1._dp, -1._dp, -1._dp,  1._dp,  1._dp, &
       1._dp, -1._dp, -1._dp,  1._dp, -1._dp,  1._dp,  1._dp, -1._dp, &
       1._dp, -1._dp,  1._dp, -1._dp,  1._dp, -1._dp,  1._dp, -1._dp, &
      -1._dp,  1._dp, -1._dp,  1._dp,  1._dp, -1._dp,  1._dp, -1._dp], [8, 4])

   !> Faces (for the characteristic length)
   integer, parameter :: FACES(4, 6) = reshape([ &
      1, 2, 3, 4,   5, 6, 7, 8,   1, 2, 6, 5, &
      2, 3, 7, 6,   3, 4, 8, 7,   4, 1, 5, 8], [4, 6])

contains

   !> Closed-form Flanagan-Belytschko term of node 1 (y, z: coordinates in the permuted node order); b_1x = fb(y, z).
   pure real(dp) function fb(y, z)
      real(dp), intent(in) :: y(8), z(8)
      fb = ( y(2)*((z(6) - z(3)) - (z(4) - z(5))) + y(3)*(z(2) - z(4)) &
           + y(4)*((z(3) - z(8)) - (z(5) - z(2))) + y(5)*((z(8) - z(6)) - (z(2) - z(4))) &
           + y(6)*(z(5) - z(2)) + y(8)*(z(4) - z(5)) ) / 12.0_dp
   end function fb

   !> b(:,a) = dV/dx_a (closed formula of Flanagan-Belytschko) and exact volume.
   !> Unrolled code (generated from fb() and PERM): ~400 flops, without indirection.
   pure subroutine hex_bvec(x, b, vol)
      real(dp), intent(in)  :: x(3, 8)
      real(dp), intent(out) :: b(3, 8), vol
      real(dp), parameter :: c12 = 1.0_dp/12.0_dp
      real(dp) :: x1, x2, x3, x4, x5, x6, x7, x8
      real(dp) :: y1, y2, y3, y4, y5, y6, y7, y8
      real(dp) :: z1, z2, z3, z4, z5, z6, z7, z8
      x1 = x(1,1); x2 = x(1,2); x3 = x(1,3); x4 = x(1,4); x5 = x(1,5); x6 = x(1,6); x7 = x(1,7); x8 = x(1,8)
      y1 = x(2,1); y2 = x(2,2); y3 = x(2,3); y4 = x(2,4); y5 = x(2,5); y6 = x(2,6); y7 = x(2,7); y8 = x(2,8)
      z1 = x(3,1); z2 = x(3,2); z3 = x(3,3); z4 = x(3,4); z5 = x(3,5); z6 = x(3,6); z7 = x(3,7); z8 = x(3,8)
      b(1,1) = c12*( y2*((z6-z3)-(z4-z5)) &
         + y3*(z2-z4) &
         + y4*((z3-z8)-(z5-z2)) + y5*((z8-z6)-(z2-z4)) + y6*(z5-z2) + y8*(z4-z5) )
      b(2,1) = c12*( z2*((x6-x3)-(x4-x5)) &
         + z3*(x2-x4) &
         + z4*((x3-x8)-(x5-x2)) + z5*((x8-x6)-(x2-x4)) + z6*(x5-x2) + z8*(x4-x5) )
      b(3,1) = c12*( x2*((y6-y3)-(y4-y5)) &
         + x3*(y2-y4) &
         + x4*((y3-y8)-(y5-y2)) + x5*((y8-y6)-(y2-y4)) + x6*(y5-y2) + x8*(y4-y5) )
      b(1,2) = c12*( y3*((z7-z4)-(z1-z6)) &
         + y4*(z3-z1) &
         + y1*((z4-z5)-(z6-z3)) + y6*((z5-z7)-(z3-z1)) + y7*(z6-z3) + y5*(z1-z6) )
      b(2,2) = c12*( z3*((x7-x4)-(x1-x6)) &
         + z4*(x3-x1) &
         + z1*((x4-x5)-(x6-x3)) + z6*((x5-x7)-(x3-x1)) + z7*(x6-x3) + z5*(x1-x6) )
      b(3,2) = c12*( x3*((y7-y4)-(y1-y6)) &
         + x4*(y3-y1) &
         + x1*((y4-y5)-(y6-y3)) + x6*((y5-y7)-(y3-y1)) + x7*(y6-y3) + x5*(y1-y6) )
      b(1,3) = c12*( y4*((z8-z1)-(z2-z7)) &
         + y1*(z4-z2) &
         + y2*((z1-z6)-(z7-z4)) + y7*((z6-z8)-(z4-z2)) + y8*(z7-z4) + y6*(z2-z7) )
      b(2,3) = c12*( z4*((x8-x1)-(x2-x7)) &
         + z1*(x4-x2) &
         + z2*((x1-x6)-(x7-x4)) + z7*((x6-x8)-(x4-x2)) + z8*(x7-x4) + z6*(x2-x7) )
      b(3,3) = c12*( x4*((y8-y1)-(y2-y7)) &
         + x1*(y4-y2) &
         + x2*((y1-y6)-(y7-y4)) + x7*((y6-y8)-(y4-y2)) + x8*(y7-y4) + x6*(y2-y7) )
      b(1,4) = c12*( y1*((z5-z2)-(z3-z8)) &
         + y2*(z1-z3) &
         + y3*((z2-z7)-(z8-z1)) + y8*((z7-z5)-(z1-z3)) + y5*(z8-z1) + y7*(z3-z8) )
      b(2,4) = c12*( z1*((x5-x2)-(x3-x8)) &
         + z2*(x1-x3) &
         + z3*((x2-x7)-(x8-x1)) + z8*((x7-x5)-(x1-x3)) + z5*(x8-x1) + z7*(x3-x8) )
      b(3,4) = c12*( x1*((y5-y2)-(y3-y8)) &
         + x2*(y1-y3) &
         + x3*((y2-y7)-(y8-y1)) + x8*((y7-y5)-(y1-y3)) + x5*(y8-y1) + x7*(y3-y8) )
      b(1,5) = c12*( y8*((z4-z7)-(z6-z1)) &
         + y7*(z8-z6) &
         + y6*((z7-z2)-(z1-z8)) + y1*((z2-z4)-(z8-z6)) + y4*(z1-z8) + y2*(z6-z1) )
      b(2,5) = c12*( z8*((x4-x7)-(x6-x1)) &
         + z7*(x8-x6) &
         + z6*((x7-x2)-(x1-x8)) + z1*((x2-x4)-(x8-x6)) + z4*(x1-x8) + z2*(x6-x1) )
      b(3,5) = c12*( x8*((y4-y7)-(y6-y1)) &
         + x7*(y8-y6) &
         + x6*((y7-y2)-(y1-y8)) + x1*((y2-y4)-(y8-y6)) + x4*(y1-y8) + x2*(y6-y1) )
      b(1,6) = c12*( y5*((z1-z8)-(z7-z2)) &
         + y8*(z5-z7) &
         + y7*((z8-z3)-(z2-z5)) + y2*((z3-z1)-(z5-z7)) + y1*(z2-z5) + y3*(z7-z2) )
      b(2,6) = c12*( z5*((x1-x8)-(x7-x2)) &
         + z8*(x5-x7) &
         + z7*((x8-x3)-(x2-x5)) + z2*((x3-x1)-(x5-x7)) + z1*(x2-x5) + z3*(x7-x2) )
      b(3,6) = c12*( x5*((y1-y8)-(y7-y2)) &
         + x8*(y5-y7) &
         + x7*((y8-y3)-(y2-y5)) + x2*((y3-y1)-(y5-y7)) + x1*(y2-y5) + x3*(y7-y2) )
      b(1,7) = c12*( y6*((z2-z5)-(z8-z3)) &
         + y5*(z6-z8) &
         + y8*((z5-z4)-(z3-z6)) + y3*((z4-z2)-(z6-z8)) + y2*(z3-z6) + y4*(z8-z3) )
      b(2,7) = c12*( z6*((x2-x5)-(x8-x3)) &
         + z5*(x6-x8) &
         + z8*((x5-x4)-(x3-x6)) + z3*((x4-x2)-(x6-x8)) + z2*(x3-x6) + z4*(x8-x3) )
      b(3,7) = c12*( x6*((y2-y5)-(y8-y3)) &
         + x5*(y6-y8) &
         + x8*((y5-y4)-(y3-y6)) + x3*((y4-y2)-(y6-y8)) + x2*(y3-y6) + x4*(y8-y3) )
      b(1,8) = c12*( y7*((z3-z6)-(z5-z4)) &
         + y6*(z7-z5) &
         + y5*((z6-z1)-(z4-z7)) + y4*((z1-z3)-(z7-z5)) + y3*(z4-z7) + y1*(z5-z4) )
      b(2,8) = c12*( z7*((x3-x6)-(x5-x4)) &
         + z6*(x7-x5) &
         + z5*((x6-x1)-(x4-x7)) + z4*((x1-x3)-(x7-x5)) + z3*(x4-x7) + z1*(x5-x4) )
      b(3,8) = c12*( x7*((y3-y6)-(y5-y4)) &
         + x6*(y7-y5) &
         + x5*((y6-y1)-(y4-y7)) + x4*((y1-y3)-(y7-y5)) + x3*(y4-y7) + x1*(y5-y4) )
      vol = (sum(x(1,:)*b(1,:)) + sum(x(2,:)*b(2,:)) + sum(x(3,:)*b(3,:)))/3.0_dp
   end subroutine hex_bvec

   !> Compact reference version (formula of node 1 + permutations), for the tests.
   pure subroutine hex_bvec_perm(x, b, vol)
      real(dp), intent(in)  :: x(3, 8)
      real(dp), intent(out) :: b(3, 8), vol
      real(dp) :: px(8), py(8), pz(8)
      integer :: a
      do a = 1, 8
         px = x(1, PERM(:, a)); py = x(2, PERM(:, a)); pz = x(3, PERM(:, a))
         b(1, a) = fb(py, pz)
         b(2, a) = fb(pz, px)
         b(3, a) = fb(px, py)
      end do
      vol = sum(x*b)/3.0_dp
   end subroutine hex_bvec_perm

   !> Same quantity by 2x2x2 Gauss integration (exact): reference for the tests.
   pure subroutine hex_bvec_gauss(x, b, vol)
      real(dp), intent(in)  :: x(3, 8)
      real(dp), intent(out) :: b(3, 8), vol
      real(dp), parameter :: XI(8)  = [-1._dp, 1._dp, 1._dp, -1._dp, -1._dp, 1._dp, 1._dp, -1._dp]
      real(dp), parameter :: ETA(8) = [-1._dp, -1._dp, 1._dp, 1._dp, -1._dp, -1._dp, 1._dp, 1._dp]
      real(dp), parameter :: ZET(8) = [-1._dp, -1._dp, -1._dp, -1._dp, 1._dp, 1._dp, 1._dp, 1._dp]
      real(dp) :: g, dn(8, 3), J(3, 3), Ji(3, 3), detJ, dnx(8, 3), s(3)
      integer :: ig, a
      g = 1.0_dp/sqrt(3.0_dp)
      b = 0; vol = 0
      do ig = 1, 8
         s = [XI(ig), ETA(ig), ZET(ig)]*g
         do a = 1, 8
            dn(a, 1) = 0.125_dp*XI(a)*(1 + ETA(a)*s(2))*(1 + ZET(a)*s(3))
            dn(a, 2) = 0.125_dp*ETA(a)*(1 + XI(a)*s(1))*(1 + ZET(a)*s(3))
            dn(a, 3) = 0.125_dp*ZET(a)*(1 + XI(a)*s(1))*(1 + ETA(a)*s(2))
         end do
         J = matmul(x, dn)  ! J(i,j) = dx_i / dxi_j
         call inv3(J, Ji, detJ)
         dnx = matmul(dn, Ji)  ! dN_a/dx_i
         b = b + detJ*transpose(dnx)
         vol = vol + detJ
      end do
   end subroutine hex_bvec_gauss

   !> Characteristic length: V / area of the largest face.
   pure real(dp) function hex_char_length(x, vol)
      real(dp), intent(in) :: x(3, 8), vol
      real(dp) :: d1(3), d2(3), cr(3), amax
      integer :: f
      amax = 0
      do f = 1, 6
         d1 = x(:, FACES(3, f)) - x(:, FACES(1, f))
         d2 = x(:, FACES(4, f)) - x(:, FACES(2, f))
         cr = [d1(2)*d2(3) - d1(3)*d2(2), d1(3)*d2(1) - d1(1)*d2(3), d1(1)*d2(2) - d1(2)*d2(1)]
         amax = max(amax, 0.5_dp*norm2(cr))
      end do
      hex_char_length = vol/amax
   end function hex_char_length

   !> b = dV/dx for a packet of n elements, vectorised over the element index k.
   subroutine hex_bvec_v(n, x, y, z, bx, by, bz, vol)
      integer,  intent(in)  :: n
      real(dp), intent(in)  :: x(NBLK, 8), y(NBLK, 8), z(NBLK, 8)
      real(dp), intent(out) :: bx(NBLK, 8), by(NBLK, 8), bz(NBLK, 8), vol(NBLK)
      real(dp), parameter :: c12 = 1.0_dp/12.0_dp
      integer :: k, a
      !$omp simd
      do k = 1, n
         bx(k,1) = c12*( y(k,2)*((z(k,6)-z(k,3))-(z(k,4)-z(k,5))) &
               + y(k,3)*(z(k,2)-z(k,4)) + y(k,4)*((z(k,3)-z(k,8))-(z(k,5)-z(k,2))) &
               + y(k,5)*((z(k,8)-z(k,6))-(z(k,2)-z(k,4))) + y(k,6)*(z(k,5)-z(k,2)) + y(k,8)*(z(k,4)-z(k,5)) )
         by(k,1) = c12*( z(k,2)*((x(k,6)-x(k,3))-(x(k,4)-x(k,5))) &
               + z(k,3)*(x(k,2)-x(k,4)) + z(k,4)*((x(k,3)-x(k,8))-(x(k,5)-x(k,2))) &
               + z(k,5)*((x(k,8)-x(k,6))-(x(k,2)-x(k,4))) + z(k,6)*(x(k,5)-x(k,2)) + z(k,8)*(x(k,4)-x(k,5)) )
         bz(k,1) = c12*( x(k,2)*((y(k,6)-y(k,3))-(y(k,4)-y(k,5))) &
               + x(k,3)*(y(k,2)-y(k,4)) + x(k,4)*((y(k,3)-y(k,8))-(y(k,5)-y(k,2))) &
               + x(k,5)*((y(k,8)-y(k,6))-(y(k,2)-y(k,4))) + x(k,6)*(y(k,5)-y(k,2)) + x(k,8)*(y(k,4)-y(k,5)) )
         bx(k,2) = c12*( y(k,3)*((z(k,7)-z(k,4))-(z(k,1)-z(k,6))) &
               + y(k,4)*(z(k,3)-z(k,1)) + y(k,1)*((z(k,4)-z(k,5))-(z(k,6)-z(k,3))) &
               + y(k,6)*((z(k,5)-z(k,7))-(z(k,3)-z(k,1))) + y(k,7)*(z(k,6)-z(k,3)) + y(k,5)*(z(k,1)-z(k,6)) )
         by(k,2) = c12*( z(k,3)*((x(k,7)-x(k,4))-(x(k,1)-x(k,6))) &
               + z(k,4)*(x(k,3)-x(k,1)) + z(k,1)*((x(k,4)-x(k,5))-(x(k,6)-x(k,3))) &
               + z(k,6)*((x(k,5)-x(k,7))-(x(k,3)-x(k,1))) + z(k,7)*(x(k,6)-x(k,3)) + z(k,5)*(x(k,1)-x(k,6)) )
         bz(k,2) = c12*( x(k,3)*((y(k,7)-y(k,4))-(y(k,1)-y(k,6))) &
               + x(k,4)*(y(k,3)-y(k,1)) + x(k,1)*((y(k,4)-y(k,5))-(y(k,6)-y(k,3))) &
               + x(k,6)*((y(k,5)-y(k,7))-(y(k,3)-y(k,1))) + x(k,7)*(y(k,6)-y(k,3)) + x(k,5)*(y(k,1)-y(k,6)) )
         bx(k,3) = c12*( y(k,4)*((z(k,8)-z(k,1))-(z(k,2)-z(k,7))) &
               + y(k,1)*(z(k,4)-z(k,2)) + y(k,2)*((z(k,1)-z(k,6))-(z(k,7)-z(k,4))) &
               + y(k,7)*((z(k,6)-z(k,8))-(z(k,4)-z(k,2))) + y(k,8)*(z(k,7)-z(k,4)) + y(k,6)*(z(k,2)-z(k,7)) )
         by(k,3) = c12*( z(k,4)*((x(k,8)-x(k,1))-(x(k,2)-x(k,7))) &
               + z(k,1)*(x(k,4)-x(k,2)) + z(k,2)*((x(k,1)-x(k,6))-(x(k,7)-x(k,4))) &
               + z(k,7)*((x(k,6)-x(k,8))-(x(k,4)-x(k,2))) + z(k,8)*(x(k,7)-x(k,4)) + z(k,6)*(x(k,2)-x(k,7)) )
         bz(k,3) = c12*( x(k,4)*((y(k,8)-y(k,1))-(y(k,2)-y(k,7))) &
               + x(k,1)*(y(k,4)-y(k,2)) + x(k,2)*((y(k,1)-y(k,6))-(y(k,7)-y(k,4))) &
               + x(k,7)*((y(k,6)-y(k,8))-(y(k,4)-y(k,2))) + x(k,8)*(y(k,7)-y(k,4)) + x(k,6)*(y(k,2)-y(k,7)) )
         bx(k,4) = c12*( y(k,1)*((z(k,5)-z(k,2))-(z(k,3)-z(k,8))) &
               + y(k,2)*(z(k,1)-z(k,3)) + y(k,3)*((z(k,2)-z(k,7))-(z(k,8)-z(k,1))) &
               + y(k,8)*((z(k,7)-z(k,5))-(z(k,1)-z(k,3))) + y(k,5)*(z(k,8)-z(k,1)) + y(k,7)*(z(k,3)-z(k,8)) )
         by(k,4) = c12*( z(k,1)*((x(k,5)-x(k,2))-(x(k,3)-x(k,8))) &
               + z(k,2)*(x(k,1)-x(k,3)) + z(k,3)*((x(k,2)-x(k,7))-(x(k,8)-x(k,1))) &
               + z(k,8)*((x(k,7)-x(k,5))-(x(k,1)-x(k,3))) + z(k,5)*(x(k,8)-x(k,1)) + z(k,7)*(x(k,3)-x(k,8)) )
         bz(k,4) = c12*( x(k,1)*((y(k,5)-y(k,2))-(y(k,3)-y(k,8))) &
               + x(k,2)*(y(k,1)-y(k,3)) + x(k,3)*((y(k,2)-y(k,7))-(y(k,8)-y(k,1))) &
               + x(k,8)*((y(k,7)-y(k,5))-(y(k,1)-y(k,3))) + x(k,5)*(y(k,8)-y(k,1)) + x(k,7)*(y(k,3)-y(k,8)) )
         bx(k,5) = c12*( y(k,8)*((z(k,4)-z(k,7))-(z(k,6)-z(k,1))) &
               + y(k,7)*(z(k,8)-z(k,6)) + y(k,6)*((z(k,7)-z(k,2))-(z(k,1)-z(k,8))) &
               + y(k,1)*((z(k,2)-z(k,4))-(z(k,8)-z(k,6))) + y(k,4)*(z(k,1)-z(k,8)) + y(k,2)*(z(k,6)-z(k,1)) )
         by(k,5) = c12*( z(k,8)*((x(k,4)-x(k,7))-(x(k,6)-x(k,1))) &
               + z(k,7)*(x(k,8)-x(k,6)) + z(k,6)*((x(k,7)-x(k,2))-(x(k,1)-x(k,8))) &
               + z(k,1)*((x(k,2)-x(k,4))-(x(k,8)-x(k,6))) + z(k,4)*(x(k,1)-x(k,8)) + z(k,2)*(x(k,6)-x(k,1)) )
         bz(k,5) = c12*( x(k,8)*((y(k,4)-y(k,7))-(y(k,6)-y(k,1))) &
               + x(k,7)*(y(k,8)-y(k,6)) + x(k,6)*((y(k,7)-y(k,2))-(y(k,1)-y(k,8))) &
               + x(k,1)*((y(k,2)-y(k,4))-(y(k,8)-y(k,6))) + x(k,4)*(y(k,1)-y(k,8)) + x(k,2)*(y(k,6)-y(k,1)) )
         bx(k,6) = c12*( y(k,5)*((z(k,1)-z(k,8))-(z(k,7)-z(k,2))) &
               + y(k,8)*(z(k,5)-z(k,7)) + y(k,7)*((z(k,8)-z(k,3))-(z(k,2)-z(k,5))) &
               + y(k,2)*((z(k,3)-z(k,1))-(z(k,5)-z(k,7))) + y(k,1)*(z(k,2)-z(k,5)) + y(k,3)*(z(k,7)-z(k,2)) )
         by(k,6) = c12*( z(k,5)*((x(k,1)-x(k,8))-(x(k,7)-x(k,2))) &
               + z(k,8)*(x(k,5)-x(k,7)) + z(k,7)*((x(k,8)-x(k,3))-(x(k,2)-x(k,5))) &
               + z(k,2)*((x(k,3)-x(k,1))-(x(k,5)-x(k,7))) + z(k,1)*(x(k,2)-x(k,5)) + z(k,3)*(x(k,7)-x(k,2)) )
         bz(k,6) = c12*( x(k,5)*((y(k,1)-y(k,8))-(y(k,7)-y(k,2))) &
               + x(k,8)*(y(k,5)-y(k,7)) + x(k,7)*((y(k,8)-y(k,3))-(y(k,2)-y(k,5))) &
               + x(k,2)*((y(k,3)-y(k,1))-(y(k,5)-y(k,7))) + x(k,1)*(y(k,2)-y(k,5)) + x(k,3)*(y(k,7)-y(k,2)) )
         bx(k,7) = c12*( y(k,6)*((z(k,2)-z(k,5))-(z(k,8)-z(k,3))) &
               + y(k,5)*(z(k,6)-z(k,8)) + y(k,8)*((z(k,5)-z(k,4))-(z(k,3)-z(k,6))) &
               + y(k,3)*((z(k,4)-z(k,2))-(z(k,6)-z(k,8))) + y(k,2)*(z(k,3)-z(k,6)) + y(k,4)*(z(k,8)-z(k,3)) )
         by(k,7) = c12*( z(k,6)*((x(k,2)-x(k,5))-(x(k,8)-x(k,3))) &
               + z(k,5)*(x(k,6)-x(k,8)) + z(k,8)*((x(k,5)-x(k,4))-(x(k,3)-x(k,6))) &
               + z(k,3)*((x(k,4)-x(k,2))-(x(k,6)-x(k,8))) + z(k,2)*(x(k,3)-x(k,6)) + z(k,4)*(x(k,8)-x(k,3)) )
         bz(k,7) = c12*( x(k,6)*((y(k,2)-y(k,5))-(y(k,8)-y(k,3))) &
               + x(k,5)*(y(k,6)-y(k,8)) + x(k,8)*((y(k,5)-y(k,4))-(y(k,3)-y(k,6))) &
               + x(k,3)*((y(k,4)-y(k,2))-(y(k,6)-y(k,8))) + x(k,2)*(y(k,3)-y(k,6)) + x(k,4)*(y(k,8)-y(k,3)) )
         bx(k,8) = c12*( y(k,7)*((z(k,3)-z(k,6))-(z(k,5)-z(k,4))) &
               + y(k,6)*(z(k,7)-z(k,5)) + y(k,5)*((z(k,6)-z(k,1))-(z(k,4)-z(k,7))) &
               + y(k,4)*((z(k,1)-z(k,3))-(z(k,7)-z(k,5))) + y(k,3)*(z(k,4)-z(k,7)) + y(k,1)*(z(k,5)-z(k,4)) )
         by(k,8) = c12*( z(k,7)*((x(k,3)-x(k,6))-(x(k,5)-x(k,4))) &
               + z(k,6)*(x(k,7)-x(k,5)) + z(k,5)*((x(k,6)-x(k,1))-(x(k,4)-x(k,7))) &
               + z(k,4)*((x(k,1)-x(k,3))-(x(k,7)-x(k,5))) + z(k,3)*(x(k,4)-x(k,7)) + z(k,1)*(x(k,5)-x(k,4)) )
         bz(k,8) = c12*( x(k,7)*((y(k,3)-y(k,6))-(y(k,5)-y(k,4))) &
               + x(k,6)*(y(k,7)-y(k,5)) + x(k,5)*((y(k,6)-y(k,1))-(y(k,4)-y(k,7))) &
               + x(k,4)*((y(k,1)-y(k,3))-(y(k,7)-y(k,5))) + x(k,3)*(y(k,4)-y(k,7)) + x(k,1)*(y(k,5)-y(k,4)) )
      end do
      vol(1:n) = 0
      do a = 1, 8
         vol(1:n) = vol(1:n) + x(1:n, a)*bx(1:n, a) + y(1:n, a)*by(1:n, a) + z(1:n, a)*bz(1:n, a)
      end do
      vol(1:n) = vol(1:n)/3.0_dp
   end subroutine hex_bvec_v

   !> Internal forces of a packet of elements k1..k2 of the same colour.
   !> On input: u = u^{n+1}, v = v^{n+1/2}. The forces are added to fint.
   !>
   !> "Vectorised over the elements" organisation (as in production codes): all the quantities of the packet are stored
   !> in arrays (NBLK, ...) and the inner loops run over the element index k, contiguous in memory, which lets the
   !> compiler use SIMD instructions (AVX2/AVX-512).
   subroutine hex8r_chunk(blk, mat, ctrl, x0, u, v, fint, k1, k2, dt, eint, ehg, evis, dtmin, nneg, nero, mass)
      type(block_t),    intent(inout) :: blk
      type(material_t), intent(in)    :: mat
      type(control_t),  intent(in)    :: ctrl
      real(dp), intent(in)    :: x0(3, *), u(3, *), v(3, *)
      real(dp), intent(in)    :: mass(*)  !< nodal masses (stability limit of the viscous hourglass)
      real(dp), intent(inout) :: fint(3, *)
      integer,  intent(in)    :: k1, k2
      real(dp), intent(in)    :: dt
      real(dp), intent(inout) :: eint, ehg, evis, dtmin
      integer,  intent(inout) :: nneg, nero  !< negative volumes, elements eroded this step

      real(dp), dimension(NBLK, 8) :: x, y, z, vx, vy, vz, bx, by, bz, fx, fy, fz, gam
      real(dp), dimension(NBLK) :: vol, volm, trd, rho, rh, c, le, q, coef, hx, hy, hz, qx, qy, qz, tmp
      real(dp) :: minv
      real(dp) :: deps(6, NBLK), sold(6, NBLK), Fk(3, 3, NBLK), Qm(3, 3), kap(NBLK), hf(3), qv, qs
      real(dp) :: xcen(3, NBLK), lch(NBLK), pdc(NBLK), kdc(NBLK), vqx(NBLK), vqy(NBLK), vqz(NBLK)
      real(dp) :: dux(NBLK), duy(NBLK), duz(NBLK), jr, rmin, ed(3, 3)
      integer, parameter :: NB(3, 8) = reshape([2, 4, 5, 3, 1, 6, 4, 2, 7, 1, 3, 8, 8, 6, 1, 5, 7, 2, &
                                                6, 8, 3, 7, 5, 4], [3, 8])  !< edge neighbours (right-handed frame)
      logical  :: needF, rotq, stiff, hasfail, enh, tanhg
      real(dp) :: hgr(NBLK), gel, dsm, dem, num, den, rn, jcm
      real(dp) :: gam4(NBLK, 8, 4), qv4(NBLK, 3, 4), Rl(3, 3), ql(3, 4), pd(3, 4), gd(3, 4), qg(3), hl(3)
      real(dp) :: Eh, nuh, Gh, Eph, ah, bh, ch, sv, s4, csh, g1, g2, g3, e1v, e2v
      real(dp) :: hdt, wmod, l11, l12, l13, l21, l22, l23, l31, l32, l33
      real(dp) :: a1, a2, a3, fac, r(3, 3), s(3, 3), t(3, 3), d1(3), d2(3), cr(3), area
      integer  :: n, k, e, a, nd, al, f, i, j
      real(dp) :: gdk(NBLK), sdn(6, NBLK), sdu(6, NBLK), pbk, pgm, psv, gtmp
      logical  :: pfon, orh, o6
      real(dp) :: hrel(NBLK), dsg(6), deg(6), dse(6), smx, rold, rnew, Am(3, 3)

      n = k2 - k1 + 1
      pfon = blk%pf_on
      wmod = mat_wave_modulus(mat)
      hdt = 0.5_dp*dt
      needF = mat_needs_F(mat)
      rotq = mat_is_ortho(mat)
      stiff = blk%hg_type == HG_STIFFNESS .or. blk%hg_type == HG_COMBINED
      enh = blk%hg_type == HG_ENHANCED
      tanhg = allocated(blk%hgr) .and. (stiff .or. enh)
      orh = mat%usr%oref .and. enh  ! orthotropic enhanced hourglass (material axes)
      o6 = orh .and. allocated(blk%hgr6)  ! tangent stiffness per direction (material axes)
      hgr(1:n) = 1; hrel(1:n) = 1
      hasfail = mat_has_failure(mat)
      qv = 0; qs = 0
      if (blk%hg_type == HG_VISCOUS .or. blk%hg_type == HG_COMBINED) qv = blk%qhv
      if (stiff) qs = blk%qhs

      ! --- Gathering of the nodal data (indirect access) ----------------------
      do k = 1, n
         e = k1 + k - 1
         do a = 1, 8
            nd = blk%conn(a, e)
            vx(k, a) = v(1, nd); vy(k, a) = v(2, nd); vz(k, a) = v(3, nd)
            x(k, a) = x0(1, nd) + u(1, nd)
            y(k, a) = x0(2, nd) + u(2, nd)
            z(k, a) = x0(3, nd) + u(3, nd)
         end do
      end do

      ! --- Phase 1: kinematics at mid-step ------------------------------------
      ! (fx, fy, fz are used here as mid-step coordinates)
      do a = 1, 8
         fx(1:n, a) = x(1:n, a) - hdt*vx(1:n, a)
         fy(1:n, a) = y(1:n, a) - hdt*vy(1:n, a)
         fz(1:n, a) = z(1:n, a) - hdt*vz(1:n, a)
      end do
      call hex_bvec_v(n, fx, fy, fz, bx, by, bz, volm)

      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then  ! eroded element: no more contribution
            deps(:, k) = 0; trd(k) = 0; sold(:, k) = 0; blk%stress(:, e) = 0
            rho(k) = mat%rho0; volm(k) = 1
            cycle
         end if
         l11 = sum(vx(k, :)*bx(k, :))/volm(k); l12 = sum(vx(k, :)*by(k, :))/volm(k); l13 = sum(vx(k, :)*bz(k, :))/volm(k)
         l21 = sum(vy(k, :)*bx(k, :))/volm(k); l22 = sum(vy(k, :)*by(k, :))/volm(k); l23 = sum(vy(k, :)*bz(k, :))/volm(k)
         l31 = sum(vz(k, :)*bx(k, :))/volm(k); l32 = sum(vz(k, :)*by(k, :))/volm(k); l33 = sum(vz(k, :)*bz(k, :))/volm(k)
         deps(:, k) = [l11*dt, l22*dt, l33*dt, 0.5_dp*(l12 + l21)*dt, 0.5_dp*(l23 + l32)*dt, 0.5_dp*(l31 + l13)*dt]
         trd(k) = l11 + l22 + l33
         ! Hughes-Winget rotation in closed form (Cayley transform):
         ! A = W dt/2 skew-symmetric with axial vector a, R = I + 2/(1+|a|^2) (A + A^2)
         a1 = 0.25_dp*(l32 - l23)*dt; a2 = 0.25_dp*(l13 - l31)*dt; a3 = 0.25_dp*(l21 - l12)*dt
         fac = 2.0_dp/(1.0_dp + a1*a1 + a2*a2 + a3*a3)
         r(1, 1) = 1.0_dp - fac*(a2*a2 + a3*a3)
         r(2, 2) = 1.0_dp - fac*(a1*a1 + a3*a3)
         r(3, 3) = 1.0_dp - fac*(a1*a1 + a2*a2)
         r(1, 2) = fac*(-a3 + a1*a2); r(2, 1) = fac*( a3 + a1*a2)
         r(1, 3) = fac*( a2 + a1*a3); r(3, 1) = fac*(-a2 + a1*a3)
         r(2, 3) = fac*(-a1 + a2*a3); r(3, 2) = fac*( a1 + a2*a3)
         if (rotq) then  ! material axes rotated with the material
            Qm = reshape(blk%statev(4:12, e), [3, 3])
            blk%statev(4:12, e) = reshape(matmul(r, Qm), [9])
         end if
         if (allocated(blk%uax)) blk%uax(1:9, e) = reshape(matmul(r, reshape(blk%uax(1:9, e), [3, 3])), [9])
         if (allocated(blk%hgf) .and. .not. enh) then  ! accumulated hourglass forces: rotated with the material
            do al = 0, 9, 3
               hf = blk%hgf(al + 1:al + 3, e)
               blk%hgf(al + 1:al + 3, e) = matmul(r, hf)
            end do
         end if
         if (allocated(blk%hgd) .and. .not. enh) then
            do al = 0, 9, 3
               hf = blk%hgd(al + 1:al + 3, e)
               blk%hgd(al + 1:al + 3, e) = real(matmul(r, hf), sp)
            end do
         end if
         s(1, 1) = blk%stress(1, e); s(2, 2) = blk%stress(2, e); s(3, 3) = blk%stress(3, e)
         s(1, 2) = blk%stress(4, e); s(2, 1) = s(1, 2)
         s(2, 3) = blk%stress(5, e); s(3, 2) = s(2, 3)
         s(3, 1) = blk%stress(6, e); s(1, 3) = s(3, 1)
         do j = 1, 3
            do i = 1, 3
               t(i, j) = r(i, 1)*s(1, j) + r(i, 2)*s(2, j) + r(i, 3)*s(3, j)
            end do
         end do
         sold(1, k) = t(1, 1)*r(1, 1) + t(1, 2)*r(1, 2) + t(1, 3)*r(1, 3)
         sold(2, k) = t(2, 1)*r(2, 1) + t(2, 2)*r(2, 2) + t(2, 3)*r(2, 3)
         sold(3, k) = t(3, 1)*r(3, 1) + t(3, 2)*r(3, 2) + t(3, 3)*r(3, 3)
         sold(4, k) = t(1, 1)*r(2, 1) + t(1, 2)*r(2, 2) + t(1, 3)*r(2, 3)
         sold(5, k) = t(2, 1)*r(3, 1) + t(2, 2)*r(3, 2) + t(2, 3)*r(3, 3)
         sold(6, k) = t(3, 1)*r(1, 1) + t(3, 2)*r(1, 2) + t(3, 3)*r(1, 3)
         blk%stress(:, e) = sold(:, k)
         if (mat_has_network(mat)) call rotate_voigt(blk%statev(SV_NET:SV_NET + 5, e), r)
         rho(k) = mat%rho0*blk%vol0(e)/volm(k)
      end do

      ! --- Phase 2: constitutive law over the whole packet --------------------
      ! Equation of state (total pressure function of the density): density at the END of the step. With the mid-step
      ! density, the pressure would lag by half a step (negative viscosity, unstable).
      if (mat%eos%model /= EOS_NONE) then
         call hex_bvec_v(n, x, y, z, bx, by, bz, vol)
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 1 .and. vol(k) > 0.0_dp) rho(k) = mat%rho0*blk%vol0(e)/vol(k)
         end do
      end if
      if (needF) then  ! hyperelasticity: F = sum_a x_a (x) b0_a / V0
         do k = 1, n
            e = k1 + k - 1
            do a = 1, 8
               nd = blk%conn(a, e)
               fx(k, a) = x0(1, nd); fy(k, a) = x0(2, nd); fz(k, a) = x0(3, nd)
            end do
         end do
         call hex_bvec_v(n, fx, fy, fz, bx, by, bz, tmp)
         do k = 1, n
            Fk(1, 1, k) = sum(x(k, :)*bx(k, :)); Fk(1, 2, k) = sum(x(k, :)*by(k, :)); Fk(1, 3, k) = sum(x(k, :)*bz(k, :))
            Fk(2, 1, k) = sum(y(k, :)*bx(k, :)); Fk(2, 2, k) = sum(y(k, :)*by(k, :)); Fk(2, 3, k) = sum(y(k, :)*bz(k, :))
            Fk(3, 1, k) = sum(z(k, :)*bx(k, :)); Fk(3, 2, k) = sum(z(k, :)*by(k, :)); Fk(3, 3, k) = sum(z(k, :)*bz(k, :))
            Fk(:, :, k) = Fk(:, :, k)/tmp(k)
         end do
         if (mat%usr%on) then  ! VUMAT material
            do k = 1, n
               xcen(:, k) = [sum(x(k, :)), sum(y(k, :)), sum(z(k, :))]/8.0_dp
               lch(k) = abs(volm(k))**(1.0_dp/3.0_dp)
            end do
            call vumat_chunk(mat, blk, k1, n, dt, rho(1:n), deps(:, 1:n), Fk(:, :, 1:n), xcen(:, 1:n), lch(1:n))
         else
            call elem_sizes()
            call mat_update(mat, n, dt, rho(1:n), deps(:, 1:n), blk%stress(:, k1:k2), blk%statev(:, k1:k2), &
                            Fk(:, :, 1:n), skew=blk%skew, lch=lch(1:n))
         end if
      else
         call elem_sizes()
         call mat_update(mat, n, dt, rho(1:n), deps(:, 1:n), blk%stress(:, k1:k2), blk%statev(:, k1:k2), &
                         skew=blk%skew, lch=lch(1:n))
      end if
      do k = 1, n  ! failure -> erosion
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            ! deletion requested by the VUMAT (deletion SDV) at this step: stress of the step kept as stress at
            ! failure (residual SPH particle: continuous pressure at the conversion)
            if (allocated(blk%ero_st)) then
               if (blk%ero_st(7, e) < 0.5_sp .and. any(blk%stress(:, e) /= 0.0_dp)) then
                  blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
               end if
            end if
            blk%stress(:, e) = 0
         else if (mat_failed(mat, blk%statev(:, e), blk%stress(:, e), blk%skew)) then
            if (allocated(blk%ero_st)) then  ! stress at failure (residual SPH particle)
               blk%ero_st(1:6, e) = real(blk%stress(:, e), sp); blk%ero_st(7, e) = 1
            end if
            blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1
         end if
      end do
      gdk(1:n) = 1
      if (pfon) then  ! phase-field: driving energy (effective stress)
         pbk = mat%el%K; pgm = mat%el%G
         if (pbk <= 0.0_dp .or. pgm <= 0.0_dp) then
            pgm = wmod*0.4_dp/1.4_dp; pbk = wmod*1.3_dp/2.1_dp  ! nu = 0.3
         end if
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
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
            if (blk%pf_udeg) then  ! user degradation (vudegrade)
               call pf_stress(mat, blk, e, blk%pf_de(e), blk%stress(:, e), sdu(:, k), gdk(k))
            else
               gdk(k) = pf_gb(blk, blk%pf_de(e), e)
            end if
            if (blk%pf_dero > 0.0_dp .and. blk%pf_de(e) >= blk%pf_dero .and. blk%rm_to == 0) then  ! eroded
               blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1
            end if
         end do
      end if

      ! Tangent-stiffness hourglass: ratio r = G_t / G (tangent shear modulus estimated by the deviatoric stress
      ! increment / deviatoric strain increment, relative to the elastic modulus), smoothed in time and bounded to
      ! [rmin, 1]. Plasticity, damage: the anti-hourglass stiffness follows the actual stiffness of the material instead
      ! of the elastic one.
      if (tanhg) then
         gel = mat%el%G
         if (gel <= 0.0_dp) gel = wmod*0.4_dp/1.4_dp  ! nu = 0.3
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 1) then
               dsm = (blk%stress(1, e) - sold(1, k) + blk%stress(2, e) - sold(2, k) + blk%stress(3, e) - sold(3, k))/3
               dem = (deps(1, k) + deps(2, k) + deps(3, k))/3
               num = 0; den = 0
               do i = 1, 3
                  num = num + (blk%stress(i, e) - sold(i, k) - dsm)*(deps(i, k) - dem)
                  den = den + (deps(i, k) - dem)**2
               end do
               do i = 4, 6
                  num = num + 2.0_dp*(blk%stress(i, e) - sold(i, k))*deps(i, k)
                  den = den + 2.0_dp*deps(i, k)**2
               end do
               if (den > 1.0e-24_dp) then  ! significant strain increment
                  rn = min(max(num/(2.0_dp*den*gel), blk%hg_rmin), 1.0_dp)
                  blk%hgr(e) = real(blk%hgr(e) + hg_relax(rn, real(blk%hgr(e), dp))*(rn - blk%hgr(e)), sp)
               end if
            end if
            hgr(k) = blk%hgr(e)
         end do
      end if
      ! Orthotropic material (VUMAT with reference stiffness): tangent ratios per component in the material axes, r_c =
      ! dsigma_c / (Cref : deps)_c (fibres, transverse, shears separated), smoothed and bounded to [rmin, 1]; the
      ! hourglass compliance becomes S_t = R^-1/2 Sref R^-1/2.
      if (o6) then
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            if (allocated(blk%uax)) then
               do j = 1, 3
                  do i = 1, 3
                     Am(i, j) = blk%uax(i + 3*(j - 1), e)
                  end do
               end do
            else
               Am = 0; Am(1, 1) = 1; Am(2, 2) = 1; Am(3, 3) = 1
            end if
            do i = 1, 6
               dse(i) = blk%stress(i, e) - sold(i, k)
            end do
            call voigt_to_axes(Am, dse, dsg)
            call voigt_to_axes(Am, deps(:, k), deg)
            deg(4) = 2.0_dp*deg(4); deg(5) = 2.0_dp*deg(5); deg(6) = 2.0_dp*deg(6)  ! engineering shears
            smx = 0
            do i = 1, 6
               dse(i) = 0
               do j = 1, 6
                  dse(i) = dse(i) + mat%usr%Cref(i, j)*deg(j)
               end do
               smx = max(smx, dse(i)**2)
            end do
            if (smx <= 0.0_dp .or. .not. (smx < huge(1.0_dp))) cycle
            do i = 1, 6
               if (dse(i)**2 <= 1.0e-4_dp*smx) cycle  ! component not loaded: unchanged
               rn = min(max(dsg(i)/dse(i), blk%hg_rmin), 1.0_dp)
               rold = blk%hgr6(i, e)
               rnew = rold + hg_relax(rn, rold)*(rn - rold)
               blk%hgr6(i, e) = real(rnew, sp)
               hrel(k) = min(hrel(k), rnew/rold)
            end do
         end do
      end if
      if (pfon) hgr(1:n) = hgr(1:n)*gdk(1:n)  ! anti-hourglass stiffness degraded like the material
      ! Variable hourglass stiffness (tangent, damage): accumulated forces f += k q dt. If k decreases (softening,
      ! failure), the force stored under the old stiffness would give back more energy than it received (k1^2 d^2 / 2 k2
      ! > k1 d^2 / 2): energy creation. The accumulated force is therefore brought back to the current stiffness (secant
      ! rule: f <- f k_new / k_old), which dissipates the excess instead of giving it back.
      if (allocated(blk%hgo)) then
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            rn = hrel(k)*min(hgr(k)/blk%hgo(e), 1.0_dp)  ! (orthotropic: strongest decrease)
            if (rn < 1.0_dp) then
               do i = 1, 12
                  blk%hgf(i, e) = blk%hgf(i, e)*rn
               end do
            end if
            blk%hgo(e) = real(hgr(k), sp)
         end do
      end if

      ! --- Phase 3: geometry at t^{n+1}, internal forces ----------------------
      call hex_bvec_v(n, x, y, z, bx, by, bz, vol)
      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            vol(k) = 1
         else if (vol(k) <= VOL_ERODE*blk%vol0(e)) then
            if (hasfail .or. blk%rm_to > 0) then  ! material with failure (or remeshing): crushed element deleted
               blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1
               vol(k) = 1
            else if (vol(k) <= 0.0_dp) then
               nneg = nneg + 1
               vol(k) = abs(vol(k)) + tiny(1.0_dp)  ! avoids NaN; the computation will be stopped
            end if
         end if
      end do

      ! Characteristic length: V / area of the largest face
      tmp(1:n) = 0
      do f = 1, 6
         do k = 1, n
            d1 = [x(k, FACES(3, f)) - x(k, FACES(1, f)), y(k, FACES(3, f)) - y(k, FACES(1, f)), &
                  z(k, FACES(3, f)) - z(k, FACES(1, f))]
            d2 = [x(k, FACES(4, f)) - x(k, FACES(2, f)), y(k, FACES(4, f)) - y(k, FACES(2, f)), &
                  z(k, FACES(4, f)) - z(k, FACES(2, f))]
            cr = [d1(2)*d2(3) - d1(3)*d2(2), d1(3)*d2(1) - d1(1)*d2(3), d1(1)*d2(2) - d1(2)*d2(1)]
            area = 0.5_dp*sqrt(cr(1)**2 + cr(2)**2 + cr(3)**2)
            tmp(k) = max(tmp(k), area)
         end do
      end do

      do k = 1, n
         e = k1 + k - 1
         if (blk%active(e) == 0) then
            rh(k) = mat%rho0; c(k) = sqrt(wmod/rh(k)); le(k) = 1; q(k) = 0; coef(k) = 0; kap(k) = 0
            deps(:, k) = 0; sold(:, k) = 0; sdn(:, k) = 0
            call reset_hg(e)
            cycle
         end if
         rh(k) = mat%rho0*blk%vol0(e)/vol(k)
         if (mat%eos%model /= EOS_NONE) then
            c(k) = sqrt(mat_wave_modulus_state(mat, rh(k), blk%statev(SV_ENER, e))/rh(k))
            if (allocated(blk%mwv)) then  ! network in parallel: measured tangent (stiffening near locking)
               blk%mwv(e) = eff_wave_modulus(sold(:, k), blk%stress(:, e), deps(:, k), blk%mwv(e), c(k)*c(k)*rh(k))
               c(k) = sqrt(blk%mwv(e)/rh(k))
            end if
         else if (allocated(blk%mwv)) then  ! VUMAT: effective modulus (stiffening in compression)
            blk%mwv(e) = eff_wave_modulus(sold(:, k), blk%stress(:, e), deps(:, k), blk%mwv(e), wmod)
            c(k) = sqrt(blk%mwv(e)/rh(k))
         else
            c(k) = sqrt(wmod/rh(k))
         end if
         if (blk%dc) then  ! stiffness of the distortion penalty: critical time step
            if (vol(k) < blk%dcr*blk%vol0(e)) c(k) = c(k)*sqrt(1.0_dp + blk%dcr*blk%vol0(e)/vol(k))
         end if
         le(k) = vol(k)/tmp(k)
         if (mat%usr%oref .and. bv_dir) then
            ! Orthotropic: the bulk viscosity follows the wave actually loaded (quasi-uniaxial strain of a plane wave of
            ! direction n: modulus M(n) = n n : C : n n), and not the maximum modulus (fibres) used for the critical
            ! time step: with C33 << C11 (thickness of a ply), the maximum modulus damped the through-thickness waves ~
            ! sqrt(C11/C33) times too much. M = e.C.e / e:e (Rayleigh quotient, exact for a uniaxial strain), stiffening
            ! mwv/wmod kept.
            q(k) = bulk_viscosity(rh(k), c(k)*sqrt(ortho_bv_ratio(k, e)), le(k), trd(k), ctrl%bv1, ctrl%bv2)
         else
            q(k) = bulk_viscosity(rh(k), c(k), le(k), trd(k), ctrl%bv1, ctrl%bv2)
         end if
         coef(k) = qv*rh(k)*c(k)*exp(log(vol(k))*(2.0_dp/3.0_dp))/4.0_dp
         if (coef(k) > 0.0_dp .and. dt > 0.0_dp) then
            ! Stability limit of the explicit damper: f = coef q gamma on nodes of mass m_a damps the mode at the rate
            ! coef sum(gamma_a^2 / m_a); beyond 2 / dt the explicit integration diverges (oscillating growing
            ! velocities, energy created then "dissipated" by the hourglass). Capped at 0.5 / dt (sub-critical damping
            ! over one step): no effect in a sound mesh (ratio ~ 0.2 qv / 0.1), active on light nodes (boundaries,
            ! crushed elements whose c is raised by the distortion control, peak VUMAT effective modulus).
            minv = 0
            do a = 1, 8
               minv = minv + 1.0_dp/max(mass(blk%conn(a, e)), 0.125_dp*mat%rho0*blk%vol0(e))
            end do
            coef(k) = min(coef(k), 0.5_dp/(dt*minv))
         end if
         ! Flanagan-Belytschko stiffness: qs (lambda + 2 mu) (b.b) / (3 V)   [N/m]
         if (stiff) kap(k) = hgr(k)*qs*wmod*(sum(bx(k, :)**2) + sum(by(k, :)**2) + sum(bz(k, :)**2))/(3.0_dp*vol(k))
         blk%edt(e) = crit_dt(le(k), c(k), trd(k), ctrl%bv1, ctrl%bv2)
         jcm = 1
         if (blk%ero_jc > 0.0_dp) then  ! shape: minimum normalised corner Jacobian
            jcm = huge(1.0_dp)
            do a = 1, 8
               do j = 1, 3
                  ed(:, j) = [x(k, NB(j, a)) - x(k, a), y(k, NB(j, a)) - y(k, a), z(k, NB(j, a)) - z(k, a)]
               end do
               ! "scaled" corner Jacobian: det(e1, e2, e3) / (|e1| |e2| |e3|) = 1 for a right-angled corner, -> 0 when
               ! the edges become coplanar (shear, hourglass)
               jcm = min(jcm, (ed(1, 1)*(ed(2, 2)*ed(3, 3) - ed(3, 2)*ed(2, 3)) &
                             - ed(1, 2)*(ed(2, 1)*ed(3, 3) - ed(3, 1)*ed(2, 3)) &
                             + ed(1, 3)*(ed(2, 1)*ed(3, 2) - ed(3, 1)*ed(2, 2))) &
                             /max(norm2(ed(:, 1))*norm2(ed(:, 2))*norm2(ed(:, 3)), tiny(1.0_dp)))
            end do
            if (blk%dt_jc0(e) <= 0.0_sp) blk%dt_jc0(e) = real(max(jcm, 1.0e-6_dp), sp)
            jcm = jcm/blk%dt_jc0(e)  ! relative to the initial shape (already distorted mesh)
         end if
         if (erosion_check(blk, e, dt, le(k), c(k), vol(k)/blk%vol0(e), blk%stress(:, e), jcm) > 0) then
            blk%active(e) = 0; blk%stress(:, e) = 0; nero = nero + 1  ! geometric erosion
            q(k) = 0; coef(k) = 0; kap(k) = 0; deps(:, k) = 0; sold(:, k) = 0; sdn(:, k) = 0
            call reset_hg(e)
            cycle
         end if
         dtmin = min(dtmin, blk%edt(e))
         if (pfon) then  ! degraded stresses g(d) (work, forces)
            if (blk%pf_udeg) then
               sdn(:, k) = sdu(:, k)
               call pf_stress(mat, blk, e, blk%pf_dp(e), sold(:, k), sdu(:, k), gtmp)  ! previous step
               sold(:, k) = sdu(:, k)
               blk%pf_dp(e) = blk%pf_de(e); blk%pf_sd(:, e) = sdn(:, k)
            else
               sdn(:, k) = pf_degrade(blk%stress(:, e), gdk(k), blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
               sold(:, k) = pf_degrade(sold(:, k), blk%pf_gp(e), blk%pf_split, blk%pf_bk, blk%pf_gm, blk%pf_gst)
            end if
            blk%pf_gp(e) = gdk(k)
            eint = eint + 0.5_dp*volm(k)*( sum((sold(1:3, k) + sdn(1:3, k))*deps(1:3, k)) &
                                 + 2.0_dp*sum((sold(4:6, k) + sdn(4:6, k))*deps(4:6, k)) )
         else
            eint = eint + 0.5_dp*volm(k)*( sum((sold(1:3, k) + blk%stress(1:3, e))*deps(1:3, k)) &
                                 + 2.0_dp*sum((sold(4:6, k) + blk%stress(4:6, e))*deps(4:6, k)) )
         end if
         evis = evis - q(k)*trd(k)*dt*vol(k)
         ! Mie-Grueneisen: the work of the bulk viscosity heats the material (shock heating; per unit initial volume)
         if (mat%eos%model == EOS_GRUNEISEN) &
            blk%statev(SV_ENER, e) = blk%statev(SV_ENER, e) - q(k)*trd(k)*dt*vol(k)/blk%vol0(e)
      end do

      ! Distortion control: (1) penalty pressure when V/V0 < r; (2) additional hourglass stiffness (on the total
      ! hourglass displacement) when a normalised corner Jacobian < r
      pdc(1:n) = 0; kdc(1:n) = 0
      if (blk%dc) then
         do k = 1, n
            e = k1 + k - 1
            if (blk%active(e) == 0) cycle
            jr = vol(k)/blk%vol0(e)
            if (jr < blk%dcr) then
               pdc(k) = wmod*(blk%dcr/jr - 1.0_dp)
               ehg = ehg - pdc(k)*trd(k)*dt*vol(k)
            end if
            rmin = huge(1.0_dp)
            do a = 1, 8
               do j = 1, 3
                  ed(:, j) = [x(k, NB(j, a)) - x(k, a), y(k, NB(j, a)) - y(k, a), z(k, NB(j, a)) - z(k, a)]
               end do
               rmin = min(rmin, (ed(1, 1)*(ed(2, 2)*ed(3, 3) - ed(3, 2)*ed(2, 3)) &
                               - ed(1, 2)*(ed(2, 1)*ed(3, 3) - ed(3, 1)*ed(2, 3)) &
                               + ed(1, 3)*(ed(2, 1)*ed(3, 2) - ed(3, 1)*ed(2, 2)))/vol(k))
            end do
            if (rmin < blk%dcr) then
               kdc(k) = dc_kfac*wmod*(sum(bx(k, :)**2) + sum(by(k, :)**2) + sum(bz(k, :)**2)) &
                        /(3.0_dp*vol(k))*min((blk%dcr - rmin)/blk%dcr, 1.0_dp)
               ! additional stiffness on the hourglass modes (up to that of the element): counted in the critical time
               ! step of the element (otherwise an almost flat corner left the stable domain)
               blk%edt(e) = blk%edt(e)/sqrt(1.0_dp + dc_kfac*min((blk%dcr - rmin)/blk%dcr, 1.0_dp))
               dtmin = min(dtmin, blk%edt(e))
            end if
            ! (bounded: an inverted corner, rmin << 0, gave a stiffness several times that of the element, outside the
            ! critical time step -> instability, energy creation)
            ! decreasing stiffness (the element straightens): accumulated forces brought back to the current stiffness
            ! (secant rule, see the hourglass), otherwise excess energy given back
            if (kdc(k) < blk%kdo(e)) then
               rn = kdc(k)/blk%kdo(e)
               do i = 1, 12
                  blk%hgd(i, e) = real(blk%hgd(i, e)*rn, sp)
               end do
            end if
            blk%kdo(e) = real(kdc(k), sp)
         end do
      end if

      ! Stress forces: f_a = sigma_eff . b_a   (sigma_eff = sigma - q I)
      do k = 1, n
         e = k1 + k - 1
         if (pfon) then
            sold(1:3, k) = sdn(1:3, k) - q(k) - pdc(k)
            sold(4:6, k) = sdn(4:6, k)
         else
            sold(1:3, k) = blk%stress(1:3, e) - q(k) - pdc(k)  ! sold reused for sigma_eff
            sold(4:6, k) = blk%stress(4:6, e)
         end if
      end do
      do a = 1, 8
         fx(1:n, a) = sold(1, 1:n)*bx(1:n, a) + sold(4, 1:n)*by(1:n, a) + sold(6, 1:n)*bz(1:n, a)
         fy(1:n, a) = sold(4, 1:n)*bx(1:n, a) + sold(2, 1:n)*by(1:n, a) + sold(5, 1:n)*bz(1:n, a)
         fz(1:n, a) = sold(6, 1:n)*bx(1:n, a) + sold(5, 1:n)*by(1:n, a) + sold(3, 1:n)*bz(1:n, a)
      end do

      if (enh) then
         call hourglass_enhanced()
      else
         ! Viscous hourglass of Flanagan-Belytschko:
         !   gamma = Gamma - (Gamma . x) b / V,  q = v . gamma,  f = coef q gamma
         tmp(1:n) = 0
         do al = 1, 4
            hx(1:n) = 0; hy(1:n) = 0; hz(1:n) = 0
            do a = 1, 8
               hx(1:n) = hx(1:n) + GAM0(a, al)*x(1:n, a)
               hy(1:n) = hy(1:n) + GAM0(a, al)*y(1:n, a)
               hz(1:n) = hz(1:n) + GAM0(a, al)*z(1:n, a)
            end do
            hx(1:n) = hx(1:n)/vol(1:n); hy(1:n) = hy(1:n)/vol(1:n); hz(1:n) = hz(1:n)/vol(1:n)
            qx(1:n) = 0; qy(1:n) = 0; qz(1:n) = 0
            do a = 1, 8
               gam(1:n, a) = GAM0(a, al) - (hx(1:n)*bx(1:n, a) + hy(1:n)*by(1:n, a) + hz(1:n)*bz(1:n, a))
               qx(1:n) = qx(1:n) + vx(1:n, a)*gam(1:n, a)
               qy(1:n) = qy(1:n) + vy(1:n, a)*gam(1:n, a)
               qz(1:n) = qz(1:n) + vz(1:n, a)*gam(1:n, a)
            end do
            ! dissipated power f_hg . v = coef |q|^2
            tmp(1:n) = tmp(1:n) + coef(1:n)*(qx(1:n)**2 + qy(1:n)**2 + qz(1:n)**2)
            vqx(1:n) = qx(1:n); vqy(1:n) = qy(1:n); vqz(1:n) = qz(1:n)
            if (stiff) then
               ! accumulated elastic forces f += kappa q dt; work = f_mean . q dt
               i = 3*(al - 1)
               do k = 1, n
                  e = k1 + k - 1
                  hf = blk%hgf(i + 1:i + 3, e)
                  blk%hgf(i + 1, e) = hf(1) + kap(k)*qx(k)*dt
                  blk%hgf(i + 2, e) = hf(2) + kap(k)*qy(k)*dt
                  blk%hgf(i + 3, e) = hf(3) + kap(k)*qz(k)*dt
                  tmp(k) = tmp(k) + 0.5_dp*((hf(1) + blk%hgf(i + 1, e))*qx(k) + (hf(2) + blk%hgf(i + 2, e))*qy(k) &
                                          + (hf(3) + blk%hgf(i + 3, e))*qz(k))
                  qx(k) = coef(k)*qx(k) + blk%hgf(i + 1, e)
                  qy(k) = coef(k)*qy(k) + blk%hgf(i + 2, e)
                  qz(k) = coef(k)*qz(k) + blk%hgf(i + 3, e)
               end do
            else
               qx(1:n) = coef(1:n)*qx(1:n); qy(1:n) = coef(1:n)*qy(1:n); qz(1:n) = coef(1:n)*qz(1:n)
            end if
            if (blk%dc) then
               ! distortion control: incremental additional stiffness (force starting from zero at activation, no jump),
               ! active only when the element is distorted
               i = 3*(al - 1)
               do k = 1, n
                  e = k1 + k - 1
                  hf = blk%hgd(i + 1:i + 3, e)
                  hl(1) = hf(1) + kdc(k)*vqx(k)*dt
                  hl(2) = hf(2) + kdc(k)*vqy(k)*dt
                  hl(3) = hf(3) + kdc(k)*vqz(k)*dt
                  blk%hgd(i + 1:i + 3, e) = real(hl, sp)
                  tmp(k) = tmp(k) + 0.5_dp*((hf(1) + hl(1))*vqx(k) + (hf(2) + hl(2))*vqy(k) + (hf(3) + hl(3))*vqz(k))
                  qx(k) = qx(k) + hl(1); qy(k) = qy(k) + hl(2); qz(k) = qz(k) + hl(3)
               end do
            end if
            do a = 1, 8
               fx(1:n, a) = fx(1:n, a) + qx(1:n)*gam(1:n, a)
               fy(1:n, a) = fy(1:n, a) + qy(1:n)*gam(1:n, a)
               fz(1:n, a) = fz(1:n, a) + qz(1:n)*gam(1:n, a)
            end do
         end do
      end if
      ehg = ehg + dt*sum(tmp(1:n))

      ! --- Assembly (conflict-free: single colour in the packet) --------------
      do k = 1, n
         e = k1 + k - 1
         do a = 1, 8
            nd = blk%conn(a, e)
            fint(1, nd) = fint(1, nd) + fx(k, a)
            fint(2, nd) = fint(2, nd) + fy(k, a)
            fint(3, nd) = fint(3, nd) + fz(k, a)
         end do
      end do
   contains

      !> Enhanced hourglass (assumed strain): the 12 modes (4 shapes x 3 directions) are expressed in the frame of the
      !> element (orthonormal axes xi, eta, zeta), of half-lengths a, b, c. Energy of the hourglass fields without
      !> spurious shear:
      !>  - bending: eps_xx = p/a (shapes xi.zeta, xi.eta) ... coupled two by two by Poisson (plane stress E/(1-nu^2))
      !>  according to the linear pattern (xi, eta or zeta);
      !>  - warping (u_x in eta.zeta...): coupled shears 2 mu eps^2;
      !>  - mode xi.eta.zeta: E (eps)^2.
      !> Accumulated (elastic) forces stored in the frame of the element: objective.
      subroutine hourglass_enhanced()
         real(dp), parameter :: XI(8) = [-1, 1, 1, -1, -1, 1, 1, -1], ET(8) = [-1, -1, 1, 1, -1, -1, 1, 1], &
                                ZE(8) = [-1, -1, -1, -1, 1, 1, 1, 1]
         real(dp) :: gx(3), gy(3), gz(3), nr, hdn(3)
         integer :: kk, aa, ll, ii
         Gh = mat%el%G
         if (mat%el%K > 0.0_dp .and. Gh > 0.0_dp) then
            Eh = 9.0_dp*mat%el%K*Gh/(3.0_dp*mat%el%K + Gh)
            nuh = (3.0_dp*mat%el%K - 2.0_dp*Gh)/(2.0_dp*(3.0_dp*mat%el%K + Gh))
         else  ! moduli not defined: from the wave modulus
            nuh = 0.3_dp; Eh = wmod*(1.0_dp + nuh)*(1.0_dp - 2.0_dp*nuh)/(1.0_dp - nuh); Gh = Eh/(2.0_dp*(1.0_dp + nuh))
         end if
         nuh = min(max(nuh, 0.0_dp), 0.499_dp)
         Eph = Eh/(1.0_dp - nuh*nuh)
         do ll = 1, 4
            hx(1:n) = 0; hy(1:n) = 0; hz(1:n) = 0
            do aa = 1, 8
               hx(1:n) = hx(1:n) + GAM0(aa, ll)*x(1:n, aa)
               hy(1:n) = hy(1:n) + GAM0(aa, ll)*y(1:n, aa)
               hz(1:n) = hz(1:n) + GAM0(aa, ll)*z(1:n, aa)
            end do
            hx(1:n) = hx(1:n)/vol(1:n); hy(1:n) = hy(1:n)/vol(1:n); hz(1:n) = hz(1:n)/vol(1:n)
            qv4(1:n, :, ll) = 0
            do aa = 1, 8
               gam4(1:n, aa, ll) = GAM0(aa, ll) - (hx(1:n)*bx(1:n, aa) + hy(1:n)*by(1:n, aa) + hz(1:n)*bz(1:n, aa))
               qv4(1:n, 1, ll) = qv4(1:n, 1, ll) + vx(1:n, aa)*gam4(1:n, aa, ll)
               qv4(1:n, 2, ll) = qv4(1:n, 2, ll) + vy(1:n, aa)*gam4(1:n, aa, ll)
               qv4(1:n, 3, ll) = qv4(1:n, 3, ll) + vz(1:n, aa)*gam4(1:n, aa, ll)
            end do
         end do
         tmp(1:n) = 0
         do kk = 1, n
            e = k1 + kk - 1
            if (blk%active(e) == 0) then
               qv4(kk, :, :) = 0; cycle
            end if
            ! frame of the element: mean derivatives dx/dxi, dx/deta, dx/dzeta
            gx = 0; gy = 0; gz = 0
            do aa = 1, 8
               hl = [x(kk, aa), y(kk, aa), z(kk, aa)]
               gx = gx + XI(aa)*hl; gy = gy + ET(aa)*hl; gz = gz + ZE(aa)*hl
            end do
            gx = gx/8; gy = gy/8; gz = gz/8
            nr = sqrt(sum(gx*gx))
            if (nr <= 0) then
               qv4(kk, :, :) = 0; cycle
            end if
            Rl(:, 1) = gx/nr
            Rl(:, 2) = gy - dot_product(gy, Rl(:, 1))*Rl(:, 1)
            nr = sqrt(sum(Rl(:, 2)**2))
            if (nr <= 0) then
               qv4(kk, :, :) = 0; cycle
            end if
            Rl(:, 2) = Rl(:, 2)/nr
            Rl(:, 3) = [Rl(2, 1)*Rl(3, 2) - Rl(3, 1)*Rl(2, 2), Rl(3, 1)*Rl(1, 2) - Rl(1, 1)*Rl(3, 2), &
                        Rl(1, 1)*Rl(2, 2) - Rl(2, 1)*Rl(1, 2)]
            ah = max(abs(dot_product(gx, Rl(:, 1))), 1.0e-30_dp)
            bh = max(abs(dot_product(gy, Rl(:, 2))), 1.0e-30_dp)
            ch = max(abs(dot_product(gz, Rl(:, 3))), 1.0e-30_dp)
            sv = vol(kk)/3.0_dp; s4 = vol(kk)/9.0_dp; csh = Gh*vol(kk)/3.0_dp
            ! local generalised velocities; nodal amplitudes: p = q / 8
            do ll = 1, 4
               ql(:, ll) = matmul(transpose(Rl), qv4(kk, :, ll))
            end do
            pd = ql/8.0_dp
            ! derivatives of the energy (linear): gd = H pd   (pd(i, l): direction i, shape l)
            gd = 0
            if (orh) then  ! orthotropic: compliance in the frame of the element
               call ortho_hg(kk, e)
            else
               e1v = pd(1, 2)/ah; e2v = pd(2, 1)/bh  ! zeta pattern: exx, eyy
               gd(1, 2) = gd(1, 2) + sv*Eph*(e1v + nuh*e2v)/ah
               gd(2, 1) = gd(2, 1) + sv*Eph*(e2v + nuh*e1v)/bh
               e1v = pd(1, 3)/ah; e2v = pd(3, 1)/ch  ! eta pattern: exx, ezz
               gd(1, 3) = gd(1, 3) + sv*Eph*(e1v + nuh*e2v)/ah
               gd(3, 1) = gd(3, 1) + sv*Eph*(e2v + nuh*e1v)/ch
               e1v = pd(2, 3)/bh; e2v = pd(3, 2)/ch  ! xi pattern: eyy, ezz
               gd(2, 3) = gd(2, 3) + sv*Eph*(e1v + nuh*e2v)/bh
               gd(3, 2) = gd(3, 2) + sv*Eph*(e2v + nuh*e1v)/ch
               g1 = pd(1, 1)/bh + pd(2, 2)/ah  ! warping: shears
               g2 = pd(1, 1)/ch + pd(3, 3)/ah
               g3 = pd(2, 2)/ch + pd(3, 3)/bh
               gd(1, 1) = gd(1, 1) + csh*(g1/bh + g2/ch)
               gd(2, 2) = gd(2, 2) + csh*(g1/ah + g3/ch)
               gd(3, 3) = gd(3, 3) + csh*(g2/ah + g3/bh)
               gd(1, 4) = s4*Eh*pd(1, 4)/ah**2  ! mode xi.eta.zeta
               gd(2, 4) = s4*Eh*pd(2, 4)/bh**2
               gd(3, 4) = s4*Eh*pd(3, 4)/ch**2
            end if
            if (tanhg .or. pfon) gd = hgr(kk)*gd  ! tangent stiffness (plasticity, damage)
            ! generalised forces (conjugate of q): dQ = gd/8 dt, accumulated in the local frame
            do ll = 1, 4
               ii = 3*(ll - 1)
               do aa = 1, 3  ! (explicit components: no temporary)
                  hl(aa) = blk%hgf(ii + aa, e)
                  qg(aa) = hl(aa) + gd(aa, ll)/8.0_dp*dt
                  blk%hgf(ii + aa, e) = qg(aa)
                  tmp(kk) = tmp(kk) + 0.5_dp*(hl(aa) + qg(aa))*ql(aa, ll)
               end do
               if (blk%dc) then  ! distortion control (incremental stiffness)
                  do aa = 1, 3
                     hl(aa) = real(blk%hgd(ii + aa, e), dp)
                     hdn(aa) = hl(aa) + kdc(kk)*ql(aa, ll)*dt
                     blk%hgd(ii + aa, e) = real(hdn(aa), sp)
                     tmp(kk) = tmp(kk) + 0.5_dp*(hl(aa) + hdn(aa))*ql(aa, ll)
                     qg(aa) = qg(aa) + hdn(aa)
                  end do
               end if
               qv4(kk, 1, ll) = Rl(1, 1)*qg(1) + Rl(1, 2)*qg(2) + Rl(1, 3)*qg(3)
               qv4(kk, 2, ll) = Rl(2, 1)*qg(1) + Rl(2, 2)*qg(2) + Rl(2, 3)*qg(3)
               qv4(kk, 3, ll) = Rl(3, 1)*qg(1) + Rl(3, 2)*qg(2) + Rl(3, 3)*qg(3)
            end do
         end do
         do ll = 1, 4
            do aa = 1, 8
               fx(1:n, aa) = fx(1:n, aa) + qv4(1:n, 1, ll)*gam4(1:n, aa, ll)
               fy(1:n, aa) = fy(1:n, aa) + qv4(1:n, 2, ll)*gam4(1:n, aa, ll)
               fz(1:n, aa) = fz(1:n, aa) + qv4(1:n, 3, ll)*gam4(1:n, aa, ll)
            end do
         end do
      end subroutine hourglass_enhanced

      !> Stiffnesses of the hourglass modes of an orthotropic material (reference stiffness of the VUMAT): compliance S'
      !> = Te S Te^T in the frame of the element (Te: change of basis of the engineering strains, A = Rl^T Q, Q =
      !> material axes), S = Sref (or its tangent version per direction).
      !>  - bending (zeta, eta, xi patterns): reduced stiffness (plane stress) Q = [S'ii S'ij; S'ij S'jj]^-1
      !>  - warping: shear moduli 1/S'44, 1/S'66, 1/S'55 (xy, xz, yz)
      !>  - mode xi.eta.zeta: Young's moduli 1/S'ii.
      !> For an isotropic material, identical to the isotropic formulation.
      subroutine ortho_hg(kk, ee)
         integer, intent(in) :: kk, ee
         real(dp) :: Sp(6, 6), Qa(3, 3), rr(6), sp9(9), dq, q11, q12, q22
         real(dp) :: gxy, gxz, gyz, svl
         integer :: ii, jj
         ! (explicit loops of fixed size: no temporary array - under ifx with /heap-arrays, one temporary per element
         ! and per step is allocated on the heap, which serialises the threads)
         if (allocated(blk%uax)) then
            do jj = 1, 3
               do ii = 1, 3
                  Qa(ii, jj) = blk%uax(ii + 3*(jj - 1), ee)
               end do
            end do
         else
            Qa = 0; Qa(1, 1) = 1; Qa(2, 2) = 1; Qa(3, 3) = 1
         end if
         rr = 1
         if (o6) then  ! tangent compliance: columns of Te / sqrt(r)
            do jj = 1, 6
               rr(jj) = 1.0_dp/sqrt(real(blk%hgr6(jj, ee), dp))
            end do
         end if
         call ortho_elem_compliance(Rl, Qa, mat%usr%Sref, rr, sp9)
         Sp(1, 1) = sp9(1); Sp(2, 2) = sp9(2); Sp(3, 3) = sp9(3)
         Sp(1, 2) = sp9(4); Sp(1, 3) = sp9(5); Sp(2, 3) = sp9(6)
         Sp(4, 4) = sp9(7); Sp(5, 5) = sp9(8); Sp(6, 6) = sp9(9)
         svl = vol(kk)/3.0_dp
         ! bending, zeta pattern: exx (pd(1,2)/a), eyy (pd(2,1)/b)
         dq = Sp(1, 1)*Sp(2, 2) - Sp(1, 2)**2
         q11 = Sp(2, 2)/dq; q22 = Sp(1, 1)/dq; q12 = -Sp(1, 2)/dq
         e1v = pd(1, 2)/ah; e2v = pd(2, 1)/bh
         gd(1, 2) = gd(1, 2) + svl*(q11*e1v + q12*e2v)/ah
         gd(2, 1) = gd(2, 1) + svl*(q12*e1v + q22*e2v)/bh
         ! eta pattern: exx, ezz
         dq = Sp(1, 1)*Sp(3, 3) - Sp(1, 3)**2
         q11 = Sp(3, 3)/dq; q22 = Sp(1, 1)/dq; q12 = -Sp(1, 3)/dq
         e1v = pd(1, 3)/ah; e2v = pd(3, 1)/ch
         gd(1, 3) = gd(1, 3) + svl*(q11*e1v + q12*e2v)/ah
         gd(3, 1) = gd(3, 1) + svl*(q12*e1v + q22*e2v)/ch
         ! xi pattern: eyy, ezz
         dq = Sp(2, 2)*Sp(3, 3) - Sp(2, 3)**2
         q11 = Sp(3, 3)/dq; q22 = Sp(2, 2)/dq; q12 = -Sp(2, 3)/dq
         e1v = pd(2, 3)/bh; e2v = pd(3, 2)/ch
         gd(2, 3) = gd(2, 3) + svl*(q11*e1v + q12*e2v)/bh
         gd(3, 2) = gd(3, 2) + svl*(q12*e1v + q22*e2v)/ch
         ! warping: shears xy, xz, yz
         gxy = svl/Sp(4, 4); gyz = svl/Sp(5, 5); gxz = svl/Sp(6, 6)
         g1 = pd(1, 1)/bh + pd(2, 2)/ah
         g2 = pd(1, 1)/ch + pd(3, 3)/ah
         g3 = pd(2, 2)/ch + pd(3, 3)/bh
         gd(1, 1) = gd(1, 1) + gxy*g1/bh + gxz*g2/ch
         gd(2, 2) = gd(2, 2) + gxy*g1/ah + gyz*g3/ch
         gd(3, 3) = gd(3, 3) + gxz*g2/ah + gyz*g3/bh
         ! mode xi.eta.zeta
         gd(1, 4) = vol(kk)/9.0_dp/Sp(1, 1)*pd(1, 4)/ah**2
         gd(2, 4) = vol(kk)/9.0_dp/Sp(2, 2)*pd(2, 4)/bh**2
         gd(3, 4) = vol(kk)/9.0_dp/Sp(3, 3)*pd(3, 4)/ch**2
      end subroutine ortho_hg

      !> Ratio M(deps) / maximum wave modulus for the bulk viscosity of an orthotropic material: Rayleigh quotient of
      !> the reference stiffness for the strain increment (material axes).
      real(dp) function ortho_bv_ratio(kk, ee) result(rt)
         integer, intent(in) :: kk, ee
         real(dp) :: Qa(3, 3), dm(6), num, den, sc
         integer :: ii, jj
         if (allocated(blk%uax)) then
            do jj = 1, 3
               do ii = 1, 3
                  Qa(ii, jj) = blk%uax(ii + 3*(jj - 1), ee)
               end do
            end do
         else
            Qa = 0; Qa(1, 1) = 1; Qa(2, 2) = 1; Qa(3, 3) = 1
         end if
         call voigt_to_axes(Qa, deps(:, kk), dm)
         dm(4) = 2.0_dp*dm(4); dm(5) = 2.0_dp*dm(5); dm(6) = 2.0_dp*dm(6)  ! engineering
         num = 0
         do ii = 1, 6
            sc = 0
            do jj = 1, 6
               sc = sc + mat%usr%Cref(ii, jj)*dm(jj)
            end do
            num = num + dm(ii)*sc
         end do
         den = dm(1)**2 + dm(2)**2 + dm(3)**2 + 0.5_dp*(dm(4)**2 + dm(5)**2 + dm(6)**2)
         rt = 1
         if (den > 0.0_dp .and. num > 0.0_dp) rt = min(num/(den*mat%usr%wref), 1.0_dp)
      end function ortho_bv_ratio

      !> Initial element sizes (cube root of the initial volume) for the damage evolution with Gc per unit area.
      subroutine elem_sizes()
         integer :: kk
         if (mat%dmg%wfc <= 0.0_dp) return
         do kk = 1, n
            lch(kk) = abs(blk%vol0(k1 + kk - 1))**(1.0_dp/3.0_dp)
         end do
      end subroutine elem_sizes

      !> Inactive element (eroded, failed): accumulated hourglass and distortion forces reset to zero.
      subroutine reset_hg(ee)
         integer, intent(in) :: ee
         if (allocated(blk%hgf)) blk%hgf(:, ee) = 0
         if (allocated(blk%hgo)) blk%hgo(ee) = 1
         if (allocated(blk%hgd)) blk%hgd(:, ee) = 0
         if (allocated(blk%hgr6)) blk%hgr6(:, ee) = 1
         if (allocated(blk%kdo)) blk%kdo(ee) = 0
      end subroutine reset_hg
   end subroutine hex8r_chunk

   !> Compliance of an orthotropic material in the frame of the element (axes Rl, columns), material of axes Q
   !> (columns), compliance S (engineering Voigt) possibly tangent: S' = T S T^T with T = Te diag(rr) (Te: change of
   !> basis of the engineering strains, A = Rl^T Q).
   !> sp9 = S'11, S'22, S'33, S'12, S'13, S'23, S'44, S'55, S'66. Explicit loops (without temporary).
   pure subroutine ortho_elem_compliance(Rl, Q, S, rr, sp9)
      real(dp), intent(in)  :: Rl(3, 3), Q(3, 3), S(6, 6), rr(6)
      real(dp), intent(out) :: sp9(9)
      integer, parameter :: PI(6) = [1, 2, 3, 1, 2, 3], PJ(6) = [1, 2, 3, 2, 3, 1]
      integer, parameter :: RA(9) = [1, 2, 3, 1, 1, 2, 4, 5, 6], RB(9) = [1, 2, 3, 2, 3, 3, 4, 5, 6]
      real(dp) :: A(3, 3), Te(6, 6), U(6, 6), acc
      integer :: i, j, m, ip, iq
      do j = 1, 3  ! A(i, p) = e_i . m_p
         do i = 1, 3
            A(i, j) = Rl(1, i)*Q(1, j) + Rl(2, i)*Q(2, j) + Rl(3, i)*Q(3, j)
         end do
      end do
      do j = 1, 6
         ip = PI(j); iq = PJ(j)
         do i = 1, 6
            if (j <= 3) then
               acc = A(PI(i), ip)*A(PJ(i), ip)
            else
               acc = 0.5_dp*(A(PI(i), ip)*A(PJ(i), iq) + A(PI(i), iq)*A(PJ(i), ip))
            end if
            if (i > 3) acc = 2.0_dp*acc
            Te(i, j) = acc*rr(j)
         end do
      end do
      do j = 1, 6  ! U = T S
         do i = 1, 6
            acc = 0
            do m = 1, 6
               acc = acc + Te(i, m)*S(m, j)
            end do
            U(i, j) = acc
         end do
      end do
      do i = 1, 9  ! useful terms of U T^T
         acc = 0
         do m = 1, 6
            acc = acc + U(RA(i), m)*Te(RB(i), m)
         end do
         sp9(i) = acc
      end do
   end subroutine ortho_elem_compliance

   !> Relaxation coefficient of the tangent ratio: 0.2 when decreasing, hg_rec when increasing.
   pure real(dp) function hg_relax(target, cur) result(a)
      real(dp), intent(in) :: target, cur
      a = 0.2_dp
      if (target > cur) a = hg_rec
   end function hg_relax

   !> w = components (tensorial Voigt) of Q^T V Q, V given in tensorial Voigt (11 22 33 12 23 31): tensor expressed in
   !> the axes Q (columns). Explicit loops (no temporary).
   pure subroutine voigt_to_axes(Q, v, w)
      real(dp), intent(in)  :: Q(3, 3), v(6)
      real(dp), intent(out) :: w(6)
      real(dp) :: M(3, 3), T(3, 3)
      integer :: i, j
      M(1, 1) = v(1); M(2, 2) = v(2); M(3, 3) = v(3)
      M(1, 2) = v(4); M(2, 1) = v(4); M(2, 3) = v(5); M(3, 2) = v(5); M(3, 1) = v(6); M(1, 3) = v(6)
      do j = 1, 3
         do i = 1, 3
            T(i, j) = M(i, 1)*Q(1, j) + M(i, 2)*Q(2, j) + M(i, 3)*Q(3, j)
         end do
      end do
      w(1) = Q(1, 1)*T(1, 1) + Q(2, 1)*T(2, 1) + Q(3, 1)*T(3, 1)
      w(2) = Q(1, 2)*T(1, 2) + Q(2, 2)*T(2, 2) + Q(3, 2)*T(3, 2)
      w(3) = Q(1, 3)*T(1, 3) + Q(2, 3)*T(2, 3) + Q(3, 3)*T(3, 3)
      w(4) = Q(1, 1)*T(1, 2) + Q(2, 1)*T(2, 2) + Q(3, 1)*T(3, 2)
      w(5) = Q(1, 2)*T(1, 3) + Q(2, 2)*T(2, 3) + Q(3, 2)*T(3, 3)
      w(6) = Q(1, 3)*T(1, 1) + Q(2, 3)*T(2, 1) + Q(3, 3)*T(3, 1)
   end subroutine voigt_to_axes

end module cobra_hex8r

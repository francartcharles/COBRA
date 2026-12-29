!> Phase-field fracture by LOCAL REMESHING and node splitting (instead of element erosion).
!>
!> 3D (C3D8R / C3D8 / C3D4 parts, reserve of C3D4 tetrahedra) and 2D (quadrilaterals / triangles of a plane strain,
!> plane stress or axisymmetric part, reserve of triangles of the same formulation): the description below is the 3D
!> one; in 2D the simplices are triangles, the faces are edges (crack faces = crack edges, stored with a third node 0),
!> a quadrilateral is split into 4 triangles around its central point, the crack front is a point, the measure of a
!> face is its length x thickness (planar) or the area of its ring (axisymmetric), and the principal stress of the
!> stress-based insertion is the in-plane one.
!>
!> Every rm_every steps, in each phase-field part set to 'remeshing' mode:
!>  1. candidate elements: maximum nodal d >= threshold, no node already on a crack face, outside the
!>     neighbourhood (1.5 l) of an already inserted crack except near its front;
!>  2. crack path = ridge of the d field: nodal level set phi = first moment of d along the normal n of the
!>     band within a ball of radius R = max(2 l, 2.5 h) (n: principal eigenvector of the structure tensor
!>     of grad d in the same ball, oriented step by step); phi vanishes at the middle of the band, even when
!>     d saturates at 1; phi = 0 is imposed on the front of already inserted cracks (continuity);
!>  3. cut elements (C): candidates with an edge that changes sign where d >= threshold at the cut point;
!>     transition elements (T): neighbours sharing a cut edge (no hanging node);
!>  4. conforming split: hexahedron -> 12 tetrahedra (central point; the diagonal of each face is chosen
!>     from the smallest node number, so it is identical for both neighbouring elements), then successive
!>     bisections of the tetrahedra along the cut edges, in the global order of the cut points (identical
!>     triangulation of shared faces); cut point at t = phi_a / (phi_a - phi_b), clamped to [0.2, 0.8]
!>     (no flattened element);
!>  5. crack faces = faces between child tetrahedra of C lying on opposite sides (sign of phi);
!>     splitting: for each node of these faces, connected components of its elements (adjacency through a
!>     non-cracked face); one node per component (separated crack faces, the front closes by itself);
!>  6. exact transfer (element-wise constant fields) of stresses, state variables, SDV, history H and d to
!>     the child tetrahedra; new nodes interpolated (position, velocity, acceleration, d); masses recomputed
!>     (total mass conserved), momentum conserved, mass added to tetrahedra whose critical step is below
!>     rm_dtr x the initial step;
!>  7. contact between crack faces (self-contact of the reserve block), pressures transferred to the child
!>     faces, inherited boundary conditions, phase-field Laplacian rebuilt;
!>  8. 'restored stiffness' option: elements closer than 2 l to the crack (and farther than 1.5 l from its
!>     front) are locked: the transmitted stress is kept (effective stress := degraded stress), d = 0 and
!>     the history is frozen; otherwise d is kept (discrete crack + damaged band).
!> The created tetrahedra occupy slots of the reserve block, distributed by colour (no two elements of the
!> same colour share a node: conflict-free parallel assembly). Each event is written to remesh.bin (new
!> nodes: sources and weights; created or modified elements: connectivity) for result display.
module cobra_remesh
   use cobra_kinds
   use cobra_model
   use cobra_material, only: mat_wave_modulus
   use cobra_contact, only: side_t, contact_t
   use cobra_phasefield, only: pf_assemble, pf_assemble_update, edof, pf_degrade, pf_gb, eig3
   use cobra_tet4, only: tet_bvec, tet_char_length
   use cobra_el2d, only: el2d_volume, el2d_mass, el2d_char_length, el2d_points, PM_AXI
   use cobra_hex8r, only: hex_bvec
   use cobra_kinematics, only: crit_dt
   use cobra_interaction, only: contacts_rebuild
   implicit none
   private
   public :: rm_child_init, rm_setup, rm_contacts_setup, rm_check, split_check, rm_open_output, rm_close_output, &
             rm_report, rm_side_faces, rm_restart_write, rm_restart_read, rm_lip_forces, rm_debug_elem

   real(dp), parameter :: TCLAMP = 0.2_dp  !< Minimum position of the cut point along an edge.
   !> Ridge of d: maximum ratio of the second to the first eigenvalue of the structure tensor of grad d for d to be
   !> band-shaped (above it: branch junction or plateau, no cut there).
   real(dp), save :: ISO_RATIO = -1  !< 0.5 by default (COBRA_RM_ISO environment variable: other value; > 1 disables the test).
   integer, save :: rm_dbg = -1  !< COBRA_RM_DEBUG=1: details of every search.
   integer, parameter :: HEXF(4, 6) = reshape([1,4,3,2, 5,6,7,8, 1,2,6,5, 2,3,7,6, 3,4,8,7, 4,1,5,8], [4, 6])
   integer, parameter :: TETF(3, 4) = reshape([1,3,2, 1,2,4, 2,3,4, 1,4,3], [3, 4])
   integer, parameter :: HEXE(2, 12) = reshape([1,2, 2,3, 3,4, 4,1, 5,6, 6,7, 7,8, 8,5, 1,5, 2,6, 3,7, 4,8], [2, 12])
   integer, parameter :: TETE(2, 6) = reshape([1,2, 1,3, 1,4, 2,3, 2,4, 3,4], [2, 6])
   integer, parameter :: QUADE(2, 4) = reshape([1,2, 2,3, 3,4, 4,1], [2, 4])
   integer, parameter :: TRIE(2, 3) = reshape([1,2, 2,3, 3,1], [2, 3])  !< counter-clockwise: outward edges
   real(dp), parameter :: TWOPI_ = 6.283185307179586_dp
   !> Dimension of the remeshed parts (set_dim): simplex = tetrahedron (3D) or triangle (2D); nsx vertices, nse edges SE,
   !> nsf faces SF of nfv nodes (2D: edges, SF(3, :) = 0).
   logical, save :: dim2 = .false.
   integer, save :: nsx = 4, nse = 6, nsf = 4, nfv = 3
   integer, save :: SE(2, 6) = TETE, SF(3, 4) = TETF

   !> Hash table (key: up to 4 sorted integers > 0, k(1) = 0 marks an empty slot) -> integer.
   type :: khash_t
      integer :: n = 0, cap = 0
      integer, allocatable :: k(:, :)
      integer, allocatable :: v(:)
   end type khash_t

   !> Grid of the crack faces (centres), cells of size cs.
   type :: cgrid_t
      real(dp) :: cs = 1
      type(khash_t) :: h
      integer, allocatable :: ptr(:), lst(:)
   end type cgrid_t

   !> Per-block marks (element -> flag / index).
   type :: imark_t
      integer, allocatable :: a(:)
   end type imark_t

   real(dp), save :: tmr(16) = 0  ! time (s) spent in each remeshing phase (diagnostic)
   integer(i8), save :: tck0 = 0
contains

   !> Topology of the simplices from the model dimension (model_dim > 0: triangles, otherwise tetrahedra).
   subroutine set_dim()
      dim2 = model_dim > 0
      if (dim2) then
         nsx = 3; nse = 3; nsf = 3; nfv = 2
         SE = 0; SE(:, 1:3) = TRIE
         SF = 0; SF(1:2, 1:3) = TRIE
      else
         nsx = 4; nse = 6; nsf = 4; nfv = 3
         SE = TETE; SF = TETF
      end if
   end subroutine set_dim

   !> Edges (local node pairs) of an element of nnpe nodes: hexahedron, tetrahedron, quadrilateral (2D), triangle.
   subroutine elem_edges(nnpe, ea, ne)
      integer, intent(in) :: nnpe
      integer, intent(out) :: ea(2, 12), ne
      ea = 0
      if (dim2) then
         if (nnpe == 4) then
            ne = 4; ea(:, 1:4) = QUADE
         else
            ne = 3; ea(:, 1:3) = TRIE
         end if
      else if (nnpe == 8) then
         ne = 12; ea = HEXE
      else
         ne = 6; ea(:, 1:6) = TETE
      end if
   end subroutine elem_edges

   !> The element is split around a central point (hexahedron, 2D quadrilateral).
   pure logical function has_center(nnpe)
      integer, intent(in) :: nnpe
      has_center = nnpe == 8 .or. (dim2 .and. nnpe == 4)
   end function has_center

   !> Signed measure of a simplex of vertices xx (3D: tetrahedron volume; 2D: area in the (x, y) plane).
   function simplex_vol(xx) result(v)
      real(dp), intent(in) :: xx(3, 4)
      real(dp) :: v, bb(3, 4)
      if (dim2) then
         v = 0.5_dp*((xx(1, 2) - xx(1, 1))*(xx(2, 3) - xx(2, 1)) - (xx(1, 3) - xx(1, 1))*(xx(2, 2) - xx(2, 1)))
      else
         call tet_bvec(xx, bb, v)
      end if
   end function simplex_vol

   !> Number of nodes of crack face f (2D: edge, third node 0).
   pure integer function cf_nv(m, f)
      type(model_t), intent(in) :: m
      integer, intent(in) :: f
      cf_nv = merge(2, 3, m%rm_cf(3, f) == 0)
   end function cf_nv

   !> Longest edge of crack face f (initial configuration).
   pure real(dp) function cf_size(m, f) result(h)
      type(model_t), intent(in) :: m
      integer, intent(in) :: f
      real(dp) :: x1(3), x2(3), x3(3)
      x1 = m%x0(:, m%rm_cf(1, f)); x2 = m%x0(:, m%rm_cf(2, f))
      if (m%rm_cf(3, f) == 0) then
         h = norm2(x2 - x1)
      else
         x3 = m%x0(:, m%rm_cf(3, f))
         h = max(norm2(x2 - x1), norm2(x3 - x1), norm2(x3 - x2))
      end if
   end function cf_size

   !> Distance from p to crack face f (triangle or segment).
   pure real(dp) function cf_dist(m, p, f) result(d)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: p(3)
      integer, intent(in) :: f
      if (m%rm_cf(3, f) == 0) then
         d = seg_dist(p, m%x0(:, m%rm_cf(1, f)), m%x0(:, m%rm_cf(2, f)))
      else
         d = tri_dist(p, m%x0(:, m%rm_cf(1, f)), m%x0(:, m%rm_cf(2, f)), m%x0(:, m%rm_cf(3, f)))
      end if
   end function cf_dist

   !> Distance from p to the crack front carried by face f: 3D: edges whose two nodes are not split; 2D: unsplit nodes
   !> (crack tip); huge if the face does not touch the front.
   pure real(dp) function cf_front_dist(m, p, f) result(d)
      type(model_t), intent(in) :: m
      real(dp), intent(in) :: p(3)
      integer, intent(in) :: f
      logical :: fr(3)
      integer :: k, nv
      real(dp) :: x(3, 3)
      d = huge(1.0_dp)
      nv = cf_nv(m, f)
      do k = 1, nv
         fr(k) = m%rm_twin(m%rm_cf(k, f)) == 0
         x(:, k) = m%x0(:, m%rm_cf(k, f))
      end do
      if (nv == 2) then
         do k = 1, 2
            if (fr(k)) d = min(d, norm2(p - x(:, k)))
         end do
      else
         if (fr(1) .and. fr(2)) d = min(d, seg_dist(p, x(:, 1), x(:, 2)))
         if (fr(2) .and. fr(3)) d = min(d, seg_dist(p, x(:, 2), x(:, 3)))
         if (fr(3) .and. fr(1)) d = min(d, seg_dist(p, x(:, 3), x(:, 1)))
      end if
   end function cf_front_dist

   !> Unit normal of crack face f (2D: (b - a) x e_z / |b - a|), zero for a degenerate face.
   pure function cf_normal(m, f) result(n)
      type(model_t), intent(in) :: m
      integer, intent(in) :: f
      real(dp) :: n(3), a(3), b(3)
      a = m%x0(:, m%rm_cf(1, f)); b = m%x0(:, m%rm_cf(2, f))
      if (m%rm_cf(3, f) == 0) then
         n = [b(2) - a(2), a(1) - b(1), 0.0_dp]
      else
         n = cross_(b - a, m%x0(:, m%rm_cf(3, f)) - a)
      end if
      if (norm2(n) > 0.0_dp) n = n/norm2(n)
   end function cf_normal

   !> Shares w(1:nv) of the measure of crack face f given to its nodes: 3D: area / 3; 2D planar: length x thickness th
   !> / 2; 2D axisymmetric: ring area 2 pi L (2 r_a + r_b) / 6, (r_a + 2 r_b) / 6.
   pure subroutine cf_shares(m, f, th, w)
      type(model_t), intent(in) :: m
      integer, intent(in) :: f
      real(dp), intent(in) :: th
      real(dp), intent(out) :: w(3)
      real(dp) :: a(3), b(3), ln
      w = 0
      a = m%x0(:, m%rm_cf(1, f)); b = m%x0(:, m%rm_cf(2, f))
      if (m%rm_cf(3, f) == 0) then
         ln = norm2(b - a)
         if (model_dim == 2) then
            w(1) = TWOPI_*ln*(2.0_dp*a(1) + b(1))/6.0_dp; w(2) = TWOPI_*ln*(a(1) + 2.0_dp*b(1))/6.0_dp
         else
            w(1:2) = 0.5_dp*ln*th
         end if
      else
         w = norm2(cross_(b - a, m%x0(:, m%rm_cf(3, f)) - a))/6.0_dp
      end if
   end subroutine cf_shares

   !> Maximum principal stress s1 and its direction n (2D: in-plane principal stress; 3D: eigenvalues of the tensor).
   subroutine prin_max(sv, s1, n)
      real(dp), intent(in) :: sv(6)
      real(dp), intent(out) :: s1, n(3)
      real(dp) :: a3(3, 3), w(3), vv(3, 3), c, r, th
      if (dim2) then
         c = 0.5_dp*(sv(1) + sv(2)); r = sqrt((0.5_dp*(sv(1) - sv(2)))**2 + sv(4)**2)
         s1 = c + r
         th = 0.5_dp*atan2(2.0_dp*sv(4), sv(1) - sv(2))
         n = [cos(th), sin(th), 0.0_dp]
      else
         a3(1, 1) = sv(1); a3(2, 2) = sv(2); a3(3, 3) = sv(3)
         a3(1, 2) = sv(4); a3(2, 1) = sv(4); a3(2, 3) = sv(5); a3(3, 2) = sv(5)
         a3(1, 3) = sv(6); a3(3, 1) = sv(6)
         call eig3(a3, w, vv)
         s1 = maxval(w); n = vv(:, maxloc(w, dim=1))
      end if
   end subroutine prin_max

   ! =====================================================================================
   ! Hash table
   ! =====================================================================================
   subroutine kh_init(h, nexp)
      type(khash_t), intent(inout) :: h
      integer, intent(in) :: nexp
      integer :: c
      c = 64
      do while (c < 2*max(nexp, 1))
         c = 2*c
      end do
      if (allocated(h%k)) deallocate(h%k, h%v)
      allocate(h%k(4, c), source=0); allocate(h%v(c), source=0)
      h%cap = c; h%n = 0
   end subroutine kh_init

   !> Hash of a 4-integer key into [1, cap] (cap is a power of two).
   pure integer function kh_hash(key, cap)
      integer, intent(in) :: key(4), cap
      integer(i8) :: x
      x = int(key(1), i8)*73856093_i8
      x = ieor(x, int(key(2), i8)*19349663_i8)
      x = ieor(x, int(key(3), i8)*83492791_i8)
      x = ieor(x, int(key(4), i8)*50331653_i8)
      x = ieor(x, ishft(x, -17))
      kh_hash = int(iand(x, int(cap - 1, i8))) + 1
   end function kh_hash

   !> Value stored for key (0 if absent); open addressing with linear probing.
   integer function kh_get(h, key) result(v)
      type(khash_t), intent(in) :: h
      integer, intent(in) :: key(4)
      integer :: s
      v = 0
      if (h%cap == 0) return
      s = kh_hash(key, h%cap)
      do
         if (h%k(1, s) == 0) return
         if (all(h%k(:, s) == key)) then
            v = h%v(s); return
         end if
         s = s + 1; if (s > h%cap) s = 1
      end do
   end function kh_get

   !> Inserts or updates key -> val; doubles the table when it becomes half full.
   recursive subroutine kh_put(h, key, val)
      type(khash_t), intent(inout) :: h
      integer, intent(in) :: key(4), val
      integer :: s, i
      type(khash_t) :: g
      if (h%cap == 0) call kh_init(h, 64)
      if (2*(h%n + 1) > h%cap) then  ! growth
         call kh_init(g, 2*h%cap)
         do i = 1, h%cap
            if (h%k(1, i) /= 0) call kh_put(g, h%k(:, i), h%v(i))
         end do
         call move_alloc(g%k, h%k); call move_alloc(g%v, h%v); h%cap = g%cap; h%n = g%n
      end if
      s = kh_hash(key, h%cap)
      do
         if (h%k(1, s) == 0) then
            h%k(:, s) = key; h%v(s) = val; h%n = h%n + 1; return
         end if
         if (all(h%k(:, s) == key)) then
            h%v(s) = val; return
         end if
         s = s + 1; if (s > h%cap) s = 1
      end do
   end subroutine kh_put

   !> Hash key of the edge (a, b), independent of the node order.
   pure function ekey(a, b) result(k)
      integer, intent(in) :: a, b
      integer :: k(4)
      k = [min(a, b), max(a, b), 0, 0]
   end function ekey

   !> Hash key of a face of nn nodes (sorted node numbers).
   pure function fkey(n, nn) result(k)
      integer, intent(in) :: nn
      integer, intent(in) :: n(nn)
      integer :: k(4), i, j, t
      k = 0
      k(1:nn) = n(1:nn)
      do i = 2, nn
         t = k(i); j = i - 1
         do while (j >= 1)
            if (k(j) <= t) exit
            k(j + 1) = k(j); j = j - 1
         end do
         k(j + 1) = t
      end do
   end function fkey

   ! =====================================================================================
   ! Setup
   ! =====================================================================================
   !> Reserve block: slots distributed by colour, no active element.
   subroutine rm_child_init(blk)
      type(block_t), intent(inout) :: blk
      integer :: c, e
      blk%ncolor = MAX_COLORS
      blk%rm_cap = blk%nel/MAX_COLORS
      if (blk%rm_cap < 1) error stop 'Remeshing: reserve block too small'
      allocate(blk%cptr(blk%ncolor + 1))
      do c = 1, blk%ncolor + 1
         blk%cptr(c) = 1 + (c - 1)*blk%rm_cap
      end do
      blk%cptr(blk%ncolor + 1) = min(blk%cptr(blk%ncolor + 1), blk%nel + 1)
      allocate(blk%orig(blk%nel), blk%pos(blk%nel), blk%active(blk%nel))
      do e = 1, blk%nel
         blk%orig(e) = e; blk%pos(e) = e
      end do
      blk%active = 0
      blk%conn = blk%rm_n0
      allocate(blk%rm_fill(blk%ncolor), source=0)
   end subroutine rm_child_init

   !> Remeshing arrays; nodes that may not be split (Tie, cohesive interfaces, rigid bodies).
   subroutine rm_setup(m)
      type(model_t), intent(inout) :: m
      integer :: ib, i, cb, nres
      logical :: rest
      if (.not. m%rm_on) return
      allocate(m%rm_twin(m%nnode), m%rm_crk(m%nnode), source=0)
      allocate(m%rm_hph(m%nnode), source=.false.)
      allocate(m%rm_phi(m%nnode), source=0.0_dp)
      allocate(m%rm_dref(m%nnode), source=-1.0_dp)
      allocate(m%rm_nrm(3, m%nnode), source=0.0_sp)
      allocate(m%rm_cmask(2, m%nnode), source=0_i8)
      allocate(m%rm_forb(m%nnode), source=.false.)
      allocate(m%rm_cf(3, 1024), source=0)
      if (.not. allocated(m%bcfix)) then  ! prescribed dofs (inherited by the new nodes)
         allocate(m%bcfix(3, m%nnode), source=.false.)
         do i = 1, m%nbc
            m%bcfix(m%bc_dof(i), m%bc_node(i)) = .true.
         end do
      end if
      if (allocated(m%tie_slave)) m%rm_forb = m%tie_slave == 1
      do i = 1, m%ntie
         m%rm_forb(reshape(m%ties(i)%mn, [size(m%ties(i)%mn)])) = .true.
      end do
      do i = 1, m%ncoh
         m%rm_forb(m%cohs(i)%slave) = .true.
         m%rm_forb(reshape(m%cohs(i)%mn, [size(m%cohs(i)%mn)])) = .true.
      end do
      do ib = 1, m%nblock
         if (m%blocks(ib)%rigid) m%rm_forb(reshape(m%blocks(ib)%conn, [size(m%blocks(ib)%conn)])) = .true.
      end do
      do ib = 1, m%nblock  ! node splitting blocks
         associate (blk => m%blocks(ib))
            if (.not. blk%split) cycle
            write(*, '(a,i0,a,a,a,i0,a)') '  block ', ib, ': failure by NODE SPLITTING (', trim(blk%name), &
               '): a failed point splits its node (plane normal to its max principal stress), reserve of ', &
               blk%sp_n1 - blk%sp_n0 + 1, ' nodes'
         end associate
      end do
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (blk%rm_to == 0) cycle
            cb = blk%rm_to
            if (cb < 1 .or. cb > m%nblock) error stop 'Remeshing: invalid reserve block'
            if (.not. m%blocks(cb)%rm_child) error stop 'Remeshing: the linked block is not a reserve block'
            if (m%blocks(cb)%matid /= blk%matid) error stop 'Remeshing: reserve block of another material'
            if (.not. blk%pf_on) error stop 'Remeshing: phase-field damage required'
            if (blk%etype == ETYPE_SPH) error stop 'Remeshing: not available for SPH blocks'
            allocate(blk%rm_dl(blk%nel), source=-1.0_sp)
            if (blk%rm_child) then
               allocate(blk%rm_gone(blk%nel), source=1)
               allocate(blk%rm_cc(blk%nel), source=0)
               allocate(blk%rm_ms(blk%nel), source=1.0_dp)
            else
               allocate(blk%rm_gone(blk%nel), source=0)
               blk%rm_dc = m%blocks(cb)%rm_dc; blk%rm_rest = m%blocks(cb)%rm_rest
               blk%rm_lip = m%blocks(cb)%rm_lip; blk%rm_dtr = m%blocks(cb)%rm_dtr
               blk%rm_crit = m%blocks(cb)%rm_crit
            end if
         end associate
      end do
      do cb = 1, m%nblock
         if (.not. m%blocks(cb)%rm_child) cycle
         rest = m%blocks(cb)%rm_rest
         nres = m%blocks(cb)%rm_n1 - m%blocks(cb)%rm_n0 + 1
         if (rest) then
            do ib = 1, m%nblock
               if (m%blocks(ib)%rm_to == cb) allocate(m%blocks(ib)%pf_lk(m%blocks(ib)%nel), source=0)
            end do
         end if
         write(*, '(a,i0,a,a)') '  block ', cb, ': phase-field fracture by LOCAL REMESHING of part ', &
            trim(m%blocks(cb)%name)
         associate (bk => m%blocks(cb))
            ! safety net: severely distorted created tetrahedra (small crushed tetrahedra on the crack faces, fully
            ! damaged elements with neither tensile nor shear stiffness folding around the front nodes, still shared by
            ! both crack faces: no contact possible between them) -> removed
            if (bk%ero_jmin <= 0.0_dp) bk%ero_jmin = 0.6_dp
            if (bk%ero_jmax <= 0.0_dp) bk%ero_jmax = 1.5_dp
            if (bk%ero_dtr <= 0.0_dp) bk%ero_dtr = 0.2_dp
            write(*, '(a,f5.2,a,f5.2,a,f5.2,a)') '      created elements: geometric erosion when V/V0 < ', bk%ero_jmin, &
               ' or > ', bk%ero_jmax, ' or critical step < ', bk%ero_dtr, ' x its initial value (folded / crushed)'
         end associate
         if (m%blocks(cb)%rm_crit == 1) then
            associate (bk => m%blocks(cb))
               write(*, '(a,es10.3,a,es10.3,a,i0,a,i0,a,i0,a)') '      crack insertion: nonlocal max principal stress '// &
                  '(radius ', bk%pf_l, ' m) >= ft =', bk%pf_ft, ' Pa, reserve ', bk%nel, ' elements, ', nres, &
                  ' nodes, check every ', m%rm_every, ' steps'
               write(*, '(a,es10.3,a,es10.3,a)') '      cohesive lips: extrinsic linear softening, Gf =', bk%pf_gc, &
                  ' J/m2, critical opening 2 Gf/ft =', 2.0_dp*bk%pf_gc/bk%pf_ft, ' m (phase-field d not solved)'
            end associate
         else
         write(*, '(a,f6.3,a,i0,a,i0,a,i0,a)') '      cut threshold d >= ', m%blocks(cb)%rm_dc, ', reserve ', &
            m%blocks(cb)%nel, ' elements, ', nres, ' nodes, check every ', m%rm_every, ' steps'
         end if
         write(*, '(a,a,a,a,a,f5.2,a)') '      after the cut: ', &
            trim(merge('stiffness restored near the crack (healed material, transmitted stress kept)', &
                       'damage d kept (discrete crack + damaged band)                               ', rest)) &
            //trim(merge(' [stress insertion: cohesive lips]', '                                  ', &
                         m%blocks(cb)%rm_crit == 1)), &
            ', lip contact ', trim(merge('on ', 'off', m%blocks(cb)%rm_lip)), &
            ', minimum step of the new elements ', m%blocks(cb)%rm_dtr, ' x initial (added mass)'
      end do
   end subroutine rm_setup

   !> Contact between crack faces (self-contact of the reserve block) and contact sides containing a reserve block:
   !> extended node range, faces rebuilt by the solver.
   subroutine rm_contacts_setup(m)
      type(model_t), intent(inout), target :: m
      integer :: cb, nlip, i, k, j, nlo
      integer, allocatable :: kms(:), kss(:)
      type(side_t), allocatable, target :: ns(:)
      type(contact_t), allocatable :: nc(:)
      if (.not. m%rm_on) return
      nlip = 0
      do cb = 1, m%nblock
         if (m%blocks(cb)%rm_child .and. m%blocks(cb)%rm_lip) nlip = nlip + 1
      end do
      if (nlip > 0) then
         ! sides: growth (pair pointers recomputed)
         allocate(kms(m%ncont), kss(m%ncont), source=0)
         do i = 1, m%ncont
            do k = 1, m%nside
               if (associated(m%contacts(i)%ms, m%sides(k))) kms(i) = k
               if (associated(m%contacts(i)%ss, m%sides(k))) kss(i) = k
            end do
         end do
         allocate(ns(m%nside + nlip))
         do k = 1, m%nside
            call move_side(m%sides(k), ns(k))
         end do
         deallocate(m%sides)
         allocate(m%sides(m%nside + nlip))
         do k = 1, m%nside
            call move_side(ns(k), m%sides(k))
         end do
         allocate(nc(m%ncont + nlip))
         do i = 1, m%ncont
            nc(i) = m%contacts(i)
         end do
         call move_alloc(nc, m%contacts)
         do i = 1, m%ncont
            m%contacts(i)%ms => m%sides(kms(i)); m%contacts(i)%ss => m%sides(kss(i))
         end do
         do cb = 1, m%nblock
            if (.not. (m%blocks(cb)%rm_child .and. m%blocks(cb)%rm_lip)) cycle
            m%nside = m%nside + 1; k = m%nside
            m%sides(k)%nblk = 1
            allocate(m%sides(k)%blocks(1)); m%sides(k)%blocks(1) = cb
            allocate(m%sides(k)%fn(4, 0), m%sides(k)%own(4, 0)); m%sides(k)%nf = 0
            m%ncont = m%ncont + 1
            associate (c => m%contacts(m%ncont))
               c%mu = 0; c%kinematic = .true.; c%adjust = .false.; c%self = .true.; c%coh = 0
               ! cohesive crack faces (stress-based insertion): nearly closed faces, small tetrahedra near the front:
               ! penalty (gradual corrections) rather than kinematic projection (kinematic contact kept: penalty crushes
               ! the small tetrahedra of the crack faces)
               c%ms => m%sides(k); c%ss => m%sides(k)
            end associate
            write(*, '(a,i0,a,a)') '      lip contact: self-contact of the remeshed elements (block ', cb, &
               '), frictionless, ', 'hard'
         end do
      end if
      ! sides containing a node splitting block: node range extended to its reserve, faces with paired owners
      do k = 1, m%nside
         do j = 1, m%sides(k)%nblk
            cb = m%sides(k)%blocks(j)
            if (.not. m%blocks(cb)%split) cycle
            m%sides(k)%nhi = max(m%sides(k)%nhi, m%blocks(cb)%sp_n1)
            call rm_side_faces(m, m%sides(k))
            exit
         end do
      end do
      ! sides containing a reserve block: nodes of the part and of the reserve, faces rebuilt
      do k = 1, m%nside
         do j = 1, m%sides(k)%nblk
            cb = m%sides(k)%blocks(j)
            if (.not. m%blocks(cb)%rm_child) cycle
            nlo = m%sides(k)%nlo
            if (m%sides(k)%nf == 0) nlo = huge(1)
            do i = 1, m%nblock
               if (m%blocks(i)%rm_to == cb .and. .not. m%blocks(i)%rm_child) nlo = min(nlo, int(minval(m%blocks(i)%conn)))
            end do
            m%sides(k)%nlo = min(nlo, m%blocks(cb)%rm_n0)
            m%sides(k)%nhi = max(m%sides(k)%nhi, m%blocks(cb)%rm_n1)
            call rm_side_faces(m, m%sides(k))
            exit
         end do
      end do
   contains
      !> Moves the contents of contact side a into b (allocations transferred, no copy).
      subroutine move_side(a, b)
         type(side_t), intent(inout) :: a, b
         b%nblk = a%nblk; b%nf = a%nf; b%nlo = a%nlo; b%nhi = a%nhi
         call move_alloc(a%blocks, b%blocks); call move_alloc(a%fn, b%fn); call move_alloc(a%own, b%own)
      end subroutine move_side
   end subroutine rm_contacts_setup

   !> Faces of a contact side rebuilt from the present (not replaced: active or eroded) elements of its blocks, with
   !> paired owners; a square hexahedron face covered by two tetrahedron triangles: internal triangles (owners
   !> tetrahedron + hexahedron).
   subroutine rm_side_faces(m, sd)
      type(model_t), intent(in) :: m
      type(side_t), intent(inout) :: sd
      integer :: ib, b, e, f, nf, nmax, a, k, kk, q(4), t1(3), t2(3), i1, i2, split
      integer, allocatable :: fn(:, :), own(:, :)
      logical, allocatable :: drop(:)
      type(khash_t) :: h
      nmax = 0
      do ib = 1, sd%nblk
         b = sd%blocks(ib)
         if (m%blocks(b)%etype == ETYPE_SPH) cycle
         nmax = nmax + m%blocks(b)%nel*merge(6, 4, m%blocks(b)%nnpe == 8)
         if (etype_is_2d(m%blocks(b)%etype)) nmax = nmax + m%blocks(b)%nel*4
      end do
      allocate(fn(4, max(nmax, 1)), own(4, max(nmax, 1)), source=0)
      call kh_init(h, nmax/2 + 16)
      nf = 0
      do ib = 1, sd%nblk
         b = sd%blocks(ib)
         associate (blk => m%blocks(b))
            if (blk%etype == ETYPE_SPH) cycle
            do e = 1, blk%nel
               if (allocated(blk%rm_gone)) then
                  if (blk%rm_gone(e) /= 0) cycle
               end if
               do f = 1, merge(6, 4, blk%nnpe == 8)
                  if (etype_is_2d(blk%etype)) then  ! 2D: edges (a, b) stored as the degenerate triangle (a, b, b)
                     if (f > blk%nnpe) exit
                     q = [blk%conn(f, e), blk%conn(mod(f, blk%nnpe) + 1, e), blk%conn(mod(f, blk%nnpe) + 1, e), 0]
                     k = kh_get(h, fkey(q(1:2), 2))
                  else if (blk%nnpe == 8) then
                     q = blk%conn(HEXF(:, f), e)
                     k = kh_get(h, fkey(q, 4))
                  else
                     q(1:3) = blk%conn(TETF(:, f), e); q(4) = 0
                     k = kh_get(h, fkey(q(1:3), 3))
                  end if
                  if (k == 0) then
                     nf = nf + 1
                     fn(:, nf) = q
                     own(1, nf) = b; own(2, nf) = blk%orig(e)
                     if (q(3) == q(2)) then
                        call kh_put(h, fkey(q(1:2), 2), nf)
                     else if (q(4) /= 0) then
                        call kh_put(h, fkey(q, 4), nf)
                     else
                        call kh_put(h, fkey(q(1:3), 3), nf)
                     end if
                  else
                     own(3, k) = b; own(4, k) = blk%orig(e)
                  end if
               end do
            end do
         end associate
      end do
      ! free square faces covered by two free triangles
      allocate(drop(nf), source=.false.)
      do f = 1, nf
         if (fn(4, f) == 0 .or. own(3, f) /= 0) cycle
         q = fn(:, f)
         do split = 1, 2
            if (split == 1) then
               t1 = [q(1), q(2), q(3)]; t2 = [q(1), q(3), q(4)]
            else
               t1 = [q(1), q(2), q(4)]; t2 = [q(2), q(3), q(4)]
            end if
            i1 = kh_get(h, fkey(t1, 3)); i2 = kh_get(h, fkey(t2, 3))
            if (i1 == 0 .or. i2 == 0) cycle
            if (own(3, i1) /= 0 .or. own(3, i2) /= 0) cycle
            own(3:4, i1) = own(1:2, f); own(3:4, i2) = own(1:2, f)
            drop(f) = .true.
            exit
         end do
      end do
      kk = count(.not. drop)
      if (allocated(sd%fn)) deallocate(sd%fn, sd%own)
      allocate(sd%fn(4, kk), sd%own(4, kk))
      a = 0
      do f = 1, nf
         if (drop(f)) cycle
         a = a + 1
         sd%fn(:, a) = fn(:, f); sd%own(:, a) = own(:, f)
      end do
      sd%nf = kk
   end subroutine rm_side_faces

   ! =====================================================================================
   ! Output
   ! =====================================================================================
   !> Opens remesh.bin (append: continue an existing file after a restart).
   subroutine rm_open_output(m, fname, append)
      type(model_t), intent(inout) :: m
      character(len=*), intent(in) :: fname
      logical, intent(in) :: append
      logical :: ex
      if (.not. m%rm_on) return
      inquire(file=fname, exist=ex)
      if (append .and. ex) then
         open(newunit=m%rm_unit, file=fname, access='stream', form='unformatted', status='old', &
              position='append', action='write')
      else
         open(newunit=m%rm_unit, file=fname, access='stream', form='unformatted', status='replace', action='write')
         write(m%rm_unit) 'COBRARM1', int(m%nnode, ip), int(m%nblock, ip)
         flush(m%rm_unit)
      end if
   end subroutine rm_open_output

   !> Closes remesh.bin.
   subroutine rm_close_output(m)
      type(model_t), intent(inout) :: m
      if (m%rm_unit /= -1) close(m%rm_unit)
      m%rm_unit = -1
   end subroutine rm_close_output

   !> Starts the phase timer.
   subroutine tic()
      call system_clock(tck0)
   end subroutine tic
   !> Adds the time elapsed since the last tic/toc to phase k.
   subroutine toc(k)
      integer, intent(in) :: k
      integer(i8) :: c1, rate
      call system_clock(c1, rate)
      tmr(k) = tmr(k) + real(c1 - tck0, dp)/real(rate, dp)
      tck0 = c1
   end subroutine toc

   !> End-of-run remeshing report (phase timings; COBRA_RM_DUMP: crack nodes written to a file).
   subroutine rm_report(m)
      type(model_t), intent(in) :: m
      integer :: cb, used, c, ib, nlk, u_, st_, i_
      character(len=512) :: fn_
      if (.not. m%rm_on) return
      call get_environment_variable('COBRA_RM_DUMP', fn_, status=st_)
      if (st_ == 0) then  ! diagnostic: crack nodes (crack faces / front)
         open(newunit=u_, file=trim(fn_), status='replace', action='write')
         do i_ = 1, m%nnode
            if (m%rm_crk(i_) /= 0) write(u_, '(2i9,3es16.8)') i_, m%rm_twin(i_), m%x0(:, i_) + m%u(:, i_)
         end do
         close(u_)
         if (m%rm_nlc > 0) then
            open(newunit=u_, file=trim(fn_)//'.lips', status='replace', action='write')
            do i_ = 1, m%rm_nlc
               write(u_, '(2i9,12es14.6)') m%rm_lc(:, i_), m%rm_la(i_), m%rm_lft(i_), m%rm_ldc(i_), m%rm_ldm(i_), &
                  m%rm_lk(i_), m%rm_ln(:, i_), m%u(:, m%rm_lc(2, i_)) - m%u(:, m%rm_lc(1, i_)), m%x0(1, m%rm_lc(1, i_))
            end do
            close(u_)
         end if
      end if
      do ib = 1, m%nblock
         if (m%blocks(ib)%split) write(*, '(a,i0,a,i0,a,i0,a)') '  node splitting, block ', ib, ': ', &
            m%blocks(ib)%sp_nsplit, ' node(s) split, ', count(m%blocks(ib)%sp_gp == 1), ' consumed point(s)'
      end do
      if (m%sp_on) write(*, '(a,i0,a)') '  node splitting: ', m%sp_nred, ' step(s) at the reduced step'
      if (any(m%blocks(:)%pf_on)) write(*, '(a,12(a,f8.2))') '  local remeshing time (s):', &
                                                     ' candidates', tmr(1), ' filter', tmr(2), &
         ' node-elements', tmr(3), ' level set', tmr(4), ' cut', tmr(5), ' faces/copies', tmr(13), ' split', tmr(6), &
         ' masses', tmr(7), ' loads', tmr(8), ' lock', tmr(9), ' PF matrix', tmr(10), ' contact', tmr(11)
      nlk = 0
      do ib = 1, m%nblock
         if (allocated(m%blocks(ib)%pf_lk)) nlk = nlk + count(m%blocks(ib)%pf_lk /= 0 .and. m%blocks(ib)%active /= 0)
      end do
      if (nlk > 0) write(*, '(a,i0,a)') '  local remeshing: ', nlk, ' element(s) with restored stiffness near the cracks'
      if (m%rm_nlc > 0) then
         write(*, '(a,es10.3,a)') '  local remeshing: kinetic energy removed at the events (added mass) ', &
            -m%rm_ekin, ' J'
         write(*, '(a,i0,a,i0,a,es10.3,a)') '  local remeshing: ', m%rm_nlc, ' cohesive lip pairs, ', &
            count(m%rm_ldm(1:m%rm_nlc) >= m%rm_ldc(1:m%rm_nlc)), ' fully open; cohesive area ', &
            sum(m%rm_la(1:m%rm_nlc)), ' m2'
         block
            real(dp) :: ac_, w_(3), th_
            integer :: f_
            ac_ = 0; th_ = 1
            do f_ = 1, m%nblock
               if (m%blocks(f_)%rm_child) th_ = m%blocks(f_)%thick
            end do
            do f_ = 1, m%rm_ncf
               call cf_shares(m, f_, th_, w_)
               ac_ = ac_ + sum(w_)
            end do
            write(*, '(a,es10.3,a,es10.3,a,es10.3,a)') '  local remeshing: crack faces area ', ac_, &
               ' m2, lip pair area: mean ', sum(m%rm_la(1:m%rm_nlc))/m%rm_nlc, ', max ', maxval(m%rm_la(1:m%rm_nlc)), ' m2'
         end block
         if (m%rm_nlred > 0) write(*, '(a,i0,a,es10.3,a,es10.3,a)') '  local remeshing: ', m%rm_nlred, &
            ' pair(s) with a peak traction below ft (critical opening 2Gf/ft not resolved by the time step; '// &
            'energy Gf kept): peak min ', minval(m%rm_lft(1:m%rm_nlc)), ' Pa, mean ', &
            sum(m%rm_lft(1:m%rm_nlc))/m%rm_nlc, ' Pa'
      end if
      if (any(m%blocks(:)%pf_on)) write(*, '(a,i0,a,i0,a,i0,a)') '  local remeshing: ', m%rm_ncf, ' crack faces, ', &
         count(m%rm_crk /= 0 .and. m%rm_twin /= 0), ' lip nodes, ', count(m%rm_crk /= 0 .and. m%rm_twin == 0), &
         ' crack-front nodes'
      do cb = 1, m%nblock
         associate (blk => m%blocks(cb))
            if (.not. blk%rm_child) cycle
            used = 0
            do c = 1, blk%ncolor
               used = used + blk%rm_fill(c)
            end do
            write(*, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,es10.3,a)') '  local remeshing block ', cb, ': ', blk%rm_nev, &
               ' event(s), ', blk%rm_ncut, ' elements cut, ', blk%rm_nsplit, ' nodes split, reserve used: ', &
               used, ' / ', blk%nel, ' elements, ', blk%rm_nnext - blk%rm_n0, ' nodes; added mass ', blk%rm_madd, ' kg'
         end associate
      end do
   end subroutine rm_report

   ! =====================================================================================
   ! Remeshing event
   ! =====================================================================================
   !> Search for the elements to cut and local remeshing (all concerned parts). dtnew: critical step of the created
   !> elements (added mass included); nchg: number of cut elements.
   subroutine rm_check(m, t, dtnew, nchg)
      type(model_t), intent(inout), target :: m
      real(dp), intent(in) :: t
      real(dp), intent(out) :: dtnew
      integer, intent(out) :: nchg
      integer :: cb, n
      dtnew = huge(1.0_dp); nchg = 0
      if (.not. m%rm_on) return
      do cb = 1, m%nblock
         if (.not. m%blocks(cb)%rm_child) cycle
         if (m%blocks(cb)%rm_full) cycle
         call part_event(m, cb, t, dtnew, n)
         nchg = nchg + n
      end do
   end subroutine rm_check

   ! =====================================================================================
   ! Node splitting (failure mode instead of erosion, fully integrated C3D8 / quadrilaterals)
   ! =====================================================================================
   !> Node splitting: a point g of an element that fails (material failure criteria, unchanged) marks its node (the
   !> nearest one: node g of the element) for splitting and is consumed (it does not trigger again). At the end of the
   !> step, the elements around that node are separated by the plane through the node normal to the max principal
   !> stress of the point (in-plane in 2D): the smaller group receives a copy of the node (taken from the reserve of
   !> the block), so that the faces between the two groups open (crack along the element faces). The copy inherits
   !> position, velocity, acceleration and prescribed dofs; the nodal masses are recomputed from the element
   !> contributions (momentum conserved), pressures follow the faces of the moved elements, the contact sides of the
   !> block are rebuilt (contact between the lips: self-contact of the part), and the event is written to
   !> remesh.bin. The stress of the elements relaxes by itself through the new free faces.
   subroutine split_check(m, t, nchg)
      type(model_t), intent(inout), target :: m
      real(dp), intent(in) :: t
      integer, intent(out) :: nchg
      integer, allocatable :: n2p(:), n2b(:), n2e(:), cnt(:), grp(:), lb(:), le(:), sid(:), ssrc(:), mb(:), me_(:)
      logical, allocatable :: isnew(:)
      type(imark_t), allocatable :: mk(:)
      integer :: ib, b, e, a, nd, p, ng, g, k, j, nl, na_, nb_, id, nnew, nmod, ksel, i, f, r
      real(dp) :: s1, nrm(3), xn(3), xc(3), sg, mb_, me4(4), xx(3, 4), rho
      logical :: anyp, pchg
      integer :: nc_, i_
      integer, allocatable :: cb_(:), cp_(:), co_(:)
      real(dp), allocatable :: ck_(:)
      nchg = 0
      if (.not. m%sp_on) return
      anyp = .false.
      do ib = 1, m%nblock
         if (m%blocks(ib)%split .and. m%blocks(ib)%sp_pend) anyp = .true.
      end do
      if (.not. anyp) return
      call set_dim()
      ! node -> active elements (all solid blocks)
      allocate(cnt(m%nnode + 1), source=0)
      do b = 1, m%nblock
         if (m%blocks(b)%etype == ETYPE_SPH) cycle
         do e = 1, m%blocks(b)%nel
            if (m%blocks(b)%active(e) == 0) cycle
            do a = 1, m%blocks(b)%nnpe
               nd = m%blocks(b)%conn(a, e); cnt(nd + 1) = cnt(nd + 1) + 1
            end do
         end do
      end do
      allocate(n2p(m%nnode + 1)); n2p(1) = 1
      do nd = 1, m%nnode
         n2p(nd + 1) = n2p(nd) + cnt(nd + 1)
      end do
      allocate(n2b(n2p(m%nnode + 1)), n2e(n2p(m%nnode + 1)))
      cnt = 0
      do b = 1, m%nblock
         if (m%blocks(b)%etype == ETYPE_SPH) cycle
         do e = 1, m%blocks(b)%nel
            if (m%blocks(b)%active(e) == 0) cycle
            do a = 1, m%blocks(b)%nnpe
               nd = m%blocks(b)%conn(a, e)
               k = n2p(nd) + cnt(nd); n2b(k) = b; n2e(k) = e; cnt(nd) = cnt(nd) + 1
            end do
         end do
      end do
      allocate(isnew(m%nnode), source=.false.)
      allocate(grp(64), lb(64), le(64), sid(64), ssrc(64), mb(256), me_(256))
      allocate(mk(m%nblock))
      nnew = 0; nmod = 0; pchg = .false.
      ! pending points, processed by decreasing priority: share of failed points around their node (a node all
      ! of whose points have failed opens first), then max principal stress
      nc_ = 0
      do ib = 1, m%nblock
         if (m%blocks(ib)%split .and. m%blocks(ib)%sp_pend) nc_ = nc_ + count(m%blocks(ib)%sp_gp == 2)
      end do
      allocate(cb_(nc_), cp_(nc_), ck_(nc_), co_(nc_))
      nc_ = 0
      do ib = 1, m%nblock
         associate (blk => m%blocks(ib))
            if (.not. (blk%split .and. blk%sp_pend)) cycle
            blk%sp_pend = .false.
            ng = blk%gp%nel/blk%nel
            do p = 1, blk%gp%nel
               if (blk%sp_gp(p) /= 2) cycle
               e = (p - 1)/ng + 1; g = p - ng*(e - 1)
               nd = blk%conn(g, e)
               na_ = 0; nb_ = 0
               do k = n2p(nd), n2p(nd + 1) - 1
                  b = n2b(k); j = n2e(k)
                  na_ = na_ + 1
                  if (.not. m%blocks(b)%split) cycle
                  do a = 1, m%blocks(b)%nnpe
                     if (m%blocks(b)%conn(a, j) == nd) then
                        if (m%blocks(b)%sp_gp((m%blocks(b)%gp%nel/m%blocks(b)%nel)*(j - 1) + a) /= 0) nb_ = nb_ + 1
                     end if
                  end do
               end do
               call prin_max(blk%gp%stress(:, p), s1, nrm)
               nc_ = nc_ + 1; cb_(nc_) = ib; cp_(nc_) = p
               ck_(nc_) = real(nb_, dp)/max(na_, 1) + 1.0e-3_dp*atan(max(s1, 0.0_dp)/1.0e9_dp)
            end do
         end associate
      end do
      call sort_desc(ck_, co_)
      do i_ = 1, nc_
         ib = cb_(co_(i_)); p = cp_(co_(i_))
         associate (blk => m%blocks(ib))
               ng = blk%gp%nel/blk%nel
               e = (p - 1)/ng + 1; g = p - ng*(e - 1)
               if (blk%active(e) == 0) then
                  blk%sp_gp(p) = 1; cycle
               end if
               nd = blk%conn(g, e)  ! node of the point (point g lies next to node g)
               if (isnew(nd)) then  ! copy created in this pass: retried at the next step
                  blk%sp_pend = .true.; cycle
               end if
               blk%sp_gp(p) = 1
               if (m%rm_forb(nd)) cycle  ! tie, cohesive interface, rigid body
               call prin_max(blk%gp%stress(:, p), s1, nrm)
               if (norm2(nrm) <= 0.0_dp) cycle
               xn = m%x0(:, nd) + m%u(:, nd)
               ! active elements around the node (still containing it), side of the plane
               nl = 0; na_ = 0; nb_ = 0
               do k = n2p(nd), n2p(nd + 1) - 1
                  b = n2b(k); j = n2e(k)
                  if (m%blocks(b)%active(j) == 0) cycle
                  if (.not. any(m%blocks(b)%conn(1:m%blocks(b)%nnpe, j) == nd)) cycle
                  if (nl >= size(lb)) then
                     lb = [lb, lb]; le = [le, le]; grp = [grp, grp]
                  end if
                  nl = nl + 1; lb(nl) = b; le(nl) = j
                  xc = 0
                  do a = 1, m%blocks(b)%nnpe
                     xc = xc + m%x0(:, m%blocks(b)%conn(a, j)) + m%u(:, m%blocks(b)%conn(a, j))
                  end do
                  sg = dot_product(xc/m%blocks(b)%nnpe - xn, nrm)
                  grp(nl) = merge(1, 2, sg >= 0.0_dp)
                  if (grp(nl) == 1) then
                     na_ = na_ + 1
                  else
                     nb_ = nb_ + 1
                  end if
               end do
               if (na_ == 0 .or. nb_ == 0) cycle  ! all on one side: nothing to open
               ! shielding: an element around the node already has a free face opened normal to this direction
               ! (no one-element slab: the stress of this element is being released by that face)
               if (any([(shielded(lb(k), le(k), nrm), k = 1, nl)])) cycle
               ksel = merge(1, 2, na_ < nb_)    ! the smaller group takes the copy
               if (blk%sp_next > blk%sp_n1) then
                  if (blk%sp_next == blk%sp_n1 + 1) write(*, '(a,i0,a,es11.4,a)') '  WARNING: node splitting, block ', &
                     ib, ': reserve of nodes exhausted at t = ', t, ' s (no further splitting; increase the reserve)'
                  blk%sp_next = blk%sp_n1 + 2
                  cycle
               end if
               id = blk%sp_next; blk%sp_next = blk%sp_next + 1
               call new_copy(nd, id)
               isnew(id) = .true.
               nnew = nnew + 1
               if (nnew > size(sid)) then
                  sid = [sid, sid]; ssrc = [ssrc, ssrc]
               end if
               sid(nnew) = id; ssrc(nnew) = nd
               ! elements of the selected group: node replaced, nodal masses moved
               mb_ = 0
               do k = 1, nl
                  if (grp(k) /= ksel) cycle
                  b = lb(k); j = le(k)
                  rho = m%mats(m%blocks(b)%matid)%rho0
                  do a = 1, m%blocks(b)%nnpe
                     if (m%blocks(b)%conn(a, j) /= nd) cycle
                     if (etype_is_2d(m%blocks(b)%etype)) then
                        xx = 0
                        do r = 1, m%blocks(b)%nnpe
                           xx(:, r) = m%x0(:, m%blocks(b)%conn(r, j))
                        end do
                        call el2d_mass(m%blocks(b)%etype, m%blocks(b)%pmode, m%blocks(b)%thick, rho, xx, me4)
                        mb_ = mb_ + me4(a)
                     else
                        mb_ = mb_ + rho*m%blocks(b)%vol0(j)/m%blocks(b)%nnpe
                     end if
                     m%blocks(b)%conn(a, j) = id
                  end do
                  call mark_mod(b, j)
                  call move_pressure(b, j, nd, id)
               end do
               m%mass(id) = mb_; m%mass(nd) = max(m%mass(nd) - mb_, 0.0_dp)
               do r = 1, 2
                  i = merge(nd, id, r == 1)
                  m%mass_aug(i) = m%mass(i)
                  m%inv_mass(i) = merge(1.0_dp/m%mass_aug(i), 0.0_dp, m%mass_aug(i) > 0.0_dp)
                  if (allocated(m%invm)) m%invm(:, i) = merge(0.0_dp, m%inv_mass(i), m%bcfix(:, i))
                  if (allocated(m%cinv)) m%cinv(i) = m%inv_mass(i)
               end do
               m%rm_twin(nd) = 1; m%rm_twin(id) = 1; m%rm_crk(nd) = 1; m%rm_crk(id) = 1
               call watch_node(nd); call watch_node(id)
               if (norm2(real(m%rm_nrm(:, nd), dp)) <= 0.0_dp) m%rm_nrm(:, nd) = real(nrm, sp)
               m%rm_nrm(:, id) = m%rm_nrm(:, nd)
               if (blk%sp_gf > 0.0_dp) call cohesive_pair(nd, id, merge(1.0_dp, -1.0_dp, ksel == 1)*nrm, max(s1, 0.0_dp), &
                                                         blk%sp_gf)
               blk%sp_nsplit = blk%sp_nsplit + 1
               if (blk%sp_nsplit == 1) write(*, '(a,i0,a,es11.4,a,i0,a,i0,a)') '  node splitting, block ', ib, &
                  ': first node split at t = ', t, ' s (node ', nd, ', copy ', id, ')'
         end associate
      end do
      nchg = nnew
      if (nnew == 0) return
      call write_split_event()
      ! contact sides containing a modified block: faces rebuilt (the lips become free faces)
      do k = 1, m%nside
         if (.not. any([(allocated(mk(m%sides(k)%blocks(j))%a), j = 1, m%sides(k)%nblk)])) cycle
         call rm_side_faces(m, m%sides(k))
         do j = 1, m%sides(k)%nblk
            m%blocks(m%sides(k)%blocks(j))%nact = -1  ! forced rebuild
         end do
      end do
      do i = 1, m%ncont
         if (.not. m%contacts(i)%self) cycle
         if (allocated(m%contacts(i)%n2e_ptr)) deallocate(m%contacts(i)%n2e_ptr, m%contacts(i)%n2e_b, &
                                                          m%contacts(i)%n2e_e)
      end do
      if (m%ncont > 0) then
         call contacts_rebuild(m, changed_only=.true.)
         m%cforce = .true.
      end if
   contains
      !> Node added to the nodes watched by the solver after a splitting (reduced step until the release settles).
      subroutine watch_node(k_)
         integer, intent(in) :: k_
         integer, allocatable :: w_(:)
         real(dp), allocatable :: v_(:, :)
         if (.not. allocated(m%sp_w)) allocate(m%sp_w(256), m%sp_vw(3, 256))
         if (m%sp_nw > 0) then
            if (any(m%sp_w(1:m%sp_nw) == k_)) return
         end if
         if (m%sp_nw >= size(m%sp_w)) then
            allocate(w_(2*size(m%sp_w)), v_(3, 2*size(m%sp_w)))
            w_(1:m%sp_nw) = m%sp_w(1:m%sp_nw); v_(:, 1:m%sp_nw) = m%sp_vw(:, 1:m%sp_nw)
            call move_alloc(w_, m%sp_w); call move_alloc(v_, m%sp_vw)
         end if
         m%sp_nw = m%sp_nw + 1; m%sp_w(m%sp_nw) = k_; m%sp_vw(:, m%sp_nw) = m%v(:, k_)
      end subroutine watch_node

      !> Element j of block b has a face (edge in 2D) all of whose nodes were split with a normal close to n_.
      logical function shielded(b_, j_, n_)
         integer, intent(in) :: b_, j_
         real(dp), intent(in) :: n_(3)
         integer, parameter :: hf(4, 6) = reshape([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 6, 5, 2, 3, 7, 6, 3, 4, 8, 7, &
                                                   4, 1, 5, 8], [4, 6])
         integer, parameter :: qf(2, 4) = reshape([1, 2, 2, 3, 3, 4, 4, 1], [2, 4])
         logical :: ok(8)
         integer :: a_, nn_
         shielded = .false.
         nn_ = m%blocks(b_)%nnpe
         if (nn_ > 8) return
         do a_ = 1, nn_
            associate (q_ => m%rm_nrm(:, m%blocks(b_)%conn(a_, j_)))
               ok(a_) = abs(dot_product(real(q_, dp), n_)) > 0.7_dp*max(norm2(real(q_, dp))*norm2(n_), tiny(1.0_dp))
            end associate
         end do
         if (nn_ == 8) then
            do a_ = 1, 6
               if (all(ok(hf(:, a_)))) shielded = .true.
            end do
         else if (nn_ == 4 .and. etype_is_2d(m%blocks(b_)%etype)) then
            do a_ = 1, 4
               if (all(ok(qf(:, a_)))) shielded = .true.
            end do
         else  ! triangle (edge: 2 nodes), tetrahedron (face: 3 nodes)
            shielded = count(ok(1:nn_)) >= nn_ - 1
         end if
      end function shielded

      !> Order ord of the keys by decreasing value (Shell sort).
      subroutine sort_desc(key_, ord_)
         real(dp), intent(in) :: key_(:)
         integer, intent(out) :: ord_(:)
         integer :: n_, h_, i2, j2, t_
         n_ = size(key_)
         ord_ = [(i2, i2 = 1, n_)]
         h_ = 1
         do while (h_ < n_/3)
            h_ = 3*h_ + 1
         end do
         do while (h_ >= 1)
            do i2 = h_ + 1, n_
               t_ = ord_(i2); j2 = i2
               do while (j2 > h_)
                  if (key_(ord_(j2 - h_)) >= key_(t_)) exit
                  ord_(j2) = ord_(j2 - h_); j2 = j2 - h_
               end do
               ord_(j2) = t_
            end do
            h_ = h_/3
         end do
      end subroutine sort_desc

      !> New node id: copy of node nd (kinematics, prescribed dofs).
      subroutine new_copy(nd_, id_)
         integer, intent(in) :: nd_, id_
         integer :: d_, i_
         m%x0(:, id_) = m%x0(:, nd_); m%u(:, id_) = m%u(:, nd_); m%v(:, id_) = m%v(:, nd_); m%a(:, id_) = m%a(:, nd_)
         if (m%pf_nb > 0) m%pf_d(id_) = m%pf_d(nd_)
         m%rm_dref(id_) = -1; m%rm_cmask(:, id_) = 0
         do d_ = 1, 3
            m%bcfix(d_, id_) = m%bcfix(d_, nd_)
            if (.not. m%bcfix(d_, nd_)) cycle
            do i_ = m%nbc, 1, -1  ! value of the last condition of that dof
               if (m%bc_node(i_) == nd_ .and. m%bc_dof(i_) == d_) then
                  m%bc_node = [m%bc_node, int(id_, ip)]; m%bc_dof = [m%bc_dof, int(d_, ip)]
                  m%bc_val = [m%bc_val, m%bc_val(i_)]; m%nbc = m%nbc + 1
                  m%bc_v0 = [m%bc_v0, m%bc_v0(i_)]; m%bc_amp = [m%bc_amp, m%bc_amp(i_)]
                  exit
               end if
            end do
         end do
         if (allocated(m%inel)) m%inel(id_) = .true.
      end subroutine new_copy

      !> Cohesive release of a split node: pair (node nd_, copy id_) of the extrinsic linear softening law of the
      !> lips (peak ft_ = principal stress of the failed point, energy gf_, normal n_ from the node towards the copy),
      !> tributary area = shares of the faces just opened (faces of the moved elements containing the copy and still
      !> containing the node on the other side: 3D quadrilateral area / 4; 2D length x thickness / 2, ring in
      !> axisymmetry). Initial stiffness and peak bounded for the explicit step as for the cohesive lips of the
      !> remeshing.
      subroutine cohesive_pair(nd_, id_, n_, ft_, gf_)
         integer, intent(in) :: nd_, id_
         real(dp), intent(in) :: n_(3), ft_, gf_
         integer :: k_, b_, j_, f_, a_, q_(4), r_, kk_, bo_, jo_, nq_, h_
         real(dp) :: ar_, mr_, kc_, tp_, dtl_, p_(3, 4), w_
         logical :: shared_
         if (ft_ <= 0.0_dp) return
         ar_ = 0
         do k_ = 1, nl
            if (grp(k_) /= ksel) cycle
            b_ = lb(k_); j_ = le(k_)
            nq_ = merge(2, 4, etype_is_2d(m%blocks(b_)%etype))
            do f_ = 1, merge(m%blocks(b_)%nnpe, 6, nq_ == 2)
               if (nq_ == 2) then
                  q_(1:2) = [m%blocks(b_)%conn(f_, j_), m%blocks(b_)%conn(mod(f_, m%blocks(b_)%nnpe) + 1, j_)]
               else
                  q_ = m%blocks(b_)%conn(HEXF(:, f_), j_)
               end if
               if (.not. any(q_(1:nq_) == id_)) cycle
               shared_ = .false.  ! same face (with the original node) on an element of the other group
               do kk_ = 1, nl
                  if (grp(kk_) == ksel) cycle
                  bo_ = lb(kk_); jo_ = le(kk_)
                  h_ = 0
                  do r_ = 1, nq_
                     a_ = merge(nd_, q_(r_), q_(r_) == id_)
                     if (any(m%blocks(bo_)%conn(1:m%blocks(bo_)%nnpe, jo_) == a_)) h_ = h_ + 1
                  end do
                  if (h_ == nq_) then
                     shared_ = .true.; exit
                  end if
               end do
               if (.not. shared_) cycle
               do r_ = 1, nq_
                  p_(:, r_) = m%x0(:, q_(r_))
               end do
               if (nq_ == 2) then
                  w_ = norm2(p_(:, 2) - p_(:, 1))
                  if (model_dim == 2) then
                     w_ = TWOPI_*w_*(2.0_dp*m%x0(1, id_) + m%x0(1, merge(q_(2), q_(1), q_(1) == id_)))/6.0_dp
                  else
                     w_ = 0.5_dp*w_*m%blocks(b_)%thick
                  end if
               else
                  w_ = 0.5_dp*norm2(cross_(p_(:, 3) - p_(:, 1), p_(:, 4) - p_(:, 2)))/4.0_dp
               end if
               ar_ = ar_ + w_
            end do
         end do
         if (ar_ <= 0.0_dp) return
         dtl_ = max(m%dtn, m%dt_nom)  ! nominal step: stiffness not lowered when the reduced step ends
         if (.not. dtl_ > 0.0_dp) dtl_ = m%rm_dt0
         mr_ = m%mass(nd_)*m%mass(id_)/max(m%mass(nd_) + m%mass(id_), tiny(1.0_dp))
         kc_ = 0.2_dp*mr_/(max(dtl_, tiny(1.0_dp))**2*ar_)
         tp_ = ft_
         if (2.0_dp*gf_*kc_ < tp_**2) then
            tp_ = sqrt(2.0_dp*gf_*kc_); m%rm_nlred = m%rm_nlred + 1
         end if
         call lip_grow(m, m%rm_nlc + 1)
         m%rm_nlc = m%rm_nlc + 1; k_ = m%rm_nlc
         m%rm_lc(:, k_) = [nd_, id_]; m%rm_la(k_) = ar_; m%rm_ln(:, k_) = n_/max(norm2(n_), tiny(1.0_dp))
         m%rm_lft(k_) = tp_; m%rm_ldc(k_) = 2.0_dp*gf_/tp_; m%rm_ldm(k_) = 0; m%rm_lk(k_) = kc_
         m%rm_lt(:, k_) = 0; m%rm_lo(:, k_) = 0
      end subroutine cohesive_pair

      !> Element (b_, e_) recorded as modified (once per pass).
      subroutine mark_mod(b_, e_)
         integer, intent(in) :: b_, e_
         if (.not. allocated(mk(b_)%a)) allocate(mk(b_)%a(m%blocks(b_)%nel), source=0)
         if (mk(b_)%a(e_) /= 0) return
         nmod = nmod + 1
         if (nmod > size(mb)) then
            mb = [mb, mb]; me_ = [me_, me_]
         end if
         mb(nmod) = b_; me_(nmod) = e_; mk(b_)%a(e_) = nmod
      end subroutine mark_mod

      !> Pressure faces owned by element (b_, e_): node nd_ replaced by its copy id_.
      subroutine move_pressure(b_, e_, nd_, id_)
         integer, intent(in) :: b_, e_, nd_, id_
         integer :: l_, f_, a_
         do l_ = 1, m%npl
            associate (pl => m%ploads(l_))
               do f_ = 1, pl%nf
                  if (pl%own(1, f_) /= b_ .or. pl%own(2, f_) /= e_) cycle
                  do a_ = 1, 4
                     if (pl%fn(a_, f_) == nd_) pl%fn(a_, f_) = int(id_, ip)
                  end do
               end do
            end associate
         end do
      end subroutine move_pressure

      !> Event record (remesh.bin, as a remeshing event without created elements): new nodes (source, weight 1,
      !> initial position) and modified elements.
      subroutine write_split_event()
         integer :: k_, cc(8)
         integer(ip) :: sr(8)
         real(dp) :: ww(8)
         if (m%rm_unit == -1) return
         write(m%rm_unit) 2_ip, t, int(nnew, ip), int(nmod, ip), 0_ip
         do k_ = 1, nnew
            sr = 0; ww = 0; sr(1) = int(ssrc(k_), ip); ww(1) = 1
            write(m%rm_unit) int(sid(k_), ip), 1_ip, sr, ww, m%x0(:, sid(k_))
         end do
         do k_ = 1, nmod
            cc = 0; cc(1:m%blocks(mb(k_))%nnpe) = m%blocks(mb(k_))%conn(:, me_(k_))
            write(m%rm_unit) int(mb(k_), ip), int(m%blocks(mb(k_))%orig(me_(k_)), ip), &
               int(m%blocks(mb(k_))%nnpe, ip), int(cc, ip)
         end do
         flush(m%rm_unit)
      end subroutine write_split_event
   end subroutine split_check

   !> Remeshing event of one part (reserve block cb): candidates, level set, cut elements, split, commit to the model.
   subroutine part_event(m, cb, t, dtnew, nchg)
      type(model_t), intent(inout), target :: m
      integer, intent(in) :: cb
      real(dp), intent(in) :: t
      real(dp), intent(inout) :: dtnew
      integer, intent(out) :: nchg
      ! blocks of the part
      integer :: pbl(64), npb
      ! node -> elements adjacency (active, not replaced)
      integer, allocatable :: n2p(:), n2b(:), n2e(:)
      ! candidates, cut elements
      integer, allocatable :: kb(:), ke(:)
      integer :: nk, nC
      integer, allocatable :: cbl(:), cel(:)
      real(dp), allocatable :: phv(:)
      type(imark_t), allocatable :: fl(:), cen(:)
      ! new nodes (indices base .. base + nnew - 1)
      integer :: base, nnew
      integer, allocatable :: nsrc(:), src(:, :)
      real(dp), allocatable :: wsr(:, :), tx0(:, :), tu(:, :), tv(:, :), ta(:, :), td(:)
      ! cut edges
      type(khash_t) :: he
      integer, allocatable :: eda(:), edb(:), edp(:), edmb(:), edme(:)
      real(dp), allocatable :: edt(:)
      integer :: ned
      ! child tetrahedra
      integer :: nch
      integer, allocatable :: cv(:, :), cpb(:), cpe(:), cfl(:), csd(:), ccol(:), cslot(:)
      ! connectivity changes of existing elements
      integer :: nmod
      integer, allocatable :: mdb(:), mde(:), mda(:), mdo(:), mdn(:)
      ! parents
      integer :: npar
      integer, allocatable :: prb(:), pre(:)
      integer :: attempt, i, j, ib, e, a, ok
      logical :: success
      real(dp) :: sig(3)
      real(dp), allocatable :: cfn(:, :)
      logical, allocatable :: relnode(:)
      logical, allocatable :: isonode(:)  ! nodes where d is not band-shaped (junction, plateau)
      ! elements whose contribution to the phase-field Laplacian changes (incremental update)
      integer, allocatable :: rcb(:), rce(:), rcd(:, :), rcn(:)
      integer :: nrc
      type(khash_t) :: hrc
      ! stress-based insertion: non-local stress of the candidates, cohesive pairs created
      logical :: scrit
      real(dp), allocatable :: snl(:, :), pcd(:, :), pcf(:)
      integer, allocatable :: pcn(:, :), comp_cur(:)
      integer :: npc, k_cur, niso_
      real(dp) :: vmin_  ! minimum volume of a created tetrahedron (stress-based insertion)
      integer, allocatable :: cfp(:), cfl_(:), cfc_(:)
      character(len=32) :: dbgs
      integer :: dbgn
      integer, allocatable :: ksd(:)
      real(sp), allocatable :: nrmall(:, :)
      type(imark_t), allocatable :: candm(:)
      integer :: npro, nbad_
      ! variables shared by the internal procedures
      integer, allocatable :: loc0(:), stk(:, :), lb(:), le(:), lc(:), par(:), fnn(:, :), ownl(:, :)
      real(dp), allocatable :: facl(:)
      integer(i8), allocatable :: tmask(:, :), oldmask(:, :)
      type(khash_t) :: hm, hco
      integer, allocatable :: locn(:)
      integer(i8), allocatable :: fresh(:, :)
      integer :: nloc, pp, nadd, nset, setn(16)
      nchg = 0
      call set_dim()
      if (rm_dbg < 0) then
         call get_environment_variable('COBRA_RM_DEBUG', status=ok)
         rm_dbg = merge(1, 0, ok == 0)
      end if
      npb = 0
      do ib = 1, m%nblock
         if (m%blocks(ib)%rm_to == cb) then
            npb = npb + 1
            if (npb > size(pbl)) error stop 'Remeshing: too many blocks in the part'
            pbl(npb) = ib
         end if
      end do
      ! --- 1. candidates ------------------------------------------------------------------
      scrit = m%blocks(cb)%rm_crit == 1
      if (ISO_RATIO < 0.0_dp) then
         block
            character(len=32) :: ev_
            integer :: st_
            ISO_RATIO = 0.5_dp
            call get_environment_variable('COBRA_RM_ISO', ev_, status=st_)
            if (st_ == 0) read(ev_, *) ISO_RATIO
         end block
      end if
      npc = 0
      vmin_ = 0
      call tic()
      if (scrit) then
         call find_candidates_stress()
      else
         call find_candidates()
      end if
      call toc(1)
      if (nk == 0) return
      call near_crack_filter()
      call toc(2)
      if (nk == 0) return
      if (scrit) then
         if (all(ksd(1:nk) == 0)) return
      end if
      ! same candidates, damage unchanged since the last unsuccessful search: nothing to do
      if (.not. scrit) then
      sig = 0
      do i = 1, nk
         sig(1) = sig(1) + real(kb(i), dp)*1.0e6_dp + real(ke(i), dp)
         sig(2) = sig(2) + sum(m%pf_d(m%blocks(kb(i))%conn(1:m%blocks(kb(i))%nnpe, ke(i))))
      end do
      sig(3) = nk
      if (abs(sig(1) - m%blocks(cb)%rm_sig(1)) < 0.5_dp .and. abs(sig(3) - m%blocks(cb)%rm_sig(3)) < 0.5_dp .and. &
          abs(sig(2) - m%blocks(cb)%rm_sig(2)) < 1.0e-3_dp*nk) return
      m%blocks(cb)%rm_sig = sig
      end if
      ! --- 2. level set phi (ridge of d, or planes normal to the principal stress) -----------------
      call tic()
      if (.not. scrit) call build_n2e()
      call toc(3)
      allocate(phv(m%nnode), source=0.0_dp)
      allocate(nrmall(3, m%nnode), source=0.0_sp)
      if (scrit) then
         call plane_set()
      else
         call level_set()
      end if
      call toc(4)
      ! --- 3. cut elements: sign change along an edge --------------------------------------
      allocate(cbl(nk), cel(nk))
      allocate(candm(m%nblock))
      do i = 1, npb
         allocate(candm(pbl(i))%a(m%blocks(pbl(i))%nel), source=0)
      end do
      nC = 0; niso_ = 0
      do i = 1, nk
         ! (junction / plateau: no cut here; retried at the next searches without storing its d: the band may form
         ! later)
         if (allocated(isonode) .and. .not. scrit) then
            if (2*count(isonode(m%blocks(kb(i))%conn(1:m%blocks(kb(i))%nnpe, ke(i)))) >= m%blocks(kb(i))%nnpe) then
               ksd(i) = -1; niso_ = niso_ + 1
               cycle
            end if
         end if
         candm(kb(i))%a(ke(i)) = i
         if (ksd(i) == 0) cycle
         if (sign_change(kb(i), ke(i), merge(m%blocks(kb(i))%rm_dc, 0.75_dp*m%blocks(kb(i))%rm_dc, ksd(i) == 1))) then
            nC = nC + 1; cbl(nC) = kb(i); cel(nC) = ke(i)
         end if
      end do
      if (rm_dbg < 0) then
         call get_environment_variable('COBRA_RM_DEBUG', status=ok)
         rm_dbg = merge(1, 0, ok == 0)
      end if
      if (rm_dbg == 1) write(*, '(a,es11.4,a,i0,a,i0,a,i0)') '  [rm] t = ', t, ' candidates ', nk, ' sign change ', nC, &
         ' not band-like (junction / plateau) ', niso_
      call get_environment_variable('COBRA_RM_NODE', dbgs, status=ok)
      if (ok == 0) then  ! diagnostic: candidate elements around a node
         read(dbgs, *) dbgn
         do i = 1, nk
            if (.not. any(m%blocks(kb(i))%conn(1:m%blocks(kb(i))%nnpe, ke(i)) == dbgn)) cycle
            write(*, '(a,es11.4,a,i0,a,i0,a,i0,a,l1)') '  [rmn] t = ', t, ' el ', kb(i), ':', ke(i), ' ksd ', ksd(i), &
               ' cut ', any(cbl(1:nC) == kb(i) .and. cel(1:nC) == ke(i))
            do e = 1, m%blocks(kb(i))%nnpe
               ib = m%blocks(kb(i))%conn(e, ke(i))
               write(*, '(a,i8,a,es11.3,a,f6.3,a,i2,i2,l2)') '  [rmn]     node ', ib, ' phi ', phv(ib), ' d ', m%pf_d(ib), &
                  ' crk/twin ', m%rm_crk(ib), m%rm_twin(ib), m%rm_hph(ib)
            end do
         end do
      end if
      do i = 1, nk  ! seeds examined (those that will be cut disappear)
         if (scrit) exit
         if (ksd(i) == 1) m%blocks(kb(i))%rm_dl(ke(i)) = &
            real(maxval(m%pf_d(m%blocks(kb(i))%conn(1:m%blocks(kb(i))%nnpe, ke(i)))), sp)
      end do
      if (nC == 0) return
      allocate(fl(m%nblock), cen(m%nblock))
      do i = 1, npb
         allocate(fl(pbl(i))%a(m%blocks(pbl(i))%nel), cen(pbl(i))%a(m%blocks(pbl(i))%nel), source=0)
      end do
      base = m%blocks(cb)%rm_nnext
      success = .false.
      nbad_ = 0
      call tic()
      do attempt = 1, 40
         call build(ok)
         if (rm_dbg == 1) write(*, '(a,i0,a,i0,a,i0)') '  [rm]   attempt ', attempt, ' result ', ok, ' nC ', nC
         if (ok < 0) exit  ! reserve exhausted
         if (ok == 0) then  ! overly distorted elements removed
            nbad_ = nbad_ + 1
            if (nC == 0 .or. nbad_ > 4) exit
            cycle
         end if
         ! closure: candidate transition elements crossed by the ridge -> cut as well
         npro = 0
         do i = 1, npb
            ib = pbl(i)
            do e = 1, m%blocks(ib)%nel
               if (fl(ib)%a(e) /= 2) cycle
               if (candm(ib)%a(e) == 0) cycle
               if (.not. sign_change(ib, e, 0.75_dp*m%blocks(ib)%rm_dc)) cycle
               if (any(cbl(1:nC) == ib .and. cel(1:nC) == e)) cycle
               if (nC >= size(cbl)) then
                  cbl = [cbl, cbl]; cel = [cel, cel]
               end if
               nC = nC + 1; cbl(nC) = ib; cel(nC) = e; npro = npro + 1
            end do
         end do
         if (rm_dbg == 1 .and. npro > 0) write(*, '(a,i0)') '  [rm]   closure: transition elements cut ', npro
         if (npro == 0) then
            success = .true.; exit
         end if
      end do
      call toc(5)
      if (.not. success) return
      call commit()
      m%blocks(cb)%rm_sig = -1
   contains
      ! ---------------------------------------------------------------------------------
      subroutine build_n2e()
         integer :: ii, b, ee, aa, nd
         integer, allocatable :: cnt(:)
         allocate(cnt(m%nnode + 1), source=0)
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               do ee = 1, blk%nel
                  if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0) cycle
                  do aa = 1, blk%nnpe
                     nd = blk%conn(aa, ee); cnt(nd) = cnt(nd) + 1
                  end do
               end do
            end associate
         end do
         if (allocated(n2p)) deallocate(n2p, n2b, n2e)
         allocate(n2p(m%nnode + 1)); n2p(1) = 1
         do nd = 1, m%nnode
            n2p(nd + 1) = n2p(nd) + cnt(nd)
         end do
         allocate(n2b(max(n2p(m%nnode + 1) - 1, 1)), n2e(max(n2p(m%nnode + 1) - 1, 1)))
         cnt = 0
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               do ee = 1, blk%nel
                  if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0) cycle
                  do aa = 1, blk%nnpe
                     nd = blk%conn(aa, ee)
                     n2b(n2p(nd) + cnt(nd)) = b; n2e(n2p(nd) + cnt(nd)) = ee; cnt(nd) = cnt(nd) + 1
                  end do
               end do
            end associate
         end do
      end subroutine build_n2e

      !> Candidates: maximum nodal d >= dlow = 0.75 x threshold (not replaced, not cracked, splittable nodes). Seeds
      !> (ksd): 1 = d >= threshold, no crack-face node, new damage; 2 = contains a front node (crack to extend, dangling
      !> points to resolve). The other candidates are only used for closure (neighbours crossed by the ridge, cut
      !> together with the seeds: no dangling point).
      subroutine find_candidates()
         integer :: ii, b, ee, aa, nd, ns
         logical :: bad, front, twin, rel
         real(dp) :: dmx, dlow
         nk = 0; ns = 0
         allocate(kb(64), ke(64), ksd(64))
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               dlow = 0.75_dp*blk%rm_dc
               do ee = 1, blk%nel
                  if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0) cycle
                  dmx = maxval(m%pf_d(blk%conn(1:blk%nnpe, ee)))
                  if (dmx < dlow) cycle
                  rel = reloaded(b, ee)  ! healed then reloaded: new damage
                  if (allocated(blk%rm_cc)) then
                     if (blk%rm_cc(ee) /= 0 .and. .not. rel) cycle  ! already crossed by the crack
                  end if
                  bad = .false.; front = .false.; twin = .false.
                  do aa = 1, blk%nnpe
                     nd = blk%conn(aa, ee)
                     if (m%rm_forb(nd)) bad = .true.
                     if (m%rm_twin(nd) /= 0) twin = .true.
                     if (m%rm_crk(nd) /= 0 .and. m%rm_twin(nd) == 0) front = .true.
                  end do
                  if (bad) cycle
                  nk = nk + 1
                  if (nk > size(kb)) then
                     kb = [kb, kb]; ke = [ke, ke]; ksd = [ksd, ksd]
                  end if
                  kb(nk) = b; ke(nk) = ee; ksd(nk) = 0
                  if (front) then
                     ksd(nk) = 2
                  else if (dmx >= blk%rm_dc .and. (.not. twin .or. rel) .and. &
                           dmx - real(blk%rm_dl(ee), dp) >= 0.01_dp) then
                     ksd(nk) = 1
                  end if
                  if (ksd(nk) > 0) ns = ns + 1
               end do
            end associate
         end do
         if (ns == 0) nk = 0
      end subroutine find_candidates

      !> Stress-based insertion: candidates = elements whose NON-LOCAL maximum principal stress (weighted average w = 1
      !> - r/R, R = l, over the elements of the ball, without crossing crack faces) reaches 0.75 ft (closure of the
      !> cuts); seeds: >= ft (element ft, Weibull distribution included), with no crack-face node (2: touches the front
      !> of an inserted crack). snl: non-local stress.
      subroutine find_candidates_stress()
         integer :: ii, b, ee, aa, nd, ns, k2
         logical :: bad, front, twin
         real(dp) :: ft_, sv(6), gb, a3(3, 3), w(3), vv(3, 3)
         integer, allocatable :: flg(:)
         nk = 0; ns = 0
         allocate(kb(64), ke(64), ksd(64))
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               allocate(flg(blk%nel))
               call stress_flags(m%blocks(b), flg)
               do ee = 1, blk%nel
                  if (flg(ee) == 0) cycle
                  if (allocated(blk%rm_cc)) then
                     if (blk%rm_cc(ee) /= 0) cycle  ! already crossed by the crack
                  end if
                  bad = .false.
                  do aa = 1, blk%nnpe
                     if (m%rm_forb(blk%conn(aa, ee))) bad = .true.
                  end do
                  if (bad) cycle
                  nk = nk + 1
                  if (nk > size(kb)) then
                     kb = [kb, kb]; ke = [ke, ke]; ksd = [ksd, ksd]
                  end if
                  kb(nk) = b; ke(nk) = ee; ksd(nk) = 0
               end do
               deallocate(flg)
            end associate
         end do
         if (nk == 0) return
         call tic()
         call build_n2e()
         call toc(3)
         if (allocated(snl)) deallocate(snl)
         allocate(snl(6, nk))
         call nonlocal_stress()
         k2 = 0  ! seeds, candidates >= 0.75 ft (non-local)
         do ii = 1, nk
            b = kb(ii); ee = ke(ii)
            associate (blk => m%blocks(b))
               ft_ = blk%pf_ft
               if (allocated(blk%pf_fte)) ft_ = blk%pf_fte(ee)
               sv = snl(:, ii)
               call prin_max(sv, w(1), vv(:, 1))
               w(2:3) = -huge(1.0_dp)
               if (maxval(w) < 0.75_dp*ft_) cycle
               front = .false.; twin = .false.
               do aa = 1, blk%nnpe
                  nd = blk%conn(aa, ee)
                  if (m%rm_twin(nd) /= 0) twin = .true.
                  if (m%rm_crk(nd) /= 0 .and. m%rm_twin(nd) == 0) front = .true.
               end do
               k2 = k2 + 1
               kb(k2) = b; ke(k2) = ee; snl(:, k2) = sv; ksd(k2) = 0
               if (maxval(w) >= ft_ .and. .not. twin) then
                  ksd(k2) = merge(2, 1, front); ns = ns + 1
                  if (rm_dbg == 1) write(*, '(a,i0,a,i0,a,f7.3,a,f7.3,a,3es11.3,a,3f7.3)') '  [rm]   seed ', b, ':', ee, &
                     ' s1nl/ft ', maxval(w)/ft_, ' s1loc/ft ', s1loc(b, ee)/ft_, ' x ', &
                     sum(m%x0(:, blk%conn(1:blk%nnpe, ee)), dim=2)/blk%nnpe, ' n ', vv(:, 1)
               end if
            end associate
         end do
         nk = k2
         if (ns == 0) nk = 0
         if (nk > 0) call front_extend()
         if (rm_dbg == 1) write(*, '(a,es11.4,a,i0,a,i0)') '  [rm] t = ', t, ' stress candidates ', nk, ' seeds ', ns
      end subroutine find_candidates_stress

      !> Extension: the front stress reaches ft (seed touching the front) -> the uncrossed elements around its front
      !> nodes become seeds (same stress, plane through the front), whatever their own stress (the peak is carried by
      !> the small tetrahedra at the tip).
      subroutine front_extend()
         type(khash_t) :: hk
         integer :: i_, j_, a_, r_, b_, e_, nd_, n1_, k_
         logical :: ok_
         real(dp), allocatable :: s2_(:, :)
         call kh_init(hk, 2*nk + 64)
         do i_ = 1, nk
            call kh_put(hk, [kb(i_), ke(i_), 0, 0], i_)
         end do
         n1_ = nk
         do i_ = 1, n1_
            if (ksd(i_) /= 2) cycle
            do a_ = 1, m%blocks(kb(i_))%nnpe
               nd_ = m%blocks(kb(i_))%conn(a_, ke(i_))
               if (m%rm_crk(nd_) == 0 .or. m%rm_twin(nd_) /= 0) cycle
               do r_ = n2p(nd_), n2p(nd_ + 1) - 1
                  b_ = n2b(r_); e_ = n2e(r_)
                  k_ = kh_get(hk, [b_, e_, 0, 0])
                  if (k_ > 0) then
                     if (ksd(k_) == 0) then
                        ksd(k_) = 1; snl(:, k_) = snl(:, i_)
                     end if
                     cycle
                  end if
                  associate (bk => m%blocks(b_))
                     if (allocated(bk%rm_cc)) then
                        if (bk%rm_cc(e_) /= 0) cycle
                     end if
                     ok_ = .true.
                     do j_ = 1, bk%nnpe
                        if (m%rm_forb(bk%conn(j_, e_)) .or. m%rm_twin(bk%conn(j_, e_)) /= 0) ok_ = .false.
                     end do
                  end associate
                  if (.not. ok_) cycle
                  nk = nk + 1
                  if (nk > size(kb)) then
                     kb = [kb, kb]; ke = [ke, ke]; ksd = [ksd, ksd]
                  end if
                  if (nk > size(snl, 2)) then
                     allocate(s2_(6, 2*size(snl, 2))); s2_(:, 1:size(snl, 2)) = snl; call move_alloc(s2_, snl)
                  end if
                  kb(nk) = b_; ke(nk) = e_; ksd(nk) = 1; snl(:, nk) = snl(:, i_)
                  call kh_put(hk, [b_, e_, 0, 0], nk)
               end do
            end do
         end do
      end subroutine front_extend

      !> Local maximum principal stress of element e_ of block b_.
      real(dp) function s1loc(b_, e_)
         integer, intent(in) :: b_, e_
         real(dp) :: v_(3), q_(6)
         q_ = m%blocks(b_)%stress(:, e_)
         call prin_max(q_, s1loc, v_)
      end function s1loc
      !> Non-local stress of the candidates (module procedure, explicit arguments).
      subroutine nonlocal_stress()
         call nonlocal_avg(m, nk, kb, ke, npb, pbl, n2p, n2b, n2e, m%blocks(cb)%pf_l, snl)
      end subroutine nonlocal_stress

      !> Stress-based insertion: level set at the candidate nodes = weighted average (w = 1 - r/Rs) of the signed
      !> distances to the seed planes (plane normal to the principal direction of the non-local stress, through the seed
      !> centre or through its front nodes), with consistent orientations (normals stored from previous cuts, otherwise
      !> neighbouring seed). Candidates far from every seed are discarded.
      subroutine plane_set()
         integer, allocatable :: l0(:), sidx(:), nxt(:)
         real(dp), allocatable :: spt(:, :), sn(:, :)
         type(khash_t) :: hg
         integer :: ii, jj, aa, nd, n0, ns, s1, s2, nfr, dx, dy, dz, kc, k2, best
         real(dp) :: a3(3, 3), w(3), vv(3, 3), xc(3), xf(3), rad, rs, hmax, ph, ww, sw, dbest, d2, nacc(3), phs, dt_
         logical :: keep
         rad = m%blocks(cb)%pf_l
         hmax = 0
         do ii = 1, nk
            hmax = max(hmax, elem_size(kb(ii), ke(ii)))
         end do
         rs = max(rad, 1.5_dp*hmax)
         ! no tiny tetrahedron (repeated cuts near the front): without damage to soften it, it would be crushed by the
         ! forces of the cohesive crack faces
         vmin_ = 1.0e-4_dp*hmax**merge(2, 3, dim2)
         ns = count(ksd(1:nk) > 0)
         allocate(spt(3, ns), sn(3, ns), sidx(ns), nxt(ns))
         ns = 0
         do ii = 1, nk
            if (ksd(ii) == 0) cycle
            ns = ns + 1; sidx(ns) = ii
            call prin_max(snl(:, ii), w(1), sn(:, ns))
            xc = 0; xf = 0; nfr = 0
            associate (blk => m%blocks(kb(ii)))
               do aa = 1, blk%nnpe
                  nd = blk%conn(aa, ke(ii))
                  xc = xc + m%x0(:, nd)
                  if (m%rm_crk(nd) /= 0 .and. m%rm_twin(nd) == 0) then
                     xf = xf + m%x0(:, nd); nfr = nfr + 1
                  end if
               end do
               xc = xc/blk%nnpe
            end associate
            spt(:, ns) = xc
            if (nfr > 0) spt(:, ns) = xf/nfr  ! extension: plane through the front
            ! orientation: normals stored from previous cuts
            ph = 0
            associate (blk => m%blocks(kb(ii)))
               do aa = 1, blk%nnpe
                  nd = blk%conn(aa, ke(ii))
                  if (m%rm_hph(nd)) ph = ph + dot_product(sn(:, ns), real(m%rm_nrm(:, nd), dp))
               end do
            end associate
            if (ph < 0.0_dp) sn(:, ns) = -sn(:, ns)
            if (ph == 0.0_dp) then  ! otherwise: nearest oriented seed
               dbest = (3.0_dp*rs)**2; best = 0
               do s2 = 1, ns - 1
                  d2 = sum((spt(:, s2) - spt(:, ns))**2)
                  if (d2 < dbest) then
                     dbest = d2; best = s2
                  end if
               end do
               if (best > 0) then
                  if (dot_product(sn(:, ns), sn(:, best)) < 0.0_dp) sn(:, ns) = -sn(:, ns)
               end if
            end if
         end do
         ! grid of the seeds (cells of size rs + hmax)
         call kh_init(hg, 2*ns + 16)
         nxt = 0
         do s1 = 1, ns
            kc = kh_get(hg, cell_key(spt(:, s1), rs + hmax, 0, 0, 0))
            nxt(s1) = kc
            call kh_put(hg, cell_key(spt(:, s1), rs + hmax, 0, 0, 0), s1)
         end do
         ! only candidates close to a seed
         k2 = 0
         do ii = 1, nk
            associate (blk => m%blocks(kb(ii)))
               xc = 0
               do aa = 1, blk%nnpe
                  xc = xc + m%x0(:, blk%conn(aa, ke(ii)))
               end do
               xc = xc/blk%nnpe
            end associate
            keep = ksd(ii) > 0
            if (.not. keep) then
               do dz = -1, 1; do dy = -1, 1; do dx = -1, 1
                  s1 = kh_get(hg, cell_key(xc, rs + hmax, dx, dy, dz))
                  do while (s1 > 0)
                     if (norm2(spt(:, s1) - xc) < rs + hmax) keep = .true.
                     s1 = nxt(s1)
                  end do
               end do; end do; end do
            end if
            if (.not. keep) cycle
            k2 = k2 + 1; kb(k2) = kb(ii); ke(k2) = ke(ii); ksd(k2) = ksd(ii); snl(:, k2) = snl(:, ii)
         end do
         nk = k2
         ! nodes of the candidates
         allocate(l0(8*nk))
         n0 = 0
         if (allocated(loc0)) deallocate(loc0)
         allocate(loc0(m%nnode), source=0)
         do ii = 1, nk
            do aa = 1, m%blocks(kb(ii))%nnpe
               nd = m%blocks(kb(ii))%conn(aa, ke(ii))
               if (loc0(nd) == 0) then
                  n0 = n0 + 1; l0(n0) = nd; loc0(nd) = n0
               end if
            end do
         end do
         if (allocated(relnode)) deallocate(relnode)
         allocate(relnode(m%nnode), source=.false.)
         phs = 0
         do jj = 1, n0
            nd = l0(jj); xc = m%x0(:, nd)
            ph = 0; sw = 0; nacc = 0; dbest = huge(1.0_dp); best = 0
            do dz = -1, 1; do dy = -1, 1; do dx = -1, 1
               s1 = kh_get(hg, cell_key(xc, rs + hmax, dx, dy, dz))
               do while (s1 > 0)
                  d2 = norm2(spt(:, s1) - xc)
                  if (d2 < dbest) then
                     dbest = d2; best = s1
                  end if
                  ww = max(0.0_dp, 1.0_dp - d2/rs)
                  if (ww > 0.0_dp) then
                     ph = ph + ww*dot_product(xc - spt(:, s1), sn(:, s1)); sw = sw + ww
                     nacc = nacc + ww*sn(:, s1)
                  end if
                  s1 = nxt(s1)
               end do
            end do; end do; end do
            if (sw > 0.0_dp) then
               phv(nd) = ph/sw
            else if (best > 0) then
               phv(nd) = dot_product(xc - spt(:, best), sn(:, best)); nacc = sn(:, best)
            else
               phv(nd) = 0  ! (not reached: candidates close to a seed)
            end if
            if (norm2(nacc) > 0.0_dp) nrmall(:, nd) = real(nacc/norm2(nacc), sp)
            if (m%rm_hph(nd)) phv(nd) = m%rm_phi(nd)  ! element already cut: same surface
            if (m%rm_crk(nd) /= 0) phv(nd) = 0  ! front of an already inserted crack
            phs = max(phs, abs(phv(nd)))
         end do
         do jj = 1, n0  ! surface exactly on a node: + side
            nd = l0(jj)
            if (m%rm_crk(nd) == 0 .and. abs(phv(nd)) <= 1.0e-6_dp*phs) phv(nd) = 1.0e-6_dp*phs
         end do
         dt_ = 0
         if (rm_dbg == 1) write(*, '(a,i0,a,i0,a,es10.3)') '  [rm]   stress planes: seeds ', ns, ', candidates ', nk, &
            ', radius ', rs
      end subroutine plane_set

      !> Level set at the candidate nodes: n = principal direction of the structure tensor of grad d (elements within R
      !> of the node), phi = first moment of d along n around the node,
      !> phi(x) = sum_j m_j d_j ((x_j - x) . n) w(|x_j - x|), w = 1 - r/R: positive when the band centre lies on the +n
      !> side; vanishes at the middle of the band, even when d saturates at 1 over several elements. R = max(2 l, 2.5
      !> h).
      subroutine level_set()
         integer, allocatable :: l0(:), stampn(:), queue(:), seen(:), c2p(:), c2n(:), stampe(:), eoff(:)
         real(dp), allocatable :: nrm(:, :)
         logical, allocatable :: isol(:)
         integer :: ii, jj, b, ee, aa, nd, n0, q, r, qh, qt, p, jn, nq, ne
         real(dp) :: g(3), vol, w(3), vv(3, 3), A(3, 3), S(6), phs, x0n(3), xc(3), dist, wk, rad, hmax, ph, dx(3)
         real(dp) :: dmn, dmx
         if (allocated(loc0)) deallocate(loc0)
         allocate(loc0(m%nnode), source=0)
         allocate(eoff(m%nblock), source=0)  ! element marks: single array offset by block
         ne = 0
         do ii = 1, npb
            eoff(pbl(ii)) = ne; ne = ne + m%blocks(pbl(ii))%nel
         end do
         n0 = 0
         allocate(l0(8*nk))
         hmax = 0
         do ii = 1, nk
            hmax = max(hmax, elem_size(kb(ii), ke(ii)))
            do aa = 1, m%blocks(kb(ii))%nnpe
               nd = m%blocks(kb(ii))%conn(aa, ke(ii))
               if (loc0(nd) == 0) then
                  n0 = n0 + 1; l0(n0) = nd; loc0(nd) = n0
               end if
            end do
         end do
         rad = max(2.0_dp*m%blocks(cb)%pf_l, 2.5_dp*hmax)
         allocate(nrm(3, n0), source=0.0_dp)
         allocate(isol(n0), source=.false.)
         if (allocated(relnode)) deallocate(relnode)
         allocate(relnode(m%nnode), source=.false.)  ! nodes of healed then reloaded candidates
         do ii = 1, nk
            if (reloaded(kb(ii), ke(ii))) relnode(m%blocks(kb(ii))%conn(1:m%blocks(kb(ii))%nnpe, ke(ii))) = .true.
         end do
         ! structure tensor in the ball of radius rad (walk over neighbouring elements); independent balls: in parallel,
         ! per-thread marks (number of the central node, no reset needed)
         !$omp parallel default(shared) private(ii, nd, x0n, S, qh, qt, q, jj, b, ee, xc, aa, dist, g, vol, wk, &
         !$omp    r, A, w, vv, queue, stampn, stampe, dmn, dmx)
         allocate(stampn(m%nnode), stampe(max(ne, 1)), source=0)
         allocate(queue(16384))
         !$omp do schedule(dynamic, 16)
         do ii = 1, n0
            nd = l0(ii); x0n = m%x0(:, nd)
            S = 0
            qh = 1; qt = 1; queue(1) = nd; stampn(nd) = ii
            do while (qh <= qt)
               q = queue(qh); qh = qh + 1
               do jj = n2p(q), n2p(q + 1) - 1
                  b = n2b(jj); ee = n2e(jj)
                  if (stampe(eoff(b) + ee) /= ii) then
                     stampe(eoff(b) + ee) = ii
                     dmn = huge(1.0_dp); dmx = -huge(1.0_dp)
                     xc = 0
                     do aa = 1, m%blocks(b)%nnpe
                        r = m%blocks(b)%conn(aa, ee)
                        xc = xc + m%x0(:, r)
                        dmn = min(dmn, m%pf_d(r)); dmx = max(dmx, m%pf_d(r))
                     end do
                     if (dmx > dmn) then  ! (uniform d: zero gradient, no contribution)
                        xc = xc/m%blocks(b)%nnpe
                        dist = norm2(xc - x0n)
                        if (dist < rad) then
                           call elem_grad(b, ee, g, vol)
                           wk = vol*(1.0_dp - dist/rad)
                           S = S + wk*[g(1)*g(1), g(2)*g(2), g(3)*g(3), g(1)*g(2), g(2)*g(3), g(1)*g(3)]
                        end if
                     end if
                  end if
                  do aa = 1, m%blocks(b)%nnpe
                     r = m%blocks(b)%conn(aa, ee)
                     if (stampn(r) == ii) cycle
                     if (norm2(m%x0(:, r) - x0n) > rad) cycle
                     stampn(r) = ii
                     qt = qt + 1
                     if (qt > size(queue)) call grow_queue(queue)
                     queue(qt) = r
                  end do
               end do
            end do
            if (maxval(abs(S)) <= tiny(1.0_dp)) cycle
            A(1, 1) = S(1); A(2, 2) = S(2); A(3, 3) = S(3)
            A(1, 2) = S(4); A(2, 1) = S(4); A(2, 3) = S(5); A(3, 2) = S(5); A(1, 3) = S(6); A(3, 1) = S(6)
            call eig3(A, w, vv)
            nrm(:, ii) = vv(:, maxloc(w, dim=1))
            ! band: grad d concentrated along one direction; second eigenvalue of the structure tensor comparable to the
            ! first -> branch junction or 2D plateau of d: no surface defined
            if (w2nd(w) > ISO_RATIO*maxval(w)) isol(ii) = .true.
         end do
         !$omp end do
         deallocate(stampn, stampe, queue)
         !$omp end parallel
         if (allocated(isonode)) deallocate(isonode)
         allocate(isonode(m%nnode), source=.false.)
         do ii = 1, n0
            isonode(l0(ii)) = isol(ii)
         end do
         ! step-by-step orientation (breadth-first walk over the candidate elements)
         allocate(c2p(n0 + 1), source=0)
         do ii = 1, nk
            do aa = 1, m%blocks(kb(ii))%nnpe
               p = loc0(m%blocks(kb(ii))%conn(aa, ke(ii)))
               c2p(p + 1) = c2p(p + 1) + 1
            end do
         end do
         c2p(1) = 1
         do ii = 1, n0
            c2p(ii + 1) = c2p(ii + 1) + c2p(ii)
         end do
         allocate(c2n(c2p(n0 + 1) - 1), seen(n0), source=0)
         do ii = 1, nk
            do aa = 1, m%blocks(kb(ii))%nnpe
               p = loc0(m%blocks(kb(ii))%conn(aa, ke(ii)))
               c2n(c2p(p) + seen(p)) = ii; seen(p) = seen(p) + 1
            end do
         end do
         seen = 0
         if (allocated(queue)) deallocate(queue)
         allocate(queue(n0))
         do ii = 1, n0
            if (seen(ii) /= 0) cycle
            if (all(nrm(:, ii) == 0.0_dp)) cycle
            qh = 1; qt = 1; queue(1) = ii; seen(ii) = 1
            do while (qh <= qt)
               p = queue(qh); qh = qh + 1
               do jj = c2p(p), c2p(p + 1) - 1
                  jn = c2n(jj)
                  do aa = 1, m%blocks(kb(jn))%nnpe
                     q = loc0(m%blocks(kb(jn))%conn(aa, ke(jn)))
                     if (seen(q) /= 0) cycle
                     if (all(nrm(:, q) == 0.0_dp)) cycle
                     if (dot_product(nrm(:, q), nrm(:, p)) < 0.0_dp) nrm(:, q) = -nrm(:, q)
                     seen(q) = 1; qt = qt + 1; queue(qt) = q
                  end do
               end do
            end do
            ! component oriented like the previous cuts (stored normals): consistent sign of phi
            ph = 0
            do jj = 1, qt
               nd = l0(queue(jj))
               if (m%rm_hph(nd)) ph = ph + dot_product(nrm(:, queue(jj)), m%rm_nrm(:, nd))
            end do
            if (ph < 0.0_dp) then
               do jj = 1, qt
                  nrm(:, queue(jj)) = -nrm(:, queue(jj))
               end do
            end if
         end do
         do ii = 1, n0
            nrmall(:, l0(ii)) = real(nrm(:, ii), sp)
         end do
         ! first moment of d along n (nodes of the ball of radius rad, weight = nodal mass)
         deallocate(queue)
         !$omp parallel default(shared) private(ii, nd, x0n, ph, qh, qt, q, dx, dist, jj, b, ee, aa, r, queue, stampn)
         allocate(stampn(m%nnode), source=0)
         allocate(queue(16384))
         !$omp do schedule(dynamic, 16)
         do ii = 1, n0
            nd = l0(ii); x0n = m%x0(:, nd)
            if (all(nrm(:, ii) == 0.0_dp)) then
               phv(nd) = 0; cycle
            end if
            ph = 0
            qh = 1; qt = 1; queue(1) = nd; stampn(nd) = ii
            do while (qh <= qt)
               q = queue(qh); qh = qh + 1
               dx = m%x0(:, q) - x0n
               dist = norm2(dx)
               ph = ph + m%mass(q)*m%pf_d(q)*dot_product(dx, nrm(:, ii))*(1.0_dp - dist/rad)
               do jj = n2p(q), n2p(q + 1) - 1
                  b = n2b(jj); ee = n2e(jj)
                  do aa = 1, m%blocks(b)%nnpe
                     r = m%blocks(b)%conn(aa, ee)
                     if (stampn(r) == ii) cycle
                     if (norm2(m%x0(:, r) - x0n) >= rad) cycle
                     stampn(r) = ii
                     qt = qt + 1
                     if (qt > size(queue)) call grow_queue(queue)
                     queue(qt) = r
                  end do
               end do
            end do
            phv(nd) = ph
            if (m%rm_hph(nd) .and. .not. relnode(nd)) phv(nd) = m%rm_phi(nd)  ! element already cut: same surface
            if (m%rm_crk(nd) /= 0) phv(nd) = 0  ! front of an already inserted crack
         end do
         !$omp end do
         deallocate(stampn, queue)
         !$omp end parallel
         phs = 0
         do ii = 1, n0
            phs = max(phs, abs(phv(l0(ii))))
         end do
         do ii = 1, n0  ! ridge exactly on a node: + side
            nd = l0(ii)
            if (m%rm_crk(nd) == 0 .and. abs(phv(nd)) <= 1.0e-6_dp*phs) phv(nd) = 1.0e-6_dp*phs
         end do
         nq = 0
         if (.false.) nq = nq + 1
      end subroutine level_set



      !> Gradient of d (initial configuration) and volume of an element.
      subroutine elem_grad(b, ee, g, vol)
         integer, intent(in) :: b, ee
         real(dp), intent(out) :: g(3), vol
         real(dp) :: x8(3, 8), b8(3, 8), x4(3, 4), b4(3, 4), n2(4, 4), b2(2, 4, 4), ag(4), rg(4)
         integer :: aa, ng
         g = 0
         associate (blk => m%blocks(b))
            if (dim2) then  ! uniform gradient of the element (one point), area as weight
               x4 = 0
               do aa = 1, blk%nnpe
                  x4(:, aa) = m%x0(:, blk%conn(aa, ee))
               end do
               call el2d_points(merge(ETYPE_TRI3, ETYPE_QUAD4R, blk%nnpe == 3), x4, ng, n2, b2, ag, rg)
               vol = ag(1)
               do aa = 1, blk%nnpe
                  g(1:2) = g(1:2) + m%pf_d(blk%conn(aa, ee))*b2(:, aa, 1)
               end do
            else if (blk%nnpe == 8) then
               do aa = 1, 8
                  x8(:, aa) = m%x0(:, blk%conn(aa, ee))
               end do
               call hex_bvec(x8, b8, vol)
               do aa = 1, 8
                  g = g + m%pf_d(blk%conn(aa, ee))*b8(:, aa)
               end do
            else
               do aa = 1, 4
                  x4(:, aa) = m%x0(:, blk%conn(aa, ee))
               end do
               call tet_bvec(x4, b4, vol)
               do aa = 1, 4
                  g = g + m%pf_d(blk%conn(aa, ee))*b4(:, aa)
               end do
            end if
         end associate
         if (vol > 0.0_dp) then
            g = g/vol
         else
            g = 0; vol = 0
         end if
      end subroutine elem_grad

      !> Debug output: reason why element ee of block b is not cut (1: d below the threshold, 2: twin node, 3: already
      !> cut, 4: discarded near a crack, 5: candidate without a valid sign change).
      subroutine why_t(b, ee)
         integer, intent(in) :: b, ee
         integer :: aa, why
         logical :: tw, cc_
         tw = .false.
         do aa = 1, m%blocks(b)%nnpe
            if (m%rm_twin(m%blocks(b)%conn(aa, ee)) /= 0) tw = .true.
         end do
         cc_ = .false.
         if (allocated(m%blocks(b)%rm_cc)) cc_ = m%blocks(b)%rm_cc(ee) /= 0
         if (maxval(m%pf_d(m%blocks(b)%conn(1:m%blocks(b)%nnpe, ee))) < m%blocks(b)%rm_dc) then
            why = 1
         else if (tw) then
            why = 2
         else if (cc_) then
            why = 3
         else if (any(kb(1:nk) == b .and. ke(1:nk) == ee)) then
            why = 5  ! candidate without a valid sign change
         else
            why = 4  ! discarded (close to a crack)
         end if
         write(*, '(a,i0,a,i0,a,i0,a,f6.3)') '  [rm]     T element ', b, ':', ee, ' reason ', why, ' dmax ', &
            maxval(m%pf_d(m%blocks(b)%conn(1:m%blocks(b)%nnpe, ee)))
      end subroutine why_t

      !> The element is crossed by the ridge where d >= threshold: an edge changes sign and d (interpolated at the cut
      !> point) reaches the threshold there. Same criterion for all elements sharing the edge: no artificial crack front
      !> on an element that the ridge only grazes at a corner.
      logical function sign_change(b, ee, dthr)
         integer, intent(in) :: b, ee
         real(dp), intent(in) :: dthr
         integer :: l, na, nb, ne_, ea(2, 12)
         real(dp) :: tt
         sign_change = .false.
         associate (blk => m%blocks(b))
            call elem_edges(blk%nnpe, ea, ne_)
            do l = 1, ne_
               na = blk%conn(ea(1, l), ee); nb = blk%conn(ea(2, l), ee)
               if (phv(na)*phv(nb) < 0.0_dp) then
                  if (scrit) then
                     sign_change = .true.; return
                  end if
                  tt = min(max(phv(na)/(phv(na) - phv(nb)), TCLAMP), 1.0_dp - TCLAMP)
                  if ((1.0_dp - tt)*m%pf_d(na) + tt*m%pf_d(nb) >= dthr) then
                     sign_change = .true.; return
                  end if
               end if
            end do
         end associate
      end function sign_change

      !> Candidates too close to an already inserted crack (with no crack node): discarded before the level set is
      !> computed (no second crack parallel to the first one, lower cost).
      subroutine near_crack_filter()
         integer :: ii, k2, aa, nd, f, dx, dy, dz, kc, r, nfr_
         logical :: front, near
         real(dp) :: xc(3), he_, fmax, x1(3), x2(3), x3(3)
         real(dp), allocatable :: xcs_(:, :), hes_(:)
         logical, allocatable :: chk_(:), nr_(:), fr_(:)
         type(cgrid_t) :: g
         if (m%rm_ncf == 0) return
         fmax = 0; he_ = 0
         do f = 1, m%rm_ncf
            fmax = max(fmax, cf_size(m, f))
         end do
         do ii = 1, nk
            he_ = max(he_, elem_size(kb(ii), ke(ii)))
         end do
         call cgrid_build(m, g, max(0.75_dp*he_, 1.5_dp*m%blocks(cb)%pf_l) + fmax)
         allocate(xcs_(3, nk), hes_(nk), chk_(nk), nr_(nk), fr_(nk))
         do ii = 1, nk  ! (sequential preparation, parallel test)
            front = .false.
            xc = 0
            associate (blk => m%blocks(kb(ii)))
               do aa = 1, blk%nnpe
                  nd = blk%conn(aa, ke(ii))
                  if (m%rm_crk(nd) /= 0) front = .true.
                  xc = xc + m%x0(:, nd)
               end do
               xc = xc/blk%nnpe
            end associate
            xcs_(:, ii) = xc; fr_(ii) = front
            chk_(ii) = .not. front .and. .not. reloaded(kb(ii), ke(ii))
            hes_(ii) = max(0.75_dp*elem_size(kb(ii), ke(ii)), 1.5_dp*m%blocks(cb)%pf_l)  ! band half-width
         end do
         call near_flags(m, g, nk, xcs_, hes_, chk_, nr_)
         k2 = 0; nfr_ = 0
         do ii = 1, nk
            front = fr_(ii); near = nr_(ii)
            if (near) cycle
            if (front) nfr_ = nfr_ + 1
            k2 = k2 + 1; kb(k2) = kb(ii); ke(k2) = ke(ii); ksd(k2) = ksd(ii)
            if (allocated(snl)) snl(:, k2) = snl(:, ii)
         end do
         if (rm_dbg == 1) write(*, '(a,i0,a,i0,a,i0,a,i0)') '  [rm]   near-crack filter: ', nk, ' -> ', k2, &
            ' (', nfr_, ' with a crack node), crack faces ', m%rm_ncf
         nk = k2
      end subroutine near_crack_filter

      !> Healed element (restored stiffness) whose new history exceeds the material strength: genuine new damage
      !> (reloading), it may be cut again near an existing crack.
      logical function reloaded(b, ee)
         integer, intent(in) :: b, ee
         real(dp) :: hc
         reloaded = .false.
         associate (blk => m%blocks(b))
            if (.not. allocated(blk%pf_lk)) return
            if (blk%pf_lk(ee) == 0) return
            select case (blk%pf_model)
            case (3)
               hc = blk%pf_ft**2/(2.0_dp*blk%pf_e0)
               if (allocated(blk%pf_fte)) hc = blk%pf_fte(ee)**2/(2.0_dp*blk%pf_e0)
            case (1)
               hc = 3.0_dp*blk%pf_gc/(16.0_dp*blk%pf_l)
            case default  ! AT2: elastic threshold of AT1 (order of magnitude)
               hc = 3.0_dp*blk%pf_gc/(16.0_dp*blk%pf_l)
            end select
            reloaded = blk%pf_h(ee) > hc
         end associate
      end function reloaded

      !> Size of an element: largest extent of its bounding box (initial configuration).
      real(dp) function elem_size(b, ee)
         integer, intent(in) :: b, ee
         real(dp) :: lo(3), hi(3)
         integer :: aa
         lo = huge(1.0_dp); hi = -huge(1.0_dp)
         do aa = 1, m%blocks(b)%nnpe
            lo = min(lo, m%x0(:, m%blocks(b)%conn(aa, ee))); hi = max(hi, m%x0(:, m%blocks(b)%conn(aa, ee)))
         end do
         elem_size = maxval(hi - lo)
      end function elem_size

      ! ---------------------------------------------------------------------------------
      !> Split (without modifying the model): 1 = success, 0 = elements removed from C (to redo), -1 = reserve
      !> exhausted.
      subroutine build(ok)
         integer, intent(out) :: ok
         integer :: ii, jj, b, ee, aa, kk, l, na, nb, nt, q(4), p, nbad, mn, cnode, s
         integer :: tl(4, 12)
         real(dp) :: tt, v0, vc, xx(3, 4), bb(3, 4)
         integer :: ns
         logical, allocatable :: dropC(:)
         ok = 0
         ! reset the marks
         do ii = 1, npb
            fl(pbl(ii))%a = 0; cen(pbl(ii))%a = 0
         end do
         nnew = 0
         if (allocated(nsrc)) deallocate(nsrc, src, wsr, tx0, tu, tv, ta, td)
         allocate(nsrc(256), src(8, 256), wsr(8, 256), tx0(3, 256), tu(3, 256), tv(3, 256), ta(3, 256), td(256))
         call kh_init(he, 64*nC)
         ned = 0
         if (allocated(eda)) deallocate(eda, edb, edp, edt, edmb, edme)
         allocate(eda(256), edb(256), edp(256), edt(256), edmb(256), edme(256))
         do ii = 1, nC
            fl(cbl(ii))%a(cel(ii)) = 1
         end do
         ! central points of the cut hexahedra, cut edges of the split tetrahedra
         do ii = 1, nC
            b = cbl(ii); ee = cel(ii)
            if (has_center(m%blocks(b)%nnpe)) then
               cnode = new_centroid(b, ee)
               if (cnode < 0) then
                  ok = -1; return
               end if
               phv(cnode) = sum(phv(m%blocks(b)%conn(1:m%blocks(b)%nnpe, ee)))/m%blocks(b)%nnpe
            end if
            call decompose(b, ee, tl, nt)
            do jj = 1, nt
               do l = 1, nse
                  na = tl(SE(1, l), jj); nb = tl(SE(2, l), jj)
                  if (phv(na)*phv(nb) < 0.0_dp) then
                     if (kh_get(he, ekey(na, nb)) == 0) then
                        ned = ned + 1
                        if (ned > size(eda)) call grow_edges()
                        eda(ned) = na; edb(ned) = nb; edmb(ned) = b; edme(ned) = ee
                        call kh_put(he, ekey(na, nb), ned)
                     end if
                  end if
               end do
            end do
         end do
         ! transition elements: contain a cut edge without being cut themselves
         do kk = 1, ned
            na = eda(kk); nb = edb(kk)
            if (na >= base .or. nb >= base) cycle  ! internal edge (central point)
            do jj = n2p(na), n2p(na + 1) - 1
               b = n2b(jj); ee = n2e(jj)
               if (fl(b)%a(ee) /= 0) cycle
               if (.not. elem_has_edge(b, ee, na, nb)) cycle
               fl(b)%a(ee) = 2
               if (rm_dbg == 1) call why_t(b, ee)
               if (has_center(m%blocks(b)%nnpe)) then
                  cnode = new_centroid(b, ee)
                  if (cnode < 0) then
                     ok = -1; return
                  end if
               end if
            end do
         end do
         ! cut points (numbered in edge order: global order of the bisections)
         do kk = 1, ned
            na = eda(kk); nb = edb(kk)
            tt = phv(na)/(phv(na) - phv(nb))
            tt = min(max(tt, TCLAMP), 1.0_dp - TCLAMP)
            p = new_node(2)
            if (p < 0) then
               ok = -1; return
            end if
            src(1:2, nnew) = [na, nb]; wsr(1:2, nnew) = [1.0_dp - tt, tt]
            call interp_state(nnew)
            phv(p) = 0  ! on the surface: side given by the original vertices
            edp(kk) = p; edt(kk) = tt
            call kh_put(he, ekey(na, nb), -p)  ! value < 0: cut point
         end do
         ! child tetrahedra: split, then ordered bisections
         nch = 0
         if (allocated(cv)) deallocate(cv, cpb, cpe, cfl, csd)
         allocate(cv(4, 1024), cpb(1024), cpe(1024), cfl(1024), csd(1024))
         if (allocated(stk)) deallocate(stk)
         allocate(stk(4, 256))
         npar = 0
         if (allocated(prb)) deallocate(prb, pre)
         allocate(prb(256), pre(256))
         nbad = 0
         allocate(dropC(nC), source=.false.)
         do ii = 1, npb
            b = pbl(ii)
            do ee = 1, m%blocks(b)%nel
               if (fl(b)%a(ee) == 0) cycle
               npar = npar + 1
               if (npar > size(prb)) then
                  prb = [prb, prb]; pre = [pre, pre]
               end if
               prb(npar) = b; pre(npar) = ee
               call decompose(b, ee, tl, nt)
               ns = 0
               do jj = 1, nt
                  ns = ns + 1; stk(:, ns) = tl(:, jj)
               end do
               do while (ns > 0)
                  q = stk(:, ns); ns = ns - 1
                  mn = 0; s = 0
                  do l = 1, nse
                     p = -kh_get(he, ekey(q(SE(1, l)), q(SE(2, l))))
                     if (p > 0) then
                        if (mn == 0 .or. p < mn) then
                           mn = p; s = l
                        end if
                     end if
                  end do
                  if (mn == 0) then  ! final tetrahedron
                     nch = nch + 1
                     if (nch > size(cpb)) call grow_children()
                     cv(:, nch) = q; cpb(nch) = b; cpe(nch) = ee; cfl(nch) = fl(b)%a(ee)
                     csd(nch) = 0
                     if (cfl(nch) == 1) then
                        tt = sum(phv(q(1:nsx)))
                        csd(nch) = merge(1, -1, tt >= 0.0_dp)
                     end if
                     xx = 0
                     do aa = 1, nsx
                        xx(:, aa) = pos0(q(aa))
                     end do
                     v0 = simplex_vol(xx)
                     do aa = 1, nsx
                        xx(:, aa) = posc(q(aa))
                     end do
                     vc = simplex_vol(xx)
                     if (.not. (v0 > vmin_ .and. vc > 0.0_dp)) then
                        nbad = nbad + 1
                        call mark_bad(b, ee, dropC)
                     end if
                  else
                     if (ns + 2 > size(stk, 2)) call grow_stack()
                     na = q(SE(1, s)); nb = q(SE(2, s))
                     ns = ns + 1; stk(:, ns) = q
                     where (stk(:, ns) == nb) stk(:, ns) = mn
                     ns = ns + 1; stk(:, ns) = q
                     where (stk(:, ns) == na) stk(:, ns) = mn
                  end if
               end do
            end do
         end do
         if (nbad > 0) then  ! overly distorted elements: removed from C, new attempt
            kk = 0
            do ii = 1, nC
               if (dropC(ii)) cycle
               kk = kk + 1; cbl(kk) = cbl(ii); cel(kk) = cel(ii)
            end do
            if (kk == nC) then  ! no removal possible: give up
               nC = 0
            else
               nC = kk
            end if
            ok = 0
            return
         end if
         ok = 1
      end subroutine build

      !> Doubles the cut-edge arrays.
      subroutine grow_edges()
         eda = [eda, eda]; edb = [edb, edb]; edp = [edp, edp]; edt = [edt, edt]
         edmb = [edmb, edmb]; edme = [edme, edme]
      end subroutine grow_edges
      !> Doubles the bisection stack.
      subroutine grow_stack()
         integer, allocatable :: tmp(:, :)
         allocate(tmp(4, 2*size(stk, 2))); tmp(:, 1:size(stk, 2)) = stk
         call move_alloc(tmp, stk)
      end subroutine grow_stack
      !> Marks for removal from C the cut element (b_, e_), or for a transition element the cut elements that impose it.
      subroutine mark_bad(b_, e_, dc)
         integer, intent(in) :: b_, e_
         logical, intent(inout) :: dc(:)
         integer :: r, k_
         if (fl(b_)%a(e_) == 1) then
            do r = 1, nC
               if (cbl(r) == b_ .and. cel(r) == e_) dc(r) = .true.
            end do
         else  ! transition: the cut elements that impose it
            do k_ = 1, ned
               if (eda(k_) >= base .or. edb(k_) >= base) cycle
               if (.not. elem_has_edge(b_, e_, eda(k_), edb(k_))) cycle
               do r = 1, nC
                  if (cbl(r) == edmb(k_) .and. cel(r) == edme(k_)) dc(r) = .true.
               end do
            end do
         end if
      end subroutine mark_bad


      !> Doubles the child-tetrahedron arrays.
      subroutine grow_children()
         integer, allocatable :: t2(:, :)
         allocate(t2(4, 2*size(cpb))); t2(:, 1:size(cpb)) = cv; call move_alloc(t2, cv)
         cpb = [cpb, cpb]; cpe = [cpe, cpe]; cfl = [cfl, cfl]; csd = [csd, csd]
      end subroutine grow_children

      !> New node (from the reserve); -1 if the reserve is exhausted.
      integer function new_node(ns_) result(id)
         integer, intent(in) :: ns_
         integer :: c
         id = base + nnew
         if (id > m%blocks(cb)%rm_n1) then
            id = -1; return
         end if
         nnew = nnew + 1
         if (nnew > size(nsrc)) then
            c = size(nsrc)
            call grow_nodes(2*c)
         end if
         nsrc(nnew) = ns_; src(:, nnew) = 0; wsr(:, nnew) = 0
      end function new_node

      !> Grows the new-node arrays to capacity c.
      subroutine grow_nodes(c)
         integer, intent(in) :: c
         integer, allocatable :: i2(:, :)
         real(dp), allocatable :: r2(:, :)
         nsrc = [nsrc, nsrc(1:c - size(nsrc))]
         allocate(i2(8, c)); i2(:, 1:size(src, 2)) = src; call move_alloc(i2, src)
         allocate(r2(8, c)); r2(:, 1:size(wsr, 2)) = wsr; call move_alloc(r2, wsr)
         allocate(r2(3, c)); r2(:, 1:size(tx0, 2)) = tx0; call move_alloc(r2, tx0)
         allocate(r2(3, c)); r2(:, 1:size(tu, 2)) = tu; call move_alloc(r2, tu)
         allocate(r2(3, c)); r2(:, 1:size(tv, 2)) = tv; call move_alloc(r2, tv)
         allocate(r2(3, c)); r2(:, 1:size(ta, 2)) = ta; call move_alloc(r2, ta)
         td = [td, td(1:c - size(td))]
      end subroutine grow_nodes

      !> Central point of hexahedron (2D: quadrilateral) ee of block b (created once, average of its nodes).
      integer function new_centroid(b, ee) result(id)
         integer, intent(in) :: b, ee
         integer :: nn_
         id = cen(b)%a(ee)
         if (id > 0) return
         nn_ = m%blocks(b)%nnpe
         id = new_node(nn_)
         if (id < 0) return
         src(1:nn_, nnew) = m%blocks(b)%conn(1:nn_, ee); wsr(1:nn_, nnew) = 1.0_dp/nn_
         call interp_state(nnew)
         cen(b)%a(ee) = id
      end function new_centroid

      !> State of the new node k (sources: existing nodes or earlier new nodes).
      subroutine interp_state(k)
         integer, intent(in) :: k
         integer :: r, sid
         tx0(:, k) = 0; tu(:, k) = 0; tv(:, k) = 0; ta(:, k) = 0; td(k) = 0
         do r = 1, nsrc(k)
            sid = src(r, k)
            if (sid >= base) then
               tx0(:, k) = tx0(:, k) + wsr(r, k)*tx0(:, sid - base + 1)
               tu(:, k) = tu(:, k) + wsr(r, k)*tu(:, sid - base + 1)
               tv(:, k) = tv(:, k) + wsr(r, k)*tv(:, sid - base + 1)
               ta(:, k) = ta(:, k) + wsr(r, k)*ta(:, sid - base + 1)
               td(k) = td(k) + wsr(r, k)*td(sid - base + 1)
            else
               tx0(:, k) = tx0(:, k) + wsr(r, k)*m%x0(:, sid)
               tu(:, k) = tu(:, k) + wsr(r, k)*m%u(:, sid)
               tv(:, k) = tv(:, k) + wsr(r, k)*m%v(:, sid)
               ta(:, k) = ta(:, k) + wsr(r, k)*m%a(:, sid)
               td(k) = td(k) + wsr(r, k)*m%pf_d(sid)
            end if
         end do
      end subroutine interp_state

      !> Initial position of node id (existing or new).
      function pos0(id) result(x)
         integer, intent(in) :: id
         real(dp) :: x(3)
         if (id >= base) then
            x = tx0(:, id - base + 1)
         else
            x = m%x0(:, id)
         end if
      end function pos0

      !> Current position of node id (existing or new).
      function posc(id) result(x)
         integer, intent(in) :: id
         real(dp) :: x(3)
         if (id >= base) then
            x = tx0(:, id - base + 1) + tu(:, id - base + 1)
         else
            x = m%x0(:, id) + m%u(:, id)
         end if
      end function posc

      !> Split simplices of an element (hexahedron: 12 tetrahedra around the central point; 2D quadrilateral: 4
      !> triangles around it), oriented.
      subroutine decompose(b, ee, tl, nt)
         integer, intent(in) :: b, ee
         integer, intent(out) :: tl(4, 12), nt
         integer :: f, q(4), c, mnn, tmp
         real(dp) :: xx(3, 4), v
         tl = 0
         associate (blk => m%blocks(b))
            if (blk%nnpe == nsx) then
               nt = 1; tl(1:nsx, 1) = blk%conn(1:nsx, ee)
               return
            end if
            c = cen(b)%a(ee)
            nt = 0
            if (dim2) then  ! quadrilateral: 4 triangles around the central point (edges shared as they are)
               do f = 1, 4
                  nt = nt + 1; tl(1:3, nt) = [blk%conn(f, ee), blk%conn(mod(f, 4) + 1, ee), c]
               end do
            end if
            do f = 1, merge(0, 6, dim2)
               q = blk%conn(HEXF(:, f), ee)
               mnn = minval(q)
               if (mnn == q(1) .or. mnn == q(3)) then
                  nt = nt + 1; tl(:, nt) = [q(1), q(2), q(3), c]
                  nt = nt + 1; tl(:, nt) = [q(1), q(3), q(4), c]
               else
                  nt = nt + 1; tl(:, nt) = [q(1), q(2), q(4), c]
                  nt = nt + 1; tl(:, nt) = [q(2), q(3), q(4), c]
               end if
            end do
         end associate
         do f = 1, nt  ! orientation (positive initial volume / area)
            xx = 0
            do c = 1, nsx
               xx(:, c) = pos0(tl(c, f))
            end do
            v = simplex_vol(xx)
            if (v < 0.0_dp) then
               tmp = tl(2, f); tl(2, f) = tl(3, f); tl(3, f) = tmp
            end if
         end do
      end subroutine decompose

      !> (na, nb) is a split edge of the element: an edge, or a diagonal (smallest-node rule) of a hexahedron face; any
      !> pair for a tetrahedron.
      logical function elem_has_edge(b, ee, na, nb)
         integer, intent(in) :: b, ee, na, nb
         integer :: ia, ib_, l, f, q(4), mnn
         elem_has_edge = .false.
         associate (blk => m%blocks(b))
            ia = 0; ib_ = 0
            do l = 1, blk%nnpe
               if (blk%conn(l, ee) == na) ia = l
               if (blk%conn(l, ee) == nb) ib_ = l
            end do
            if (ia == 0 .or. ib_ == 0) return
            if (blk%nnpe == nsx) then
               elem_has_edge = .true.; return
            end if
            if (dim2) then  ! quadrilateral: its 4 edges
               do l = 1, 4
                  if ((QUADE(1, l) == ia .and. QUADE(2, l) == ib_) .or. (QUADE(1, l) == ib_ .and. QUADE(2, l) == ia)) &
                     elem_has_edge = .true.
               end do
               return
            end if
            do l = 1, 12
               if ((HEXE(1, l) == ia .and. HEXE(2, l) == ib_) .or. (HEXE(1, l) == ib_ .and. HEXE(2, l) == ia)) then
                  elem_has_edge = .true.; return
               end if
            end do
            do f = 1, 6
               q = blk%conn(HEXF(:, f), ee)
               mnn = minval(q)
               if (mnn == q(1) .or. mnn == q(3)) then
                  if ((q(1) == na .and. q(3) == nb) .or. (q(1) == nb .and. q(3) == na)) elem_has_edge = .true.
               else
                  if ((q(2) == na .and. q(4) == nb) .or. (q(2) == nb .and. q(4) == na)) elem_has_edge = .true.
               end if
               if (elem_has_edge) return
            end do
         end associate
      end function elem_has_edge

      ! ---------------------------------------------------------------------------------
      !> Crack faces, node splitting, colours, then application to the model.
      subroutine commit()
         type(khash_t) :: hf
         integer :: ii, jj, kk, f, k, nd, p, ncr, nl, b, ee, aa, cc, best, nfr, r, jc, sl
         integer :: tri(3), fk(4)
         integer, allocatable :: crf(:, :), crn(:), comp(:), cmp_cnt(:)
         integer, allocatable :: c2p(:), c2c(:), cfill(:)
         integer(i8) :: msk(2)
         logical :: okc
         real(dp) :: dts
         integer :: ncomp, keep, nnew0, ndbg_, nrep_, dbgn_
         real(dp) :: xa_(3), xb_(3), ftav_
         call tic()
         npc = 0
         if (scrit) then
            if (allocated(pcn)) deallocate(pcn, pcd, pcf)
            allocate(pcn(2, 64), pcd(3, 64), pcf(64))
         end if
         if (allocated(rcb)) deallocate(rcb, rce, rcd, rcn)
         allocate(rcb(256), rce(256), rcn(256)); allocate(rcd(8, 256), source=0)
         nrc = 0
         call kh_init(hrc, 2*npar + 1024)
         do ii = 1, npar  ! parents: contributions removed
            call rec_old(prb(ii), pre(ii))
         end do
         ! --- crack faces of previous events (not separated if their nodes remained shared)
         call kh_init(hco, m%rm_ncf + 16)
         do ii = 1, m%rm_ncf
            call kh_put(hco, fkey(m%rm_cf(1:nfv, ii), nfv), ii)
         end do
         ! --- crack faces --------------------------------------------------------------
         call kh_init(hf, 4*nch)
         allocate(crf(5, 64))
         ncr = 0
         do ii = 1, nch
            if (cfl(ii) /= 1) cycle
            do f = 1, nsf
               tri = 0; tri(1:nfv) = cv(SF(1:nfv, f), ii)
               fk = fkey(tri(1:nfv), nfv)
               k = kh_get(hf, fk)
               if (k == 0) then
                  call kh_put(hf, fk, ii)
               else if (k > 0) then
                  if (csd(k) /= csd(ii)) then
                     ncr = ncr + 1
                     if (ncr > size(crf, 2)) call grow2(crf)
                     crf(1:3, ncr) = tri; crf(4, ncr) = ii; crf(5, ncr) = k  ! (side of ii, side of k)
                  end if
                  call kh_put(hf, fk, -1)
               end if
            end do
         end do
         ! --- child elements around each node (CSR over the nodes of the children) --------
         call kh_init(hm, 4*nch)
         if (allocated(locn)) deallocate(locn)
         allocate(locn(4*nch + 16))
         nloc = 0
         do ii = 1, nch
            do aa = 1, nsx
               if (kh_get(hm, [cv(aa, ii), 0, 0, 0]) == 0) then
                  nloc = nloc + 1; call kh_put(hm, [cv(aa, ii), 0, 0, 0], nloc)
               if (nloc > size(locn)) locn = [locn, locn]
               locn(nloc) = cv(aa, ii)
               end if
            end do
         end do
         allocate(c2p(nloc + 1), source=0)
         do ii = 1, nch
            do aa = 1, nsx
               k = kh_get(hm, [cv(aa, ii), 0, 0, 0]); c2p(k + 1) = c2p(k + 1) + 1
            end do
         end do
         c2p(1) = 1
         do k = 1, nloc
            c2p(k + 1) = c2p(k + 1) + c2p(k)
         end do
         allocate(c2c(c2p(nloc + 1) - 1), cfill(nloc), source=0)
         do ii = 1, nch
            do aa = 1, nsx
               k = kh_get(hm, [cv(aa, ii), 0, 0, 0])
               c2c(c2p(k) + cfill(k)) = ii; cfill(k) = cfill(k) + 1
            end do
         end do
         do ii = 1, ncr  ! faces of this event: not adjacent (splitting)
            call kh_put(hco, fkey(crf(1:nfv, ii), nfv), -ii)
         end do
         ! --- splitting: connected components of the elements around each crack node
         allocate(crn(3*ncr + 1))
         nl = 0
         do ii = 1, ncr
            do aa = 1, nfv
               if (.not. any(crn(1:nl) == crf(aa, ii))) then
                  nl = nl + 1; crn(nl) = crf(aa, ii)
               end if
            end do
         end do
         ! crack nodes of earlier events that were not split (front, or a hole in the surface: the crack ran along faces
         ! of transition elements): re-examined at each event; a face whose three nodes are crack nodes and which is
         ! aligned with the inserted crack separates the elements there (adjacent)
         nrep_ = nl
         do nd = 1, base - 1
            if (m%rm_crk(nd) == 0 .or. m%rm_twin(nd) /= 0) cycle
            if (any(crn(1:nrep_) == nd)) cycle
            nl = nl + 1
            if (nl > size(crn)) crn = [crn, crn]
            crn(nl) = nd
         end do
         call toc(13)
         call crack_face_normals()
         dbgn_ = -1
         call get_environment_variable('COBRA_RM_NODE', dbgs, status=ok)
         if (ok == 0) read(dbgs, *) dbgn_
         nmod = 0; ndbg_ = 0
         if (allocated(mdb)) deallocate(mdb, mde, mda, mdo, mdn)
         allocate(mdb(64), mde(64), mda(64), mdo(64), mdn(64))
         nnew0 = nnew
         if (allocated(lb)) deallocate(lb, le, lc, par)
         allocate(lb(1024), le(1024), lc(1024), par(1024), comp(1024))
         do jj = 1, nl
            nd = crn(jj)
            ! elements around nd: children (lc > 0) and existing, non-replaced elements (lc = 0)
            k = 0
            p = kh_get(hm, [nd, 0, 0, 0])
            if (p > 0) then
               do r = c2p(p), c2p(p + 1) - 1
                  if (.not. any(cv(:, c2c(r)) == nd)) cycle  ! (node already replaced)
                  if (k >= size(lc)) cycle
                  k = k + 1; lc(k) = c2c(r); lb(k) = 0; le(k) = 0
               end do
            end if
            if (nd < base) then
               do r = n2p(nd), n2p(nd + 1) - 1
                  b = n2b(r); ee = n2e(r)
                  if (fl(b)%a(ee) /= 0) cycle  ! replaced parent
                  if (.not. any(m%blocks(b)%conn(1:m%blocks(b)%nnpe, ee) == nd)) cycle
                  if (k >= size(lc)) cycle
                  k = k + 1; lc(k) = 0; lb(k) = b; le(k) = ee
               end do
            end if
            if (k < 2) cycle
            if (dbgn_ == nd) then
               write(*, '(a,es11.4,a,i0,a,i0,a,i0)') '  [rmr] t = ', t, ' node ', nd, ' elements ', k, ' (base ', base
               do ii = 1, k
                  do kk = ii + 1, k
                     call dbg_pair(ii, kk)
                  end do
               end do
            end if
            do ii = 1, k
               par(ii) = ii
            end do
            do ii = 1, k
               do kk = ii + 1, k
                  if (adjacent(ii, kk)) call unite(ii, kk)
               end do
            end do
            ncomp = 0
            do ii = 1, k
               comp(ii) = root(ii)
            end do
            if (rm_dbg == 1) then
               if (count([(comp(ii) == ii, ii = 1, k)]) == 1 .and. ndbg_ < 4) then
                  ndbg_ = ndbg_ + 1
                  write(*, '(a,i0,a,i0,a)') '  [rm]     crack node ', nd, ' not split (', k, ' elements):'
                  do ii = 1, k
                     if (lc(ii) > 0) then
                        write(*, '(a,i0,a,i0,a,i0,a,4i8)') '  [rm]       child ', lc(ii), ' flag ', cfl(lc(ii)), &
                           ' side ', csd(lc(ii)), ' nodes ', cv(:, lc(ii))
                     else
                        write(*, '(a,i0,a,i0,a,8i8)') '  [rm]       existing block ', lb(ii), ' el ', le(ii), ' nodes ', &
                           m%blocks(lb(ii))%conn(1:m%blocks(lb(ii))%nnpe, le(ii))
                     end if
                  end do
               end if
            end if
            ! kept component: the one containing the most existing elements (otherwise the first one)
            allocate(cmp_cnt(k), source=0)
            do ii = 1, k
               if (lc(ii) == 0) cmp_cnt(comp(ii)) = cmp_cnt(comp(ii)) + 1
            end do
            keep = comp(1)
            if (maxval(cmp_cnt) > 0) keep = maxloc(cmp_cnt, dim=1)
            deallocate(cmp_cnt)
            if (scrit) then  ! cohesive crack faces: mean ft, centre of the kept side
               ftav_ = 0
               do kk = 1, k
                  ftav_ = ftav_ + elem_ft(kk)
               end do
               ftav_ = ftav_/k
               k_cur = k; comp_cur = comp(1:k)
               xb_ = comp_center(keep)
            end if
            do ii = 1, k
               if (comp(ii) /= ii) cycle  ! one root per component
               if (ii == keep) cycle
               ncomp = ncomp + 1
               p = new_node(1)
               if (p < 0) then
                  call revert_mods(); return
               end if
               src(1, nnew) = nd; wsr(1, nnew) = 1
               call interp_state(nnew)
               phv(p) = phv(nd)
               do kk = 1, k
                  if (comp(kk) /= ii) cycle
                  if (lc(kk) > 0) then
                     where (cv(:, lc(kk)) == nd) cv(:, lc(kk)) = p
                  else
                     do aa = 1, m%blocks(lb(kk))%nnpe
                        if (m%blocks(lb(kk))%conn(aa, le(kk)) == nd) then
                           nmod = nmod + 1
                           if (nmod > size(mdb)) then
                              mdb = [mdb, mdb]; mde = [mde, mde]; mda = [mda, mda]; mdo = [mdo, mdo]; mdn = [mdn, mdn]
                           end if
                           mdb(nmod) = lb(kk); mde(nmod) = le(kk); mda(nmod) = aa; mdo(nmod) = nd; mdn(nmod) = p
                           call rec_old(lb(kk), le(kk))
                           m%blocks(lb(kk))%conn(aa, le(kk)) = p
                        end if
                     end do
                  end if
               end do
               if (scrit) then  ! cohesive pair (kept node, copy)
                  xa_ = comp_center(ii)
                  npc = npc + 1
                  if (npc > size(pcf)) then
                     pcn = reshape([pcn, pcn], [2, 2*size(pcf)]); pcd = reshape([pcd, pcd], [3, 2*size(pcf)])
                     pcf = [pcf, pcf]
                  end if
                  pcn(:, npc) = [nd, p]; pcd(:, npc) = xa_ - xb_; pcf(npc) = ftav_
               end if
            end do
         end do
         ! --- colours of the children (trial without modifying the model masks) ------------
         if (allocated(tmask)) deallocate(tmask)
         if (allocated(oldmask)) deallocate(oldmask)
         allocate(tmask(2, nnew + 16), source=0_i8)
         allocate(oldmask(2, max(nloc, 1)), source=0_i8)
         ! masks recomputed: colours of the remaining reserve elements (replaced parents excluded)
         if (allocated(fresh)) deallocate(fresh)
         allocate(fresh(2, max(nloc, 1)), source=0_i8)
         do k = 1, nloc
            nd = locn(k)
            if (nd >= base) cycle
            do r = n2p(nd), n2p(nd + 1) - 1
               if (n2b(r) /= cb) cycle
               ee = n2e(r)
               if (fl(cb)%a(ee) /= 0) cycle
               if (.not. any(m%blocks(cb)%conn(:, ee) == nd)) cycle
               cc = (ee - 1)/m%blocks(cb)%rm_cap + 1
               fresh((cc - 1)/64 + 1, k) = ibset(fresh((cc - 1)/64 + 1, k), mod(cc - 1, 64))
            end do
         end do
         if (allocated(ccol)) deallocate(ccol)
         allocate(ccol(nch), source=0)
         deallocate(cfill)
         allocate(cfill(MAX_COLORS))
         cfill = m%blocks(cb)%rm_fill
         do ii = 1, nmod  ! existing reserve elements: colour -> new node
            if (mdb(ii) /= cb) cycle
            cc = (mde(ii) - 1)/m%blocks(cb)%rm_cap + 1
            call setbit(mdn(ii), cc)
         end do
         okc = .true.
         do ii = 1, nch
            msk = 0
            do aa = 1, nsx
               msk = ior(msk, getmask(cv(aa, ii)))
            end do
            best = 0; nfr = 0
            do cc = 1, MAX_COLORS
               if (btest(msk((cc - 1)/64 + 1), mod(cc - 1, 64))) cycle
               if (m%blocks(cb)%rm_cap - cfill(cc) > nfr) then
                  nfr = m%blocks(cb)%rm_cap - cfill(cc); best = cc
               end if
            end do
            if (best == 0) then
               okc = .false.; exit
            end if
            ccol(ii) = best; cfill(best) = cfill(best) + 1
            do aa = 1, nsx
               call setbit(cv(aa, ii), best)
            end do
         end do
         if (.not. okc) then
            call revert_mods()
            if (.not. m%blocks(cb)%rm_full) write(*, '(a,i0,a,es11.4,a)') 'WARNING: local remeshing, block ', cb, &
               ': reserve of elements exhausted at t = ', t, ' s: no further cut (increase the reserve)'
            m%blocks(cb)%rm_full = .true.
            return
         end if
         ! =========================== application to the model ===============================
         do k = 1, nloc  ! masks of the existing nodes: recomputed
            if (locn(k) < base) m%rm_cmask(:, locn(k)) = fresh(:, k)
         end do
         call apply_nodes()
         do ii = 1, nmod  ! colour masks (modified reserve elements)
            if (mdb(ii) /= cb) cycle
            cc = (mde(ii) - 1)/m%blocks(cb)%rm_cap + 1
            m%rm_cmask((cc - 1)/64 + 1, mdn(ii)) = ibset(m%rm_cmask((cc - 1)/64 + 1, mdn(ii)), mod(cc - 1, 64))
         end do
         call install_children()
         ! level set and normal stored at the vertices of the children of the cut elements (for later cuts)
         do ii = 1, nch
            if (cfl(ii) /= 1) cycle
            do aa = 1, nsx
               nd = cv(aa, ii)
               if (m%rm_hph(nd)) cycle
               m%rm_hph(nd) = .true.
               if (nd >= base) then
                  k = src(1, nd - base + 1)
                  m%rm_phi(nd) = phv(nd); m%rm_nrm(:, nd) = nrmall(:, k)
                  if (nsrc(nd - base + 1) == 1) m%rm_phi(nd) = phv(k)
               else
                  m%rm_phi(nd) = phv(nd); m%rm_nrm(:, nd) = nrmall(:, nd)
               end if
            end do
         end do
         ! crack faces (side of the first child, final nodes)
         do ii = 1, ncr
            sl = crf(4, ii)
            tri = 0
            do aa = 1, nfv  ! node of child sl matching it (possibly split)
               tri(aa) = crf(aa, ii)
               if (.not. any(cv(:, sl) == tri(aa))) then
                  do jc = nnew0 + 1, nnew
                     if (src(1, jc) == crf(aa, ii) .and. any(cv(:, sl) == base + jc - 1)) tri(aa) = base + jc - 1
                  end do
               end if
            end do
            m%rm_ncf = m%rm_ncf + 1
            if (m%rm_ncf > size(m%rm_cf, 2)) call grow2(m%rm_cf)
            m%rm_cf(:, m%rm_ncf) = tri
         end do
         do ii = 1, ncr  ! nodes of the crack faces (crack faces and front)
            do aa = 1, nfv
               m%rm_crk(crf(aa, ii)) = 1
            end do
         end do
         do jc = nnew0 + 1, nnew  ! split nodes: both copies lie on a crack face
            m%rm_crk(base + jc - 1) = 1
            m%rm_twin(base + jc - 1) = 1; m%rm_twin(src(1, jc)) = 1
         end do
         call toc(6)
         call recompute_masses(dts)
         dtnew = min(dtnew, dts)
         if (scrit .and. npc > 0) call lip_add()  ! (nodal masses: stable stiffness)
         call toc(7)
         call transfer_loads()
         call toc(8)
         if (m%blocks(cb)%rm_rest) call lock_near_crack()
         call toc(9)
         if (m%pf_nb > 0 .and. .not. m%pf_skip) then  ! (after locking: healed copies of d)
            call pf_assemble_update(m, nrc, rcb, rce, rcd, rcn, nrc + nch, [rcb(1:nrc), [(cb, ii = 1, nch)]], &
                                    [rce(1:nrc), cslot(1:nch)])
         end if
         call toc(10)
         call update_contacts()
         call toc(11)
         call write_event()
         call toc(12)
         m%blocks(cb)%rm_nev = m%blocks(cb)%rm_nev + 1
         m%blocks(cb)%rm_ncut = m%blocks(cb)%rm_ncut + count(fl_list_is_c())
         m%blocks(cb)%rm_nsplit = m%blocks(cb)%rm_nsplit + (nnew - nnew0)
         nchg = npar
         if (m%blocks(cb)%rm_nev == 1) write(*, '(a,i0,a,es11.4,a,i0,a,i0,a,a,i0,a)') '  local remeshing, block ', cb, &
            ': first crack inserted at t = ', t, ' s (', count(fl_list_is_c()), ' elements cut, ', nch, &
            trim(merge(' triangles ', ' tetrahedra', dim2)), ', ', nnew - nnew0, ' nodes split)'
      end subroutine commit

      !> True if elements i1 and i2 of the list around the node share a face that is not a crack face (inserted, or a
      !> hole of the surface aligned with the crack).
      logical function adjacent(i1, i2)
         integer, intent(in) :: i1, i2
         integer :: na1(8), na2(8), n1_, n2_, c_, u1, u2, cm(8)
         call nodes_of(i1, na1, n1_); call nodes_of(i2, na2, n2_)
         c_ = 0
         do u1 = 1, n1_
            do u2 = 1, n2_
               if (na1(u1) == na2(u2)) then
                  c_ = c_ + 1; cm(c_) = na1(u1)
               end if
            end do
         end do
         adjacent = c_ >= nfv
         if (adjacent .and. c_ == nfv) then  ! crack face (earlier or from this event)
            if (kh_get(hco, fkey(cm(1:nfv), nfv)) /= 0) adjacent = .false.
         end if
         if (adjacent .and. c_ == nfv) then  ! hole in the surface: face between crack nodes
            if (all(cm(1:nfv) < base)) then
               if (all(m%rm_crk(cm(1:nfv)) /= 0)) adjacent = .false.  ! (including steps in the surface)
            end if
         end if
         if (adjacent .and. lc(i1) > 0 .and. lc(i2) > 0) then
            if (cfl(lc(i1)) == 1 .and. cfl(lc(i2)) == 1 .and. csd(lc(i1)) /= csd(lc(i2))) adjacent = .false.
         end if
      end function adjacent
      !> Normals of the inserted crack faces and list of faces per node (used to detect holes).
      subroutine crack_face_normals()
         integer :: f_, a_, q_
         real(dp) :: fn_(3)
         if (allocated(cfn)) deallocate(cfn)
         if (allocated(cfp)) deallocate(cfp)
         if (allocated(cfl_)) deallocate(cfl_)
         allocate(cfn(3, max(m%rm_ncf, 1)), source=0.0_dp)
         allocate(cfp(m%nnode + 1), source=0)
         do f_ = 1, m%rm_ncf
            fn_ = cf_normal(m, f_)
            cfn(:, f_) = fn_
            do a_ = 1, cf_nv(m, f_)
               q_ = m%rm_cf(a_, f_)
               cfp(q_ + 1) = cfp(q_ + 1) + 1
            end do
         end do
         cfp(1) = 1
         do q_ = 1, m%nnode
            cfp(q_ + 1) = cfp(q_ + 1) + cfp(q_)
         end do
         allocate(cfl_(max(cfp(m%nnode + 1) - 1, 1)))
         allocate(cfc_(m%nnode), source=0)
         do f_ = 1, m%rm_ncf
            do a_ = 1, cf_nv(m, f_)
               q_ = m%rm_cf(a_, f_)
               cfl_(cfp(q_) + cfc_(q_)) = f_; cfc_(q_) = cfc_(q_) + 1
            end do
         end do
         deallocate(cfc_)
      end subroutine crack_face_normals
      !> Face tri (crack nodes) aligned (|cos| > 0.7) with an inserted crack face touching one of its nodes (or their
      !> twin).
      logical function aligned_with_crack(tri_)
         integer, intent(in) :: tri_(3)
         real(dp) :: fn_(3)
         integer :: a_, q_
         aligned_with_crack = .false.
         if (dim2) then
            fn_ = [m%x0(2, tri_(2)) - m%x0(2, tri_(1)), m%x0(1, tri_(1)) - m%x0(1, tri_(2)), 0.0_dp]
         else
            fn_ = cross_(m%x0(:, tri_(2)) - m%x0(:, tri_(1)), m%x0(:, tri_(3)) - m%x0(:, tri_(1)))
         end if
         if (norm2(fn_) <= 0.0_dp) return
         fn_ = fn_/norm2(fn_)
         do a_ = 1, nfv
            do q_ = cfp(tri_(a_)), cfp(tri_(a_) + 1) - 1
               if (abs(dot_product(fn_, cfn(:, cfl_(q_)))) > 0.7_dp) then
                  aligned_with_crack = .true.; return
               end if
            end do
            ! crack normal stored at the node (also at the copies of split nodes, which are absent from the stored faces
            ! since those only carry the nodes of one crack face)
            if (m%rm_hph(tri_(a_))) then
               if (norm2(real(m%rm_nrm(:, tri_(a_)), dp)) > 0.0_dp) then
                  if (abs(dot_product(fn_, real(m%rm_nrm(:, tri_(a_)), dp)))/ &
                      norm2(real(m%rm_nrm(:, tri_(a_)), dp)) > 0.7_dp) then
                     aligned_with_crack = .true.; return
                  end if
               end if
            end if
         end do
      end function aligned_with_crack
      !> Debug output for the face shared by elements i1 and i2 (crack flags, alignment, adjacency).
      subroutine dbg_pair(i1, i2)
         integer, intent(in) :: i1, i2
         integer :: na1(8), na2(8), n1_, n2_, c_, u1, u2, cm(8)
         call nodes_of(i1, na1, n1_); call nodes_of(i2, na2, n2_)
         c_ = 0
         do u1 = 1, n1_
            do u2 = 1, n2_
               if (na1(u1) == na2(u2)) then
                  c_ = c_ + 1; cm(c_) = na1(u1)
               end if
            end do
         end do
         if (c_ /= nfv) return
         if (dim2) cm(3) = cm(2)
         write(*, '(a,3i8,a,3i2,a,l2,a,l2,a,l2)') '  [rmr]   face ', cm(1:3), ' crk ', m%rm_crk(cm(1:3)), &
            ' hph ', all(m%rm_hph(cm(1:3))), ' aligned ', aligned_with_crack(cm(1:3)), ' adjacent ', adjacent(i1, i2)
      end subroutine dbg_pair
      !> Stores the current phase-field unknowns of an assembled element before it changes (once).
      subroutine rec_old(b_, e_)
         integer, intent(in) :: b_, e_
         integer :: a_
         if (m%pf_nb == 0) return
         if (.not. m%blocks(b_)%pf_on) return
         if (m%blocks(b_)%active(e_) == 0 .or. m%blocks(b_)%pf_was(e_) == 0) return
         if (kh_get(hrc, [b_, e_, 0, 0]) /= 0) return
         nrc = nrc + 1
         if (nrc > size(rcb)) then
            rcb = [rcb, rcb]; rce = [rce, rce]; rcn = [rcn, rcn]
            block
               integer, allocatable :: t_(:, :)
               allocate(t_(8, 2*size(rcd, 2)), source=0); t_(:, 1:size(rcd, 2)) = rcd; call move_alloc(t_, rcd)
            end block
         end if
         call kh_put(hrc, [b_, e_, 0, 0], nrc)
         rcb(nrc) = b_; rce(nrc) = e_; rcn(nrc) = m%blocks(b_)%nnpe; rcd(:, nrc) = 0
         do a_ = 1, m%blocks(b_)%nnpe
            rcd(a_, nrc) = edof(m, m%blocks(b_), e_, a_)
         end do
      end subroutine rec_old
      !> ft of element i_ of the list around a node (children: their parent), Weibull included.
      real(dp) function elem_ft(i_)
         integer, intent(in) :: i_
         integer :: b_, e_
         if (lc(i_) > 0) then
            b_ = cpb(lc(i_)); e_ = cpe(lc(i_))
         else
            b_ = lb(i_); e_ = le(i_)
         end if
         elem_ft = m%blocks(b_)%pf_ft
         if (allocated(m%blocks(b_)%pf_fte)) elem_ft = m%blocks(b_)%pf_fte(e_)
      end function elem_ft
      !> Centre (initial configuration) of the elements of component c_ around the current node.
      function comp_center(c_) result(xc_)
         integer, intent(in) :: c_
         real(dp) :: xc_(3)
         integer :: i_, n_, a_, nds(8), nn_
         xc_ = 0; n_ = 0
         do i_ = 1, size(par)
            if (i_ > k_cur) exit
            if (comp_cur(i_) /= c_) cycle
            call nodes_of(i_, nds, nn_)
            do a_ = 1, nn_
               xc_ = xc_ + pos0(nds(a_))
            end do
            n_ = n_ + nn_
         end do
         if (n_ > 0) xc_ = xc_/n_
      end function comp_center
      !> Cohesive pairs of the event: tributary area (1/3 of the crack faces touching the node or its copy) and mean
      !> normal oriented from the node side towards the copy side; critical opening 2 Gf/ft.
      subroutine lip_add()
         type(khash_t) :: hn, hp
         integer, allocatable :: nx(:)
         real(dp), allocatable :: ar(:), nv(:, :)
         integer :: f_, a_, j_, v_, n1_
         real(dp) :: fn_(3), af_, sg_, gf_, dtl_, mr_, kc_, tp_, wsh_(3)
         call kh_init(hn, 2*npc + 16); call kh_init(hp, 2*npc + 16)
         allocate(nx(npc), source=0); allocate(ar(npc), source=0.0_dp); allocate(nv(3, npc), source=0.0_dp)
         do j_ = 1, npc
            nx(j_) = kh_get(hn, [pcn(1, j_), 0, 0, 0])  ! chain of the pairs of one node
            call kh_put(hn, [pcn(1, j_), 0, 0, 0], j_)
            call kh_put(hp, [pcn(2, j_), 0, 0, 0], j_)
         end do
         do f_ = 1, m%rm_ncf
            fn_ = cf_normal(m, f_)
            call cf_shares(m, f_, m%blocks(cb)%thick, wsh_)
            if (sum(wsh_) <= 0.0_dp .or. norm2(fn_) <= 0.0_dp) cycle
            do a_ = 1, cf_nv(m, f_)
               v_ = m%rm_cf(a_, f_)
               af_ = wsh_(a_)  ! share of the face measure given to node a_
               j_ = kh_get(hn, [v_, 0, 0, 0])
               do while (j_ > 0)
                  sg_ = sign(1.0_dp, dot_product(fn_, pcd(:, j_)))
                  ar(j_) = ar(j_) + af_; nv(:, j_) = nv(:, j_) + sg_*af_*fn_
                  j_ = nx(j_)
               end do
               j_ = kh_get(hp, [v_, 0, 0, 0])
               if (j_ > 0) then
                  sg_ = sign(1.0_dp, dot_product(fn_, pcd(:, j_)))
                  ar(j_) = ar(j_) + af_; nv(:, j_) = nv(:, j_) + sg_*af_*fn_
               end if
            end do
         end do
         gf_ = m%blocks(cb)%pf_gc
         dtl_ = m%dtn
         if (.not. dtl_ > 0.0_dp) dtl_ = m%rm_dt0
         call lip_grow(m, m%rm_nlc + npc)
         do j_ = 1, npc
            if (ar(j_) <= 0.0_dp) cycle
            if (norm2(nv(:, j_)) > 0.0_dp) then
               nv(:, j_) = nv(:, j_)/norm2(nv(:, j_))
            else if (norm2(pcd(:, j_)) > 0.0_dp) then
               nv(:, j_) = pcd(:, j_)/norm2(pcd(:, j_))
            else
               cycle
            end if
            ! initial stiffness stable for the explicit step (reduced mass of the pair); the pair strength is limited to
            ! sqrt(2 Gf kc) when the critical opening 2 Gf/ft is not resolved by the time step (energy Gf conserved:
            ! peak T*, critical opening 2 Gf / T*)
            mr_ = m%mass(pcn(1, j_))*m%mass(pcn(2, j_))/max(m%mass(pcn(1, j_)) + m%mass(pcn(2, j_)), tiny(1.0_dp))
            kc_ = 0.2_dp*mr_/(max(dtl_, tiny(1.0_dp))**2*ar(j_))
            tp_ = pcf(j_)
            if (2.0_dp*gf_*kc_ < tp_**2) then
               tp_ = sqrt(2.0_dp*gf_*kc_); m%rm_nlred = m%rm_nlred + 1
            end if
            m%rm_nlc = m%rm_nlc + 1; n1_ = m%rm_nlc
            m%rm_lc(:, n1_) = pcn(:, j_); m%rm_la(n1_) = ar(j_); m%rm_ln(:, n1_) = nv(:, j_)
            m%rm_lft(n1_) = tp_; m%rm_ldc(n1_) = 2.0_dp*gf_/tp_; m%rm_ldm(n1_) = 0; m%rm_lk(n1_) = kc_
            m%rm_lt(:, n1_) = 0; m%rm_lo(:, n1_) = 0
         end do
      end subroutine lip_add
      !> Nodes of element i_ of the list around the node (child tetrahedron or existing element).
      subroutine nodes_of(i_, nds, nn_)
         integer, intent(in) :: i_
         integer, intent(out) :: nds(8), nn_
         if (lc(i_) > 0) then
            nn_ = nsx; nds(1:nsx) = cv(1:nsx, lc(i_))
         else
            nn_ = m%blocks(lb(i_))%nnpe; nds(1:nn_) = m%blocks(lb(i_))%conn(1:nn_, le(i_))
         end if
      end subroutine nodes_of
      !> Union-find: root of i_.
      integer recursive function root(i_) result(r_)
         integer, intent(in) :: i_
         r_ = i_
         do while (par(r_) /= r_)
            r_ = par(r_)
         end do
      end function root
      !> Union-find: merges the sets of i1 and i2 (smallest index as root).
      subroutine unite(i1, i2)
         integer, intent(in) :: i1, i2
         integer :: r1, r2
         r1 = root(i1); r2 = root(i2)
         if (r1 /= r2) par(max(r1, r2)) = min(r1, r2)
      end subroutine unite
      !> Colour mask of node nd_ (new node, or existing node with a modified mask in the hash table).
      function getmask(nd_) result(mk)
         integer, intent(in) :: nd_
         integer(i8) :: mk(2)
         if (nd_ >= base) then
            if (nd_ - base + 1 > size(tmask, 2)) call grow_tmask()
            mk = tmask(:, nd_ - base + 1)
         else
            pp = kh_get(hm, [nd_, 0, 0, 0])
            if (pp > 0) then
               mk = ior(fresh(:, pp), oldmask(:, pp))
            else
               mk = m%rm_cmask(:, nd_)
            end if
         end if
      end function getmask
      !> Sets bit c_ (colour) in the mask of node nd_.
      subroutine setbit(nd_, c_)
         integer, intent(in) :: nd_, c_
         integer :: w_
         w_ = (c_ - 1)/64 + 1
         if (nd_ >= base) then
            if (nd_ - base + 1 > size(tmask, 2)) call grow_tmask()
            tmask(w_, nd_ - base + 1) = ibset(tmask(w_, nd_ - base + 1), mod(c_ - 1, 64))
         else
            pp = kh_get(hm, [nd_, 0, 0, 0])
            if (pp == 0) return
            oldmask(w_, pp) = ibset(oldmask(w_, pp), mod(c_ - 1, 64))
         end if
      end subroutine setbit
      !> Grows the colour masks of the new nodes.
      subroutine grow_tmask()
         integer(i8), allocatable :: t2(:, :)
         allocate(t2(2, 2*size(tmask, 2) + 16), source=0_i8); t2(:, 1:size(tmask, 2)) = tmask
         call move_alloc(t2, tmask)
      end subroutine grow_tmask
      !> Undoes the connectivity changes of existing elements (failed attempt).
      subroutine revert_mods()
         integer :: r_
         do r_ = nmod, 1, -1
            m%blocks(mdb(r_))%conn(mda(r_), mde(r_)) = mdo(r_)
         end do
         nmod = 0
      end subroutine revert_mods
      !> Flags of the parents: .true. for a cut element (C), .false. for a transition element.
      function fl_list_is_c() result(isc)
         logical :: isc(npar)
         integer :: r_
         do r_ = 1, npar
            isc(r_) = fl(prb(r_))%a(pre(r_)) == 1
         end do
      end function fl_list_is_c


      ! ---------------------------------------------------------------------------------
      !> New nodes: interpolated state, inherited boundary conditions.
      subroutine apply_nodes()
         integer :: k, id, r, d, sid, nadd, ibc, ib0
         real(dp) :: val, v1
         logical :: fx
         integer, allocatable :: nbn(:), nbd(:), nba(:)
         real(dp), allocatable :: nbv(:), nbc_(:)
         allocate(nbn(64), nbd(64), nbv(64), nba(64), nbc_(64))
         nadd = 0
         do k = 1, nnew
            id = base + k - 1
            m%x0(:, id) = tx0(:, k); m%u(:, id) = tu(:, k); m%v(:, id) = tv(:, k); m%a(:, id) = ta(:, k)
            if (m%pf_nb > 0) m%pf_d(id) = td(k)
            m%rm_dref(id) = 0  ! reference d (healed material): average of the sources
            do r = 1, nsrc(k)  ! (not healed if one source is not)
               if (m%rm_dref(src(r, k)) < 0.0_dp) then
                  m%rm_dref(id) = -1; exit
               end if
               m%rm_dref(id) = m%rm_dref(id) + wsr(r, k)*m%rm_dref(src(r, k))
            end do
            if (m%pf_nb > 0 .and. m%rm_dref(id) >= 0.0_dp .and. allocated(m%pf_hdof)) then
               m%pf_d(id) = 0  ! node in healed material: healed d of the sources
               do r = 1, nsrc(k)
                  if (m%pf_hdof(src(r, k)) > 0) then
                     m%pf_d(id) = m%pf_d(id) + wsr(r, k)*m%pf_dh(src(r, k))
                  else
                     m%pf_d(id) = m%pf_d(id) + wsr(r, k)*m%pf_d(src(r, k))
                  end if
               end do
            end if
            m%mass(id) = 0; m%mass_aug(id) = 0; m%inv_mass(id) = 0
            m%rm_twin(id) = 0; m%rm_crk(id) = 0; m%rm_cmask(:, id) = 0
            if (.not. allocated(m%bcfix)) cycle
            do d = 1, 3  ! dof prescribed if all sources prescribe it (same value)
               fx = .true.; val = 0; ib0 = 0
               do r = 1, nsrc(k)
                  sid = src(r, k)
                  if (.not. m%bcfix(d, sid)) then
                     fx = .false.; exit
                  end if
                  ibc = bc_index(sid, d)
                  v1 = 0
                  if (ibc > 0) v1 = m%bc_v0(ibc)
                  if (r == 1) then
                     val = v1; ib0 = ibc
                  else if (abs(v1 - val) > 1.0e-12_dp*max(abs(val), 1.0_dp)) then
                     fx = .false.; exit
                  else if (ibc > 0 .and. ib0 > 0) then
                     if (m%bc_amp(ibc) /= m%bc_amp(ib0)) then
                        fx = .false.; exit
                     end if
                  end if
               end do
               if (fx) then
                  m%bcfix(d, id) = .true.
                  nadd = nadd + 1
                  if (nadd > size(nbn)) then
                     nbn = [nbn, nbn]; nbd = [nbd, nbd]; nbv = [nbv, nbv]; nba = [nba, nba]; nbc_ = [nbc_, nbc_]
                  end if
                  nbn(nadd) = id; nbd(nadd) = d; nbv(nadd) = val
                  nba(nadd) = 0; nbc_(nadd) = val
                  if (ib0 > 0) then
                     nba(nadd) = m%bc_amp(ib0); nbc_(nadd) = m%bc_val(ib0)
                  end if
               else
                  m%bcfix(d, id) = .false.
               end if
            end do
         end do
         if (nadd > 0) then
            m%bc_node = [m%bc_node, int(nbn(1:nadd), ip)]
            m%bc_dof = [m%bc_dof, int(nbd(1:nadd), ip)]
            m%bc_val = [m%bc_val, nbc_(1:nadd)]
            m%bc_v0 = [m%bc_v0, nbv(1:nadd)]
            m%bc_amp = [m%bc_amp, int(nba(1:nadd), ip)]
            m%nbc = m%nbc + nadd
         end if
         m%blocks(cb)%rm_nnext = base + nnew
      end subroutine apply_nodes

      !> Last boundary condition prescribing dof d of node nd (0 if none).
      integer function bc_index(nd, d)
         integer, intent(in) :: nd, d
         integer :: i_
         bc_index = 0
         do i_ = m%nbc, 1, -1
            if (m%bc_node(i_) == nd .and. m%bc_dof(i_) == d) then
               bc_index = i_; return
            end if
         end do
      end function bc_index

      !> Replaced parents; child tetrahedra placed in the reserve (state of the parent).
      subroutine install_children()
         integer :: ii, b, ee, s, c, aa
         real(dp) :: xx(3, 4), bb(3, 4), v0
         if (allocated(cslot)) deallocate(cslot)
         allocate(cslot(nch), source=0)
         do ii = 1, npar
            b = prb(ii); ee = pre(ii)
            m%blocks(b)%active(ee) = 0; m%blocks(b)%rm_gone(ee) = 1
         end do
         associate (cbk => m%blocks(cb))
            do ii = 1, nch
               c = ccol(ii)
               s = cbk%cptr(c) + cbk%rm_fill(c)
               cbk%rm_fill(c) = cbk%rm_fill(c) + 1
               cbk%conn(:, s) = cv(1:cbk%nnpe, ii)
               do aa = 1, nsx
                  m%rm_cmask((c - 1)/64 + 1, cv(aa, ii)) = ibset(m%rm_cmask((c - 1)/64 + 1, cv(aa, ii)), mod(c - 1, 64))
               end do
               b = cpb(ii); ee = cpe(ii)
               call copy_state(b, ee, s)
               xx = 0
               do aa = 1, nsx
                  xx(:, aa) = m%x0(:, cv(aa, ii))
               end do
               if (dim2) then  ! area x thickness, or volume of the ring
                  v0 = el2d_volume(cbk%etype, cbk%pmode, cbk%thick, xx)
               else
                  call tet_bvec(xx, bb, v0)
               end if
               cbk%vol0(s) = v0
               cbk%active(s) = 1; cbk%rm_gone(s) = 0; cbk%rm_ms(s) = 1
               cbk%rm_cc(s) = merge(1, 0, cfl(ii) == 1)
               cslot(ii) = s
            end do
         end associate
      end subroutine install_children

      !> Copies the material state of parent element pe_ (block pbi) to reserve slot s.
      subroutine copy_state(pbi, pe_, s)
         integer, intent(in) :: pbi, pe_, s
         integer :: nsd
         associate (pb => m%blocks(pbi), cbk => m%blocks(cb))
         cbk%stress(:, s) = pb%stress(:, pe_)
         cbk%statev(:, s) = pb%statev(:, pe_)
         cbk%jr(s) = pb%jr(pe_)
         cbk%edt0(s) = huge(1.0_dp); cbk%edt(s) = pb%edt(pe_)
         cbk%lec(:, s) = pb%lec(:, pe_)
         if (allocated(cbk%sdv) .and. allocated(pb%sdv)) then
            nsd = min(size(cbk%sdv, 1), size(pb%sdv, 1))
            cbk%sdv(1:nsd, s) = pb%sdv(1:nsd, pe_)
            cbk%uen(:, s) = pb%uen(:, pe_); cbk%fold(:, s) = pb%fold(:, pe_); cbk%uold(:, s) = pb%uold(:, pe_)
         end if
         if (allocated(cbk%uax) .and. allocated(pb%uax)) cbk%uax(:, s) = pb%uax(:, pe_)
         if (allocated(cbk%thr) .and. allocated(pb%thr)) cbk%thr(s) = pb%thr(pe_)  ! plane stress: thickness ratio
         if (allocated(cbk%mwv) .and. allocated(pb%mwv)) cbk%mwv(s) = pb%mwv(pe_)
         if (cbk%pf_on .and. pb%pf_on) then
            cbk%pf_h(s) = pb%pf_h(pe_); cbk%pf_de(s) = pb%pf_de(pe_); cbk%pf_gp(s) = pb%pf_gp(pe_)
            if (allocated(cbk%pf_dp) .and. allocated(pb%pf_dp)) then
               cbk%pf_dp(s) = pb%pf_dp(pe_); cbk%pf_sd(:, s) = pb%pf_sd(:, pe_)
            end if
            if (allocated(cbk%pf_lk) .and. allocated(pb%pf_lk)) cbk%pf_lk(s) = pb%pf_lk(pe_)
            if (allocated(cbk%pf_fte) .and. allocated(pb%pf_fte)) cbk%pf_fte(s) = pb%pf_fte(pe_)
         end if
         end associate
      end subroutine copy_state

      !> Lumped masses of the affected nodes (present elements of the part), added mass of created tetrahedra whose
      !> critical step is too small, conservation of momentum.
      subroutine recompute_masses(dtmin_new)
         real(dp), intent(out) :: dtmin_new
         logical, allocatable :: aff(:)
         real(dp), allocatable :: mo(:), inc(:)
         integer :: ii, b, ee, aa, nd, d
         real(dp) :: me, p0(3), p1(3), mt(3), xx(3, 4), bb(3, 4), vc, le, c, dte, tgt, ms, wm, rh, me4(4), ar2
         real(dp) :: ke0(3), ke1(3), vb, kb_, al
         allocate(aff(m%nnode), source=.false.)
         do ii = 1, npar
            b = prb(ii); ee = pre(ii)
            do aa = 1, m%blocks(b)%nnpe
               aff(m%blocks(b)%conn(aa, ee)) = .true.
            end do
         end do
         do ii = 1, nch
            aff(cv(1:nsx, ii)) = .true.
         end do
         do ii = 1, nnew
            aff(base + ii - 1) = .true.
         end do
         do ii = 1, nmod
            aff(mdo(ii)) = .true.; aff(mdn(ii)) = .true.
         end do
         allocate(mo(m%nnode), inc(m%nnode), source=0.0_dp)
         p0 = 0; ke0 = 0
         do nd = 1, m%nnode
            if (.not. aff(nd)) cycle
            mo(nd) = m%mass(nd); inc(nd) = m%mass_aug(nd) - m%mass(nd)
            p0 = p0 + m%mass_aug(nd)*m%v(:, nd)
            do d = 1, 3
               if (.not. m%bcfix(d, nd)) ke0(d) = ke0(d) + 0.5_dp*m%mass_aug(nd)*m%v(d, nd)**2
            end do
            m%mass(nd) = 0
         end do
         ! added mass of the created tetrahedra (target minimum critical step: rm_dtr x initial step)
         dtmin_new = huge(1.0_dp)
         associate (cbk => m%blocks(cb), mat => m%mats(m%blocks(cb)%matid))
            wm = mat_wave_modulus(mat)
            tgt = cbk%rm_dtr*m%rm_dt0
            do ii = 1, nch
               ee = cslot(ii)
               xx = 0
               do aa = 1, nsx
                  xx(:, aa) = m%x0(:, cbk%conn(aa, ee)) + m%u(:, cbk%conn(aa, ee))
               end do
               if (dim2) then
                  ar2 = simplex_vol(xx)
                  vc = el2d_volume(cbk%etype, cbk%pmode, cbk%thick, xx)
                  le = el2d_char_length(cbk%etype, xx, ar2)
               else
                  call tet_bvec(xx, bb, vc)
                  le = tet_char_length(xx, vc)
               end if
               rh = mat%rho0*cbk%vol0(ee)/max(vc, tiny(1.0_dp))
               if (allocated(cbk%mwv)) then
                  c = sqrt(max(cbk%mwv(ee), wm)/rh)
               else
                  c = sqrt(wm/rh)
               end if
               dte = crit_dt(le, c, 0.0_dp, m%ctrl%bv1, m%ctrl%bv2)
               ms = 1
               if (tgt > 0.0_dp .and. dte < tgt) ms = (tgt/dte)**2
               cbk%rm_ms(ee) = ms
               cbk%rm_madd = cbk%rm_madd + (ms - 1.0_dp)*mat%rho0*cbk%vol0(ee)
               dtmin_new = min(dtmin_new, dte*sqrt(ms))
            end do
         end associate
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b), mat => m%mats(m%blocks(b)%matid))
               do ee = 1, blk%nel
                  if (blk%rm_gone(ee) /= 0) cycle
                  if (.not. any(aff(blk%conn(1:blk%nnpe, ee)))) cycle
                  me = mat%rho0*blk%vol0(ee)/blk%nnpe
                  me4 = me
                  if (dim2) then  ! 2D lumped masses (axisymmetric: more mass on the outer nodes)
                     xx = 0
                     do aa = 1, blk%nnpe
                        xx(:, aa) = m%x0(:, blk%conn(aa, ee))
                     end do
                     call el2d_mass(blk%etype, blk%pmode, blk%thick, mat%rho0, xx, me4)
                  end if
                  if (allocated(blk%rm_ms)) me4 = me4*blk%rm_ms(ee)
                  do aa = 1, blk%nnpe
                     nd = blk%conn(aa, ee)
                     if (aff(nd)) m%mass(nd) = m%mass(nd) + me4(min(aa, 4))
                  end do
               end do
            end associate
         end do
         p1 = 0; mt = 0
         do nd = 1, m%nnode
            if (.not. aff(nd)) cycle
            m%mass_aug(nd) = m%mass(nd) + inc(nd)
            if (m%mass_aug(nd) > 0.0_dp) then
               m%inv_mass(nd) = 1.0_dp/m%mass_aug(nd)
            else
               m%inv_mass(nd) = 0
            end if
            p1 = p1 + m%mass_aug(nd)*m%v(:, nd)
            do d = 1, 3
               if (.not. m%bcfix(d, nd)) mt(d) = mt(d) + m%mass_aug(nd)
            end do
         end do
         do nd = 1, m%nnode  ! momentum conserved (free dofs)
            if (.not. aff(nd)) cycle
            do d = 1, 3
               if (.not. m%bcfix(d, nd) .and. mt(d) > 0.0_dp) m%v(d, nd) = m%v(d, nd) + (p0(d) - p1(d))/mt(d)
            end do
            if (allocated(m%invm)) m%invm(:, nd) = merge(0.0_dp, m%inv_mass(nd), m%bcfix(:, nd))
            if (allocated(m%cinv)) m%cinv(nd) = m%inv_mass(nd)
         end do
         if (.not. scrit) return
         ! stress-based insertion (frequent events in moving matter): the mass added to new tetrahedra must not create
         ! kinetic energy: deviations from the mean velocity of the affected nodes are reduced (momentum unchanged) if
         ! the kinetic energy increased
         ke1 = 0
         do nd = 1, m%nnode
            if (.not. aff(nd)) cycle
            do d = 1, 3
               if (.not. m%bcfix(d, nd)) ke1(d) = ke1(d) + 0.5_dp*m%mass_aug(nd)*m%v(d, nd)**2
            end do
         end do
         do d = 1, 3
            if (.not. (ke1(d) > ke0(d)) .or. mt(d) <= 0.0_dp) cycle
            vb = p0(d)/mt(d); kb_ = 0.5_dp*mt(d)*vb**2
            if (ke1(d) - kb_ <= 0.0_dp) cycle
            al = sqrt(max(ke0(d) - kb_, 0.0_dp)/(ke1(d) - kb_))
            do nd = 1, m%nnode
               if (.not. aff(nd) .or. m%bcfix(d, nd)) cycle
               m%v(d, nd) = vb + al*(m%v(d, nd) - vb)
            end do
            m%rm_ekin = m%rm_ekin + (ke0(d) - ke1(d))
         end do
      end subroutine recompute_masses

      !> Pressures and tractions: faces of the replaced parents -> outer faces of the children lying on these faces;
      !> split nodes of the faces of modified existing elements.
      subroutine transfer_loads()
         integer :: il, f, k, ii, j, nfn, aa, kk, ncand_, tri(3)
         type(khash_t) :: hp
         if (m%npl == 0) return
         call kh_init(hp, 2*npar)
         do ii = 1, npar
            call kh_put(hp, [prb(ii), m%blocks(prb(ii))%orig(pre(ii)), 0, 0], ii)
         end do
         do il = 1, m%npl
            associate (pl => m%ploads(il))
               if (allocated(fnn)) deallocate(fnn, ownl)
               if (allocated(facl)) deallocate(facl)
               allocate(fnn(4, pl%nf + 64), ownl(2, pl%nf + 64), facl(pl%nf + 64))
               nadd = 0
               do f = 1, pl%nf
                  ii = kh_get(hp, [int(pl%own(1, f)), int(pl%own(2, f)), 0, 0])
                  if (ii == 0) then
                     call keep_face(int(pl%fn(:, f)), int(pl%own(:, f)), pl%fac(f))
                     cycle
                  end if
                  ! nodes of the face: corners + cut points of its edges and of its diagonal
                  nfn = merge(4, 3, pl%fn(4, f) /= 0)
                  if (pl%fn(3, f) == 0) nfn = 2  ! 2D edge
                  nset = 0
                  do aa = 1, nfn
                     nset = nset + 1; setn(nset) = pl%fn(aa, f)
                  end do
                  do aa = 1, nfn
                     do kk = aa + 1, nfn
                        k = kh_get(he, ekey(int(pl%fn(aa, f)), int(pl%fn(kk, f))))
                        if (k < 0) then
                           nset = nset + 1; setn(nset) = -k
                        end if
                     end do
                  end do
                  ! children of the parent with a face whose three nodes are in the set (split nodes included)
                  do j = 1, nch
                     if (cpb(j) /= prb(ii) .or. cpe(j) /= pre(ii)) cycle
                     do kk = 1, nsf
                        tri = 0; tri(1:nfv) = cv(SF(1:nfv, kk), j)
                        ncand_ = 0
                        do aa = 1, nfv
                           if (in_set(tri(aa))) ncand_ = ncand_ + 1
                        end do
                        if (ncand_ /= nfv) cycle
                        call keep_face([tri(1), tri(2), tri(3), 0], [cb, cslot(j)], pl%fac(f))
                     end do
                  end do
               end do
               if (rm_dbg == 1) write(*, '(a,i0,a,es14.6,a,es14.6,a,i0,a,i0)') '  [rm]   pressure ', il, ': area ', &
                  load_area(pl%fn, pl%nf), ' -> ', load_area(int(fnn(:, 1:nadd), ip), nadd), ', faces ', pl%nf, ' -> ', nadd
               deallocate(pl%fn, pl%own, pl%fac)
               allocate(pl%fn(4, nadd), pl%own(2, nadd), pl%fac(nadd))
               pl%fn = int(fnn(:, 1:nadd), ip); pl%own = int(ownl(:, 1:nadd), ip); pl%fac = facl(1:nadd)
               pl%nf = nadd
            end associate
         end do
      end subroutine transfer_loads

      !> Area (vector sum, norm) of a set of faces, initial configuration (diagnostic).
      real(dp) function load_area(fn_, nf_)
         integer, intent(in) :: nf_
         integer(ip), intent(in) :: fn_(4, nf_)
         integer :: f_
         real(dp) :: a_(3), p1(3), p2(3), p3(3), p4(3)
         a_ = 0
         do f_ = 1, nf_
            p1 = m%x0(:, fn_(1, f_)); p2 = m%x0(:, fn_(2, f_))
            if (fn_(3, f_) == 0) then  ! 2D edge: length vector (outward normal)
               a_ = a_ + [p2(2) - p1(2), p1(1) - p2(1), 0.0_dp]
               cycle
            end if
            p3 = m%x0(:, fn_(3, f_))
            if (fn_(4, f_) == 0) then
               a_ = a_ + 0.5_dp*cross_(p2 - p1, p3 - p1)
            else
               p4 = m%x0(:, fn_(4, f_))
               a_ = a_ + 0.5_dp*cross_(p3 - p1, p4 - p2)
            end if
         end do
         load_area = norm2(a_)
      end function load_area

      !> True if node n_ belongs to the face node set (a split node copy counts as its source).
      logical function in_set(n_)
         integer, intent(in) :: n_
         integer :: r_
         in_set = .false.
         do r_ = 1, nset
            if (setn(r_) == n_) then
               in_set = .true.; return
            end if
         end do
         if (n_ >= base) then  ! copy of a split node
            r_ = n_ - base + 1
            if (nsrc(r_) == 1) then
               if (any(setn(1:nset) == src(1, r_))) in_set = .true.
            end if
         end if
      end function in_set
      !> Keeps load face q_ (owner o_, factor fc_), with the nodes replaced in the owner element by splitting.
      subroutine keep_face(q_, o_, fc_)
         integer, intent(in) :: q_(4), o_(2)
         real(dp), intent(in) :: fc_
         integer :: q2(4), r_, b_, e_, a_
         integer, allocatable :: t4(:, :), t2(:, :)
         real(dp), allocatable :: t1(:)
         q2 = q_
         ! nodes replaced in the owner element (splitting)
         b_ = o_(1); e_ = m%blocks(b_)%pos(o_(2))
         do r_ = 1, 4
            if (q2(r_) == 0) cycle
            if (any(m%blocks(b_)%conn(1:m%blocks(b_)%nnpe, e_) == q2(r_))) cycle
            do a_ = 1, nmod
               if (mdb(a_) == b_ .and. mde(a_) == e_ .and. mdo(a_) == q2(r_)) q2(r_) = mdn(a_)
            end do
         end do
         nadd = nadd + 1
         if (nadd > size(fnn, 2)) then
            allocate(t4(4, 2*size(fnn, 2))); t4(:, 1:size(fnn, 2)) = fnn; call move_alloc(t4, fnn)
            allocate(t2(2, 2*size(ownl, 2))); t2(:, 1:size(ownl, 2)) = ownl; call move_alloc(t2, ownl)
            allocate(t1(2*size(facl))); t1(1:size(facl)) = facl; call move_alloc(t1, facl)
         end if
         fnn(:, nadd) = q2; ownl(:, nadd) = o_; facl(nadd) = fc_
      end subroutine keep_face


      ! ---------------------------------------------------------------------------------
      !> Restored stiffness: elements close to the crack (< 2 l) and far from its front (> 1.5 l).
      subroutine lock_near_crack()
         integer :: ii, b, ee, aa, f, nd, k, dx, dy, dz, kc, r
         real(dp) :: xc(3), dcr, dfr, lr, x1(3), x2(3), x3(3), fmax
         logical :: isfr(3)
         integer, allocatable :: cnt_a(:), cnt_l(:), nodn_(:)
         logical, allocatable :: fixn_(:)
         integer :: nlk_, nrs_, nh_
         type(cgrid_t) :: g
         nlk_ = 0; nrs_ = 0
         if (.not. allocated(m%pf_fix)) allocate(m%pf_fix(m%pf_n), source=.false.)
         lr = m%blocks(cb)%pf_l
         fmax = 0
         do f = 1, m%rm_ncf
            fmax = max(fmax, cf_size(m, f))
         end do
         call cgrid_build(m, g, m%blocks(cb)%rm_rr*lr + fmax)
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               if (.not. allocated(blk%pf_lk)) cycle
               do ee = 1, blk%nel
                  if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0 .or. blk%pf_lk(ee) /= 0) cycle
                  if (blk%pf_de(ee) < 1.0e-3_dp .and. .not. any(m%rm_crk(blk%conn(1:blk%nnpe, ee)) /= 0)) cycle
                  xc = 0
                  do aa = 1, blk%nnpe
                     xc = xc + m%x0(:, blk%conn(aa, ee))
                  end do
                  xc = xc/blk%nnpe
                  dcr = huge(1.0_dp); dfr = huge(1.0_dp)
                  do dz = -1, 1; do dy = -1, 1; do dx = -1, 1
                     kc = kh_get(g%h, cell_key(xc, g%cs, dx, dy, dz))
                     if (kc == 0) cycle
                     do r = g%ptr(kc), g%ptr(kc + 1) - 1
                        f = g%lst(r)
                        dcr = min(dcr, cf_dist(m, xc, f))
                        dfr = min(dfr, cf_front_dist(m, xc, f))  ! front: edges (2D: tip nodes) not split
                     end do
                  end do; end do; end do
                  ! locked: within 2l of the crack and more than 1.5l BEHIND the front (distance to the front measured
                  ! along the crack, sqrt(dfr^2 - dcr^2)); an element ahead of the tip (nearest crack point = the front,
                  ! dfr = dcr) is never locked: the process zone (cohesive stress, ongoing damage) is left intact
                  if (dcr > m%blocks(cb)%rm_rr*lr) cycle
                  if (dfr < huge(1.0_dp)) then
                     if (dfr*dfr - dcr*dcr < (1.5_dp*lr)**2) cycle
                  end if
                  ! transmitted stress kept, then d = 0 and history frozen
                  if (blk%pf_udeg) then
                     blk%stress(:, ee) = blk%pf_sd(:, ee)
                  else
                     blk%stress(:, ee) = pf_degrade(blk%stress(:, ee), pf_gb(blk, blk%pf_de(ee), ee), blk%pf_split, &
                                                    blk%pf_bk, blk%pf_gm, blk%pf_gst)
                  end if
                  if (associated(blk%gp)) then  ! C3D8 / CPE4...: the integration points take the transmitted stress
                     k = blk%gp%nel/blk%nel
                     do aa = 1, k
                        blk%gp%stress(:, k*(ee - 1) + aa) = blk%stress(:, ee)
                     end do
                  end if
                  ! 'healed' material: history reset to zero (new history taken from the restored stress), element
                  ! damage zero; it is damaged again like sound material if reloaded beyond its strength (branching,
                  ! crack from the flanks)
                  call rec_old(b, ee)  ! (unknowns from before the locking)
                  blk%pf_lk(ee) = 1; blk%pf_de(ee) = 0; blk%pf_gp(ee) = 1; blk%pf_h(ee) = 0; nlk_ = nlk_ + 1
                  if (allocated(blk%pf_dp)) blk%pf_dp(ee) = 0
                  do aa = 1, blk%nnpe  ! reference d of its nodes (former damage)
                     nd = blk%conn(aa, ee)
                     if (m%rm_dref(nd) < 0.0_dp) m%rm_dref(nd) = m%pf_d(nd)
                  end do
               end do
            end associate
         end do
         ! nodes all of whose elements are healed: d reset to zero once (not imposed afterwards; pf_fix marks the nodes
         ! already reset, their new damage is kept)
         allocate(cnt_a(m%nnode), cnt_l(m%nnode), source=0)
         do ii = 1, npb
            b = pbl(ii)
            associate (blk => m%blocks(b))
               if (.not. allocated(blk%pf_lk)) cycle
               do ee = 1, blk%nel
                  if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0) cycle
                  do aa = 1, blk%nnpe
                     nd = blk%conn(aa, ee)
                     cnt_a(nd) = cnt_a(nd) + 1
                     if (blk%pf_lk(ee) /= 0) cnt_l(nd) = cnt_l(nd) + 1
                  end do
               end do
            end associate
         end do
         if (.not. allocated(m%pf_hdof)) allocate(m%pf_hdof(m%nnode), source=0)
         if (.not. allocated(m%pf_dh)) allocate(m%pf_dh(m%nnode), source=0.0_dp)
         nh_ = 0
         do nd = 1, m%nnode
            if (cnt_l(nd) == 0 .or. m%pf_dof(nd) <= 0) cycle
            if (cnt_l(nd) /= cnt_a(nd)) then  ! healed / unhealed boundary: healed copy of d
               if (m%pf_hdof(nd) == 0) nh_ = nh_ + 1
               cycle
            end if
            if (m%pf_hdof(nd) > 0) cycle  ! (already a healed copy: it carries the field)
            if (m%pf_fix(m%pf_dof(nd))) cycle
            m%pf_fix(m%pf_dof(nd)) = .true.
            m%pf_d(nd) = 0; m%rm_dref(nd) = 0
            nrs_ = nrs_ + 1
         end do
         if (nh_ > 0) then  ! healed elements touching these nodes: unknowns changed
            do ii = 1, npb
               b = pbl(ii)
               associate (blk => m%blocks(b))
                  if (.not. allocated(blk%pf_lk)) cycle
                  do ee = 1, blk%nel
                     if (blk%pf_lk(ee) == 0 .or. blk%active(ee) == 0) cycle
                     do aa = 1, blk%nnpe
                        nd = blk%conn(aa, ee)
                        if (cnt_l(nd) > 0 .and. cnt_l(nd) /= cnt_a(nd) .and. m%pf_dof(nd) > 0 .and. &
                            m%pf_hdof(nd) == 0) then
                           call rec_old(b, ee); exit
                        end if
                     end do
                  end do
               end associate
            end do
         end if
         if (nh_ > 0) then  ! new unknowns (copies), initial healed d zero
            allocate(nodn_(m%pf_n + nh_), fixn_(m%pf_n + nh_))
            nodn_(1:m%pf_n) = m%pf_node; fixn_(1:m%pf_n) = m%pf_fix; fixn_(m%pf_n + 1:) = .true.
            k = m%pf_n
            do nd = 1, m%nnode
               if (cnt_l(nd) == 0 .or. m%pf_dof(nd) <= 0 .or. cnt_l(nd) == cnt_a(nd)) cycle
               if (m%pf_hdof(nd) > 0) cycle
               k = k + 1; m%pf_hdof(nd) = k; nodn_(k) = -nd; m%pf_dh(nd) = 0
            end do
            m%pf_n = k
            call move_alloc(nodn_, m%pf_node); call move_alloc(fixn_, m%pf_fix)
         end if
         if (rm_dbg == 1) write(*, '(a,i0,a,i0,a,i0,a,i0)') '  [rm]   healed elements ', nlk_, ', nodes reset ', &
            nrs_, ', boundary nodes ', count(cnt_l > 0 .and. cnt_l < cnt_a), ', new healed copies of d ', nh_
      end subroutine lock_near_crack

      !> Contact sides containing the reserve block: faces rebuilt, surfaces updated.
      subroutine update_contacts()
         integer :: k, i
         do k = 1, m%nside
            if (.not. any(m%sides(k)%blocks == cb)) cycle
            call rm_side_faces(m, m%sides(k))
         end do
         do i = 1, m%ncont
            if (.not. m%contacts(i)%self) cycle
            if (.not. any(m%contacts(i)%ms%blocks == cb)) cycle
            if (allocated(m%contacts(i)%n2e_ptr)) deallocate(m%contacts(i)%n2e_ptr, m%contacts(i)%n2e_b, &
                                                             m%contacts(i)%n2e_e)
         end do
         if (m%ncont > 0) then
            do k = 1, m%nside
               if (any(m%sides(k)%blocks == cb)) m%blocks(cb)%nact = -1  ! forced rebuild
            end do
            call contacts_rebuild(m, changed_only=.true.)
            m%cforce = .true.
         end if
      end subroutine update_contacts

      !> Event record (remesh.bin): new nodes (sources, weights, initial position), created or modified elements (block,
      !> original index, connectivity).
      subroutine write_event()
         integer :: k, ii, nrec, cc(8)
         integer(ip) :: sr(8)
         real(dp) :: ww(8)
         if (m%rm_unit == -1) return
         nrec = nch + nmod
         write(m%rm_unit) 2_ip, t, int(nnew, ip), int(nrec, ip), int(npar, ip)
         do k = 1, nnew
            sr = 0; ww = 0
            sr(1:nsrc(k)) = int(src(1:nsrc(k), k), ip); ww(1:nsrc(k)) = wsr(1:nsrc(k), k)
            write(m%rm_unit) int(base + k - 1, ip), int(nsrc(k), ip), sr, ww, m%x0(:, base + k - 1)
         end do
         do ii = 1, nch
            cc = 0; cc(1:m%blocks(cb)%nnpe) = m%blocks(cb)%conn(:, cslot(ii))
            write(m%rm_unit) int(cb, ip), int(m%blocks(cb)%orig(cslot(ii)), ip), int(m%blocks(cb)%nnpe, ip), int(cc, ip)
         end do
         do ii = 1, nmod
            cc = 0; cc(1:m%blocks(mdb(ii))%nnpe) = m%blocks(mdb(ii))%conn(:, mde(ii))
            write(m%rm_unit) int(mdb(ii), ip), int(m%blocks(mdb(ii))%orig(mde(ii)), ip), &
               int(m%blocks(mdb(ii))%nnpe, ip), int(cc, ip)
         end do
         do ii = 1, npar  ! replaced elements (parents)
            write(m%rm_unit) int(prb(ii), ip), int(m%blocks(prb(ii))%orig(pre(ii)), ip)
         end do
         if (allocated(m%blocks(cb)%pf_fte)) then  ! PF-CZM Weibull: strengths of the created elements
            write(m%rm_unit) 3_ip, t, int(nch, ip), 0_ip, 0_ip
            write(m%rm_unit) (m%blocks(cb)%pf_fte(cslot(ii)), ii = 1, nch)
         end if
         flush(m%rm_unit)
      end subroutine write_event
   end subroutine part_event

   !> Doubles the second dimension of an integer array.
   subroutine grow2(a)
      integer, allocatable, intent(inout) :: a(:, :)
      integer, allocatable :: t2(:, :)
      allocate(t2(size(a, 1), 2*size(a, 2)), source=0); t2(:, 1:size(a, 2)) = a
      call move_alloc(t2, a)
   end subroutine grow2

   !> Cross product a x b.
   pure function cross_(a, b) result(c)
      real(dp), intent(in) :: a(3), b(3)
      real(dp) :: c(3)
      c = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
   end function cross_

   !> Distance from a point to a triangle.
   pure real(dp) function tri_dist(p, a, b, c)
      real(dp), intent(in) :: p(3), a(3), b(3), c(3)
      real(dp) :: ab(3), ac(3), ap(3), bp(3), cp(3), d1, d2, d3, d4, d5, d6, va, vb, vc, den, v, w, q(3)
      ab = b - a; ac = c - a; ap = p - a
      d1 = dot_product(ab, ap); d2 = dot_product(ac, ap)
      if (d1 <= 0 .and. d2 <= 0) then
         q = a
      else
         bp = p - b; d3 = dot_product(ab, bp); d4 = dot_product(ac, bp)
         if (d3 >= 0 .and. d4 <= d3) then
            q = b
         else
            vc = d1*d4 - d3*d2
            if (vc <= 0 .and. d1 >= 0 .and. d3 <= 0) then
               q = a + d1/(d1 - d3)*ab
            else
               cp = p - c; d5 = dot_product(ab, cp); d6 = dot_product(ac, cp)
               if (d6 >= 0 .and. d5 <= d6) then
                  q = c
               else
                  vb = d5*d2 - d1*d6
                  if (vb <= 0 .and. d2 >= 0 .and. d6 <= 0) then
                     q = a + d2/(d2 - d6)*ac
                  else
                     va = d3*d6 - d5*d4
                     if (va <= 0 .and. (d4 - d3) >= 0 .and. (d5 - d6) >= 0) then
                        q = b + (d4 - d3)/((d4 - d3) + (d5 - d6))*(c - b)
                     else
                        den = 1.0_dp/(va + vb + vc)
                        v = vb*den; w = vc*den
                        q = a + ab*v + ac*w
                     end if
                  end if
               end if
            end if
         end if
      end if
      tri_dist = norm2(p - q)
   end function tri_dist

   !> Distance from point p to segment [a, b].
   pure real(dp) function seg_dist(p, a, b)
      real(dp), intent(in) :: p(3), a(3), b(3)
      real(dp) :: t, ab(3)
      ab = b - a
      t = dot_product(p - a, ab)/max(dot_product(ab, ab), tiny(1.0_dp))
      t = min(max(t, 0.0_dp), 1.0_dp)
      seg_dist = norm2(p - (a + t*ab))
   end function seg_dist

   !> Builds the grid of the crack-face centres (cells of size cs, hash table of the cells).
   subroutine cgrid_build(m, g, cs)
      type(model_t), intent(in) :: m
      type(cgrid_t), intent(inout) :: g
      real(dp), intent(in) :: cs
      integer :: f, k, nc
      integer, allocatable :: cid(:), cnt(:)
      g%cs = cs
      call kh_init(g%h, m%rm_ncf)
      allocate(cid(m%rm_ncf))
      nc = 0
      do f = 1, m%rm_ncf
         k = kh_get(g%h, cell_key(face_center(m, f), cs, 0, 0, 0))
         if (k == 0) then
            nc = nc + 1; k = nc
            call kh_put(g%h, cell_key(face_center(m, f), cs, 0, 0, 0), k)
         end if
         cid(f) = k
      end do
      allocate(cnt(nc + 1), source=0)
      do f = 1, m%rm_ncf
         cnt(cid(f) + 1) = cnt(cid(f) + 1) + 1
      end do
      if (allocated(g%ptr)) deallocate(g%ptr, g%lst)
      allocate(g%ptr(nc + 1)); g%ptr(1) = 1
      do k = 1, nc
         g%ptr(k + 1) = g%ptr(k) + cnt(k + 1)
      end do
      allocate(g%lst(max(m%rm_ncf, 1)))
      cnt = 0
      do f = 1, m%rm_ncf
         g%lst(g%ptr(cid(f)) + cnt(cid(f))) = f; cnt(cid(f)) = cnt(cid(f)) + 1
      end do
   end subroutine cgrid_build

   !> Centre of crack face f (initial configuration).
   function face_center(m, f) result(c)
      type(model_t), intent(in) :: m
      integer, intent(in) :: f
      real(dp) :: c(3)
      if (m%rm_cf(3, f) == 0) then
         c = 0.5_dp*(m%x0(:, m%rm_cf(1, f)) + m%x0(:, m%rm_cf(2, f)))
      else
         c = (m%x0(:, m%rm_cf(1, f)) + m%x0(:, m%rm_cf(2, f)) + m%x0(:, m%rm_cf(3, f)))/3.0_dp
      end if
   end function face_center

   !> Hash key of the grid cell containing x, shifted by (dx, dy, dz).
   pure function cell_key(x, cs, dx, dy, dz) result(k)
      real(dp), intent(in) :: x(3), cs
      integer, intent(in) :: dx, dy, dz
      integer :: k(4)
      integer, parameter :: OFF = 1048576
      k(1) = floor(x(1)/cs) + dx + OFF; k(2) = floor(x(2)/cs) + dy + OFF; k(3) = floor(x(3)/cs) + dz + OFF; k(4) = 1
   end function cell_key

   ! =====================================================================================
   ! Restart (and helper routines)
   ! =====================================================================================
   !> Candidates next to an inserted crack and far from its front (distance to the faces < he, to the front > he), in
   !> parallel; stops as soon as the front is within he (not discarded).
   subroutine near_flags(m, g, n, xcs, hes, chk, near)
      type(model_t), intent(in) :: m
      type(cgrid_t), intent(in) :: g
      integer, intent(in) :: n
      real(dp), intent(in) :: xcs(:, :), hes(:)
      logical, intent(in) :: chk(:)
      logical, intent(out) :: near(:)
      integer :: ii, dx, dy, dz, kc, r, f, aa
      real(dp) :: xc(3), he, dcr, dfr, x1(3), x2(3), x3(3)
      logical :: isfr(3), done
      !$omp parallel do schedule(dynamic, 64) default(shared) &
      !$omp private(ii, dx, dy, dz, kc, r, f, aa, xc, he, dcr, dfr, x1, x2, x3, isfr, done)
      do ii = 1, n
         near(ii) = .false.
         if (.not. chk(ii)) cycle
         xc = xcs(:, ii); he = hes(ii)
         dcr = huge(1.0_dp); dfr = huge(1.0_dp); done = .false.
         do dz = -1, 1
            do dy = -1, 1
               do dx = -1, 1
                  if (done) exit
                  kc = kh_get(g%h, cell_key(xc, g%cs, dx, dy, dz))
                  if (kc == 0) cycle
                  do r = g%ptr(kc), g%ptr(kc + 1) - 1
                     f = g%lst(r)
                     dfr = min(dfr, cf_front_dist(m, xc, f))
                     if (dfr <= he) then  ! near the front: never discarded
                        done = .true.; exit
                     end if
                     if (dcr >= he) dcr = min(dcr, cf_dist(m, xc, f))
                  end do
               end do
            end do
         end do
         near(ii) = .not. done .and. dcr < he .and. dfr > he
      end do
      !$omp end parallel do
   end subroutine near_flags

   !> Middle value of the three values w.
   pure real(dp) function w2nd(w)
      real(dp), intent(in) :: w(3)
      w2nd = w(1) + w(2) + w(3) - maxval(w) - minval(w)
   end function w2nd

   !> Doubles the size of a queue (explicit allocation: no reallocation on assignment of a private array in an OpenMP
   !> region, which some ifx versions handle badly -> memory corruption).
   subroutine grow_queue(q)
      integer, allocatable, intent(inout) :: q(:)
      integer, allocatable :: t(:)
      allocate(t(2*size(q)))
      t(1:size(q)) = q
      call move_alloc(t, q)
   end subroutine grow_queue

   !> Non-local stress of the candidates: average of the stresses of the elements whose centre lies within rad of the
   !> candidate centre, weight volume x (1 - r/rad); walk through the nodes (no crossing of crack faces: distinct
   !> nodes). Parallel region without associate names or host variables (per-thread marks).
   subroutine nonlocal_avg(m, nk, kb, ke, npb, pbl, n2p, n2b, n2e, rad, snl)
      type(model_t), intent(in) :: m
      integer, intent(in) :: nk, kb(:), ke(:), npb, pbl(:), n2p(:), n2b(:), n2e(:)
      real(dp), intent(in) :: rad
      real(dp), intent(inout) :: snl(:, :)
      integer, allocatable :: stn(:), ste(:), eoff(:), queue(:), qtmp(:)
      integer :: ii, jj, b, ee, aa, q, r, qh, qt, ne, bk, ek, nn
      real(dp) :: xc(3), xe(3), dist, wk, sw, sa(6)
      allocate(eoff(m%nblock), source=0)
      ne = 0
      do ii = 1, npb
         eoff(pbl(ii)) = ne; ne = ne + m%blocks(pbl(ii))%nel
      end do
      !$omp parallel default(shared) private(ii, jj, b, ee, aa, q, r, qh, qt, xc, xe, dist, wk, sw, sa, bk, ek, nn, &
      !$omp    stn, ste, queue, qtmp)
      allocate(stn(m%nnode), ste(max(ne, 1)), queue(4096))
      stn = 0; ste = 0
      !$omp do schedule(dynamic, 16)
      do ii = 1, nk
         bk = kb(ii); ek = ke(ii); nn = m%blocks(bk)%nnpe
         xc = 0
         do aa = 1, nn
            xc = xc + m%x0(:, m%blocks(bk)%conn(aa, ek))
         end do
         xc = xc/nn
         qt = 0
         do aa = 1, nn
            q = m%blocks(bk)%conn(aa, ek)
            if (stn(q) == ii) cycle
            stn(q) = ii; qt = qt + 1; queue(qt) = q
         end do
         ste(eoff(bk) + ek) = ii  ! the element itself: full weight
         wk = m%blocks(bk)%vol0(ek)
         sw = wk; sa = wk*m%blocks(bk)%stress(:, ek)
         qh = 1
         do while (qh <= qt)
            q = queue(qh); qh = qh + 1
            do jj = n2p(q), n2p(q + 1) - 1
               b = n2b(jj); ee = n2e(jj)
               if (ste(eoff(b) + ee) /= ii) then
                  ste(eoff(b) + ee) = ii
                  xe = 0
                  do aa = 1, m%blocks(b)%nnpe
                     xe = xe + m%x0(:, m%blocks(b)%conn(aa, ee))
                  end do
                  xe = xe/m%blocks(b)%nnpe
                  dist = norm2(xe - xc)
                  if (dist < rad) then
                     wk = m%blocks(b)%vol0(ee)*(1.0_dp - dist/rad)
                     sw = sw + wk; sa = sa + wk*m%blocks(b)%stress(:, ee)
                  end if
               end if
               do aa = 1, m%blocks(b)%nnpe
                  r = m%blocks(b)%conn(aa, ee)
                  if (stn(r) == ii) cycle
                  if (norm2(m%x0(:, r) - xc) > rad) cycle
                  stn(r) = ii; qt = qt + 1
                  if (qt > size(queue)) then  ! (explicit growth, no temporary)
                     allocate(qtmp(2*size(queue))); qtmp(1:size(queue)) = queue
                     call move_alloc(qtmp, queue)
                  end if
                  queue(qt) = r
               end do
            end do
         end do
         snl(:, ii) = sa/max(sw, tiny(1.0_dp))
      end do
      !$omp end do
      deallocate(stn, ste, queue)
      !$omp end parallel
   end subroutine nonlocal_avg

   !> Stress-based insertion: elements whose local maximum principal stress reaches 0.75 ft (Gershgorin bound, then
   !> eigenvalues), in parallel (module procedure: no associate names or host variables in the parallel region).
   subroutine stress_flags(blk, flg)
      type(block_t), intent(in) :: blk
      integer, intent(out) :: flg(:)
      integer :: ee
      real(dp) :: ft_, sv(6), gb, a3(3, 3), w(3), vv(3, 3)
      call set_dim()
      !$omp parallel do schedule(static) default(shared) private(ee, ft_, sv, gb, a3, w, vv)
      do ee = 1, blk%nel
         flg(ee) = 0
         if (blk%active(ee) == 0 .or. blk%rm_gone(ee) /= 0) cycle
         ft_ = blk%pf_ft
         if (allocated(blk%pf_fte)) ft_ = blk%pf_fte(ee)
         sv = blk%stress(:, ee)
         gb = max(sv(1) + abs(sv(4)) + abs(sv(6)), sv(2) + abs(sv(4)) + abs(sv(5)), sv(3) + abs(sv(5)) + abs(sv(6)))
         if (gb < 0.75_dp*ft_) cycle
         call prin_max(sv, w(1), vv(:, 1))
         if (w(1) >= 0.75_dp*ft_) flg(ee) = 1
      end do
      !$omp end parallel do
   end subroutine stress_flags

   !> Capacity of the cohesive crack-face arrays raised to at least n pairs.
   subroutine lip_grow(m, n)
      type(model_t), intent(inout) :: m
      integer, intent(in) :: n
      integer :: c, k
      integer, allocatable :: i2(:, :)
      real(dp), allocatable :: r1(:), r2(:, :)
      c = 0
      if (allocated(m%rm_lc)) c = size(m%rm_lc, 2)
      if (c >= n .and. c > 0) return
      k = max(n, 2*c, 256)
      allocate(i2(2, k), source=0); if (c > 0) i2(:, 1:c) = m%rm_lc; call move_alloc(i2, m%rm_lc)
      allocate(r1(k), source=0.0_dp); if (c > 0) r1(1:c) = m%rm_la; call move_alloc(r1, m%rm_la)
      allocate(r1(k), source=0.0_dp); if (c > 0) r1(1:c) = m%rm_lft; call move_alloc(r1, m%rm_lft)
      allocate(r1(k), source=0.0_dp); if (c > 0) r1(1:c) = m%rm_ldc; call move_alloc(r1, m%rm_ldc)
      allocate(r1(k), source=0.0_dp); if (c > 0) r1(1:c) = m%rm_ldm; call move_alloc(r1, m%rm_ldm)
      allocate(r1(k), source=1.0_dp); if (c > 0) r1(1:c) = m%rm_lk; call move_alloc(r1, m%rm_lk)
      allocate(r2(3, k), source=0.0_dp); if (c > 0) r2(:, 1:c) = m%rm_ln; call move_alloc(r2, m%rm_ln)
      allocate(r2(3, k), source=0.0_dp); if (c > 0) r2(:, 1:c) = m%rm_lt; call move_alloc(r2, m%rm_lt)
      allocate(r2(3, k), source=0.0_dp); if (c > 0) r2(:, 1:c) = m%rm_lo; call move_alloc(r2, m%rm_lo)
   end subroutine lip_grow

   !> Cohesive crack faces (stress-based insertion): bilinear law between each split node and its copy.
   !> Opening delta = u(copy) - u(node), normal n (reference), effective opening de = sqrt(<delta.n>+^2 + |delta_t|^2),
   !> dm = max(de) over time; traction T = ks (<delta.n>+ n + delta_t), secant stiffness ks = T*/d0 up to d0 = T*/kc
   !> (kc: stiffness stable for the explicit step), then linear softening T* (dc - dm)/(dc - d0) / dm, zero at dc = 2 Gf
   !> / T* (energy Gf per unit area); unloading towards the origin; failed when dm >= dc; normal compression is left to
   !> the contact between crack faces.
   !> Explicit-step stability: secant stiffness bounded by 0.4 m_r / (dt^2 A) (m_r reduced mass of the pair, current
   !> masses and step), a bound that is never relaxed (non-increasing stiffness: a stiffness following the step
   !> variations would pump energy into the small tetrahedra of the crack faces).
   !> Diagnostics: COBRA_NOLIP (forces disabled), COBRA_LIPK (bound, 0.4), COBRA_LIPD (viscous damping of the pair, 0 by
   !> default).
   !> f: nodal forces (subtracted from the internal forces); ework: work of the tractions.
   subroutine rm_lip_forces(m, f, ework, dt)
      type(model_t), intent(inout) :: m
      real(dp), intent(inout) :: f(:, :), ework
      real(dp), intent(in) :: dt  !< Current time step (bounded secant stiffness: stability).
      integer :: j, a, b, k
      real(dp) :: dl(3), n(3), dn, ds(3), de, dm, tr(3), fg(3), ew, d0, ks, mr, kmx, vr(3), dtl
      real(dp), save :: dampf_ = -1
      integer, save :: nolip_ = -1
      real(dp), save :: kfac_ = -1
      if (m%rm_nlc == 0) return
      if (nolip_ < 0) then
         call get_environment_variable('COBRA_NOLIP', status=k); nolip_ = merge(1, 0, k == 0)
      end if
      if (nolip_ == 1) return
      if (kfac_ < 0.0_dp) then
         block
            character(len=32) :: ev_
            integer :: st_
            call get_environment_variable('COBRA_LIPK', ev_, status=st_)
            kfac_ = 0.4_dp
            if (st_ == 0) read(ev_, *) kfac_
            call get_environment_variable('COBRA_LIPD', ev_, status=st_)
            dampf_ = 0.0_dp
            if (st_ == 0) read(ev_, *) dampf_
         end block
      end if
      ew = 0; dtl = huge(1.0_dp)
      !$omp parallel do schedule(static) default(shared) private(j, a, b, k, dl, n, dn, ds, de, dm, tr, fg, d0, ks, mr, kmx, vr) &
      !$omp reduction(+:ew) reduction(min:dtl)
      do j = 1, m%rm_nlc
         if (m%rm_ldm(j) >= m%rm_ldc(j)) cycle  ! failed
         a = m%rm_lc(1, j); b = m%rm_lc(2, j)
         dl = m%u(:, b) - m%u(:, a)
         n = m%rm_ln(:, j)
         dn = dot_product(dl, n)
         ds = dl - dn*n
         de = sqrt(max(dn, 0.0_dp)**2 + dot_product(ds, ds))
         dm = max(m%rm_ldm(j), de)
         m%rm_ldm(j) = dm
         tr = 0
         ! stability bound with the current masses and step, never relaxed (non-increasing stiffness: no energy pumping
         ! when the step or the masses change)
         mr = m%mass(a)*m%mass(b)/max(m%mass(a) + m%mass(b), tiny(1.0_dp))
         kmx = kfac_*mr/(max(dt, tiny(1.0_dp))**2*m%rm_la(j))
         m%rm_lk(j) = min(m%rm_lk(j), kmx)
         d0 = min(m%rm_lft(j)/m%rm_lk(j), 0.5_dp*m%rm_ldc(j))  ! end of the elastic branch
         if (dm <= d0) then
            ks = m%rm_lft(j)/d0
         else if (dm < m%rm_ldc(j)) then
            ks = m%rm_lft(j)*(m%rm_ldc(j) - dm)/((m%rm_ldc(j) - d0)*dm)  ! secant stiffness <= kc
         else
            ks = 0
         end if
         ks = min(ks, m%rm_lk(j))
         if (ks > 0.0_dp) dtl = min(dtl, 2.0_dp*sqrt(mr/(ks*m%rm_la(j))))  ! step of the spring (pair, reduced mass)
         tr = ks*(max(dn, 0.0_dp)*n + ds)
         ! damping of the pair (fraction of the critical damping of its spring): no unstable small-tetrahedron /
         ! cohesive-spring mode (dissipated energy counted in the cohesive work)
         if (ks > 0.0_dp .and. dampf_ > 0.0_dp .and. dn > 0.0_dp) then  ! (crack faces in contact: no damping)
            vr = m%v(:, b) - m%v(:, a)
            tr = tr + dampf_*2.0_dp*sqrt(ks*mr/m%rm_la(j))*vr
         end if
         ew = ew + 0.5_dp*m%rm_la(j)*dot_product(tr + m%rm_lt(:, j), dl - m%rm_lo(:, j))
         m%rm_lt(:, j) = tr; m%rm_lo(:, j) = dl
         fg = m%rm_la(j)*tr
         do k = 1, 3
            !$omp atomic update
            f(k, b) = f(k, b) - fg(k)
            !$omp atomic update
            f(k, a) = f(k, a) + fg(k)
         end do
      end do
      !$omp end parallel do
      ework = ework + ew
      m%dt_lip = dtl
   end subroutine rm_lip_forces

   !> Diagnostic: state of the nodes of an element (crack, cohesive pairs).
   subroutine rm_debug_elem(m, b, e)
      type(model_t), intent(in) :: m
      integer, intent(in) :: b, e
      integer :: a, nd, j
      real(dp) :: dl(3)
      do a = 1, m%blocks(b)%nnpe
         nd = m%blocks(b)%conn(a, e)
         write(*, '(a,i9,a,i2,a,i2,a,es11.3,a,3es11.3)') '    node ', nd, ' crk ', m%rm_crk(nd), ' twin ', m%rm_twin(nd), &
            ' mass ', m%mass(nd), ' u ', m%u(:, nd)
         do j = 1, m%rm_nlc
            if (m%rm_lc(1, j) /= nd .and. m%rm_lc(2, j) /= nd) cycle
            dl = m%u(:, m%rm_lc(2, j)) - m%u(:, m%rm_lc(1, j))
            write(*, '(a,2i9,a,es10.3,a,es10.3,a,es10.3,a,es10.3,a,es10.3,a,3f6.2,a,3es10.2)') '      pair ', m%rm_lc(:, j), &
               ' A ', m%rm_la(j), ' T* ', m%rm_lft(j), ' dc ', m%rm_ldc(j), ' dm ', m%rm_ldm(j), ' k ', m%rm_lk(j), &
               ' n ', m%rm_ln(:, j), ' delta ', dl
         end do
      end do
   end subroutine rm_debug_elem

   !> Writes the remeshing state to restart unit u.
   subroutine rm_restart_write(m, u)
      type(model_t), intent(in) :: m
      integer, intent(in) :: u
      integer :: ib, i
      if (.not. m%rm_on) return
      write(u) int(m%nbc, ip), int(m%rm_ncf, ip)
      write(u) m%x0
      if (m%nbc > 0) write(u) m%bc_node, m%bc_dof, m%bc_val, m%bc_v0, m%bc_amp
      write(u) m%rm_twin, m%rm_crk, m%rm_cmask, m%rm_dref
      write(u) merge(1_ip, 0_ip, m%rm_hph), m%rm_phi, m%rm_nrm
      if (m%rm_ncf > 0) write(u) m%rm_cf(:, 1:m%rm_ncf)
      write(u) int(m%pf_n, ip), merge(1_ip, 0_ip, allocated(m%pf_hdof))  ! healed copies of d
      if (allocated(m%pf_hdof)) write(u) m%pf_hdof, m%pf_dh, m%pf_node
      write(u) merge(1_ip, 0_ip, allocated(m%pf_fix))
      if (allocated(m%pf_fix)) write(u) merge(1_ip, 0_ip, m%pf_fix)
      do ib = 1, m%nblock
         associate (b => m%blocks(ib))
            if (b%split) write(u) b%sp_gp, int(b%sp_next, ip), int(b%sp_nsplit, ip), merge(1_ip, 0_ip, b%sp_pend)
            if (b%rm_to == 0) cycle
            write(u) b%rm_gone, b%rm_dl
            if (b%rm_child) write(u) b%rm_cc, b%rm_sig
            write(u) merge(1_ip, 0_ip, allocated(b%pf_lk))
            if (allocated(b%pf_lk)) write(u) b%pf_lk
            if (b%rm_child) then
               write(u) int(b%rm_nnext, ip), int(b%rm_nev, ip), int(b%rm_ncut, ip), int(b%rm_nsplit, ip), &
                        merge(1_ip, 0_ip, b%rm_full), b%rm_madd
               write(u) b%rm_fill, b%rm_ms
            end if
         end associate
      end do
      write(u) int(m%npl, ip)
      do i = 1, m%npl
         write(u) int(m%ploads(i)%nf, ip)
         if (m%ploads(i)%nf > 0) write(u) m%ploads(i)%fn, m%ploads(i)%own, m%ploads(i)%fac
      end do
      if (m%sp_on) then  ! node splitting: reduced-step phase and watched nodes
         write(u) int(m%sp_ph, ip), int(m%sp_nw, ip), m%sp_vmax
         if (m%sp_nw > 0) write(u) int(m%sp_w(1:m%sp_nw), ip), m%sp_vw(:, 1:m%sp_nw)
      end if
      write(u) int(m%rm_nlc, ip), int(m%rm_nlred, ip)  ! cohesive crack faces
      if (m%rm_nlc > 0) write(u) m%rm_lc(:, 1:m%rm_nlc), m%rm_la(1:m%rm_nlc), m%rm_lft(1:m%rm_nlc), &
         m%rm_ldc(1:m%rm_nlc), m%rm_ldm(1:m%rm_nlc), m%rm_ln(:, 1:m%rm_nlc), m%rm_lt(:, 1:m%rm_nlc), &
         m%rm_lo(:, 1:m%rm_nlc), m%rm_lk(1:m%rm_nlc)
      write(u) m%dt_lip  ! critical step of the lip springs (combined with the element step at the next step)
   end subroutine rm_restart_write

   !> Reads the remeshing state from restart unit u and rebuilds the derived structures.
   subroutine rm_restart_read(m, u)
      type(model_t), intent(inout), target :: m
      integer, intent(in) :: u
      integer(ip) :: nbc, ncf, flag, k4(5), npl, nf
      integer(ip), allocatable :: ifx(:)
      integer :: ib, i, k
      if (.not. m%rm_on) return
      read(u) nbc, ncf
      read(u) m%x0
      if (allocated(m%bc_node)) deallocate(m%bc_node, m%bc_dof, m%bc_val)
      if (allocated(m%bc_v0)) deallocate(m%bc_v0, m%bc_amp)
      allocate(m%bc_node(nbc), m%bc_dof(nbc), m%bc_val(nbc), m%bc_v0(nbc), m%bc_amp(nbc))
      m%nbc = nbc
      if (nbc > 0) read(u) m%bc_node, m%bc_dof, m%bc_val, m%bc_v0, m%bc_amp
      read(u) m%rm_twin, m%rm_crk, m%rm_cmask, m%rm_dref
      allocate(ifx(m%nnode)); read(u) ifx, m%rm_phi, m%rm_nrm; m%rm_hph = ifx == 1; deallocate(ifx)
      m%rm_ncf = ncf
      if (size(m%rm_cf, 2) < ncf) then
         deallocate(m%rm_cf); allocate(m%rm_cf(3, ncf + 1024), source=0)
      end if
      if (ncf > 0) read(u) m%rm_cf(:, 1:ncf)
      read(u) k4(1:2)
      if (k4(2) == 1) then
         m%pf_n = int(k4(1))
         if (.not. allocated(m%pf_hdof)) allocate(m%pf_hdof(m%nnode), m%pf_dh(m%nnode))
         if (allocated(m%pf_node)) deallocate(m%pf_node)
         allocate(m%pf_node(m%pf_n))
         read(u) m%pf_hdof, m%pf_dh, m%pf_node
         if (allocated(m%pf_fix)) deallocate(m%pf_fix)
      end if
      read(u) flag
      if (flag == 1) then
         if (.not. allocated(m%pf_fix)) allocate(m%pf_fix(m%pf_n))
         allocate(ifx(m%pf_n)); read(u) ifx; m%pf_fix = ifx == 1
      end if
      do ib = 1, m%nblock
         associate (b => m%blocks(ib))
            if (b%split) then
               read(u) b%sp_gp, k4(1:3)
               b%sp_next = k4(1); b%sp_nsplit = k4(2); b%sp_pend = k4(3) == 1
            end if
            if (b%rm_to == 0) cycle
            read(u) b%rm_gone, b%rm_dl
            if (b%rm_child) read(u) b%rm_cc, b%rm_sig
            read(u) flag
            if (flag == 1) then
               if (.not. allocated(b%pf_lk)) allocate(b%pf_lk(b%nel))
               read(u) b%pf_lk
            end if
            if (b%rm_child) then
               read(u) k4, b%rm_madd
               b%rm_nnext = k4(1); b%rm_nev = k4(2); b%rm_ncut = k4(3); b%rm_nsplit = k4(4); b%rm_full = k4(5) == 1
               read(u) b%rm_fill, b%rm_ms
            end if
         end associate
      end do
      read(u) npl
      do i = 1, int(npl)
         read(u) nf
         if (allocated(m%ploads(i)%fn)) deallocate(m%ploads(i)%fn, m%ploads(i)%own)
         if (allocated(m%ploads(i)%fac)) deallocate(m%ploads(i)%fac)
         allocate(m%ploads(i)%fn(4, nf), m%ploads(i)%own(2, nf), m%ploads(i)%fac(nf))
         m%ploads(i)%nf = nf
         if (nf > 0) read(u) m%ploads(i)%fn, m%ploads(i)%own, m%ploads(i)%fac
      end do
      if (m%sp_on) then
         block
            integer(ip) :: ph_, nw_
            integer(ip), allocatable :: w_(:)
            read(u) ph_, nw_, m%sp_vmax
            m%sp_ph = int(ph_); m%sp_nw = int(nw_)
            if (allocated(m%sp_w)) deallocate(m%sp_w, m%sp_vw)
            allocate(m%sp_w(max(256, m%sp_nw)), m%sp_vw(3, max(256, m%sp_nw)))
            if (m%sp_nw > 0) then
               allocate(w_(m%sp_nw))
               read(u) w_, m%sp_vw(:, 1:m%sp_nw)
               m%sp_w(1:m%sp_nw) = int(w_)
            end if
         end block
      end if
      read(u) nf, flag  ! cohesive crack faces
      m%rm_nlred = int(flag)
      m%rm_nlc = 0
      call lip_grow(m, int(nf))
      m%rm_nlc = int(nf)
      if (nf > 0) read(u) m%rm_lc(:, 1:m%rm_nlc), m%rm_la(1:m%rm_nlc), m%rm_lft(1:m%rm_nlc), &
         m%rm_ldc(1:m%rm_nlc), m%rm_ldm(1:m%rm_nlc), m%rm_ln(:, 1:m%rm_nlc), m%rm_lt(:, 1:m%rm_nlc), &
         m%rm_lo(:, 1:m%rm_nlc), m%rm_lk(1:m%rm_nlc)
      read(u) m%dt_lip
      ! derived structures: phase-field Laplacian, contact faces
      if (allocated(m%bcfix)) then
         m%bcfix = .false.
         do i = 1, m%nbc
            m%bcfix(m%bc_dof(i), m%bc_node(i)) = .true.
         end do
      end if
      if (m%pf_nb > 0 .and. .not. m%pf_skip) call pf_assemble(m)
      do k = 1, m%nside
         do i = 1, m%sides(k)%nblk
            if (m%blocks(m%sides(k)%blocks(i))%rm_child) then
               call rm_side_faces(m, m%sides(k)); exit
            end if
         end do
      end do
      do i = 1, m%ncont
         if (allocated(m%contacts(i)%n2e_ptr)) deallocate(m%contacts(i)%n2e_ptr, m%contacts(i)%n2e_b, &
                                                          m%contacts(i)%n2e_e)
      end do
   end subroutine rm_restart_read

end module cobra_remesh

!> Volumetric contact: construction of the surfaces from the active elements and "node inside the master volume"
!> detection.
!>
!> For each pair, the faces of all the elements of each part are known (with their at most two owning elements). The
!> current outer surface is the set of faces with exactly one active owner: when an element is eroded, its inner faces
!> become outer faces and take part in the contact (just as their nodes become slaves).
!>
!> Detection at each step: a slave node is in contact if it is INSIDE an active element of the master part (hexahedron
!> split into 6 tetrahedra), whatever the depth. It is then associated with the nearest outer master face (search by
!> grid rings), restoring direction = from the node to the nearest point.
!>
!> Self-contact (master = slave = one part, useful after failure / erosion): the elements around the node (sharing a
!> node with an active element containing it) and the faces containing the node are ignored. The lips of a crack opened
!> by erosion being no longer connected by an active element, they can come into contact.
module cobra_interaction
   use cobra_kinds
   use cobra_model
   use cobra_contact
   !$ use omp_lib
   implicit none
   private
   public :: contacts_rebuild, contact_detect, contacts_adjust_initial, contact_needed, contact_search_update, pair_needs_full

   integer, save :: dbg_left = -1  !< COBRA_CONTACT_DEBUG=n: n first detection calls described
   real(dp), save :: dbg_cfac = -1, dbg_ccap = 0.1_dp  !< adaptive margin (trials: COBRA_CFAC, COBRA_CCAP)

   !> Split of the hexahedron into 6 tetrahedra around the diagonal 1-7
   integer, parameter :: HEX_TETS(4, 6) = reshape([1,2,3,7, 1,3,4,7, 1,4,8,7, 1,8,5,7, 1,5,6,7, 1,6,2,7], [4, 6])

contains

   !> Is the element (block b, original index eorig) active (1) or eroded / not yet created (0)?
   pure integer function elem_active(m, b, eorig)
      type(model_t), intent(in) :: m
      integer(ip), intent(in) :: b, eorig
      if (b <= 0) then
         elem_active = 0
      else
         elem_active = m%blocks(b)%active(m%blocks(b)%pos(eorig))
      end if
   end function elem_active

   !> Current outer surface of a side (triangles oriented outwards), surface nodes (excluding the Tie slave nodes) and
   !> list of the active elements.
   subroutine side_rebuild(m, sd)
      type(model_t), intent(in) :: m
      type(side_t), intent(inout) :: sd
      integer :: f, a1, a2, nt, k, ib, b, e, ne, j, lo, hi
      integer(ip) :: q(4)
      logical, allocatable :: mark(:)
      integer, allocatable :: cnt(:)

      if (allocated(sd%tri)) deallocate(sd%tri)
      if (allocated(sd%snodes)) deallocate(sd%snodes)
      if (allocated(sd%eb)) deallocate(sd%eb, sd%ee)
      if (allocated(sd%loc)) deallocate(sd%loc)
      if (allocated(sd%n2t_ptr)) deallocate(sd%n2t_ptr, sd%n2t)
      lo = sd%nlo; hi = max(sd%nhi, sd%nlo)
      allocate(sd%tri(3, 2*sd%nf))
      allocate(mark(lo:hi), source=.false.)  ! range of the nodes of the part only
      nt = 0
      do f = 1, sd%nf
         a1 = elem_active(m, sd%own(1, f), sd%own(2, f))
         a2 = elem_active(m, sd%own(3, f), sd%own(4, f))
         if (a1 + a2 /= 1) cycle
         q = sd%fn(:, f)
         if (q(3) == 0) then  ! 2D edge: degenerate triangle (a, b, b); seen from the second owner: (b, a, a)
            if (a1 == 0) q(1:2) = [q(2), q(1)]
            q(3) = q(2)
         else if (a1 == 0) then  ! face seen from the second owner: orientation reversed
            if (q(4) == 0) then
               q(1:3) = [q(1), q(3), q(2)]
            else
               q = [q(1), q(4), q(3), q(2)]
            end if
         end if
         nt = nt + 1; sd%tri(:, nt) = q(1:3)
         if (q(4) /= 0) then
            nt = nt + 1; sd%tri(:, nt) = [q(1), q(3), q(4)]
         end if
         do k = 1, 4
            if (q(k) > 0) mark(q(k)) = .true.
         end do
      end do
      sd%ntri = nt
      do k = 1, size(sd%blocks)  ! SPH particles: slave nodes (without facet)
         b = sd%blocks(k)
         if (m%blocks(b)%etype /= ETYPE_SPH) cycle
         do e = 1, m%blocks(b)%nel
            if (m%blocks(b)%active(e) /= 1) cycle  ! particles in reserve: not created yet
            j = m%blocks(b)%conn(1, e)
            if (j >= lo .and. j <= hi) mark(j) = .true.
         end do
      end do
      if (allocated(m%tie_slave)) then
         do f = lo, hi
            if (m%tie_slave(f) == 1) mark(f) = .false.
         end do
      end if
      sd%nsn = count(mark)
      allocate(sd%snodes(sd%nsn), sd%loc(lo:hi))
      sd%loc = 0
      k = 0
      do f = lo, hi
         if (mark(f)) then
            k = k + 1; sd%snodes(k) = f; sd%loc(f) = k
         end if
      end do
      ! triangles around each surface node (normals of the slave nodes)
      allocate(cnt(sd%nsn + 1), source=0)
      do f = 1, nt
         do k = 1, 3
            j = sd%loc(sd%tri(k, f))
            if (j > 0) cnt(j) = cnt(j) + 1
         end do
      end do
      allocate(sd%n2t_ptr(sd%nsn + 1))
      sd%n2t_ptr(1) = 1
      do j = 1, sd%nsn
         sd%n2t_ptr(j + 1) = sd%n2t_ptr(j) + cnt(j)
      end do
      allocate(sd%n2t(max(sd%n2t_ptr(sd%nsn + 1) - 1, 1)))
      cnt = 0
      do f = 1, nt
         do k = 1, 3
            j = sd%loc(sd%tri(k, f))
            if (j > 0) then
               sd%n2t(sd%n2t_ptr(j) + cnt(j)) = f; cnt(j) = cnt(j) + 1
            end if
         end do
      end do
      ne = 0
      do ib = 1, sd%nblk
         ne = ne + count(m%blocks(sd%blocks(ib))%active == 1)
      end do
      sd%nel = ne
      allocate(sd%eb(ne), sd%ee(ne))
      k = 0
      do ib = 1, sd%nblk
         b = sd%blocks(ib)
         do e = 1, m%blocks(b)%nel
            if (m%blocks(b)%active(e) == 1) then
               k = k + 1; sd%eb(k) = b; sd%ee(k) = e
            end if
         end do
      end do
      mark = .false.  ! nodes of the active elements
      do k = 1, ne
         do j = 1, m%blocks(sd%eb(k))%nnpe
            f = m%blocks(sd%eb(k))%conn(j, sd%ee(k))
            if (f >= lo .and. f <= hi) mark(f) = .true.
         end do
      end do
      if (allocated(sd%anodes)) deallocate(sd%anodes)
      allocate(sd%anodes(count(mark)))
      k = 0
      do f = lo, hi
         if (mark(f)) then
            k = k + 1; sd%anodes(k) = f
         end if
      end do
      sd%stamp = -huge(1)  ! geometry to recompute
   end subroutine side_rebuild

   !> Contact surfaces: rebuild of the sides (once per shared side). changed_only: only the sides one of whose blocks
   !> lost elements (erosion) since the last call.
   subroutine contacts_rebuild(m, changed_only)
      type(model_t), intent(inout) :: m
      logical, intent(in), optional :: changed_only
      logical, allocatable :: bchg(:)
      logical :: only
      integer :: i, ib, na
      only = .false.
      if (present(changed_only)) only = changed_only
      allocate(bchg(m%nblock))
      do ib = 1, m%nblock
         na = count(m%blocks(ib)%active == 1)
         bchg(ib) = na /= m%blocks(ib)%nact
         m%blocks(ib)%nact = na
      end do
      do i = 1, m%nside
         m%sides(i)%changed = .false.
         if (only) then
            if (.not. any(bchg(m%sides(i)%blocks))) cycle
         end if
         call side_rebuild(m, m%sides(i))
         m%sides(i)%changed = .true.
         m%sides(i)%gfull = -1; m%sides(i)%stamp = -huge(1); m%sides(i)%nstamp = -huge(1)
         m%sides(i)%refresh = .true.  ! only the pairs of this side redo a full search
      end do
      do i = 1, m%ncont
         if (m%contacts(i)%ss%changed .or. .not. allocated(m%contacts(i)%cf)) &
            call contact_alloc_slaves(m%contacts(i))
         if (m%contacts(i)%self .and. .not. allocated(m%contacts(i)%n2e_ptr)) &
            call build_node_elements(m, m%contacts(i))
      end do
   end subroutine contacts_rebuild

   !> Self-contact: elements of the part containing each node (CSR lists), to exclude the neighbourhood of a node.
   subroutine build_node_elements(m, c)
      type(model_t), intent(in) :: m
      type(contact_t), intent(inout) :: c
      integer, allocatable :: cnt(:)
      integer :: ib, b, e, a, nd, k
      allocate(cnt(m%nnode), source=0)
      do ib = 1, c%ms%nblk
         b = c%ms%blocks(ib)
         do e = 1, m%blocks(b)%nel
            do a = 1, m%blocks(b)%nnpe
               nd = m%blocks(b)%conn(a, e); cnt(nd) = cnt(nd) + 1
            end do
         end do
      end do
      allocate(c%n2e_ptr(m%nnode + 1))
      c%n2e_ptr(1) = 1
      do nd = 1, m%nnode
         c%n2e_ptr(nd + 1) = c%n2e_ptr(nd) + cnt(nd)
      end do
      allocate(c%n2e_b(c%n2e_ptr(m%nnode + 1) - 1), c%n2e_e(c%n2e_ptr(m%nnode + 1) - 1))
      cnt = 0
      do ib = 1, c%ms%nblk
         b = c%ms%blocks(ib)
         do e = 1, m%blocks(b)%nel
            do a = 1, m%blocks(b)%nnpe
               nd = m%blocks(b)%conn(a, e)
               k = c%n2e_ptr(nd) + cnt(nd)
               c%n2e_b(k) = b; c%n2e_e(k) = e
               cnt(nd) = cnt(nd) + 1
            end do
         end do
      end do
   end subroutine build_node_elements

   !> Self-contact: true if the element (b, e) shares a node with an ACTIVE element containing s.
   pure logical function near_node(m, c, s, b, e)
      type(model_t), intent(in) :: m
      type(contact_t), intent(in) :: c
      integer, intent(in) :: s, b, e
      integer :: j, a, bb, ee, q, nd
      ! scalar loops (no temporary array: costly in parallel with /heap-arrays)
      near_node = .false.
      do j = c%n2e_ptr(s), c%n2e_ptr(s + 1) - 1
         bb = c%n2e_b(j); ee = c%n2e_e(j)
         if (m%blocks(bb)%active(ee) == 0) cycle  ! eroded elements: open crack
         do a = 1, m%blocks(b)%nnpe
            nd = m%blocks(b)%conn(a, e)
            do q = 1, m%blocks(bb)%nnpe
               if (m%blocks(bb)%conn(q, ee) == nd) then
                  near_node = .true.; return
               end if
            end do
         end do
      end do
   end function near_node

   !> Is the node s one of the nodes of the element (b, e)?
   pure logical function elem_has_node(m, b, e, s)
      type(model_t), intent(in) :: m
      integer, intent(in) :: b, e, s
      integer :: a
      elem_has_node = .false.
      do a = 1, m%blocks(b)%nnpe
         if (m%blocks(b)%conn(a, e) == s) then
            elem_has_node = .true.; return
         end if
      end do
   end function elem_has_node

   !> Is the point p inside the element (b, e) (hexahedron as 6 tetrahedra, tetrahedron) for the coordinates x?
   pure logical function point_in_element(m, b, e, p, x)
      type(model_t), intent(in) :: m
      integer, intent(in) :: b, e
      real(dp), intent(in) :: p(3), x(3, *)
      integer :: t, n1, n2, n3, n4
      if (etype_is_2d(m%blocks(b)%etype)) then  ! 2D: triangle, quadrilateral as two triangles
         n1 = m%blocks(b)%conn(1, e); n2 = m%blocks(b)%conn(2, e); n3 = m%blocks(b)%conn(3, e)
         point_in_element = point_in_tri2(p, x(:, n1), x(:, n2), x(:, n3))
         if (.not. point_in_element .and. m%blocks(b)%nnpe == 4) then
            n4 = m%blocks(b)%conn(4, e)
            point_in_element = point_in_tri2(p, x(:, n1), x(:, n3), x(:, n4))
         end if
      else if (m%blocks(b)%nnpe < 4) then  ! SPH particle: no master volume
         point_in_element = .false.
      else if (m%blocks(b)%nnpe == 4) then
         n1 = m%blocks(b)%conn(1, e); n2 = m%blocks(b)%conn(2, e)
         n3 = m%blocks(b)%conn(3, e); n4 = m%blocks(b)%conn(4, e)
         point_in_element = point_in_tet(p, x(:, n1), x(:, n2), x(:, n3), x(:, n4))
      else
         point_in_element = .false.
         do t = 1, 6
            n1 = m%blocks(b)%conn(HEX_TETS(1, t), e); n2 = m%blocks(b)%conn(HEX_TETS(2, t), e)
            n3 = m%blocks(b)%conn(HEX_TETS(3, t), e); n4 = m%blocks(b)%conn(HEX_TETS(4, t), e)
            if (point_in_tet(p, x(:, n1), x(:, n2), x(:, n3), x(:, n4))) then
               point_in_element = .true.; return
            end if
         end do
      end if
   end function point_in_element

   !> Regular grid (CSR) on bounding boxes bmin/bmax (3, n).
   subroutine build_grid(bmin, bmax, n, gmin, cs, nc, cstart, clist)
      integer,  intent(in)  :: n
      real(dp), intent(in)  :: bmin(3, n), bmax(3, n)
      real(dp), intent(out) :: gmin(3), cs
      integer,  intent(out) :: nc(3)
      integer, allocatable, intent(out) :: cstart(:), clist(:)
      integer, allocatable :: cnt(:)
      real(dp) :: gmax(3), ext
      integer :: i, ib(3), ie(3), ix, iy, iz, cell, ncell, it
      integer(i8) :: ncell8
      gmin = minval(bmin, dim=2); gmax = maxval(bmax, dim=2)
      ext = 0
      do i = 1, n
         ext = ext + maxval(bmax(:, i) - bmin(:, i))
      end do
      cs = max(ext/max(n, 1), 1.0e-12_dp)
      do it = 1, 60
         nc = max(1, int((gmax - gmin)/cs) + 1)
         ncell8 = int(nc(1), i8)*nc(2)*nc(3)
         if (ncell8 <= 8_i8*n + 1000_i8) exit
         cs = cs*1.5_dp
      end do
      ncell = nc(1)*nc(2)*nc(3)
      allocate(cnt(ncell), source=0)
      allocate(cstart(ncell + 1))
      do i = 1, n
         ib = min(nc - 1, max(0, int((bmin(:, i) - gmin)/cs)))
         ie = min(nc - 1, max(0, int((bmax(:, i) - gmin)/cs)))
         do iz = ib(3), ie(3); do iy = ib(2), ie(2); do ix = ib(1), ie(1)
            cell = 1 + ix + nc(1)*(iy + nc(2)*iz)
            cnt(cell) = cnt(cell) + 1
         end do; end do; end do
      end do
      cstart(1) = 1
      do i = 1, ncell
         cstart(i + 1) = cstart(i) + cnt(i)
      end do
      allocate(clist(max(cstart(ncell + 1) - 1, 1)))
      cnt = 0
      do i = 1, n
         ib = min(nc - 1, max(0, int((bmin(:, i) - gmin)/cs)))
         ie = min(nc - 1, max(0, int((bmax(:, i) - gmin)/cs)))
         do iz = ib(3), ie(3); do iy = ib(2), ie(2); do ix = ib(1), ie(1)
            cell = 1 + ix + nc(1)*(iy + nc(2)*iz)
            clist(cstart(cell) + cnt(cell)) = i
            cnt(cell) = cnt(cell) + 1
         end do; end do; end do
      end do
   end subroutine build_grid

   !> Current geometry of a side (boxes of the active elements and of the triangles, normals of the triangles, box of
   !> the surface): computed once per configuration (stamp), shared by all the pairs whose master is this side.
   subroutine side_geometry(m, sd, x, stamp)
      type(model_t), intent(in) :: m
      type(side_t), intent(inout) :: sd
      real(dp), intent(in) :: x(3, *)
      integer, intent(in) :: stamp
      real(dp) :: a(3), b(3), nrm(3), b1, b2, b3, c1, c2, c3
      integer :: k, j, t, ib, ie, nd
      if (sd%stamp == stamp) return
      sd%stamp = stamp
      if (allocated(sd%emin)) then
         if (size(sd%emin, 2) /= sd%nel) deallocate(sd%emin, sd%emax)
      end if
      if (.not. allocated(sd%emin)) allocate(sd%emin(3, sd%nel), sd%emax(3, sd%nel))
      if (allocated(sd%tmin)) then
         if (size(sd%tmin, 2) /= sd%ntri) deallocate(sd%tmin, sd%tmax, sd%tn)
      end if
      if (.not. allocated(sd%tmin)) allocate(sd%tmin(3, sd%ntri), sd%tmax(3, sd%ntri), sd%tn(3, sd%ntri))
      if (allocated(sd%estamp)) then
         if (size(sd%estamp) /= sd%nel .or. size(sd%tstamp) /= sd%ntri) deallocate(sd%estamp, sd%tstamp)
      end if
      if (.not. allocated(sd%estamp)) allocate(sd%estamp(sd%nel), sd%tstamp(sd%ntri), source=-huge(1))
      ! (no ASSOCIATE inside the parallel loop: badly handled by some compilers, ifx)
      !$omp parallel do schedule(static) private(k, j, a, b, ib, ie, nd)
      do k = 1, sd%nel
         ib = sd%eb(k); ie = sd%ee(k)
         a = huge(1.0_dp); b = -huge(1.0_dp)
         do j = 1, m%blocks(ib)%nnpe
            nd = m%blocks(ib)%conn(j, ie)
            a = min(a, x(:, nd)); b = max(b, x(:, nd))
         end do
         sd%emin(:, k) = a; sd%emax(:, k) = b
      end do
      !$omp end parallel do
      b1 = huge(1.0_dp); b2 = b1; b3 = b1; c1 = -b1; c2 = -b1; c3 = -b1
      !$omp parallel do schedule(static) private(t, nrm) reduction(min:b1, b2, b3) reduction(max:c1, c2, c3)
      do t = 1, sd%ntri
         sd%tmin(:, t) = min(x(:, sd%tri(1, t)), x(:, sd%tri(2, t)), x(:, sd%tri(3, t)))
         sd%tmax(:, t) = max(x(:, sd%tri(1, t)), x(:, sd%tri(2, t)), x(:, sd%tri(3, t)))
         nrm = facet_normal(x(:, sd%tri(1, t)), x(:, sd%tri(2, t)), x(:, sd%tri(3, t)), sd%tri(3, t) == sd%tri(2, t))
         sd%tn(:, t) = nrm/max(sqrt(dot3(nrm, nrm)), tiny(1.0_dp))
         b1 = min(b1, sd%tmin(1, t)); b2 = min(b2, sd%tmin(2, t)); b3 = min(b3, sd%tmin(3, t))
         c1 = max(c1, sd%tmax(1, t)); c2 = max(c2, sd%tmax(2, t)); c3 = max(c3, sd%tmax(3, t))
      end do
      !$omp end parallel do
      sd%bmin = [b1, b2, b3]; sd%bmax = [c1, c2, c3]
      b1 = 0; b2 = 0
      !$omp parallel do schedule(static) reduction(max:b1) reduction(+:b2)
      do k = 1, sd%nel
         b1 = max(b1, maxval(sd%emax(:, k) - sd%emin(:, k)))
         if (model_dim > 0) then  ! 2D: in-plane dimensions only (z extent zero)
            b2 = b2 + minval(sd%emax(1:2, k) - sd%emin(1:2, k))
         else
            b2 = b2 + minval(sd%emax(:, k) - sd%emin(:, k))
         end if
      end do
      !$omp end parallel do
      sd%hmax = b1; sd%hmean = b2/max(sd%nel, 1)
   end subroutine side_geometry

   !> Grids of the elements and triangles of a master side, enlarged boxes: built from the current geometry and reused
   !> over several epochs as long as the possible displacement of the nodes since the construction (gdrift + dallow)
   !> plus the requested margin (need) stays covered by the enlargement gdel. Enlargement = need + 2 dallow + reserve (4
   !> dallow, at least h/4).
   subroutine side_grids(m, sd, x, stamp, need)
      type(model_t), intent(in) :: m
      type(side_t), intent(inout) :: sd
      real(dp), intent(in) :: x(3, *)
      integer, intent(in) :: stamp
      real(dp), intent(in) :: need
      real(dp) :: dg
      if (sd%gfull >= 0 .and. allocated(sd%ecstart)) then
         if (need + sd%gdrift + sd%dallow + norm3(sd%tbase + sd%tc - sd%gt0) <= sd%gdel) return
      end if
      call side_geometry(m, sd, x, stamp)
      dg = need + 2.0_dp*sd%dallow + max(4.0_dp*sd%dallow, 0.25_dp*sd%hmax)
      sd%gfull = 1; sd%gdel = dg; sd%gdrift = sd%dallow; sd%ngrid = sd%ngrid + 1
      sd%gt0 = sd%tbase + sd%tc
      if (allocated(sd%ecstart)) deallocate(sd%ecstart, sd%eclist)
      if (allocated(sd%tcstart)) deallocate(sd%tcstart, sd%tclist)
      call build_grid(sd%emin - dg, sd%emax + dg, sd%nel, sd%egmin, sd%ecs, sd%enc, sd%ecstart, sd%eclist)
      call build_grid(sd%tmin - dg, sd%tmax + dg, sd%ntri, sd%tgmin, sd%tcs, sd%tnc, sd%tcstart, sd%tclist)
   end subroutine side_grids

   !> Displacement tracking per part: a part one of whose nodes moved by more than its allowed displacement (dallow)
   !> since its reference changes epoch (new reference, grids to rebuild); the pairs concerned then redo a full search,
   !> the others stay incremental. The margin of a pair is 2.25 x (master dallow + slave dallow): the relative
   !> displacement since its search stays below the margin. dallow is adjusted at each epoch from the observed velocity
   !> of the part (~25 steps between two epochs), between 0.225 x the base margin and half the mean size of its
   !> elements.
   subroutine contact_search_update(m, x)
      type(model_t), intent(inout) :: m
      real(dp), intent(in) :: x(3, *)
      real(dp) :: d1, d2, d3, h, dmin_, dcap, rate, rr, b1, b2, b3, c1, c2, c3
      integer :: i, j, k, nst
      logical :: force, first
      if (m%cdelta <= 0.0_dp) then  ! base margin: 0.4 x the smallest mean dimension of the parts
         h = huge(1.0_dp)
         do k = 1, m%nside
            if (m%sides(k)%nel == 0) cycle
            call side_geometry(m, m%sides(k), x, m%xstamp)
            if (m%sides(k)%hmean > 0) h = min(h, m%sides(k)%hmean)
         end do
         if (h < huge(1.0_dp)) m%cdelta = 0.4_dp*h
      end if
      m%nsupd = m%nsupd + 1
      if (dbg_cfac < 0) then
         block
            character(len=32) :: ev
            integer :: st
            dbg_cfac = 4; dbg_ccap = 0.1_dp
            call get_environment_variable('COBRA_CFAC', ev, status=st); if (st == 0) read(ev, *) dbg_cfac
            call get_environment_variable('COBRA_CCAP', ev, status=st); if (st == 0) read(ev, *) dbg_ccap
         end block
      end if
      dmin_ = 0.225_dp*m%cdelta
      do k = 1, m%nside
         associate (sd => m%sides(k))
            if (sd%nhi < sd%nlo .or. .not. allocated(sd%anodes)) cycle
            if (sd%dallow <= 0) sd%dallow = dmin_
            first = .not. allocated(sd%xref)
            force = m%cforce .or. sd%refresh .or. first
            if (first) allocate(sd%xref(3, sd%nlo:sd%nhi), source=0.0_dp)
            ! displacements since the reference: rigid translation (middle of the box of the displacements) + deviation
            ! r <= half-diagonal of this box
            b1 = huge(1.0_dp); b2 = b1; b3 = b1; c1 = -b1; c2 = -b1; c3 = -b1
            if (.not. first) then
               !$omp parallel do schedule(static) private(i, d1, d2, d3) reduction(min:b1, b2, b3) &
               !$omp reduction(max:c1, c2, c3)
               do j = 1, size(sd%anodes)
                  i = sd%anodes(j)
                  d1 = x(1, i) - sd%xref(1, i); d2 = x(2, i) - sd%xref(2, i); d3 = x(3, i) - sd%xref(3, i)
                  b1 = min(b1, d1); b2 = min(b2, d2); b3 = min(b3, d3)
                  c1 = max(c1, d1); c2 = max(c2, d2); c3 = max(c3, d3)
               end do
               !$omp end parallel do
            end if
            if (size(sd%anodes) == 0 .or. first) then
               b1 = 0; b2 = 0; b3 = 0; c1 = 0; c2 = 0; c3 = 0
            end if
            sd%tc = 0.5_dp*[b1 + c1, b2 + c2, b3 + c3]
            rr = 0.5_dp*sqrt((c1 - b1)**2 + (c2 - b2)**2 + (c3 - b3)**2)
            sd%refresh = .false.
            if (force .or. rr > sd%dallow) then
               nst = m%nsupd - sd%ep_call
               if (sd%nep > 0 .and. nst > 0 .and. .not. first) then  ! observed deformation rate -> margin
                  rate = rr/nst
                  dcap = max(dmin_, dbg_ccap*sd%hmean)
                  sd%dallow = min(dcap, max(dmin_, dbg_cfac*rate))
               end if
               sd%ep_call = m%nsupd
               if (first) then
                  sd%gfull = -1
               else
                  sd%gdrift = sd%gdrift + rr  ! deviations accumulated since the grids
               end if
               sd%tbase = sd%tbase + sd%tc; sd%tc = 0  ! accumulated translation kept
               sd%epoch = sd%epoch + 1; sd%nep = sd%nep + 1
               m%nfull_srch = m%nfull_srch + 1
               !$omp parallel do schedule(static)
               do i = sd%nlo, sd%nhi
                  sd%xref(1, i) = x(1, i); sd%xref(2, i) = x(2, i); sd%xref(3, i) = x(3, i)
               end do
               !$omp end parallel do
            else
               m%nincr_srch = m%nincr_srch + 1
            end if
         end associate
      end do
      m%cforce = .false.
   end subroutine contact_search_update

   !> Bounding box of the nodes of the part of a side (contiguous range nlo:nhi), per configuration.
   subroutine side_node_box(sd, x, stamp)
      type(side_t), intent(inout) :: sd
      real(dp), intent(in) :: x(3, *)
      integer, intent(in) :: stamp
      real(dp) :: b1, b2, b3, c1, c2, c3
      integer :: i
      if (sd%nstamp == stamp) return
      sd%nstamp = stamp
      b1 = huge(1.0_dp); b2 = b1; b3 = b1; c1 = -b1; c2 = -b1; c3 = -b1
      !$omp parallel do schedule(static) reduction(min:b1, b2, b3) reduction(max:c1, c2, c3)
      do i = sd%nlo, sd%nhi
         b1 = min(b1, x(1, i)); b2 = min(b2, x(2, i)); b3 = min(b3, x(3, i))
         c1 = max(c1, x(1, i)); c2 = max(c2, x(2, i)); c3 = max(c3, x(3, i))
      end do
      !$omp end parallel do
      sd%nbmin = [b1, b2, b3]; sd%nbmax = [c1, c2, c3]
   end subroutine side_node_box

   !> Slave node i to be treated? (contact after cohesive failure: only the nodes of the interface whose springs are all
   !> broken)
   pure logical function slave_free(c, i)
      type(contact_t), intent(in) :: c
      integer, intent(in) :: i
      slave_free = .true.
      if (c%coh > 0) slave_free = c%cstate(i) == 2
   end function slave_free

   !> Must the pair be treated at this step? Contact "after failure" of a cohesive interface: state of the slave nodes
   !> (outside the interface / still bonded / released) updated when the number of broken springs changes; nothing to do
   !> as long as no node is released.
   logical function contact_needed(m, c)
      type(model_t), intent(in) :: m
      type(contact_t), intent(inout) :: c
      integer, allocatable :: nint_(:), nbrk(:)
      integer :: j, k, nd, l
      contact_needed = .true.
      if (c%coh <= 0 .or. c%coh > m%ncoh) return
      associate (cz => m%cohs(c%coh))
         if (cz%nfailed /= c%coh_nf) then
            c%coh_nf = cz%nfailed
            if (.not. allocated(c%freel)) allocate(c%freel(c%ns), c%newf(c%ns))
            allocate(nint_(c%ns), nbrk(c%ns), source=0)
            do j = 1, cz%ns
               do k = 0, 3
                  if (k == 0) then
                     nd = cz%slave(j)
                  else
                     nd = cz%mn(k, j)
                  end if
                  if (nd < c%ss%nlo .or. nd > c%ss%nhi) cycle
                  l = c%ss%loc(nd)
                  if (l == 0) cycle
                  nint_(l) = nint_(l) + 1
                  if (cz%D(j) >= 1.0_dp) nbrk(l) = nbrk(l) + 1
               end do
            end do
            c%nfree = 0
            do l = 1, c%ns
               if (nint_(l) == 0) then
                  c%cstate(l) = 0
               else if (nbrk(l) < nint_(l)) then
                  c%cstate(l) = 1
               else
                  ! newly released node: added to the candidates at the next detection
                  if (c%cstate(l) /= 2 .and. c%ncand >= 0 .and. c%nnewf < c%ns) then
                     c%nnewf = c%nnewf + 1; c%newf(c%nnewf) = l
                  end if
                  c%cstate(l) = 2; c%nfree = c%nfree + 1; c%freel(c%nfree) = l
               end if
            end do
         end if
      end associate
      contact_needed = c%nfree > 0
   end function contact_needed

   !> Full search needed for the pair? (first call, new epoch of a side, or relative translation of the two parts since
   !> the last full search larger than what the margin covers: del - 2 (master dallow + slave dallow))
   logical function pair_needs_full(c)
      type(contact_t), intent(in) :: c
      real(dp) :: tr(3)
      pair_needs_full = c%ncand < 0 .or. c%ms%epoch /= c%ms_ep .or. c%ss%epoch /= c%ss_ep
      if (pair_needs_full) return
      tr = (c%ms%tbase + c%ms%tc - c%tms0) - (c%ss%tbase + c%ss%tc - c%tss0)
      pair_needs_full = norm3(tr) + 2.0_dp*(c%ms%dallow + c%ss%dallow) > c%del
   end function pair_needs_full

   !> Euclidean norm of a 3-vector.
   pure real(dp) function norm3(a)
      real(dp), intent(in) :: a(3)
      norm3 = sqrt(a(1)**2 + a(2)**2 + a(3)**2)
   end function norm3

   !> Detection: c%cf(i) = nearest master triangle if the slave node i is inside the volume of an active master element;
   !> c%cn = restoring direction (outward), c%cg = -depth. Only the master elements and triangles close to the box of
   !> the slave nodes are put in the grid; the geometry of the master side is cached per configuration (stamp).
   subroutine contact_detect(m, c, x, stamp)
      type(model_t), intent(in) :: m
      type(contact_t), intent(inout) :: c
      real(dp), intent(in) :: x(3, *)
      integer, intent(in) :: stamp
      real(dp) :: smin(3), smax(3), egmin(3), ecs_, tgmin(3), tcs_, xs(3), q(3), w(3), qb(3), wb(3), d2, best
      real(dp) :: a(3), b(3), cc(3), nrm(3), dn, best2, qb2(3), wb2(3), sni(3), hmax, s1, s2, s3, r1, r2, r3, lo(3), hi(3)
      integer  :: fb2, nfree, ii, nloop, nnew
      logical  :: full, near, lazy
      real(dp) :: del, elo(3), ehi(3), tnt(3), dwall
      integer, allocatable :: flag(:)
      integer  :: enc(3), tnc(3), i, j, k, nsel, s, cell, ix, iy, iz, r, jx, jy, jz, fb, t, rmax, idx(3), ntsel, tt
      logical  :: inside

      full = pair_needs_full(c)
      if (full) then
         c%del = 3.0_dp*(c%ms%dallow + c%ss%dallow)
         c%tms0 = c%ms%tbase + c%ms%tc; c%tss0 = c%ss%tbase + c%ss%tc
      end if
      del = c%del
      if (full) then
         c%cf = 0
      else
         do ii = 1, c%ncand
            c%cf(c%cand(ii)) = 0
         end do
         if (c%ncand == 0 .and. c%nnewf == 0) return  ! no close node: nothing to test until the next search
      end if
      if (dbg_left < 0) call dbg_init()
      if (dbg_left > 0) then
         !$omp critical (cdbg)
         write(*, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,2i9)') 'CDBG call  ns=', c%ns, '  ms%ntri=', c%ms%ntri, &
            '  ms%nel=', c%ms%nel, '  coh=', c%coh, '  self=', merge(1, 0, c%self), '  stamp=', stamp, &
            '  master range ', c%ms%nlo, c%ms%nhi
         !$omp end critical (cdbg)
      end if
      if (c%ns == 0 .or. c%ms%ntri == 0 .or. c%ms%nel == 0) then
         if (full) call set_no_candidates()
         call dbg('exit: empty side'); return
      end if

      ! --- box of the slave nodes to be treated ----------------------------------------
      if (c%coh > 0) then  ! released nodes of the cohesive interface only
         s1 = huge(1.0_dp); s2 = s1; s3 = s1; r1 = -s1; r2 = -s1; r3 = -s1; nfree = 0
         !$omp parallel do schedule(static) private(ii, s) reduction(min:s1, s2, s3) reduction(max:r1, r2, r3) &
         !$omp reduction(+:nfree)
         do ii = 1, c%nfree
            s = c%ss%snodes(c%freel(ii))
            s1 = min(s1, x(1, s)); s2 = min(s2, x(2, s)); s3 = min(s3, x(3, s))
            r1 = max(r1, x(1, s)); r2 = max(r2, x(2, s)); r3 = max(r3, x(3, s))
            nfree = nfree + 1
         end do
         !$omp end parallel do
         if (nfree == 0) then
            if (full) call set_no_candidates()
            call dbg('exit: no released node'); return
         end if
         smin = [s1, s2, s3]; smax = [r1, r2, r3]
      else  ! box of the slave part (shared cache)
         call side_node_box(c%ss, x, stamp)
         smin = c%ss%nbmin; smax = c%ss%nbmax
      end if

      call side_node_box(c%ms, x, stamp)  ! quick test: distant parts
      if (dbg_left > 0) write(*, '(a,6es12.4,a,6es12.4)') 'CDBG   slave box ', smin, smax, &
         '  master box ', c%ms%nbmin, c%ms%nbmax
      if (any(smax + del < c%ms%nbmin) .or. any(smin - del > c%ms%nbmax)) then
         if (full) call set_no_candidates()
         call dbg('exit: disjoint boxes'); return
      end if
      ! full search: geometry of the whole master side; incremental: boxes of the elements and normals of the triangles
      ! computed on demand (only those visited by the candidates)
      if (full .or. .not. allocated(c%ms%estamp)) call side_geometry(m, c%ms, x, stamp)
      if (full) then
         if (any(smax + del < c%ms%bmin) .or. any(smin - del > c%ms%bmax)) then
            call set_no_candidates()
            call dbg('exit: disjoint triangle boxes'); return
         end if
      end if

      ! --- shared grids of the master side (elements, triangles) --------------------
      ! boxes of the grids: margin of the pair + possible displacement of the master since the construction
      call side_grids(m, c%ms, x, stamp, del)
      lazy = c%ms%stamp /= stamp
      nsel = c%ms%nel; ntsel = c%ms%ntri; hmax = c%ms%hmax
      egmin = c%ms%egmin; ecs_ = c%ms%ecs; enc = c%ms%enc
      tgmin = c%ms%tgmin; tcs_ = c%ms%tcs; tnc = c%ms%tnc
      ! triangles searched up to 3 element sizes from the node (as the previous selection)
      rmax = min(maxval(tnc), int(3.0_dp*hmax/tcs_) + 2)

      ! nodes to treat: full search -> all the slave nodes (or the released nodes of the cohesive interface);
      ! incremental -> candidates, then newly released nodes
      if (full) then
         c%nnewf = 0
         allocate(flag(c%ns), source=0)
         if (c%coh > 0) then
            nloop = c%nfree
         else
            nloop = c%ns
         end if
      else
         nnew = c%nnewf
         if (nnew > 0) allocate(flag(c%ns), source=0)
         nloop = c%ncand + nnew
      end if
      !$omp parallel do schedule(dynamic, 256) default(shared) &
      !$omp private(i, ii, s, xs, cell, j, k, inside, near, idx, best, fb, r, jx, jy, jz, t, tt, a, b, cc, q, w, &
      !$omp         qb, wb, d2, nrm, dn, ix, iy, iz, best2, fb2, qb2, wb2, sni, elo, ehi, tnt, dwall)
      do ii = 1, nloop
         if (full) then
            if (c%coh > 0) then
               i = c%freel(ii)
            else
               i = ii
            end if
         else if (ii <= c%ncand) then
            i = c%cand(ii)
         else
            i = c%newf(ii - c%ncand)
         end if
         if (.not. slave_free(c, i)) cycle
         s = c%ss%snodes(i)
         xs = x(:, s)
         if (any(xs < smin - del) .or. any(xs > smax + del)) cycle  ! outside the treated slave box
         if (any(xs < egmin) .or. any(xs > egmin + enc*ecs_)) cycle
         idx = min(enc - 1, max(0, int((xs - egmin)/ecs_)))
         cell = 1 + idx(1) + enc(1)*(idx(2) + enc(2)*idx(3))
         inside = .false.; near = .false.
         do j = c%ms%ecstart(cell), c%ms%ecstart(cell + 1) - 1
            k = c%ms%eclist(j)
            if (lazy) then
               if (c%ms%estamp(k) /= stamp) call elem_box(k)
            end if
            elo = c%ms%emin(:, k); ehi = c%ms%emax(:, k)
            if (any(xs < elo - del) .or. any(xs > ehi + del)) cycle
            if (elem_has_node(m, c%ms%eb(k), c%ms%ee(k), s)) cycle
            if (c%self) then
               if (near_node(m, c, s, c%ms%eb(k), c%ms%ee(k))) cycle
            end if
            near = .true.  ! within the margin of a master element: candidate
            ! box test with a tolerance of 1e-6 x the size of the element: a node exactly on a side face of the master
            ! (corner of two parts whose side faces are coplanar to round-off only, nodes held on a symmetry plane) is
            ! not missed
            dwall = 1.0e-6_dp*maxval(ehi - elo)
            if (any(xs < elo - dwall) .or. any(xs > ehi + dwall)) cycle
            if (point_in_element(m, c%ms%eb(k), c%ms%ee(k), xs, x)) then
               inside = .true.; exit
            end if
         end do
         if (near .and. (full .or. ii > c%ncand)) flag(i) = 1
         if (.not. inside) cycle

         ! outward normal of the slave node (sum of the normals of the adjacent triangles)
         sni = 0
         do j = c%ss%n2t_ptr(i), c%ss%n2t_ptr(i + 1) - 1
            t = c%ss%n2t(j)
            sni = sni + facet_normal(x(:, c%ss%tri(1, t)), x(:, c%ss%tri(2, t)), x(:, c%ss%tri(3, t)), &
                                     c%ss%tri(3, t) == c%ss%tri(2, t))
         end do
         dn = sqrt(dot3(sni, sni))
         if (dn > 0) sni = sni/dn

         ! --- nearest outer face AMONG those not oriented like the slave surface (n_master . n_slave < 0.1): avoids
         !     pushing a deeply buried node through a thin target (back face excluded). Otherwise, nearest face without
         !     condition.
         idx = min(tnc - 1, max(0, int((xs - tgmin)/tcs_)))
         dwall = max(0.0_dp, minval(min(xs - (tgmin + idx*tcs_), tgmin + (idx + 1)*tcs_ - xs)))
         best = huge(1.0_dp); fb = 0
         best2 = huge(1.0_dp); fb2 = 0
         do r = 0, rmax
            do jz = idx(3) - r, idx(3) + r
               if (jz < 0 .or. jz >= tnc(3)) cycle
               do jy = idx(2) - r, idx(2) + r
                  if (jy < 0 .or. jy >= tnc(2)) cycle
                  do jx = idx(1) - r, idx(1) + r
                     if (jx < 0 .or. jx >= tnc(1)) cycle
                     if (max(abs(jx - idx(1)), abs(jy - idx(2)), abs(jz - idx(3))) /= r) cycle
                     cell = 1 + jx + tnc(1)*(jy + tnc(2)*jz)
                     do j = c%ms%tcstart(cell), c%ms%tcstart(cell + 1) - 1
                        t = c%ms%tclist(j)
                        if (c%self) then
                           if (c%ms%tri(1, t) == s .or. c%ms%tri(2, t) == s .or. c%ms%tri(3, t) == s) cycle
                        end if
                        a = x(:, c%ms%tri(1, t)); b = x(:, c%ms%tri(2, t)); cc = x(:, c%ms%tri(3, t))
                        call closest_point_triangle(xs, a, b, cc, q, w)
                        d2 = sum((xs - q)**2)
                        if (lazy) then
                           if (c%ms%tstamp(t) /= stamp) then
                              nrm = facet_normal(a, b, cc, c%ms%tri(3, t) == c%ms%tri(2, t))
                              c%ms%tn(:, t) = nrm/max(sqrt(dot3(nrm, nrm)), tiny(1.0_dp)); c%ms%tstamp(t) = stamp
                           end if
                        end if
                        if (dot3(c%ms%tn(:, t), sni) < 0.1_dp) then
                           if (d2 < best) then
                              best = d2; fb = t; qb = q; wb = w
                           end if
                        else if (d2 < best2) then
                           best2 = d2; fb2 = t; qb2 = q; wb2 = w
                        end if
                     end do
                  end do
               end do
            end do
            ! all the triangles within r cells + distance of the node to the walls of its cell have been seen
            if (fb > 0 .and. sqrt(best) <= r*tcs_ + dwall) exit
            ! no close opposite face: no need to search beyond the nearest face + 2 h
            if (fb == 0 .and. fb2 > 0 .and. r*tcs_ + dwall >= sqrt(best2) + 2.0_dp*hmax) exit
         end do
         if (fb == 0) then
            if (fb2 == 0) cycle
            fb = fb2; best = best2; qb = qb2; wb = wb2
         end if
         c%cf(i) = fb; c%cw(:, i) = wb; c%cg(i) = -sqrt(best)
         if (sqrt(best) > 1.0e-14_dp) then
            c%cn(:, i) = (qb - xs)/sqrt(best)
         else
            nrm = facet_normal(x(:, c%ms%tri(1, fb)), x(:, c%ms%tri(2, fb)), x(:, c%ms%tri(3, fb)), &
                               c%ms%tri(3, fb) == c%ms%tri(2, fb))
            dn = sqrt(dot3(nrm, nrm))
            c%cn(:, i) = nrm/max(dn, tiny(1.0_dp))
         end if
      end do
      !$omp end parallel do
      if (full) then  ! list of the candidates until the next full search
         c%ms_ep = c%ms%epoch; c%ss_ep = c%ss%epoch
         c%ncand = 0
         do i = 1, c%ns
            if (flag(i) == 1) then
               c%ncand = c%ncand + 1; c%cand(c%ncand) = i
            else
               c%ft(:, i) = 0; c%nactive(i) = 0
            end if
         end do
      else if (nnew > 0) then  ! newly released close nodes: candidates
         do ii = 1, nnew
            i = c%newf(ii)
            if (flag(i) == 1) then
               c%ncand = c%ncand + 1; c%cand(c%ncand) = i
            end if
         end do
         c%nnewf = 0
      end if
      if (dbg_left > 0) then
         write(*, '(a,i0,a,i0,a,i0)') 'CDBG   selected elements ', nsel, '  triangles ', ntsel, &
            '  detected nodes ', count(c%cf > 0)
         dbg_left = dbg_left - 1
      end if
   contains
      !> Current box of the element k of the master side (incremental mode, cached per configuration; two threads may
      !> compute it at the same time: identical values).
      subroutine elem_box(k)
         integer, intent(in) :: k
         integer :: jj, nd
         real(dp) :: lo(3), hi(3)
         lo = huge(1.0_dp); hi = -huge(1.0_dp)
         do jj = 1, m%blocks(c%ms%eb(k))%nnpe
            nd = m%blocks(c%ms%eb(k))%conn(jj, c%ms%ee(k))
            lo = min(lo, x(:, nd)); hi = max(hi, x(:, nd))
         end do
         c%ms%emin(:, k) = lo; c%ms%emax(:, k) = hi; c%ms%estamp(k) = stamp
      end subroutine elem_box
      !> No candidate node: the pair has nothing to test until the next full search.
      subroutine set_no_candidates()
         c%ncand = 0; c%nnewf = 0
         c%ms_ep = c%ms%epoch; c%ss_ep = c%ss%epoch
         c%ft = 0; c%nactive = 0
      end subroutine set_no_candidates
   end subroutine contact_detect

   !> Read COBRA_CONTACT_DEBUG (number of detection calls to describe).
   subroutine dbg_init()
      character(len=16) :: v
      integer :: ios
      dbg_left = 0
      call get_environment_variable('COBRA_CONTACT_DEBUG', v, status=ios)
      if (ios == 0) then
         read(v, *, iostat=ios) dbg_left
         if (ios /= 0) dbg_left = 50
      end if
   end subroutine dbg_init

   !> Print a debug message of the contact detection (while the budget lasts).
   subroutine dbg(msg)
      character(len=*), intent(in) :: msg
      if (dbg_left > 0) then
         write(*, '(a,a)') 'CDBG   ', msg
         dbg_left = dbg_left - 1
      end if
   end subroutine dbg

   !> Initial overlaps: the slave nodes lying inside the master volume are moved, without strain, onto the master
   !> surface (modification of the initial coordinates).
   subroutine contacts_adjust_initial(m)
      type(model_t), intent(inout) :: m
      integer :: ic, i, k, s, nadj
      real(dp) :: q(3), dmax
      do ic = 1, m%ncont
         associate (c => m%contacts(ic))
            if (.not. c%adjust) cycle
            m%xstamp = m%xstamp + 1
            call contact_detect(m, c, m%x0, m%xstamp)
            nadj = 0; dmax = 0
            do i = 1, c%ns
               if (c%cf(i) == 0) cycle
               s = c%ss%snodes(i)
               q = 0
               do k = 1, 3
                  q = q + c%cw(k, i)*m%x0(:, c%ms%tri(k, c%cf(i)))
               end do
               dmax = max(dmax, -c%cg(i))
               m%x0(:, s) = q
               nadj = nadj + 1
            end do
            c%cf = 0
            if (nadj > 0) write(*, '(a,i0,a,i0,a,es10.3,a)') '  contact ', ic, ' : ', nadj, &
               ' initially penetrating slave node(s) moved back (max depth ', dmax, ' m)'
         end associate
      end do
      m%xstamp = m%xstamp + 1
   end subroutine contacts_adjust_initial

end module cobra_interaction

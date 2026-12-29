!> Interactions between parts: types, "Tie" constraint, contact corrections.
!>
!> TIE (kinematic): each slave node is bound to a point of a master facet (triangle, constant barycentric coordinates w,
!> computed in pre-processing). Its mass and its forces are transferred to the master nodes, its motion is interpolated:
!> u_s = sum_k w_k u_k. Exact, without penalty, without effect on the time step.
!>
!> VOLUMETRIC CONTACT (detection in cobra_interaction): a slave node is in contact as soon as it lies inside an ACTIVE
!> element of the master part; it is brought back towards the nearest outer master face. The surfaces are rebuilt from
!> the active elements (faces uncovered by erosion included).
!>   - "hard" normal (default): kinematic correction of the predicted configuration;
!>   - penalty normal (option): f_n = kfac * m_eff / dt^2 * depth, damping xi;
!>   - tangential: penalty (stiffness ktfac * m_eff / dt^2) capped by Coulomb mu f_n.
module cobra_contact
   use cobra_kinds
   implicit none
   private
   public :: tie_t, side_t, contact_t, tie_add_mass, tie_transfer_force, tie_interpolate
   public :: contact_kinematic, contact_forces, contact_alloc_slaves, contact_pen_work
   public :: closest_point_triangle, point_in_tet, dot3, cross3, tri_size, facet_normal, point_in_tri2

   !> Tie constraint: slave nodes, master facets and barycentric weights.
   type :: tie_t
      integer :: ns = 0
      integer(ip), allocatable :: slave(:)  !< (ns)
      integer(ip), allocatable :: mn(:, :)  !< (3, ns) nodes of the master facet
      real(dp),    allocatable :: w(:, :)  !< (3, ns) barycentric coordinates
   end type tie_t

   !> Side of an interaction (one part): all the faces of its elements, and the current outer surface (faces with a
   !> single active owning element). A side is SHARED by all the contact pairs involving the same part (memory, rebuild
   !> after erosion and detection geometry computed only once).
   type :: side_t
      integer :: nblk = 0, nf = 0
      integer,     allocatable :: blocks(:)  !< blocks of the part
      integer(ip), allocatable :: fn(:, :)  !< (4, nf) nodes, oriented outwards of the 1st owner (fn(4)=0: triangle)
      integer(ip), allocatable :: own(:, :)  !< (4, nf) block/element (original index) of the owners, 0 if none
      integer :: nlo = 1, nhi = 0  !< range of the node numbers of the part
      ! current state
      integer :: ntri = 0, nsn = 0, nel = 0
      integer(ip), allocatable :: tri(:, :)  !< (3, ntri) outer triangles (outward normal)
      integer(ip), allocatable :: snodes(:)  !< nodes of the outer faces
      integer,     allocatable :: eb(:), ee(:)  !< active elements: block, reordered index
      integer,     allocatable :: loc(:)  !< (nlo:nhi) rank of the node in snodes, 0 otherwise
      integer,     allocatable :: n2t_ptr(:), n2t(:)  !< triangles around each surface node (CSR)
      logical :: changed = .true.  !< surface to rebuild (erosion)
      ! current geometry (cache: recomputed when the positions change, "stamp" marker)
      integer :: stamp = -huge(1)
      real(dp) :: bmin(3) = 0, bmax(3) = 0  !< bounding box of the surface
      integer  :: nstamp = -huge(1)  !< configuration of the box of the nodes (nbmin, nbmax)
      real(dp) :: nbmin(3) = 0, nbmax(3) = 0  !< bounding box of the nodes of the part (nlo:nhi)
      real(dp), allocatable :: emin(:, :), emax(:, :)  !< (3, nel) boxes of the active elements
      real(dp), allocatable :: tmin(:, :), tmax(:, :), tn(:, :)  !< (3, ntri) boxes and normals of the triangles
      real(dp) :: hmax = 0  !< largest element dimension (current configuration)
      real(dp) :: hmean = 0  !< mean minimum dimension of the elements (search margin)
      integer  :: gfull = -1  !< valid grids (-1: to be rebuilt, surface modified)
      integer  :: epoch = 0  !< incremented when the nodes of the part have moved by more
                                                 !< than 0.225 x the margin since the reference xref
      real(dp), allocatable :: xref(:, :)  !< (3, nlo:nhi) reference positions
      integer, allocatable :: estamp(:), tstamp(:)  !< configuration of the boxes / normals computed on demand
      logical  :: refresh = .false.  !< surface rebuilt (erosion): new epoch at the next step
      ! adaptive margin: displacement allowed since xref before a new epoch (adjusted at each epoch from the observed
      ! velocity of the part, for ~25 steps between two full searches)
      real(dp) :: dallow = 0  !< allowed displacement (m)
      real(dp) :: gdel = 0  !< enlargement of the boxes of the current grids (m)
      real(dp) :: gdrift = 0  !< bound of the displacement of the references since the grids (m)
      integer  :: ngrid = 0  !< grid constructions (statistics)
      real(dp) :: tc(3) = 0  !< rigid translation since xref
      real(dp) :: tbase(3) = 0  !< accumulated translations of the previous epochs
      real(dp) :: gt0(3) = 0  !< accumulated translation when the grids were built
      integer  :: ep_call = 0  !< call of the tracking at the last epoch
      integer  :: nep = 0  !< number of epochs (statistics)
      integer, allocatable :: anodes(:)  !< nodes of the active elements (displacement tracking:
                                                 !< the free nodes of eroded elements are ignored)
      ! search grids of the elements and triangles of the side, built once per configuration and shared by all the pairs
      ! whose master is this side
      integer  :: gstamp = -huge(1)
      real(dp) :: egmin(3) = 0, ecs = 1, tgmin(3) = 0, tcs = 1
      integer  :: enc(3) = 1, tnc(3) = 1
      integer, allocatable :: ecstart(:), eclist(:), tcstart(:), tclist(:)
   end type side_t

   !> Contact pair between a master and a slave side, with its options and detection / friction states.
   type :: contact_t
      real(dp) :: mu = 0, kfac = 0.5_dp, xi = 0.1_dp, ktfac = 0.5_dp
      logical  :: kinematic = .true.  !< kinematic "hard" normal (otherwise penalty)
      logical  :: adjust = .true.  !< reposition the initially penetrating slave nodes
      logical  :: self = .false.  !< self-contact (master = slave = one part)
      !> contact "after failure" of a cohesive interface (its number, 0 otherwise): only the slave nodes released from
      !> every intact cohesive spring are treated
      integer  :: coh = 0
      integer  :: coh_nf = -1, nfree = 0  !< springs broken at the last state, released nodes
      integer, allocatable :: cstate(:)  !< (ns) 0: outside the interface, 1: bonded, 2: released
      !> self-contact: elements of the part containing each node (CSR), to exclude the neighbourhood
      integer, allocatable :: n2e_ptr(:), n2e_b(:), n2e_e(:)
      type(side_t), pointer :: ms => null(), ss => null()  !< master and slave sides (shared)
      integer :: ns = 0  !< = ss%nsn
      real(dp),    allocatable :: ft(:, :)  !< (3, ns) tangential force (history)
      real(dp),    allocatable :: fw(:, :)  !< (3, ns) penalty: force on the slave at the current step
      logical  :: fw_on = .false.  !< fw to be accounted for (work at the next step)
      integer,     allocatable :: nactive(:)  !< 1 if the node is in contact
      integer,     allocatable :: cf(:)  !< nearest master triangle (0: no penetration)
      real(dp),    allocatable :: cw(:, :), cn(:, :), cg(:)
      ! deeply buried nodes (typically: surface uncovered by erosion, already inside the opposite part): beyond pen_rel
      ! x size of the master facet the node is ignored, and the pre-existing penetration is only resorbed by exc_rate x
      ! size per step (no giant impulse)
      real(dp) :: pen_rel = 0.5_dp, exc_rate = 0.02_dp
      !> kinematic contact: pre-existing penetration (surface uncovered by erosion, cohesive interface failed in
      !> compression...) NOT resorbed (0): it is tolerated and only any additional penetration is prevented. A
      !> resorption by imposed displacement (> 0) deforms the elements without counted work: the elastic energy thus
      !> created comes back as kinetic energy and can run away (node pushed back, pulled by its element, pushed
      !> back...).
      real(dp) :: exc_kin = 0.0_dp
      real(dp) :: dtn = 0  !< nominal stable time step (a shortened step, e.g. to land
                                                 !< on an output, must not amplify the corrections)
      integer  :: nrel = 0  !< ignored nodes (too deep) at the last call
      integer  :: nrel_max = 0  !< maximum observed (messages)
      ! incremental search: at each full search, list of the slave nodes close to the master (within the search margin
      ! of a master element); between two full searches, only these nodes are tested (valid as long as the nodes have
      ! moved by less than 0.45 x the margin)
      integer, allocatable :: cand(:)  !< indices (in snodes) of the candidate nodes
      integer  :: ncand = -1  !< -1: full search required
      integer  :: ms_ep = -1, ss_ep = -1  !< epochs of the sides at the last full search
      real(dp) :: del = 0  !< margin of the pair at the last full search
      real(dp) :: tms0(3) = 0, tss0(3) = 0  !< accumulated translations of the sides at that search
      ! contact after cohesive failure: released nodes (list) and newly released ones since the last detection (added to
      ! the candidates without a full search)
      integer, allocatable :: freel(:), newf(:)
      integer  :: nnewf = 0
   end type contact_t

contains

   !> Allocate the per-slave-node arrays of a contact pair (forces, states, candidates).
   subroutine contact_alloc_slaves(c)
      type(contact_t), intent(inout) :: c
      if (allocated(c%ft)) deallocate(c%ft, c%nactive, c%cf, c%cw, c%cn, c%cg)
      if (allocated(c%fw)) deallocate(c%fw)
      if (allocated(c%cstate)) deallocate(c%cstate)
      c%ns = c%ss%nsn
      allocate(c%ft(3, c%ns), c%nactive(c%ns), c%cf(c%ns), c%cw(3, c%ns), c%cn(3, c%ns), c%cg(c%ns))
      allocate(c%fw(3, c%ns), source=0.0_dp)
      allocate(c%cstate(c%ns), source=0)
      c%coh_nf = -1; c%nfree = 0; c%ncand = -1; c%nnewf = 0
      if (allocated(c%freel)) deallocate(c%freel, c%newf)
      c%ft = 0; c%nactive = 0; c%cf = 0; c%cw = 0; c%cn = 0; c%cg = 0
      if (allocated(c%cand)) deallocate(c%cand)
      allocate(c%cand(c%ns)); c%ncand = -1
   end subroutine contact_alloc_slaves

   !> Add the mass of the slave nodes to the master nodes ("augmented" mass).
   subroutine tie_add_mass(t, mass, mass_aug)
      type(tie_t), intent(in) :: t
      real(dp), intent(in)    :: mass(:)
      real(dp), intent(inout) :: mass_aug(:)
      integer :: i, k
      do i = 1, t%ns
         do k = 1, 3
            mass_aug(t%mn(k, i)) = mass_aug(t%mn(k, i)) + t%w(k, i)*mass(t%slave(i))
         end do
         mass_aug(t%slave(i)) = 0.0_dp
      end do
   end subroutine tie_add_mass

   !> Transfer the resultant force of the slave nodes to the master nodes.
   subroutine tie_transfer_force(t, f)
      type(tie_t), intent(in) :: t
      real(dp), intent(inout) :: f(3, *)
      integer :: i, k
      real(dp) :: fs(3)
      do i = 1, t%ns
         fs = f(:, t%slave(i))
         do k = 1, 3
            f(:, t%mn(k, i)) = f(:, t%mn(k, i)) + t%w(k, i)*fs
         end do
         f(:, t%slave(i)) = 0.0_dp
      end do
   end subroutine tie_transfer_force

   !> Interpolation of a nodal field (velocity, acceleration) on the slave nodes.
   subroutine tie_interpolate(t, arr)
      type(tie_t), intent(in) :: t
      real(dp), intent(inout) :: arr(3, *)
      integer :: i
      do i = 1, t%ns
         arr(:, t%slave(i)) = t%w(1, i)*arr(:, t%mn(1, i)) + t%w(2, i)*arr(:, t%mn(2, i)) &
                            + t%w(3, i)*arr(:, t%mn(3, i))
      end do
   end subroutine tie_interpolate

   !> Dot product of two 3-vectors.
   pure real(dp) function dot3(a, b)
      real(dp), intent(in) :: a(3), b(3)
      dot3 = a(1)*b(1) + a(2)*b(2) + a(3)*b(3)
   end function dot3

   !> Cross product of two 3-vectors.
   pure function cross3(a, b) result(c)
      real(dp), intent(in) :: a(3), b(3)
      real(dp) :: c(3)
      c = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
   end function cross3

   !> Unnormalised outward normal of a contact facet: triangle (a, b, c) -> (b - a) x (c - a); 2D segment (stored as
   !> the degenerate triangle (a, b, b), oriented counter-clockwise around its element) -> (b - a) x e_z, of length
   !> |b - a|.
   pure function facet_normal(a, b, c, seg) result(n)
      real(dp), intent(in) :: a(3), b(3), c(3)
      logical, intent(in) :: seg
      real(dp) :: n(3)
      if (seg) then
         n = [b(2) - a(2), a(1) - b(1), 0.0_dp]
      else
         n = cross3(b - a, c - a)
      end if
   end function facet_normal

   !> Point p (x, y) inside the triangle (a, b, c) of the plane z = 0, whatever its orientation (relative tolerance).
   pure logical function point_in_tri2(p, a, b, c)
      real(dp), intent(in) :: p(3), a(3), b(3), c(3)
      real(dp) :: s, s1, s2, s3, tol
      s = (b(1) - a(1))*(c(2) - a(2)) - (c(1) - a(1))*(b(2) - a(2))
      if (abs(s) <= tiny(1.0_dp)) then
         point_in_tri2 = .false.; return
      end if
      s1 = (b(1) - p(1))*(c(2) - p(2)) - (c(1) - p(1))*(b(2) - p(2))
      s2 = (c(1) - p(1))*(a(2) - p(2)) - (a(1) - p(1))*(c(2) - p(2))
      s3 = (a(1) - p(1))*(b(2) - p(2)) - (b(1) - p(1))*(a(2) - p(2))
      tol = -3.0e-7_dp*abs(s)  ! points on an edge to ~1e-7 x size: inside (edges collinear to round-off only)
      if (s > 0) then
         point_in_tri2 = s1 >= tol .and. s2 >= tol .and. s3 >= tol
      else
         point_in_tri2 = s1 <= -tol .and. s2 <= -tol .and. s3 <= -tol
      end if
   end function point_in_tri2

   !> Point of the triangle (a, b, c) closest to p, and its barycentric coordinates.
   pure subroutine closest_point_triangle(p, a, b, c, q, w)
      real(dp), intent(in)  :: p(3), a(3), b(3), c(3)
      real(dp), intent(out) :: q(3), w(3)
      real(dp) :: ab(3), ac(3), ap(3), bp(3), cp(3), d1, d2, d3, d4, d5, d6, va, vb, vc, v, ww, den
      ab = b - a; ac = c - a; ap = p - a
      if (all(c == b)) then          ! degenerate facet (a, b, b): 2D edge, all the weight on a and b
         d1 = dot3(ab, ab)
         v = 0.0_dp
         if (d1 > 0.0_dp) v = min(max(dot3(ab, ap)/d1, 0.0_dp), 1.0_dp)
         q = a + v*ab; w = [1.0_dp - v, v, 0.0_dp]; return
      end if
      d1 = dot3(ab, ap); d2 = dot3(ac, ap)
      if (d1 <= 0 .and. d2 <= 0) then
         q = a; w = [1.0_dp, 0.0_dp, 0.0_dp]; return
      end if
      bp = p - b
      d3 = dot3(ab, bp); d4 = dot3(ac, bp)
      if (d3 >= 0 .and. d4 <= d3) then
         q = b; w = [0.0_dp, 1.0_dp, 0.0_dp]; return
      end if
      vc = d1*d4 - d3*d2
      if (vc <= 0 .and. d1 >= 0 .and. d3 <= 0) then
         v = d1/(d1 - d3); q = a + v*ab; w = [1.0_dp - v, v, 0.0_dp]; return
      end if
      cp = p - c
      d5 = dot3(ab, cp); d6 = dot3(ac, cp)
      if (d6 >= 0 .and. d5 <= d6) then
         q = c; w = [0.0_dp, 0.0_dp, 1.0_dp]; return
      end if
      vb = d5*d2 - d1*d6
      if (vb <= 0 .and. d2 >= 0 .and. d6 <= 0) then
         ww = d2/(d2 - d6); q = a + ww*ac; w = [1.0_dp - ww, 0.0_dp, ww]; return
      end if
      va = d3*d6 - d5*d4
      if (va <= 0 .and. (d4 - d3) >= 0 .and. (d5 - d6) >= 0) then
         ww = (d4 - d3)/((d4 - d3) + (d5 - d6)); q = b + ww*(c - b); w = [0.0_dp, 1.0_dp - ww, ww]; return
      end if
      den = 1.0_dp/(va + vb + vc)
      v = vb*den; ww = vc*den
      q = a + ab*v + ac*ww
      w = [1.0_dp - v - ww, v, ww]
   end subroutine closest_point_triangle

   !> Point p inside the tetrahedron (a, b, c, d), whatever its orientation (relative tolerance).
   pure logical function point_in_tet(p, a, b, c, d)
      real(dp), intent(in) :: p(3), a(3), b(3), c(3), d(3)
      real(dp) :: v, v1, v2, v3, v4, tol
      v  = dot3(b - a, cross3(c - a, d - a))
      if (abs(v) <= tiny(1.0_dp)) then
         point_in_tet = .false.; return
      end if
      v1 = dot3(b - p, cross3(c - p, d - p))
      v2 = dot3(p - a, cross3(c - a, d - a))
      v3 = dot3(b - a, cross3(p - a, d - a))
      v4 = dot3(b - a, cross3(c - a, p - a))
      tol = -3.0e-7_dp*abs(v)  ! points on a face to ~1e-7 x size: inside (faces coplanar to round-off only)
      if (v > 0) then
         point_in_tet = v1 >= tol .and. v2 >= tol .and. v3 >= tol .and. v4 >= tol
      else
         point_in_tet = v1 <= -tol .and. v2 <= -tol .and. v3 <= -tol .and. v4 <= -tol
      end if
   end function point_in_tet

   !> Kinematic "hard" normal contact (predictor-corrector): each slave node detected in the master volume is brought
   !> back onto the nearest outer face by an impulse distributed according to the masses (momentum conserved, blocked
   !> dofs: invm = 0). Friction: tangential penalty capped by Coulomb, applied as an impulse. Sequential sweep
   !> (Gauss-Seidel): consistent corrections on the same facet.
   !> Size of a facet: longest edge.
   pure real(dp) function tri_size(a, b, cc)
      real(dp), intent(in) :: a(3), b(3), cc(3)
      tri_size = sqrt(max(sum((b - a)**2), sum((cc - b)**2), sum((a - cc)**2)))
   end function tri_size

   !> Penetration to correct this step (positive): the penetration created during the step (-vn dt) is removed entirely,
   !> the pre-existing excess by at most exc_rate x h; 0 if the node is buried deeper than pen_rel x h (ignored).
   pure real(dp) function pen_correction(c, g, vn, dt, h, rate) result(d)
      type(contact_t), intent(in) :: c
      real(dp), intent(in) :: g, vn, dt, h, rate
      real(dp) :: dthis
      d = -g
      if (h <= 0.0_dp) return
      if (d > c%pen_rel*h) then
         d = 0; return
      end if
      dthis = max(-vn, 0.0_dp)*dt
      ! excess resorbed at a bounded rate: exc_rate x h per NOMINAL step (proportional to dt / dtn)
      if (c%dtn > 0.0_dp) then
         if (d - dthis > rate*h*min(1.0_dp, dt/c%dtn)) d = dthis + rate*h*min(1.0_dp, dt/c%dtn)
      else if (d - dthis > rate*h) then
         d = dthis + rate*h
      end if
   end function pen_correction

   !> Kinematic contact correction of the predicted configuration: impulses on the detected slave nodes (and their
   !> master nodes), friction, kinetic energy change dke and number of active nodes nact.
   subroutine contact_kinematic(c, x0, u, v, invm, imass, mass, dt, nact, dke)
      type(contact_t), intent(inout) :: c
      real(dp), intent(in)    :: x0(3, *), invm(3, *), imass(:), mass(:), dt
      !> work of the contact impulses over the step: p . corrected v^{n+1/2} (force p/dt applied during the displacement
      !> dt v^{n+1/2}); zero for a perfectly satisfied constraint without friction. (The change of kinetic energy 1/2 m
      !> [(v+dv)^2 - v^2] would wrongly count -1/2 m dv^2 at each step.)
      real(dp), intent(inout) :: dke
      real(dp), intent(inout) :: u(3, *), v(3, *)
      integer,  intent(out)   :: nact
      integer  :: i, s, k, nd, f_
      real(dp) :: n(3), w(3), xs(3), xp(3), g, as, ap, aa, a0, pn, vrel(3), vt(3), ft(3), ftn, fmax, kt, pt(3), dv(3)
      real(dp) :: h, d, dex, qx
      integer  :: ii
      nact = 0
      c%nrel = 0
      do ii = 1, merge(c%ncand, c%ns, c%ncand >= 0)
         i = ii
         if (c%ncand >= 0) i = c%cand(ii)
         f_ = c%cf(i)
         c%nactive(i) = 0
         if (f_ == 0) then
            c%ft(:, i) = 0; cycle
         end if
         s = c%ss%snodes(i); n = c%cn(:, i); w = c%cw(:, i)
         xs = x0(:, s) + u(:, s)
         xp = 0
         do k = 1, 3
            nd = c%ms%tri(k, f_)
            xp = xp + w(k)*(x0(:, nd) + u(:, nd))
         end do
         g = dot3(xs - xp, n)
         if (g >= 0.0_dp) then
            c%ft(:, i) = 0; cycle
         end if
         h = tri_size(x0(:, c%ms%tri(1, f_)) + u(:, c%ms%tri(1, f_)), x0(:, c%ms%tri(2, f_)) + u(:, c%ms%tri(2, f_)), &
                      x0(:, c%ms%tri(3, f_)) + u(:, c%ms%tri(3, f_)))
         vrel = v(:, s)
         do k = 1, 3
            vrel = vrel - w(k)*v(:, c%ms%tri(k, f_))
         end do
         if (-g > c%pen_rel*h) then  ! node too deep: ignored
            c%nrel = c%nrel + 1; c%ft(:, i) = 0; cycle
         end if
         d = pen_correction(c, g, dot3(vrel, n), dt, h, c%exc_kin)
         if (d <= 0.0_dp) then  ! pre-existing penetration, no approach: tolerated
            c%ft(:, i) = 0; c%nactive(i) = 1; nact = nact + 1; cycle
         end if
         ! part created during the step (-vn dt): impulse (corrected velocity); pre-existing excess (inherited
         ! penetration: cohesive interface failed in compression, surface uncovered by erosion...): tolerated by default
         ! (exc_kin = 0); otherwise (exc_kin > 0) resorbed by displacement only (without velocity: a resorption velocity
         ! would never be removed)
         dex = max(d - max(-dot3(vrel, n), 0.0_dp)*dt, 0.0_dp)
         g = -(d - dex)
         as = sum(n*n*invm(:, s))
         ap = 0; a0 = imass(s)
         do k = 1, 3
            ap = ap + w(k)**2*sum(n*n*invm(:, c%ms%tri(k, f_)))
            a0 = a0 + w(k)**2*imass(c%ms%tri(k, f_))
         end do
         aa = as + ap
         ! normal direction almost entirely blocked by imposed dofs (a0: without blocking): no correction, otherwise the
         ! impulse pn = -g/(dt aa) becomes huge on a free node of small weight
         if (aa <= 1.0e-3_dp*a0) cycle
         pn = -g/(dt*aa)
         qx = dex/aa
         dv = pn*invm(:, s)*n
         dke = dke + mass(s)*dot3(dv, v(:, s) + dv)
         v(:, s) = v(:, s) + dv; u(:, s) = u(:, s) + dt*dv + qx*invm(:, s)*n
         do k = 1, 3
            nd = c%ms%tri(k, f_)
            dv = -w(k)*pn*invm(:, nd)*n
            dke = dke + mass(nd)*dot3(dv, v(:, nd) + dv)
            v(:, nd) = v(:, nd) + dv; u(:, nd) = u(:, nd) + dt*dv - w(k)*qx*invm(:, nd)*n
         end do
         pn = pn + qx/dt  ! friction: total normal force
         c%nactive(i) = 1
         nact = nact + 1
         if (c%mu <= 0.0_dp) then
            c%ft(:, i) = 0; cycle
         end if
         vrel = v(:, s)
         do k = 1, 3
            vrel = vrel - w(k)*v(:, c%ms%tri(k, f_))
         end do
         vt = vrel - dot3(vrel, n)*n
         kt = c%ktfac/(dt*dt*aa)
         ft = c%ft(:, i) - dot3(c%ft(:, i), n)*n - kt*dt*vt
         ftn = sqrt(dot3(ft, ft))
         fmax = c%mu*pn/dt
         if (ftn > fmax .and. ftn > 0.0_dp) ft = ft*(fmax/ftn)
         c%ft(:, i) = ft
         pt = ft*dt
         if (sqrt(dot3(pt, pt))*aa > sqrt(dot3(vt, vt)) .and. sqrt(dot3(pt, pt)) > 0.0_dp) &
            pt = pt*(sqrt(dot3(vt, vt))/(aa*sqrt(dot3(pt, pt))))
         dv = pt*invm(:, s)
         dke = dke + mass(s)*dot3(dv, v(:, s) + dv)
         v(:, s) = v(:, s) + dv; u(:, s) = u(:, s) + dt*dv
         do k = 1, 3
            nd = c%ms%tri(k, f_)
            dv = -w(k)*pt*invm(:, nd)
            dke = dke + mass(nd)*dot3(dv, v(:, nd) + dv)
            v(:, nd) = v(:, nd) + dv; u(:, nd) = u(:, nd) + dt*dv
         end do
      end do
   end subroutine contact_kinematic

   !> Penalty normal contact (forces added to fc), from the detection.
   subroutine contact_forces(c, x, v, mass, dt, fc, ework, nact)
      type(contact_t), intent(inout) :: c
      real(dp), intent(in)    :: x(3, *), v(3, *), mass(:), dt
      real(dp), intent(inout) :: fc(3, *), ework
      integer,  intent(out)   :: nact
      real(dp) :: g, mp, ms, meff, k, damp, vrel(3), vn, fn, ftv(3), ftn, f(3), vp(3), w(3), n(3)
      integer :: i, s, kk, nd, f_, nrel, ii
      real(dp) :: h, d
      nact = 0; nrel = 0
      if (dt <= 0.0_dp) return
      !$omp parallel do schedule(dynamic, 256) default(shared) &
      !$omp private(i, ii, s, f_, w, n, g, ms, mp, vp, kk, nd, meff, k, damp, vrel, vn, fn, ftv, ftn, f, h, d) &
      !$omp reduction(+:ework, nact, nrel)
      do ii = 1, merge(c%ncand, c%ns, c%ncand >= 0)
         i = ii
         if (c%ncand >= 0) i = c%cand(ii)
         f_ = c%cf(i)
         c%nactive(i) = 0
         c%fw(:, i) = 0
         if (f_ == 0) then
            c%ft(:, i) = 0; cycle
         end if
         s = c%ss%snodes(i); w = c%cw(:, i); n = c%cn(:, i); g = c%cg(i)
         ms = mass(s)
         mp = 0; vp = 0
         do kk = 1, 3
            nd = c%ms%tri(kk, f_)
            mp = mp + w(kk)*mass(nd)
            vp = vp + w(kk)*v(:, nd)
         end do
         meff = ms*mp/max(ms + mp, tiny(1.0_dp))
         k = c%kfac*meff/(max(dt, c%dtn)**2)  ! stiffness set by the nominal time step (stable)
         damp = 2.0_dp*c%xi*sqrt(k*meff)
         vrel = v(:, s) - vp
         vn = dot3(vrel, n)
         if (g < 0.0_dp) then
            h = tri_size(x(:, c%ms%tri(1, f_)), x(:, c%ms%tri(2, f_)), x(:, c%ms%tri(3, f_)))
            d = pen_correction(c, g, vn, dt, h, c%exc_rate)
            if (d <= 0.0_dp) then
               nrel = nrel + 1; c%ft(:, i) = 0; cycle
            end if
            g = -d
         end if
         fn = max(k*(-g) - damp*min(vn, 0.0_dp), 0.0_dp)
         ftv = c%ft(:, i) - dot3(c%ft(:, i), n)*n
         ftv = ftv - c%ktfac*meff/dt*(vrel - vn*n)
         ftn = sqrt(dot3(ftv, ftv))
         if (ftn > c%mu*fn .and. ftn > 0.0_dp) ftv = ftv*(c%mu*fn/ftn)
         c%ft(:, i) = ftv
         c%nactive(i) = 1
         nact = nact + 1
         f = fn*n + ftv
         !$omp atomic update
         fc(1, s) = fc(1, s) + f(1)
         !$omp atomic update
         fc(2, s) = fc(2, s) + f(2)
         !$omp atomic update
         fc(3, s) = fc(3, s) + f(3)
         do kk = 1, 3
            nd = c%ms%tri(kk, f_)
            !$omp atomic update
            fc(1, nd) = fc(1, nd) - w(kk)*f(1)
            !$omp atomic update
            fc(2, nd) = fc(2, nd) - w(kk)*f(2)
            !$omp atomic update
            fc(3, nd) = fc(3, nd) - w(kk)*f(3)
         end do
         c%fw(:, i) = f
      end do
      !$omp end parallel do
      c%nrel = nrel
      c%fw_on = .true.
   end subroutine contact_forces

   !> Work of the penalty forces of the step: f(t_n) . v_rel^{n+1/2} dt, with the updated velocities (same time level as
   !> the actual displacement; v^{n-1/2} strongly overestimates the work of a stiff spring, to the point of distorting
   !> the energy balance).
   subroutine contact_pen_work(c, v, dt, ework)
      type(contact_t), intent(inout) :: c
      real(dp), intent(in)    :: v(3, *), dt
      real(dp), intent(inout) :: ework
      integer  :: i, ii, s, kk, f_
      real(dp) :: vrel(3), ew
      if (.not. c%fw_on) return
      c%fw_on = .false.
      ew = 0
      !$omp parallel do schedule(static) private(i, s, f_, vrel, kk) reduction(+:ew)
      do ii = 1, merge(c%ncand, c%ns, c%ncand >= 0)
         i = ii
         if (c%ncand >= 0) i = c%cand(ii)
         if (c%nactive(i) == 0) cycle
         f_ = c%cf(i)
         if (f_ == 0) cycle
         s = c%ss%snodes(i)
         vrel = v(:, s)
         do kk = 1, 3
            vrel = vrel - c%cw(kk, i)*v(:, c%ms%tri(kk, f_))
         end do
         ew = ew + dot3(c%fw(:, i), vrel)
      end do
      !$omp end parallel do
      ework = ework - dt*ew
   end subroutine contact_pen_work

end module cobra_contact

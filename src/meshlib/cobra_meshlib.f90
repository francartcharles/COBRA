! Meshing compute kernels (shared library called from Python through ctypes).
!
! Conventions: C-contiguous numpy arrays passed as they are (no copy):
!   nodes (N, 3) float64   -> x(3, n)          connectivities (E, k) int64 -> conn(k, ne), 0-based indices
! All the loops over the elements / points are parallel (OpenMP). The definitions reproduce exactly the numpy fallback
! functions (meshgen.py, model.py, sketch.py, randmesh.py).
module cobra_meshlib
  use iso_c_binding, only: c_int, c_int8_t, c_int64_t, c_double
  implicit none
  private
  integer, parameter :: dp = c_double, ik = c_int64_t

  ! faces of the hexahedra (1-based, standard .inp node numbering) and neighbours of each corner
  integer, parameter :: HF(4, 6) = reshape([1, 4, 3, 2,  5, 6, 7, 8,  1, 2, 6, 5,  2, 3, 7, 6, &
                                            3, 4, 8, 7,  4, 1, 5, 8], [4, 6])
  integer, parameter :: HNB(3, 8) = reshape([2, 4, 5,  3, 1, 6,  4, 2, 7,  1, 3, 8, &
                                             8, 6, 1,  5, 7, 2,  6, 8, 3,  7, 5, 4], [3, 8])

contains

  !> Version number of the library.
  integer(c_int) function cm_version() bind(C, name="cm_version")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_version
    cm_version = 3
  end function cm_version

  !> Number of OpenMP threads available.
  integer(c_int) function cm_threads() bind(C, name="cm_threads")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_threads
    !$ use omp_lib, only: omp_get_max_threads
    cm_threads = 1
    !$ cm_threads = int(omp_get_max_threads(), c_int)
  end function cm_threads

  !> Set the number of OpenMP threads (n <= 0: unchanged).
  subroutine cm_set_threads(n) bind(C, name="cm_set_threads")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_set_threads
    !$ use omp_lib, only: omp_set_num_threads
    integer(c_int), value :: n
    !$ if (n > 0) call omp_set_num_threads(int(n))
    if (.false.) print *, n
  end subroutine cm_set_threads

  !> Determinant of the 3x3 matrix of columns a, b, c.
  pure real(dp) function det3(a, b, c)
    real(dp), intent(in) :: a(3), b(3), c(3)  ! columns
    det3 = a(1) * (b(2) * c(3) - b(3) * c(2)) - a(2) * (b(1) * c(3) - b(3) * c(1)) &
         + a(3) * (b(1) * c(2) - b(2) * c(1))
  end function det3

  ! --------------------------------------------------------------- generator: box
  subroutine cm_box_hex(nx, ny, nz, xs, ys, zs, x, conn) bind(C, name="cm_box_hex")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_box_hex
    integer(ik), value :: nx, ny, nz
    real(dp), intent(in) :: xs(nx + 1), ys(ny + 1), zs(nz + 1)
    real(dp), intent(out) :: x(3, (nx + 1) * (ny + 1) * (nz + 1))
    integer(ik), intent(out) :: conn(8, nx * ny * nz)
    integer(ik) :: i, j, k, n, e, sx, sxy
    sx = nx + 1; sxy = (nx + 1) * (ny + 1)
    !$omp parallel do private(i, j, n) schedule(static)
    do k = 1, nz + 1
      do j = 1, ny + 1
        do i = 1, nx + 1
          n = i + sx * (j - 1) + sxy * (k - 1)
          x(1, n) = xs(i); x(2, n) = ys(j); x(3, n) = zs(k)
        end do
      end do
    end do
    !$omp end parallel do
    !$omp parallel do private(i, j, n, e) schedule(static)
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          e = i + nx * (j - 1) + nx * ny * (k - 1)
          n = (i - 1) + sx * (j - 1) + sxy * (k - 1)  ! 0-based
          conn(1, e) = n;            conn(2, e) = n + 1
          conn(3, e) = n + 1 + sx;   conn(4, e) = n + sx
          conn(5, e) = n + sxy;      conn(6, e) = n + 1 + sxy
          conn(7, e) = n + 1 + sx + sxy; conn(8, e) = n + sx + sxy
        end do
      end do
    end do
    !$omp end parallel do
  end subroutine cm_box_hex

  ! --------------------------------------------------------------- volumes
  subroutine cm_hex_vol_exact(nn, x, ne, conn, vol) bind(C, name="cm_hex_vol_exact")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_hex_vol_exact
    ! exact volume of the trilinear hexahedron: 2 x 2 x 2 Gauss integration of the Jacobian (model.exact_volumes)
    integer(ik), value :: nn, ne
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(8, ne)
    real(dp), intent(out) :: vol(ne)
    real(dp) :: dn(8, 3, 8), xe(3, 8), j(3, 3), g, q(3), s
    real(dp), parameter :: xi(3, 8) = reshape([-1._dp, -1._dp, -1._dp,  1._dp, -1._dp, -1._dp, &
         1._dp, 1._dp, -1._dp,  -1._dp, 1._dp, -1._dp,  -1._dp, -1._dp, 1._dp,  1._dp, -1._dp, 1._dp, &
         1._dp, 1._dp, 1._dp,  -1._dp, 1._dp, 1._dp], [3, 8])
    integer :: a, b, c, ip, k, m, o1, o2
    integer(ik) :: e
    g = 1.0_dp / sqrt(3.0_dp)
    ip = 0
    do a = 1, 2
      do b = 1, 2
        do c = 1, 2
          ip = ip + 1
          q = [merge(-g, g, a == 1), merge(-g, g, b == 1), merge(-g, g, c == 1)]
          do k = 1, 3
            o1 = merge(2, 1, k == 1); o2 = merge(2, 3, k == 3)
            if (k == 2) then; o1 = 1; o2 = 3; end if
            do m = 1, 8
              dn(m, k, ip) = xi(k, m) * (1 + xi(o1, m) * q(o1)) * (1 + xi(o2, m) * q(o2)) / 8.0_dp
            end do
          end do
        end do
      end do
    end do
    !$omp parallel do private(xe, j, s, ip, k, m) schedule(static)
    do e = 1, ne
      do m = 1, 8
        xe(:, m) = x(:, conn(m, e) + 1)
      end do
      s = 0.0_dp
      do ip = 1, 8
        do k = 1, 3
          j(:, k) = 0.0_dp
          do m = 1, 8
            j(:, k) = j(:, k) + xe(:, m) * dn(m, k, ip)
          end do
        end do
        s = s + det3(j(:, 1), j(:, 2), j(:, 3))
      end do
      vol(e) = s
    end do
    !$omp end parallel do
  end subroutine cm_hex_vol_exact

  !> Signed volumes of the hexahedra (faces triangulated around their centre).
  subroutine cm_hex_vol_tri(nn, x, ne, conn, vol) bind(C, name="cm_hex_vol_tri")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_hex_vol_tri
    ! volume of the hexahedra, faces triangulated around their centre (sketch.hex_volumes, meshgen._hex_volume)
    integer(ik), value :: nn, ne
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(8, ne)
    real(dp), intent(out) :: vol(ne)
    real(dp) :: xe(3, 8), cc(3), fc(3), u(3), w(3), cr(3), v
    integer :: f, k, m, ia, ib
    integer(ik) :: e
    !$omp parallel do private(xe, cc, fc, u, w, cr, v, f, k, m, ia, ib) schedule(static)
    do e = 1, ne
      do m = 1, 8
        xe(:, m) = x(:, conn(m, e) + 1)
      end do
      cc = sum(xe, dim=2) / 8.0_dp
      v = 0.0_dp
      do f = 1, 6
        fc = 0.25_dp * (xe(:, HF(1, f)) + xe(:, HF(2, f)) + xe(:, HF(3, f)) + xe(:, HF(4, f)))
        do k = 1, 4
          ia = HF(k, f); ib = HF(mod(k, 4) + 1, f)
          u = xe(:, ia) - cc; w = fc - cc
          cr = [u(2) * w(3) - u(3) * w(2), u(3) * w(1) - u(1) * w(3), u(1) * w(2) - u(2) * w(1)]
          v = v - dot_product(xe(:, ib) - cc, cr) / 6.0_dp
        end do
      end do
      vol(e) = v
    end do
    !$omp end parallel do
  end subroutine cm_hex_vol_tri

  !> One-point signed volumes of the hexahedra.
  subroutine cm_hex_vol_1pt(nn, x, ne, conn, vol) bind(C, name="cm_hex_vol_1pt")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_hex_vol_1pt
    ! one-point volume (8 det J(0)), model.element_volumes
    integer(ik), value :: nn, ne
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(8, ne)
    real(dp), intent(out) :: vol(ne)
    real(dp) :: xe(3, 8), j(3, 3)
    real(dp), parameter :: xi(3, 8) = reshape([-1._dp, -1._dp, -1._dp,  1._dp, -1._dp, -1._dp, &
         1._dp, 1._dp, -1._dp,  -1._dp, 1._dp, -1._dp,  -1._dp, -1._dp, 1._dp,  1._dp, -1._dp, 1._dp, &
         1._dp, 1._dp, 1._dp,  -1._dp, 1._dp, 1._dp], [3, 8])
    integer :: k, m
    integer(ik) :: e
    !$omp parallel do private(xe, j, k, m) schedule(static)
    do e = 1, ne
      do m = 1, 8
        xe(:, m) = x(:, conn(m, e) + 1)
      end do
      do k = 1, 3
        j(:, k) = 0.0_dp
        do m = 1, 8
          j(:, k) = j(:, k) + xe(:, m) * xi(k, m) / 8.0_dp
        end do
      end do
      vol(e) = 8.0_dp * det3(j(:, 1), j(:, 2), j(:, 3))
    end do
    !$omp end parallel do
  end subroutine cm_hex_vol_1pt

  !> Signed volumes of the tetrahedra.
  subroutine cm_tet_vol(nn, x, ne, conn, vol) bind(C, name="cm_tet_vol")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_tet_vol
    integer(ik), value :: nn, ne
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(4, ne)
    real(dp), intent(out) :: vol(ne)
    real(dp) :: a(3)
    integer(ik) :: e
    !$omp parallel do private(a) schedule(static)
    do e = 1, ne
      a = x(:, conn(1, e) + 1)
      vol(e) = det3(x(:, conn(2, e) + 1) - a, x(:, conn(3, e) + 1) - a, x(:, conn(4, e) + 1) - a) / 6.0_dp
    end do
    !$omp end parallel do
  end subroutine cm_tet_vol

  ! --------------------------------------------------------------- quality
  subroutine cm_hex_corner_min(nn, x, ne, conn, mode, out) bind(C, name="cm_hex_corner_min")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_hex_corner_min
    ! mode 0: min of the corner Jacobians / their mean (meshgen.hex_corner_ratios(...).min(axis=1))
    ! mode 1: same, 0 if the element has two coincident nodes (meshgen.hex_quality)
    ! mode 2: minimum scaled corner Jacobian (det / product of the lengths, randmesh.scaled_jacobian)
    integer(ik), value :: nn, ne
    integer(c_int), value :: mode
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(8, ne)
    real(dp), intent(out) :: out(ne)
    real(dp) :: xe(3, 8), d(8), e1(3), e2(3), e3(3), mean, ln
    integer :: m, l
    integer(ik) :: e
    logical :: deg
    !$omp parallel do private(xe, d, e1, e2, e3, mean, ln, m, l, deg) schedule(static)
    do e = 1, ne
      do m = 1, 8
        xe(:, m) = x(:, conn(m, e) + 1)
      end do
      do m = 1, 8
        e1 = xe(:, HNB(1, m)) - xe(:, m); e2 = xe(:, HNB(2, m)) - xe(:, m); e3 = xe(:, HNB(3, m)) - xe(:, m)
        d(m) = det3(e1, e2, e3)
        if (mode == 2) then
          ln = norm2(e1) * norm2(e2) * norm2(e3)
          d(m) = d(m) / max(ln, 1e-300_dp)
        end if
      end do
      if (mode == 2) then
        out(e) = minval(d)
      else
        mean = sum(d) / 8.0_dp
        out(e) = minval(d) / max(mean, 1e-300_dp)
        if (mode == 1) then
          deg = .false.
          do m = 1, 7
            do l = m + 1, 8
              if (conn(m, e) == conn(l, e)) deg = .true.
            end do
          end do
          if (deg) out(e) = 0.0_dp
        end if
      end if
    end do
    !$omp end parallel do
  end subroutine cm_hex_corner_min

  !> Quality of the tetrahedra (1: regular).
  subroutine cm_tet_quality(nn, x, ne, conn, q) bind(C, name="cm_tet_quality")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_tet_quality
    ! 6 sqrt(2) V / l_rms^3 (meshgen.tet_quality)
    integer(ik), value :: nn, ne
    real(dp), intent(in) :: x(3, nn)
    integer(ik), intent(in) :: conn(4, ne)
    real(dp), intent(out) :: q(ne)
    real(dp) :: p(3, 4), v, l2
    integer :: m
    integer(ik) :: e
    !$omp parallel do private(p, v, l2, m) schedule(static)
    do e = 1, ne
      do m = 1, 4
        p(:, m) = x(:, conn(m, e) + 1)
      end do
      v = det3(p(:, 2) - p(:, 1), p(:, 3) - p(:, 1), p(:, 4) - p(:, 1)) / 6.0_dp
      l2 = (sum((p(:, 1) - p(:, 2))**2) + sum((p(:, 1) - p(:, 3))**2) + sum((p(:, 1) - p(:, 4))**2) &
          + sum((p(:, 2) - p(:, 3))**2) + sum((p(:, 2) - p(:, 4))**2) + sum((p(:, 3) - p(:, 4))**2)) / 6.0_dp
      q(e) = 6.0_dp * sqrt(2.0_dp) * v / max(l2, 1e-300_dp)**1.5_dp
    end do
    !$omp end parallel do
  end subroutine cm_tet_quality

  ! --------------------------------------------------------------- point location
  subroutine cm_tet_locate(npnt, p, k, idx, nt, tinv, ta, tol, found) bind(C, name="cm_tet_locate")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_tet_locate
    ! point i in one of the candidate tetrahedra idx(:, i) (k nearest, idx >= nt: missing):
    ! lam = tinv(t) (p - ta(t)) >= -tol, sum <= 1 + tol  (randmesh._Domain.inside)
    integer(ik), value :: npnt, k, nt
    real(dp), value :: tol
    real(dp), intent(in) :: p(3, npnt), tinv(3, 3, nt), ta(3, nt)
    integer(ik), intent(in) :: idx(k, npnt)
    integer(c_int8_t), intent(out) :: found(npnt)
    real(dp) :: r(3), lam(3)
    integer(ik) :: i, j, t
    integer :: a
    !$omp parallel do private(r, lam, j, t, a) schedule(dynamic, 1024)
    do i = 1, npnt
      found(i) = 0_c_int8_t
      do j = 1, k
        t = idx(j, i)
        if (t < 0 .or. t >= nt) cycle
        r = p(:, i) - ta(:, t + 1)
        do a = 1, 3  ! numpy: lam_a = sum_b T[t, a, b] r_b
          lam(a) = tinv(1, a, t + 1) * r(1) + tinv(2, a, t + 1) * r(2) + tinv(3, a, t + 1) * r(3)
        end do
        if (all(lam >= -tol) .and. sum(lam) <= 1.0_dp + tol) then
          found(i) = 1_c_int8_t
          exit
        end if
      end do
    end do
    !$omp end parallel do
  end subroutine cm_tet_locate

  ! --------------------------------------------------------------- faces: matching by hashing
  !> Sort the 4 face nodes in increasing order (-1 of a triangle first).
  pure subroutine sort4(a)
    integer(ik), intent(inout) :: a(4)
    integer(ik) :: t
    if (a(1) > a(2)) then; t = a(1); a(1) = a(2); a(2) = t; end if
    if (a(3) > a(4)) then; t = a(3); a(3) = a(4); a(4) = t; end if
    if (a(1) > a(3)) then; t = a(1); a(1) = a(3); a(3) = t; end if
    if (a(2) > a(4)) then; t = a(2); a(2) = a(4); a(4) = t; end if
    if (a(2) > a(3)) then; t = a(2); a(2) = a(3); a(3) = t; end if
  end subroutine sort4

  !> Hash of a sorted face (4 nodes) into [0, tsize).
  pure integer(ik) function hash4(a, tsize)
    integer(ik), intent(in) :: a(4), tsize
    integer(ik), parameter :: p = 2147483629_ik  ! prime < 2**31: no overflow
    integer(ik) :: h
    integer :: k
    h = 1469598103_ik
    do k = 1, 4
      h = mod(h * 1000003_ik + mod(a(k) + 2_ik, p), p)
    end do
    hash4 = mod(h, tsize)
  end function hash4

  !> Distinct faces of a list of faces (hash-table matching).
  subroutine cm_face_match(nf, fn, tsize, inv, first, nu) bind(C, name="cm_face_match")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_face_match
    ! faces fn(4, nf) (-1 in the 4th position: triangle); identical faces = same nodes in any order. Output: nu distinct
    ! faces, first(1:nu) = (0-based) index of their first occurrence (order of appearance), inv(i) = (0-based) number of
    ! the distinct face of the face i. Open-addressing hash table of tsize slots (tsize >= 2 nf advised), sequential.
    integer(ik), value :: nf, tsize
    integer(ik), intent(in) :: fn(4, nf)
    integer(ik), intent(out) :: inv(nf), first(nf), nu
    integer(ik), allocatable :: table(:)
    integer(ik) :: i, j, slot, e, a(4), b(4)
    allocate(table(0:tsize - 1))
    table = 0
    nu = 0
    do i = 1, nf
      a = fn(:, i)
      call sort4(a)
      slot = hash4(a, tsize)
      do
        e = table(slot)
        if (e == 0) then
          nu = nu + 1
          table(slot) = nu
          first(nu) = i - 1
          inv(i) = nu - 1
          exit
        end if
        j = first(e) + 1
        b = fn(:, j)
        call sort4(b)
        if (all(a == b)) then
          inv(i) = e - 1
          exit
        end if
        slot = slot + 1
        if (slot == tsize) slot = 0
      end do
    end do
    deallocate(table)
  end subroutine cm_face_match

  !> Faces of the elements from a face table ftab.
  subroutine cm_elem_faces(ne, npe, conn, nface, nfv, ftab, fn) bind(C, name="cm_elem_faces")
    !DEC$ ATTRIBUTES DLLEXPORT :: cm_elem_faces
    ! faces of the elements: fn(:, (e-1) nface + f) = conn(ftab(1:nfv, f) + 1, e), -1 in the 4th position if nfv = 3
    integer(ik), value :: ne, npe, nface, nfv
    integer(ik), intent(in) :: conn(npe, ne), ftab(nfv, nface)
    integer(ik), intent(out) :: fn(4, nface * ne)
    integer(ik) :: e, f, g, k
    !$omp parallel do private(f, g, k) schedule(static)
    do e = 1, ne
      do f = 1, nface
        g = (e - 1) * nface + f
        do k = 1, nfv
          fn(k, g) = conn(ftab(k, f) + 1, e)
        end do
        if (nfv == 3) fn(4, g) = -1
      end do
    end do
    !$omp end parallel do
  end subroutine cm_elem_faces

end module cobra_meshlib

"""Cartesian grid (voxel) mesh of a volume defined by its closed surface (triangles): hexahedra aligned with
the X, Y, Z axes, of side h.

    nodes, conn, msg = voxel_mesh(surface_nodes, triangles, h, trim=True, element="C3D8R")

A cell is kept when its centre is inside the volume (ray casting along Z, even / odd rule). The grid is
then made manifold (no two cells connected by a single edge or vertex, small isolated pieces removed).
trim=True: the boundary nodes are laid on the surface - along the mean normal of the stair-step boundary,
spread by tangential smoothing, sharp edges and corners of the surface kept -; their displacement is
extended harmonically to a few inner layers; a node whose displacement would make an element worse than
the limits (corner Jacobian quality qmin, face warpage warp_max, characteristic length le_min_rel x h)
backs off, element by element, until all the elements are correct; the row under the boundary is then
smoothed. trim=False: stair-step boundary (exact cubes).
"""
from __future__ import annotations

import numpy as np


def inside_columns(V, T, xs, ys, zs):
    """Mask (nx, ny, nz) of the points (xs[i], ys[j], zs[k]) inside the closed surface (V, T) (vertical rays
    through each (x, y) column, crossings counted with the even / odd rule).
    """
    nx, ny, nz = len(xs), len(ys), len(zs)
    hits = [[[] for _ in range(ny)] for _ in range(nx)]
    X = V[T]                                                  # (nt, 3, 3)
    lo, hi = X.min(axis=1), X.max(axis=1)
    i0 = np.searchsorted(xs, lo[:, 0]); i1 = np.searchsorted(xs, hi[:, 0], side="right")
    j0 = np.searchsorted(ys, lo[:, 1]); j1 = np.searchsorted(ys, hi[:, 1], side="right")
    from . import progress
    todo = np.nonzero((i1 > i0) & (j1 > j0))[0]
    step = max(1, len(todo) // 50)
    for kk, t in enumerate(todo):
        if kk % step == 0:
            progress.report(0.7 * kk / max(len(todo), 1))
        a, b, c = X[t]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-300:
            continue
        gx, gy = np.meshgrid(xs[i0[t]:i1[t]], ys[j0[t]:j1[t]], indexing="ij")
        l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
        l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
        l3 = 1.0 - l1 - l2
        m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not m.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        for ii, jj in zip(*np.nonzero(m)):
            hits[i0[t] + ii][j0[t] + jj].append(z[ii, jj])
    inside = np.zeros((nx, ny, nz), bool)
    for i in range(nx):
        for j in range(ny):
            h = hits[i][j]
            if len(h) < 2:
                continue
            h = np.sort(np.array(h))
            cnt = np.searchsorted(h, zs)                     # crossings below each point
            inside[i, j] = (cnt % 2) == 1
    return inside


def _closest_on_tris(P, A, B, C):
    """Closest points to P on the corresponding triangles (A, B, C) (arrays (n, 3))."""
    ab, ac, ap = B - A, C - A, P - A
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.maximum(va + vb + vc, 1e-300)
    v = vb / den; w = vc / den
    R = A + v[:, None] * ab + w[:, None] * ac                  # inside
    # regions of the vertices and edges
    m = (d1 <= 0) & (d2 <= 0); R[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3); R[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6); R[m] = C[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(np.abs(d1 - d3) > 1e-300, d1 - d3, 1.0)
    R[m] = A[m] + t[m, None] * ab[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(np.abs(d2 - d6) > 1e-300, d2 - d6, 1.0)
    R[m] = A[m] + t[m, None] * ac[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-300, (d4 - d3) + (d5 - d6), 1.0)
    R[m] = B[m] + t[m, None] * (C - B)[m]
    return R


def project_on_surface(P, V, T, k=12):
    """Projection of the points P on the surface (V, T) (the k nearest triangles by their centre)."""
    from scipy.spatial import cKDTree
    cen = V[T].mean(axis=1)
    tree = cKDTree(cen)
    k = min(k, len(T))
    _, idx = tree.query(P, k=k)
    idx = np.atleast_2d(idx)
    if idx.shape[0] != len(P):
        idx = idx.T
    best = np.full(len(P), np.inf)
    out = P.copy()
    for j in range(idx.shape[1]):
        t = T[idx[:, j]]
        R = _closest_on_tris(P, V[t[:, 0]], V[t[:, 1]], V[t[:, 2]])
        d = np.einsum("ij,ij->i", R - P, R - P)
        m = d < best
        best[m] = d[m]; out[m] = R[m]
    return out


def feature_lines(V, T, angle_deg=35.0):
    """Sharp edges of the surface (angle between normals > angle_deg) and sharp vertices (>= 3 sharp edges or
    an end point): (segments (k, 2, 3), vertices (m, 3)).
    """
    e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    own = np.tile(np.arange(len(T)), 3)
    key = np.sort(e, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    key, own = key[o], own[o]
    same = np.all(key[1:] == key[:-1], axis=1)
    a, b = own[:-1][same], own[1:][same]
    x = V[T]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    sharp = np.einsum("ij,ij->i", n[a], n[b]) < np.cos(np.radians(angle_deg))
    E = key[:-1][same][sharp]
    if not len(E):
        return np.zeros((0, 2, 3)), np.zeros((0, 3))
    deg = np.bincount(E.ravel(), minlength=len(V))
    corner = np.nonzero((deg >= 3) | (deg == 1))[0]
    return V[E], V[corner]


def _snap_features(P, target, V, T, h):
    """Targets of the boundary nodes brought onto the sharp edges (closer than 0.6 h) and one node per sharp
    vertex (the nearest, closer than h): edges and corners of the part kept by the trimming.
    """
    S, C = feature_lines(V, T)
    if not len(S):
        return target
    A, B = S[:, 0], S[:, 1]
    d = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
    from scipy.spatial import cKDTree
    mid = cKDTree(0.5 * (A + B))
    rad = float(np.sqrt(L2.max())) * 0.5 + h
    out = target.copy()
    cand = mid.query_ball_point(target, rad)
    for i, js in enumerate(cand):
        if not js:
            continue
        js = np.asarray(js)
        t = np.clip(np.einsum("ij,ij->i", target[i] - A[js], d[js]) / L2[js], 0.0, 1.0)
        Q = A[js] + t[:, None] * d[js]
        dist = np.linalg.norm(Q - target[i], axis=1)
        k = int(np.argmin(dist))
        if dist[k] <= 0.6 * h:
            out[i] = Q[k]
    if len(C):
        tr = cKDTree(P)
        dist, j = tr.query(C)
        for c, dd, jj in zip(C, dist, j):
            if dd <= h:
                out[jj] = c
    return out


def _trim_targets(nodes, faces, bn, V, T, h):
    """Positions on the surface of the boundary nodes of the voxel mesh: along the mean normal of the
    stair-step boundary (inwards or outwards, whichever is nearer; otherwise the closest point), then spread
    by tangential smoothing on the surface, sharp edges and corners kept.
    """
    Fb = faces[:, :4]
    X = nodes
    qn = np.cross(X[Fb[:, 2]] - X[Fb[:, 0]], X[Fb[:, 3]] - X[Fb[:, 1]])
    qn /= np.maximum(np.linalg.norm(qn, axis=1), 1e-300)[:, None]
    vn = np.zeros_like(X)
    for k in range(4):
        np.add.at(vn, Fb[:, k], qn)
    D = vn[bn] / np.maximum(np.linalg.norm(vn[bn], axis=1), 1e-300)[:, None]
    P = X[bn]
    out = ray_surface(P, D, V, T, 1.5 * h)
    back = ray_surface(P, -D, V, T, 1.5 * h)
    df = np.where(np.isfinite(out[:, 0]), np.linalg.norm(out - P, axis=1), np.inf)
    db = np.where(np.isfinite(back[:, 0]), np.linalg.norm(back - P, axis=1), np.inf)
    tgt = np.where((db < df)[:, None], back, out)
    miss = ~np.isfinite(np.minimum(df, db))
    if miss.any():
        tgt[miss] = project_on_surface(P[miss], V, T)
    Y = X.copy()
    Y[bn] = tgt
    Y = _surface_smooth(Y, Fb, V, T, np.zeros(len(Y), bool), iters=3)
    return _snap_features(P, Y[bn], V, T, h)


def _relax_inner(X, conn, bn, qmin=0.1, iters=4, warp_max=None, le_min=None):
    """Inner nodes next to the trimmed boundary smoothed (mean of the neighbours) as long as the minimum
    element quality (corner Jacobian) improves or stays above qmin and the shape limits (warp_max, le_min)
    hold for the elements touched.
    """
    from .meshgen import hex_quality
    nn = len(X)
    e = np.vstack([conn[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                                 (0, 4), (1, 5), (2, 6), (3, 7))])
    e = np.unique(np.sort(e, axis=1), axis=0)
    isb = np.zeros(nn, bool); isb[bn] = True
    near = np.zeros(nn, bool)
    near[e[isb[e[:, 0]], 1]] = True; near[e[isb[e[:, 1]], 0]] = True
    near &= ~isb
    deg = np.bincount(e.ravel(), minlength=nn).astype(float)
    from .meshcheck import shape_ok, shape_ref
    el = np.nonzero(near[conn].any(axis=1))[0]               # elements touched by the smoothing
    c = conn[el]
    q0 = float(hex_quality(X, conn).min())
    ref = shape_ref(X, "C3D8R", c)
    for _ in range(iters):
        acc = np.zeros_like(X)
        np.add.at(acc, e[:, 0], X[e[:, 1]]); np.add.at(acc, e[:, 1], X[e[:, 0]])
        Y = X.copy()
        Y[near] = 0.5 * X[near] + 0.5 * acc[near] / deg[near][:, None]
        q = float(hex_quality(Y, c).min()) if len(c) else q0
        if q < min(q0, qmin) or not shape_ok(Y, "C3D8R", c, qmin, warp_max, le_min, ref=ref).all():
            break
        X, q0 = Y, max(q0, q)
    return X


_ADJ8 = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def _comps8(cells):
    """Groups of the cells of a 2 x 2 x 2 block (bit indices) connected through faces, as bit masks."""
    cells = set(cells)
    out = []
    while cells:
        st = [cells.pop()]; c = {st[0]}
        while st:
            x = st.pop()
            for a, b in _ADJ8:
                y = b if a == x else a if b == x else None
                if y is not None and y in cells:
                    cells.discard(y); c.add(y); st.append(y)
        out.append(sum(1 << q for q in c))
    return out


def _vertex_table():
    """2 x 2 x 2 blocks of cells (bit dx + 2 dy + 4 dz): groups (masks) of the full cells and of the empty
    cells connected through faces; the boundary is non-manifold at the central vertex if there is more than
    one group.
    """
    occ = np.zeros((256, 4), np.uint8); emp = np.zeros((256, 4), np.uint8)
    for code in range(256):
        co = _comps8([q for q in range(8) if code >> q & 1])
        ce = _comps8([q for q in range(8) if not code >> q & 1])
        if len(co) > 1:
            occ[code, :len(co)] = co
        elif len(ce) > 1:
            emp[code, :len(ce)] = ce
    return occ, emp


_VTAB = None
_CELLS8 = [(dx, dy, dz) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]


def _nonmanifold_ops(P, allow_fill):
    """Cells to remove / to fill to suppress the non-manifold edges and vertices of the grid P (no filling on
    the border of the grid).
    """
    occ_t, emp_t = _VTAB
    sh = P.shape
    nb = np.zeros(sh, np.int16)
    for ax in range(3):
        nb += np.roll(P, 1, ax).astype(np.int16) + np.roll(P, -1, ax).astype(np.int16)
    rem = np.zeros(sh, bool)
    fill = np.zeros(sh, bool)
    # edges: two diagonal cells in a plane, the two others empty -> the most isolated one removed
    for a, b in ((0, 1), (0, 2), (1, 2)):
        def win(da, db):
            """Index tuple of the 2 x 2 window shifted by (da, db) in the plane of the axes (a, b)."""
            s_ = [slice(None)] * 3
            s_[a] = slice(da, sh[a] - 1 + da)
            s_[b] = slice(db, sh[b] - 1 + db)
            return tuple(s_)
        A, B, C, D = win(0, 0), win(1, 1), win(1, 0), win(0, 1)
        for (X1, X2, Y1, Y2) in ((A, B, C, D), (C, D, A, B)):
            bad = P[X1] & P[X2] & ~P[Y1] & ~P[Y2]
            if bad.any():
                first = nb[X1] <= nb[X2]
                rem[X1] |= bad & first
                rem[X2] |= bad & ~first
    # vertices: 2 x 2 x 2 blocks (smallest full group removed, or smallest empty group filled;
    # on a tie: the least surrounded cell removed, the most surrounded one filled)
    bs = tuple(n - 1 for n in sh)
    code = np.zeros(bs, np.uint8)
    slices = [(slice(dx, sh[0] - 1 + dx), slice(dy, sh[1] - 1 + dy), slice(dz, sh[2] - 1 + dz))
              for dx, dy, dz in _CELLS8]
    for bit, sl in enumerate(slices):
        code |= P[sl].astype(np.uint8) << bit
    for table, is_occ in ((occ_t, True), (emp_t, False)):
        T = table[code]                                    # (bx, by, bz, 4) masks
        where = np.nonzero(T[..., 1] > 0)
        if not len(where[0]):
            continue
        masks = T[where]                                   # (m, 4)
        nbs = np.stack([nb[sl][where] for sl in slices], axis=1)      # (m, 8)
        bits = (masks[:, :, None] >> np.arange(8)[None, None, :]) & 1  # (m, 4, 8)
        size = bits.sum(axis=2).astype(float)
        score = (bits * nbs[:, None, :]).sum(axis=2) / np.maximum(size, 1)
        size[masks == 0] = np.inf
        key = size * 100 + (score if is_occ else -score)
        pick = masks[np.arange(len(masks)), np.argmin(key, axis=1)]
        for bit, sl in enumerate(slices):
            on = (pick >> bit & 1).astype(bool)
            if not on.any():
                continue
            idx = tuple(w[on] + (sl[k].start or 0) for k, w in enumerate(where))
            if is_occ:
                rem[idx] = True
            elif allow_fill:
                fill[idx] = True
            else:                                          # without filling: handled below (a neighbouring full cell removed)
                pass
    if not allow_fill:
        # "pinched empty" vertices: the least surrounded full cell of the block is removed
        T = emp_t[code]
        where = np.nonzero(T[..., 1] > 0)
        if len(where[0]):
            occ_bits = np.stack([P[sl][where] for sl in slices], axis=1)
            nbs = np.stack([nb[sl][where] for sl in slices], axis=1).astype(float)
            nbs[~occ_bits] = np.inf
            j = np.argmin(nbs, axis=1)
            for bit, sl in enumerate(slices):
                on = j == bit
                if on.any():
                    idx = tuple(w[on] + (sl[k].start or 0) for k, w in enumerate(where))
                    rem[idx] = True
    for ax in range(3):
        s0 = [slice(None)] * 3; s0[ax] = 0; fill[tuple(s0)] = False
        s0[ax] = -1; fill[tuple(s0)] = False
    rem &= P
    fill &= ~P & ~rem
    return rem, fill


def clean_voxels(inside, max_iter=60, min_piece=0.2):
    """Voxel grid made manifold: no two cells connected by a single edge or a single vertex (non-manifold
    boundary), small isolated pieces removed (fewer than max(8, min_piece x main piece) cells).
    Removals and fillings first, then removals only (guaranteed convergence). Returns (grid,
    {"removed", "filled", "pieces_dropped", "pieces", "clean"}).
    """
    from scipy import ndimage
    global _VTAB
    if _VTAB is None:
        _VTAB = _vertex_table()
    P = np.pad(np.asarray(inside, bool), 1)
    st = {"removed": 0, "filled": 0, "pieces_dropped": 0, "pieces": 1, "clean": False}
    for it in range(max_iter):
        rem, fill = _nonmanifold_ops(P, allow_fill=it < 8)
        if not rem.any() and not fill.any():
            st["clean"] = True
            break
        P[rem] = False
        P[fill] = True
        st["removed"] += int(rem.sum()); st["filled"] += int(fill.sum())
    lab, n = ndimage.label(P)
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        keep = sizes >= max(8, min_piece * sizes.max())
        keep[np.argmax(sizes)] = True
        st["pieces_dropped"] = int((~keep).sum())
        st["pieces"] = int(keep.sum())
        P &= np.concatenate([[False], keep])[lab]
    return P[1:-1, 1:-1, 1:-1], st


class _Extension:
    """Harmonic inward extension of the displacements of the boundary nodes: the nodes closer than layers
    edges to the boundary move by the mean of the displacements of their neighbours, deeper nodes are fixed -
    the deformation of the trimming is spread over several rows of elements (flat faces, elements not
    flattened). src: nearest boundary node of each node (used to back off when an element is bad).
    """

    def __init__(self, conn, nn, bn, layers):
        """Prepare the extension for the hexahedra conn (nn nodes, boundary nodes bn): graph distances, sources
        and sparse LU factorization of the Laplacian of the free nodes.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import splu
        e = np.vstack([conn[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                                     (0, 4), (1, 5), (2, 6), (3, 7))])
        e = np.unique(np.sort(e, axis=1), axis=0)
        A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                       shape=(nn, nn)).tocsr()
        dist = np.full(nn, np.iinfo(np.int32).max, np.int64)
        src = np.full(nn, -1, np.int64)
        dist[bn] = 0; src[bn] = bn
        front = np.asarray(bn)
        for d in range(1, max(int(layers), 0) + 1):          # breadth-first traversal from the boundary
            nb = A[front].tocoo()
            cand = nb.col
            par = front[nb.row]
            new = dist[cand] > d
            cand, par = cand[new], par[new]
            if not len(cand):
                break
            u, first = np.unique(cand, return_index=True)
            dist[u] = d
            src[u] = src[par[first]]
            front = u
        self.dist, self.src = dist, src
        self.free = np.nonzero((dist >= 1) & (dist < layers))[0]
        self.bn = np.asarray(bn)
        self.nn = nn
        self.solver = None
        if len(self.free):
            Aff = A[self.free][:, self.free]
            self.Afb = A[self.free][:, self.bn]
            deg = np.asarray(A[self.free].sum(axis=1)).ravel()
            from scipy.sparse import diags
            M = (diags(deg) - Aff).tocsc()
            self.solver = splu(M)
        self.moving = np.zeros(nn, bool)
        self.moving[self.bn] = True
        self.moving[self.free] = True

    def __call__(self, Db):
        """Displacements (nn, 3) of all the nodes for the boundary displacements Db (len(bn), 3)."""
        D = np.zeros((self.nn, 3))
        D[self.bn] = Db
        if self.solver is not None:
            rhs = np.asarray(self.Afb @ Db)
            D[self.free] = self.solver.solve(rhs)
        return D


def voxel_mesh(V, T, h, trim=True, element="C3D8R", qmin=0.2, warp_max=20.0, le_min_rel=0.3, clean=True,
               layers=3):
    """Voxel mesh of the closed surface (V, T) with cells of side ~h (see the module): (nodes, conn, message).

    element "C3D4": each hexahedron is split into 24 tetrahedra. clean: make the grid manifold first; layers:
    number of inner rows the trimming displacement is spread over. Raises ValueError when no cell is inside
    the volume or when the grid would be too large.
    """
    V, T = np.asarray(V, float), np.asarray(T, np.int64)
    lo, hi = V.min(axis=0), V.max(axis=0)
    n = np.maximum(1, np.ceil((hi - lo) / h - 1e-9).astype(int))
    if np.prod(n) > 60_000_000:
        raise ValueError(f"voxel mesh: {int(np.prod(n))} cells in the bounding box — element size too small")
    hh = (hi - lo) / n                                        # step adjusted to the bounding box
    eps = 1e-7 * hh * np.array([1.0, 1.3719, 1.7183])         # centres slightly shifted (rays away from the edges)
    xs, ys, zs = (lo[k] + (np.arange(n[k]) + 0.5) * hh[k] + eps[k] for k in range(3))
    inside = inside_columns(V, T, xs, ys, zs)
    if not inside.any():
        raise ValueError("voxel mesh: no cell inside the volume (element size too large?)")
    cl = None
    if clean:                                                 # manifold boundary, isolated pieces removed
        inside, cl = clean_voxels(inside)
        if not inside.any():
            raise ValueError("voxel mesh: no cell left after the clean-up (element size too large?)")
    ci, cj, ck = np.nonzero(inside)
    ny1, nz1 = n[1] + 1, n[2] + 1
    nid = lambda i, j, k: (i * ny1 + j) * nz1 + k            # noqa: E731
    conn = np.column_stack([nid(ci, cj, ck), nid(ci + 1, cj, ck), nid(ci + 1, cj + 1, ck), nid(ci, cj + 1, ck),
                            nid(ci, cj, ck + 1), nid(ci + 1, cj, ck + 1), nid(ci + 1, cj + 1, ck + 1),
                            nid(ci, cj + 1, ck + 1)])
    used = np.unique(conn)
    remap = np.full(int((n[0] + 1) * ny1 * nz1), -1, np.int64); remap[used] = np.arange(used.size)
    I = used // (ny1 * nz1); J = (used // nz1) % ny1; K = used % nz1
    nodes = np.column_stack([lo[0] + I * hh[0], lo[1] + J * hh[1], lo[2] + K * hh[2]])
    conn = remap[conn]
    msg = f"voxel mesh: {conn.shape[0]} hexahedra ({n[0]} × {n[1]} × {n[2]} grid, step {hh.max():.3g} m)"
    if cl and (cl["removed"] or cl["filled"] or cl["pieces_dropped"]):
        msg += (f", clean-up: {cl['removed']} cells removed / {cl['filled']} added (edge or vertex contacts)"
                + (f", {cl['pieces_dropped']} isolated piece(s) dropped" if cl["pieces_dropped"] else ""))
    if trim:
        from .loads import exterior_faces
        faces, _ = exterior_faces([("C3D8R", conn)])
        bn = np.unique(faces[faces >= 0])
        target = _trim_targets(nodes, faces, bn, V, T, float(hh.max()))
        # trimming: boundary displacements extended inwards over "layers" rows (harmonic); an element beyond
        # the limits (inverted corner, warped face, flattened element) makes the most displaced boundary node it
        # depends on back off (/ 2, then zero); guaranteed: the elements still bad stay on the grid
        fac = np.ones(len(bn))
        pos = np.full(len(nodes), -1); pos[bn] = np.arange(len(bn))
        from .meshgen import hex_quality
        from .meshcheck import shape_ok
        dv = target - nodes[bn]
        dlen = np.linalg.norm(dv, axis=1)
        le_min = le_min_rel * float(hh.min()) if le_min_rel else None
        ext = _Extension(conn, len(nodes), bn, max(int(layers), 1))
        eb = np.nonzero(ext.moving[conn].any(axis=1))[0]      # elements that move
        cb = conn[eb]
        srcpos = pos[ext.src]                                 # node -> index (in bn) of its boundary node

        def place(f_):
            """Node positions for the back-off factors f_ of the boundary displacements."""
            return nodes + ext(f_[:, None] * dv)
        for it in range(40):
            X = place(fac)
            bad = ~shape_ok(X, "C3D8R", cb, qmin, warp_max, le_min)
            if not bad.any():
                break
            pc = srcpos[cb[bad]]                               # (nb, 8) source boundary node, -1 otherwise
            dd = np.where(pc >= 0, fac[np.maximum(pc, 0)] * dlen[np.maximum(pc, 0)], -1.0)
            pick = pc[np.arange(len(pc)), np.argmax(dd, axis=1)]
            pick = np.unique(pick[pick >= 0])
            fac[pick] = np.where(fac[pick] < 0.1, 0.0, fac[pick] * 0.5)
        while True:                                           # guarantee: the sources of the elements still bad are
            X = place(fac)                                    # brought back onto the grid
            bad = ~shape_ok(X, "C3D8R", cb, qmin, warp_max, le_min)
            if not bad.any():
                break
            pc = srcpos[cb[bad]].ravel()
            pc = np.unique(pc[pc >= 0])
            if not len(pc) or not (fac[pc] > 0).any():
                # bad element without displaced source: the whole trimming around is cancelled (extreme case)
                near = np.unique(srcpos[cb[bad]])
                near = near[near >= 0]
                if not len(near) or not (fac[near] > 0).any():
                    fac[:] = 0.0
                    X = nodes.copy()
                    break
                fac[near] = 0.0
                continue
            fac[pc] = 0.0
        if (hex_quality(X, conn) > 0).all():
            nodes = _relax_inner(X, conn, bn, qmin, warp_max=warp_max, le_min=le_min)
        else:
            nodes = X

        moved = float(np.mean(fac))
        full = float(np.mean(fac > 0.999))
        msg += (", boundary trimmed onto the surface" if full > 0.999 else
                f", boundary trimmed onto the surface ({full:.0%} of the boundary nodes fully, "
                f"mean {moved:.0%})")
    if element == "C3D4":
        from .meshgen import hex_to_tet24
        nodes, conn = hex_to_tet24(nodes, conn)
    return nodes, conn, msg


# --------------------------------------------------------------------------
# Trimming tools: ray casting, smoothing on the surface
# --------------------------------------------------------------------------
def ray_surface(P, D, V, T, rmax, k=32):
    """First point of the surface (V, T) on the half-lines P + t D (0 < t <= rmax), NaN otherwise (candidate
    triangles: the k nearest to the middle of the search segment; vectorized computation).
    """
    from scipy.spatial import cKDTree
    X = V[T]
    tree = cKDTree(X.mean(axis=1))
    k = min(k, len(T))
    out = np.full_like(P, np.nan)
    for s0 in range(0, len(P), 20000):
        p, dv = P[s0:s0 + 20000], D[s0:s0 + 20000]
        _, js = tree.query(p + 0.5 * rmax * dv, k=k)
        js = np.asarray(js).reshape(len(p), -1)
        a, b, c = X[js, 0], X[js, 1], X[js, 2]                # (n, k, 3)
        e1, e2 = b - a, c - a
        pv = np.cross(dv[:, None, :], e2)
        det = np.einsum("nkj,nkj->nk", e1, pv)
        ok = np.abs(det) > 1e-30
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = p[:, None, :] - a
        u = np.einsum("nkj,nkj->nk", tv, pv) * inv
        qv = np.cross(tv, e1)
        v = np.einsum("nkj,nj->nk", qv, dv) * inv
        t = np.einsum("nkj,nkj->nk", e2, qv) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0) & (t <= rmax)
        tt = np.where(hit, t, np.inf)
        best = tt.min(axis=1)
        m = np.isfinite(best)
        out[s0:s0 + 20000][m] = p[m] + best[m, None] * dv[m]
    return out


def _surface_smooth(Y, quads, V, T, fixed, iters=6):
    """Nodes of the outer surface: tangential Laplacian smoothing then projection back onto the surface
    (V, T) (nodes spread regularly instead of being bunched together by the projection).
    """
    e = np.vstack([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    nodes = np.unique(quads)
    deg = np.bincount(e.ravel(), minlength=len(Y)).astype(float)
    mov = np.zeros(len(Y), bool); mov[nodes] = True
    mov &= ~fixed
    for _ in range(iters):
        acc = np.zeros_like(Y)
        np.add.at(acc, e[:, 0], Y[e[:, 1]]); np.add.at(acc, e[:, 1], Y[e[:, 0]])
        Z = Y.copy()
        Z[mov] = 0.5 * Y[mov] + 0.5 * acc[mov] / np.maximum(deg[mov], 1)[:, None]
        Z[mov] = project_on_surface(Z[mov], V, T)
        Y = Z
    return Y

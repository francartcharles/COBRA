"""Pre-processing of the interactions: exterior surfaces, projection of the Tie constraints, contact pairs
(read afterwards by src/cobra_contact.f90), point-in-element tests and interpenetration checks.
"""
from __future__ import annotations

import numpy as np

# Faces oriented outwards (standard local numbering)
HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
# 2D elements (nodes counter-clockwise): edges oriented counter-clockwise, outward normal (b - a) x e_z
TRI_EDGES = np.array([[0, 1], [1, 2], [2, 0]])
QUAD_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])


def is_2d_type(etype: str) -> bool:
    """2D continuum element (CPE*, CPS*, CAX*)?"""
    return str(etype)[:3] in ("CPE", "CPS", "CAX")


def edges_2d(etype, conn) -> np.ndarray:
    """Edges of 2D elements as 4-column faces (a, b, -1, -1), counter-clockwise around their element."""
    tab = TRI_EDGES if np.asarray(conn).shape[1] == 3 else QUAD_EDGES
    e = np.asarray(conn, dtype=np.int64)[:, tab].reshape(-1, 2)
    return np.hstack([e, np.full((e.shape[0], 2), -1, np.int64)])


def unique_rows(key):
    """Fast equivalent of np.unique(key, axis=0, return_index, return_inverse, return_counts) for rows of
    integers >= -1 (2 to 4 columns): encoding into two 64-bit integers then lexicographic sort.
    Returns (first, inverse, counts); first = first index of each distinct row (sorted order).
    """
    key = np.asarray(key, dtype=np.int64)
    n, m = key.shape
    if n == 0:
        z = np.zeros(0, np.int64)
        return z, z, z
    k = key + 1
    N = int(k.max()) + 1
    if m > 4 or N > 3_000_000_000:
        _, first, inv, cnt = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
        return first, inv.ravel(), cnt
    k1 = k[:, 0] * N + (k[:, 1] if m > 1 else 0)
    k2 = (k[:, 2] * N + k[:, 3]) if m > 3 else (k[:, 2] if m > 2 else np.zeros(n, np.int64))
    order = np.lexsort((k2, k1))
    a, b = k1[order], k2[order]
    start = np.ones(n, bool)
    start[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    gid = np.cumsum(start) - 1
    inv = np.empty(n, np.int64); inv[order] = gid
    first = order[start]
    cnt = np.diff(np.append(np.nonzero(start)[0], n))
    return first, inv, cnt


def exterior_triangles(blocks) -> np.ndarray:
    """Triangles (outward normal) of the exterior surface of a set of blocks [(etype, conn)]: faces that
    belong to a single element; quadrilaterals split in two.
    """
    tris, quads, segs = [], [], []
    for etype, conn in blocks:
        if etype == "SPH":
            continue
        if is_2d_type(etype):                   # 2D: exterior edges, as degenerate triangles (a, b, b)
            segs.append(edges_2d(etype, conn)[:, :2])
            continue
        if etype == "SURF":                       # surface of a part that is not meshed: its triangles
            tris.append(np.asarray(conn))
            continue
        if etype == "C3D4":
            tris.append(conn[:, TET_FACES].reshape(-1, 3))
        else:
            quads.append(conn[:, HEX_FACES].reshape(-1, 4))
    faces = []          # (sorted key, face) - triangles and quadrilaterals handled separately
    out = []
    for arr in (np.concatenate(tris) if tris else np.zeros((0, 3), np.int64),
                np.concatenate(quads) if quads else np.zeros((0, 4), np.int64)):
        if arr.shape[0] == 0:
            continue
        key = np.sort(arr, axis=1)
        _, inv, cnt = unique_rows(key)
        ext = arr[cnt[inv] == 1]
        if arr.shape[1] == 3:
            out.append(ext)
        else:
            out.append(ext[:, [0, 1, 2]])
            out.append(ext[:, [0, 2, 3]])
    del faces
    if segs:
        e = np.concatenate(segs)
        _, inv, cnt = unique_rows(np.sort(e, axis=1))
        ext = e[cnt[inv] == 1]
        out.append(np.column_stack([ext[:, 0], ext[:, 1], ext[:, 1]]))
    return np.concatenate(out).astype(np.int64) if out else np.zeros((0, 3), np.int64)


def mean_edge_length(nodes, tris) -> float:
    """Mean edge length of a triangulated surface (0 if empty)."""
    if tris.shape[0] == 0:
        return 0.0
    p = nodes[tris]
    e = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
    return float(e.mean())


def closest_points(p, a, b, c):
    """Closest point on triangles (vectorized, Ericson's algorithm).
    p, a, b, c: (n, 3). Returns (q (n, 3), w (n, 3) barycentric coordinates).
    """
    n = p.shape[0]
    q = np.zeros((n, 3)); w = np.zeros((n, 3))
    done = np.zeros(n, bool)
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    m = (d1 <= 0) & (d2 <= 0)
    q[m] = a[m]; w[m] = [1, 0, 0]; done |= m
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    m = ~done & (d3 >= 0) & (d4 <= d3)
    q[m] = b[m]; w[m] = [0, 1, 0]; done |= m
    vc = d1 * d4 - d3 * d2
    m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    v = np.where(m, d1 / np.where(m, d1 - d3, 1.0), 0.0)
    q[m] = a[m] + v[m, None] * ab[m]; w[m] = np.column_stack([1 - v[m], v[m], 0 * v[m]]); done |= m
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    m = ~done & (d6 >= 0) & (d5 <= d6)
    q[m] = c[m]; w[m] = [0, 0, 1]; done |= m
    vb = d5 * d2 - d1 * d6
    m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    ww = np.where(m, d2 / np.where(m, d2 - d6, 1.0), 0.0)
    q[m] = a[m] + ww[m, None] * ac[m]; w[m] = np.column_stack([1 - ww[m], 0 * ww[m], ww[m]]); done |= m
    va = d3 * d6 - d5 * d4
    m = ~done & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    den = np.where(m, (d4 - d3) + (d5 - d6), 1.0)
    ww = np.where(m, (d4 - d3) / den, 0.0)
    q[m] = b[m] + ww[m, None] * (c[m] - b[m]); w[m] = np.column_stack([0 * ww[m], 1 - ww[m], ww[m]]); done |= m
    m = ~done
    den = 1.0 / (va + vb + vc)[m]
    v = vb[m] * den; ww = vc[m] * den
    q[m] = a[m] + ab[m] * v[:, None] + ac[m] * ww[:, None]
    w[m] = np.column_stack([1 - v - ww, v, ww])
    return q, w


def project_on_surface(nodes, slave_ids, tris, max_dist):
    """Projection of nodes on a triangulated surface.
    Returns (facet (n,), w (n, 3), distance (n,)); facet = -1 if nothing closer than max_dist.
    k-d tree search on the facet centres (scipy): any facet closer than max_dist to a node has its centre
    closer than max_dist + r_max (r_max: largest centre-vertex radius); the k nearest centres are tested, k
    being doubled for the nodes where this bound is not reached.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:                                   # fallback: search grid (slow)
        return _project_on_surface_grid(nodes, slave_ids, tris, max_dist)
    ns = len(slave_ids)
    best_f = np.full(ns, -1, dtype=np.int64)
    best_d = np.full(ns, np.inf)
    best_w = np.zeros((ns, 3))
    if ns == 0 or tris.shape[0] == 0:
        return best_f, best_w, best_d
    P = nodes[np.asarray(slave_ids)]
    A, B, C = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    cen = (A + B + C) / 3.0
    rtri = np.sqrt(np.max(np.stack([((A - cen) ** 2).sum(1), ((B - cen) ** 2).sum(1),
                                    ((C - cen) ** 2).sum(1)]), axis=0))
    rmax = float(rtri.max())
    nrm = np.cross(B - A, C - A)
    ln = np.linalg.norm(nrm, axis=1)
    nrm = np.where(ln[:, None] > 0, nrm / np.maximum(ln, 1e-300)[:, None], 0.0)   # degenerate facets: no filtering
    R = float(max_dist) + rmax
    tree = cKDTree(cen)
    todo = np.arange(ns)
    k = min(16, tris.shape[0])
    chunk = max(1, 4_000_000 // max(k, 1))
    while todo.size:
        nxt = []
        for s0 in range(0, todo.size, chunk):
            idx = todo[s0:s0 + chunk]
            try:
                d, ff = tree.query(P[idx], k=k, distance_upper_bound=R, workers=-1)
            except TypeError:                                    # older versions of scipy
                d, ff = tree.query(P[idx], k=k, distance_upper_bound=R)
            d = d.reshape(idx.size, -1); ff = ff.reshape(idx.size, -1)
            valid = np.isfinite(d)
            if k < tris.shape[0]:
                nxt.append(idx[valid[:, -1]])                    # k neighbours all within the bound: widen the search
            ffc = np.where(valid, ff, 0)
            valid &= d - rtri[ffc] <= max_dist                   # facet too far away given its size
            rows, cols = np.nonzero(valid)
            if rows.size:                                        # distance to the plane of the facet
                fi0 = ff[rows, cols]
                hp = np.abs(np.einsum("ij,ij->i", P[idx[rows]] - cen[fi0], nrm[fi0]))
                keep = hp <= max_dist
                rows, cols = rows[keep], cols[keep]
            if rows.size == 0:
                continue
            fi = ff[rows, cols]
            pi = idx[rows]
            q, w = closest_points(P[pi], A[fi], B[fi], C[fi])
            dist = np.linalg.norm(P[pi] - q, axis=1)
            # best candidate per node (at equal distance: nearest centre)
            D = np.full(d.shape, np.inf); D[rows, cols] = dist
            pos = np.full(d.shape, -1, np.int64); pos[rows, cols] = np.arange(rows.size)
            j = np.argmin(D, axis=1)
            r = np.arange(idx.size)
            dm = D[r, j]
            better = dm < best_d[idx]
            sel = pos[r[better], j[better]]
            ii = idx[better]
            best_d[ii] = dm[better]; best_f[ii] = fi[sel]; best_w[ii] = w[sel]
        todo = np.concatenate(nxt) if nxt else np.zeros(0, np.int64)
        if todo.size:
            k = min(2 * k, tris.shape[0])
            chunk = max(1, 4_000_000 // k)
    best_f[best_d > max_dist] = -1
    return best_f, best_w, best_d


def _project_on_surface_grid(nodes, slave_ids, tris, max_dist):
    """Projection on a surface with a uniform search grid (fallback without scipy; same results, slower)."""
    ns = len(slave_ids)
    best_f = np.full(ns, -1, dtype=np.int64)
    best_d = np.full(ns, np.inf)
    best_w = np.zeros((ns, 3))
    if ns == 0 or tris.shape[0] == 0:
        return best_f, best_w, best_d
    P = nodes[np.asarray(slave_ids)]
    A, B, C = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    fmin = np.minimum(np.minimum(A, B), C) - max_dist
    fmax = np.maximum(np.maximum(A, B), C) + max_dist
    cs = max(float(np.mean(np.max(fmax - fmin, axis=1))), 1e-12)
    origin = fmin.min(axis=0)
    # facets -> cells covered by their bounding box
    lo = np.floor((fmin - origin) / cs).astype(np.int64)
    hi = np.floor((fmax - origin) / cs).astype(np.int64)
    cells = {}
    for f in range(tris.shape[0]):
        for ix in range(lo[f, 0], hi[f, 0] + 1):
            for iy in range(lo[f, 1], hi[f, 1] + 1):
                for iz in range(lo[f, 2], hi[f, 2] + 1):
                    cells.setdefault((ix, iy, iz), []).append(f)
    pc = np.floor((P - origin) / cs).astype(np.int64)
    # nodes grouped by cell: one vectorized computation per cell
    groups = {}
    for i, key in enumerate(map(tuple, pc)):
        groups.setdefault(key, []).append(i)
    for key, idx in groups.items():
        cand = cells.get(key)
        if not cand:
            continue
        idx = np.array(idx); cand = np.array(cand)
        ii = np.repeat(idx, cand.size); ff = np.tile(cand, idx.size)
        q, w = closest_points(P[ii], A[ff], B[ff], C[ff])
        d = np.linalg.norm(P[ii] - q, axis=1)
        d = d.reshape(idx.size, cand.size)
        j = np.argmin(d, axis=1)
        dmin = d[np.arange(idx.size), j]
        w = w.reshape(idx.size, cand.size, 3)[np.arange(idx.size), j]
        better = dmin < best_d[idx]
        best_d[idx[better]] = dmin[better]
        best_f[idx[better]] = cand[j[better]]
        best_w[idx[better]] = w[better]
    best_f[best_d > max_dist] = -1
    return best_f, best_w, best_d


def tie_data(nodes, slave_ids, master_tris, tol):
    """Tie constraint: (tied slaves, master nodes (n, 3), w (n, 3), number of nodes left untied)."""
    f, w, _ = project_on_surface(nodes, slave_ids, master_tris, tol)
    ok = f >= 0
    slave = np.asarray(slave_ids)[ok]
    mn = master_tris[f[ok]]
    return slave, mn, w[ok], int((~ok).sum())


def side_faces(blocks, block_ids):
    """All the faces of the elements of the blocks block_ids (list of indices into blocks [(etype, conn)]),
    with their owners. Returns fn (nf, 4) nodes (-1 in 4th position for a triangle), oriented outwards from
    the first owner, and own (nf, 4) = (block, element, block2, element2), -1 if there is no second owner.
    Read by the solver to rebuild the contact surfaces from the active elements (erosion).
    """
    from .meshkern import elem_faces, face_match
    fns, starts, bids, nfes = [], [], [], []
    nf = 0
    for b in block_ids:
        etype, conn = blocks[b]
        if etype == "SPH":                       # particles: no faces
            continue
        if etype == "SURF":                      # surface of a part that is not meshed: one face per triangle
            f = elem_faces(conn, np.array([[0, 1, 2]]))
            fns.append(f); starts.append(nf); bids.append(b); nfes.append(1)
            nf += f.shape[0]
            continue
        if is_2d_type(etype):                    # 2D: edges (a, b, -1, -1)
            f = edges_2d(etype, conn)
            fns.append(f); starts.append(nf); bids.append(b); nfes.append(np.asarray(conn).shape[1])
            nf += f.shape[0]
            continue
        f = elem_faces(conn, TET_FACES if etype == "C3D4" else HEX_FACES)
        fns.append(f); starts.append(nf); bids.append(b); nfes.append(4 if etype == "C3D4" else 6)
        nf += f.shape[0]
    if not fns:
        return np.zeros((0, 4), np.int64), np.zeros((0, 4), np.int64)
    fn = np.concatenate(fns) if len(fns) > 1 else fns[0]
    del fns
    starts, bids, nfes = np.array(starts), np.array(bids), np.array(nfes)

    def owner(g):                                # global face -> (block, element)
        """Global face indices g -> (block index, element index in the block)."""
        k = np.searchsorted(starts, g, side="right") - 1
        return bids[k], (g - starts[k]) // nfes[k]

    first, inv = face_match(fn)                  # compiled kernel (hashing) or numpy sort
    nu = first.size
    own = np.full((nu, 4), -1, dtype=np.int64)
    own[:, 0], own[:, 1] = owner(first)
    second = np.ones(fn.shape[0], bool)
    second[first] = False                    # occurrences other than the first one
    idx = np.nonzero(second)[0]
    del second
    ob, oe = owner(idx)
    own[inv[idx], 2] = ob
    own[inv[idx], 3] = oe
    fn = fn[first]
    # hybrid mesh: square face of a hexahedron covered by two triangles of tetrahedra
    # -> the two triangles become internal (owners: tetrahedron + hexahedron), the square face disappears
    open_ = own[:, 2] < 0
    quads = np.nonzero(open_ & (fn[:, 3] >= 0))[0]
    tris = np.nonzero(open_ & (fn[:, 3] < 0))[0]
    if quads.size and tris.size:
        tkey = {tuple(sorted(fn[t, :3].tolist())): t for t in tris}
        drop = []
        for qf in quads:
            a, b, c, d = fn[qf].tolist()
            for t1, t2 in (((a, b, c), (a, c, d)), ((a, b, d), (b, c, d))):
                k1, k2 = tuple(sorted(t1)), tuple(sorted(t2))
                if k1 in tkey and k2 in tkey:
                    for k in (k1, k2):
                        own[tkey[k], 2:4] = own[qf, 0:2]
                        del tkey[k]
                    drop.append(qf)
                    break
        if drop:
            keep = np.ones(fn.shape[0], bool); keep[drop] = False
            fn, own = fn[keep], own[keep]
    return fn, own


def _tets_of(etype, conn):
    """Tetrahedra of an element block (hexahedra split into 6 tetrahedra; SPH: none)."""
    if etype == "SPH":
        return np.zeros((0, 4), np.int64)
    if etype == "C3D4":
        return conn
    h = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])
    return conn[:, h].reshape(-1, 4)


def points_in_elements(nodes, points, blocks):
    """Mask of the points lying inside at least one element of blocks [(etype, conn)].
    k-d tree search on the centres of the tetrahedra (scipy), otherwise a search grid.
    """
    tets = np.concatenate([_tets_of(et, c) for et, c in blocks]) if blocks else np.zeros((0, 4), np.int64)
    inside = np.zeros(points.shape[0], bool)
    if tets.shape[0] == 0 or points.shape[0] == 0:
        return inside
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return _points_in_elements_grid(nodes, points, tets, inside)
    un = np.unique(np.concatenate([c.ravel() for _, c in blocks]))     # bounding box of the blocks
    lo, hi = nodes[un].min(axis=0), nodes[un].max(axis=0)
    span = float(np.max(hi - lo)) or 1.0
    cand = np.nonzero(np.all((points >= lo - 1e-9 * span) & (points <= hi + 1e-9 * span), axis=1))[0]
    if cand.size == 0:
        return inside
    T = nodes[tets]                                        # (nt, 4, 3)
    cen = T.mean(axis=1)
    rt = np.sqrt(((T - cen[:, None, :]) ** 2).sum(axis=2).max(axis=1))
    R = float(rt.max()) * (1 + 1e-9) + 1e-12 * span
    v = np.einsum("ij,ij->i", T[:, 1] - T[:, 0], np.cross(T[:, 2] - T[:, 0], T[:, 3] - T[:, 0]))
    tree = cKDTree(cen)
    todo = cand
    k = min(8, tets.shape[0])

    def vol(p0, p1, p2, p3):
        """Six times the signed volume of the tetrahedra (p0, p1, p2, p3) (row-wise)."""
        return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))

    while todo.size:
        nxt = []
        chunk = max(1, 2_000_000 // k)
        for s0 in range(0, todo.size, chunk):
            idx = todo[s0:s0 + chunk]
            try:
                d, ff = tree.query(points[idx], k=k, distance_upper_bound=R, workers=-1)
            except TypeError:
                d, ff = tree.query(points[idx], k=k, distance_upper_bound=R)
            d = d.reshape(idx.size, -1); ff = ff.reshape(idx.size, -1)
            valid = np.isfinite(d)
            ffc = np.where(valid, ff, 0)
            valid &= d <= rt[ffc] * (1 + 1e-9) + 1e-12 * span
            rows, cols = np.nonzero(valid)
            if rows.size:
                t = ff[rows, cols]
                P = points[idx[rows]]
                a, b, c, e = T[t, 0], T[t, 1], T[t, 2], T[t, 3]
                vt = v[t]
                tol = -1e-10 * np.abs(vt)
                sg = np.sign(vt)
                ok = ((vol(P, b, c, e) * sg >= tol) & (vol(a, P, c, e) * sg >= tol) &
                      (vol(a, b, P, e) * sg >= tol) & (vol(a, b, c, P) * sg >= tol) & (np.abs(vt) > 0))
                inside[idx[rows[ok]]] = True
            if k < tets.shape[0]:
                sat = np.isfinite(d[:, -1]) & ~inside[idx]
                nxt.append(idx[sat])
        todo = np.concatenate(nxt) if nxt else np.zeros(0, np.int64)
        k = min(2 * k, tets.shape[0])
    return inside


def _points_in_elements_grid(nodes, points, tets, inside):
    """Point-in-element test with a uniform search grid (fallback without scipy)."""
    T = nodes[tets]
    tmin, tmax = T.min(axis=1), T.max(axis=1)
    cs = max(float(np.mean(np.max(tmax - tmin, axis=1))), 1e-12)
    origin = tmin.min(axis=0)
    lo = np.floor((tmin - origin) / cs).astype(np.int64)
    hi = np.floor((tmax - origin) / cs).astype(np.int64)
    cells = {}
    for t in range(tets.shape[0]):
        for ix in range(lo[t, 0], hi[t, 0] + 1):
            for iy in range(lo[t, 1], hi[t, 1] + 1):
                for iz in range(lo[t, 2], hi[t, 2] + 1):
                    cells.setdefault((ix, iy, iz), []).append(t)
    pc = np.floor((points - origin) / cs).astype(np.int64)
    groups = {}
    for i, key in enumerate(map(tuple, pc)):
        if key in cells:
            groups.setdefault(key, []).append(i)
    for key, idx in groups.items():
        idx = np.array(idx); cand = np.array(cells[key])
        P = points[idx][:, None, :]
        a, b, c, d = (T[cand, k][None, :, :] for k in range(4))

        def vol(p0, p1, p2, p3):
            """Six times the signed volume of the tetrahedra (broadcast over the last axis)."""
            return np.einsum("...i,...i->...", p1 - p0, np.cross(p2 - p0, p3 - p0))
        v = vol(a, b, c, d)
        tol = -1e-10 * np.abs(v)
        s = np.sign(v)
        ok = ((vol(P, b, c, d) * s >= tol) & (vol(a, P, c, d) * s >= tol) &
              (vol(a, b, P, d) * s >= tol) & (vol(a, b, c, P) * s >= tol) & (np.abs(v) > 0))
        inside[idx] |= ok.any(axis=1)
    return inside


def node_normals(nodes, tris, ids):
    """Outward normals (area-weighted averages) of the nodes ids of a triangulated surface."""
    nrm = np.cross(nodes[tris[:, 1]] - nodes[tris[:, 0]], nodes[tris[:, 2]] - nodes[tris[:, 0]])
    acc = np.zeros((nodes.shape[0], 3))
    for k in range(3):
        np.add.at(acc, tris[:, k], nrm)
    out = acc[ids]
    n = np.linalg.norm(out, axis=1)
    out[n > 0] /= n[n > 0, None]
    return out


def interpenetration(nodes, blocks_a, blocks_b, return_nodes=False):
    """Surface nodes of A lying inside the volume of B: (number, maximum depth[, nodes]).
    The depth is measured to the face of B that faces the surface of A (as in the solver).
    """
    tris_a = exterior_triangles(blocks_a)
    sn = np.unique(tris_a)
    inside = points_in_elements(nodes, nodes[sn], blocks_b)
    if not inside.any():
        return (0, 0.0, np.zeros(0, np.int64)) if return_nodes else (0, 0.0)
    ids = sn[inside]
    tris_b = exterior_triangles(blocks_b)
    nb = np.cross(nodes[tris_b[:, 1]] - nodes[tris_b[:, 0]], nodes[tris_b[:, 2]] - nodes[tris_b[:, 0]])
    nb /= np.maximum(np.linalg.norm(nb, axis=1), 1e-300)[:, None]
    na = node_normals(nodes, tris_a, ids)
    A, B, C = nodes[tris_b[:, 0]], nodes[tris_b[:, 1]], nodes[tris_b[:, 2]]
    depth = np.zeros(ids.size)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    if cKDTree is None or tris_b.shape[0] <= 64:
        for i, s in enumerate(ids):
            P = np.repeat(nodes[s][None], tris_b.shape[0], axis=0)
            q, _ = closest_points(P, A, B, C)
            d = np.linalg.norm(P - q, axis=1)
            facing = nb @ na[i] < 0.1
            depth[i] = d[facing].min() if facing.any() else d.min()
    else:                                    # candidate faces: the 32 nearest centres
        k = 32
        _, ff = cKDTree((A + B + C) / 3.0).query(nodes[ids], k=k)
        P = np.repeat(nodes[ids], k, axis=0)
        f = ff.ravel()
        q, _ = closest_points(P, A[f], B[f], C[f])
        d = np.linalg.norm(P - q, axis=1).reshape(ids.size, k)
        facing = (np.einsum("ij,ij->i", nb[f], np.repeat(na, k, axis=0)) < 0.1).reshape(ids.size, k)
        df = np.where(facing, d, np.inf).min(axis=1)
        depth = np.where(np.isfinite(df), df, d.min(axis=1))
    out = (int(ids.size), float(depth.max()))
    return out + (ids,) if return_nodes else out

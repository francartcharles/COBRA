"""Batch meshing of a set of fragments (assembly of pieces) imported as surfaces (STL, PLY, VTK, VTU), then
separation of the fragments that overlap.

    res = batch_mesh(paths, opts, progress=cb, cancel=event)
    res -> {"fragments": [{"name", "nodes", "etype", "conn", "h", "status"}], "log": [...], "stats": {...}}

1) Element size adapted to each fragment: h = (largest dimension) / divisions - or (volume / target number of
   elements)^(1/3) -, bounded by [h_min, h_max]: nearly constant size (explicit time step).
2) Meshing of each fragment (parallel processes):
   "voxel"      : Cartesian grid of hexahedra; trim: boundary nodes brought back onto the original surface
                  (without inverting any element) - smooth surfaces instead of the steps of the voxelisation;
   "free_hex"   : free Gmsh tetrahedra split into 4 hexahedra (C3D8R), faithful surface (falls back on
                  trimmed voxels when Gmsh refuses the surface);
   "free_tet"   : free Gmsh tetrahedra (C3D4);
   "random"     : random Delaunay (without Gmsh) on the voxel background.
   Fragment smaller than an element: size divided by 2 (6 times at most).
3) Separation of the fragments (instead of only "peeling" elements, which enlarges the voids): at each pass,
   every boundary node of a fragment closer than "gap" to the surface of a neighbour (or inside it) is moved by
   half of the defect along the direction that takes it away from that neighbour (the neighbour does the other
   half); the nearby interior nodes follow (smoothing), and a move that would invert or spoil an element is
   reduced. Option "close": the voids smaller than close_gap are closed down to "gap" in the same way (more
   realistic contact). Passes are repeated until no node is in defect any more.
4) What is left: final settling (shallow penetrations brought back just outside the neighbour, the neighbour
   indented locally), then peeling of the elements with a node (or centre) inside a neighbour - for a mutual
   overlap the smaller fragment gives up the common zone - and topological clean-up (edge-only contacts,
   detached pieces).
5) Final check: elements beyond the error limits of the mesh analysis (meshcheck) are removed.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

METHODS = {"voxel": "Voxels (Cartesian C3D8R), boundary trimmed onto the surface (smooth)",
           "voxel_step": "Voxels (Cartesian C3D8R), stepped boundary (as the original scripts)",
           "free_hex": "Free mesh C3D8R (Gmsh tetrahedra split into 4 hexahedra)",
           "free_tet": "Free mesh C3D4 (Gmsh tetrahedra)",
           "random": "Random Delaunay (no Gmsh), C3D8R"}

DEFAULTS = {"scale": 1.0, "method": "voxel", "sizing": "divisions", "divisions": 35, "n_elements": 20000, "h_min": 0.0,
            "h_max": 0.0, "gap": 0.0, "gap_rel": 0.05, "close_gap_rel": 0.0, "passes": 12, "peel": True,
            "workers": 0, "element_quality": 0.1, "trim_quality": 0.2, "max_warp": 20.0, "min_le_rel": 0.3, "final_check": True, "free_fallback": True}


class Cancelled(Exception):
    """Raised when the user cancels the batch meshing."""
    pass


# --------------------------------------------------------------------------
# 1-2) Meshing of one fragment
# --------------------------------------------------------------------------
def fragment_size(V, T, opts):
    """Element size h of a fragment (surface V, T) from the sizing options (divisions or target number of
    elements), bounded by h_min / h_max.
    """
    lo, hi = V.min(axis=0), V.max(axis=0)
    L = float(np.max(hi - lo))
    if opts.get("sizing") == "volume":
        x = V[T]
        vol = abs(float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0))
        h = (vol / max(int(opts.get("n_elements", 20000)), 1)) ** (1.0 / 3.0)
    else:
        h = L / max(float(opts.get("divisions", 35)), 1.0)
    if float(opts.get("h_min") or 0) > 0:
        h = max(h, float(opts["h_min"]))
    if float(opts.get("h_max") or 0) > 0:
        h = min(h, float(opts["h_max"]))
    return h


def mesh_fragment(path, opts):
    """(name, nodes, type, connectivity, h, message) of a fragment - function run in a worker process."""
    from .surface_io import read_surface
    name = Path(path).stem
    V, T = read_surface(path)
    V = V * float(opts.get("scale", 1.0))                 # file units -> m
    h = fragment_size(V, T, opts)
    method = opts.get("method", "voxel")
    last = None
    for _ in range(7):                                    # fragment smaller than an element: h / 2 (6 times)
        try:
            if method in ("voxel", "voxel_step", "random"):
                from .voxel import voxel_mesh
                X, conn, msg = voxel_mesh(V, T, h, trim=method != "voxel_step", element="C3D8R",
                                          qmin=float(opts.get("trim_quality", 0.2)),
                                          warp_max=float(opts.get("max_warp", 20.0)),
                                          le_min_rel=float(opts.get("min_le_rel", 0.3)))
                et = "C3D8R"
                if method == "random":
                    from .randmesh import random_mesh_domain
                    X, conn, msg = random_mesh_domain(X, [("C3D8R", conn)], h, 0, "C3D8R")
            else:
                et = "C3D8R" if method == "free_hex" else "C3D4"
                try:
                    X, conn, msg = _free_mesh(V, T, h, et)
                except Exception as exc:  # noqa: BLE001 (Gmsh: surface refused)
                    if not opts.get("free_fallback", True):
                        raise
                    from .voxel import voxel_mesh
                    X, conn, msg = voxel_mesh(V, T, h, trim=True, element="C3D8R",
                                              qmin=float(opts.get("trim_quality", 0.2)),
                                              warp_max=float(opts.get("max_warp", 20.0)),
                                              le_min_rel=float(opts.get("min_le_rel", 0.3)))
                    et = "C3D8R"
                    msg = f"free mesh failed ({_short(exc)}): trimmed voxels used — {msg}"
            if len(conn):
                return name, X, et, conn, h, msg
        except ValueError as exc:                        # no cell: fragment smaller than an element
            last = exc
        h *= 0.5
    raise ValueError(f"{name}: no element ({last})")


def _short(exc, n=160):
    """One-line text of an exception, truncated to n characters."""
    t = " ".join(str(exc).split())
    return t if len(t) <= n else t[:n] + "…"


def _free_mesh(V, T, h, et):
    """Free Gmsh mesh of a fragment, in order: repaired and remeshed surface (sharp edges kept), then the surface
    of the file kept as it is (without reparametrisation: surfaces that Gmsh cannot parametrise). Raises the
    error of the last attempt.
    """
    from .remesh import _gmsh_free
    from .surface_io import repair_surface
    Vr, Tr, rep = repair_surface(V, T)
    notes = []
    if rep["walls"]:
        notes.append(f"{rep['walls']} doubled triangles removed")
    if rep["nonmanifold"] or rep["open"]:
        notes.append(f"surface: {rep['nonmanifold']} non-manifold / {rep['open']} open edges")
    errs = []
    for keep in (False, True):
        try:
            X, bl = _gmsh_free(Vr, Tr, h, et, keep_surface=keep)
            conn = bl[0][1]
            if len(conn):
                how = "surface of the file kept" if keep else "surface remeshed"
                if errs:
                    how += f" (remeshed surface refused: {errs[0]})"
                return X, conn, f"free mesh: {len(conn)} {et}, {how}" + (f"; {', '.join(notes)}" if notes else "")
            errs.append("no element")
        except Exception as exc:  # noqa: BLE001
            errs.append(_short(exc, 100))
    raise RuntimeError("; ".join(errs) + (f" [{', '.join(notes)}]" if notes else ""))


def _mesh_one(args):
    """mesh_fragment that never raises (failure reported in the message)."""
    path, opts = args
    try:
        return mesh_fragment(path, opts)
    except Exception as exc:  # noqa: BLE001
        return Path(path).stem, None, None, None, 0.0, f"FAILED: {exc}"


# --------------------------------------------------------------------------
# 3) Separation
# --------------------------------------------------------------------------
_HEX_F = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
_TET_F = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def boundary_triangles(et, conn):
    """Boundary triangles (outward normal) of a C3D8R / C3D4 block (quadrangles split into two triangles)."""
    if et == "C3D4":
        F = conn[:, _TET_F].reshape(-1, 3)
        key = np.sort(F, axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return F[cnt[inv.ravel()] == 1]
    F = conn[:, _HEX_F].reshape(-1, 4)
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    Q = F[cnt[inv.ravel()] == 1]
    return np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def element_quality(X, et, conn):
    """Element quality: corner Jacobian relative to the mean Jacobian (hexahedra), 6 sqrt(2) V / l^3 (tetrahedra)."""
    from .meshgen import hex_quality, tet_quality
    return hex_quality(X, conn) if et == "C3D8R" else tet_quality(X, conn)


def winding(P, V, T, chunk=2_000_000):
    """Winding number of the points P with respect to the closed surface (V, T) (~ 1 inside, 0 outside)."""
    out = np.zeros(len(P))
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    step = max(1, chunk // max(len(T), 1))
    for s in range(0, len(P), step):
        p = P[s:s + step, None, :]
        a, b, c = A[None] - p, B[None] - p, C[None] - p
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("pij,pij->pi", a, np.cross(b, c))
        div = la * lb * lc + np.einsum("pij,pij->pi", a, b) * lc + np.einsum("pij,pij->pi", a, c) * lb \
            + np.einsum("pij,pij->pi", b, c) * la
        out[s:s + step] = np.sum(2.0 * np.arctan2(det, div), axis=1) / (4.0 * math.pi)
    return out


def local_inside(P, V, T, tree, k=24):
    """Are the points P inside the closed surface (V, T)? Sign of the solid angle under which they see the k
    nearest triangles (positive inside, outward normals): exact near the surface, fast (independent of the
    total number of triangles).
    """
    k = min(k, len(T))
    _, idx = tree.query(P, k=k)
    idx = np.asarray(idx).reshape(len(P), -1)
    t = T[idx]                                              # (n, k, 3)
    a, b, c = V[t[..., 0]] - P[:, None], V[t[..., 1]] - P[:, None], V[t[..., 2]] - P[:, None]
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    det = np.einsum("pij,pij->pi", a, np.cross(b, c))
    div = la * lb * lc + np.einsum("pij,pij->pi", a, b) * lc + np.einsum("pij,pij->pi", a, c) * lb \
        + np.einsum("pij,pij->pi", b, c) * la
    return np.sum(np.arctan2(det, div), axis=1) > 0


def closest(P, V, T, tree, k=8):
    """(closest points, distances, triangles) of P on the surface (V, T) (tree of the triangle centres) - the k
    candidate triangles of all the points processed in a single vectorised computation.
    """
    from .voxel import _closest_on_tris
    k = min(k, len(T))
    _, idx = tree.query(P, k=k)
    idx = np.asarray(idx).reshape(len(P), -1)
    t = T[idx]                                             # (n, k, 3)
    n_, k_ = idx.shape
    Pr = np.repeat(P, k_, axis=0)
    R = _closest_on_tris(Pr, V[t[..., 0]].reshape(-1, 3), V[t[..., 1]].reshape(-1, 3), V[t[..., 2]].reshape(-1, 3))
    d = np.linalg.norm(R - Pr, axis=1).reshape(n_, k_)
    j = np.argmin(d, axis=1)
    r = np.arange(n_)
    return R.reshape(n_, k_, 3)[r, j], d[r, j], idx[r, j]


class _Frag:
    """Working copy of a fragment for the separation: nodes (moved in place), connectivity, size h, and its
    boundary (triangles, nodes, edges, normals, bounding box, tree) refreshed by refresh().
    """
    def __init__(self, f):
        """Working copy of the fragment dict f (nodes, element type, connectivity, size h)."""
        self.f = f
        self.X = f["nodes"]
        self.et, self.conn = f["etype"], f["conn"]
        self.h = float(f["h"])

    def refresh(self):
        """Update the boundary data after the nodes moved (topology recomputed only when conn changed)."""
        from scipy.spatial import cKDTree
        if getattr(self, "_topo", None) is not self.conn:   # topology unchanged during the passes
            self.T = boundary_triangles(self.et, self.conn)
            self.bn = np.unique(self.T)
            k = self.conn.shape[1]
            e = np.vstack([self.conn[:, [a, b]] for a in range(k) for b in range(a + 1, k)])
            self.edges = np.unique(np.sort(e, axis=1), axis=0)
            self._topo = self.conn
        self.lo, self.hi = self.X[self.bn].min(axis=0), self.X[self.bn].max(axis=0)
        self.tree = cKDTree(self.X[self.T].mean(axis=1))
        x = self.X[self.T]
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        self.N = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]


def _neighbors(frs, margin):
    """Pairs of fragments whose boxes (enlarged by margin) overlap: list of neighbour indices per fragment."""
    from scipy.spatial import cKDTree
    C = np.array([0.5 * (f.lo + f.hi) for f in frs])
    R = np.array([0.5 * np.linalg.norm(f.hi - f.lo) for f in frs])
    tree = cKDTree(C)
    out = [[] for _ in frs]
    for i, f in enumerate(frs):
        for j in tree.query_ball_point(C[i], R[i] + R.max() + 2 * margin):
            if j == i:
                continue
            g = frs[j]
            if np.all(f.hi + margin >= g.lo) and np.all(g.hi + margin >= f.lo):
                out[i].append(j)
    return out


def _smooth_moves(f, D, moved, rings=3):
    """Moves D of the boundary nodes propagated to the neighbouring interior nodes (decreasing mean)."""
    e = f.edges
    isb = np.zeros(len(f.X), bool); isb[f.bn] = True
    deg = np.bincount(e.ravel(), minlength=len(f.X)).astype(float)
    cur = D.copy()
    act = moved.copy()
    for r in range(rings):
        acc = np.zeros_like(cur)
        np.add.at(acc, e[:, 0], cur[e[:, 1]]); np.add.at(acc, e[:, 1], cur[e[:, 0]])
        avg = acc / np.maximum(deg, 1)[:, None]
        nb = np.zeros(len(f.X), bool)
        nb[e[act[e[:, 0]], 1]] = True; nb[e[act[e[:, 1]], 0]] = True
        upd = nb & ~isb & ~act
        cur[upd] = avg[upd] * (1.0 - r / (rings + 1.0))
        act |= upd
    return cur


def _defects(f, frs, nb, gap, close_gap, band, hmax):
    """Defects of the boundary nodes of the fragment f with respect to its neighbours nb: (moves D, nodes in
    defect, worst defect, number of nodes inside a neighbour).
    """
    P = f.X[f.bn]
    s_best = np.full(len(P), np.inf)
    u_best = np.zeros_like(P)
    q_best = P.copy()
    for j in nb:
        g = frs[j]
        m = np.all((P >= g.lo - band) & (P <= g.hi + band), axis=1)
        if not m.any():
            continue
        Pi = P[m]
        Q, d, tri = closest(Pi, g.X, g.T, g.tree)
        near = d <= band
        if not near.any():
            continue
        sgn = np.ones(len(Pi))
        ins = local_inside(Pi[near], g.X, g.T, g.tree)
        sgn[np.nonzero(near)[0][ins]] = -1.0
        s = sgn * d
        u = np.where((d > 1e-12 * hmax)[:, None], (Pi - Q) * sgn[:, None] / np.maximum(d, 1e-300)[:, None],
                     g.N[tri])                            # direction that moves away from the neighbour
        idx = np.nonzero(m)[0]
        better = s < s_best[idx]
        s_best[idx[better]] = s[better]; u_best[idx[better]] = u[better]; q_best[idx[better]] = Q[better]
    fin = np.isfinite(s_best)
    tol = 0.02 * f.h
    bad = fin & (s_best < max(gap, close_gap)) & (np.abs(s_best - gap) > tol)
    if getattr(f, "blocked", None) is not None and len(f.blocked) == len(bad):
        bad &= f.blocked < 2                              # blocked nodes: no longer moved
    worst = float(np.max(np.where(fin, gap - s_best, 0.0))) if fin.any() else 0.0
    live = (f.blocked < 2) if getattr(f, "blocked", None) is not None and len(f.blocked) == len(fin) \
        else np.ones(len(fin), bool)
    n_over = int(np.sum(fin & (s_best < 0.0) & live))      # nodes inside a neighbour (even slightly), not blocked
    D = None
    if bad.any():
        target = 0.5 * (s_best[bad] + gap)                # half of the defect (the neighbour does the other half)
        D = np.zeros_like(f.X)
        D[f.bn[bad]] = q_best[bad] + u_best[bad] * target[:, None] - P[bad]
    return D, bad, worst, n_over


def _inside_chunked(P, g, chunk=20000):
    """local_inside by packets (bounded memory for large fragments)."""
    out = np.zeros(len(P), bool)
    for a in range(0, len(P), chunk):
        out[a:a + chunk] = local_inside(P[a:a + chunk], g.X, g.T, g.tree)
    return out


def _penetrating(f, frs, nb, tol, idx=None, full=False):
    """Nodes idx (all by default) of f inside a neighbour deeper than tol below its surface: (mask, closest
    points on that neighbour, directions towards the outside of the neighbour) - criterion of the overlap
    check (mesh_overlaps). full: also (depth, neighbour, nearest triangle).
    """
    idx = np.arange(len(f.X)) if idx is None else idx
    P = f.X[idx]
    ins = np.zeros(len(P), bool)
    Qb = P.copy()
    ub = np.zeros_like(P)
    depth = np.zeros(len(P))
    owner = np.full(len(P), -1)
    tri_b = np.zeros(len(P), np.int64)
    for j in nb:
        g = frs[j]
        m = np.nonzero(np.all((P > g.lo + tol) & (P < g.hi - tol), axis=1))[0]
        if not m.size:
            continue
        inn = _inside_chunked(P[m], g)
        if not inn.any():
            continue
        m = m[inn]
        Q, d, tri = closest(P[m], g.X, g.T, g.tree)
        deep = d > tol
        m, Q, d, tri = m[deep], Q[deep], d[deep], tri[deep]
        new = d > depth[m]                                 # most penetrated neighbour
        m, Q, d, tri = m[new], Q[new], d[new], tri[new]
        ins[m] = True
        depth[m] = d
        Qb[m] = Q
        ub[m] = (Q - P[m]) / np.maximum(d, 1e-300)[:, None]
        owner[m] = j
        tri_b[m] = tri
    if full:
        return ins, Qb, ub, depth, owner, tri_b
    return ins, Qb, ub


def _settle(f, frs, nb, tol, eps, qmin):
    """Final settling: boundary nodes of f still inside a neighbour brought back just outside its surface
    (at eps), tolerated quality qmin. Returns (nodes in defect, nodes brought back).
    """
    ins, Q, u, depth, _, _ = _penetrating(f, frs, nb, tol, f.bn, full=True)
    ins &= depth <= SETTLE_DEPTH * f.h                     # deep penetrations: left to the peeling
    if not ins.any():
        return 0, 0
    D = np.zeros_like(f.X)
    D[f.bn[ins]] = Q[ins] + eps * u[ins] - f.X[f.bn[ins]]
    f.blocked = np.zeros(len(f.bn), np.int8)
    return int(ins.sum()), _apply_moves(f, D, ins, qmin)


def _indent_requests(f, frs, nb, tol, eps):
    """Nodes of f still inside a neighbour (blocked on its side): the neighbour moves back locally - the
    vertices of its nearest face pushed towards its inside by the depth + eps. Returns {neighbour: (nodes,
    moves)}.
    """
    ins, Q, u, depth, owner, tri = _penetrating(f, frs, nb, tol, f.bn, full=True)
    out = {}
    for j in np.unique(owner[ins]):
        g = frs[j]
        m = ins & (owner == j) & (depth <= SETTLE_DEPTH * min(f.h, g.h))
        if not m.any():
            continue
        v = g.T[tri[m]]                                   # (k, 3) vertices of the faces of the neighbour
        d = -(depth[m] + eps)[:, None] * u[m]              # towards the inside of the neighbour
        out[int(j)] = (v.ravel(), np.repeat(d, 3, axis=0))
    return out


def _indent(g, nodes, disp, qmin):
    """Requested indentations applied to the fragment g (the largest per node), tolerated quality qmin."""
    D = np.zeros_like(g.X)
    mag = np.zeros(len(g.X))
    n2 = np.linalg.norm(disp, axis=1)
    order = np.argsort(n2)                                 # the largest indentation wins
    D[nodes[order]] = disp[order]
    mag[nodes[order]] = n2[order]
    pos = np.full(len(g.X), -1); pos[g.bn] = np.arange(len(g.bn))
    bad = np.zeros(len(g.bn), bool)
    bad[pos[np.unique(nodes)]] = True
    g.blocked = np.zeros(len(g.bn), np.int8)
    return _apply_moves(g, D, bad, qmin)


def _peel_masks(f, frs, nb, tol):
    """{neighbour j: elements of f with a node (or the centre) inside j}."""
    out = {}
    cen = f.X[f.conn].mean(axis=1)
    for j in nb:
        g = frs[j]
        bad_n, _, _ = _penetrating(f, frs, [j], tol)
        m = bad_n[f.conn].any(axis=1)
        c = np.nonzero(np.all((cen >= g.lo) & (cen <= g.hi), axis=1) & ~m)[0]
        if c.size:
            m[c[_inside_chunked(cen[c], g)]] = True
        if m.any():
            out[j] = m
    return out


def _loser(f, i, g, j):
    """Mutual overlap of f (i) and g (j): does f give up the common zone? The smaller fragment does (approximate
    volume: number of elements x size^3).
    """
    return (len(f.conn) * f.h ** 3, -i) < (len(g.conn) * g.h ** 3, -j)


def split_nonmanifold(conn, et):
    """Non-manifold nodes duplicated: around each node, the elements are grouped by the faces they share that
    contain this node; a node common to several groups (contact by an edge or a vertex only) gets its own node
    for each additional group. Returns (conn, origin (new -> old node), number of nodes added).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .interactions import side_faces
    ne, k = conn.shape
    used, cinv = np.unique(conn, return_inverse=True)
    c = cinv.reshape(conn.shape)
    F, own = side_faces([(et, c)], [0])
    inn = own[:, 2] >= 0
    Fi, e1, e2 = F[inn], own[inn, 1], own[inn, 3]
    corner = lambda e, v: e * k + np.argmax(c[e] == v[:, None], axis=1)   # noqa: E731
    rows, cols = [], []
    for j in range(Fi.shape[1]):
        v = Fi[:, j]
        m = v >= 0
        if not m.any():
            continue
        rows.append(corner(e1[m], v[m])); cols.append(corner(e2[m], v[m]))
    n_c = ne * k
    if rows:
        r = np.concatenate(rows); q = np.concatenate(cols)
    else:
        r = q = np.zeros(0, np.int64)
    g = coo_matrix((np.ones(len(r), np.int8), (r, q)), shape=(n_c, n_c))
    _, lab = connected_components(g, directed=False)
    node_of_corner = c.ravel()
    # per node: first group = original node, other groups = new nodes
    key = node_of_corner.astype(np.int64) * (lab.max() + 1) + lab
    uk, inv = np.unique(key, return_inverse=True)
    un = uk // (lab.max() + 1)
    first = np.ones(len(uk), bool); first[1:] = un[1:] != un[:-1]
    new_id = np.where(first, un, 0)
    extra = np.nonzero(~first)[0]
    new_id[extra] = len(used) + np.arange(len(extra))
    origin = np.concatenate([used, used[un[extra]]])
    cn = new_id[inv].reshape(conn.shape)
    return cn, origin, int(len(extra))


def clean_elements(conn, et, min_piece=0.2, iters=6):
    """Elements of a fragment made "manifold" after peeling: elements connected to the rest by a single edge are
    removed (boundary edge shared by more than two faces: the least connected by its faces), then small pieces
    (connected by faces) are removed. Returns (mask of the kept elements, number removed).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .interactions import side_faces
    from .meshcheck import _edges_of_faces
    keep = np.ones(len(conn), bool)
    for _ in range(iters):
        idx = np.nonzero(keep)[0]
        if len(idx) < 2:
            break
        F, own = side_faces([(et, conn[idx])], [0])
        ext = own[:, 2] < 0
        inn = ~ext
        nfn = np.bincount(own[inn, 1], minlength=len(idx)) + np.bincount(own[inn, 3], minlength=len(idx))
        E, src = _edges_of_faces(F[ext])
        if not len(E):
            break
        key = E[:, 0].astype(np.int64) * (int(conn.max()) + 1) + E[:, 1]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        badf = cnt[inv] > 2                                # boundary face on a non-manifold edge
        if not badf.any():
            break
        el = own[ext][src[badf], 1]                      # element (column 1; column 0 = block)
        ek = inv[badf]
        # per non-manifold edge: the least connected element (inner faces) is removed
        order = np.lexsort((nfn[el], ek))
        first = np.ones(len(order), bool); first[1:] = ek[order][1:] != ek[order][:-1]
        drop = np.unique(el[order][first])
        keep[idx[drop]] = False
    idx = np.nonzero(keep)[0]
    if len(idx) > 1:
        F, own = side_faces([(et, conn[idx])], [0])
        inn = own[:, 2] >= 0
        g = coo_matrix((np.ones(int(inn.sum()), np.int8), (own[inn, 1], own[inn, 3])), shape=(len(idx), len(idx)))
        k, lab = connected_components(g, directed=False)
        if k > 1:
            sz = np.bincount(lab)
            ok = sz >= max(8, min_piece * sz.max())        # detached pieces: less than 20 % of the main one
            ok[np.argmax(sz)] = True
            keep[idx[~ok[lab]]] = False
    return keep, int((~keep).sum())


def _apply_moves(f, D, bad, qmin):
    """Moves applied to the fragment f (nearby interior nodes dragged along), reduced where an element would go
    below the quality qmin (or below its initial quality if that is lower), the warpage limit or the minimum
    characteristic length. Returns the number of boundary nodes effectively moved.
    """
    moved = np.zeros(len(f.X), bool); moved[f.bn[bad]] = True
    Dm = _smooth_moves(f, D, moved)
    act = np.nonzero(np.abs(Dm).sum(axis=1) > 0)[0]
    el = np.nonzero(np.isin(f.conn, act).any(axis=1))[0]  # only the touched elements are checked
    if not el.size:
        return 0
    c = f.conn[el]
    from .meshcheck import shape_ok, shape_ref
    wmax = getattr(f, "warp_max", None)
    lmin = getattr(f, "le_min", None)
    ref = shape_ref(f.X, f.et, c)                          # elements already beyond the limits: no degradation
    fac = np.ones(len(f.X))
    for _ in range(8):
        badel = ~shape_ok(f.X + fac[:, None] * Dm, f.et, c, qmin, wmax, lmin, ref=ref)
        if not badel.any():
            break
        fac[np.unique(c[badel])] *= 0.5
    while True:                                           # elements still degraded: their nodes do not
        badel = ~shape_ok(f.X + fac[:, None] * Dm, f.et, c, qmin, wmax, lmin, ref=ref)   # move (checked again:
        if not badel.any():                                                             # the neighbours too)
            break
        nb_ = np.unique(c[badel])
        if not (fac[nb_] > 0).any():
            break
        fac[nb_] = 0.0
    step = fac[:, None] * Dm
    f.X[:] = f.X + step
    req = np.linalg.norm(D[f.bn[bad]], axis=1)
    got = np.linalg.norm(step[f.bn[bad]], axis=1)
    eff = got > 0.1 * req                                  # effective moves of the boundary
    if not hasattr(f, "blocked") or len(f.blocked) != len(f.bn):
        f.blocked = np.zeros(len(f.bn), np.int8)
    ib = np.nonzero(bad)[0]
    f.blocked[ib[~eff]] += 1                              # node blocked (quality) twice: left to the peeling
    f.blocked[ib[eff]] = 0
    return int(eff.sum())


#: passes of the final settling (nodes left inside a neighbour brought back to its surface)
SETTLE_PASSES = 4
#: settling limited to shallow penetrations (fraction of the element size); beyond: peeling
SETTLE_DEPTH = 0.5
#: rounds of the peeling (mutual overlap: the smaller fragment gives up the common zone first)
PEEL_ROUNDS = 4


def separate(fragments, gap, close_gap=0.0, passes=12, peel=True, log=None, progress=None, cancel=None,
             qmin=0.1, threads=0, warp_max=20.0, le_min_rel=0.3):
    """Separation of the fragments (see the module); modifies the fragments in place. Returns the statistics.
    Computed in parallel threads; from the 2nd pass on, only the fragments moved in the previous pass and their
    neighbours are examined again. progress(fraction, label, sub-fraction).
    """
    from concurrent.futures import ThreadPoolExecutor
    frs = [_Frag(f) for f in fragments if f.get("nodes") is not None]
    for f in frs:                                          # shape limits of the moves (hexahedra)
        f.warp_max = warp_max
        f.le_min = le_min_rel * f.h if le_min_rel else None
    stats = {"moved_nodes": 0, "peeled_elements": 0, "deleted_fragments": 0, "passes": 0, "max_overlap": 0.0}
    say = log or (lambda s: None)
    nth = int(threads) or max(1, min(16, os.cpu_count() or 2))
    active = np.ones(len(frs), bool)
    hmax = max(f.h for f in frs) if frs else 0.0
    band = max(gap, close_gap) + 0.5 * hmax

    def rep(it, k, n, what):
        """Progress of the pass it: step k of n."""
        if progress:
            progress((it + k / max(n, 1)) / max(passes, 1), f"separation pass {it + 1}/{passes}: {what} "
                     f"{k}/{n}", k / max(n, 1))
    prev = None
    with ThreadPoolExecutor(max_workers=nth) as ex:
        for it in range(int(passes)):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            for f in frs:
                f.refresh()
            nbr = _neighbors(frs, band)
            todo = np.nonzero(active)[0]
            res = {}
            futs = {ex.submit(_defects, frs[i], frs, nbr[i], gap, close_gap, band, hmax): i for i in todo}
            for k, fu in enumerate(futs):
                res[futs[fu]] = fu.result()
                if k % 20 == 0:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    rep(it, k + 1, 2 * len(todo), "checking fragments")
            worst = max([r[2] for r in res.values()], default=0.0)
            moving = [i for i, r in res.items() if r[0] is not None]
            nmoved = int(sum(int(res[i][1].sum()) for i in moving))
            n_over = int(sum(r[3] for r in res.values()))
            stats["passes"] = it + 1
            stats["max_overlap"] = worst
            stats["overlapping_nodes"] = n_over
            say(f"separation pass {it + 1}: {len(todo)} fragments checked, {len(moving)} moved "
                f"({nmoved} boundary nodes, {n_over} inside a neighbour), worst defect {worst:.3g} m")
            if nmoved == 0:
                rep(it, 1, 1, "done")
                break
            if n_over == 0 and prev is not None and it >= 4 and nmoved >= 0.97 * prev:
                say("separation: no overlap left; the remaining nodes (gap slightly below the target) no longer "
                    "improve — stopped")
                break
            if prev is not None and it >= 6 and nmoved >= 0.92 * prev:
                say("separation: the passes no longer improve — stopped (the overlaps left are peeled)")
                break
            prev = nmoved
            futs2 = {ex.submit(_apply_moves, frs[i], res[i][0], res[i][1], qmin): i for i in moving}
            eff = {}
            for k, fu in enumerate(futs2):
                eff[futs2[fu]] = fu.result()
                if k % 20 == 0:
                    rep(it, len(todo) + int(len(todo) * (k + 1) / max(len(moving), 1)), 2 * len(todo),
                        "moving nodes")
            n_eff = sum(eff.values())
            stats["moved_nodes"] += n_eff
            if n_eff == 0:                                 # remaining nodes blocked (quality): stop
                say(f"separation: the {nmoved} remaining nodes cannot move without spoiling elements")
                break
            active = np.zeros(len(frs), bool)             # next pass: moved fragments and their neighbours
            for i, ne_ in eff.items():
                if ne_:
                    active[i] = True
                    active[nbr[i]] = True
    if peel and frs:
        # same tolerance as the overlap check of the Mesh tab (mesh_overlaps)
        lo = np.min([f.lo for f in frs], axis=0); hi = np.max([f.hi for f in frs], axis=0)
        tol = 1e-6 * (float(np.max(hi - lo)) or 1.0)
        # 1) settling: nodes left inside a neighbour brought back just outside (reduced tolerated quality)
        q_settle = 0.5 * qmin
        with ThreadPoolExecutor(max_workers=nth) as ex:
            for sp in range(SETTLE_PASSES):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                for f in frs:
                    f.refresh()
                nbr = _neighbors(frs, 0.0)
                futs = {ex.submit(_settle, frs[i], frs, nbr[i], tol, max(0.25 * gap, 2 * tol, 1e-3 * frs[i].h),
                                  q_settle): i for i in range(len(frs)) if nbr[i]}
                n_in = n_ok = 0
                for k, fu in enumerate(futs):
                    a, b = fu.result()
                    n_in += a; n_ok += b
                    if progress and k % 50 == 0:
                        progress(1.0, f"final settling {sp + 1}/{SETTLE_PASSES}: fragment {k + 1}/{len(futs)}",
                                 (k + 1) / max(len(futs), 1))
                stats["settled_nodes"] = stats.get("settled_nodes", 0) + n_ok
                # nodes left inside a neighbour (blocked on their side): the neighbour is indented locally
                for f in frs:
                    f.refresh()
                req = {}
                futs = {ex.submit(_indent_requests, frs[i], frs, nbr[i], tol,
                                  max(0.25 * gap, 2 * tol, 1e-3 * frs[i].h)): i for i in range(len(frs)) if nbr[i]}
                for fu in futs:
                    for j, (nn, dd) in fu.result().items():
                        req.setdefault(j, []).append((nn, dd))
                futs = [ex.submit(_indent, frs[j], np.concatenate([a for a, _ in L]),
                                  np.vstack([b for _, b in L]), q_settle) for j, L in req.items()]
                n_ind = sum(fu.result() for fu in futs)
                stats["settled_nodes"] += n_ind
                say(f"final settling {sp + 1}: {n_in} boundary nodes inside a neighbour, {n_ok} brought back "
                    f"outside, {n_ind} neighbour nodes pushed back (element quality ≥ {q_settle:g} tolerated)")
                if n_in == 0 or n_ok + n_ind == 0:
                    break
            # 2) peeling by rounds: elements with a node (or the centre) inside a neighbour are removed; mutual
            #    overlap (large overlap): only the smaller of the two fragments gives up the common zone in this
            #    round (otherwise both would lose it: hole), the other one then only loses the possible remainder
            for rnd in range(PEEL_ROUNDS):
                for f in frs:
                    if len(f.conn):
                        f.refresh()
                live = [i for i, f in enumerate(frs) if len(f.conn)]
                sub = [frs[i] for i in live]
                nb_l = _neighbors(sub, 0.0)
                nbr = [[] for _ in frs]
                for k, i in enumerate(live):
                    nbr[i] = [live[j] for j in nb_l[k]]
                futs = {ex.submit(_peel_masks, frs[i], frs, nbr[i], tol): i for i in live if nbr[i]}
                masks = {}
                for k, fu in enumerate(futs):
                    masks[futs[fu]] = fu.result()
                    if progress and k % 50 == 0:
                        progress(1.0, f"peeling {rnd + 1}: fragment {k + 1}/{len(futs)}", (k + 1) / max(len(futs), 1))
                n_rm = 0
                cut = {}
                for i, mj in masks.items():
                    rm = np.zeros(len(frs[i].conn), bool)
                    for j, m in mj.items():
                        if i in masks.get(j, {}) and not _loser(frs[i], i, frs[j], j):
                            continue                      # the (smaller) neighbour gives way in this round
                        rm |= m
                    if rm.any():
                        cut[i] = rm
                for i, rm in cut.items():                 # applied afterwards: surfaces of the round for everybody
                    frs[i].conn = frs[i].conn[~rm]
                    n_rm += int(rm.sum())
                stats["peeled_elements"] += n_rm
                if n_rm:
                    say(f"peeling {rnd + 1}: {n_rm} elements with a node inside a neighbour removed")
                if not n_rm:
                    break
    if peel:                                              # peeling: elements on an edge, detached pieces
        n_cl = n_split = 0
        for f in frs:
            if len(f.conn) and f.et == "C3D8R":
                keep, nd = clean_elements(f.conn, f.et, iters=2)
                if nd:
                    f.conn = f.conn[keep]
                    n_cl += nd
                for _r in range(4):
                    if not len(f.conn):
                        break
                    cn, origin, nadd = split_nonmanifold(f.conn, f.et)   # hinges: duplicated nodes
                    if nadd:
                        f.X = f.X[origin]
                        f.conn = cn
                        n_split += nadd
                    # hinge connected by faces around one of its nodes (cannot be duplicated): least connected
                    # element
                    # removed; detached pieces removed
                    keep, nd = clean_elements(f.conn, f.et, iters=1)
                    if nd:
                        f.conn = f.conn[keep]
                        n_cl += nd
                    if not nd and not nadd:
                        break
        if n_cl or n_split:
            stats["cleaned_elements"] = n_cl
            say(f"clean-up after peeling: {n_cl} elements held by a single edge or in detached pieces removed"
                + (f", {n_split} nodes duplicated at edge / vertex-only contacts" if n_split else ""))
    gone = [f.f["name"] for f in frs if not len(f.conn)]
    if gone:
        say(f"deleted (fully inside their neighbours): {', '.join(gone[:20])}" + (" …" if len(gone) > 20 else ""))
    for f in frs:
        if not len(f.conn):
            stats["deleted_fragments"] += 1
            f.f["status"] = "deleted (fully inside its neighbours)"
            f.f["nodes"] = None
            continue
        used, inv = np.unique(f.conn, return_inverse=True)
        f.f["nodes"], f.f["conn"] = f.X[used], inv.reshape(f.conn.shape)
    return stats


# --------------------------------------------------------------------------
# Lot complet
# ------------------------------------------------------------------------- Complete batch ----
def final_check(frags, say=None, progress=None, rounds=3):
    """Final safety check: elements beyond the error limits of the mesh analysis (Jacobian, quality, warpage,
    angles, aspect ratio, size ratio, flattened elements, volume) are removed, then the topology is cleaned
    (hinges duplicated, detached pieces). Modifies the fragments in place.
    """
    from .meshcheck import element_errors
    say = say or (lambda s: None)
    ok = [f for f in frags if f.get("nodes") is not None and len(f.get("conn", []))]
    total, by = 0, {}
    n_split = 0
    gone = []
    for k, f in enumerate(ok):
        if progress and k % 50 == 0:
            progress(0.96 + 0.03 * k / max(len(ok), 1), f"final check: fragment {k + 1}/{len(ok)}", k / max(len(ok), 1))
        X, et, conn = f["nodes"], f["etype"], f["conn"]
        for _ in range(rounds):
            bad, cnt = element_errors(X, et, conn)
            if not bad.any():
                break
            for key, n_ in cnt.items():
                by[key] = by.get(key, 0) + n_
            total += int(bad.sum())
            conn = conn[~bad]
            if not len(conn):
                break
            if et == "C3D8R":                             # removals: hinges and detached pieces
                for _r in range(12):
                    cn, origin, nadd = split_nonmanifold(conn, et)
                    if nadd:
                        X = X[origin]; conn = cn; n_split += nadd
                    keep, nd = clean_elements(conn, et, iters=1)
                    if nd:
                        conn = conn[keep]; total += nd
                        by["topology clean-up"] = by.get("topology clean-up", 0) + nd
                    if not nd and not nadd:
                        break
        if not len(conn):
            f["nodes"] = None
            f["status"] = "deleted by the final check (no valid element)"
            gone.append(f["name"])
            continue
        if conn is not f["conn"]:
            used, inv = np.unique(conn, return_inverse=True)
            f["nodes"], f["conn"] = X[used], inv.reshape(conn.shape)
    from .meshcheck import METRICS
    if total:
        det = ", ".join(f"{METRICS[k][0] if k in METRICS else k}: {n_}" for k, n_ in by.items())
        say(f"final check: {total} elements beyond the error limits of the mesh analysis removed ({det})"
            + (f", {n_split} nodes duplicated" if n_split else "")
            + (f"; fragments left without element: {', '.join(gone[:10])}" if gone else ""))
    else:
        say("final check: no element beyond the error limits of the mesh analysis")
    return {"final_removed": total, "final_by": by}


def _shape_report(frags, o, say):
    """Shape summary of the elements of the fragments (log): quality, warpage, characteristic length."""
    from .meshcheck import hex_shape
    ok = [f for f in frags if f.get("nodes") is not None and f.get("etype") == "C3D8R" and len(f["conn"])]
    if not ok:
        return
    qmin, wmax, lrel = float(o.get("element_quality", 0.1)), 2.0 * float(o.get("max_warp", 20.0)), \
        float(o.get("min_le_rel", 0.3))
    nq = nw = nl = n = 0
    qlo, wbig, lsmall = 1.0, 0.0, np.inf
    for f in ok:
        q = element_quality(f["nodes"], "C3D8R", f["conn"])
        w, le = hex_shape(f["nodes"], f["conn"])
        r = le / float(f["h"])
        n += len(q)
        nq += int((q < qmin).sum()); nw += int((w > wmax).sum()); nl += int((r < lrel).sum())
        qlo = min(qlo, float(q.min())); wbig = max(wbig, float(w.max())); lsmall = min(lsmall, float(r.min()))
    say(f"element checks ({n} hexahedra): quality min {qlo:.3g} ({nq} below {qmin:g}), face warpage max "
        f"{wbig:.3g}° ({nw} above {wmax:g}°), characteristic length min {lsmall:.3g} h ({nl} below {lrel:g} h)")


def batch_mesh(paths, opts=None, progress=None, cancel=None, log=None):
    """Meshing of the fragments paths, then separation and final check (see the module)."""
    o = {**DEFAULTS, **(opts or {})}
    lines = []

    def say(s):
        """Log a line (kept in the result and forwarded to log)."""
        lines.append(s)
        if log:
            log(s)
    t0 = time.time()
    n = len(paths)
    workers = int(o.get("workers") or 0) or max(1, (os.cpu_count() or 2) - 1)
    frags = []
    jobs = [(str(p), o) for p in paths]

    def collect(r):
        """Store the result of one fragment and report progress."""
        name, X, et, conn, h, msg = r
        if X is None:
            say(f"[FAIL] {name}: {msg}")
            frags.append({"name": name, "nodes": None, "status": msg})
        else:
            frags.append({"name": name, "nodes": np.asarray(X, float), "etype": et,
                          "conn": np.asarray(conn, np.int64), "h": h, "status": msg})
        if progress:
            progress(0.3 * len(frags) / max(n, 1), f"meshing fragment {len(frags)}/{n}", len(frags) / max(n, 1))
    if workers > 1 and n > 1:
        try:
            _run_workers(jobs, min(workers, n), o, collect, cancel, say)
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 (worker processes unavailable: sequential meshing)
            say(f"parallel meshing unavailable ({exc}): sequential meshing")
            done = {f["name"] for f in frags}
            for j in jobs:
                if Path(j[0]).stem in done:
                    continue
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                collect(_mesh_one(j))
    else:
        for j in jobs:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            collect(_mesh_one(j))
    order = {Path(p).stem: k for k, p in enumerate(paths)}
    frags.sort(key=lambda f: order.get(f["name"], 0))
    ok = [f for f in frags if f.get("nodes") is not None]
    ne = sum(len(f["conn"]) for f in ok)
    say(f"meshing: {len(ok)}/{n} fragments, {ne} elements ({time.time() - t0:.0f} s)")
    fb = [f for f in ok if "free mesh failed" in str(f.get("status", ""))]
    if fb:                                                # free mesh refused: trimmed voxels
        import re
        why = {}
        for f in fb:
            m = re.search(r"free mesh failed \((.*?)\): trimmed", f["status"])
            r = (m.group(1) if m else "?").split(";")[0].split(":")[0].strip()[:70]
            why[r] = why.get(r, 0) + 1
        top = ", ".join(f"{k} ({v})" for k, v in sorted(why.items(), key=lambda kv: -kv[1])[:4])
        say(f"free mesh: {len(fb)} fragment(s) refused by Gmsh (surface of the file) were meshed with trimmed "
            f"voxels — {top}")
    fr = [f for f in ok if "surface of the file kept" in str(f.get("status", ""))]
    if fr:
        say(f"free mesh: {len(fr)} fragment(s) meshed on the surface of the file as it is (Gmsh could not remesh "
            "it: element size at the boundary = size of the file triangles)")
    if ok:
        per = np.array([len(f["conn"]) for f in ok])
        hs = np.array([f["h"] for f in ok])
        say(f"elements per fragment: min {per.min()}, median {int(np.median(per))}, max {per.max()}; element size "
            f"{hs.min():.3g} – {hs.max():.3g} m (median {np.median(hs):.3g} m)")
        if np.median(per) < 8:
            say("WARNING: very few elements per fragment — element size too large for the fragments: check the "
                "units of the files and the minimum element size (given in file units)")
    stats = {}
    if len(ok) > 1 and int(o.get("passes", 0)) > 0:
        hs = np.array([f["h"] for f in ok])
        gap = float(o["gap"]) if float(o.get("gap") or 0) > 0 else float(o.get("gap_rel", 0.05)) * float(np.median(hs))
        close = float(o.get("close_gap_rel") or 0.0) * float(np.median(hs))
        say(f"separation: target gap {gap:.3g} m" + (f", gaps below {close:.3g} m closed" if close > gap else ""))
        sub = (lambda fr, lab, sf=None: progress(0.3 + 0.65 * fr, lab, sf)) if progress else None
        stats = separate(ok, gap, close, int(o["passes"]), bool(o.get("peel", True)), say, sub, cancel,
                         float(o.get("element_quality", 0.1)),
                         # separation: tolerated warpage twice that of the trimming (otherwise the overlaps,
                         # whose nodes cannot be
                         # moved, end up peeled); same characteristic length
                         warp_max=2.0 * float(o.get("max_warp", 20.0)),
                         le_min_rel=float(o.get("min_le_rel", 0.3)))
        say(f"separation: {stats['passes']} passes, {stats['moved_nodes']} node moves, "
            f"{stats.get('settled_nodes', 0)} nodes settled, {stats['peeled_elements']} elements peeled, {stats['deleted_fragments']} fragments deleted, "
            f"remaining worst defect {stats['max_overlap']:.3g} m")
    if o.get("final_check", True):
        if progress:
            progress(0.96, "final check of the elements", 0.0)
        stats.update(final_check(frags, say, progress))
    _shape_report(frags, o, say)
    stats["time"] = time.time() - t0
    return {"fragments": frags, "log": lines, "stats": stats}


def _python_exe():
    """Python interpreter for the worker processes (not the executable of the interface)."""
    import sys
    if getattr(sys, "frozen", False):
        raise RuntimeError("frozen application: no Python interpreter for worker processes")
    exe = Path(sys.executable)
    if exe.name.lower().startswith("pythonw"):             # Windows: hidden console anyway
        return str(exe)
    return str(exe)


def _run_workers(jobs, nproc, opts, collect, cancel, say):
    """Fragments meshed by nproc independent Python processes (module cobra.batch_worker: no window and no
    interface, unlike multiprocessing which re-imports the main program).
    """
    import json
    import queue
    import shutil
    import subprocess
    import sys
    import tempfile
    import threading
    tmp = Path(tempfile.mkdtemp(prefix="cobra_batch_"))
    root = str(Path(__file__).resolve().parents[1])         # directory containing the cobra package
    env = dict(os.environ)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "1")                  # one core per process
    flags = 0x08000000 if sys.platform == "win32" else 0    # CREATE_NO_WINDOW: no console
    items = [[k, p] for k, (p, _) in enumerate(jobs)]
    procs, q = [], queue.Queue()
    try:
        for w in range(nproc):
            part = items[w::nproc]
            if not part:
                continue
            jf = tmp / f"job{w}.json"
            jf.write_text(json.dumps({"items": part, "opts": opts, "out": str(tmp)}))
            pr = subprocess.Popen([_python_exe(), "-m", "cobra.batch_worker", str(jf)], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, env=env,
                                  creationflags=flags)
            procs.append(pr)

            def reader(p_=pr):
                """Forward the output lines of a worker to the queue (None at the end)."""
                for line in p_.stdout:
                    q.put(line.strip())
                q.put(None)
            threading.Thread(target=reader, daemon=True).start()
        say(f"meshing with {len(procs)} worker processes")
        ended, done = 0, 0
        errors = []
        while ended < len(procs):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            try:
                line = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                ended += 1
                continue
            if not line.startswith("DONE "):
                errors.append(line)
                continue
            k = int(line.split()[1])
            d = np.load(tmp / f"{k}.npz", allow_pickle=False)
            if int(d["ok"]):
                collect((str(d["name"]), d["nodes"], str(d["etype"]), d["conn"], float(d["h"]), str(d["msg"])))
            else:
                collect((str(d["name"]), None, None, None, 0.0, str(d["msg"])))
            done += 1
        for pr in procs:
            pr.wait()
        if done < len(items):
            raise RuntimeError(f"{len(items) - done} fragment(s) not processed by the workers"
                               + (f": {errors[-1]}" if errors else ""))
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.kill()
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def save_fragments(frags, out_dir, groups=0):
    """Saved fragments (.npz): one file per fragment (groups = 0) or per group of fragments (groups = N:
    alternate distribution, as the "FragDomain" groups of the original scripts). Returns [(part name, path)].
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ok = [f for f in frags if f.get("nodes") is not None]
    res = []
    if not groups:
        for f in ok:
            p = out / f"{f['name']}.npz"
            np.savez(p, nodes=f["nodes"], nblock=1, etype0=f["etype"], conn0=f["conn"])
            res.append((f["name"], p))
        return res
    G = [[] for _ in range(int(groups))]
    for k, f in enumerate(ok):
        G[k % len(G)].append(f)
    for gi, grp in enumerate(G, 1):
        if not grp:
            continue
        nodes, blocks, off = [], {}, 0
        for f in grp:
            nodes.append(f["nodes"])
            blocks.setdefault(f["etype"], []).append(f["conn"] + off)
            off += len(f["nodes"])
        name = f"FragDomain_{gi:02d}"
        p = out / f"{name}.npz"
        d = {"nodes": np.vstack(nodes), "nblock": len(blocks)}
        for b, (et, cs) in enumerate(blocks.items()):
            d[f"etype{b}"] = et; d[f"conn{b}"] = np.vstack(cs)
        np.savez(p, **d)
        res.append((name, p))
    return res


def write_inp(frags, path):
    """.inp file: one *Part per fragment, instantiated in the assembly."""
    ok = [f for f in frags if f.get("nodes") is not None]
    with open(path, "w") as fh:
        fh.write("*Heading\n** Cobra batch meshing\n")
        for f in ok:
            fh.write(f"*Part, name={f['name']}\n*Node\n")
            for i, (x, y, z) in enumerate(f["nodes"], 1):
                fh.write(f"{i}, {x:.9g}, {y:.9g}, {z:.9g}\n")
            fh.write(f"*Element, type={f['etype']}\n")
            for i, c in enumerate(f["conn"] + 1, 1):
                fh.write(f"{i}, " + ", ".join(map(str, c)) + "\n")
            fh.write("*End Part\n")
        fh.write("*Assembly, name=Assembly\n")
        for f in ok:
            fh.write(f"*Instance, name={f['name']}-1, part={f['name']}\n*End Instance\n")
        fh.write("*End Assembly\n")


# --------------------------------------------------------------------------
# Overlap check of a model (display, Mesh tab)
# --------------------------------------------------------------------------
def mesh_overlaps(nodes, blocks, block_parts, tol_rel=1e-6):
    """Elements that penetrate another part: (mask of the elements (nelem,), nodes involved, {(A, B): number of
    elements}). An element overlaps if one of its nodes (or its centre) is inside the volume of another part,
    deeper than tol_rel x model size below its surface.
    """
    from scipy.spatial import cKDTree
    nodes = np.asarray(nodes, float)
    offs = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in blocks])])
    mask = np.zeros(int(offs[-1]), bool)
    bad_nodes = np.zeros(len(nodes), bool)
    pairs = {}
    parts = {}
    for ib, ((et, c), p) in enumerate(zip(blocks, block_parts)):
        if et in ("C3D8R", "C3D4") and len(c):
            parts.setdefault(p, []).append(ib)
    if len(parts) < 2:
        return mask, np.zeros(0, np.int64), pairs
    size = float(np.ptp(nodes, axis=0).max()) or 1.0
    tol = tol_rel * size
    info = {}
    for p, ibs in parts.items():
        T = np.vstack([boundary_triangles(blocks[i][0], blocks[i][1]) for i in ibs])
        pn = np.unique(np.concatenate([np.unique(blocks[i][1]) for i in ibs]))
        info[p] = {"T": T, "tree": cKDTree(nodes[T].mean(axis=1)), "lo": nodes[pn].min(axis=0),
                   "hi": nodes[pn].max(axis=0), "nodes": pn}
    names = list(parts)
    for a in names:
        A = info[a]
        for b in names:
            if a == b:
                continue
            B = info[b]
            if not (np.all(A["hi"] >= B["lo"] - tol) and np.all(B["hi"] >= A["lo"] - tol)):
                continue
            cand = A["nodes"][np.all((nodes[A["nodes"]] > B["lo"] + tol) & (nodes[A["nodes"]] < B["hi"] - tol), axis=1)]
            if not cand.size:
                continue
            P = nodes[cand]
            ins = local_inside(P, nodes, B["T"], B["tree"])
            if ins.any():
                _, d, _ = closest(P[ins], nodes, B["T"], B["tree"])
                ins_idx = cand[ins][d > tol]
            else:
                ins_idx = np.zeros(0, np.int64)
            if not ins_idx.size:
                continue
            bad_nodes[ins_idx] = True
            n_el = 0
            flag = np.zeros(len(nodes), bool); flag[ins_idx] = True
            for ib in parts[a]:
                c = blocks[ib][1]
                m = flag[c].any(axis=1)
                mask[offs[ib]:offs[ib + 1]] |= m
                n_el += int(m.sum())
            pairs[(a, b)] = n_el
    return mask, np.nonzero(bad_nodes)[0], pairs

"""Unstructured hexahedral mesh with random orientation (no Gmsh).

Principle (equivalent of the "all hexahedra" subdivision of free meshers):
  1. random point seeding at a minimum distance r (Poisson disks), hierarchical: corners, edges, faces
     then volume, so that the boundary is represented exactly;
  2. Delaunay tetrahedralization, improved by ODT smoothing (each inner point moves to the volume-weighted
     barycentre of the circumcentres of its star; surface points slide on their face), then removal of the
     flat tetrahedra ("slivers") by small perturbations;
  3. each tetrahedron is split into 4 hexahedra (vertex, edge mid-points, face centres, centre): the axes of
     the elements follow the edges of the tetrahedra, hence random directions.

The target size h is the mean edge length of the hexahedra (5 % - 95 %: about 0.75 h - 1.3 h). For the same
size there are about 4 to 5 times more elements than in a structured mesh (hexahedra of mean volume
~0.2 h^3) and the critical time step is smaller.
"""
from __future__ import annotations

import numpy as np

SIZE_FACTOR = 1.4          # minimum seeding distance / target edge size of the hexahedra


# --------------------------------------------------------------------------
# Geometries: entities (corners, edges, faces, volume) with sampling and projection
# --------------------------------------------------------------------------
class _Entity:
    """Geometric entity of dimension dim (corner, edge, face, volume): measure (length, area, volume),
    sample(n) -> random points, project(q) -> points brought onto the entity, on(q) -> membership mask for
    curved surfaces.
    """
    def __init__(self, dim, measure, sample, project, on=None):
        """Store the entity description (see the class)."""
        self.dim, self.measure, self.sample, self.project = dim, measure, sample, project
        self.on = on            # curved surface: membership test (created nodes projected back onto it)


def _box(p, rng):
    """Entities of a box lx x ly x lz (corners, edges, faces, volume) and its volume."""
    L = np.array([float(p["lx"]), float(p["ly"]), float(p["lz"])])
    ents = []
    for c in np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * L:
        ents.append(_Entity(0, 0.0, lambda n, c=c: c[None, :].copy(), lambda q, c=c: np.broadcast_to(c, q.shape).copy()))
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for i in (0, 1):
            for j in (0, 1):
                def smp(n, ax=ax, o=o, i=i, j=j):
                    """Sample n random points on the edge."""
                    q = np.zeros((n, 3)); q[:, ax] = rng.random(n) * L[ax]
                    q[:, o[0]] = i * L[o[0]]; q[:, o[1]] = j * L[o[1]]
                    return q

                def prj(q, ax=ax, o=o, i=i, j=j):
                    """Project points onto the edge."""
                    q = q.copy(); q[:, o[0]] = i * L[o[0]]; q[:, o[1]] = j * L[o[1]]
                    q[:, ax] = np.clip(q[:, ax], 0, L[ax]); return q
                ents.append(_Entity(1, L[ax], smp, prj))
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for i in (0, 1):
            def smp(n, ax=ax, i=i):
                """Sample n random points on the face."""
                q = rng.random((n, 3)) * L; q[:, ax] = i * L[ax]; return q

            def prj(q, ax=ax, i=i):
                """Project points onto the face."""
                q = np.clip(q, 0, L); q[:, ax] = i * L[ax]; return q
            ents.append(_Entity(2, L[o[0]] * L[o[1]], smp, prj))
    ents.append(_Entity(3, float(np.prod(L)), lambda n: rng.random((n, 3)) * L, lambda q: np.clip(q, 0, L)))
    return ents, float(np.prod(L))


def _quarter_cylinder(p, rng):
    """Quarter cylinder of axis z (x >= 0, y >= 0, r <= R, 0 <= z <= L): its entities and volume."""
    R, L = float(p["R"]), float(p["L"])
    ents = []
    for z in (0.0, L):
        for c in ((0, 0), (R, 0), (0, R)):
            cc = np.array([c[0], c[1], z], float)
            ents.append(_Entity(0, 0.0, lambda n, cc=cc: cc[None, :].copy(),
                                lambda q, cc=cc: np.broadcast_to(cc, q.shape).copy()))
    # straight edges
    segs = [((0, 0, 0), (0, 0, L)), ((R, 0, 0), (R, 0, L)), ((0, R, 0), (0, R, L))]
    for z in (0.0, L):
        segs += [((0, 0, z), (R, 0, z)), ((0, 0, z), (0, R, z))]
    for a, b in segs:
        a, b = np.array(a, float), np.array(b, float)

        def smp(n, a=a, b=b):
            """Sample n random points on the segment."""
            return a + rng.random((n, 1)) * (b - a)

        def prj(q, a=a, b=b):
            """Project points onto the segment."""
            d = b - a
            s = np.clip(((q - a) @ d) / (d @ d), 0, 1)
            return a + s[:, None] * d
        ents.append(_Entity(1, float(np.linalg.norm(b - a)), smp, prj))
    # arcs
    for z in (0.0, L):
        def smp(n, z=z):
            """Sample n random points on the arc."""
            t = rng.random(n) * np.pi / 2
            return np.column_stack([R * np.cos(t), R * np.sin(t), np.full(n, z)])

        def prj(q, z=z):
            """Project points onto the arc."""
            t = np.clip(np.arctan2(q[:, 1], q[:, 0]), 0, np.pi / 2)
            return np.column_stack([R * np.cos(t), R * np.sin(t), np.full(len(q), z)])
        ents.append(_Entity(1, R * np.pi / 2, smp, prj))
    # planar faces z = 0, L (quarter disk)
    for z in (0.0, L):
        def smp(n, z=z):
            """Sample n random points on the quarter disk."""
            r = R * np.sqrt(rng.random(n)); t = rng.random(n) * np.pi / 2
            return np.column_stack([r * np.cos(t), r * np.sin(t), np.full(n, z)])

        def prj(q, z=z):
            """Project points onto the quarter disk."""
            q = q.copy(); q[:, 2] = z; q[:, :2] = np.maximum(q[:, :2], 0)
            r = np.hypot(q[:, 0], q[:, 1]); s = np.minimum(1.0, R / np.maximum(r, 1e-300))
            q[:, :2] *= s[:, None]; return q
        ents.append(_Entity(2, np.pi * R * R / 4, smp, prj))
    # faces x = 0 and y = 0
    for ax in (0, 1):
        def smp(n, ax=ax):
            """Sample n random points on the planar side face."""
            q = np.zeros((n, 3)); q[:, 1 - ax] = rng.random(n) * R; q[:, 2] = rng.random(n) * L; return q

        def prj(q, ax=ax):
            """Project points onto the planar side face."""
            q = q.copy(); q[:, ax] = 0; q[:, 1 - ax] = np.clip(q[:, 1 - ax], 0, R); q[:, 2] = np.clip(q[:, 2], 0, L)
            return q
        ents.append(_Entity(2, R * L, smp, prj))

    def smp_c(n):
        """Sample n random points on the cylindrical face."""
        t = rng.random(n) * np.pi / 2
        return np.column_stack([R * np.cos(t), R * np.sin(t), rng.random(n) * L])

    def prj_c(q):
        """Project points onto the cylindrical face."""
        t = np.clip(np.arctan2(q[:, 1], q[:, 0]), 0, np.pi / 2)
        return np.column_stack([R * np.cos(t), R * np.sin(t), np.clip(q[:, 2], 0, L)])
    ents.append(_Entity(2, R * L * np.pi / 2, smp_c, prj_c,
                        on=lambda q: np.abs(np.hypot(q[..., 0], q[..., 1]) - R) < 1e-7 * R))

    def smp_v(n):
        """Sample n random points in the volume."""
        r = R * np.sqrt(rng.random(n)); t = rng.random(n) * np.pi / 2
        return np.column_stack([r * np.cos(t), r * np.sin(t), rng.random(n) * L])

    def prj_v(q):
        """Project points into the volume."""
        q = q.copy(); q[:, :2] = np.maximum(q[:, :2], 0); q[:, 2] = np.clip(q[:, 2], 0, L)
        r = np.hypot(q[:, 0], q[:, 1]); s = np.minimum(1.0, R / np.maximum(r, 1e-300))
        q[:, :2] *= s[:, None]; return q
    vol = np.pi * R * R / 4 * L
    ents.append(_Entity(3, vol, smp_v, prj_v))
    return ents, vol


GEOMETRIES = {"box": _box, "quarter_cylinder": _quarter_cylinder}


# --------------------------------------------------------------------------
# Poisson seeding (greedy, vectorized by batches)
# --------------------------------------------------------------------------
def _accept(r, cand, acc):
    """Accept the candidates farther than r from the accepted points acc and from each other (maximal
    independent set of the candidate conflicts); returns the new accepted points.
    """
    from scipy.spatial import cKDTree
    if len(acc):
        d, _ = cKDTree(acc).query(cand, k=1, distance_upper_bound=r, workers=-1)
        cand = cand[~np.isfinite(d) | (d >= r)]
    if len(cand) == 0:
        return acc
    pairs = cKDTree(cand).query_pairs(r, output_type="ndarray")
    keep = np.ones(len(cand), bool)
    if len(pairs):                                   # maximal independent set (Luby, vectorized)
        n = len(cand)
        prio = np.arange(n, dtype=float)              # candidates already in random order
        active = np.ones(n, bool); keep[:] = False
        while active.any():
            pa = pairs[active[pairs[:, 0]] & active[pairs[:, 1]]]
            mn = prio.copy()
            np.minimum.at(mn, pa[:, 0], prio[pa[:, 1]]); np.minimum.at(mn, pa[:, 1], prio[pa[:, 0]])
            sel = active & (mn >= prio)               # smallest priority of its active neighbourhood
            keep |= sel
            nb = np.zeros(n, bool)
            hit = sel[pa[:, 0]] | sel[pa[:, 1]]
            nb[pa[hit].ravel()] = True
            active &= ~(sel | nb)
    return np.vstack([acc, cand[keep]]) if len(acc) else cand[keep]


def _seed_points(ents, r):
    """Poisson seeding of all the entities at the distance r: (points, owner entity of each point)."""
    acc = np.zeros((0, 3)); owner = []
    for k, e in enumerate(ents):                      # corners, then edges, faces, volume (order of the list)
        n0 = len(acc)
        if e.dim == 0:
            acc = _accept(r * 1e-6, e.sample(1), acc)
        else:
            est = max(16, int(2.0 * e.measure / r ** e.dim))
            for _ in range(6 if e.dim < 3 else 8):
                acc = _accept(r, e.sample(est), acc)
        owner += [k] * (len(acc) - n0)
    return acc, np.array(owner, dtype=np.int64)


# --------------------------------------------------------------------------
# Tetrahedra -> hexahedra
# --------------------------------------------------------------------------
def _tet_volume(P, T):
    """Signed volume of the tetrahedra T."""
    from . import meshkern
    return meshkern.tet_volumes(P, T)


def _circumcenters(P, T):
    """Circumcentres of the tetrahedra (centroid for degenerate ones)."""
    a = P[T[:, 0]]
    M = np.stack([P[T[:, 1]] - a, P[T[:, 2]] - a, P[T[:, 3]] - a], axis=1)
    rhs = 0.5 * np.sum(M * M, axis=2)
    ok = np.abs(np.linalg.det(M)) > 1e-30
    out = P[T].mean(axis=1)
    if ok.any():
        out[ok] = a[ok] + np.linalg.solve(M[ok], rhs[ok][..., None])[..., 0]
    return out


def tet_to_hex(P, T):
    """4 hexahedra per tetrahedron (vertex, edge mid-points, face centres, centre), positively oriented.
    Returns (nodes, hexahedra, unique edges, unique faces).
    """
    T = T.copy()
    neg = _tet_volume(P, T) < 0
    T[neg, 2], T[neg, 3] = T[neg, 3].copy(), T[neg, 2].copy()
    nt, npt = len(T), len(P)
    EI = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    FI = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    E = np.sort(T[:, EI].reshape(-1, 2), axis=1)
    eu, einv = np.unique(E, axis=0, return_inverse=True)
    einv = einv.reshape(nt, 6) + npt
    F = np.sort(T[:, FI].reshape(-1, 3), axis=1)
    fu, finv = np.unique(F, axis=0, return_inverse=True)
    finv = finv.reshape(nt, 4) + npt + len(eu)
    g = np.arange(nt) + npt + len(eu) + len(fu)
    X = np.vstack([P, P[eu].mean(axis=1), P[fu].mean(axis=1), P[T].mean(axis=1)])
    em = {e: k for k, e in enumerate(EI)}
    fm = {f: k for k, f in enumerate(FI)}
    M = lambda i, j: einv[:, em[tuple(sorted((i, j)))]]            # noqa: E731
    Fc = lambda i, j, k: finv[:, fm[tuple(sorted((i, j, k)))]]     # noqa: E731
    H = []
    # for the vertex v, (p, q, s) such that (v, p, q, s) has the orientation of (0, 1, 2, 3)
    for v, (p, q, s) in ((0, (1, 2, 3)), (1, (0, 3, 2)), (2, (0, 1, 3)), (3, (0, 2, 1))):
        H.append(np.column_stack([T[:, v], M(v, p), Fc(v, p, q), M(v, q),
                                  M(v, s), Fc(v, p, s), g, Fc(v, q, s)]))
    return X, np.vstack(H), eu, fu


def scaled_jacobian(nodes, conn):
    """Smallest scaled corner Jacobian of each hexahedron (1: cube, 0: degenerate)."""
    from . import meshkern
    return meshkern.hex_corner_min(nodes, conn, 2)


# --------------------------------------------------------------------------
def random_mesh(kind: str, params: dict, h: float, seed: int = 0, element: str = "C3D8R",
                n_odt: int = 5, n_sliver: int = 8):
    """Random mesh of the geometry `kind` ("box", "quarter_cylinder") with target edge size h.
    element "C3D8R": hexahedra (4 per tetrahedron); "C3D4": the tetrahedra themselves.
    Returns (nodes, conn, statistics message).
    """
    if kind not in GEOMETRIES:
        raise ValueError(f"random mesh: unknown geometry {kind}")
    if not h > 0:
        raise ValueError("random mesh: element size must be > 0")
    rng = np.random.default_rng(int(seed))
    ents, vol = GEOMETRIES[kind](params, rng)
    return _pipeline(ents, vol, h, rng, element, n_odt, n_sliver)


def random_mesh_domain(nodes, blocks, h: float, seed: int = 0, element: str = "C3D8R",
                       feature_angle: float = 40.0, n_odt: int = 5, n_sliver: int = 8):
    """Random mesh of the domain occupied by an existing mesh ("background": C3D8R / C3D4 blocks, for
    example the structured mesh of a sketch): sharp edges (angle between faces > feature_angle) and corners
    kept, surface and volume remeshed. Returns (nodes, conn, message).
    """
    if not h > 0:
        raise ValueError("random mesh: element size must be > 0")
    rng = np.random.default_rng(int(seed))
    dom = _Domain(np.asarray(nodes, float), blocks, feature_angle)
    return _pipeline(dom.entities(rng), dom.volume, h, rng, element, n_odt, n_sliver, inside=dom.inside,
                     surface=dom)


def _pipeline(ents, vol, h, rng, element, n_odt, n_sliver, inside=None, surface=None):
    """Seeding, Delaunay + ODT smoothing, sliver removal, boundary recovery, then splitting into hexahedra
    (or tetrahedra kept): (nodes, conn, message).
    """
    from scipy.spatial import Delaunay
    from .meshgen import tet_quality
    # tetrahedra: edges ~ 2 h for the hexahedra, smaller if the tetrahedra are kept
    r = SIZE_FACTOR * h * (1.0 if element == "C3D8R" else 0.5)
    est = vol / r ** 3 * 2.0
    if est > 4e6:
        raise ValueError(f"random mesh: about {int(est * 0.9 * (20 if element == 'C3D8R' else 5)):,} elements "
                         "requested, increase the element size")
    P, own = _seed_points(ents, r)
    dims = np.array([ents[k].dim for k in own])
    movable = dims >= 2                                  # faces (sliding) and volume; corners and edges fixed
    inner = dims == 3
    curved = [e for e in ents if e.on is not None]

    def keep_tets(P, T, own_=None):
        """Tetrahedra kept from a Delaunay triangulation: non-degenerate, inside the domain, without flat caps
        on curved or smooth surfaces.
        """
        T = T[np.abs(_tet_volume(P, T)) > 1e-9 * r ** 3]
        if inside is not None:                           # non-convex domain: tetrahedra outside the domain
            T = T[inside(P[T].mean(axis=1))]
        q = np.abs(tet_quality(P, T))
        # flat "caps" between points of the same curved surface: removed
        cap = np.zeros(len(T), bool)
        for e in curved:
            cap |= (q < 0.08) & e.on(P)[T].all(axis=1)
        if surface is not None:                          # arbitrary domain: 4 vertices on the same smooth surface
            dd = dims if own_ is None else np.array([ents[k].dim for k in own_])
            c0 = (q < 0.08) & (dd[T] < 3).all(axis=1) & ((dd[T] == 2).sum(axis=1) >= 2)
            if c0.any():                                 # normals of the face vertices (not of the sharp edges)
                nv = surface.normals(P[T[c0]].reshape(-1, 3)).reshape(-1, 4, 3)
                fv = (dd[T[c0]] == 2)
                cs = np.einsum("nki,nli->nkl", nv, nv)
                cs = np.where(fv[:, :, None] & fv[:, None, :], cs, 1.0)
                c0[c0] = cs.min(axis=(1, 2)) > np.cos(np.radians(surface.feature_angle))
            cap |= c0
        return T[~cap]

    from . import progress
    progress.report(0.3)
    for it_ in range(n_odt):                             # ODT smoothing
        progress.report(0.3 + 0.5 * it_ / max(n_odt, 1))
        T = keep_tets(P, Delaunay(P).simplices)
        v = np.abs(_tet_volume(P, T))
        cc = _circumcenters(P, T)
        cen = P[T].mean(axis=1)
        far = np.linalg.norm(cc - cen, axis=1) > 2.0 * r          # flat tetrahedra: centroid used
        cc[far] = cen[far]
        n = len(P); idx = T.ravel()
        W = np.bincount(idx, np.repeat(v, 4), minlength=n)
        S = np.column_stack([np.bincount(idx, np.repeat(v * cc[:, d], 4), minlength=n) for d in range(3)])
        new = P + 0.8 * (S / np.maximum(W, 1e-300)[:, None] - P)
        for k in np.unique(own[inner]):               # ODT: inner points only (surface fixed)
            sel = np.where((own == k) & (W > 0))[0]
            q = ents[k].project(new[sel])
            if inside is not None:
                ok = inside(q)
                sel, q = sel[ok], q[ok]
            P[sel] = q
    best = None
    for _ in range(n_sliver + 1):                        # removal of the flat tetrahedra
        T = keep_tets(P, Delaunay(P).simplices)
        q = np.abs(tet_quality(P, T))
        if best is None or q.min() > best[0]:
            best = (q.min(), P.copy(), T)
        bad = np.unique(T[q < 0.15])
        bad = bad[movable[bad]]
        if bad.size == 0:
            break
        P = best[1].copy()
        Q = P[bad] + rng.normal(scale=0.1 * r, size=(bad.size, 3))
        for k in np.unique(own[bad]):
            sel = own[bad] == k
            Q[sel] = ents[k].project(Q[sel])
        if inside is not None:
            ok = inside(Q) | ~inner[bad]
            Q[~ok] = P[bad][~ok]
        P[bad] = Q
    _, P, T = best
    if surface is not None:                              # boundary recovery (re-entrant edges)
        P, T, own, dims, inner = _recover_boundary(P, T, own, ents, surface, keep_tets, r)
    used = np.unique(T)                                  # isolated points (outside the kept tetrahedra)
    if used.size < len(P):
        lut = np.full(len(P), -1); lut[used] = np.arange(used.size)
        P, T = P[used], lut[T]
    extra = ""
    if surface is not None:                              # check: volume and surface recovered
        vt = np.abs(_tet_volume(P, T)).sum()
        extra = f", volume / original {vt / surface.volume:.4f}"
        bad_f = surface.misplaced_faces(P, T, 0.25 * r)
        if bad_f:
            extra += f", {bad_f} boundary face(s) off the original surface"
    if element == "C3D4":
        q = np.abs(tet_quality(P, T))
        neg = _tet_volume(P, T) < 0
        T = T.copy(); T[neg, 2], T[neg, 3] = T[neg, 3].copy(), T[neg, 2].copy()
        ed = np.linalg.norm(P[T[:, [1, 2, 3, 2, 3, 3]]] - P[T[:, [0, 0, 0, 1, 1, 2]]], axis=2)
        msg = (f"random mesh: {len(T)} C3D4, edge length {ed.mean():.3g} m "
               f"(5–95 %: {np.percentile(ed, 5):.3g} – {np.percentile(ed, 95):.3g}), quality min {q.min():.2f}"
               + extra)
        return P, T, msg
    X, H, eu, fu = tet_to_hex(P, T)
    npt = len(P)
    sj0 = scaled_jacobian(X, H)
    proj = [(e.on(P), e.project) for e in ents if e.on is not None]
    if surface is not None:                              # arbitrary domain: surface points
        surf_pts = surface.surface_distance(P) < 1e-9 * max(float(np.ptp(P, axis=0).max()), 1e-300)
        proj.append((surf_pts, surface.project_surface))
    for onp, project in proj:                            # edge mid-points / face centres on a curved surface
        ids = np.concatenate([off + np.where(onp[par].all(axis=1))[0]
                              for par, off in ((eu, npt), (fu, npt + len(eu)))])
        if ids.size == 0:
            continue
        X0 = X.copy()
        q = project(X[ids])
        near = np.linalg.norm(q - X[ids], axis=1) < 0.3 * r     # no chord crossing the solid
        ids, q = ids[near], q[near]
        X[ids] = q
        for _ in range(4):                               # projection refused where it spoils an element
            sj = scaled_jacobian(X, H)
            bad = (sj < np.minimum(sj0, 0.1)) | (sj <= 0)
            if not bad.any():
                break
            back = np.intersect1d(np.unique(H[bad]), ids)
            if back.size == 0:
                break
            X[back] = X0[back]
    sj = scaled_jacobian(X, H)
    if surface is not None:
        from .meshgen import _hex_volume
        extra = extra.replace(extra.split(",")[1], f" volume / original {_hex_volume(X, H).sum() / surface.volume:.4f}")
    ed = np.linalg.norm(X[H[:, [1, 3, 4]]] - X[H[:, [0]]], axis=2)
    msg = (f"random mesh: {len(H)} C3D8R (4 per tetrahedron, random orientation), edge length "
           f"{ed.mean():.3g} m (5–95 %: {np.percentile(ed, 5):.3g} – {np.percentile(ed, 95):.3g}, target {h:.3g}), "
           f"scaled corner Jacobian min {sj.min():.2f}, mean {sj.mean():.2f}" + extra)
    return X, H, msg


def _recover_boundary(P, T, own, ents, dom, keep_tets, r, n_iter=12):
    """Delaunay does not always respect the boundary of a non-convex domain (tetrahedra spanning a re-entrant
    edge, exterior faces off the surface): the projection of the faulty points is inserted on the surface (or
    the nearby sharp edge), then the points are tetrahedralized again, until the defects disappear.
    """
    from scipy.spatial import Delaunay, cKDTree
    k_edge = next((k for k, e in enumerate(ents) if e.dim == 1), None)
    k_surf = next(k for k, e in enumerate(ents) if e.dim == 2)
    tol = 0.1 * r                                        # sag of the chords on a concave curved surface
    for _ in range(n_iter):
        F = np.sort(T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
        _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
        ext = F[cnt[inv.ravel()] == 1]
        fc = P[ext].mean(axis=1)
        bad = [fc[dom.surface_distance(fc) > tol]]
        mid = (P[T[:, [0, 0, 0, 1, 1, 2]]] + P[T[:, [1, 2, 3, 2, 3, 3]]]).reshape(-1, 3) / 2
        out = mid[~dom.inside(mid, tol=1e-6)]
        if len(out):
            out = out[dom.surface_distance(out) > tol]
        bad.append(out)
        B = np.vstack(bad)
        if len(B) == 0:
            break
        Q = dom.project_surface(B); kq = np.full(len(Q), k_surf)
        if k_edge is not None:
            Qe = dom.project_edges(B)
            close = np.linalg.norm(Qe - B, axis=1) < 0.5 * r
            Q[close] = Qe[close]; kq[close] = k_edge
        d, _ = cKDTree(P).query(Q, workers=-1)
        sel = d > 0.15 * r
        Q, kq = Q[sel], kq[sel]
        if len(Q):                                       # points too close to each other: only one kept
            keep = np.ones(len(Q), bool)
            for i, j in cKDTree(Q).query_pairs(0.15 * r):
                if keep[i] and keep[j]:
                    keep[j] = False
            Q, kq = Q[keep], kq[keep]
        if len(Q) == 0:
            break
        P = np.vstack([P, Q]); own = np.concatenate([own, kq])
        T = keep_tets(P, Delaunay(P).simplices, own)
    dims = np.array([ents[k].dim for k in own])
    return P, T, own, dims, dims == 3


# --------------------------------------------------------------------------
# Domain defined by a background mesh (sketches, arbitrary parts)
# --------------------------------------------------------------------------
def _closest_on_segments(p, a, b):
    """Closest points on the segments (a, b)."""
    d = b - a
    t = np.clip(np.einsum("...i,...i->...", p - a, d) / np.maximum(np.einsum("...i,...i->...", d, d), 1e-300), 0, 1)
    return a + t[..., None] * d


def _closest_on_triangles(p, a, b, c):
    """Closest point to p on the triangles (a, b, c) (arrays of the same shape (..., 3))."""
    n = np.cross(b - a, c - a)
    nn = np.maximum(np.einsum("...i,...i->...", n, n), 1e-300)
    q = p - (np.einsum("...i,...i->...", p - a, n) / nn)[..., None] * n
    # barycentric coordinates of the projected point
    w_a = np.einsum("...i,...i->...", np.cross(c - b, q - b), n) / nn
    w_b = np.einsum("...i,...i->...", np.cross(a - c, q - c), n) / nn
    w_c = 1 - w_a - w_b
    inside = (w_a >= 0) & (w_b >= 0) & (w_c >= 0)
    best = q.copy()
    if not inside.all():
        cand = [_closest_on_segments(p, a, b), _closest_on_segments(p, b, c), _closest_on_segments(p, c, a)]
        dist = np.stack([np.einsum("...i,...i->...", x - p, x - p) for x in cand])
        k = dist.argmin(axis=0)
        e = np.where((k == 0)[..., None], cand[0], np.where((k == 1)[..., None], cand[1], cand[2]))
        best = np.where(inside[..., None], q, e)
    return best


class _Domain:
    """Domain defined by a background mesh: membership test, projection on the surface and the sharp edges,
    sampling entities for the random mesher.
    """
    def __init__(self, nodes, blocks, feature_angle):
        """Background tetrahedra, exterior surface, sharp edges and corners of the mesh (nodes, blocks)."""
        from scipy.spatial import cKDTree
        from .interactions import exterior_triangles
        self.nodes = nodes
        tets = []
        for etype, conn in blocks:                       # background tetrahedra (membership test)
            conn = np.asarray(conn, np.int64)
            if etype == "C3D4":
                tets.append(conn)
            else:
                for t in ((0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (1, 4, 5, 6), (3, 4, 6, 7)):
                    tets.append(conn[:, t])
        T = np.concatenate(tets)
        v = _tet_volume(nodes, T)
        T = T[np.abs(v) > 1e-14 * np.abs(v).max()]
        self.tets = T
        x = nodes[T]
        self._ta = x[:, 0]
        M = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)
        self._tinv = np.linalg.inv(M)
        self._tree = cKDTree(x.mean(axis=1))
        self._trad = np.linalg.norm(x - x.mean(axis=1, keepdims=True), axis=2).max()
        vol = 0.0
        for etype, conn in blocks:
            from .meshgen import _hex_volume
            vol += (np.abs(_tet_volume(nodes, np.asarray(conn))).sum() if etype == "C3D4"
                    else _hex_volume(nodes, np.asarray(conn)).sum())
        self.volume = float(vol)
        tri = exterior_triangles(blocks)
        self.tri = tri
        A = nodes[tri]
        self._area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
        keep = self._area > 1e-14 * max(self._area.max(), 1e-300)
        self.tri, self._area = tri[keep], self._area[keep]
        A = nodes[self.tri]
        self._tri_tree = cKDTree(A.mean(axis=1))
        self._tri_rad = np.linalg.norm(A - A.mean(axis=1, keepdims=True), axis=2).max()
        # sharp edges: angle between the normals of the two adjacent triangles > feature_angle
        nrm = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
        self._nrm, self.feature_angle = nrm, float(feature_angle)
        E = np.sort(self.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        owner = np.repeat(np.arange(len(self.tri)), 3)
        o = np.lexsort((E[:, 1], E[:, 0]))
        E, owner = E[o], owner[o]
        uniq, start, cnt = np.unique(E, axis=0, return_index=True, return_counts=True)
        feat = cnt != 2
        two = np.where(cnt == 2)[0]
        c = np.einsum("ij,ij->i", nrm[owner[start[two]]], nrm[owner[start[two] + 1]])
        feat[two] = c < np.cos(np.radians(feature_angle))
        self.seg = uniq[feat]
        # corners: vertices of the sharp edges of degree != 2, or of degree 2 with a change of direction
        corners = []
        if len(self.seg):
            deg = np.bincount(self.seg.ravel(), minlength=len(nodes))
            corners = list(np.where((deg > 0) & (deg != 2))[0])
            for vtx in np.where(deg == 2)[0]:
                s2 = self.seg[(self.seg == vtx).any(axis=1)]
                d = [nodes[s[s != vtx][0]] - nodes[vtx] for s in s2]
                d = [x / np.linalg.norm(x) for x in d]
                if np.dot(d[0], d[1]) > -np.cos(np.radians(feature_angle)):
                    corners.append(vtx)
            S = nodes[self.seg]
            self._seg_len = np.linalg.norm(S[:, 1] - S[:, 0], axis=1)
            self._seg_tree = cKDTree(S.mean(axis=1))
            self._seg_rad = 0.5 * self._seg_len.max()
        self.corners = nodes[np.array(corners, dtype=np.int64)] if len(corners) else np.zeros((0, 3))
        self.lo, self.hi = nodes.min(axis=0), nodes.max(axis=0)
        self.size = float(np.max(self.hi - self.lo))

    def inside(self, p, tol=1e-9):
        """Mask of the points p inside the domain (background tetrahedra, then the nearest surface side)."""
        p = np.atleast_2d(p)
        out = np.zeros(len(p), bool)
        from . import meshkern
        rem = np.arange(len(p))
        for k in (8, 32):                                 # 8 candidates, then 32 for the points not found
            k = min(k, len(self.tets))
            _, idx = self._tree.query(p[rem], k=k, workers=-1)
            idx = np.atleast_2d(idx).reshape(len(rem), -1)
            out[rem] = meshkern.tet_locate(p[rem], idx, self._tinv, self._ta, tol)
            rem = rem[~out[rem]]
            if rem.size == 0 or k == len(self.tets):
                break
        rem = np.where(~out)[0]
        if rem.size:
            # not in a background tetrahedron: gap between warped hexahedra split differently?
            # side of the nearest surface (outward normal); closer than 1e-6 to the surface: outside
            q = self.project_surface(p[rem])
            n = self.normals(p[rem])
            d = p[rem] - q
            dist = np.linalg.norm(d, axis=1)
            out[rem] = (np.einsum("ij,ij->i", d, n) < 0) & (dist > 1e-6 * self.size)
        return out

    def project_surface(self, p):
        """Closest points on the surface of the domain."""
        p = np.atleast_2d(p)
        k = min(8, len(self.tri))
        _, idx = self._tri_tree.query(p, k=k, workers=-1)
        idx = idx.reshape(len(p), -1)
        A = self.nodes[self.tri[idx]]                     # (n, k, 3, 3)
        q = _closest_on_triangles(p[:, None, :], A[:, :, 0], A[:, :, 1], A[:, :, 2])
        d = np.einsum("nki,nki->nk", q - p[:, None], q - p[:, None])
        return q[np.arange(len(p)), d.argmin(axis=1)]

    def normals(self, p):
        """Outward normal of the nearest surface triangle."""
        p = np.atleast_2d(p)
        k = min(8, len(self.tri))
        _, idx = self._tri_tree.query(p, k=k, workers=-1)
        idx = idx.reshape(len(p), -1)
        A = self.nodes[self.tri[idx]]
        q = _closest_on_triangles(p[:, None, :], A[:, :, 0], A[:, :, 1], A[:, :, 2])
        d = np.einsum("nki,nki->nk", q - p[:, None], q - p[:, None])
        return self._nrm[idx[np.arange(len(p)), d.argmin(axis=1)]]

    def surface_distance(self, p):
        """Distance from the points p to the surface."""
        return np.linalg.norm(self.project_surface(p) - p, axis=1)

    def project_edges(self, p):
        """Closest points on the sharp edges."""
        p = np.atleast_2d(p)
        k = min(6, len(self.seg))
        _, idx = self._seg_tree.query(p, k=k, workers=-1)
        idx = idx.reshape(len(p), -1)
        S = self.nodes[self.seg[idx]]
        q = _closest_on_segments(p[:, None, :], S[:, :, 0], S[:, :, 1])
        d = np.einsum("nki,nki->nk", q - p[:, None], q - p[:, None])
        return q[np.arange(len(p)), d.argmin(axis=1)]

    def entities(self, rng):
        """Sampling entities of the domain: corners, sharp edges, surface, volume."""
        ents = []
        C = self.corners
        if len(C):
            ents.append(_Entity(0, 0.0, lambda n: C.copy(), lambda q: q))
        if len(self.seg):
            w = self._seg_len / self._seg_len.sum()

            def smp_e(n):
                """Sample n random points on the sharp edges (weighted by length)."""
                k = rng.choice(len(self.seg), size=n, p=w)
                S = self.nodes[self.seg[k]]
                return S[:, 0] + rng.random((n, 1)) * (S[:, 1] - S[:, 0])
            ents.append(_Entity(1, float(self._seg_len.sum()), smp_e, self.project_edges))
        wa = self._area / self._area.sum()

        def smp_s(n):
            """Sample n random points on the surface (weighted by area)."""
            k = rng.choice(len(self.tri), size=n, p=wa)
            A = self.nodes[self.tri[k]]
            u, v = rng.random(n), rng.random(n)
            f = u + v > 1
            u[f], v[f] = 1 - u[f], 1 - v[f]
            return A[:, 0] + u[:, None] * (A[:, 1] - A[:, 0]) + v[:, None] * (A[:, 2] - A[:, 0])
        ents.append(_Entity(2, float(self._area.sum()), smp_s, self.project_surface))
        box = float(np.prod(self.hi - self.lo))
        frac = max(self.volume / max(box, 1e-300), 1e-3)

        def smp_v(n):
            """Sample points in the volume (rejection in the bounding box)."""
            q = self.lo + rng.random((int(n / frac) + 1, 3)) * (self.hi - self.lo)
            return q[self.inside(q)]
        ents.append(_Entity(3, self.volume, smp_v, lambda q: q))
        return ents

    def misplaced_faces(self, P, T, tol):
        """Exterior faces of the new mesh whose centre is not on the original surface (count)."""
        F = np.sort(T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
        _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
        ext = F[cnt[inv.ravel()] == 1]
        if len(ext) == 0:
            return 0
        return int((self.surface_distance(P[ext].mean(axis=1)) > tol).sum())

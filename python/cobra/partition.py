"""Partitions of sketch profiles for the mapped (structured) mesh.

Partition lines are sketch entities flagged "partition" (line, arc, circle): they are not part of the outline
of the part, they cut the profile into faces. Each 4-sided face is meshed by transfinite interpolation; the
element counts of the edges (line seeds, sizes per direction, otherwise element size) are matched between
neighbouring faces (equal opposite sides), and the shared edges are discretised only once: the mesh is
conforming along the partitions.

    faces = arrangement(entities)            # faces of the profile (boundaries + partitions)
    nodes, quads = partitioned_mesh(entities, h, hdir=None, seeds=None)
    new = smart_partition(entities)          # proposed partition lines ("Smart partition")

Automatic partitioning (auto_partition) tries patterns (O-grids, extensions of re-entrant corners), then a
face-by-face repair (repair_partition), then a guaranteed block decomposition (block_partition); the medial
axis of the profile can also be used (medial_partition).
"""
from __future__ import annotations

import math

import numpy as np

from . import sketch as sk
from .sketch import Curve, SketchError


def is_partition(e) -> bool:
    """Is the entity a partition line?"""
    return bool(e.get("partition"))


def has_partitions(entities) -> bool:
    """Does the sketch contain (non-construction) partition lines?"""
    return any(is_partition(e) and not e.get("construction") for e in entities)


# ------------------------------------------------------------------ curve geometry
def _param(c: Curve, p):
    """Parameter t of the projection of p onto the curve, and distance."""
    p = np.asarray(p, float)
    if c.kind == "line":
        d = c.p1 - c.p0
        L2 = float(d @ d)
        t = float((p - c.p0) @ d) / L2 if L2 > 0 else 0.0
        q = c.p0 + min(max(t, 0.0), 1.0) * d
        return t, float(np.linalg.norm(p - q))
    a = math.atan2(p[1] - c.c[1], p[0] - c.c[0])
    sw = c.sweep
    da = (a - c.a0) % (2 * math.pi) if sw > 0 else (c.a0 - a) % (2 * math.pi)
    t = da / abs(sw)
    if t > 1.0:                                   # outside the arc: nearest end
        d0 = np.linalg.norm(p - c.start); d1 = np.linalg.norm(p - c.end)
        return (0.0, float(d0)) if d0 <= d1 else (1.0, float(d1))
    q = c.points([t])[0]
    return t, float(np.linalg.norm(p - q))


def _intersections(c1: Curve, c2: Curve, tol):
    """Intersection (and contact) points of two curves."""
    out = []
    if c1.kind == "line" and c2.kind == "line":
        d, e = c1.p1 - c1.p0, c2.p1 - c2.p0
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) > 1e-14 * (np.linalg.norm(d) * np.linalg.norm(e)):
            w = c2.p0 - c1.p0
            t = (w[0] * e[1] - w[1] * e[0]) / den
            s = (w[0] * d[1] - w[1] * d[0]) / den
            out.append(c1.p0 + t * d)
            _ = s
    elif c1.kind == "line" or c2.kind == "line":
        ln, ar = (c1, c2) if c1.kind == "line" else (c2, c1)
        d = ln.p1 - ln.p0
        f = ln.p0 - ar.c
        a = float(d @ d); b = 2 * float(f @ d); cc = float(f @ f) - ar.r ** 2
        disc = b * b - 4 * a * cc
        if disc >= -1e-12 * (b * b + 1e-300):
            sq = math.sqrt(max(disc, 0.0))
            for t in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
                out.append(ln.p0 + t * d)
    else:
        dvec = c2.c - c1.c
        dd = float(np.linalg.norm(dvec))
        if 0 < dd <= c1.r + c2.r + tol and dd >= abs(c1.r - c2.r) - tol:
            a = (c1.r ** 2 - c2.r ** 2 + dd ** 2) / (2 * dd)
            hh = math.sqrt(max(c1.r ** 2 - a * a, 0.0))
            m = c1.c + a * dvec / dd
            perp = np.array([-dvec[1], dvec[0]]) / dd
            out += [m + hh * perp, m - hh * perp]
    res = []
    for p in out:                                 # on both curves (tolerance)
        if _param(c1, p)[1] <= tol and _param(c2, p)[1] <= tol:
            res.append(np.asarray(p, float))
    return res


def _split(c: Curve, ts):
    """Pieces of the curve between the parameters ts (sorted, in ]0, 1[)."""
    pieces, rest, t0 = [], c, 0.0
    for t in ts:
        u = (t - t0) / (1.0 - t0)
        a, b = rest.split(u)
        a.ent = b.ent = c.ent
        pieces.append(a)
        rest, t0 = b, t
    pieces.append(rest)
    return pieces


# ------------------------------------------------------------------ planar arrangement
class Face:
    """Face of the arrangement: outer loop and hole loops of half-edges, signed area."""
    def __init__(self, loop, holes, area):
        """loop, holes: [(edge, direction)] cycles; area: signed area of the outer loop."""
        self.loop, self.holes, self.area = loop, holes, area     # [(edge, direction)]; direction +1 / -1


def arrangement(entities):
    """Faces of the profile cut by the partitions: (material faces, edges (Curve, a, b), vertices (N, 2)).
    Raises SketchError if the profile is invalid.
    """
    a = sk.analyze(entities)                      # outline of the part (partitions excluded)
    size = a["size"]
    tol = 1e-7 * size
    curves = []
    for i, e in enumerate(entities):
        if e.get("construction"):
            continue
        c = Curve.from_entity(e, i)
        if c.length() > 10 * tol:
            curves.append(c)
    # vertices: end points and intersections
    pts = []
    for c in curves:
        if not c.closed:
            pts += [c.start, c.end]
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            pts += _intersections(curves[i], curves[j], 10 * tol)
    V = []
    for p in pts:
        if not any(np.linalg.norm(p - q) <= 100 * tol for q in V):
            V.append(np.asarray(p, float))
    # pieces of the curves between vertices
    edges = []                                    # (Curve, vertex a, vertex b)
    vid = lambda p: int(np.argmin([np.linalg.norm(p - q) for q in V]))  # noqa: E731
    for c in curves:
        if c.closed:                              # circle: a vertex at its start (t = 0) counts too
            ts = sorted({round(t % 1.0 if t < 1 - 1e-9 else 0.0, 12) for t, d in (_param(c, q) for q in V)
                         if d <= 100 * tol})
        else:
            ts = sorted({round(t, 12) for t, d in (_param(c, q) for q in V) if d <= 100 * tol and 1e-9 < t < 1 - 1e-9})
        if c.closed and not ts:
            V.append(c.start.copy())
            edges.append((c, len(V) - 1, len(V) - 1))
            continue
        if c.closed:                              # cut circle: start at the first vertex
            t0 = ts[0]
            c = Curve("arc", c=c.c, r=c.r, a0=c.a0 + t0 * c.sweep, sweep=c.sweep, ent=c.ent)
            ts = sorted({round((t - t0) % 1.0, 12) for t in ts if 1e-9 < (t - t0) % 1.0 < 1 - 1e-9})
        for pc in _split(c, ts):
            if pc.length() > 10 * tol:
                edges.append((pc, vid(pc.start), vid(pc.end)))
    # overlapping pieces (partition or pocket outline along the outline): a single copy, the first one
    # (outline of the part before the partitions)
    kept, mids = [], {}
    for c, va, vb in edges:
        key = (min(va, vb), max(va, vb))
        m = c.points([0.5])[0]
        if any(np.linalg.norm(m - q) <= 100 * tol for q in mids.get(key, [])):
            continue
        mids.setdefault(key, []).append(m)
        kept.append((c, va, vb))
    edges = kept
    V = np.array(V)
    # half-edges and traversal of the faces (face on the left)
    out = {}                                      # vertex -> [(angle, half-edge)]
    for k, (c, va, vb) in enumerate(edges):
        for sgn, v in ((1, va), (-1, vb)):
            t = 0.002 if sgn > 0 else 0.998
            p = c.points([t])[0] - V[v]
            out.setdefault(v, []).append((math.atan2(p[1], p[0]), (k, sgn)))
    for v in out:
        out[v].sort()
    head = lambda h: edges[h[0]][2] if h[1] > 0 else edges[h[0]][1]     # noqa: E731

    def nxt(h):
        """Next half-edge of the face on the left of h."""
        v = head(h)
        lst = out[v]
        tw = (h[0], -h[1])
        i = next(j for j, (_, hh) in enumerate(lst) if hh == tw)
        return lst[i - 1][1]                     # previous one counter-clockwise
    seen, cycles = set(), []
    for k in range(len(edges)):
        for sgn in (1, -1):
            h = (k, sgn)
            if h in seen:
                continue
            cyc = []
            while h not in seen:
                seen.add(h)
                cyc.append(h)
                h = nxt(h)
            cycles.append(cyc)

    def poly(cyc):
        """Polygon of a cycle of half-edges (arcs sampled)."""
        P = []
        for k, sgn in cyc:
            c = edges[k][0]
            m = 2 if c.kind == "line" else 17
            t = np.linspace(0, 1, m)[:-1] if sgn > 0 else np.linspace(1, 0, m)[:-1]
            P.append(c.points(t))
        return np.vstack(P)
    polys = [poly(c) for c in cycles]
    areas = [sk._signed_area(p) for p in polys]
    faces = [i for i, A in enumerate(areas) if A > 1e-12 * size ** 2]
    outer_of = [i for i, A in enumerate(areas) if A <= 1e-12 * size ** 2]
    # outer boundaries of nested components -> holes of the smallest face that contains them
    holes = {i: [] for i in faces}
    for j in outer_of:
        probe = polys[j][:1]
        cont = [i for i in faces if j not in () and sk.points_in_polygons(probe, [polys[i]])[0]
                and not _same_component(cycles[i], cycles[j], edges)]
        if cont:
            i = min(cont, key=lambda i: areas[i])
            holes[i].append(j)
    # material faces: interior point inside the original profile
    prof_polys = [sk.discretize_loop(L, size / 400.0) for L in a["loops"]]
    mat = []
    for i in faces:
        P = polys[i]
        hp = [polys[j] for j in holes[i]]
        q = _interior_point(P, hp)
        if q is not None and sk.points_in_polygons(q[None], prof_polys)[0]:
            mat.append(Face(cycles[i], [cycles[j] for j in holes[i]], areas[i]))
    return mat, edges, V


def _same_component(c1, c2, edges):
    """Do the two cycles share an edge (same connected component)?"""
    e1 = {k for k, _ in c1}
    return bool(e1 & {k for k, _ in c2})


def _interior_point(P, holes):
    """Strictly interior point of a polygon (holes excluded): middle of the longest interior interval of a
    horizontal line (boundary and holes cut together).
    """
    lo, hi = P.min(axis=0), P.max(axis=0)
    best = None
    for f in (0.5, 0.37, 0.63, 0.25, 0.75, 0.13, 0.87, 0.43, 0.57, 0.31, 0.69, 0.19, 0.81, 0.07, 0.93):
        y = lo[1] + f * (hi[1] - lo[1])
        xs = []
        for Q in [P] + list(holes):
            a, b = Q, np.roll(Q, -1, axis=0)
            for p0, p1 in zip(a, b):
                if (p0[1] > y) != (p1[1] > y):
                    xs.append(p0[0] + (y - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            w = xs[k + 1] - xs[k]
            if best is None or w > best[0]:
                best = (w, np.array([0.5 * (xs[k] + xs[k + 1]), y]))
        if best is not None and best[0] > 0.2 * (hi[0] - lo[0]):
            break
    return None if best is None else best[1]


# ------------------------------------------------------------------ meshing by faces
def _face_sides(face, edges):
    """Sides (lists of half-edges) of a face: corners where the direction changes by more than 30 degrees."""
    loop = face.loop
    n = len(loop)

    def tang(h, end):
        """Tangent of the half-edge h at its end (end=True) or start."""
        c = edges[h[0]][0]
        if h[1] > 0:
            return c.tangent(1.0 if end else 0.0)
        return -c.tangent(0.0 if end else 1.0)
    corners = []
    for i in range(n):
        t0, t1 = tang(loop[i - 1], True), tang(loop[i], False)
        ang = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1))
        if abs(ang) > sk.CORNER_ANGLE:
            corners.append(i)
    if not corners:
        return [list(loop)]
    sides = []
    for k, c in enumerate(corners):
        e = corners[(k + 1) % len(corners)]
        idx = list(range(c, e)) if e > c else list(range(c, n)) + list(range(0, e))
        sides.append([loop[i] for i in idx])
    return sides


_LAST_INFO = {}


def _free_face(face, edges, pts, h=None):
    """Face meshed freely with quadrangles, conforming to the discretised edges (even counts): triangulation on
    every other boundary point, then 3 quadrangles per triangle, midpoints brought back onto the boundary points.
    """
    L, odd = [], []
    for k, sgn in face.loop:
        q = pts[k] if sgn > 0 else pts[k][::-1]
        L.append(q[:-1][::2])
        odd.append(q[1::2])
    loop = np.vstack(L)
    seg = np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)
    hf = min(float(seg.mean()), 2.0 * h) if h else float(seg.mean())
    P, tri, final = sk.free_triangles([loop], hf, return_loops=True)
    if len(final[0]) != len(loop):
        raise SketchError("free face: boundary not recovered")
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    nodes, q = sk.tris_to_quads(P, tri)
    bnd = sk._boundary_mask(q, len(nodes))
    O = np.vstack(odd)
    for i in np.nonzero(bnd)[0]:
        if i >= len(P):                               # midpoint of a boundary edge -> boundary point
            j = int(np.argmin(np.linalg.norm(O - nodes[i], axis=1)))
            nodes[i] = O[j]
    return sk.smooth(nodes, q, iters=10, fixed=bnd), q


def partitioned_mesh(entities, h, hdir=None, seeds=None, skip=None):
    """Mapped mesh (quadrangles) of a partitioned profile: (nodes (N, 2), quads (M, 4)).
    Each face must have 4 sides (otherwise SketchError: add partitions or use "Smart partition").
    skip(point) -> True: face not meshed (void of a through pocket).
    """
    faces, edges, V = arrangement(entities)
    if skip is not None:
        faces = [f for f in faces if not skip(face_point(f, edges))]
    if not faces:
        raise SketchError("partitioned profile: no face")
    old = dict(sk._SEED_CTX)
    sk._SEED_CTX["hdir"] = (float(hdir[0]), float(hdir[1])) if hdir is not None else None
    sk._SEED_CTX["seeds"] = {int(k): int(v) for k, v in (seeds or {}).items() if int(v) >= 1}
    elen = {}
    for i, e in enumerate(entities):
        try:
            elen[i] = Curve.from_entity(e).length()
        except SketchError:
            pass
    sk._SEED_CTX["elen"] = elen
    try:
        n = []                                   # divisions per edge
        fixed = []
        for c, _, _ in edges:
            sd = sk._curve_seed(c)
            fixed.append(sd is not None)
            n.append(max(1, int(round(sd if sd is not None else sk._curve_metric(c, h)))))
    finally:
        sk._SEED_CTX.update(old)
    bad = []
    fsides = []
    for fi, f in enumerate(faces):
        sides = _face_sides(f, edges) if not f.holes else []
        if len(sides) != 4:
            bad.append(fi)
        fsides.append(sides)
    if bad:
        raise SketchError(f"partitioned profile: {len(bad)} face(s) without 4 sides (holes, 3 or ≥ 5 sides) — "
                          "add partition lines (or use Smart partition) so that every face has 4 sides",
                          [V[edges[faces[i].loop[0][0]][1]] for i in bad])
    free = set()
    _LAST_INFO.clear()
    try:
        n = _match_counts(n, fixed, fsides, edges, relax=False)
    except SketchError:
        if not any(fixed):
            raise
        # different seeds on opposite sides: faces carrying a seed are meshed freely (quadrangles)
        free = {fi for fi, sides in enumerate(fsides) if any(fixed[k] for sd in sides for k, _ in sd)}
        try:
            n = _match_counts(n, fixed, fsides, edges, free=free, relax=False)
        except SketchError:
            # even count required on the edges of a free face: odd seeds rounded up to the next even number
            fe = {k for fi in free for sd in fsides[fi] for k, _ in sd}
            n2 = [v + 1 if (fixed[k] and k in fe and v % 2) else v for k, v in enumerate(n)]
            try:
                rounded = sum(1 for a_, b_ in zip(n, n2) if a_ != b_)
                n = _match_counts(n2, fixed, fsides, edges, free=free, relax=False)
                _LAST_INFO["rounded"] = rounded
            except SketchError:
                free = set()
                n = _match_counts(n, fixed, fsides, edges)
    _LAST_INFO["free_faces"] = len(free)
    # single discretisation of each edge
    pts = [sk._curve_pts(c, n[k]) for k, (c, _, _) in enumerate(edges)]

    def side_pts(side):
        """Points along a side (concatenated half-edges, shared points not repeated)."""
        P = []
        for k, sgn in side:
            q = pts[k] if sgn > 0 else pts[k][::-1]
            P.append(q if not P else q[1:])
        return np.vstack(P)
    nodes, quads, off = [], [], 0
    for fi, sides in enumerate(fsides):
        if fi in free:
            P, q = _free_face(faces[fi], edges, pts, h)
            nodes.append(P); quads.append(q + off); off += len(P)
            continue
        B, R, T, L = side_pts(sides[0]), side_pts(sides[1]), side_pts(sides[2])[::-1], side_pts(sides[3])[::-1]
        P, q = sk.coons(B, R, T, L)
        if not sk._quad_ok(P, q).all():
            P = sk._untangle(P, q)
            if not sk._quad_ok(P, q).all():
                raise SketchError("partitioned profile: a face cannot be mapped without inverted elements "
                                  "(very distorted 4-sided face) — add partitions", [P.mean(axis=0)])
        nodes.append(P); quads.append(q + off); off += len(P)
    size = float(np.max(np.ptp(V, axis=0))) if len(V) else 1.0
    nodes, quads = sk._merge_points(np.vstack(nodes), np.vstack(quads), 1e-9 * size)
    # smoothing: the nodes of the automatic partition lines ("Smart partition") are free, those of the
    # outline, of the pocket outlines and of the drawn partitions stay in place
    keep = [pts[k] for k, (c, _, _) in enumerate(edges)
            if not (0 <= c.ent < len(entities) and entities[c.ent].get("auto"))]
    if keep and len(keep) < len(edges):
        tol = 1e-9 * size
        kq = {tuple(r) for r in np.round(np.vstack(keep) / tol).astype(np.int64).tolist()}
        nq = np.round(nodes / tol).astype(np.int64)
        fixed = np.array([tuple(r) in kq for r in nq.tolist()]) | sk._boundary_mask(quads, len(nodes))
        sm = sk.smooth(nodes, quads, iters=25, fixed=fixed, relax=0.5)
        if sk._min_sin(sm, quads) > sk._min_sin(nodes, quads):    # smoothing kept if it improves the quality
            nodes = sm
    return nodes, quads


def _cycle_poly(cyc, edges):
    """Polygon of a cycle of half-edges (arcs sampled with 16 segments)."""
    P = []
    for k, sgn in cyc:
        c = edges[k][0]
        m = 2 if c.kind == "line" else 17
        t = np.linspace(0, 1, m)[:-1] if sgn > 0 else np.linspace(1, 0, m)[:-1]
        P.append(c.points(t))
    return np.vstack(P)


def face_point(face, edges):
    """Interior point of a face of the arrangement."""
    q = _interior_point(_cycle_poly(face.loop, edges), [_cycle_poly(h, edges) for h in face.holes])
    return q if q is not None else _cycle_poly(face.loop, edges).mean(axis=0)


def conforming_triangulation(faces, edges, pts, h):
    """Conforming free triangulation of the faces of the arrangement: each edge is discretised only once
    (pts[k], points along the edge k) and shared by its two faces; the subdivisions made by the boundary
    recovery are carried over to the neighbouring face. Returns (nodes (N, 2), triangles (M, 3), face of each
    triangle, constrained edges (K, 2)).
    """
    pts = [np.asarray(p, float).copy() for p in pts]
    size = max(float(np.max(np.ptp(np.vstack(pts), axis=0))), 1e-300)
    for _ in range(8):
        nodes, tris, fid, cons, off = [], [], [], [], 0
        inserts = {}
        for fi, f in enumerate(faces):
            loops, labels = [], []
            for cyc in [f.loop] + list(f.holes):
                L, lab = [], []
                for k, sgn in cyc:
                    q = pts[k] if sgn > 0 else pts[k][::-1]
                    m = len(q) - 1
                    L.append(q[:-1])
                    lab += [(k, j if sgn > 0 else m - j - 1) for j in range(m)]
                loops.append(np.vstack(L)); labels.append(lab)
            hf = min(h, max(float(np.max(np.ptp(loops[0], axis=0))) / 2.0, 1e-300))
            P, tri, final = sk.free_triangles(loops, hf, return_loops=True)
            for L0, Lf, lab in zip(loops, final, labels):
                if len(Lf) == len(L0):
                    continue
                i0 = 0
                for q in Lf:
                    if i0 < len(L0) and np.array_equal(q, L0[i0]):
                        i0 += 1
                        continue
                    k, seg = lab[i0 - 1]
                    inserts.setdefault(k, []).append((seg, q))
            nb = sum(len(x) for x in final)
            b0 = 0
            for Lf in final:                           # constrained edges: boundaries of the face
                i = np.arange(len(Lf)) + b0 + off
                cons.append(np.column_stack([i, np.roll(i, -1)])); b0 += len(Lf)
            _ = nb
            nodes.append(P); tris.append(tri + off); fid.append(np.full(len(tri), fi)); off += len(P)
        if not inserts:
            break
        for k, lst in inserts.items():                 # points added on the edges (in order)
            p = pts[k]
            new = []
            for j in range(len(p) - 1):
                new.append(p[j])
                extra = [q for s_, q in lst if s_ == j]
                extra = sorted(extra, key=lambda q: float(np.linalg.norm(q - p[j])))
                for q in extra:
                    if all(np.linalg.norm(q - r) > 1e-12 * size for r in new[-1:]):
                        new.append(q)
            new.append(p[-1])
            pts[k] = np.array(new)
    else:
        raise SketchError("free mesh of the partitioned profile: boundaries not recovered")
    nodes, tris, cons = np.vstack(nodes), np.vstack(tris), np.vstack(cons)
    q = np.round(nodes / (1e-9 * size)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return nodes[first], inv[tris], np.concatenate(fid), inv[cons]


def partitioned_free_mesh(entities, h, quads, seeds=None, skip=None):
    """Conforming free mesh of a partitioned profile (pocket outlines, partitions): triangles, or quadrangles
    (3 per triangle); the nodes stay on the partition lines.
    """
    faces, edges, V = arrangement(entities)
    if skip is not None:
        faces = [f for f in faces if not skip(face_point(f, edges))]
    if not faces:
        raise SketchError("partitioned profile: no face")
    ht = 2.0 * h if quads else h
    old = dict(sk._SEED_CTX)
    sk._SEED_CTX["hdir"] = None
    sk._SEED_CTX["seeds"] = {int(k): int(v) for k, v in (seeds or {}).items() if int(v) >= 1}
    elen = {}
    for i, e in enumerate(entities):
        try:
            elen[i] = Curve.from_entity(e).length()
        except SketchError:
            pass
    sk._SEED_CTX["elen"] = elen
    try:
        pts = []
        for c, _, _ in edges:
            sd = sk._curve_seed(c)
            n = max(1, int(round(sd if sd is not None else sk._curve_metric(c, ht))))
            if quads and sd is not None:
                n = max(1, int(round(sd / 2.0)))       # 2 quadrangles per triangle segment
            pts.append(sk._curve_pts(c, n))
    finally:
        sk._SEED_CTX.update(old)
    P, tri, _, cons = conforming_triangulation(faces, edges, pts, ht)
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    if not quads:
        return P, tri
    nodes, q = sk.tris_to_quads(P, tri)
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    u = np.unique(e, axis=0)
    cs = np.sort(cons, axis=1)
    pos = np.searchsorted(u[:, 0] * (u.max() + 1) + u[:, 1], cs[:, 0] * (u.max() + 1) + cs[:, 1])
    fixed = np.zeros(nodes.shape[0], bool)
    fixed[cs.ravel()] = True
    fixed[P.shape[0] + pos] = True                    # midpoints of the constrained edges
    fixed |= sk._boundary_mask(q, nodes.shape[0])
    return sk.smooth(nodes, q, iters=6, fixed=fixed), q


def _match_counts(n, fixed, fsides, edges, free=(), relax=True):
    """Element counts of the edges such that the opposite sides of each face are equal, as close as possible to
    the requested counts (integer linear program; fallback: increase of the sides that are too short).
    """
    import numpy as _np
    ne = len(n)
    rows = []
    free = set(free)
    for fi, sides in enumerate(fsides):
        if fi in free:                                   # freely meshed face: no equal opposite sides
            continue
        for a_, b_ in ((0, 2), (1, 3)):
            r = _np.zeros(ne)
            for k, _ in sides[a_]:
                r[k] += 1
            for k, _ in sides[b_]:
                r[k] -= 1
            if _np.any(r):
                rows.append(r)
    even = sorted({k for fi in free for sd in fsides[fi] for k, _ in sd})   # edges of the free faces: even count
    if not rows and not even:
        return n
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
    except ImportError:
        milp = None
    if milp is not None:
        A = _np.array(rows) if rows else _np.zeros((0, ne))
        t = _np.asarray(n, float)
        # variables: n_k (integers), p_k >= n_k - t_k, m_k >= t_k - n_k; relative deviations, a count that is
        # too small (mesh coarser than requested) costs much more than one that is too large
        w = 1.0 / _np.maximum(t, 1.0)
        arcs = _np.array([edges[k][0].kind != "line" for k in range(ne)])
        c = _np.concatenate([_np.zeros(ne), w, _np.where(arcs, 25.0, 4.0) * w])   # arcs: faithful chord
        I, Z = _np.eye(ne), _np.zeros((ne, ne))
        ZA = _np.zeros_like(A)
        c = _np.concatenate([c, _np.zeros(ne)])
        cons = [LinearConstraint(_np.hstack([I, -I, Z, Z]), -_np.inf, t),       # n - p <= t
                LinearConstraint(_np.hstack([-I, Z, -I, Z]), -_np.inf, -t)]     # t - n <= m
        if rows:
            cons.insert(0, LinearConstraint(_np.hstack([A, ZA, ZA, ZA]), 0.0, 0.0))
        if even:                                          # n_k = 2 q_k
            E = _np.zeros((len(even), ne)); E[_np.arange(len(even)), even] = 1.0
            cons.append(LinearConstraint(_np.hstack([E, _np.zeros_like(E), _np.zeros_like(E), -2.0 * E]), 0.0, 0.0))
        mins = _np.array([max(1, edges[k][0].min_segments()) if edges[k][0].kind != "line" else 1
                          for k in range(ne)], float)
        lo = _np.concatenate([_np.where(fixed, t, _np.minimum(mins, t)), _np.zeros(3 * ne)])
        hi = _np.concatenate([_np.where(fixed, t, _np.inf), _np.full(3 * ne, _np.inf)])
        integ = _np.concatenate([_np.ones(ne), _np.zeros(2 * ne), _np.ones(ne)])
        import time as _t
        _t0 = _t.time()
        res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(lo, hi),
                   options={"time_limit": 2.0, "mip_rel_gap": 0.02})
        if _DEBUG:
            print("milp", ne, A.shape, res.status, round(_t.time() - _t0, 2), flush=True)
        if (res.x is None or res.status not in (0, 1)) and not relax:
            raise SketchError("partitioned profile: the line seeds cannot be honoured with a mapped mesh")
        if res.x is None or res.status not in (0, 1):                 # incompatible seeds: seeds relaxed
            lo[:ne] = 1.0; hi[:ne] = _np.inf
            res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(lo, hi),
                   options={"time_limit": 2.0, "mip_rel_gap": 0.02})
        if res.x is not None and res.status in (0, 1):
            m = _np.round(res.x[:ne]).astype(int)
            if (not rows or _np.all(A @ m == 0)) and _np.all(m >= 1) and all(m[k] % 2 == 0 for k in even):
                return [int(v) for v in m]
        raise SketchError("partitioned profile: element counts cannot be matched between faces (incompatible "
                          "partition layout)")
    n = list(n)
    for _ in range(500):
        changed = False
        for sides in fsides:
            for a_, b_ in ((0, 2), (1, 3)):
                sa = sum(n[k] for k, _ in sides[a_]); sb = sum(n[k] for k, _ in sides[b_])
                if sa == sb:
                    continue
                low = sides[a_] if sa < sb else sides[b_]
                cand = [k for k, _ in low if not fixed[k]] or [k for k, _ in low]
                k = max(cand, key=lambda k: edges[k][0].length() / n[k])
                n[k] += abs(sa - sb)
                changed = True
        if not changed:
            return n
    raise SketchError("partitioned profile: element counts cannot be matched between faces")


# ------------------------------------------------------------------ automatic partitioning
def _line(p, q):
    """Automatic partition line entity from p to q."""
    return {"type": "line", "p1": [float(p[0]), float(p[1])], "p2": [float(q[0]), float(q[1])], "partition": True,
            "auto": True}


def _ray_hit(p, d, polys, tmin=1e-9):
    """First intersection of the ray p + t d (t > tmin) with the (closed) polygons: (t, point) or None."""
    best = None
    for P in polys:
        A, B = P, np.roll(P, -1, axis=0)
        E = B - A
        den = d[0] * E[:, 1] - d[1] * E[:, 0]
        w = A - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * E[:, 1] - w[:, 1] * E[:, 0]) / den
            u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
        ok = (np.abs(den) > 1e-300) & (t > tmin) & (u >= -1e-9) & (u <= 1 + 1e-9)
        if ok.any():
            tt = float(t[ok].min())
            if best is None or tt < best:
                best = tt
    return None if best is None else (best, p + best * d)


def smart_partition(entities):
    """Partition lines proposed from the topology of the profile ("partition"/"auto" entities):
    disc: O-grid; circular holes: square around the hole + diagonals (O-ring), joined to the corners of the cell
    of the hole; several holes: separator lines between holes; re-entrant corners: extension of a side up to the
    boundary. The automatic partitions already present are replaced.
    """
    base = [e for e in entities if not (is_partition(e) and e.get("auto"))]
    prof = [e for e in base if not is_partition(e)]
    a = sk.analyze(prof)
    size = a["size"]
    new = []
    for reg in a["regions"]:
        outer = reg["outer"]
        opoly = sk.discretize_loop(outer, size / 400.0)
        circles = [(np.asarray(L[0].c, float), float(L[0].r)) for L in reg["holes"] if len(L) == 1 and L[0].closed]
        hpolys = [sk.discretize_loop(L, size / 400.0) for L in reg["holes"]]
        # 1. full disc: O-grid
        if len(outer) == 1 and outer[0].closed and not reg["holes"]:
            c, R = outer[0].c, outer[0].r
            s = 0.45 * R / math.sqrt(2) * math.sqrt(2)
            sq = [c + s * np.array(v) / math.sqrt(2) for v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            for k in range(4):
                new.append(_line(sq[k], sq[(k + 1) % 4]))
                d = (sq[k] - c) / np.linalg.norm(sq[k] - c)
                new.append(_line(sq[k], c + R * d))
            continue
        # 2. re-entrant corners: extension of the shorter side up to the boundary
        loop = outer
        polys_all = [opoly] + hpolys
        ext = []
        for i in range(len(loop)):
            c0, c1 = loop[i - 1], loop[i]
            t0, t1 = c0.tangent(1.0), c1.tangent(0.0)
            ang = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1))
            if ang < -math.radians(30):                # right turn on a counter-clockwise outline: re-entrant corner
                p = c1.start
                best = None
                for d in (t0, -t1):
                    hit = _ray_hit(p, d, polys_all, tmin=1e-6 * size)
                    if hit is not None and (best is None or hit[0] < best[0]):
                        best = hit
                if best is not None:
                    ext.append(_line(p, best[1]))
        new += ext
        # 3. circular holes: cells (separators), then an O-ring in each cell
        if not circles:
            continue
        cells = _hole_cells(circles, opoly, size)
        seps = cells["lines"]
        new += seps
        sep_polys = [np.array([l_["p1"], l_["p2"]]) for l_ in seps]
        snap_x, snap_y = [], []
        for (c, r), box in zip(circles, cells["boxes"]):
            x0, y0, x1, y1 = box
            amax = min(c[0] - x0, x1 - c[0], c[1] - y0, y1 - c[1])
            # distance to the outline (non-orthogonal)
            dmin = float(np.min(np.linalg.norm(opoly - c, axis=1)))
            amax = min(amax, dmin / math.sqrt(2))
            a_ = min(2.0 * r, 0.75 * amax + 0.25 * r) if amax > 1.25 * r else None
            if a_ is None or a_ <= 1.15 * r:
                continue                               # too close to the boundary: no ring
            # sides of the square snapped onto the horizontal / vertical lines already created (no thin strip)
            sides = [c[0] - a_, c[1] - a_, c[0] + a_, c[1] + a_]
            for k in range(4):
                lines_ = snap_x if k % 2 == 0 else snap_y
                if lines_:
                    w = min(lines_, key=lambda v: abs(v - sides[k]))
                    lim = (box[k] if k < 2 else box[k])
                    inside_box = (box[0] < w < box[2]) if k % 2 == 0 else (box[1] < w < box[3])
                    if abs(w - sides[k]) < 0.35 * a_ and abs(w - c[k % 2]) > 1.15 * r and inside_box:
                        sides[k] = w
                    _ = lim
            snap_x += [sides[0], sides[2]]; snap_y += [sides[1], sides[3]]
            sq = [np.array(v) for v in ((sides[2], sides[3]), (sides[0], sides[3]), (sides[0], sides[1]), (sides[2], sides[1]))]
            for k in range(4):
                new.append(_line(sq[k], sq[(k + 1) % 4]))
                d = (sq[k] - c) / np.linalg.norm(sq[k] - c)
                new.append(_line(c + r * d, sq[k]))      # diagonal towards the hole
            walls = [opoly] + [np.vstack([s_, s_[::-1]]) for s_ in sep_polys] + hpolys
            if _orth(outer, size):
                # orthogonal outline: sides of the square extended up to the boundary (rectangular faces)
                for p in sq:
                    for d in (np.array([np.sign(p[0] - c[0]), 0.0]), np.array([0.0, np.sign(p[1] - c[1])])):
                        hit = _ray_hit(p, d, walls, tmin=1e-6 * size)
                        if hit is not None and hit[0] > 1e-6 * size:
                            new.append(_line(p, hit[1]))
                continue
            # curved outline: corners of the square joined to the boundary along the diagonals (or to the cell
            # corner)
            corners = _cell_corners(box, opoly, outer)
            for k, p in enumerate(sq):
                d = (p - c) / np.linalg.norm(p - c)
                tgt = None
                cand = [q for q in corners if np.linalg.norm(q - p) > 0 and
                        float((q - p) @ d) / np.linalg.norm(q - p) > math.cos(math.radians(20))]
                if cand:
                    tgt = min(cand, key=lambda q: float(np.linalg.norm(q - p)))
                else:
                    hit = _ray_hit(p, d, walls, tmin=1e-6 * size)
                    if hit is not None:
                        tgt = hit[1]
                if tgt is not None:
                    new.append(_line(p, tgt))
    return base + _dedupe(new, size)


def _orth(loop, size):
    """Is the loop made only of horizontal and vertical lines?"""
    tol = 1e-9 * size
    for c in loop:
        if c.kind != "line":
            return False
        d = c.end - c.start
        if abs(d[0]) > tol and abs(d[1]) > tol:
            return False
    return True


def _dedupe(lines, size):
    """Lines without the degenerate ones and duplicates (in either direction)."""
    out = []
    for l_ in lines:
        p, q = np.asarray(l_["p1"]), np.asarray(l_["p2"])
        if np.linalg.norm(q - p) <= 1e-6 * size:
            continue
        if any((np.linalg.norm(p - np.asarray(o["p1"])) + np.linalg.norm(q - np.asarray(o["p2"])) < 1e-6 * size) or
               (np.linalg.norm(p - np.asarray(o["p2"])) + np.linalg.norm(q - np.asarray(o["p1"])) < 1e-6 * size)
               for o in out):
            continue
        out.append(l_)
    return out


def _clip_line(p, d, polys, size):
    """Segment of the line p + t d (on both sides of p) up to the first boundaries hit."""
    h1 = _ray_hit(p, d, polys, 1e-9 * size)
    h2 = _ray_hit(p, -d, polys, 1e-9 * size)
    if h1 is None or h2 is None:
        return None
    return h2[1], h1[1]


def _hole_cells(circles, opoly, size):
    """Separators between holes (vertical between columns, horizontal within a column) and box of the cell of
    each hole.
    """
    lo, hi = opoly.min(axis=0), opoly.max(axis=0)
    order = sorted(range(len(circles)), key=lambda i: circles[i][0][0])
    lines, boxes = [], [None] * len(circles)
    # columns: groups of holes separable in x
    cols, cur = [], [order[0]]
    for i in order[1:]:
        prev_max = max(circles[j][0][0] + circles[j][1] for j in cur)
        if circles[i][0][0] - circles[i][1] > prev_max:
            cols.append(cur); cur = [i]
        else:
            cur.append(i)
    cols.append(cur)
    xs = [lo[0]]
    for a_, b_ in zip(cols[:-1], cols[1:]):
        xa = max(circles[j][0][0] + circles[j][1] for j in a_)
        xb = min(circles[j][0][0] - circles[j][1] for j in b_)
        x = 0.5 * (xa + xb)
        ym = np.mean([circles[j][0][1] for j in a_ + b_])
        seg = _clip_line(np.array([x, ym]), np.array([0.0, 1.0]), [opoly], size)
        if seg is not None:
            lines.append(_line(*seg))
        xs.append(x)
    xs.append(hi[0])
    for ci, col in enumerate(cols):
        x0, x1 = xs[ci], xs[ci + 1]
        col = sorted(col, key=lambda i: circles[i][0][1])
        ys = [lo[1]]
        for a_, b_ in zip(col[:-1], col[1:]):
            y = 0.5 * (circles[a_][0][1] + circles[a_][1] + circles[b_][0][1] - circles[b_][1])
            xm = 0.5 * (circles[a_][0][0] + circles[b_][0][0])
            walls = [opoly] + [np.array([[x0, lo[1] - size], [x0, hi[1] + size]]),
                               np.array([[x1, lo[1] - size], [x1, hi[1] + size]])]
            walls = [w if len(w) > 2 else np.vstack([w, w[::-1]]) for w in walls]
            seg = _clip_line(np.array([xm, y]), np.array([1.0, 0.0]), walls, size)
            if seg is not None:
                lines.append(_line(*seg))
            ys.append(y)
        ys.append(hi[1])
        for k, i in enumerate(col):
            boxes[i] = (x0, ys[k], x1, ys[k + 1])
    return {"lines": lines, "boxes": boxes}


def _cell_corners(box, opoly, outer):
    """Angular vertices of the outline and corners of the cell box lying in the box."""
    x0, y0, x1, y1 = box
    pts = [np.array(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    inside = lambda q: sk.points_in_polygons(q[None], [opoly])[0] or float(np.min(np.linalg.norm(opoly - q, axis=1))) < 1e-9  # noqa: E731
    out = [p for p in pts if inside(p) or _on_poly(p, opoly)]
    for i in range(len(outer)):
        c0, c1 = outer[i - 1], outer[i]
        t0, t1 = c0.tangent(1.0), c1.tangent(0.0)
        ang = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1))
        p = c1.start
        if abs(ang) > sk.CORNER_ANGLE and x0 - 1e-12 <= p[0] <= x1 + 1e-12 and y0 - 1e-12 <= p[1] <= y1 + 1e-12:
            out.append(np.asarray(p, float))
    return out


def _on_poly(p, P):
    """Is the point p on the polygon P (within a relative tolerance)?"""
    A, B = P, np.roll(P, -1, axis=0)
    d = sk.distance_to_segments(p[None], A, B)
    return float(np.min(d)) < 1e-9 * max(float(np.max(np.ptp(P, axis=0))), 1e-300)


def bad_faces(entities) -> int:
    """Number of faces of the partitioned profile that do not have 4 sides (0: mapped mesh by faces possible)."""
    faces, edges, _ = arrangement(entities)
    return sum(1 for f in faces if f.holes or len(_face_sides(f, edges)) != 4)


# ------------------------------------------------------------------ generic repair (all faces with 4 sides)
def _face_polys(face, edges, m=33):
    """(outer polygon, hole polygons) of a face (arcs sampled with m points)."""
    def poly(cyc):
        """Polygon of a cycle of half-edges."""
        P = []
        for k, sgn in cyc:
            c = edges[k][0]
            n = 2 if c.kind == "line" else m
            t = np.linspace(0, 1, n)[:-1] if sgn > 0 else np.linspace(1, 0, n)[:-1]
            P.append(c.points(t))
        return np.vstack(P)
    return poly(face.loop), [poly(h) for h in face.holes]


def _inside_face(Q, outer, holes):
    """Mask of the points Q inside the face (outer polygon, holes excluded)."""
    m = sk.points_in_polygons(Q, [outer])
    for H in holes:
        m &= ~sk.points_in_polygons(Q, [H])
    return m


def _seg_inside(p, q, outer, holes, size):
    """Is the segment p-q inside the face (end points on the boundary allowed)?"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if np.linalg.norm(q - p) <= 1e-6 * size:
        return False
    t = np.linspace(0.01, 0.99, 41)[:, None]
    Q = p + t * (q - p)
    if not _inside_face(Q, outer, holes).all():
        return False
    A = np.vstack([outer] + holes)
    B = np.vstack([np.roll(outer, -1, axis=0)] + [np.roll(H, -1, axis=0) for H in holes])
    d = sk.distance_to_segments(Q[2:-2], A, B)
    return bool(d.min() > 1e-4 * size)


def _ray_exact(p, d, edges, size):
    """First (exact) hit point of the ray p + t d, t > 0, on an edge of the arrangement."""
    ray = Curve("line", p0=np.asarray(p, float), p1=np.asarray(p, float) + 4.0 * size * np.asarray(d, float))
    best, bt = None, None
    for c, _, _ in edges:
        for q in _intersections(ray, c, 1e-9 * size):
            t = float((q - p) @ d)
            if t > 1e-6 * size and (bt is None or t < bt):
                best, bt = q, t
    return best


def _side_point(side, edges, frac):
    """Point at the fraction frac (of the length) of a side (list of half-edges)."""
    L = [edges[k][0].length() for k, _ in side]
    tot = sum(L)
    s = frac * tot
    for (k, sgn), l in zip(side, L):
        if s <= l or (k, sgn) == side[-1]:
            u = min(max(s / l, 0.0), 1.0) if l > 0 else 0.0
            return edges[k][0].points([u if sgn > 0 else 1.0 - u])[0]
        s -= l
    return None


def _half_start(h, edges):
    """Start point of the half-edge h."""
    c = edges[h[0]][0]
    return c.start if h[1] > 0 else c.end


def _ang(u, v):
    """Angle (rad) between two directions."""
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu <= 0 or nv <= 0:
        return 0.0
    return math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv))))


def _ogrid_params(side, edges, size):
    """4 positions (length fractions) of an O-grid on a smooth outline: midpoints of the arcs and of the lines
    closest to the quarters (rounded rectangle: midpoints of the fillets; slot: midpoints of the half-circles and
    of the straight sides).
    """
    feats, acc = [], 0.0
    segs = []                                          # pieces: curves of the same support merged
    for k, sgn in side:
        c = edges[k][0]
        L = c.length()
        key = ("line",) if c.kind == "line" else ("arc", round(c.c[0] / (1e-6 * size)), round(c.c[1] / (1e-6 * size)),
                                                    round(c.r / (1e-6 * size)))
        if segs and segs[-1][0] == key and (key[0] == "arc" or np.linalg.norm(np.cross(
                np.append(edges[segs[-1][3]][0].tangent(0.5), 0), np.append(c.tangent(0.5), 0))) < 1e-9):
            segs[-1][2] += L
        else:
            segs.append([key, acc, L, k])
        acc += L
    tot = acc
    if tot <= 0:
        return (0.0, 0.25, 0.5, 0.75)
    for key, a, L, _ in segs:
        feats.append(((a + 0.5 * L) / tot, key[0] == "arc"))
    arcs = [f for f, isarc in feats if isarc]
    t0 = arcs[0] if arcs else 0.0
    if len(feats) < 4:
        return tuple((t0 + 0.25 * k) % 1.0 for k in range(4))
    out = []
    for k in range(4):
        tgt = (t0 + 0.25 * k) % 1.0
        f = min((f for f, _ in feats if f not in out), key=lambda f: min(abs(f - tgt), 1 - abs(f - tgt)))
        out.append(f if min(abs(f - tgt), 1 - abs(f - tgt)) < 0.15 else tgt)
    srt = sorted(out, key=lambda f: (f - t0) % 1.0)
    return tuple(srt)


def _arc_ent(p1, pm, p2):
    """Automatic partition arc entity through p1, pm, p2."""
    return {"type": "arc", "p1": [float(p1[0]), float(p1[1])], "pm": [float(pm[0]), float(pm[1])],
            "p2": [float(p2[0]), float(p2[1])], "partition": True, "auto": True}


def _offset_ring(hs, edges, delta, size, tang):
    """Ring around a hole with 2 or 4 sides (each a single curve): curves offset by delta towards the face
    (parallel lines, concentric arcs), corners at the intersections of the offset curves. Returns (ring entities,
    box points, outward directions) or None.
    """
    lft = lambda t: np.array([-t[1], t[0]])                                       # noqa: E731
    offs = []
    for sd in hs:
        if len(sd) != 1:
            return None
        k, sgn = sd[0]
        c = edges[k][0]
        cc = c if sgn > 0 else c.reversed()
        m = cc.points([0.5])[0]
        n = lft(cc.tangent(0.5))
        if cc.kind == "line":
            offs.append(("line", cc.p0 + delta * n, cc.p1 + delta * n, None, None, cc, m + delta * n))
        else:
            rad = (m - cc.c) / cc.r
            r2 = cc.r + delta if float(n @ rad) > 0 else cc.r - delta
            if r2 <= 0.05 * cc.r:
                return None
            offs.append(("arc", None, None, cc.c, r2, cc, cc.c + r2 * rad))
    ns = len(offs)
    corners = []
    for k in range(ns):                         # corner k: between the offset curve k - 1 and the curve k
        a, b = offs[k - 1], offs[k]
        p0 = b[5].start
        cands = []

        def curve(o):
            """Full extended curve of an offset item (long line or full circle) for the intersections."""
            if o[0] == "line":
                d = o[2] - o[1]
                return Curve("line", p0=o[1] - 3 * d, p1=o[2] + 3 * d)
            return Curve("arc", c=o[3], r=o[4], a0=0.0, sweep=2 * math.pi)
        cands = _intersections(curve(a), curve(b), 1e-9 * size)
        if not cands:
            return None
        corners.append(min(cands, key=lambda q: float(np.linalg.norm(q - p0))))
    ents, pts, dirs = [], [], []
    for k in range(ns):
        o = offs[k]
        q0, q1 = corners[k], corners[(k + 1) % ns]
        if o[0] == "line":
            mid = 0.5 * (q0 + q1)
            ents += [_line(q0, mid), _line(mid, q1)]
        else:
            a0 = math.atan2(*(q0 - o[3])[::-1]); a1 = math.atan2(*(q1 - o[3])[::-1])
            am = math.atan2(*(o[6] - o[3])[::-1])
            # half-arcs through the offset midpoint
            mid = o[6]
            for pa, pb in ((q0, mid), (mid, q1)):
                aa, ab = math.atan2(*(pa - o[3])[::-1]), math.atan2(*(pb - o[3])[::-1])
                d_ = (ab - aa + math.pi) % (2 * math.pi) - math.pi
                pm = o[3] + o[4] * np.array([math.cos(aa + 0.5 * d_), math.sin(aa + 0.5 * d_)])
                ents.append(_arc_ent(pa, pm, pb))
            _ = (a0, a1, am)
        cm = o[5].points([0.5])[0]
        ents.append(_line(cm, mid))                          # radial line at the middle of the side
        pts.append(mid); dirs.append(mid - cm)
        cs = o[5].start
        ents.append(_line(cs, q0))                          # radial line at the corner
    # points of the box joined to the boundary: corners
    for k in range(ns):
        cs = offs[k][5].start
        pts.append(corners[k]); dirs.append(corners[k] - cs)
    dirs = [d / max(np.linalg.norm(d), 1e-300) for d in dirs]
    return ents, pts, dirs


def _face_lines(face, edges, size, use=None):
    """Partition lines that bring the face closer to a decomposition into 4-sided faces (one step)."""
    outer, holes = _face_polys(face, edges)
    ok = lambda p, q: _seg_inside(p, q, outer, holes, size)       # noqa: E731
    lim = sk.CORNER_ANGLE + math.radians(4.0)

    def tang(h, end):
        """Tangent of the half-edge h at its end (end=True) or start."""
        c = edges[h[0]][0]
        return c.tangent(1.0 if end else 0.0) if h[1] > 0 else -c.tangent(0.0 if end else 1.0)

    # 1. hole: ring (box around the hole joined to 4 points of the hole) and diagonals up to the boundary
    if face.holes:
        hc = face.holes[0]
        hf = Face(hc, [], 0.0)
        hs = _face_sides(hf, edges)
        if len(hs) == 4:
            pts = [_half_start(sd[0], edges) for sd in hs]
        else:
            pts = [_side_point(list(hc), edges, f) for f in (0.0, 0.25, 0.5, 0.75)]
        c = np.mean(holes[0], axis=0)
        # a. offset ring (sides of the hole made of a single curve: lines, arcs) and rays from its corners
        if len(hs) in (2, 4):
            R0 = float(np.max(np.ptp(holes[0], axis=0)))
            for lam in (0.35, 0.25, 0.15, 0.08):
                ring = _offset_ring(hs, edges, lam * R0, size, tang)
                if ring is None:
                    continue
                ents_r, rp, rd = ring
                okr = True
                for e_ in ents_r:
                    cv = Curve.from_entity(e_)
                    P_ = cv.points(np.linspace(0.0, 1.0, 9 if cv.kind != "line" else 2))
                    if not all(ok(P_[i], P_[i + 1]) for i in range(len(P_) - 1)):
                        okr = False
                        break
                if not okr:
                    continue
                k4 = len(hs)
                rays = []
                sel = slice(0, None) if k4 == 2 else slice(k4, None)   # 2 sides: midpoints and corners; 4: corners
                for q, v in zip(rp[sel], rd[sel]):                 # ring -> boundary
                    hit = _ray_exact(q, v, edges, size)
                    if hit is None or not ok(q, hit):
                        rays = None
                        break
                    rays.append(_line(q, hit))
                if rays is not None:
                    return ents_r + rays
        # b. box offset along the normals / bisectors of the hole (corners and midpoints of the sides)
        lft = lambda t: np.array([-t[1], t[0]])                                    # noqa: E731
        fd = lambda side, f: (lambda a_, b_: lft(b_ - a_))(_side_point(side, edges, max(f - 1e-4, 0.0)),  # noqa: E731
                                                         _side_point(side, edges, min(f + 1e-4, 1.0)))
        if len(hs) in (2, 4):
            if len(hs) == 4:
                bp = [_half_start(sd[0], edges) for sd in hs]
                bd = [lft(tang(hs[k - 1][-1], True)) + lft(tang(hs[k][0], False)) for k in range(4)]
            else:
                bp = [_half_start(hs[0][0], edges), _side_point(hs[0], edges, 0.5),
                      _half_start(hs[1][0], edges), _side_point(hs[1], edges, 0.5)]
                bd = [lft(tang(hs[1][-1], True)) + lft(tang(hs[0][0], False)), fd(hs[0], 0.5),
                      lft(tang(hs[0][-1], True)) + lft(tang(hs[1][0], False)), fd(hs[1], 0.5)]
        else:
            fr_ = _ogrid_params(list(hc), edges, size)
            bp = [_side_point(list(hc), edges, f) for f in fr_]
            bd = [fd(list(hc), f) for f in fr_]
        bd = [v / max(np.linalg.norm(v), 1e-300) for v in bd]
        R = float(np.mean([np.linalg.norm(p - c) for p in bp]))
        for lam in (0.8, 0.6, 0.45, 0.3, 0.2):
            box = [p + lam * R * v for p, v in zip(bp, bd)]
            lines = [(box[k], box[(k + 1) % 4]) for k in range(4)] + [(bp[k], box[k]) for k in range(4)]
            if not all(ok(a, b) for a, b in lines):
                continue
            diag = []
            for q, v in zip(box, bd):
                hit = _ray_exact(q, v, edges, size)
                if hit is None or not ok(q, hit):
                    diag = None
                    break
                diag.append((q, hit))
            if diag is not None:
                return [_line(a, b) for a, b in lines + diag]
        for lam in (1.8, 1.6, 1.45, 1.3, 1.2):
            box = [c + lam * (p - c) for p in pts]
            lines = [(box[k], box[(k + 1) % 4]) for k in range(4)] + [(pts[k], box[k]) for k in range(4)]
            if not all(ok(a, b) for a, b in lines):
                continue
            diag = []
            for q in box:
                d = (q - c) / np.linalg.norm(q - c)
                hit = _ray_exact(q, d, edges, size)
                if hit is None or not ok(q, hit):
                    diag = None
                    break
                diag.append((q, hit))
            if diag is None:
                continue
            return [_line(a, b) for a, b in lines + diag]
        H = holes[0]
        for axis in (0, 1):                               # fallback: two straight cuts up to the boundary
            i0, i1 = int(np.argmin(H[:, axis])), int(np.argmax(H[:, axis]))
            d = np.eye(2)[axis]
            a, b = _ray_exact(H[i0], -d, edges, size), _ray_exact(H[i1], d, edges, size)
            if a is not None and b is not None:
                return [_line(H[i0], a), _line(H[i1], b)]
        return []
    loop = face.loop
    n = len(loop)
    # 2. re-entrant corner: extension of one of the two sides up to the boundary (the shortest)
    for i in range(n):
        t0, t1 = tang(loop[i - 1], True), tang(loop[i], False)
        ang = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1))
        if ang < -sk.CORNER_ANGLE:
            p = _half_start(loop[i], edges)
            best = None
            for d in (t0, -t1, (t0 - t1) / max(np.linalg.norm(t0 - t1), 1e-300)):
                q = _ray_exact(p, d, edges, size)
                if q is not None and ok(p, q) and (best is None or np.linalg.norm(q - p) < np.linalg.norm(best - p)):
                    best = q
            if best is not None:
                return [_line(p, best)]
    sides = _face_sides(face, edges)
    ns = len(sides)
    corners = [_half_start(sd[0], edges) for sd in sides]
    tin = [tang(sides[k - 1][-1], True) for k in range(ns)]       # tangent arriving at corner k
    tout = [tang(sides[k][0], False) for k in range(ns)]          # tangent leaving corner k
    mids = [_side_point(sd, edges, 0.5) for sd in sides]

    def side_tan(k):
        """Tangent at the middle of side k."""
        L = [edges[h[0]][0].length() for h in sides[k]]
        s_, acc = 0.5 * sum(L), 0.0
        for h, l in zip(sides[k], L):
            if acc + l >= s_:
                c = edges[h[0]][0]
                u = (s_ - acc) / l if l > 0 else 0.0
                return c.tangent(u) if h[1] > 0 else -c.tangent(1.0 - u)
            acc += l
        return tout[k]

    def q_corner(k, d):                  # angles of the chord d (leaving corner k) with the sides of the corner
        """Smallest angle of the chord d (leaving corner k) with the two sides of the corner."""
        return min(_ang(d, tout[k]), _ang(d, -tin[k]))

    def q_mid(k, d):
        """Smallest angle of the chord d with the side k at its midpoint."""
        t = side_tan(k)
        return min(_ang(d, t), _ang(d, -t))
    cen_cands = [np.mean(mids, axis=0) if mids else outer.mean(axis=0), outer.mean(axis=0)]
    q = _interior_point(outer, [])
    if q is not None:
        cen_cands.append(q)

    use = use or {}
    internal = [any(use.get(h[0], 0) >= 2 for h in sd) for sd in sides]   # side shared with another face

    def chord(cands):
        """Best chord: fewest T-junctions on inner sides, then the best angles."""
        best = None
        A = np.vstack([outer] + holes)
        B = np.vstack([np.roll(outer, -1, axis=0)] + [np.roll(H, -1, axis=0) for H in holes])
        for c_ in cands:
            p_, q_, qa = c_[:3]
            tp = c_[3] if len(c_) > 3 else 0
            if qa <= lim or not ok(p_, q_):
                continue
            L = float(np.linalg.norm(q_ - p_))
            Q = p_ + np.linspace(0.25, 0.75, 9)[:, None] * (q_ - p_)
            thin = float(sk.distance_to_segments(Q, A, B).min()) / max(L, 1e-300)   # chord along the boundary: strip
            score = qa * min(1.0, thin / 0.2)
            if best is None or (tp, -score) < best[0]:
                best = ((tp, -score), p_, q_)
        return [_line(best[1], best[2])] if best else []

    def center_split():
        """Split the face by joining an interior centre to the midpoints of all the sides (if valid)."""
        for c in cen_cands:
            if all(ok(c, m) for m in mids) and all(q_mid(k, c - mids[k]) > lim for k in range(ns)):
                return [_line(c, m) for m in mids]
        return []
    # 3. one or two sides (disc, half-disc, drop): O-grid on 4 points of the outline
    left = lambda t: np.array([-t[1], t[0]])            # noqa: E731 (interior on the left: counter-clockwise outline)
    if ns <= 2:
        # b. O-grid: 4 points of the outline joined to an inner quadrilateral (along the bisectors)
        if ns == 2:
            pts = [corners[0], mids[0], corners[1], mids[1]]
            dirs = [left(tin[0]) + left(tout[0]), left(side_tan(0)), left(tin[1]) + left(tout[1]), left(side_tan(1))]
        else:
            fr = _ogrid_params(sides[0], edges, size)
            pts = [_side_point(sides[0], edges, f) for f in fr]
            dirs = []
            for f in fr:
                eps = 1e-4
                a_, b_ = _side_point(sides[0], edges, (f - eps) % 1.0), _side_point(sides[0], edges, (f + eps) % 1.0)
                dirs.append(left(b_ - a_))
        dirs = [d / max(np.linalg.norm(d), 1e-300) for d in dirs]
        c = np.mean(pts, axis=0)
        for lam in (0.45, 0.3, 0.6, 0.2):
            sq = [p + lam * float(np.linalg.norm(c - p)) * d for p, d in zip(pts, dirs)]
            lines = [(sq[k], sq[(k + 1) % 4]) for k in range(4)] + [(pts[k], sq[k]) for k in range(4)]
            if all(ok(a, b) for a, b in lines):
                return [_line(a, b) for a, b in lines]
        for c in cen_cands:
            for lam in (0.5, 0.35, 0.65):
                sq = [c + lam * (p - c) for p in pts]
                lines = [(sq[k], sq[(k + 1) % 4]) for k in range(4)] + [(pts[k], sq[k]) for k in range(4)]
                if all(ok(a, b) for a, b in lines):
                    return [_line(a, b) for a, b in lines]
        return []
    if ns == 3:                          # triangle: centre joined to the midpoints (3 quadrangles)
        r = center_split()
        if r:
            return r
        return chord([(corners[k], mids[(k + 1) % 3], min(q_corner(k, mids[(k + 1) % 3] - corners[k]),
                                                           q_mid((k + 1) % 3, corners[k] - mids[(k + 1) % 3])))
                      for k in range(3)])
    # 5 sides or more: best chord (corner / midpoint of a side -> corner / midpoint of a side) cutting the
    # face into faces as close as possible to 4 sides (T-junctions avoided on the inner sides)
    cands = []
    for i_ in range(ns):
        for dj in range(1, ns):
            j_ = (i_ + dj) % ns
            if 2 <= dj <= ns - 2:                                           # corner -> corner
                ca, cb = dj + 1, ns - dj + 1
                qa = min(q_corner(i_, corners[j_] - corners[i_]), q_corner(j_, corners[i_] - corners[j_]))
                cands.append((corners[i_], corners[j_], qa, 0, abs(ca - 4) + abs(cb - 4)))
            if 1 <= dj <= ns - 2:                                           # corner i -> midpoint of side j
                ca, cb = dj + 2, ns - dj + 1
                qa = min(q_corner(i_, mids[j_] - corners[i_]), q_mid(j_, corners[i_] - mids[j_]))
                cands.append((corners[i_], mids[j_], qa, int(internal[j_]), abs(ca - 4) + abs(cb - 4)))
            if 2 <= dj <= ns - 2 and i_ < j_:                               # midpoint -> midpoint
                ca, cb = dj + 2, ns - dj + 2
                qa = min(q_mid(i_, mids[j_] - mids[i_]), q_mid(j_, mids[i_] - mids[j_]))
                cands.append((mids[i_], mids[j_], qa, int(internal[i_]) + int(internal[j_]),
                              abs(ca - 4) + abs(cb - 4)))
    cands = [c_ for c_ in cands if max(c_[4], 0) < 2 * ns]
    best = None
    A_ = np.vstack([outer] + holes)
    B_ = np.vstack([np.roll(outer, -1, axis=0)] + [np.roll(H, -1, axis=0) for H in holes])
    for p_, q_, qa, tp, dev in cands:
        if qa <= lim or not ok(p_, q_):
            continue
        L = float(np.linalg.norm(q_ - p_))
        Q = p_ + np.linspace(0.25, 0.75, 9)[:, None] * (q_ - p_)
        thin = float(sk.distance_to_segments(Q, A_, B_).min()) / max(L, 1e-300)
        score = qa * min(1.0, thin / 0.2)
        key = (tp, dev, -score)
        if best is None or key < best[0]:
            best = (key, p_, q_)
    if best is not None:
        return [_line(best[1], best[2])]
    return center_split()


def _bad(faces, edges):
    """Faces of the arrangement that are not 4-sided (or have holes)."""
    return [f for f in faces if f.holes or len(_face_sides(f, edges)) != 4]


def _edge_use(faces):
    """Number of faces using each edge."""
    use = {}
    for f in faces:
        for cyc in [f.loop] + list(f.holes):
            for k, _ in cyc:
                use[k] = use.get(k, 0) + 1
    return use


def _layout_feasible(faces, edges):
    """Can the element counts be matched (equal opposite sides)?"""
    try:
        _match_counts([max(1, int(round(c.length() / (1e-3 * sum(e[0].length() for e in edges) + 1e-300))))
                       for c, _, _ in edges], [False] * len(edges), [_face_sides(f, edges) for f in faces], edges)
        return True
    except SketchError:
        return False


def _t_junction_lines(faces, edges, size):
    """Extension across the neighbouring face of the lines that end at the middle of a side (T-junctions): the
    element counts become compatible again.
    """
    out = []
    starts = {}
    for k, (c, va, vb) in enumerate(edges):
        starts.setdefault(va, []).append((k, 1))
        starts.setdefault(vb, []).append((k, -1))
    for f in faces:
        outer, holes = _face_polys(f, edges)
        own = {k for k, _ in f.loop}
        for sd in _face_sides(f, edges):
            for h in sd[1:]:                                   # inner vertices of the side
                c = edges[h[0]][0]
                v = edges[h[0]][1] if h[1] > 0 else edges[h[0]][2]
                p = c.start if h[1] > 0 else c.end
                for k, sgn in starts.get(v, []):
                    if k in own:
                        continue
                    e = edges[k][0]
                    t_away = e.tangent(0.0) if sgn > 0 else -e.tangent(1.0)
                    d = -t_away
                    q = _ray_exact(p, d, edges, size)
                    if q is not None and _seg_inside(p, q, outer, holes, size):
                        out.append(_line(p, q))
    return _dedupe(out, size)


_DEBUG = False


def _coarse_quad_lines(face, edges, use, size):
    """Decomposition of a face into 4-sided blocks: coarse triangulation of the face (vertices of its boundary,
    plus a few points on the sides of the outline of the part), each triangle into 3 quadrangles; the inner edges
    of the coarse mesh become partition lines.
    """
    outer, _ = _face_polys(face, edges)
    diag = float(np.linalg.norm(np.ptp(outer, axis=0)))
    H = max(0.9 * math.sqrt(max(face.area, 1e-300) / 3.0), diag / 25.0, 1e-6 * size)
    loops, owners = [], []
    for cyc in [face.loop] + list(face.holes):
        L, own = [], []
        for k, sgn in cyc:
            c = edges[k][0]
            m = 1
            if use.get(k, 0) < 2:                              # side on the outline: a few points
                m = max(1, int(round(c.length() / H)))
            if c.kind != "line":
                m = max(m, math.ceil(abs(c.sweep) / (math.pi / 3) - 1e-9))
            t = np.linspace(0.0, 1.0, m + 1)[:-1] if sgn > 0 else np.linspace(1.0, 0.0, m + 1)[:-1]
            L.append(c.points(t)); own += [k] * m
        loops.append(np.vstack(L)); owners.append(own)
    try:
        P, tri = sk.free_triangles(loops, H)
    except SketchError:
        return []
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    nodes, q = sk.tris_to_quads(P, tri)
    bnd = sk._boundary_mask(q, nodes.shape[0])
    fe = sorted({k for cyc in [face.loop] + list(face.holes) for k, _ in cyc})
    for i in np.nonzero(bnd)[0]:                              # boundary nodes brought back onto the curves
        best = None
        for k in fe:
            c = edges[k][0]
            t, d = _param(c, nodes[i])
            if best is None or d < best[0]:
                best = (d, c, t)
        if best is not None and best[1].kind != "line":
            nodes[i] = best[1].points([min(max(best[2], 0.0), 1.0)])[0]
    nodes = sk.smooth(nodes, q, iters=10, fixed=bnd)
    e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return [_line(nodes[a], nodes[b]) for a, b in u[cnt == 2]]


def _propagate_t(faces, edges, size):
    """T-junctions on a side of a 4-sided face: the line is extended up to the opposite side, at the same
    parameter (the face stays cut into two 4-sided faces).
    """
    out = []
    starts = {}
    for k, (c, va, vb) in enumerate(edges):
        starts.setdefault(va, []).append(k)
        starts.setdefault(vb, []).append(k)
    for f in faces:
        if f.holes:
            continue
        sides = _face_sides(f, edges)
        if len(sides) != 4:
            continue
        own = {k for k, _ in f.loop}
        for si, sd in enumerate(sides):
            L = [edges[h[0]][0].length() for h in sd]
            tot = sum(L)
            acc = 0.0
            for j, h in enumerate(sd):
                if j > 0:
                    v = edges[h[0]][1] if h[1] > 0 else edges[h[0]][2]
                    if any(k not in own for k in starts.get(v, [])):
                        p = _half_start(h, edges)
                        opp = sides[(si + 2) % 4]
                        q = _side_point(opp, edges, 1.0 - acc / tot)
                        if q is not None and np.linalg.norm(q - p) > 1e-6 * size:
                            out.append(_line(p, q))
                acc += L[j]
    return _dedupe(out, size)


def repair_partition(entities, skip=None, rounds=12, base_count=None):
    """Complete the partitions until all the faces have 4 sides and the element counts can be matched: faces
    with 1 or 2 sides (disc, half-disc) as O-grids, other faces cut into blocks (coarse triangulation,
    3 quadrangles per triangle); T-junctions extended across the neighbouring 4-sided faces. Returns (entities
    with the new "partition"/"auto" lines, faces left without 4 sides, or -1 if the element counts cannot be
    matched).
    """
    ents = list(entities)
    size = sk.analyze(ents)["size"]

    def faces_of(E):
        """(faces, edges) of the arrangement of E, skipped faces removed."""
        faces, edges, _ = arrangement(E)
        if skip is not None:
            faces = [f for f in faces if not skip(face_point(f, edges))]
        return faces, edges
    tprop = 0
    for _ in range(rounds):
        faces, edges = faces_of(ents)
        bad = _bad(faces, edges)
        if _DEBUG:
            print(f"repair: {len(faces)} faces, {len(edges)} edges, {len(bad)} bad", flush=True)
        if not bad:
            if _layout_feasible(faces, edges):
                return ents, 0
            if tprop >= 6:
                return ents, -1
            tprop += 1
            new = _propagate_t(faces, edges, size)
            if not new:
                return ents, -1
            ents = ents + new
            continue
        use = _edge_use(faces)
        new = []
        for f in bad:
            try:
                new += _face_lines(f, edges, size, use)
            except (SketchError, MemoryError):
                continue
        new = _dedupe(new, size)
        if not new:
            return ents, len(bad)
        ents = ents + new
    faces, edges = faces_of(ents)
    nb = len(_bad(faces, edges))
    return ents, nb if nb else (0 if _layout_feasible(faces, edges) else -1)


# ------------------------------------------------------------------ block decomposition (guaranteed fallback)
def block_partition(entities, H, skip=None):
    """Decomposition of the profile into 4-sided blocks without T-junctions: conforming coarse triangulation
    (step H) of all the faces, each triangle into 3 quadrangles (midpoints of the edges and centre); the inner
    edges become "auto" partition lines. The element counts are always compatible.
    """
    base = [e for e in entities if not (is_partition(e) and e.get("auto"))]
    faces, edges, _ = arrangement(base)
    if skip is not None:
        faces = [f for f in faces if not skip(face_point(f, edges))]
    size = sk.analyze(base)["size"]
    pts = []
    for c, _, _ in edges:
        m = max(1, int(round(c.length() / H)))
        if c.kind != "line":
            m = max(m, math.ceil(abs(c.sweep) / (math.pi / 4) - 1e-9))
        pts.append(c.points(np.linspace(0.0, 1.0, m + 1)))
    P, tri, _, cons = conforming_triangulation(faces, edges, pts, H)
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    # boundary vertex belonging to a single triangle (angle ~ 180 degrees): triangle split at its centre
    for _ in range(3):
        cnt = np.bincount(tri.ravel(), minlength=len(P))
        cs = set(map(tuple, np.sort(cons, axis=1).tolist()))
        lone = []
        for t_i, t in enumerate(tri):
            for j in range(3):
                v, a, b = t[j], t[(j + 1) % 3], t[(j + 2) % 3]
                if cnt[v] == 1 and tuple(sorted((v, a))) in cs and tuple(sorted((v, b))) in cs:
                    lone.append(t_i)
                    break
        if not lone:
            break
        c = P[tri[lone]].mean(axis=1)
        ids = np.arange(len(P), len(P) + len(lone))
        P = np.vstack([P, c])
        new = []
        for t_i, k in zip(lone, ids):
            a, b, d = tri[t_i]
            new += [[a, b, k], [b, d, k], [d, a, k]]
        tri = np.vstack([np.delete(tri, lone, axis=0), np.array(new)])
    nodes, q = sk.tris_to_quads(P, tri)
    # midpoints of the constrained edges (boundaries, pocket / partition lines) brought back onto the curves
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    u = np.unique(e, axis=0)
    key = lambda a: a[:, 0] * (len(P) + 1) + a[:, 1]                     # noqa: E731
    cs = np.unique(np.sort(cons, axis=1), axis=0)
    pos = np.searchsorted(key(u), key(cs))
    fixed = np.zeros(len(nodes), bool)
    fixed[cs.ravel()] = True
    on = len(P) + pos
    fixed[on] = True
    for i in on:
        best = None
        for c, _, _ in edges:
            t, d = _param(c, nodes[i])
            if best is None or d < best[0]:
                best = (d, c, t)
        if best[1].kind != "line":
            nodes[i] = best[1].points([min(max(best[2], 0.0), 1.0)])[0]
    nodes = sk.smooth(nodes, q, iters=15, fixed=fixed)
    qe = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), axis=1)
    qu = np.unique(qe, axis=0)
    # edges of the quadrangles along the constrained edges: halves (vertex, midpoint) -> not drawn
    half = set()
    for (a, b), m in zip(cs.tolist(), on.tolist()):
        half.add(tuple(sorted((a, m)))); half.add(tuple(sorted((b, m))))
    lines = [_line(nodes[a], nodes[b]) for a, b in qu.tolist() if (a, b) not in half]
    return base + _dedupe(lines, size)


def layout_ok(entities, skip=None, h=None):
    """Quality of the layout: None if a face does not have 4 sides, if the element counts cannot be matched or
    if the mapped mesh inverts an element; otherwise the smallest sine of the angles.
    """
    try:
        faces, edges, _ = arrangement(entities)
        if skip is not None:
            faces = [f for f in faces if not skip(face_point(f, edges))]
        if _bad(faces, edges) or not _layout_feasible(faces, edges):
            return None
        a = sk.analyze(entities)
        size = a["size"]
        P, q = partitioned_mesh(entities, h or size / 50.0, skip=skip)
        void = 0.0
        if skip is not None:                               # empty faces (through pockets)
            allf, e2, _ = arrangement(entities)
            for f in allf:
                if skip(face_point(f, e2)):
                    o, hs = _face_polys(f, e2)
                    void += sk._signed_area(o) - sum(abs(sk._signed_area(H)) for H in hs)
        area = float((sk._tri_area(P, q[:, :3]) + sk._tri_area(P, q[:, [0, 2, 3]])).sum())
        if abs(area - (a["area"] - void)) > 0.02 * a["area"]:   # face lost: layout refused
            return None
        return float(np.min(sk._min_sin(P, q)))
    except (SketchError, MemoryError, ValueError):
        return None


def auto_partition(entities, skip=None, h=None, patterns=()):
    """"Smart partition": patterns (O-rings, extensions, O-grid; patterns: extra lists of proposed entities),
    completed face by face if needed, otherwise block decomposition (always possible). The first layout of good
    quality is kept, otherwise the best one. Returns (entities, method); method None if nothing fits.
    """
    size = sk.analyze(entities)["size"]
    cands = []
    starts = [list(p) for p in patterns]
    try:
        starts.append(smart_partition(entities))
    except SketchError:
        pass
    for a in starts:
        cands.append(("pattern", lambda a=a: a))
    base = [e for e in entities if not (is_partition(e) and e.get("auto"))]
    cands.append(("faces", lambda: repair_partition(base, skip=skip)[0]))      # face-by-face decomposition
    for a in starts:
        cands.append(("pattern + repair", lambda a=a: repair_partition(a, skip=skip)[0]))
    for f in (3.0, 4.5, 6.0, 9.0, 13.0):
        cands.append(("blocks", lambda f=f: block_partition(entities, size / f, skip=skip)))
    best = None
    for name, fn in cands:
        try:
            e = fn()
        except (SketchError, MemoryError, ValueError):
            continue
        qy = layout_ok(e, skip, h)
        if _DEBUG:
            print("auto_partition", name, qy, flush=True)
        if qy is None:
            continue
        if name != "blocks" and qy >= 0.15:                # correct structured layout: kept
            return e, name
        if best is None or qy > best[0] + 1e-9:
            best = (qy, e, name)
        if name == "blocks" and qy >= 0.3:
            break
    if best is None:
        return list(entities), None
    return best[1], best[2]


# ------------------------------------------------------------------ medial axis ("Medial axis")
def medial_axis(entities, n=400):
    """Approximate medial axis of the profile (Voronoi diagram of samples of the outline):
    (vertices (K, 2), radii (K,), edges (M, 2), contact points {vertex: [points of the outline]}).
    """
    from scipy.spatial import Voronoi
    a = sk.analyze([e for e in entities if not is_partition(e) and not e.get("construction")])
    size = a["size"]
    per = sum(c.length() for L in a["loops"] for c in L)
    d = per / n
    P, lid, s_ = [], [], []
    for li, L in enumerate(a["loops"]):
        Q = sk.discretize_loop(L, d)
        P.append(Q); lid.append(np.full(len(Q), li))
        seg = np.linalg.norm(np.diff(np.vstack([Q, Q[:1]]), axis=0), axis=1)
        s_.append(np.concatenate([[0.0], np.cumsum(seg)[:-1]]))
    P, lid, s_ = np.vstack(P), np.concatenate(lid), np.concatenate(s_)
    loop_len = {li: float(sum(c.length() for c in L)) for li, L in enumerate(a["loops"])}
    vor = Voronoi(P)
    V = vor.vertices
    polys = [sk.discretize_loop(L, size / 1000.0) for L in a["loops"]]
    inside = sk.points_in_polygons(V, polys) if len(V) else np.zeros(0, bool)
    A_ = np.vstack(polys); B_ = np.vstack([np.roll(p_, -1, axis=0) for p_ in polys])
    R = sk.distance_to_segments(V, A_, B_) if len(V) else np.zeros(0)
    keep, touch = [], {}
    for (i, j), (va, vb) in zip(vor.ridge_points, vor.ridge_vertices):
        if va < 0 or vb < 0 or not (inside[va] and inside[vb]):
            continue
        r = max(R[va], R[vb], 1e-300)
        if lid[i] == lid[j]:
            ds = abs(s_[i] - s_[j])
            ds = min(ds, loop_len[lid[i]] - ds)
            if ds < 3.0 * r:                               # neighbouring points of the same boundary: not the medial axis
                continue
        keep.append((va, vb))
        for v in (va, vb):
            touch.setdefault(v, set()).update((int(i), int(j)))
    return V, R, np.array(keep, np.int64).reshape(-1, 2), {v: [P[k] for k in ks] for v, ks in touch.items()}


def medial_partition(entities):
    """Partitions along the medial axis: from each branch point of the medial axis (centre of a circle tangent
    to the outline at three points) to its contact points; the remaining faces are then cut face by face
    (repair_partition). Returns the entities with the "partition"/"auto" lines.
    """
    base = [e for e in entities if not (is_partition(e) and e.get("auto"))]
    V, R, E, touch = medial_axis(base)
    if not len(E):
        return base
    size = sk.analyze(base)["size"]
    deg = np.bincount(E.ravel(), minlength=len(V))
    br = np.nonzero(deg >= 3)[0]
    # neighbouring branch points grouped (radius of their circle)
    groups = []
    for v in br:
        for g in groups:
            if np.linalg.norm(V[v] - V[g[0]]) <= 0.25 * max(R[v], R[g[0]]):
                g.append(v)
                break
        else:
            groups.append([v])
    curves = [Curve.from_entity(e) for e in base if not is_partition(e) and not e.get("construction")]
    lines = []
    for g in groups:
        c = V[g].mean(axis=0)
        r = float(R[g].mean())
        pts = [p for v in g for p in touch.get(v, [])]
        cl = []                                             # contact points grouped
        for p in pts:
            for q in cl:
                if np.linalg.norm(p - q[0]) <= 0.5 * r:
                    q.append(p)
                    break
            else:
                cl.append([p])
        if len(cl) < 3:
            continue
        for q in cl:
            t = np.mean(q, axis=0)
            best = None                                     # exact point on the outline
            for cv in curves:
                tt, dd = _param(cv, t)
                if best is None or dd < best[0]:
                    best = (dd, cv.points([min(max(tt, 0.0), 1.0)])[0])
            lines.append(_line(c, best[1]))
    new = base + _dedupe(lines, size)
    return new


def medial_mesh_entities(entities, skip=None):
    """Complete "Medial axis" partition: medial axis then faces completed one by one; (entities, faces without
    4 sides).
    """
    ents = medial_partition(entities)
    return repair_partition(ents, skip=skip)

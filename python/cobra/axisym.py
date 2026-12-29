"""Conversion of a 3D case into a 2D axisymmetric case (x = radius, y = axis) about a chosen axis.

Each part becomes the profile of its section by a meridian half-plane (the plane containing the axis, on the side
e_r >= 0):
  - part made of a sketch revolved about the same axis: the sketch itself (lines, arcs and circles kept exactly,
    same mesh settings);
  - any other part (generator, extruded sketch, CAD, imported mesh, geometry only): section of the skin of the
    part (exterior faces of its mesh, or display surface of its geometry) by the meridian plane, chained into
    closed loops, clipped to r >= 0, simplified and turned into a 2D sketch meshed freely.
Several meridian half-planes are examined per part (36 for a model all around the axis, spread over the sector
otherwise) and a section of median area is kept: a local feature present on a minority of the angles (radial hole,
flat, bolt hole) does not cut the profile.

Quantities. The axisymmetric model represents the whole body (360 degrees): masses, forces, energies and reactions
of the complete part. A 3D model covering only a sector of angle D (e.g. a quarter with two symmetry planes
containing the axis) therefore has its extensive data multiplied by 2 pi / D: concentrated forces (the
per-node forces are converted into a total force). Intensive data (pressures, tractions, velocities, stresses,
material and interaction parameters) are unchanged. The results of the converted model (energies, forces,
reactions, masses) are those of the full body: divide them by the same factor to compare with the sector.

Conditions, loads and selections. Selections by part / all are kept; planes normal to the axis, boxes and
cylinders about the axis are mapped to (r, z); symmetry planes containing the axis are dropped (automatic in
axisymmetry); components normal to the axis (velocities, forces, gravity) cannot be represented and are dropped
with a message; manual selections (nodes, elements) and node sets of the 3D mesh are dropped (to be made again).
"""
from __future__ import annotations

import copy
import math

import numpy as np

AXIS_VECTORS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
ELEMENT_MAP = {"C3D8R": "CAX4R", "C3D8": "CAX4", "C3D4": "CAX3", "hybrid": "CAX4R", "C3D6": "CAX3",
               "C3D10": "CAX3", "C3D20R": "CAX4R", "C3D20": "CAX4"}
#: keys of a part specific to 3D (dropped)
PART_KEYS_3D = ("orientation", "plane", "thickness", "translate", "transforms")
#: sketch mesh types that only exist in 3D
MESH_TYPES_3D = ("random", "free3d", "voxel", "fibre")


class AxiFrame:
    """Frame of the conversion: origin o, unit axis a, radial direction e_r of the meridian half-plane and normal
    e_n = a x e_r of the meridian plane."""

    def __init__(self, origin, axis, e_r):
        """Frame through origin along axis; e_r: radial direction (made orthogonal to the axis)."""
        self.o = np.asarray(origin, float)
        a = np.asarray(axis, float)
        self.a = a / np.linalg.norm(a)
        e = np.asarray(e_r, float) - np.dot(e_r, self.a) * self.a
        self.er = e / np.linalg.norm(e)
        self.en = np.cross(self.a, self.er)

    def local(self, X):
        """(r signed along e_r, z along the axis, s distance to the meridian plane) of the points X (n, 3)."""
        d = np.asarray(X, float) - self.o
        return d @ self.er, d @ self.a, d @ self.en

    def radius(self, X):
        """Distance of the points X (n, 3) to the axis."""
        d = np.asarray(X, float) - self.o
        return np.linalg.norm(d - np.outer(d @ self.a, self.a), axis=1)


def _perp(a):
    """A unit vector orthogonal to a."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    t = np.eye(3)[int(np.argmin(np.abs(a)))]
    t = t - np.dot(t, a) * a
    return t / np.linalg.norm(t)


def locate_axis(nodes, axis):
    """Point of the axis of revolution of the direction axis, found from the geometry. Candidates: centre of the
    bounding box in the plane normal to the axis (model all around the axis), corners of that box (vertex of a
    sector model) and the origin of the coordinates; the one kept makes the outer radius of the model the most
    constant with the angle (largest radius in 36 angular bins: smallest relative spread over the covered bins)."""
    X = np.asarray(nodes, float)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = _perp(a)
    e2 = np.cross(a, e1)
    u, v = X @ e1, X @ e2
    cands = [(0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())), (0.0, 0.0)]
    cands += [(uu, vv) for uu in (u.min(), u.max()) for vv in (v.min(), v.max())]
    size = max(float(np.ptp(u)), float(np.ptp(v)), 1e-30)

    def spread(cu, cv):
        """Relative spread of the outer radius over the covered angular bins."""
        du, dv = u - cu, v - cv
        r = np.hypot(du, dv)
        ok = r > 1e-6 * size
        if not ok.any():
            return np.inf
        b = np.floor(np.mod(np.arctan2(dv[ok], du[ok]), 2 * math.pi) / (2 * math.pi / 36)).astype(int) % 36
        rmax = np.zeros(36)
        np.maximum.at(rmax, b, r[ok])
        rm = rmax[rmax > 0]
        if rm.size < 3:                      # covered over less than 3 bins: not a credible axis
            return np.inf
        return float(np.std(rm) / np.mean(rm))
    best = min(cands, key=lambda q: spread(*q) + 1e-6 * np.hypot(*q) / size)
    return best[0] * e1 + best[1] * e2


def sector_angle(nodes, origin, axis):
    """(angle D covered by the nodes around the axis, radial direction of its bisector). D = 2 pi when the nodes go
    all around (largest angular gap below 5 degrees)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = _perp(a)
    e2 = np.cross(a, e1)
    d = np.asarray(nodes, float) - np.asarray(origin, float)
    rr = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
    tol = 1e-6 * max(float(rr.max()) if rr.size else 0.0, 1e-30)
    d = d[rr > tol]
    if d.shape[0] == 0:
        return 2 * math.pi, e1
    th = np.sort(np.mod(np.arctan2(d @ e2, d @ e1), 2 * math.pi))
    gaps = np.diff(np.concatenate([th, [th[0] + 2 * math.pi]]))
    k = int(np.argmax(gaps))
    # all around: the largest angular gap is a mere division of the mesh (not more than twice the others)
    second = float(np.partition(gaps, -2)[-2]) if gaps.size > 1 else 0.0
    if gaps[k] < math.radians(5.0) or gaps[k] <= 2.0 * second + 1e-12:
        return 2 * math.pi, e1
    start = th[(k + 1) % th.size]
    D = 2 * math.pi - float(gaps[k])
    mid = start + 0.5 * D
    return D, math.cos(mid) * e1 + math.sin(mid) * e2


# --------------------------------------------------------------------------
# Section of a skin by the meridian plane
# --------------------------------------------------------------------------
def section_loops(nodes, tris, frame: AxiFrame):
    """Closed loops [(n, 2) points (r, z)] of the section of the closed triangulated surface (nodes, tris) by the
    meridian plane (both sides of the axis, r signed)."""
    r, z, s = frame.local(nodes)
    size = float(np.ptp(np.column_stack([r, z, s]), axis=0).max()) or 1.0
    s = np.where(np.abs(s) < 1e-9 * size, 1e-9 * size, s)        # nodes on the plane: moved off it slightly
    T = np.asarray(tris, np.int64)
    T = T[T[:, 1] != T[:, 2]]
    sg = s[T] > 0
    cut = sg.any(axis=1) & ~sg.all(axis=1)
    T = T[cut]
    if T.shape[0] == 0:
        return []
    pts, key_id = [], {}

    def point(i, j):
        """Index of the intersection point of the edge (i, j) with the plane (shared by the two triangles)."""
        k = (i, j) if i < j else (j, i)
        if k not in key_id:
            t = s[i] / (s[i] - s[j])
            key_id[k] = len(pts)
            pts.append(((1 - t) * r[i] + t * r[j], (1 - t) * z[i] + t * z[j]))
        return key_id[k]
    adj = {}
    for a, b, c in T:
        ends = [point(i, j) for i, j in ((a, b), (b, c), (c, a)) if (s[i] > 0) != (s[j] > 0)]
        if len(ends) != 2:
            continue
        p, q = ends
        adj.setdefault(p, []).append(q)
        adj.setdefault(q, []).append(p)
    P = np.asarray(pts, float)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [q for q in adj[cur] if q != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            if cur == start:
                break
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(P[loop])
    return loops


def clip_positive(poly, tol):
    """Part r >= 0 of the closed polygon poly (n, 2) (Sutherland-Hodgman); points with |r| < tol put on the
    axis. Returns None if nothing is left."""
    out = []
    n = poly.shape[0]
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        pin, qin = p[0] >= 0, q[0] >= 0
        if pin:
            out.append(p)
        if pin != qin:
            t = p[0] / (p[0] - q[0])
            out.append(np.array([0.0, p[1] + t * (q[1] - p[1])]))
    if len(out) < 3:
        return None
    out = np.asarray(out)
    out[np.abs(out[:, 0]) < tol, 0] = 0.0
    return out


def _signed_area(p):
    """Signed area of the polygon p (n, 2)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def simplify(poly, tol):
    """Closed polygon simplified by Douglas-Peucker (tolerance tol), without repeated points."""
    keep = [poly[0]]
    for p in poly[1:]:
        if np.linalg.norm(p - keep[-1]) > 1e-3 * tol:
            keep.append(p)
    P = np.asarray(keep)
    if P.shape[0] > 1 and np.linalg.norm(P[0] - P[-1]) <= 1e-3 * tol:
        P = P[:-1]
    if P.shape[0] < 4:
        return P
    k0 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))      # split at the farthest point: two open chains

    def dp(C):
        """Douglas-Peucker of an open chain C (end points kept)."""
        if C.shape[0] <= 2:
            return C
        a, b = C[0], C[-1]
        ab = b - a
        L = np.linalg.norm(ab)
        if L == 0:
            d = np.linalg.norm(C - a, axis=1)
        else:
            d = np.abs(ab[0] * (C[:, 1] - a[1]) - ab[1] * (C[:, 0] - a[0])) / L
        i = int(np.argmax(d))
        if d[i] <= tol:
            return np.vstack([a, b])
        return np.vstack([dp(C[:i + 1])[:-1], dp(C[i:])])
    c1 = dp(P[:k0 + 1])
    c2 = dp(np.vstack([P[k0:], P[:1]]))
    out = np.vstack([c1[:-1], c2[:-1]])
    return out


def clean_loop(L, h):
    """Closed polygon made safe for the free mesher: points closer than 0.05 h merged, spikes (edges going back
    on themselves) and nearly aligned points removed. None if nothing meaningful is left."""
    P = np.asarray(L, float)
    for _ in range(50):
        n0 = P.shape[0]
        if n0 < 3:
            return None
        keep = np.ones(n0, bool)
        k = 0
        while k < n0:                       # merge runs of close points (keep the first)
            j = k + 1
            while j < n0 and np.linalg.norm(P[j] - P[k]) < 0.05 * h:
                keep[j] = False
                j += 1
            k = j
        if keep.sum() > 3 and np.linalg.norm(P[keep][-1] - P[keep][0]) < 0.05 * h:
            keep[np.nonzero(keep)[0][-1]] = False
        P = P[keep]
        if P.shape[0] < 3:
            return None
        a, b = P - np.roll(P, 1, axis=0), np.roll(P, -1, axis=0) - P
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        cosang = np.einsum("ij,ij->i", a, b) / np.maximum(la * lb, 1e-300)
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(la + lb, 1e-300)
        bad = (cosang < -0.985) | ((cosang > 0) & (cross < 1e-3 * h))     # spikes, aligned points
        if bad.any():
            i = int(np.nonzero(bad)[0][0])
            P = np.delete(P, i, axis=0)
        if P.shape[0] == n0 and not bad.any():
            break
    if P.shape[0] < 3 or abs(_signed_area(P)) < 0.01 * h * h:
        return None
    return P


def loops_to_entities(loops):
    """Line entities of a sketch from closed polygons."""
    ents = []
    for L in loops:
        for k in range(L.shape[0]):
            p, q = L[k], L[(k + 1) % L.shape[0]]
            ents.append({"type": "line", "p1": [float(p[0]), float(p[1])], "p2": [float(q[0]), float(q[1])]})
    return ents


def representative_section(nodes, tris, frame: AxiFrame, h, D, n_angles=36):
    """Section of a skin in the most representative meridian half-plane: the sections at n_angles angles spread
    over the angular range D of the model (bisector frame.er, edges of a sector avoided) are computed, and a section
    of median area is kept (the largest of those within 1 % of the median: through the nodes of a faceted skin), so
    that a local feature (radial hole, flat, bolt hole) present on a minority of the angles does not cut the
    profile. Returns (loops, angle from the bisector, {"min", "median", "max",
    "spread"})."""
    if D >= 2 * math.pi - 1e-9:
        th = np.arange(n_angles) * (2 * math.pi / n_angles)
    else:
        th = np.linspace(-0.45 * D, 0.45 * D, max(n_angles // 4, 5))
    res = []
    for t in th:
        er = math.cos(t) * frame.er + math.sin(t) * frame.en
        L = profile_of_skin(nodes, tris, AxiFrame(frame.o, frame.a, er), h)
        res.append((float(sum(abs(_signed_area(q)) for q in L)), float(t), L))
    ok = [r for r in res if r[0] > 0]
    if not ok:
        return [], 0.0, {"min": 0.0, "median": 0.0, "max": 0.0, "spread": 0.0}
    areas = np.array([r[0] for r in ok])
    med = float(np.median(areas))
    # among the sections within 1 % of the median area (the faceting of the 3D skin alone), the largest: the
    # one through the nodes of the mesh, exact; ties: nearest the bisector
    near = np.nonzero(np.abs(areas - med) <= 0.01 * med)[0]
    k = int(near[np.argmax(areas[near] - 1e-12 * med * np.abs([ok[i][1] for i in near]))])
    info = {"min": float(areas.min()), "median": med, "max": float(areas.max()),
            "spread": float((areas.max() - areas.min()) / med) if med > 0 else 0.0}
    return ok[k][2], ok[k][1], info


def profile_of_skin(nodes, tris, frame: AxiFrame, h):
    """Profile (loops in r >= 0) of the section of a skin; h: element size (simplification tolerance 0.02 h)."""
    loops = section_loops(nodes, tris, frame)
    size = max(float(np.ptp(nodes, axis=0).max()), 1e-30)
    out = []
    for L in loops:
        c = clip_positive(L, 1e-7 * size)
        if c is None:
            continue
        c = simplify(c, 0.02 * h)
        if c.shape[0] >= 3 and abs(_signed_area(c)) > 1e-10 * size * size:
            out.append(c)
    return out


# --------------------------------------------------------------------------
# Overlaps between the sections of neighbouring parts
# --------------------------------------------------------------------------
def _inside(loops, P):
    """Points P (n, 2) inside the region bounded by the closed loops (even-odd rule)."""
    P = np.atleast_2d(P)
    ins = np.zeros(P.shape[0], bool)
    for L in loops:
        a, b = L, np.roll(L, -1, axis=0)
        ya, yb = a[:, 1][None, :], b[:, 1][None, :]
        cross = (ya > P[:, 1:2]) != (yb > P[:, 1:2])
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = a[:, 0][None, :] + (P[:, 1:2] - ya) * (b[:, 0] - a[:, 0])[None, :] / (yb - ya)
        ins ^= (np.sum(cross & (P[:, 0:1] < xi), axis=1) % 2).astype(bool)
    return ins


def _nearest_on(loops, P):
    """(distance, nearest point, loop index, edge index) of the points P (n, 2) to the edges of the loops."""
    P = np.atleast_2d(P)
    best = np.full(P.shape[0], np.inf)
    q = np.zeros_like(P)
    li = np.zeros(P.shape[0], int)
    ei = np.zeros(P.shape[0], int)
    for k, L in enumerate(loops):
        a, b = L, np.roll(L, -1, axis=0)
        ab = b - a
        l2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
        t = np.clip(((P[:, None, :] - a[None]) * ab[None]).sum(-1) / l2[None], 0.0, 1.0)
        Q = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(P[:, None, :] - Q, axis=-1)
        j = np.argmin(d, axis=1)
        dj = d[np.arange(P.shape[0]), j]
        upd = dj < best
        best[upd] = dj[upd]
        q[upd] = Q[np.arange(P.shape[0]), j][upd]
        li[upd] = k
        ei[upd] = j[upd]
    return best, q, li, ei


def entities_polygons(ents, n_arc=24):
    """Closed polygons approximating the profile made of sketch entities (lines, arcs, circles): only used to
    keep the sections of the other parts out of it."""
    from .sketch import arc_geometry
    segs = []
    polys = []
    for e in ents:
        if e.get("construction"):
            continue
        if e["type"] == "line":
            segs.append(np.array([e["p1"], e["p2"]], float))
        elif e["type"] == "arc":
            try:
                c, r, a0, sweep = arc_geometry(e)
            except Exception:  # noqa: BLE001
                segs.append(np.array([e["p1"], e["p2"]], float))
                continue
            t = a0 + np.linspace(0.0, sweep, n_arc + 1)
            segs.append(np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)]))
        elif e["type"] == "circle":
            t = np.linspace(0.0, 2 * math.pi, 4 * n_arc, endpoint=False)
            polys.append(np.column_stack([e["c"][0] + e["r"] * np.cos(t), e["c"][1] + e["r"] * np.sin(t)]))
    # chain the open pieces end to end into closed loops
    tol = 1e-9 * max([float(np.ptp(np.vstack(segs), axis=0).max())] if segs else [1.0])
    while segs:
        chain = [segs.pop(0)]
        changed = True
        while changed and segs:
            changed = False
            end = chain[-1][-1]
            for k, sg in enumerate(segs):
                if np.linalg.norm(sg[0] - end) <= tol:
                    chain.append(sg); segs.pop(k); changed = True
                    break
                if np.linalg.norm(sg[-1] - end) <= tol:
                    chain.append(sg[::-1]); segs.pop(k); changed = True
                    break
        P = np.vstack([chain[0]] + [c[1:] for c in chain[1:]])
        if np.linalg.norm(P[0] - P[-1]) <= tol:
            P = P[:-1]
        if P.shape[0] >= 3:
            polys.append(P)
    return polys


def _seg_intersections(p, q, A):
    """Intersections of the segment p-q with the edges of the closed polygon A: list of (t along p-q, edge of A,
    s along that edge, point)."""
    a, b = A, np.roll(A, -1, axis=0)
    r = q - p
    e = b - a
    den = r[0] * e[:, 1] - r[1] * e[:, 0]
    ok = np.abs(den) > 1e-300
    w = a - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den
    hit = ok & (t > 0) & (t < 1) & (u >= 0) & (u < 1)
    return [(float(t[k]), int(k), float(u[k]), p + t[k] * r) for k in np.nonzero(hit)[0]]


def subtract_polygon(L, A):
    """Closed polygon L minus the closed polygon A (L kept as a single loop): every stretch of L inside A is
    replaced by the boundary of A between its entry and exit points (the way along A lying inside L). Returns
    (new polygon or None if L is entirely inside A, largest depth of the removed vertices)."""
    ins = _inside([A], L)
    if ins.all():
        hits = [h for k in range(L.shape[0]) for h in _seg_intersections(L[k], L[(k + 1) % L.shape[0]], A)]
        if not hits:
            return None, np.inf
    depth = float(_nearest_on([A], L[ins])[0].max()) if ins.any() else 0.0
    n = L.shape[0]
    # sequence of the vertices of L and of the crossings with A, in order along L
    seq = []                                    # (point, kind: "v" vertex / "x" crossing, edge of A, s)
    for k in range(n):
        p, q = L[k], L[(k + 1) % n]
        seq.append((p, "v", -1, 0.0, bool(ins[k])))
        for t, ea, sa, X in sorted(_seg_intersections(p, q, A), key=lambda z: z[0]):
            seq.append((X, "x", ea, sa, None))
    if not any(z[1] == "x" for z in seq):
        return (L, 0.0) if not ins.any() else (None, depth)
    # start on a vertex outside A
    k0 = next((k for k, z in enumerate(seq) if z[1] == "v" and not z[4]), None)
    if k0 is None:                              # no vertex outside: start just after a crossing (going out)
        k0 = next(k for k, z in enumerate(seq) if z[1] == "x")
    seq = seq[k0:] + seq[:k0]
    m = A.shape[0]
    Lin = L

    def along(e0, s0, e1, s1, forward):
        """Vertices of A met going from the point (e0, s0) to (e1, s1) along A."""
        out = []
        if forward:
            k = (e0 + 1) % m
            if e1 == e0 and s1 > s0:
                return out
            while True:
                out.append(A[k])
                if k == e1:
                    break
                k = (k + 1) % m
        else:
            if e1 == e0 and s1 < s0:
                return out
            k = e0
            while True:
                out.append(A[k])
                k = (k - 1) % m
                if k == e1:
                    break
        return out
    out = []
    inside = bool(seq[0][4]) if seq[0][1] == "v" else False
    entry = None
    for z in seq:
        if z[1] == "v":
            if not inside:
                out.append(z[0])
            continue
        if not inside:                          # entering A
            entry = z
            out.append(z[0])
            inside = True
        else:                                   # leaving A: path along A from the entry, the way inside L
            if entry is not None:
                f = along(entry[2], entry[3], z[2], z[3], True)
                b = along(entry[2], entry[3], z[2], z[3], False)
                fin = _inside([Lin], np.asarray(f)).mean() if f else 0.5
                bin_ = _inside([Lin], np.asarray(b)).mean() if b else 0.5
                path = f if (fin > bin_ or (fin == bin_ and len(f) <= len(b))) else b
                out += path
            out.append(z[0])
            inside = False
            entry = None
    P = np.asarray(out)
    if P.shape[0] < 3:
        return None, depth
    return P, depth


def resolve_overlaps(cut, exact=None, depth=1.0):
    """Remove the overlaps between the sections of the parts (cut: name -> (loops, element size, ...), loops
    modified in place; exact: name -> polygons of the profiles kept exactly, which keep their boundary).
    The parts are taken by decreasing area: the larger keeps its boundary, the smaller loses the region it shares
    with it (polygon difference: its stretches inside the larger are replaced by the boundary of the larger), so
    that both touch along a common boundary. Overlaps deeper than depth x the element size (interference of the
    geometry) are reported. Returns the messages."""
    msgs = []
    exact = exact or {}
    names = sorted(cut, key=lambda n: -sum(abs(_signed_area(L)) for L in cut[n][0]))
    masters = [(n, exact[n], 0.0) for n in exact]
    rng = np.random.default_rng(0)
    for i, ni in enumerate(names):
        Li, hi = cut[ni][0], cut[ni][1]
        if len(Li) > 1 and any(_inside([L1], L2[:1]).any() for L1 in Li for L2 in Li if L1 is not L2):
            msgs.append(f"part '{ni}': section with holes, overlaps with the other parts not checked")
            continue
        others = masters + [(nj, cut[nj][0], cut[nj][1]) for nj in names[:i]]
        for nm, Lm, hm in others:
            if not Lm or not Li:
                continue
            h = max(hi, hm)
            bi, bm = np.vstack(Li), np.vstack(Lm)
            if np.any(bm.min(axis=0) > bi.max(axis=0)) or np.any(bm.max(axis=0) < bi.min(axis=0)):
                continue
            area0 = sum(abs(_signed_area(L)) for L in Li)
            new, dmax = [], 0.0
            for L in Li:
                Lp = L + rng.uniform(-1, 1, L.shape) * 1e-7 * hi      # no vertex exactly on the other boundary
                for A_ in Lm:
                    if Lp is None:
                        break
                    Lp, dd = subtract_polygon(Lp, A_)
                    dmax = max(dmax, dd)
                if Lp is not None:
                    keep = np.r_[True, np.linalg.norm(np.diff(Lp, axis=0), axis=1) > 1e-6 * hi]
                    Lp = Lp[keep]
                    if Lp.shape[0] >= 3 and abs(_signed_area(Lp)) > 1e-6 * hi * hi:
                        new.append(Lp)
            area1 = sum(abs(_signed_area(L)) for L in new)
            if area1 < 0.5 * area0:
                # most of the part lies inside the other one (insert, press fit, sections taken at different
                # angles): left unchanged rather than emptied
                msgs.append(f"part '{ni}': {100 * (1 - area1 / area0):.0f} % of its section lies inside '{nm}' "
                            "(insert, interference or local features): overlap left, to be checked")
                continue
            if area0 - area1 > 1e-9 * area0:
                Li[:] = new
                msgs.append(f"parts '{nm}' / '{ni}': overlap of the sections removed from '{ni}' "
                            f"({(area0 - area1) * 1e6:.3g} mm²" + (f", depth {dmax * 1e3:.3g} mm)" if dmax > 0 else ")")
                            + (" — deeper than the element size: interference in the geometry?"
                               if dmax > depth * h else ""))
            elif not new:
                msgs.append(f"part '{ni}': entirely inside '{nm}', left unchanged")
    return msgs


# --------------------------------------------------------------------------
# Sketch revolved about the axis: exact profile
# --------------------------------------------------------------------------
def revolve_profile(part, src, frame: AxiFrame, tol):
    """Entities (r, z) of a sketch revolved about the conversion axis, or None if the revolution axis is another
    one (or the sketch cannot be mapped)."""
    from .assembly import apply_transforms
    from .sketch import PLANES
    from .features import active_cuts
    feat = src.get("feature", {})
    if feat.get("type") != "revolve" or src.get("transforms") or active_cuts(src):
        return None                                   # pockets (radial holes...): section of the mesh
    iu, iv, _ = PLANES[feat.get("plane", "XY")]
    eu, ev = np.eye(3)[iu], np.eye(3)[iv]
    trs = part.get("transforms", [])

    def to3(uv):
        """3D position of sketch points uv (n, 2) after the transformations of the part."""
        uv = np.atleast_2d(np.asarray(uv, float))
        return apply_transforms(uv[:, :1] * eu + uv[:, 1:2] * ev, trs)
    ax = feat.get("axis", {})
    A = to3([ax["p1"], ax["p2"]])
    d = A[1] - A[0]
    if np.linalg.norm(d) == 0:
        return None
    d = d / np.linalg.norm(d)
    if abs(abs(np.dot(d, frame.a)) - 1) > 1e-6 or np.max(frame.radius(A)) > tol:
        return None
    n3 = apply_transforms(np.array([np.cross(eu, ev)]), [t for t in trs if t["type"] == "rotate"]) - \
        apply_transforms(np.zeros((1, 3)), [t for t in trs if t["type"] == "rotate"])
    ew = np.cross(n3[0], frame.a)
    ew = ew / np.linalg.norm(ew)
    ents = [e for e in src["sketch"]["entities"] if not e.get("construction")]
    allp = []
    for e in ents:
        for k in ("p1", "p2", "pm", "c"):
            if k in e:
                allp.append(e[k])
    W = (to3(allp) - frame.o) @ ew
    sign = -1.0 if W.size and W.max() <= tol and W.min() < -tol else 1.0
    if W.size and W.min() * sign < -tol:
        return None                                    # profile on both sides of the axis

    def rz(p):
        """(r, z) of a sketch point."""
        X = to3([p])[0] - frame.o
        return [float(sign * (X @ ew)), float(X @ frame.a)]
    out = []
    for e in ents:
        e2 = copy.deepcopy(e)
        for k in ("p1", "p2", "pm", "c"):
            if k in e2:
                e2[k] = rz(e2[k])
                if abs(e2[k][0]) < tol:
                    e2[k][0] = 0.0
        out.append(e2)
    return out


# --------------------------------------------------------------------------
# Selections and quantities
# --------------------------------------------------------------------------
class _Mapper:
    """Mapping of the selections and vectors of the 3D case into the 2D axisymmetric case."""

    def __init__(self, frame: AxiFrame, size):
        """frame of the conversion, size of the model (tolerances)."""
        self.f, self.size = frame, size
        self.k_axis = next((k for k, v in AXIS_VECTORS.items() if abs(abs(np.dot(v, frame.a)) - 1) < 1e-9), None)
        self.sign = float(np.sign(np.dot(AXIS_VECTORS[self.k_axis], frame.a))) if self.k_axis else 1.0

    def sel(self, s):
        """(2D selection or None, reason when dropped)."""
        t = s.get("type", "all")
        f = self.f
        if t in ("all", "part"):
            return copy.deepcopy(s), ""
        if t == "plane":
            k = s["axis"]
            e = np.asarray(AXIS_VECTORS[k])
            if abs(abs(np.dot(e, f.a)) - 1) < 1e-9:              # plane normal to the axis
                z = (float(s["value"]) - f.o[AXIS_VECTORS[k].index(1.0)]) * float(np.dot(e, f.a))
                return {**copy.deepcopy(s), "axis": "y", "value": float(z)}, ""
            if abs(np.dot(e, f.a)) < 1e-9:
                ko = AXIS_VECTORS[k].index(1.0)
                if abs(float(s["value"]) - f.o[ko]) <= max(float(s.get("tol", 1e-9)), 1e-9 * self.size):
                    return None, "symmetry plane containing the axis (automatic in axisymmetry)"
            return None, f"plane {k} = {s['value']:g} not normal to the axis"
        if t == "box":
            if self.k_axis is None:
                return None, "box: axis not along X, Y or Z"
            lo, hi = np.asarray(s["min"], float), np.asarray(s["max"], float)
            ka = "xyz".index(self.k_axis)
            z0, z1 = sorted([(lo[ka] - f.o[ka]) * self.sign, (hi[ka] - f.o[ka]) * self.sign])
            o2 = [i for i in range(3) if i != ka]
            cx = np.array([[lo[o2[0]], hi[o2[0]]][i] - f.o[o2[0]] for i in (0, 1)])
            cy = np.array([[lo[o2[1]], hi[o2[1]]][i] - f.o[o2[1]] for i in (0, 1)])
            rmax = float(max(np.hypot(x, y) for x in cx for y in cy))
            nx = 0.0 if cx[0] <= 0 <= cx[1] else min(abs(cx))
            ny = 0.0 if cy[0] <= 0 <= cy[1] else min(abs(cy))
            rmin = float(np.hypot(nx, ny))
            out = {**copy.deepcopy(s), "min": [rmin, z0, -1.0], "max": [rmax, z1, 1.0]}
            return out, ""
        if t == "cylinder":
            k = s.get("axis", "z")
            e = np.asarray(AXIS_VECTORS[k])
            if abs(abs(np.dot(e, f.a)) - 1) < 1e-9 and np.linalg.norm(f.o - np.dot(f.o, e) * e) <= 1e-9 * self.size:
                big = 1e3 * self.size
                return {"type": "box", "min": [float(s.get("radius_min", 0.0)), -big, -1.0],
                        "max": [float(s["radius_max"]), big, 1.0],
                        **({"part": s["part"]} if s.get("part") else {})}, ""
            return None, "cylinder about another axis"
        return None, f"selection '{t}' of the 3D mesh (to be made again)"

    def point(self, p):
        """(r, z, 0) of a 3D point."""
        r, z, _ = self.f.local(np.atleast_2d(p))
        return [float(abs(r[0])), float(z[0]), 0.0]

    def axial(self, v):
        """(axial component, norm of the component normal to the axis) of a vector."""
        v = np.asarray(v, float)
        va = float(np.dot(v, self.f.a))
        return va, float(np.linalg.norm(v - va * self.f.a))


def _dofs_axi(m: _Mapper, dofs: str):
    """(2D dofs, list of the perpendicular dofs) of a 3D dof string: the axial dof -> y, the two dofs normal to
    the axis together -> x (radial)."""
    if m.k_axis is None:
        return None, list(dofs)
    perp = [d for d in dofs if d != m.k_axis]
    out = ("y" if m.k_axis in dofs else "")
    if len(perp) == 2:
        out = "x" + out
    return out, perp


# --------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------
def convert_case(case: dict, mesh, axis="z", origin=(0.0, 0.0, 0.0), element_size: float = 0.0,
                 remove_overlaps: bool = True, n_angles: int = 36):
    """2D axisymmetric case (x = radius, y = axis) converted from the 3D case and its mesh (MeshData with display
    surfaces for the unmeshed parts). axis: "x" | "y" | "z" or a vector; origin: a point of the axis (None: located
    from the geometry, see locate_axis); element_size: size of the free meshes of the sections (0: median edge of
    each 3D part); remove_overlaps: the sections of neighbouring parts that overlap (faceting of the 3D skins,
    interference) are made to touch without overlapping (resolve_overlaps). Returns (new case, messages,
    factor 2 pi / D). n_angles: number of meridian half-planes examined per part (the section of median area is
    kept: see representative_section)."""
    from .case import is_meshed, migrate
    from .interactions import exterior_triangles
    a = np.asarray(AXIS_VECTORS[axis] if isinstance(axis, str) else axis, float)
    if np.linalg.norm(a) == 0:
        raise ValueError("zero axis")
    a = a / np.linalg.norm(a)
    auto = origin is None
    if auto:
        origin = locate_axis(mesh.nodes, a)
    origin = np.asarray(origin, float)
    D, er = sector_angle(mesh.nodes, origin, a)
    frame = AxiFrame(origin, a, er)
    fac = 2 * math.pi / D
    size = max(float(np.ptp(mesh.nodes, axis=0).max()), 1e-30)
    msgs = [f"axis ({a[0]:g}, {a[1]:g}, {a[2]:g}) through ({origin[0]:.6g}, {origin[1]:.6g}, {origin[2]:.6g})"
            + (" (located automatically)" if auto else "") + "; "
            + ("model all around the axis: no factor" if fac == 1 else
               f"sector of {math.degrees(D):.1f} deg: extensive data (concentrated forces) x 2 pi / D = {fac:.4g}"
               "; the results of the axisymmetric model are those of the full 360 deg body")]
    mp = _Mapper(frame, size)
    cut_loops = {}                 # part -> (loops, element size, source): sections whose overlaps are removed
    new = copy.deepcopy(case)
    new["model_type"] = "AXI"
    new_parts = []
    for part in case.get("parts", []):
        name = part["name"]
        blocks = [(et, c) for (et, c), bp in zip(mesh.blocks, mesh.block_parts) if bp == name]
        p2 = {k: copy.deepcopy(v) for k, v in part.items() if k not in PART_KEYS_3D and k != "sources"}
        p2.update(translate=[0.0, 0.0, 0.0], transforms=[])
        p2.pop("meshed", None)
        if not is_meshed(part):
            p2.pop("meshed", None)
        srcs = part.get("sources", [])
        src0 = srcs[0] if srcs else {}
        el3 = src0.get("element", "C3D8R")
        if any(et == "C3D4" for et, _ in blocks) and not any(et.startswith("C3D8") for et, _ in blocks):
            el3 = "C3D4"
        el = ELEMENT_MAP.get(el3, "CAX4R")
        if part.get("integration") == "full" and el == "CAX4R":
            el = "CAX4"
        if any(et == "SPH" for et, _ in blocks) or src0.get("source") in ("sph", "laminate", "composite"):
            msgs.append(f"part '{name}': SPH / laminate not available in 2D: converted to a plain mesh")
        ents = None
        if len(srcs) == 1 and src0.get("source") == "sketch":
            ents = revolve_profile(part, src0, frame, 1e-7 * size)
        if ents is not None:
            src2 = {k: copy.deepcopy(v) for k, v in src0.items() if k not in ("feature", "n_path", "transforms")}
            src2["sketch"] = {**copy.deepcopy(src0["sketch"]), "entities": ents}
            src2["feature"] = {"type": "planar"}
            src2["element"] = el
            if src2.get("mesh_type") in MESH_TYPES_3D:
                src2["mesh_type"] = "free"
            msgs.append(f"part '{name}': revolved sketch -> its profile")
        else:
            nodes = mesh.nodes
            T = exterior_triangles(blocks) if blocks else np.zeros((0, 3), np.int64)
            if T.shape[0] == 0:
                msgs.append(f"part '{name}': no surface, not converted")
                continue
            h = element_size
            if h <= 0:
                h = float(src0.get("mesh_size", 0.0) or src0.get("element_size", 0.0) or 0.0)
            if h <= 0:
                E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]])
                ln = np.linalg.norm(nodes[E[:, 0]] - nodes[E[:, 1]], axis=1)
                h = float(np.median(ln[ln > 0])) if (ln > 0).any() else size / 20
            loops, th, info = representative_section(nodes, T, frame, h, D, n_angles)
            if not loops:
                msgs.append(f"part '{name}': not cut by the meridian half-planes, not converted")
                continue
            if info["spread"] > 0.02:
                msgs.append(f"part '{name}': the section changes with the angle (area min / median / max "
                            f"{info['min'] * 1e6:.4g} / {info['median'] * 1e6:.4g} / {info['max'] * 1e6:.4g} mm²: "
                            "local features — radial holes, flats, bolt holes — or a part that is not axisymmetric): "
                            f"median section kept (angle {math.degrees(th):+.1f}°)")
            src2 = {"source": "sketch", "sketch": {"entities": loops_to_entities(loops)}, "feature": {"type": "planar"},
                    "element": el, "mesh_type": "free", "sizing": "size", "element_size": h}
            cut_loops[name] = (loops, h, src2)
            msgs.append(f"part '{name}': section of the 3D geometry ({sum(L.shape[0] for L in loops)} points, "
                        f"{len(loops)} loop(s)), free mesh of size {h * 1e3:.3g} mm")
        p2["sources"] = [src2]
        new_parts.append(p2)
    if remove_overlaps and cut_loops:
        exact = {p["name"]: entities_polygons(p["sources"][0]["sketch"]["entities"]) for p in new_parts
                 if p["name"] not in cut_loops}
        msgs += resolve_overlaps(cut_loops, exact)
    dropped = set()
    for name, (loops, h, src2) in cut_loops.items():
        raw = [np.array(L) for L in loops]
        loops[:] = [c for c in (clean_loop(L, h) for L in loops) if c is not None]
        if not loops:                      # cleaning too strong for a small section: lighter cleaning
            loops[:] = [c for c in (clean_loop(L, 0.05 * h) for L in raw) if c is not None]
        src2["sketch"]["entities"] = loops_to_entities(loops)
        if not loops:
            msgs.append(f"part '{name}': empty section, not converted")
            dropped.add(name)
    new_parts = [p for p in new_parts if p["name"] not in dropped]
    new["parts"] = new_parts
    names = {p["name"] for p in new_parts}

    def keep_sel(owner, what, s):
        s2, why = mp.sel(s)
        if s2 is None:
            msgs.append(f"{what} '{owner.get('name', '')}': dropped ({why})")
        elif s2.get("part") and s2["part"] not in names or (s2.get("type") == "part" and s2.get("name") not in names):
            msgs.append(f"{what} '{owner.get('name', '')}': part not converted, dropped")
            return None
        return s2

    bcs = []
    for bc in case.get("bcs", []):
        kind = bc.get("kind", "velocity")
        s2 = keep_sel(bc, "boundary condition", bc["selection"])
        if s2 is None:
            continue
        b2 = {**copy.deepcopy(bc), "selection": s2}
        if kind in ("encastre", "pinned"):
            b2["dofs"] = "xy"
        elif kind in ("xsymm", "ysymm", "zsymm") or kind in ("velocity", "displacement"):
            dofs = kind[0] if kind.endswith("symm") else bc.get("dofs", "")
            d2, perp = _dofs_axi(mp, dofs)
            val = float(bc.get("value", 0.0)) if kind == "velocity" else 0.0
            if d2 is None:
                msgs.append(f"boundary condition '{bc['name']}': axis not along X, Y or Z, dropped")
                continue
            if perp and len(perp) == 1:
                msgs.append(f"boundary condition '{bc['name']}': dof {perp[0]} normal to the axis dropped "
                            "(symmetry plane containing the axis: automatic; otherwise not axisymmetric)")
            if "x" in d2 and val != 0.0:
                msgs.append(f"boundary condition '{bc['name']}': velocity normal to the axis not axisymmetric, "
                            "radial dof dropped")
                d2 = d2.replace("x", "")
            if not d2:
                if len(perp) != 1:
                    msgs.append(f"boundary condition '{bc['name']}': nothing left, dropped")
                continue
            if kind.endswith("symm"):
                b2["kind"] = "ysymm" if d2 == "y" else "velocity"
                b2["dofs"], b2["value"] = d2, 0.0
            else:
                b2["kind"] = kind
                b2["dofs"] = d2
                b2["value"] = val * (mp.sign if d2 == "y" else 1.0)
                if kind == "displacement":
                    b2["rdofs"] = ""
                    if bc.get("rdofs"):
                        msgs.append(f"boundary condition '{bc['name']}': blocked rotations dropped")
        bcs.append(b2)
    new["bcs"] = bcs

    ivs = []
    for iv in case.get("initial_velocities", []):
        s2 = keep_sel(iv, "initial velocity", iv["selection"])
        if s2 is None:
            continue
        va, vp = mp.axial(iv["velocity"])
        if vp > 1e-12 * max(abs(va), 1.0):
            msgs.append(f"initial velocity '{iv['name']}': component normal to the axis ({vp:g} m/s) dropped")
        ivs.append({**copy.deepcopy(iv), "selection": s2, "velocity": [0.0, va, 0.0]})
    new["initial_velocities"] = ivs
    its = []
    for it in case.get("initial_temperatures", []):
        s2 = keep_sel(it, "initial temperature", it["selection"])
        if s2 is not None:
            its.append({**copy.deepcopy(it), "selection": s2})
    new["initial_temperatures"] = its

    from .case import select_nodes
    loads = []
    for ld in case.get("loads", []):
        k = ld.get("kind")
        l2 = copy.deepcopy(ld)
        if k in ("pressure", "traction"):
            surf = ld.get("surface", {})
            if surf.get("type") == "seed":
                s2 = {**copy.deepcopy(surf), "point": mp.point(surf["point"])}
            else:
                sel2 = keep_sel(ld, "load", surf.get("selection", {}))
                if sel2 is None:
                    continue
                s2 = {**copy.deepcopy(surf), "selection": sel2}
            l2["surface"] = s2
            if k == "traction":
                va, vp = mp.axial(ld.get("direction", [0, 0, 1]))
                if vp > 1e-9 * max(abs(va), 1.0):
                    msgs.append(f"load '{ld['name']}': traction not along the axis, dropped")
                    continue
                l2["direction"] = [0.0, float(np.sign(va)), 0.0]
        elif k in ("force", "gravity"):
            s2 = keep_sel(ld, "load", ld.get("selection", {"type": "all"}))
            if s2 is None:
                continue
            l2["selection"] = s2
            va, vp = mp.axial(ld["vector"])
            if vp > 1e-12 * max(abs(va), 1.0):
                msgs.append(f"load '{ld['name']}': component normal to the axis dropped")
            if k == "force":
                n3 = 1
                if ld.get("distribution", "total") != "total":
                    try:
                        n3 = int(select_nodes(mesh, ld["selection"]).size)
                    except Exception:  # noqa: BLE001
                        n3 = 1
                l2["vector"] = [0.0, va * n3 * fac, 0.0]
                l2["distribution"] = "total"
                if fac != 1 or n3 != 1:
                    msgs.append(f"load '{ld['name']}': total force {va * n3:g} N of the 3D model -> "
                                f"{va * n3 * fac:g} N (full body)")
            else:
                l2["vector"] = [0.0, va, 0.0]
        else:
            msgs.append(f"load '{ld.get('name', '')}': {k} not representable in axisymmetry, dropped")
            continue
        loads.append(l2)
    new["loads"] = loads
    sets = []
    for st in case.get("sets", []):
        if "selection" in st:
            s2 = keep_sel(st, "set", st["selection"])
            if s2 is None:
                continue
            sets.append({**copy.deepcopy(st), "selection": s2})
        else:
            sets.append(copy.deepcopy(st))
    new["sets"] = sets
    ints = []
    for it in case.get("interactions", []):
        used = [it.get(k) for k in ("master", "slave") if it.get(k)] + list(it.get("parts", []))
        if any(u not in names for u in used):
            msgs.append(f"interaction '{it.get('name', '')}': part not converted, dropped")
            continue
        ints.append(copy.deepcopy(it))
    new["interactions"] = ints
    for nm, mat in case.get("materials", {}).items():
        if (mat.get("elasticity", {}) or {}).get("model") == "orthotropic":
            msgs.append(f"material '{nm}': orthotropic: material axes of the 2D elements = (r, z, theta), check "
                        "the orientation")
    return migrate(new), msgs, fac

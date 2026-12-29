"""Geometries defined by a 2D sketch (profile) extruded or revolved, meshed with C3D8R or C3D4 - the
equivalent of an extruded or revolved part.

Sketch (coordinates u, v of the sketch plane, in metres):
    {"entities": [{"type": "line", "p1": [u, v], "p2": [u, v]},
                  {"type": "line", "p1": ..., "p2": ..., "construction": true},   (axis, not meshed)
                  {"type": "arc", "p1": start, "p2": end, "pm": intermediate point},
                  {"type": "circle", "c": [u, v], "r": r}],
     "unit": "mm"}                                    (display unit in the editor only)

Shape:
    {"type": "extrude", "direction": "x" | "y" | "z", "depth": L}
        sketch plane perpendicular to the direction: Z -> (u, v) = (x, y), X -> (y, z), Y -> (x, z)
    {"type": "revolve", "plane": "XY" | "YZ" | "XZ", "axis": {"p1": [u, v], "p2": [u, v]}, "angle": 360}
        rotation by angle degrees about the axis p1 -> p2 of the plane (right-hand rule)

The profile is made of closed loops (end points shared within 1e-6 of the size of the profile); nested
loops are holes (even / odd rule), several disjoint regions are allowed.

Mesh (mesh_type):
    structured : mapped - 4-sided profile (transfinite interpolation), 3 or >= 5 sides (split into
                 quadrangles around a central point), disc (O-grid), ring between two concentric circles;
                 the sides are delimited by the corners (angle > 30 degrees)
    perturbed  : mapped then nodes perturbed randomly (same topology)
    free       : profile meshed freely (Delaunay triangles; C3D8R: each triangle split into 3 quadrangles),
                 then swept in regular layers
    random     : volume remeshed in 3D without Gmsh (randmesh.random_mesh_domain): random points, smoothed
                 Delaunay tetrahedra, C3D8R: 4 hexahedra per tetrahedron, random axes
    free3d     : volume meshed freely in 3D by Gmsh (pip install gmsh)
    radial     : the profile is copied at the centre (centroid) by a scaling of ratio radial_factor; this
                 inner shape is meshed normally (mapped, or free if mapped is impossible), then the ring
                 between the shape and the boundary of the profile is meshed by lines that leave the outline
                 of the shape orthogonally and reach the boundary orthogonally (the scaling keeps the
                 tangents), in layers (radial_bias: ratio outer / inner size of the layers; radial_outline:
                 "inner" inner shape at size h, "outer" outer boundary at size h; radial_rounding: rounding
                 of the sharp corners of the inner shape, 0 = unchanged shape, 1 = circle)
    medial, fibre, voxel: medial-axis partition, fibre-aligned grid, Cartesian grid (see MESH_TYPES)
Elements: C3D8R, C3D4 or "hybrid" (C3D8R whose elements of quality < hybrid_threshold are automatically
replaced by C3D4, see meshgen.hybridize).
Divisions: by number (n_plan elements over the largest dimension of the profile, n_path through the
thickness or along the revolution) or by element size (element_size).
A revolution about an axis touching the profile gives degenerate elements (prisms) on the axis.
"""
from __future__ import annotations

import math

import numpy as np

PLANES = {"XY": (0, 1, 2), "YZ": (1, 2, 0), "XZ": (0, 2, 1)}       # u, v axes and normal
EXTRUDE_PLANE = {"x": "YZ", "y": "XZ", "z": "XY"}
AXIS_NAMES = "XYZ"
ARC_MAX_ANGLE = math.pi / 6           # at least one segment per 30 degrees of arc
CORNER_ANGLE = math.radians(30.0)     # corner: change of direction larger than this
MESH_TYPES = {"structured": "Structured (mapped)", "perturbed": "Random: perturbed nodes (same topology)",
              "free": "Free: unstructured profile, swept in layers",
              "random": "Random 3D: unstructured, random element orientation (no Gmsh)",
              "free3d": "Free 3D (Gmsh)",
              "radial": "Radial: scaled copy of the profile meshed inside, lines normal to its outline outside",
              "medial": "Medial axis: profile split along its medial axis, each face mapped",
              "fibre": "Fibre-aligned: grid of lines at the fibre angle (laminate plies)",
              "voxel": "Cartesian grid (voxels): hexahedra aligned with the axes, stepped or trimmed boundary"}


class WarnList(list):
    """Warnings of a mesh, with optional node sets (internal tie of a cut part)."""

    def __init__(self, items=(), nsets=None):
        """List of warnings items with the node sets nsets ({name: indices})."""
        super().__init__(items)
        self.nsets = dict(nsets or {})

    def __add__(self, other):
        """Concatenation keeping the node sets of the left operand."""
        return WarnList(list(self) + list(other), self.nsets)


class SketchError(ValueError):
    """Invalid sketch; points = positions (u, v) to highlight in the editor."""

    def __init__(self, msg, points=None):
        """Message msg and the (u, v) points to highlight."""
        super().__init__(msg)
        self.points = [tuple(map(float, p)) for p in (points or [])]


def plane_labels(feature: dict) -> tuple[str, str]:
    """Names of the global axes carried by u and v."""
    plane = feature_plane(feature)
    iu, iv, _ = PLANES[plane]
    return AXIS_NAMES[iu], AXIS_NAMES[iv]


def feature_plane(feature: dict) -> str:
    """Sketch plane ("XY", "YZ", "XZ") of a feature (extrusion direction, revolution plane, path: XY)."""
    if feature.get("type") in ("path", "planar"):
        return "XY"
    if feature.get("type", "extrude") == "extrude":
        return EXTRUDE_PLANE[feature.get("direction", "z")]
    return feature.get("plane", "XY")


# --------------------------------------------------------------------------
# Oriented curves
# --------------------------------------------------------------------------
def circle_3p(p1, p2, p3):
    """Centre and radius of the circle through three points (None if aligned)."""
    (ax, ay), (bx, by), (cx, cy) = p1, p2, p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    scale = max(abs(bx - ax), abs(by - ay), abs(cx - ax), abs(cy - ay), 1e-300)
    if abs(d) < 1e-12 * scale * scale:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return np.array([ux, uy]), math.hypot(ax - ux, ay - uy)


def arc_geometry(e: dict):
    """Arc defined by start, end, intermediate point -> (centre, radius, start angle, signed sweep)."""
    p1, p2, pm = (np.asarray(e[k], dtype=float) for k in ("p1", "p2", "pm"))
    res = circle_3p(p1, pm, p2)
    if res is None:
        raise SketchError("degenerate arc (three aligned points)", [p1, p2])
    c, r = res
    a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
    a2 = math.atan2(p2[1] - c[1], p2[0] - c[0])
    am = math.atan2(pm[1] - c[1], pm[0] - c[0])
    ccw = (a2 - a1) % (2 * math.pi)
    if (am - a1) % (2 * math.pi) < ccw:
        sweep = ccw
    else:
        sweep = -((a1 - a2) % (2 * math.pi))
    return c, r, a1, sweep


class Curve:
    """Oriented line segment or circular arc (parameter t in [0, 1], uniform in arc length)."""

    def __init__(self, kind, p0=None, p1=None, c=None, r=0.0, a0=0.0, sweep=0.0, ent=-1):
        """Line from p0 to p1, or arc of centre c, radius r, start angle a0 and signed sweep; ent: index of the
        sketch entity it comes from.
        """
        self.kind, self.ent = kind, ent
        if kind == "line":
            self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        else:
            self.c, self.r, self.a0, self.sweep = np.asarray(c, float), float(r), float(a0), float(sweep)

    @classmethod
    def from_entity(cls, e: dict, ent=-1):
        """Curve of a sketch entity (line, arc through 3 points, full circle)."""
        t = e["type"]
        if t == "line":
            return cls("line", e["p1"], e["p2"], ent=ent)
        if t == "arc":
            c, r, a0, sw = arc_geometry(e)
            return cls("arc", c=c, r=r, a0=a0, sweep=sw, ent=ent)
        if t == "circle":
            return cls("arc", c=e["c"], r=float(e["r"]), a0=0.0, sweep=2 * math.pi, ent=ent)
        raise SketchError(f"unknown entity: {t}")

    @property
    def closed(self):
        """Is the curve a full circle?"""
        return self.kind == "arc" and abs(abs(self.sweep) - 2 * math.pi) < 1e-12

    def length(self):
        """Length of the curve."""
        return float(np.linalg.norm(self.p1 - self.p0)) if self.kind == "line" else self.r * abs(self.sweep)

    def points(self, t):
        """Points (k, 2) at the parameters t."""
        t = np.atleast_1d(np.asarray(t, float))
        if self.kind == "line":
            return self.p0[None, :] + t[:, None] * (self.p1 - self.p0)[None, :]
        a = self.a0 + t * self.sweep
        return self.c[None, :] + self.r * np.column_stack([np.cos(a), np.sin(a)])

    @property
    def start(self):
        """Start point."""
        return self.points(0.0)[0]

    @property
    def end(self):
        """End point."""
        return self.points(1.0)[0]

    def tangent(self, t):
        """Unit tangent at the parameter t."""
        if self.kind == "line":
            d = self.p1 - self.p0
        else:
            a = self.a0 + t * self.sweep
            d = np.array([-math.sin(a), math.cos(a)]) * math.copysign(1.0, self.sweep)
        n = np.linalg.norm(d)
        return d / n if n > 0 else d

    def reversed(self):
        """Same curve traversed in the opposite direction."""
        if self.kind == "line":
            return Curve("line", self.p1, self.p0, ent=self.ent)
        return Curve("arc", c=self.c, r=self.r, a0=self.a0 + self.sweep, sweep=-self.sweep, ent=self.ent)

    def split(self, t):
        """The two pieces of the curve at the parameter t."""
        if self.kind == "line":
            m = self.points(t)[0]
            return Curve("line", self.p0, m, ent=self.ent), Curve("line", m, self.p1, ent=self.ent)
        return (Curve("arc", c=self.c, r=self.r, a0=self.a0, sweep=self.sweep * t, ent=self.ent),
                Curve("arc", c=self.c, r=self.r, a0=self.a0 + self.sweep * t, sweep=self.sweep * (1 - t),
                      ent=self.ent))

    def min_segments(self):
        """Minimum number of segments (arcs: one per ARC_MAX_ANGLE)."""
        return 1 if self.kind == "line" else max(1, math.ceil(abs(self.sweep) / ARC_MAX_ANGLE - 1e-9))


def sample_chain(curves, n):
    """n + 1 regularly spaced points (arc length) along a chain of curves."""
    lens = np.array([c.length() for c in curves])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s = np.linspace(0.0, cum[-1], n + 1)
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(curves) - 1)
    out = np.empty((n + 1, 2))
    for k, c in enumerate(curves):
        m = idx == k
        if m.any():
            out[m] = c.points((s[m] - cum[k]) / max(lens[k], 1e-300))
    out[0], out[-1] = curves[0].start, curves[-1].end
    return out


def discretize_loop(loop, h):
    """Closed polyline (first point not repeated): each curve cut into max(round(L / h), minimum segments of
    the arcs) segments.
    """
    pts = []
    for c in loop:
        n = max(c.min_segments(), int(round(c.length() / h)), 1)
        pts.append(c.points(np.linspace(0.0, 1.0, n + 1))[:-1])
    return np.vstack(pts)


# --------------------------------------------------------------------------
# Sketch analysis: loops, regions
# --------------------------------------------------------------------------
def entity_points(e):
    """Defining points of an entity (centre of a circle; p1, p2, pm of lines and arcs)."""
    if e["type"] == "circle":
        return [np.asarray(e["c"], float)]
    return [np.asarray(e[k], float) for k in ("p1", "p2", "pm") if k in e]


def sketch_bounds(entities):
    """Bounding box (lo, hi) of the entities (circles and arcs included)."""
    pts = []
    for e in entities:
        if e["type"] == "circle":
            c, r = np.asarray(e["c"], float), float(e["r"])
            pts += [c - r, c + r]
        elif e["type"] == "arc":
            pts += entity_points(e)
            try:
                cv = Curve.from_entity(e)
                pts += list(cv.points(np.linspace(0, 1, 17)))
            except SketchError:
                pass
        else:
            pts += entity_points(e)
    if not pts:
        return np.zeros(2), np.zeros(2)
    p = np.array(pts)
    return p.min(axis=0), p.max(axis=0)


def _signed_area(p):
    """Signed area of a closed polygon (> 0 counter-clockwise)."""
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _drop_collinear(poly):
    """Collinear vertices removed from a polygon (finely discretised straight sides): faster point-in-polygon
    test, identical result.
    """
    if len(poly) < 8:
        return poly
    a, b, c = np.roll(poly, 1, axis=0), poly, np.roll(poly, -1, axis=0)
    u, v = b - a, c - b
    cr = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    dot = np.einsum("ij,ij->i", u, v)
    keep = (cr > 1e-12 * np.maximum(np.einsum("ij,ij->i", u, u), np.einsum("ij,ij->i", v, v))) | (dot <= 0)
    return poly[keep] if keep.sum() >= 3 else poly


def points_in_polygons(P, polys):
    """Even / odd rule over a set of closed polygons (holes included)."""
    P = np.asarray(P, float)
    inside = np.zeros(P.shape[0], bool)
    for poly in polys:
        poly = _drop_collinear(np.asarray(poly, float))
        a, b = poly, np.roll(poly, -1, axis=0)
        for s in range(0, P.shape[0], 4096):
            px, py = P[s:s + 4096, 0:1], P[s:s + 4096, 1:2]
            cond = (a[None, :, 1] > py) != (b[None, :, 1] > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = a[None, :, 0] + (py - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) \
                    / (b[None, :, 1] - a[None, :, 1])
            inside[s:s + 4096] ^= (np.sum(cond & (px < xi), axis=1) % 2).astype(bool)
    return inside


def distance_to_segments(P, A, B):
    """Distance of the points P to the nearest of the segments [A, B]."""
    P = np.asarray(P, float)
    out = np.full(P.shape[0], np.inf)
    d = B - A
    dd = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
    for s in range(0, P.shape[0], 2048):
        p = P[s:s + 2048, None, :]
        t = np.clip(np.einsum("pij,ij->pi", p - A[None], d) / dd[None], 0.0, 1.0)
        q = A[None] + t[..., None] * d[None]
        out[s:s + 2048] = np.sqrt(np.min(np.sum((p - q) ** 2, axis=2), axis=1))
    return out


def _segments_cross(A, B, C, D):
    """Proper intersections between the segments [A, B] and [C, D] (matrix)."""
    def orient(p, q, r):
        """Orientation (signed area) of the triangles (p, q, r)."""
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    A_, B_ = A[:, None, :], B[:, None, :]
    C_, D_ = C[None, :, :], D[None, :, :]
    o1, o2 = orient(A_, B_, C_), orient(A_, B_, D_)
    o3, o4 = orient(C_, D_, A_), orient(C_, D_, B_)
    box = np.ones(o1.shape, bool)                  # overlapping bounding boxes (aligned cases)
    for k in (0, 1):
        box &= (np.maximum(A_[..., k], B_[..., k]) >= np.minimum(C_[..., k], D_[..., k])) & \
               (np.maximum(C_[..., k], D_[..., k]) >= np.minimum(A_[..., k], B_[..., k]))
    return (o1 * o2 <= 0) & (o3 * o4 <= 0) & box


def analyze(entities):
    """Loops and regions of the profile. Returns {"regions": [{"outer": loop, "holes": [...]}], "loops": [...],
    "size": characteristic dimension, "lmax": largest dimension}. A loop is a list of oriented Curves (outer:
    counter-clockwise, holes: clockwise).
    """
    prof = [(i, e) for i, e in enumerate(entities) if not e.get("construction") and not e.get("partition")]
    if not prof:
        raise SketchError("empty sketch: draw a closed profile")
    lo, hi = sketch_bounds([e for _, e in prof])
    size = float(np.linalg.norm(hi - lo))
    if size <= 0:
        raise SketchError("zero-size profile")
    tol = 1e-6 * size
    loops = []
    curves = []
    for i, e in prof:
        if e["type"] == "circle":
            if float(e["r"]) <= 0:
                raise SketchError("zero-radius circle", [e["c"]])
            loops.append([Curve.from_entity(e, i)])
            continue
        c = Curve.from_entity(e, i)
        if c.length() <= tol:
            raise SketchError("zero-length entity", [c.start])
        curves.append(c)
    # nodes = coincident end points
    keys = []

    def key(p):
        """Index of the node at p (created if new, within tol)."""
        for k, q in enumerate(keys):
            if abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol:
                return k
        keys.append(p)
        return len(keys) - 1
    ends = [(key(c.start), key(c.end)) for c in curves]
    deg = np.zeros(len(keys), int)
    for a, b in ends:
        deg[a] += 1; deg[b] += 1
    bad = [keys[k] for k in range(len(keys)) if deg[k] != 2]
    if bad:
        odd = sum(1 for k in range(len(keys)) if deg[k] == 1)
        msg = (f"open profile: {odd} free end(s)" if odd else "branched profile (more than two entities at a point)")
        raise SketchError(msg + " — each end must join exactly one other entity", bad)
    used = np.zeros(len(curves), bool)
    for s0 in range(len(curves)):
        if used[s0]:
            continue
        loop, cur, node = [], s0, ends[s0][0]
        while not used[cur]:
            used[cur] = True
            a, b = ends[cur]
            if a == node:
                loop.append(curves[cur]); node = b
            else:
                loop.append(curves[cur].reversed()); node = a
            nxt = [j for j in range(len(curves)) if not used[j] and node in ends[j]]
            if not nxt:
                break
            cur = nxt[0]
        loops.append(loop)
    # control polylines: orientation, crossings, nesting
    hc = size / 200.0
    polys = [discretize_loop(L, hc) for L in loops]
    sp = [_drop_collinear(p) for p in polys]            # crossings: straight sides not subdivided (fast)
    seg_a = np.vstack(sp)
    seg_b = np.vstack([np.roll(p, -1, axis=0) for p in sp])
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(sp)])
    local = np.concatenate([np.arange(len(p)) for p in sp])
    nseg = np.array([len(p) for p in sp])
    if seg_a.shape[0] <= 20000:
        for s0 in range(0, seg_a.shape[0], 256):            # by packets (memory)
            sl = slice(s0, s0 + 256)
            X = _segments_cross(seg_a[sl], seg_b[sl], seg_a, seg_b)
            same = owner[sl, None] == owner[None, :]
            dl = np.abs(local[sl, None] - local[None, :])
            adj = same & ((dl <= 1) | (dl >= nseg[owner[sl]][:, None] - 1))
            X &= ~adj
            if X.any():
                i, j = np.argwhere(X)[0]
                raise SketchError("the profile intersects itself", [0.5 * (seg_a[s0 + i] + seg_b[s0 + i])])
    for i, p in enumerate(polys):
        if _signed_area(p) < 0:
            loops[i] = [c.reversed() for c in reversed(loops[i])]
            polys[i] = polys[i][::-1].copy()
    probe = [0.5 * (p[0] + p[1]) for p in polys]
    contains = np.zeros((len(polys), len(polys)), bool)          # contains[j, i]: loop j contains i
    for j, pj in enumerate(polys):
        contains[j] = points_in_polygons(np.array(probe), [pj])
        contains[j, j] = False
    depth = contains.sum(axis=0)
    regions = []
    for i in np.argsort(depth):
        if depth[i] % 2 == 0:
            holes = [k for k in range(len(polys)) if depth[k] == depth[i] + 1 and contains[i, k]]
            regions.append({"outer": loops[i], "holes": [[c.reversed() for c in reversed(loops[k])] for k in holes]})
    allp = np.vstack(polys)
    lmax = float(np.max(allp.max(axis=0) - allp.min(axis=0)))
    return {"regions": regions, "loops": loops, "size": size, "lmax": lmax,
            "area": sum(_signed_area(p) * (1 if depth[i] % 2 == 0 else -1) for i, p in enumerate(polys))}


def profile_status(entities) -> tuple[bool, str, list]:
    """(valid, message, points to highlight) for the editor."""
    try:
        a = analyze(entities)
    except SketchError as exc:
        return False, str(exc), exc.points
    nh = sum(len(r["holes"]) for r in a["regions"])
    return True, (f"closed profile: {len(a['regions'])} region(s)" + (f", {nh} hole(s)" if nh else "")), []


# --------------------------------------------------------------------------
# 2D meshes
# --------------------------------------------------------------------------
def _quad_ok(nodes, quads, eps=0.0):
    """Mask of the quadrangles that are convex and counter-clockwise (corner cross products > eps)."""
    p = nodes[quads]
    e1 = np.roll(p, -1, axis=1) - p
    e0 = p - np.roll(p, 1, axis=1)
    cr = e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0]
    scale = np.mean(np.sum(e1 ** 2, axis=2), axis=1, keepdims=True)
    return np.all(cr > eps * scale, axis=1)


def _tri_area(nodes, tris):
    """Signed areas of the triangles."""
    p = nodes[tris]
    return 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                  - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))


def _neighbors(cells, nn):
    """Neighbour lists of the nodes (edges of the cells)."""
    k = cells.shape[1]
    e = np.concatenate([cells[:, [i, (i + 1) % k]] for i in range(k)])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return e


def _boundary_mask(cells, nn):
    """Mask of the nodes on the boundary of a 2D mesh (edges used by a single cell)."""
    k = cells.shape[1]
    e = np.sort(np.concatenate([cells[:, [i, (i + 1) % k]] for i in range(k)]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    b = np.zeros(nn, bool)
    b[u[cnt == 1].ravel()] = True
    return b


def smooth(nodes, cells, iters=20, fixed=None, relax=0.6):
    """Laplacian smoothing of the interior nodes; an iteration that would invert an element is cancelled."""
    nodes = nodes.copy()
    nn = nodes.shape[0]
    fixed = _boundary_mask(cells, nn) if fixed is None else fixed
    e = _neighbors(cells, nn)
    deg = np.bincount(e.ravel(), minlength=nn).astype(float)
    ok = (lambda X: _quad_ok(X, cells).all()) if cells.shape[1] == 4 else (lambda X: (_tri_area(X, cells) > 0).all())
    for _ in range(iters):
        s = np.zeros_like(nodes)
        np.add.at(s, e[:, 0], nodes[e[:, 1]]); np.add.at(s, e[:, 1], nodes[e[:, 0]])
        avg = s / np.maximum(deg, 1)[:, None]
        new = nodes.copy()
        m = ~fixed & (deg > 0)
        new[m] = nodes[m] + relax * (avg[m] - nodes[m])
        if not ok(new):
            break
        nodes = new
    return nodes


def _merge_points(nodes, cells, tol):
    """Merge the points within tol (rounded keys): (nodes, renumbered cells)."""
    q = np.round(nodes / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return nodes[first], inv.ravel()[cells]


def winslow(P, iters=100):
    """Winslow elliptic smoothing of a mapped grid P (m + 1, n + 1, 2), fixed boundary: more regular and more
    orthogonal mesh lines (equations alpha x_xixi - 2 beta x_xieta + gamma x_etaeta = 0). Original grid returned if
    the smoothing inverts an element.
    """
    X = P.copy()
    for _ in range(int(iters)):
        xe = 0.5 * (X[1:-1, 2:] - X[1:-1, :-2])           # derivative along xi (columns)
        xn = 0.5 * (X[2:, 1:-1] - X[:-2, 1:-1])           # derivative along eta (rows)
        a = np.sum(xn * xn, axis=2)[..., None]
        b = np.sum(xe * xn, axis=2)[..., None]
        g = np.sum(xe * xe, axis=2)[..., None]
        cross = X[2:, 2:] - X[2:, :-2] - X[:-2, 2:] + X[:-2, :-2]
        new = (a * (X[1:-1, 2:] + X[1:-1, :-2]) + g * (X[2:, 1:-1] + X[:-2, 1:-1]) - 0.5 * b * cross) \
            / np.maximum(2.0 * (a + g), 1e-300)
        d = new - X[1:-1, 1:-1]
        X[1:-1, 1:-1] += 0.8 * d
        if float(np.abs(d).max()) <= 1e-10 * float(np.ptp(P.reshape(-1, 2), axis=0).max() or 1.0):
            break
    m, n = P.shape[0] - 1, P.shape[1] - 1
    ids = np.arange((m + 1) * (n + 1)).reshape(m + 1, n + 1)
    q = np.column_stack([ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()])
    if not _quad_ok(X.reshape(-1, 2), q).all():
        return P
    return X


def _angle_dev(nodes, q):
    """Mean deviation of the corner angles of the quadrangles from 90 degrees."""
    p = nodes[q]
    e1 = np.roll(p, -1, axis=1) - p
    e0 = p - np.roll(p, 1, axis=1)
    c = np.einsum("ijk,ijk->ij", -e0, e1) / np.maximum(np.linalg.norm(e0, axis=2) * np.linalg.norm(e1, axis=2), 1e-300)
    return float(np.abs(np.degrees(np.arccos(np.clip(c, -1, 1))) - 90.0).mean())


def _min_sine(nodes, q):
    """Smallest sine of the corner angles of each quadrangle."""
    p = nodes[q]
    e1 = np.roll(p, -1, axis=1) - p
    e0 = p - np.roll(p, 1, axis=1)
    cr = e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0]
    return cr / np.maximum(np.linalg.norm(e0, axis=2) * np.linalg.norm(e1, axis=2), 1e-300)


def _curve_project(c, P):
    """(parameter t in [0, 1], distance, projected point) of the points P on the curve c (vectorised)."""
    if c.kind == "line":
        d = c.p1 - c.p0
        t = np.clip((P - c.p0) @ d / max(float(d @ d), 1e-300), 0.0, 1.0)
        Q = c.p0 + t[:, None] * d
        return t, np.linalg.norm(Q - P, axis=1), Q
    rel = P - c.c
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    if c.closed:
        t = np.mod((ang - c.a0) * np.sign(c.sweep), 2 * math.pi) / (2 * math.pi)
    else:
        u = np.mod((ang - c.a0) * np.sign(c.sweep), 2 * math.pi)
        sw = abs(c.sweep)
        t = np.where(u <= sw, u / sw, np.where(u - sw < 2 * math.pi - u, 1.0, 0.0))
    Q = c.points(t)
    return t, np.linalg.norm(Q - P, axis=1), Q


def smooth_transitions(nodes, quads, entities, band=5, iters=40, slide_boundary=True):
    """Smoothed size transitions on either side of the partition lines: Laplacian smoothing of the nodes within
    band rows of a partition line, weight decreasing with the distance (row); the nodes of the partition lines
    slide along their line, those of the outline along the outline (slide_boundary; lines without seed /
    progression / imposed position), junctions and corners fixed. An iteration that inverts an element or worsens
    the minimum angle of the elements is cancelled.
    """
    nodes = np.asarray(nodes, float).copy()
    quads = np.asarray(quads, np.int64)
    if quads.shape[1] != 4 or not len(quads):
        return nodes
    nn = len(nodes)
    size = float(np.ptp(nodes, axis=0).max()) or 1.0
    tol = 1e-6 * size
    curves, part, slide = [], [], []
    seeded = set(_SEED_CTX.get("seeds") or {}) | set(_SEED_CTX.get("bias") or {}) | set(_SEED_CTX.get("points") or {})
    for i, e in enumerate(entities):
        if e.get("construction") or e.get("reference"):
            continue
        try:
            c = Curve.from_entity(e, i)
        except SketchError:
            continue
        curves.append(c)
        part.append(bool(e.get("partition")))
        slide.append(bool(e.get("partition")) or (slide_boundary and i not in seeded))
    if not any(part):
        return nodes
    on = np.zeros((nn, len(curves)), bool)
    for k, c in enumerate(curves):
        on[:, k] = _curve_project(c, nodes)[1] <= tol
    ncur = on.sum(axis=1)
    bnd = _boundary_mask(quads, nn)
    # movable node: free interior, or on a single sliding curve (junctions, corners: fixed)
    single = ncur == 1
    k_of = np.where(single, on.argmax(axis=1), -1)
    slidable = np.array([slide[k] if k >= 0 else False for k in k_of])
    movable = (ncur == 0) & ~bnd | (single & slidable)
    # rows from the partition lines
    e = _neighbors(quads, nn)
    pnodes = on[:, [k for k, f in enumerate(part) if f]].any(axis=1)
    ring = np.full(nn, -1)
    ring[pnodes] = 0
    front = np.nonzero(pnodes)[0]
    adj = [[] for _ in range(nn)]
    for a_, b_ in e:
        adj[a_].append(b_); adj[b_].append(a_)
    for r_ in range(1, band + 1):
        nxt = []
        for i in front:
            for j in adj[i]:
                if ring[j] < 0:
                    ring[j] = r_; nxt.append(j)
        front = nxt
    w = np.where(ring >= 0, 1.0 - ring / (band + 1.0), 0.0) * movable
    if not (w > 0).any():
        return nodes
    deg = np.bincount(e.ravel(), minlength=nn).astype(float)
    q0 = float(_min_sine(nodes, quads).min())
    floor = min(q0, 0.95 * q0) if q0 > 0 else 0.0
    qn = quads.ravel()
    for _ in range(iters):
        if _SEED_CTX.get("psmooth_mode", "area") == "area":
            # centres of the neighbouring elements weighted by their area: neighbouring areas even out
            Pq = nodes[quads]
            A = np.abs(_tri_area(nodes, quads[:, :3]) + _tri_area(nodes, quads[:, [0, 2, 3]]))
            cen = Pq.mean(axis=1)
            acc = np.zeros_like(nodes); wsum = np.zeros(nn)
            np.add.at(acc, qn, np.repeat(cen * A[:, None], 4, axis=0))
            np.add.at(wsum, qn, np.repeat(A, 4))
            avg = acc / np.maximum(wsum, 1e-300)[:, None]
        else:
            acc = np.zeros_like(nodes)
            np.add.at(acc, e[:, 0], nodes[e[:, 1]]); np.add.at(acc, e[:, 1], nodes[e[:, 0]])
            avg = acc / np.maximum(deg, 1)[:, None]
        new = nodes + (0.5 * w)[:, None] * (avg - nodes)
        for k in np.unique(k_of[(w > 0) & single]):       # sliding nodes brought back onto their curve
            m = (k_of == k) & (w > 0)
            new[m] = _curve_project(curves[k], new[m])[2]
        if not _quad_ok(new, quads).all() or float(_min_sine(new, quads).min()) < floor:
            break
        nodes = new
    return nodes


def orthogonalize(nodes, quads, entities, iters=60):
    """Orthogonal smoothing of a quadrangle mesh of the profile: interior nodes by isoparametric smoothing,
    outline nodes sliding along the outline towards the foot of the perpendicular from their inner neighbour
    (mesh lines perpendicular to the boundary); corners of the outline, pocket outlines and drawn partitions
    fixed. An iteration that inverts an element or worsens the mean orthogonality is cancelled.
    """
    a = analyze(entities)
    size = a["size"]
    nn = len(nodes)
    segA, segB = [], []
    for L in a["loops"]:                           # outline: lines of a single segment, arcs in steps of 0.5 degree
        for c in L:
            m = 1 if c.kind == "line" else max(16, math.ceil(abs(c.sweep) / math.radians(0.5)))
            P_ = c.points(np.linspace(0.0, 1.0, m + 1))
            segA.append(P_[:-1]); segB.append(P_[1:])
    A_, B_ = np.vstack(segA), np.vstack(segB)
    bnd = _boundary_mask(quads, nn)
    # fixed nodes: corners of the outline (angle > 30 degrees), drawn pocket / partition lines
    fixed = np.zeros(nn, bool)
    e = np.sort(np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    be = u[cnt == 1]
    nb = [[] for _ in range(nn)]
    for i, j in be:
        nb[i].append(j); nb[j].append(i)
    for i in np.nonzero(bnd)[0]:
        if len(nb[i]) != 2:
            fixed[i] = True
            continue
        d0, d1 = nodes[i] - nodes[nb[i][0]], nodes[nb[i][1]] - nodes[i]
        ang = math.atan2(abs(d0[0] * d1[1] - d0[1] * d1[0]), float(d0 @ d1))
        if ang > CORNER_ANGLE:
            fixed[i] = True
    cons = [x for x in entities if (x.get("partition") and not x.get("auto")) or x.get("imprint")]
    if cons:
        cp = np.vstack([Curve.from_entity(x).points(np.linspace(0, 1, 400)) for x in cons])
        cA, cB = cp[:-1], cp[1:]
        fixed |= distance_to_segments(nodes, cA, cB) <= 1e-6 * size
    fixed |= np.asarray([False] * nn)
    # neighbours by edge and diagonal (isoparametric smoothing)
    k = quads
    edge_n = np.concatenate([k[:, [0, 1]], k[:, [1, 2]], k[:, [2, 3]], k[:, [3, 0]], k[:, [1, 0]], k[:, [2, 1]],
                             k[:, [3, 2]], k[:, [0, 3]]])
    diag_n = np.concatenate([k[:, [0, 2]], k[:, [2, 0]], k[:, [1, 3]], k[:, [3, 1]]])
    X = nodes.copy()
    best = _angle_dev(X, quads)
    inner = ~bnd & ~fixed
    slide = bnd & ~fixed
    # inner neighbour of the sliding nodes
    inn = {}
    for i, j in np.unique(np.sort(edge_n, axis=1), axis=0):
        for p_, q_ in ((i, j), (j, i)):
            if slide[p_] and not bnd[q_]:
                inn.setdefault(p_, []).append(q_)
    sl = np.array([i for i in inn], dtype=np.int64)
    for _ in range(int(iters)):
        Y = X.copy()
        se = np.zeros_like(X); ce = np.zeros(nn)
        np.add.at(se, edge_n[:, 0], X[edge_n[:, 1]]); np.add.at(ce, edge_n[:, 0], 1.0)
        sd = np.zeros_like(X); cd = np.zeros(nn)
        np.add.at(sd, diag_n[:, 0], X[diag_n[:, 1]]); np.add.at(cd, diag_n[:, 0], 1.0)
        iso = (se / np.maximum(ce, 1)[:, None]) * 2.0 - sd / np.maximum(cd, 1)[:, None]
        m = inner & (ce > 0) & (cd > 0)
        Y[m] = X[m] + 0.5 * (iso[m] - X[m])
        if sl.size:                                    # sliding of the boundary: foot of the perpendicular
            d = B_ - A_
            L2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)

            def proj(Q):
                """Projection of the points Q onto the outline segments (nearest foot point)."""
                w = Q[:, None, :] - A_[None, :, :]
                tt = np.clip(np.einsum("kij,ij->ki", w, d) / L2[None, :], 0, 1)
                F = A_[None, :, :] + tt[..., None] * d[None, :, :]
                j_ = np.argmin(np.einsum("kij,kij->ki", F - Q[:, None, :], F - Q[:, None, :]), axis=1)
                return F[np.arange(len(Q)), j_]
            Q = np.array([X[inn[i]].mean(axis=0) for i in sl])
            mv = proj(Q) - X[sl]
            n0 = np.array([np.linalg.norm(X[nb[i][0]] - X[i]) for i in sl])
            n1 = np.array([np.linalg.norm(X[nb[i][1]] - X[i]) for i in sl])
            lim = 0.4 * np.minimum(n0, n1)
            nm = np.linalg.norm(mv, axis=1)
            mv *= np.minimum(1.0, lim / np.maximum(nm, 1e-300))[:, None]
            Y[sl] = proj(X[sl] + 0.5 * mv)
        if not _quad_ok(Y, quads).all():
            break
        dv = _angle_dev(Y, quads)
        if dv > best - 1e-6:
            break
        X, best = Y, dv
    return X


def coons(B, R, T, L):
    """Transfinite interpolation: B (bottom, n+1 points from left to right), T (top, same), L (left, m+1 points
    from bottom to top), R (right, same). Returns (nodes (m+1, n+1, 2), quads).
    """
    n, m = len(B) - 1, len(L) - 1
    xi = np.linspace(0, 1, n + 1)[None, :, None]
    eta = np.linspace(0, 1, m + 1)[:, None, None]
    P = ((1 - eta) * B[None] + eta * T[None] + (1 - xi) * L[:, None] + xi * R[:, None]
         - ((1 - xi) * (1 - eta) * B[0] + xi * (1 - eta) * B[-1] + xi * eta * T[-1] + (1 - xi) * eta * T[0]))
    P[0, :], P[-1, :], P[:, 0], P[:, -1] = B, T, L, R
    if _SEED_CTX.get("winslow") and n >= 2 and m >= 2:      # elliptic smoothing (Winslow) of the mapped patch
        P = winslow(P, int(_SEED_CTX["winslow"]))
    ids = np.arange((m + 1) * (n + 1)).reshape(m + 1, n + 1)
    q = np.column_stack([ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()])
    return P.reshape(-1, 2), q


def _sides(loop):
    """Split a loop into sides at the corners (change of direction > CORNER_ANGLE)."""
    n = len(loop)
    corners = []
    for i in range(n):
        t0 = loop[i - 1].tangent(1.0)
        t1 = loop[i].tangent(0.0)
        ang = math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(np.dot(t0, t1)))
        if abs(ang) > CORNER_ANGLE:
            corners.append(i)
    if not corners:
        return [list(loop)] if n > 1 or not loop[0].closed else []
    sides = []
    for k, c in enumerate(corners):
        nxt = corners[(k + 1) % len(corners)]
        idx = list(range(c, nxt)) if nxt > c else list(range(c, n)) + list(range(0, nxt))
        sides.append([loop[i] for i in idx])
    return sides


def _split_chain(chain):
    """Split a chain of curves into two halves of equal length."""
    lens = np.array([c.length() for c in chain])
    half = 0.5 * lens.sum()
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    k = int(np.clip(np.searchsorted(cum, half, side="right") - 1, 0, len(chain) - 1))
    t = (half - cum[k]) / lens[k]
    if t < 1e-9:
        return chain[:k], chain[k:]
    if t > 1 - 1e-9:
        return chain[:k + 1], chain[k + 1:]
    a, b = chain[k].split(t)
    return chain[:k] + [a], [b] + chain[k + 1:]


def _chain_len(ch):
    """Total length of a chain of curves."""
    return sum(c.length() for c in ch)


# divisions imposed during a profile mesh: sizes per direction (hu, hv) of the sketch plane and seeds per
# entity (number of elements on the line / arc / circle of given index)
_SEED_CTX = {"hdir": None, "seeds": {}, "elen": {}, "bias": {}, "ents": {}, "points": {}}


def bias_fractions(n, ratio=1.0, mode="single", flip=False):
    """n + 1 positions (0 ... 1) of n elements of progressive sizes: "single" - ratio between the last and the
    first element; "double" - ratio between the middle element and the end ones (ratio < 1: refined in the
    middle, > 1: refined at the ends); flip: direction reversed.
    """
    n = int(n)
    r = float(ratio)
    if n < 2 or r <= 0 or abs(r - 1.0) < 1e-12:
        return np.linspace(0.0, 1.0, n + 1)
    i = np.arange(n, dtype=float)
    if mode == "double":
        d = np.minimum(i, n - 1 - i) / max((n - 1) / 2.0, 1e-300)
        sz = r ** d
    else:
        sz = r ** (i / (n - 1))
    t = np.concatenate([[0.0], np.cumsum(sz)]) / sz.sum()
    t[-1] = 1.0
    if flip:
        t = 1.0 - t[::-1]
    return t


def _bias_of(c):
    """Progression (ratio, mode, flip) of the curve c in the direction of its original entity, or None."""
    b = _SEED_CTX["bias"].get(c.ent) if _SEED_CTX["bias"] else None
    if not b:
        return None
    E = _SEED_CTX["ents"].get(c.ent)
    rev = False
    if E is not None:
        if c.kind == "line":
            rev = float((c.p1 - c.p0) @ (E.p1 - E.p0)) < 0
        else:
            rev = c.sweep * E.sweep < 0
    return float(b.get("ratio", 1.0)), b.get("mode", "single"), bool(b.get("flip")) != rev


def _sub_points(c):
    """Imposed positions (edge_points) on the curve c, portion of a line of the sketch: parameters (0 ... 1) of c,
    end points included, or None.
    """
    P = _SEED_CTX.get("points") or {}
    if c.kind != "line" or c.ent not in P:
        return None
    E = P[c.ent][0]
    d = E.p1 - E.p0
    L2 = float(d @ d)
    if L2 <= 0:
        return None
    ta, tb = float((c.p0 - E.p0) @ d) / L2, float((c.p1 - E.p0) @ d) / L2
    lo, hi = min(ta, tb), max(ta, tb)
    tol = 1e-7
    f = P[c.ent][1]
    inner = f[(f > lo + tol) & (f < hi - tol)]
    t = np.concatenate([[lo], inner, [hi]])
    u = (t - ta) / (tb - ta) if abs(tb - ta) > 1e-300 else t
    return np.sort(u)


def _curve_pts(c, n):
    """n + 1 points of the curve: imposed positions (edge_points), progression of the seed of its entity,
    otherwise uniform arc length.
    """
    sp = _sub_points(c)
    if sp is not None and len(sp) == int(n) + 1:
        return c.points(sp)
    b = _bias_of(c)
    if b is None:
        return c.points(np.linspace(0.0, 1.0, int(n) + 1))
    return c.points(bias_fractions(n, *b))


def set_points(entities, points):
    """Imposed positions of the nodes on lines of the sketch {index: [fractions 0 ... 1 from p1]} (conforming join
    of two meshing regions).
    """
    out = {}
    for k, f in (points or {}).items():
        try:
            out[int(k)] = (Curve.from_entity(entities[int(k)], int(k)), np.unique(np.clip(np.asarray(f, float), 0, 1)))
        except (SketchError, IndexError, KeyError):
            pass
    _SEED_CTX["points"] = out


def set_bias(entities, bias):
    """Progressions of the line seeds {entity index: {"ratio", "mode", "flip"}} for the current mesh."""
    _SEED_CTX["bias"] = {int(k): dict(v) for k, v in (bias or {}).items() if v}
    ents = {}
    for k in _SEED_CTX["bias"]:
        try:
            ents[k] = Curve.from_entity(entities[k], k)
        except (SketchError, IndexError, KeyError):
            pass
    _SEED_CTX["ents"] = ents


def _curve_metric(c, h):
    """"Natural" number of elements along a curve: length / h, or integral of sqrt((du/hu)^2 + (dv/hv)^2)."""
    hd = _SEED_CTX["hdir"]
    if hd is None:
        return c.length() / h
    P = c.points(np.linspace(0.0, 1.0, 2 if c.kind == "line" else 33))
    d = np.diff(P, axis=0)
    return float(np.sum(np.hypot(d[:, 0] / hd[0], d[:, 1] / hd[1])))


def _curve_seed(c):
    """Number of elements imposed on the curve (imposed positions, seed of its entity, prorated if the entity is
    cut).
    """
    sp = _sub_points(c)
    if sp is not None:
        return float(len(sp) - 1)
    seeds, elen = _SEED_CTX["seeds"], _SEED_CTX["elen"]
    if not seeds or c.ent not in seeds or elen.get(c.ent, 0) <= 0:
        return None
    return float(seeds[c.ent]) * c.length() / elen[c.ent]


def _nd_chain(curves, h, lo=1):
    """Number of divisions of a chain of curves (seeds, sizes per direction, otherwise length / h)."""
    tot = 0.0
    for c in curves:
        sd = _curve_seed(c)
        tot += sd if sd is not None else _curve_metric(c, h)
    return max(lo, int(round(tot)))


def _sample_side(curves, n, h=None):
    """n + 1 points on a chain of curves: seeds honoured (number of points per curve), otherwise distribution
    according to the sizes per direction, otherwise uniform arc length.
    """
    if len(curves) == 1 and (_bias_of(curves[0]) is not None or _sub_points(curves[0]) is not None):
        return _curve_pts(curves[0], n)
    if len(curves) == 1 or (not _SEED_CTX["seeds"] and _SEED_CTX["hdir"] is None and not _SEED_CTX["bias"]
                            and not _SEED_CTX.get("points")):
        return sample_chain(curves, n)
    want = []
    for c in curves:
        sd = _curve_seed(c)
        want.append((sd, _curve_metric(c, h if h else max(c.length(), 1e-300))))
    fixed = [int(round(sd)) if sd is not None else None for sd, _ in want]
    free = [i for i, f in enumerate(fixed) if f is None]
    rest = n - sum(f for f in fixed if f is not None)
    if rest < len(free) or (not free and rest != 0):
        return sample_chain(curves, n)
    counts = list(fixed)
    if free:
        w = np.array([max(want[i][1], 1e-12) for i in free])
        raw = rest * w / w.sum()
        k = np.maximum(1, np.floor(raw).astype(int))
        while k.sum() < rest:
            k[int(np.argmax(raw - k))] += 1
        while k.sum() > rest:
            j = int(np.argmax(np.where(k > 1, k - raw, -np.inf)))
            k[j] -= 1
        for i, kk in zip(free, k):
            counts[i] = int(kk)
    if any(cn < 1 for cn in counts):
        return sample_chain(curves, n)
    pts = [_curve_pts(c, cn)[:-1] for c, cn in zip(curves, counts)]
    out = np.vstack(pts + [curves[-1].end[None, :]])
    return out


def _nd(length, h, lo=1):
    """Number of divisions of a length for the size h (at least lo)."""
    return max(lo, int(round(length / h)))


def _structured_patch_n(sides, h):
    """Profile with N != 4 sides: N mapped quadrangles around a central point."""
    N = len(sides)
    target = np.array([_nd_chain(s, h, 2) for s in sides], float)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, (i - 1) % N] += 1; A[i, (i + 1) % N] += 1
    k = np.linalg.lstsq(A, target, rcond=None)[0]
    k = np.maximum(1, np.round(k)).astype(int)
    n = [int(k[(i - 1) % N] + k[(i + 1) % N]) for i in range(N)]
    S = [_sample_side(s, n[i], h) for i, s in enumerate(sides)]
    M = [S[i][k[(i - 1) % N]] for i in range(N)]
    C = np.mean(M, axis=0)
    spoke = [M[i][None, :] + np.linspace(0, 1, k[i] + 1)[:, None] * (C - M[i])[None, :] for i in range(N)]
    nodes, quads, off = [], [], 0
    for i in range(N):
        j = (i - 1) % N
        B = S[i][:k[j] + 1]                       # V_i -> M_i
        R = spoke[i]                               # M_i -> C
        T = spoke[j]                               # M_{i-1} -> C
        L = S[j][::-1][:k[i] + 1]                  # V_i -> M_{i-1}
        P, q = coons(B, R, T, L)
        nodes.append(P); quads.append(q + off); off += len(P)
    nodes, quads = np.vstack(nodes), np.vstack(quads)
    nodes, quads = _merge_points(nodes, quads, 1e-9 * max(_chain_len(s) for s in sides))
    return nodes, quads


def _disk(c, R, h, ent=None):
    """Mapped mesh of a disc (O-grid: central square and ring), seed of the circle honoured."""
    from .meshgen import quarter_disk_quads
    nc = _nd(0.5 * R, h); nr = _nd(0.5 * R, h)
    sd = _SEED_CTX["seeds"].get(ent) if ent is not None else None
    if sd:                                              # seed on the circle: 8 nc elements around
        nc = max(1, int(round(sd / 8.0)))
    n0, q0 = quarter_disk_quads(R, nc, nr)
    nodes, quads, off = [], [], 0
    for k in range(4):
        a = 0.5 * math.pi * k
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        nodes.append(n0 @ rot.T); quads.append(q0 + off); off += len(n0)
    nodes, quads = _merge_points(np.vstack(nodes), np.vstack(quads), 1e-9 * R)
    return nodes + np.asarray(c)[None, :], quads


def _annulus(c, r, R, h, ents=()):
    """Mapped mesh of the ring between two concentric circles."""
    nr = _nd(R - r, h)
    nt = max(8, int(4 * round(math.pi * (R + r) / h / 4)))
    sd = [_SEED_CTX["seeds"][e] for e in ents if e in _SEED_CTX["seeds"]]
    if sd:                                              # seed on one of the circles: number around
        nt = max(4, int(max(sd)))
    th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
    rr = np.linspace(r, R, nr + 1)
    P = np.asarray(c)[None, None, :] + rr[:, None, None] * np.stack([np.cos(th), np.sin(th)], axis=-1)[None]
    ids = np.arange((nr + 1) * nt).reshape(nr + 1, nt)
    i, j = np.meshgrid(np.arange(nr), np.arange(nt), indexing="ij")
    j1 = (j + 1) % nt
    q = np.column_stack([ids[i, j].ravel(), ids[i + 1, j].ravel(), ids[i + 1, j1].ravel(), ids[i, j1].ravel()])
    return P.reshape(-1, 2), q


def _orthogonal_grid(region, h):
    """Profile whose straight edges are all horizontal or vertical (holes included): Cartesian grid through all
    the vertices (mapped rectangular blocks, conforming with each other), outer cells removed. None if the profile
    is not orthogonal.
    """
    loops = [region["outer"]] + list(region["holes"])
    curves = [c for lp in loops for c in lp]
    if not curves or any(c.kind != "line" for c in curves):
        return None
    allp = np.array([p for c in curves for p in (c.start, c.end)])
    size = float(np.max(np.ptp(allp, axis=0)))
    tol = 1e-9 * max(size, 1e-300)
    for c in curves:
        d = c.end - c.start
        if abs(d[0]) > tol and abs(d[1]) > tol:
            return None

    def breaks(v):
        """Sorted coordinates with near duplicates merged."""
        v = np.sort(v)
        out = [v[0]]
        for x in v[1:]:
            if x - out[-1] > 1e3 * tol:
                out.append(x)
        return np.array(out)

    gx, gy = breaks(allp[:, 0]), breaks(allp[:, 1])
    hd = _SEED_CTX["hdir"] or (h, h)

    def counts(g, axis, hh):                        # divisions per interval; seeds of the parallel lines
        """Divisions of each grid interval along axis (seeds of the parallel lines honoured)."""
        nk = [_nd(g[i + 1] - g[i], hh) for i in range(len(g) - 1)]
        seeded = [0] * len(nk)
        for c in curves:
            sd = _curve_seed(c)
            if sd is None:
                continue
            a_, b_ = sorted((float(c.start[axis]), float(c.end[axis])))
            L = b_ - a_
            if L <= 1e3 * tol or abs(float(c.end[1 - axis]) - float(c.start[1 - axis])) > 1e3 * tol:
                continue
            for i in range(len(g) - 1):
                if g[i] >= a_ - 1e3 * tol and g[i + 1] <= b_ + 1e3 * tol:
                    seeded[i] = max(seeded[i], max(1, int(round(sd * (g[i + 1] - g[i]) / L))))
        return [s_ if s_ else n_ for s_, n_ in zip(seeded, nk)]
    nxs, nys = counts(gx, 0, hd[0]), counts(gy, 1, hd[1])
    xs = np.concatenate([np.linspace(gx[i], gx[i + 1], nxs[i] + 1)[:-1]
                         for i in range(len(gx) - 1)] + [gx[-1:]])
    ys = np.concatenate([np.linspace(gy[i], gy[i + 1], nys[i] + 1)[:-1]
                         for i in range(len(gy) - 1)] + [gy[-1:]])
    nx, ny = len(xs), len(ys)
    cx, cy = np.meshgrid(0.5 * (xs[:-1] + xs[1:]), 0.5 * (ys[:-1] + ys[1:]), indexing="ij")
    polys = [np.array([c.start for c in lp]) for lp in loops]
    inside = points_in_polygons(np.column_stack([cx.ravel(), cy.ravel()]), polys).reshape(nx - 1, ny - 1)
    ids = np.arange(nx * ny).reshape(nx, ny)
    i, j = np.nonzero(inside)
    q = np.column_stack([ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]])
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])
    used, inv = np.unique(q, return_inverse=True)
    return P[used], inv.reshape(q.shape)


def structured_region(region, h):
    """Mapped mesh of a region: orthogonal grid, O-grid around holes, or simple shapes (disc, 4 / N sides)."""
    grid = _orthogonal_grid(region, h)              # orthogonal profile (rectangles, notches, holes): grid
    if grid is not None:
        return grid
    outer, holes = region["outer"], region["holes"]
    if holes:
        if (len(holes) == 1 and len(outer) == 1 and outer[0].closed and len(holes[0]) == 1 and holes[0][0].closed
                and np.linalg.norm(outer[0].c - holes[0][0].c) < 1e-6 * outer[0].r):
            return _annulus(outer[0].c, holes[0][0].r, outer[0].r, h, (outer[0].ent, holes[0][0].ent))
        return ogrid_region(region, h)                  # O-rings around the holes
    res = _structured_simple(region, h)
    if res is not None and _min_sin(*res) >= MIN_SIN_STRUCTURED:
        return res
    try:                                                # central rectangle + ring (curved outline)
        alt = ogrid_region(region, h)
        if res is None or _min_sin(*alt) > _min_sin(*res):
            return alt
    except SketchError:
        pass
    if res is not None:
        return res
    n = len(_sides(outer)) or 1
    raise SketchError(f"structured mesh impossible for this {n}-sided profile (inverted "
                      "elements) — choose the free mesh or split the profile into several parts")


def _structured_simple(region, h):
    """Mapped mesh of a region without holes (grid, disc, 4 sides, N sides); None on failure."""
    outer = region["outer"]
    if len(outer) == 1 and outer[0].closed:
        return _disk(outer[0].c, outer[0].r, h, outer[0].ent)
    sides = _sides(outer)
    if not sides:
        sides = [list(outer)]
    while len(sides) < 3:                                       # virtual sides on the longest ones
        i = int(np.argmax([_chain_len(s) for s in sides]))
        a, b = _split_chain(sides[i])
        sides[i:i + 1] = [a, b]
    if len(sides) == 4:
        res = _map4(sides, h)
        if res is not None:
            return res
    else:
        nodes, quads = _structured_patch_n(sides, h)
        nodes = smooth(nodes, quads, iters=30)
        if not _quad_ok(nodes, quads).all():
            nodes = _untangle(nodes, quads)
        if _quad_ok(nodes, quads).all():
            return nodes, quads
        if 4 < len(sides) <= 12:                     # 4 corners chosen among the N: sides grouped
            import itertools
            turn = []
            for i in range(len(sides)):
                t0, t1 = sides[i - 1][-1].tangent(1.0), sides[i][0].tangent(0.0)
                turn.append(math.atan2(t0[0] * t1[1] - t0[1] * t1[0], float(np.dot(t0, t1))))
            combos = sorted(itertools.combinations(range(len(sides)), 4), key=lambda c: -sum(turn[i] for i in c))
            for c in combos[:40]:
                groups = [sum((sides[j % len(sides)] for j in range(c[k], c[k + 1] if k < 3 else c[0] + len(sides))),
                              []) for k in range(4)]
                res = _map4(groups, h)
                if res is not None:
                    return res
    return None



# --------------------------------------------------------------------------
# Mapped mesh of holed / curved profiles: O-rings around the circular holes,
# Cartesian grid (orthogonal outline) or central rectangle + ring of rays (curved outline)
# --------------------------------------------------------------------------
def _rect_loop(x0, y0, x1, y1):
    """Loop of 4 lines of the rectangle (x0, y0, x1, y1)."""
    P = [np.array(p, float) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return [Curve("line", P[k], P[(k + 1) % 4]) for k in range(4)]


def _is_circle_loop(loop):
    """Is the loop a single full circle?"""
    return len(loop) == 1 and loop[0].closed


def _is_orth_loop(loop, tol):
    """Is the loop made only of horizontal and vertical lines?"""
    for c in loop:
        if c.kind != "line":
            return False
        d = c.end - c.start
        if abs(d[0]) > tol and abs(d[1]) > tol:
            return False
    return True


def _rect_fits(R, outer_poly, blockers, margin):
    """Rectangle R = (x0, y0, x1, y1) inside the outline (margin), outside the other obstacles (polygons)."""
    x0, y0, x1, y1 = R
    t = np.linspace(0.0, 1.0, 41)[:-1]
    side = np.vstack([np.column_stack([x0 + (x1 - x0) * t, np.full_like(t, y0)]),
                      np.column_stack([np.full_like(t, x1), y0 + (y1 - y0) * t]),
                      np.column_stack([x1 - (x1 - x0) * t, np.full_like(t, y1)]),
                      np.column_stack([np.full_like(t, x0), y1 - (y1 - y0) * t])])
    if not points_in_polygons(side, [outer_poly]).all():
        return False
    if margin > 0 and distance_to_segments(side, outer_poly, np.roll(outer_poly, -1, axis=0)).min() < margin:
        return False
    inside = lambda P: (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)  # noqa: E731
    if inside(outer_poly).any():
        return False
    for poly in blockers:
        if points_in_polygons(side, [poly]).any() or inside(poly).any():
            return False
    return True


def _hole_rects(circles, outer_poly, others, h, breaks, fmax=2.0):
    """Square enclosing each circular hole (O-ring): side 2 a, a in [1.3 r; 2 r], inside the outline and without
    overlap; sides snapped onto the neighbouring grid lines (< 0.6 h).
    """
    rects = []
    for i, (c, r) in enumerate(circles):
        blockers = list(others) + [np.array([[R[0], R[1]], [R[2], R[1]], [R[2], R[3]], [R[0], R[3]]]) for R in rects]
        blockers += [c2 + r2 * np.column_stack([np.cos(np.linspace(0, 2 * math.pi, 48, endpoint=False)),
                                                np.sin(np.linspace(0, 2 * math.pi, 48, endpoint=False))])
                     for j, (c2, r2) in enumerate(circles) if j != i]
        R = None
        for f in np.linspace(fmax, 1.3, 15):
            a = f * r
            cand = (c[0] - a, c[1] - a, c[0] + a, c[1] + a)
            if _rect_fits(cand, outer_poly, blockers, 0.0):
                R = list(cand)
                break
        if R is None:
            raise SketchError("structured mesh: no room for the ring around a hole (hole too close to the "
                              "edge or to another hole) — choose the free mesh", [c])
        for k, v in enumerate(R):                       # snapping onto the existing lines
            lines = breaks[k % 2]
            if len(lines):
                j = int(np.argmin(np.abs(lines - v)))
                w = float(lines[j])
                trial = list(R); trial[k] = w
                if abs(w - v) < 0.6 * h and min(abs(trial[0] - c[0]), abs(trial[2] - c[0]), abs(trial[1] - c[1]),
                                                abs(trial[3] - c[1])) >= 1.2 * r \
                        and _rect_fits(tuple(trial), outer_poly, blockers, 0.0):
                    R = trial
        rects.append(tuple(R))
        breaks[0] = np.concatenate([breaks[0], [R[0], R[2]]])
        breaks[1] = np.concatenate([breaks[1], [R[1], R[3]]])
    return rects


def _perimeter_nodes(P, R, C, tol):
    """Nodes of P on the boundary of the rectangle R, sorted by angle around C."""
    x0, y0, x1, y1 = R
    on = (((np.abs(P[:, 0] - x0) < tol) | (np.abs(P[:, 0] - x1) < tol)) & (P[:, 1] > y0 - tol) & (P[:, 1] < y1 + tol)) | \
         (((np.abs(P[:, 1] - y0) < tol) | (np.abs(P[:, 1] - y1) < tol)) & (P[:, 0] > x0 - tol) & (P[:, 0] < x1 + tol))
    ids = np.nonzero(on)[0]
    ang = np.arctan2(P[ids, 1] - C[1], P[ids, 0] - C[0])
    return ids[np.argsort(ang)]


def _ring(P, loop_ids, targets, nl):
    """Ring of nl layers between the nodes loop_ids of P and the points targets (same order)."""
    N = len(loop_ids)
    s = np.linspace(0.0, 1.0, nl + 1)[1:, None, None]
    R = (1 - s) * P[loop_ids][None] + s * targets[None]          # (nl, N, 2)
    ids = np.vstack([loop_ids[None], len(P) + np.arange(nl * N).reshape(nl, N)])
    i, j = np.meshgrid(np.arange(nl), np.arange(N), indexing="ij")
    j1 = (j + 1) % N
    q = np.column_stack([ids[i, j].ravel(), ids[i + 1, j].ravel(), ids[i + 1, j1].ravel(), ids[i, j1].ravel()])
    nodes = np.vstack([P, R.reshape(-1, 2)])
    return nodes, q, ids


def _orient(nodes, q):
    """Quadrangles reoriented counter-clockwise."""
    neg = _tri_area(nodes, q[:, :3]) + _tri_area(nodes, q[:, [0, 2, 3]]) < 0
    q = q.copy(); q[neg] = q[neg][:, ::-1]
    return q


def _min_sin(nodes, q):
    """Quality of a quadrangle mesh: smallest sine of a corner angle (1: rectangles)."""
    p = nodes[q]
    e1 = np.roll(p, -1, axis=1) - p
    e0 = p - np.roll(p, 1, axis=1)
    cr = e0[..., 0] * e1[..., 1] - e0[..., 1] * e1[..., 0]
    ln = np.linalg.norm(e0, axis=2) * np.linalg.norm(e1, axis=2)
    return float((cr / np.maximum(ln, 1e-300)).min()) if len(q) else 1.0


def _closest_on_polyline(X, poly):
    """Closest point of each point X on the closed polygon poly."""
    A, B = poly, np.roll(poly, -1, axis=0)
    E = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", E, E), 1e-300)
    out = np.empty_like(X)
    for s in range(0, len(X), 512):
        x = X[s:s + 512]
        t = np.clip(np.einsum("nij,ij->ni", x[:, None, :] - A[None], E) / L2[None], 0.0, 1.0)
        Q = A[None] + t[..., None] * E[None]
        d = np.einsum("nij,nij->ni", Q - x[:, None], Q - x[:, None])
        out[s:s + 512] = Q[np.arange(len(x)), d.argmin(axis=1)]
    return out


MIN_SIN_STRUCTURED = 0.2            # minimum accepted quality (sine of the smallest corner angle)


def _eccentric_annulus(oc, R, ic, r, h):
    """Ring between a circle (oc, R) and a non-concentric circular hole (ic, r): rays from the centre of the hole."""
    nt = max(8, int(4 * round(math.pi * (R + r) / h / 4)))
    th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
    d = np.column_stack([np.cos(th), np.sin(th)])
    w = ic - oc                                         # |ic + t d - oc| = R
    bq = d @ w
    t = -bq + np.sqrt(np.maximum(bq ** 2 - (w @ w - R * R), 0.0))
    inner = ic + r * d
    outer = ic + t[:, None] * d
    nr = _nd(float(np.mean(t - r)), h)
    s = np.linspace(0.0, 1.0, nr + 1)[:, None, None]
    P = (1 - s) * inner[None] + s * outer[None]
    ids = np.arange((nr + 1) * nt).reshape(nr + 1, nt)
    i, j = np.meshgrid(np.arange(nr), np.arange(nt), indexing="ij")
    j1 = (j + 1) % nt
    q = np.column_stack([ids[i, j].ravel(), ids[i + 1, j].ravel(), ids[i + 1, j1].ravel(), ids[i, j1].ravel()])
    P = P.reshape(-1, 2)
    return P, _orient(P, q)


def _ogrid_build(grid_region, circles, rects, core, Cc, outer_poly, h, size, mode):
    """Mesh of a layout (grid + rings of the holes + outer ring); None if invalid."""
    res = _orthogonal_grid(grid_region, h)
    if res is None or len(res[1]) == 0:
        return None
    P, q = res
    cells = [_orient(P, q)]
    gtol = 1e-7 * size
    for (c, r), R in zip(circles, rects):               # rings around the holes
        loop = _perimeter_nodes(P, R, c, gtol)
        if len(loop) < 8:
            return None
        V = P[loop] - c
        th = np.arctan2(V[:, 1], V[:, 0])
        tgt = c + r * np.column_stack([np.cos(th), np.sin(th)])
        nl = _nd(float(np.mean(np.linalg.norm(V, axis=1)) - r), h)
        P, rq, _ = _ring(P, loop, tgt, nl)
        cells.append(_orient(P, rq))
    if core is not None:                                 # outer ring
        loop = _perimeter_nodes(P, core, Cc, gtol)
        V = P[loop] - Cc
        th = np.arctan2(V[:, 1], V[:, 0])
        if mode == "ray":                                # rays from the centre of the rectangle
            rr, star = _ray_radius(outer_poly, Cc, th)
            if not star:
                return None
            tgt = Cc + rr[:, None] * np.column_stack([np.cos(th), np.sin(th)])
        else:                                            # nearest point of the outline
            tgt = _closest_on_polyline(P[loop], outer_poly)
        gap = np.linalg.norm(tgt - P[loop], axis=1)
        if gap.min() <= 1e-9 * size:
            return None
        nl = _nd(float(np.mean(gap)), h)
        P, rq, ids = _ring(P, loop, tgt, nl)
        rq = _orient(P, rq)
        cells.append(rq)
        if nl >= 2:                                      # intermediate layers smoothed (fixed boundaries)
            allq = np.vstack(cells)
            fixed = np.ones(len(P), bool); fixed[ids[1:-1].ravel()] = False
            Ps = smooth(P, allq, iters=25, fixed=fixed, relax=0.5)
            if _quad_ok(Ps, allq).all() and _min_sin(Ps, allq) > _min_sin(P, allq):
                P = Ps
    q = np.vstack(cells)
    if not _quad_ok(P, q).all():
        return None
    return P, q


def ogrid_region(region, h):
    """Holed profile (circular holes and / or axis-aligned rectangular holes) or curved outline: O-ring around each
    circular hole (from the circle to a square), Cartesian grid of the rest (orthogonal outline) or of a central
    rectangle joined to the outline by a ring (curved outline: rays from the centre or projection onto the
    outline). Several layouts are tried, the best quality (smallest corner angle) is kept. Raises SketchError if
    none fits.
    """
    outer, holes = region["outer"], list(region["holes"])
    size = max(_chain_len(outer), 1e-300)
    tol = 1e-9 * size
    circles = [(np.asarray(lp[0].c, float), float(lp[0].r)) for lp in holes if _is_circle_loop(lp)]
    rect_holes = [lp for lp in holes if not _is_circle_loop(lp)]
    for lp in rect_holes:
        if not _is_orth_loop(lp, tol):
            raise SketchError("structured mesh: holes must be circles or rectangles aligned with the axes "
                              "— choose the free mesh")
    if _is_circle_loop(outer) and len(circles) == 1 and not rect_holes:    # eccentric ring
        P, q = _eccentric_annulus(np.asarray(outer[0].c, float), float(outer[0].r), circles[0][0], circles[0][1], h)
        if _quad_ok(P, q).all() and _min_sin(P, q) >= MIN_SIN_STRUCTURED:
            return P, q
    outer_poly = discretize_loop(outer, size / 2000.0)
    other_polys = [np.array([c.start for c in lp]) for lp in rect_holes]
    best, best_q = None, -1.0
    if _is_orth_loop(outer, tol):
        allp = np.array([c.start for lp in [outer] + rect_holes for c in lp])
        for fmax in (2.0, 1.7, 1.5):
            try:
                rects = _hole_rects(circles, outer_poly, other_polys, h,
                                    [np.unique(allp[:, 0]), np.unique(allp[:, 1])], fmax)
            except SketchError:
                if fmax == 1.5 and best is None:
                    raise
                continue
            grid = {"outer": outer, "holes": rect_holes + [_rect_loop(*R) for R in rects]}
            res = _ogrid_build(grid, circles, rects, None, None, outer_poly, h, size, "ray")
            if res is not None and _min_sin(*res) > best_q:
                best, best_q = res, _min_sin(*res)
            if not circles:
                break
    else:
        A = _signed_area(outer_poly)
        x, y = outer_poly[:, 0], outer_poly[:, 1]
        x1_, y1_ = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1_ - x1_ * y
        G = np.array([((x + x1_) * cr).sum(), ((y + y1_) * cr).sum()]) / (6.0 * A)
        lo, hi = outer_poly.min(axis=0), outer_poly.max(axis=0)
        ext = hi - lo
        brk = [np.zeros(0), np.zeros(0)]
        if rect_holes:
            allp = np.array([c.start for lp in rect_holes for c in lp])
            brk = [np.unique(allp[:, 0]), np.unique(allp[:, 1])]
        tried = 0
        for fmax in ((2.0, 1.7, 1.5, 1.3) if circles else (None,)):
            try:
                rects = _hole_rects(circles, outer_poly, other_polys, h, [brk[0].copy(), brk[1].copy()], fmax) \
                    if circles else []
            except SketchError:
                continue
            boxes = [np.array([[R[0], R[1]], [R[2], R[3]]]) for R in rects] + \
                [np.array([p.min(axis=0), p.max(axis=0)]) for p in other_polys]
            # central rectangles: scaling of the bounding box or uniform inset of the boundary
            cores = [(G - f * 0.5 * ext, G + f * 0.5 * ext) for f in (0.55, 0.45, 0.65, 0.35)]
            cores += [(lo + d * ext.min(), hi - d * ext.min()) for d in (0.2, 0.3, 0.4)]
            for c0, c1 in cores:
                for grow in (h, 0.5 * h):
                    if boxes:                            # encloses the holes (+ one cell)
                        c0g = np.minimum(c0, np.min([b_[0] for b_ in boxes], axis=0) - grow)
                        c1g = np.maximum(c1, np.max([b_[1] for b_ in boxes], axis=0) + grow)
                    else:
                        c0g, c1g = c0, c1
                    if np.any(c1g - c0g <= 0):
                        continue
                    core = (c0g[0], c0g[1], c1g[0], c1g[1])
                    if not _rect_fits(core, outer_poly, [], 0.3 * h):
                        continue
                    Cc = 0.5 * (c0g + c1g)
                    grid = {"outer": _rect_loop(*core), "holes": rect_holes + [_rect_loop(*R) for R in rects]}
                    for mode in ("ray", "nearest"):
                        tried += 1
                        res = _ogrid_build(grid, circles, rects, core, Cc, outer_poly, h, size, mode)
                        if res is not None and _min_sin(*res) > best_q:
                            best, best_q = res, _min_sin(*res)
                    if not boxes:
                        break
            if best_q > 0.6:
                break
    if best is None or best_q < MIN_SIN_STRUCTURED:
        raise SketchError("structured mesh: no good mapped decomposition for this profile (holes too close "
                          "to the edge or to each other, or outline too far from star-shaped) — choose the "
                          "free mesh")
    return best


def _map4(sides, h):
    """Transfinite interpolation of a 4-sided profile (untangled by smoothing if needed); None on failure."""
    n = max(_nd_chain(sides[0], h), _nd_chain(sides[2], h))
    m = max(_nd_chain(sides[1], h), _nd_chain(sides[3], h))
    B = _sample_side(sides[0], n, h)
    R = _sample_side(sides[1], m, h)
    T = _sample_side(sides[2], n, h)[::-1]
    L = _sample_side(sides[3], m, h)[::-1]
    nodes, quads = coons(B, R, T, L)
    if not _quad_ok(nodes, quads).all():
        nodes = _untangle(nodes, quads)
        if not _quad_ok(nodes, quads).all():
            return None
    return nodes, quads


def _untangle(nodes, quads, iters=600):
    """Laplacian smoothing without check (to untangle a folded transfinite interpolation)."""
    nn = nodes.shape[0]
    fixed = _boundary_mask(quads, nn)
    e = _neighbors(quads, nn)
    deg = np.bincount(e.ravel(), minlength=nn).astype(float)
    X = nodes.copy()
    for it in range(iters):
        s = np.zeros_like(X)
        np.add.at(s, e[:, 0], X[e[:, 1]]); np.add.at(s, e[:, 1], X[e[:, 0]])
        X[~fixed] = (s / np.maximum(deg, 1)[:, None])[~fixed]
        if it % 20 == 19 and _quad_ok(X, quads).all():
            break
    return X


def _triangulate(P):
    """Delaunay triangulation of the points P (scipy, or a simple fallback)."""
    try:
        from scipy.spatial import Delaunay
        return Delaunay(P).simplices.astype(np.int64)
    except ImportError:
        try:
            import matplotlib.tri as mtri
        except ImportError:
            raise SketchError("free mesh: SciPy or Matplotlib required (pip install scipy)") from None
        return mtri.Triangulation(P[:, 0], P[:, 1]).triangles.astype(np.int64)


def free_triangles(loops_pts, h, return_loops=False):
    """Delaunay triangulation of a polygonal domain (holes included): given boundary nodes, interior nodes on a
    hexagonal lattice of step h, boundary edges restored by subdivision. return_loops: also return the final
    boundary loops (first nodes, in order).
    """
    loops_pts = [np.asarray(p, float) for p in loops_pts]
    # consecutive boundary points closer than 1e-6 h merged (their edges cannot be recovered)
    cleaned = []
    for p in loops_pts:
        d = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
        q = p[d > 1e-6 * h] if (d > 1e-6 * h).sum() >= 3 else p
        cleaned.append(q)
    loops_pts = cleaned
    allp = np.vstack(loops_pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    dy = h * math.sqrt(3) / 2
    ys = np.arange(lo[1] + 0.5 * dy, hi[1], dy)
    lat = []
    for j, y in enumerate(ys):
        xs = np.arange(lo[0] + (0.25 + 0.5 * (j % 2)) * h, hi[0], h)
        lat.append(np.column_stack([xs, np.full(xs.size, y)]))
    lat = np.vstack(lat) if lat else np.zeros((0, 2))
    if lat.size:
        lat = lat[points_in_polygons(lat, loops_pts)]
        A = np.vstack(loops_pts); B = np.vstack([np.roll(p, -1, axis=0) for p in loops_pts])
        lat = lat[distance_to_segments(lat, A, B) > 0.55 * h]
    rng = np.random.default_rng(1)
    lat = lat + rng.uniform(-1e-4, 1e-4, lat.shape) * h
    for _ in range(20):
        bnd = np.vstack(loops_pts)
        P = np.vstack([bnd, lat])
        tri = _triangulate(P)
        cen = P[tri].mean(axis=1)
        tri = tri[points_in_polygons(cen, loops_pts)]
        ar = _tri_area(P, tri)
        tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
        tri = tri[np.abs(ar) > 1e-14 * h * h]
        # expected boundary edges
        off, want = 0, []
        for p in loops_pts:
            i = np.arange(len(p)) + off
            want.append(np.column_stack([i, np.roll(i, -1)])); off += len(p)
        want = np.sort(np.vstack(want), axis=1)
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        u, cnt = np.unique(e, axis=0, return_counts=True)
        have = u[cnt == 1]
        hs = {tuple(x) for x in have.tolist()}
        ws = {tuple(x) for x in want.tolist()}
        missing = ws - hs
        if not missing:
            break
        miss = missing                                  # subdivision of the missing boundary edges
        new_loops, off = [], 0
        for p in loops_pts:
            out = []
            for k in range(len(p)):
                a, b = off + k, off + (k + 1) % len(p)
                out.append(p[k])
                if (min(a, b), max(a, b)) in miss:
                    out.append(0.5 * (p[k] + p[(k + 1) % len(p)]))
            new_loops.append(np.array(out)); off += len(p)
        if sum(len(p) for p in new_loops) == sum(len(p) for p in loops_pts):
            break
        loops_pts = new_loops
    else:
        raise SketchError("free mesh: boundary recovery failed (boundary touching itself or another loop, or "
                          "edges much shorter than the element size: clean the profile or change the element size)")
    if missing:
        raise SketchError("free mesh: boundaries not recovered (profile too thin for the element size?)")
    used = np.unique(tri)
    nb = sum(len(p) for p in loops_pts)
    if return_loops and (used.size < nb or not np.array_equal(used[:nb], np.arange(nb))):
        raise SketchError("free mesh: boundary node not connected (profile too thin for the element size?)")
    remap = np.full(P.shape[0], -1, np.int64); remap[used] = np.arange(used.size)
    P, tri = P[used], remap[tri]
    P = smooth(P, tri, iters=8)
    if return_loops:
        return P, tri, loops_pts
    return P, tri


def tris_to_quads(P, tri):
    """Each triangle -> 3 quadrangles (midpoints of the edges and centre)."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel().reshape(3, -1).T                    # (nt, 3): edges 01, 12, 20
    nn, ne = P.shape[0], u.shape[0]
    mids = 0.5 * (P[u[:, 0]] + P[u[:, 1]])
    cen = P[tri].mean(axis=1)
    nodes = np.vstack([P, mids, cen])
    m01, m12, m20 = nn + inv[:, 0], nn + inv[:, 1], nn + inv[:, 2]
    c = nn + ne + np.arange(tri.shape[0])
    a, b, d = tri[:, 0], tri[:, 1], tri[:, 2]
    q = np.vstack([np.column_stack([a, m01, c, m20]), np.column_stack([b, m12, c, m01]),
                   np.column_stack([d, m20, c, m12])])
    return nodes, q


def free_region(region, h, quads: bool):
    """Free mesh of a region: triangles, or quadrangles (3 per triangle) when quads."""
    ht = 2.0 * h if quads else h                            # 3 quadrangles per triangle: edges ~ h
    loops = [discretize_loop(region["outer"], ht)] + [discretize_loop(L, ht) for L in region["holes"]]
    P, tri = free_triangles(loops, ht)
    if not quads:
        return P, tri
    nodes, q = tris_to_quads(P, tri)
    return smooth(nodes, q, iters=6), q


def _post_partitioned(P, c, entities):
    """Optional smoothings of a partitioned profile mesh: orthogonal (Winslow), size transitions on either side
    of the partition lines.
    """
    if _SEED_CTX.get("winslow"):
        P = orthogonalize(P, c, entities)
    if _SEED_CTX.get("psmooth"):
        P = smooth_transitions(P, c, entities, band=int(_SEED_CTX["psmooth"]),
                               slide_boundary=not _SEED_CTX.get("points") and not _SEED_CTX.get("psmooth_fixed"))
    return P


def mesh_profile(entities, h, mesh_type="structured", quads=True, hdir=None, seeds=None, skip=None, conform=False):
    """2D mesh of the profile: (nodes (N, 2), cells (M, 4) or (M, 3)) oriented counter-clockwise.
    hdir = (hu, hv): element sizes along the u and v axes of the sketch (mapped mesh); seeds = {entity index:
    number of elements}: seeds imposed on lines / arcs / circles.
    """
    a = analyze(entities)
    old = dict(_SEED_CTX)
    _SEED_CTX["hdir"] = (float(hdir[0]), float(hdir[1])) if hdir is not None else None
    _SEED_CTX["seeds"] = {int(k): int(v) for k, v in (seeds or {}).items() if int(v) >= 1}
    elen = {}
    for i, e in enumerate(entities):
        try:
            elen[i] = Curve.from_entity(e).length()
        except SketchError:
            pass
    _SEED_CTX["elen"] = elen
    try:
        from .partition import has_partitions, partitioned_mesh, bad_faces
        if mesh_type in ("structured", "perturbed") and not has_partitions(entities) and \
                (_SEED_CTX["seeds"] or _SEED_CTX["bias"] or _SEED_CTX.get("points")):
            ctx = dict(_SEED_CTX)
            try:                                       # seeds: 4-sided faces meshed by faces (different
                if bad_faces(entities) == 0:           # seeds on opposite sides: free face)
                    _SEED_CTX.update(old)
                    P, c = partitioned_mesh(entities, h, hdir=hdir, seeds=seeds, skip=skip)
                    return _post_partitioned(P, c, entities), c, a
            except SketchError:
                _SEED_CTX.update(ctx)
        if mesh_type == "medial":                       # medial axis: partitions, then mapped faces
            from .partition import medial_mesh_entities
            _SEED_CTX.update(old)
            ents2, nb = medial_mesh_entities(entities, skip=skip)
            if nb != 0:
                raise SketchError("medial axis mesh: some faces could not be split into 4-sided faces — use the "
                                  "mapped mesh with Smart partition or the free mesh")
            P, c = partitioned_mesh(ents2, h, hdir=hdir, seeds=seeds, skip=skip)
            return _post_partitioned(P, c, ents2), c, a
        if mesh_type == "fibre":                        # grid aligned with the fibres
            from .fibremesh import fibre_mesh
            if conform or skip is not None:
                raise SketchError("fibre-aligned mesh: not available with pockets imprinted in the profile")
            ang = float(_SEED_CTX.get("fibre_angle") or 0.0)
            _SEED_CTX.update(old)
            P, c = fibre_mesh(entities, h, ang)
            return P, c, a
        if mesh_type in ("structured", "perturbed") and has_partitions(entities):   # partition faces
            _SEED_CTX.update(old)
            P, c = partitioned_mesh(entities, h, hdir=hdir, seeds=seeds, skip=skip)
            return _post_partitioned(P, c, entities), c, a
        if mesh_type == "free" and conform:            # pocket outlines: conforming free mesh
            from .partition import partitioned_free_mesh
            _SEED_CTX.update(old)
            P, c = partitioned_free_mesh(entities, h, quads, seeds=seeds, skip=skip)
            return P, c, a
        nodes, cells, off = [], [], 0
        for reg in a["regions"]:
            if mesh_type in ("structured", "perturbed"):
                P, c = structured_region(reg, h)
            else:
                P, c = free_region(reg, h, quads)
            nodes.append(P); cells.append(c + off); off += len(P)
    finally:
        _SEED_CTX.update(old)
    nodes, cells = np.vstack(nodes), np.vstack(cells)
    if mesh_type in ("structured", "perturbed") and cells.shape[1] == 4 and _SEED_CTX.get("winslow"):
        nodes = orthogonalize(nodes, cells, entities)
    if mesh_type in ("structured", "perturbed") and cells.shape[1] == 4:   # check: boundary of the mesh on the profile
        bnd = np.nonzero(_boundary_mask(cells, len(nodes)))[0]
        polys = [discretize_loop(L, a["size"] / 2000.0) for L in a["loops"]]
        A_ = np.vstack(polys); B_ = np.vstack([np.roll(p_, -1, axis=0) for p_ in polys])
        d = distance_to_segments(nodes[bnd], A_, B_) if bnd.size else np.zeros(0)
        bad = d.size and d.max() > 2e-3 * a["size"]
        if not bad and bnd.size:                  # boundary edges on an arc: not more than 2 x 30 degrees per segment
            k_ = cells.shape[1]
            e_ = np.sort(np.concatenate([cells[:, [i, (i + 1) % k_]] for i in range(k_)]), axis=1)
            u_, cnt_ = np.unique(e_, axis=0, return_counts=True)
            be = u_[cnt_ == 1]
            for L in a["loops"]:
                for c in L:
                    if c.kind == "line":
                        continue
                    on = np.abs(np.linalg.norm(nodes - c.c, axis=1) - c.r) <= 1e-6 * a["size"]
                    m_ = on[be[:, 0]] & on[be[:, 1]]
                    if m_.any():
                        v0, v1 = nodes[be[m_, 0]] - c.c, nodes[be[m_, 1]] - c.c
                        ang = np.arctan2(np.abs(v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]), np.einsum("ij,ij->i", v0, v1))
                        if ang.max() > 2.0 * ARC_MAX_ANGLE + 1e-9:
                            bad = True
                            d = np.array([0.0])
                            bnd = be[m_][int(np.argmax(ang))][:1]
        if bad:
            raise SketchError("structured mesh: the mapped mesh does not follow the profile (hole too close to an "
                              "edge?) — use Smart partition or the free mesh", [nodes[bnd[int(np.argmax(d))]]])
    return nodes, cells, a


def _boundary_loop(cells, nodes):
    """Boundary loop (ordered indices, counter-clockwise) of a 2D mesh without holes."""
    k = cells.shape[1]
    e = np.vstack([cells[:, [i, (i + 1) % k]] for i in range(k)])
    srt = np.sort(e, axis=1)
    u, inv, cnt = np.unique(srt, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]                      # boundary edges, oriented as their cells
    nxt = {int(a): int(c) for a, c in b}
    if len(nxt) != len(b):
        raise SketchError("radial mesh: the inner mesh boundary is not a single loop")
    start = int(b[0, 0])
    loop, cur = [start], nxt[start]
    while cur != start:
        loop.append(cur)
        cur = nxt.get(cur)
        if cur is None or len(loop) > len(b):
            raise SketchError("radial mesh: the inner mesh boundary is not a single loop")
    if len(loop) != len(b):
        raise SketchError("radial mesh: the inner shape must be a single region without holes")
    loop = np.array(loop)
    if _signed_area(nodes[loop]) < 0:
        loop = loop[::-1]
    return loop


def _scaled_entities(entities, C, a):
    """Sketch transformed by the scaling of centre C and ratio a."""
    out = []
    f = lambda p: (C + a * (np.asarray(p, float) - C)).tolist()  # noqa: E731
    for e in entities:
        if e.get("construction"):
            continue
        g = dict(e)
        for k in ("p1", "p2", "pm", "c"):
            if k in g:
                g[k] = f(g[k])
        if "r" in g:
            g["r"] = float(g["r"]) * a
        out.append(g)
    return out


def _ray_radius(loop_pts, C, th):
    """Distance from the centre C to the closed polygonal outline loop_pts in the directions th (largest
    intersection; None if a ray cuts the outline several times: non-star-shaped shape).
    """
    A = loop_pts - C
    B = np.roll(A, -1, axis=0)
    d = np.column_stack([np.cos(th), np.sin(th)])            # (M, 2)
    E = B - A                                                # (N, 2)
    den = d[:, None, 0] * E[None, :, 1] - d[:, None, 1] * E[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (A[None, :, 0] * E[None, :, 1] - A[None, :, 1] * E[None, :, 0]) / den     # distance along the ray
        u = (A[None, :, 0] * d[:, None, 1] - A[None, :, 1] * d[:, None, 0]) / den     # position on the edge
    hit = (np.abs(den) > 1e-300) & (t > 0) & (u >= -1e-12) & (u <= 1 + 1e-12)
    tt = np.where(hit, t, np.nan)
    r = np.nanmax(tt, axis=1)
    rmin = np.nanmin(tt, axis=1)
    star = bool(np.all(np.isfinite(r)) and np.all(rmin >= r * (1 - 1e-6)))
    return r, star


def round_shape(P, cells, loop, C, rounding):
    """Rounding of the inner shape: the radius r(theta) of the outline seen from the centre is filtered (Fourier
    low-pass; rounding = 0: unchanged shape, 1: circle of mean radius), the interior nodes follow by radial scaling
    then smoothing.
    """
    if rounding <= 0:
        return P
    M = 2048
    th = np.linspace(-math.pi, math.pi, M, endpoint=False)
    r0, star = _ray_radius(P[loop], C, th)
    if not star:
        raise SketchError("radial mesh: rounding needs an inner shape that is star-shaped about its centre")
    if rounding >= 1:
        r1 = np.full(M, r0.mean())
    else:
        sig = 0.35 * math.tan(0.5 * math.pi * rounding)        # angular width of the filter (rad)
        k = np.fft.fftfreq(M, 1.0 / M)
        r1 = np.real(np.fft.ifft(np.fft.fft(r0) * np.exp(-0.5 * (k * sig) ** 2)))
    ratio = r1 / r0
    V = P - C
    a = np.arctan2(V[:, 1], V[:, 0])
    f = np.interp(a, np.r_[th, th[0] + 2 * math.pi], np.r_[ratio, ratio[0]])
    # nodes of the outline: exact target radius (smooth r1, interpolated without the error of the angular r0)
    r1b = np.interp(a[loop], np.r_[th, th[0] + 2 * math.pi], np.r_[r1, r1[0]])
    f[loop] = r1b / np.maximum(np.linalg.norm(V[loop], axis=1), 1e-300)
    out = C + V * f[:, None]
    fixed = np.zeros(len(P), bool); fixed[loop] = True
    if not _quad_ok(out, cells).all():
        X = out.copy()                                        # untangling (fixed boundary)
        nn = len(P)
        e = _neighbors(cells, nn)
        deg = np.bincount(e.ravel(), minlength=nn).astype(float)
        for it in range(400):
            sm = np.zeros_like(X)
            np.add.at(sm, e[:, 0], X[e[:, 1]]); np.add.at(sm, e[:, 1], X[e[:, 0]])
            X[~fixed] = (sm / np.maximum(deg, 1)[:, None])[~fixed]
            if it % 10 == 9 and _quad_ok(X, cells).all():
                break
        out = X
    return smooth(out, cells, iters=15, fixed=fixed)


def radial_profile(entities, h, factor=0.5, bias=1.0, outline="inner", rounding=0.0):
    """"Radial" mesh of the profile (one region without holes): scaled shape of ratio factor at the centre,
    meshed normally, and ring of lines orthogonal to the outline up to the boundary. outline: "inner" = inner
    shape meshed at size h (outer boundary at h / factor along the outline), "outer" = outer boundary at size h
    (inner shape at h x factor).
    """
    a = analyze(entities)
    if len(a["regions"]) != 1 or a["regions"][0]["holes"]:
        raise SketchError("radial mesh: a single closed profile without holes is required")
    if not 0.0 < factor < 1.0:
        raise SketchError("radial mesh: scale factor expected in ]0, 1[")
    if bias <= 0:
        raise SketchError("radial mesh: layer size ratio must be > 0")
    outer = discretize_loop(a["regions"][0]["outer"], a["size"] / 400.0)
    A = _signed_area(outer)
    x, y = outer[:, 0], outer[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    C = np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6.0 * A)     # centroid
    if not points_in_polygons(C[None, :], [outer])[0]:
        raise SketchError("radial mesh: the centre of area lies outside the profile (non star-shaped "
                          "profile)", [C])
    inner_ents = _scaled_entities(entities, C, factor)
    ia = analyze(inner_ents)
    hi = h * factor if outline == "outer" else h
    try:                                               # inner shape: normal mesh
        P, q = structured_region(ia["regions"][0], hi)
    except SketchError:
        P, q = free_region(ia["regions"][0], hi, True)
    neg = _tri_area(P, q[:, :3]) + _tri_area(P, q[:, [0, 2, 3]]) < 0
    q = q.copy(); q[neg] = q[neg][:, ::-1]            # cells counter-clockwise
    loop = _boundary_loop(q, P)
    Q0 = P[loop].copy()                                # scaled outline (counter-clockwise)
    Pout = C + (Q0 - C) / factor                       # corresponding points on the boundary of the profile
    if not 0.0 <= rounding <= 1.0:
        raise SketchError("radial mesh: rounding expected in [0, 1]")
    P = round_shape(P, q, loop, C, rounding)           # sharp corners of the inner shape rounded
    Q = P[loop]

    def normals(X):                                    # outward normals (neighbouring edges)
        """Outward unit normals of a closed polyline (from the neighbouring edges)."""
        t = np.roll(X, -1, axis=0) - np.roll(X, 1, axis=0)
        nv = np.column_stack([t[:, 1], -t[:, 0]])
        return nv / np.maximum(np.linalg.norm(nv, axis=1), 1e-300)[:, None]
    n0 = normals(Q)                                    # start: normal to the (rounded) shape
    n1 = normals(Q0)                                   # end: normal to the boundary (scaling)
    gap = np.linalg.norm(Pout - P[loop], axis=1)
    nl = _nd(float(gap.mean()), h)
    if abs(bias - 1.0) < 1e-9:
        sfrac = np.linspace(0.0, 1.0, nl + 1)
    else:                                              # sizes in geometric progression
        r = bias ** (1.0 / max(nl - 1, 1))
        w = r ** np.arange(nl)
        sfrac = np.concatenate([[0.0], np.cumsum(w) / w.sum()])
    N = len(Q)
    best = None
    D = Pout - Q
    m = n0 + n1
    m /= np.maximum(np.linalg.norm(m, axis=1), 1e-300)[:, None]
    Lr = np.einsum("ij,ij->i", D, m)                   # length of the normal end segments
    s_ = sfrac[:, None, None]
    A0 = Q[None] + s_ * (Lr[:, None] * n0)[None]       # line normal to the shape, from Q
    A1 = Pout[None] - (1 - s_) * (Lr[:, None] * n1)[None]   # line normal to the boundary, up to P
    # line: transition from one straight line to the other by a function with zero derivative at the ends ->
    # orthogonal start and end (shape and boundary); normal distance linear in s (grading of the layers)
    blends = [10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5, 3 * s_ ** 2 - 2 * s_ ** 3, s_]
    for bl in blends:
        R = (1 - bl) * A0 + bl * A1                    # (nl+1, N, 2)
        if bl is blends[-1]:
            R = (1 - s_) * Q[None] + s_ * Pout[None]   # fallback: straight segments
        R[0], R[-1] = Q, Pout
        ids = np.arange((nl + 1) * N).reshape(nl + 1, N) + len(P)
        ids[0] = loop                                  # first layer = outline of the inner mesh
        i, j = np.meshgrid(np.arange(nl), np.arange(N), indexing="ij")
        j1 = (j + 1) % N
        ring = np.column_stack([ids[i, j].ravel(), ids[i + 1, j].ravel(), ids[i + 1, j1].ravel(), ids[i, j1].ravel()])
        nodes = np.vstack([P, R.reshape(-1, 2)])
        if _tri_area(nodes, ring[:, :3]).sum() < 0:
            ring = ring[:, ::-1]
        if _quad_ok(nodes, ring).all():
            best = (nodes, ring)
            break
    if best is None:
        raise SketchError("radial mesh: inverted elements in the outer ring (profile too far from "
                          "star-shaped about its centre, or corners too sharp) — try another scale factor")
    nodes, ring = best
    cells = np.vstack([q, ring])
    if nl >= 4 and rounding > 0:                       # middle layers smoothed (end rows fixed)
        fixed = np.ones(len(nodes), bool)
        mid = ids[2:nl - 1].ravel()
        fixed[mid] = False
        nodes = smooth(nodes, cells, iters=30, fixed=fixed, relax=0.5)
    nodes, cells = _compact(nodes, cells)
    return nodes, cells, a, {"centre": C, "layers": nl, "outline": N}


# --------------------------------------------------------------------------
# 3D sweep
# --------------------------------------------------------------------------
def to_3d(uv, plane):
    """3D points of sketch coordinates uv in the plane."""
    iu, iv, _ = PLANES[plane]
    X = np.zeros((uv.shape[0], 3))
    X[:, iu], X[:, iv] = uv[:, 0], uv[:, 1]
    return X


def hex_volumes(nodes, conn):
    """Signed volumes of the hexahedra (faces triangulated around their centre)."""
    from . import meshkern
    return meshkern.hex_volumes_tri(nodes, conn)


def tet_volumes(nodes, conn):
    """Signed volumes of the tetrahedra."""
    from . import meshkern
    return meshkern.tet_volumes(nodes, conn)


def _layers(nodes2d, plane, feature, n, tol, fracs=None):
    """3D nodes of the n + 1 layers and index table (n + 1, N2) after merging (axis, 360 degrees).
    fracs: positions of the layers along the sweep (n + 1 values from 0 to 1; default: regular).
    """
    fr = np.linspace(0.0, 1.0, n + 1) if fracs is None else np.asarray(fracs, float)
    N2 = nodes2d.shape[0]
    base = to_3d(nodes2d, plane)
    idx = np.arange((n + 1) * N2).reshape(n + 1, N2)
    if feature.get("type", "extrude") == "extrude":
        w = PLANES[plane][2]
        depth = float(feature["depth"])
        layers = [base.copy() for _ in range(n + 1)]
        for k in range(n + 1):
            layers[k][:, w] += depth * fr[k]
        return np.vstack(layers), idx
    ax = feature["axis"]
    p1 = to_3d(np.array([ax["p1"]], float), plane)[0]
    p2 = to_3d(np.array([ax["p2"]], float), plane)[0]
    a = p2 - p1
    if np.linalg.norm(a) <= 0:
        raise SketchError("zero-length revolution axis")
    a /= np.linalg.norm(a)
    ang = math.radians(float(feature.get("angle", 360.0)))
    rel = base - p1
    along = rel @ a
    radial = rel - along[:, None] * a
    rad = np.linalg.norm(radial, axis=1)
    # the profile must not cross the axis: sign of the signed distance in the plane
    nrm = np.zeros(3); nrm[PLANES[plane][2]] = 1.0
    sgn = np.cross(a, rel) @ nrm
    if sgn.max() > tol and sgn.min() < -tol:
        raise SketchError("the profile crosses the revolution axis")
    layers = []
    for k in range(n + 1):
        t = ang * fr[k]
        ct, st = math.cos(t), math.sin(t)
        rot = radial * ct + np.cross(a, radial) * st
        layers.append(p1 + along[:, None] * a + rot)
    nodes = np.vstack(layers)
    on_axis = rad <= tol
    full = abs(ang - 2 * math.pi) < 1e-9
    if full:
        idx[n] = idx[0]
    idx[:, on_axis] = idx[0, on_axis][None, :]
    return nodes, idx


def _compact(nodes, conn):
    """Keep only the used nodes: (nodes, renumbered connectivity)."""
    used = np.unique(conn)
    remap = np.full(nodes.shape[0], -1, np.int64); remap[used] = np.arange(used.size)
    return nodes[used], remap[conn]


def sweep(nodes2d, cells, plane, feature, n, element="C3D8R", fracs=None, drop=None):
    """Sweep of the 2D mesh (extrusion or revolution) in n layers -> (nodes, connectivity).
    drop (n, cells): removed elements (pockets).
    """
    size = float(np.linalg.norm(np.ptp(nodes2d, axis=0))) or 1.0
    tol = 1e-9 * size
    nodes, idx = _layers(nodes2d, plane, feature, n, tol, fracs)
    keep = (lambda k: slice(None)) if drop is None else (lambda k: ~drop[k])   # noqa: E731
    if drop is not None and drop.all():
        raise SketchError("the pockets remove the whole part")
    if cells.shape[1] == 4:
        conn = np.vstack([np.hstack([idx[k][cells[keep(k)]], idx[k + 1][cells[keep(k)]]]) for k in range(n)])
        v = hex_volumes(nodes, conn)
        conn[v < 0] = conn[v < 0][:, [4, 5, 6, 7, 0, 1, 2, 3]]
        nodes, conn = _compact(nodes, conn)
        if element == "C3D4":
            from .meshgen import hex_to_tet24
            nodes, conn = hex_to_tet24(nodes, conn)
            v = tet_volumes(nodes, conn)
            conn = conn[np.abs(v) > 1e-9 * np.abs(v).max()]
            nodes, conn = _compact(nodes, conn)
        return nodes, conn
    # prisms -> 3 tetrahedra (diagonals chosen from the node order: conforming mesh)
    t = np.sort(cells, axis=1)
    tets = []
    for k in range(n):
        lo_, hi_ = idx[k], idx[k + 1]
        tk = t[keep(k)]
        a, b, c = tk[:, 0], tk[:, 1], tk[:, 2]
        tets += [np.column_stack([lo_[a], lo_[b], lo_[c], hi_[c]]),
                 np.column_stack([lo_[a], lo_[b], hi_[b], hi_[c]]),
                 np.column_stack([lo_[a], hi_[a], hi_[b], hi_[c]])]
    conn = np.vstack(tets)
    v = tet_volumes(nodes, conn)
    keep = np.abs(v) > 1e-9 * np.abs(v).max()
    conn, v = conn[keep], v[keep]
    conn[v < 0] = conn[v < 0][:, [0, 2, 1, 3]]
    return _compact(nodes, conn)


def path_cuts(src) -> list:
    """Positions of the cuts of the sweep (fractions in ]0, 1[, sorted): "path_cuts" of the source."""
    return sorted({float(t) for t in (src.get("path_cuts") or []) if 0.0 < float(t) < 1.0})


def path_fractions(src, n_path):
    """Positions (0 ... 1) of the layers of the partitioned sweep, or None without cut. Section k: path_seeds[k]
    layers, otherwise n_path x relative length (at least 1).
    """
    if src.get("path_fracs"):                            # imposed positions of the layers (conforming join)
        f = np.unique(np.clip(np.asarray(src["path_fracs"], float), 0.0, 1.0))
        if len(f) >= 2 and f[0] == 0.0 and f[-1] == 1.0:
            return f
    cuts = path_cuts(src)
    pb = src.get("path_bias") or None
    bf = (lambda m: bias_fractions(m, float(pb.get("ratio", 1.0)), pb.get("mode", "single"), bool(pb.get("flip")))) \
        if pb else (lambda m: np.linspace(0.0, 1.0, m + 1))                              # noqa: E731
    if not cuts:
        return bf(n_path) if pb else None
    b = [0.0] + cuts + [1.0]
    seeds = {int(k): int(v) for k, v in (src.get("path_seeds") or {}).items()}
    fr = [0.0]
    for k in range(len(b) - 1):
        m = seeds.get(k) or max(1, int(round(n_path * (b[k + 1] - b[k]))))
        fr += list(b[k] + (b[k + 1] - b[k]) * bf(m)[1:])
    return np.array(fr)


def path_length(feature, nodes2d):
    """Length of the sweep (thickness or longest arc travelled)."""
    if feature.get("type", "extrude") == "extrude":
        return abs(float(feature["depth"]))
    feature.get("plane", "XY")
    ax = feature["axis"]
    p1, p2 = np.asarray(ax["p1"], float), np.asarray(ax["p2"], float)
    a = (p2 - p1) / max(np.linalg.norm(p2 - p1), 1e-300)
    rel = nodes2d - p1
    r = np.abs(rel[:, 0] * a[1] - rel[:, 1] * a[0]).max()
    return math.radians(float(feature.get("angle", 360.0))) * r


def check_feature(feature):
    """Check a feature (extrusion direction and depth, revolution plane / axis / angle, path); SketchError."""
    if feature.get("type") == "planar":          # 2D models: the profile itself (plane XY), no sweep
        return
    if feature.get("type", "extrude") == "extrude":
        if feature.get("direction", "z") not in EXTRUDE_PLANE:
            raise SketchError("extrusion direction expected: x, y or z")
        if float(feature.get("depth", 0.0)) == 0.0:
            raise SketchError("zero extrusion depth")
    elif feature["type"] == "revolve":
        if feature.get("plane", "XY") not in PLANES:
            raise SketchError("sketch plane expected: XY, YZ or XZ")
        ang = float(feature.get("angle", 360.0))
        if not 0.0 < ang <= 360.0:
            raise SketchError("revolution angle expected in ]0, 360]°")
        ax = feature.get("axis") or {}
        if np.linalg.norm(np.subtract(ax.get("p2", [0, 0]), ax.get("p1", [0, 0]))) <= 0:
            raise SketchError("revolution axis not defined")
    elif feature["type"] == "path":
        p = feature.get("path") or {}
        if p.get("kind", "sketch") == "helix":
            if float(p.get("radius", 0)) <= 0 or float(p.get("turns", 0)) <= 0:
                raise SketchError("helix: radius and number of turns must be > 0")
        elif not p.get("entities"):
            raise SketchError("sweep path not drawn")
    else:
        raise SketchError(f"unknown shape: {feature.get('type')}")


def sizes(src, a):
    """(in-plane size h, number of layers) according to the division mode."""
    h, n_path, _, _ = sizes3(src, a)
    return h, n_path


def sizes3(src, a):
    """(h, layers, (hu, hv) or None, layer size hw or None) according to the division mode: "count" (elements
    over the largest dimension + layers), "count3" (elements along u, v + layers), "size" (element size), "size3"
    (sizes along u, v and along the sweep). Sweep seed (path_seed): imposed number of layers.
    """
    mode = src.get("sizing", "count")
    hdir, hw, n_path = None, None, None
    if mode == "size":
        h = float(src.get("element_size", 0.0))
        if h <= 0:
            raise SketchError("zero or negative element size")
    elif mode == "size3":
        hu, hv, hw = (float(src.get(k, 0.0)) for k in ("h_u", "h_v", "h_w"))
        if min(hu, hv, hw) <= 0:
            raise SketchError("zero or negative element size")
        hdir, h = (hu, hv), math.sqrt(hu * hv)
    elif mode == "count3":
        nu, nv = int(src.get("n_u", 10)), int(src.get("n_v", 10))
        if min(nu, nv) < 1:
            raise SketchError("number of elements in the plane < 1")
        lo, hi = sketch_bounds(src["sketch"]["entities"])
        ext = np.maximum(hi - lo, 1e-300)
        hdir = (float(ext[0]) / nu, float(ext[1]) / nv)
        h = math.sqrt(hdir[0] * hdir[1])
        n_path = int(src.get("n_path", 10))
    else:
        n_plan = int(src.get("n_plan", 10))
        if n_plan < 1:
            raise SketchError("number of elements in the plane < 1")
        h = a["lmax"] / n_plan
        n_path = int(src.get("n_path", 10))
    if src.get("path_seed"):
        n_path = max(1, int(src["path_seed"]))
    return h, n_path, hdir, hw


import threading as _threading

_BUILD_LOCK = _threading.RLock()        # global seed context (_SEED_CTX): one mesh at a time


def build(src: dict):
    """Mesh of a "sketch" source -> (nodes (N, 3), [(type, connectivity)], warnings).
    mesh_auto (part whose mesh was not set up): mapped mesh impossible -> free mesh.
    """
    with _BUILD_LOCK:
        return _build_auto(src)


def _build_auto(src: dict):
    """build with the mesh_auto fallback (mapped mesh impossible -> free or Gmsh mesh)."""
    if src.get("mesh_auto") and src.get("mesh_type", "structured") in ("structured", "perturbed"):
        s = {k: v for k, v in src.items() if k != "mesh_auto"}
        from .features import needs_occ
        if needs_occ(s):
            n, b, w = _build({**s, "mesh_type": "free3d"})
            return n, b, w + ["pocket not parallel to the sweep: free 3D mesh (Gmsh) used"]
        try:
            return _build(s)
        except SketchError as exc:
            n, b, w = _build({**s, "mesh_type": "free"})
            return n, b, w + [f"mapped mesh impossible ({exc}) — free mesh used: set the mesh of the part in the "
                              "Mesh tab (Edit mesh…: free mesh, partitions, Smart partition)"]
    return _build(src)


def _build(src: dict):
    """Mesh of a "sketch" source (see build); progressions of the seeds (edge_bias) active during the meshing."""
    old = (_SEED_CTX["bias"], _SEED_CTX["ents"], _SEED_CTX.get("winslow"), _SEED_CTX.get("points"))
    set_bias(src["sketch"]["entities"], src.get("edge_bias"))
    set_points(src["sketch"]["entities"], src.get("edge_points"))
    _SEED_CTX["winslow"] = int(src.get("smooth_iters", 200)) if src.get("smoothing") == "winslow" else None
    _SEED_CTX["fibre_angle"] = float(src.get("fibre_angle", 0.0))
    old_ps = _SEED_CTX.get("psmooth")
    _SEED_CTX["psmooth"] = int(src.get("transition_rows", 5)) if src.get("partition_smoothing") else None
    old_pf = _SEED_CTX.get("psmooth_fixed")
    _SEED_CTX["psmooth_fixed"] = bool(src.get("transition_fixed_boundary"))
    try:
        return _build0(src)
    finally:
        _SEED_CTX["bias"], _SEED_CTX["ents"], _SEED_CTX["winslow"], _SEED_CTX["points"] = old
        _SEED_CTX["psmooth"], _SEED_CTX["psmooth_fixed"] = old_ps, old_pf


def _build0(src: dict):
    """Mesh of a "sketch" source (seed context already set): profile mesh, sweep, pockets, element type."""
    entities = src["sketch"]["entities"]
    feature = src["feature"]
    check_feature(feature)
    elem = src.get("element", "C3D8R")
    if elem == "hybrid":                                  # hexahedra, then the bad ones replaced by C3D4
        nodes, blocks, warns = _build({**src, "element": "C3D8R"})
        from .meshgen import hybrid_blocks
        nodes, blocks, msg = hybrid_blocks(nodes, blocks[0][1], float(src.get("hybrid_threshold", 0.2)))
        return nodes, blocks, WarnList([w for w in warns if not w.startswith("revolution")] + [msg],
                                       getattr(warns, "nsets", None))
    mtype = src.get("mesh_type", "structured")
    planar = feature.get("type") == "planar"
    if planar:
        if mtype not in ("structured", "perturbed", "free", "medial", "radial", "fibre"):
            raise SketchError(f"mesh type '{mtype}' not available for a 2D part")
        if src.get("cuts") and any(not c.get("suppressed") for c in src["cuts"]):
            raise SketchError("pockets are not available on a 2D part (draw the holes in the sketch)")
        if elem not in TWO_D_ELEMENTS:
            elem = "CPE4R"
    a = analyze(entities)
    h, n_path, hdir, hw = sizes3(src, a)
    seeds = src.get("edge_seeds") or {}
    plane = feature_plane(feature)
    if mtype == "voxel":                                  # Cartesian grid (pockets included)
        from .voxel import voxel_mesh
        Xs, Ts, _ = display_surface(src)
        e_ = elem if elem in ("C3D8R", "C3D4") else "C3D8R"
        nodes, conn, msg = voxel_mesh(Xs, Ts, hw if hw else h, trim=bool(src.get("voxel_trim", True)), element=e_)
        return nodes, [(e_, conn)], [msg]
    if feature.get("type") == "path" and any(not c.get("suppressed") for c in src.get("cuts") or []):
        raise SketchError("pockets are not available on a part swept along a path")
    prep = None
    if src.get("cuts"):
        from . import features as ft
        if ft.active_cuts(src):
            prep = ft.prepare(src)
            if mtype == "free3d":
                return ft.occ_mesh(src, h, elem) + (prep["warnings"],)
            if prep["general"]:
                r = ft.resweep(src)
                if r is not None:                     # pocket on a side face: sweep along another axis
                    if isinstance(r, ft.SplitSweep):
                        n_, b_, w_, ns_ = ft.split_build(src, r)
                        return n_, b_, WarnList(w_, ns_)
                    return ft.resweep_build(src, r)
                raise SketchError(f"pocket '{prep['general'][0].get('name', '?')}' is not parallel to the extrusion "
                                  "(or not coaxial with the revolution): swept mesh impossible — use the "
                                  "'Free 3D (Gmsh)' mesh")
            if mtype == "radial":
                raise SketchError("radial mesh not available for a part with pockets")
            entities = prep["entities"]
    if feature.get("type") == "path" and mtype in ("free3d", "radial", "random"):
        raise SketchError(f"mesh type '{mtype}' not available for a part swept along a path")
    if mtype == "free3d":
        return _gmsh_build(a, feature, plane, h, elem) + ([],)
    if mtype == "random":                                 # mapped (or free) background mesh, then remeshed
        from .randmesh import random_mesh_domain
        bg = None
        for bt in ("free", "structured"):              # free: exact boundary of the profile
            try:
                bg = build({**src, "mesh_type": bt, "element": "C3D8R"})
                break
            except SketchError:
                continue
        if bg is None:
            raise SketchError("random mesh: the profile cannot be meshed")
        nodes, conn, msg = random_mesh_domain(bg[0], bg[1], h, int(src.get("seed", 0)), elem)
        return nodes, [(elem, conn)], [msg]
    if mtype not in MESH_TYPES:
        raise SketchError(f"unknown mesh type: {mtype}")
    quads = elem == "C3D8R" or mtype in ("structured", "perturbed", "radial", "medial", "fibre") or \
        (planar and elem in TWO_D_ELEMENTS and not elem.endswith("3"))
    if planar and elem.endswith("3"):
        quads = False
    warnings = []
    if mtype == "radial":
        nodes2d, cells, _, info = radial_profile(entities, h, float(src.get("radial_factor", 0.5)),
                                                 float(src.get("radial_bias", 1.0)),
                                                 src.get("radial_outline", "inner"),
                                                 float(src.get("radial_rounding", 0.0)))
        warnings.append(f"radial mesh: centre ({info['centre'][0]:.4g}, {info['centre'][1]:.4g}), "
                        f"{info['outline']} elements around, {info['layers']} layers in the outer ring")
    elif prep is not None:
        nodes2d, cells, _ = mesh_profile(entities, h, mtype, quads, hdir=hdir, seeds=seeds, skip=prep["skip"],
                                         conform=prep["conform"])
        warnings += prep["warnings"]
    else:
        nodes2d, cells, _ = mesh_profile(entities, h, mtype, quads, hdir=hdir, seeds=seeds)
    from . import progress
    progress.report(0.5)
    if src.get("refine"):                                 # local refinement (conforming transitions)
        from .meshrefine import refine
        n0 = len(cells)
        nodes2d, cells = refine(nodes2d, cells, src["refine"], entities)
        warnings.append(f"local refinement: {n0} -> {len(cells)} elements in the profile")
    if planar:                                           # 2D model: the profile mesh itself (z = 0)
        return _planar_blocks(nodes2d, cells, elem, mtype, src, warnings)
    if feature.get("type") == "path":                    # sweep along a path (Bishop frames)
        from . import pathsweep
        n_ = pathsweep.n_layers_for(feature, hw if hw else h, src.get("path_seed"))
        e_ = elem if elem in ("C3D8R", "C3D4") else "C3D8R"
        nodes, conn = pathsweep.sweep_path(nodes2d, cells, feature, n_, e_)
        return nodes, [(e_, conn)], warnings
    if feature.get("type") == "revolve" and elem == "C3D8R":
        ax = feature["axis"]
        p1, p2 = np.asarray(ax["p1"], float), np.asarray(ax["p2"], float)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        dist = np.abs((nodes2d[:, 0] - p1[0]) * d[1] - (nodes2d[:, 1] - p1[1]) * d[0])
        if dist.min() <= 1e-9 * a["size"]:
            warnings.append("revolution about an axis touching the profile: degenerate elements (prisms) on "
                            "the axis — for a solid cylinder, extruding a disc (O-grid) is better")
    if n_path is None:
        n_path = _nd(path_length(feature, nodes2d), hw if hw else h)
    if feature.get("type") == "revolve":
        n_path = max(n_path, math.ceil(float(feature.get("angle", 360.0)) / 30.0 - 1e-9))
    drop = None
    if prep is not None and prep["imprints"]:           # partial pockets: cuts of the sweep, elements removed
        from .features import sweep_breaks, removed
        src = {**src, "path_cuts": sorted(set(path_cuts(src)) | set(sweep_breaks(prep)))}
    fracs = path_fractions(src, n_path)
    if fracs is not None:
        n_path = len(fracs) - 1
    if prep is not None and prep["imprints"]:
        fr_ = np.linspace(0.0, 1.0, n_path + 1) if fracs is None else fracs
        drop = removed(prep, nodes2d[cells].mean(axis=1), 0.5 * (fr_[:-1] + fr_[1:]))
    if mtype == "perturbed" and elem == "C3D4":
        nodes, conn = sweep(nodes2d, cells, plane, feature, n_path, "C3D8R", fracs, drop)
        from .meshgen import perturb_hex, hex_to_tet24
        nodes = perturb_hex(nodes, conn, float(src.get("perturbation", 0.3)), int(src.get("seed", 0)))
        nodes, conn = hex_to_tet24(nodes, conn)
        v = tet_volumes(nodes, conn)
        conn = conn[np.abs(v) > 1e-9 * np.abs(v).max()]
        nodes, conn = _compact(nodes, conn)
        return nodes, [("C3D4", conn)], warnings
    progress.report(0.6)
    nodes, conn = sweep(nodes2d, cells, plane, feature, n_path, elem, fracs, drop)
    progress.report(0.95)
    if mtype == "perturbed":
        from .meshgen import perturb_hex
        nodes = perturb_hex(nodes, conn, float(src.get("perturbation", 0.3)), int(src.get("seed", 0)))
    return nodes, [(elem, conn)], warnings


TWO_D_ELEMENTS = ("CPE3", "CPE4", "CPE4R", "CPS3", "CPS4", "CPS4R", "CAX3", "CAX4", "CAX4R")


def _planar_blocks(nodes2d, cells, elem, mtype, src, warnings):
    """Blocks of a 2D part (profile mesh, nodes (N, 3) with z = 0): quadrilaterals as elem (4-node types), triangles
    as the 3-node type of the same family; triangles requested: quadrilaterals split into two triangles."""
    cells = np.asarray(cells, np.int64)
    nodes = np.column_stack([np.asarray(nodes2d, float), np.zeros(len(nodes2d))])
    if mtype == "perturbed":
        P = nodes[:, :2].copy()
        rng = np.random.default_rng(int(src.get("seed", 0)))
        bnd = _boundary_mask(cells, len(P))
        hloc = np.full(len(P), np.inf)
        for k in range(cells.shape[1]):
            d = np.linalg.norm(P[cells[:, k]] - P[cells[:, (k + 1) % cells.shape[1]]], axis=1)
            np.minimum.at(hloc, cells[:, k], d)
        amp = float(src.get("perturbation", 0.3)) * 0.5 * np.where(np.isfinite(hloc), hloc, 0.0)
        dP = rng.uniform(-1.0, 1.0, P.shape) * amp[:, None]
        dP[bnd] = 0.0
        nodes[:, :2] = P + dP
    fam = elem[:3]
    if elem.endswith("3"):
        if cells.shape[1] == 4:
            cells = np.vstack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
        return nodes, [(elem, cells)], warnings
    if cells.shape[1] == 3:
        warnings.append(f"2D part: triangles only for this mesh — {fam}3 elements used")
        return nodes, [(fam + "3", cells)], warnings
    return nodes, [(elem, cells)], warnings


def _gmsh_build(a, feature, plane, h, elem):
    """OpenCASCADE volume (planar surface of the profile extruded / revolved) meshed freely by Gmsh."""
    from .cad import _gmsh, _generate, _compact as cad_compact
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cobra_sketch")
        occ = gmsh.model.occ
        pts = {}

        def point(p):
            """OCC point of a sketch point (shared within a tolerance)."""
            key = (round(float(p[0]) / (1e-9 * a["size"])), round(float(p[1]) / (1e-9 * a["size"])))
            if key not in pts:
                X = to_3d(np.array([p], float), plane)[0]
                pts[key] = occ.addPoint(float(X[0]), float(X[1]), float(X[2]))
            return pts[key]

        def curve_loop(loop):
            """OCC curve loop of a sketch loop (arcs split below 180 degrees)."""
            tags = []
            for c in loop:
                if c.kind == "line":
                    tags.append(occ.addLine(point(c.start), point(c.end)))
                    continue
                npc = max(1, math.ceil(abs(c.sweep) / (math.pi * 2 / 3)))      # arcs < 180 degrees for OCC
                cen = point(c.c)
                for k in range(npc):
                    s, e = c.points(k / npc)[0], c.points((k + 1) / npc)[0]
                    tags.append(occ.addCircleArc(point(s), cen, point(e)))
            return occ.addCurveLoop(tags)

        surfs = []
        for reg in a["regions"]:
            loops = [curve_loop(reg["outer"])] + [curve_loop(L) for L in reg["holes"]]
            surfs.append(occ.addPlaneSurface(loops))
        if feature.get("type", "extrude") == "extrude":
            d = np.zeros(3); d[PLANES[plane][2]] = float(feature["depth"])
            occ.extrude([(2, s) for s in surfs], float(d[0]), float(d[1]), float(d[2]))
        else:
            ax = feature["axis"]
            p1 = to_3d(np.array([ax["p1"]], float), plane)[0]
            p2 = to_3d(np.array([ax["p2"]], float), plane)[0]
            dv = p2 - p1
            occ.revolve([(2, s) for s in surfs], *map(float, p1), *map(float, dv),
                        math.radians(float(feature.get("angle", 360.0))))
        occ.synchronize()
        vols = [t for _, t in gmsh.model.getEntities(3)]
        coords, elems_of = _generate(gmsh, h, 0.5, True, elem)
        conn = np.concatenate([elems_of(v) for v in vols])
    finally:
        gmsh.finalize()
    if conn.shape[0] == 0:
        raise SketchError("empty free 3D mesh (element size too large?)")
    return cad_compact(coords, conn, elem)


def describe(src: dict) -> str:
    """Short description of a sketch source (shape, number of entities, depth / angle)."""
    f = src.get("feature", {})
    ne = len([e for e in src.get("sketch", {}).get("entities", []) if not e.get("construction")])
    if f.get("type") == "path":
        p = f.get("path") or {}
        shape = (f"sweep along a helix (R {float(p.get('radius', 0)):.4g} m, {float(p.get('turns', 0)):g} turns)"
                 if p.get("kind") == "helix" else f"sweep along a path ({len(p.get('entities') or [])} entities)")
    elif f.get("type") == "planar":
        shape = "2D profile"
    elif f.get("type", "extrude") == "extrude":
        shape = f"extrusion {f.get('direction', 'z').upper()} by {float(f.get('depth', 0)):.4g} m"
    else:
        shape = f"revolution {float(f.get('angle', 360)):g}° ({f.get('plane', 'XY')} plane)"
    nc = len([c for c in src.get("cuts") or [] if not c.get("suppressed")])
    nd = len(src.get("datums") or [])
    extra = (f", {nc} pocket(s)" if nc else "") + (f", {nd} datum plane(s)" if nd else "")
    return f"sketch ({ne} entities), {shape}{extra}"


# --------------------------------------------------------------------------
# Sketch templates
# --------------------------------------------------------------------------
def rectangle(u0, v0, u1, v1):
    """Entities of the rectangle (u0, v0) - (u1, v1)."""
    u0, v0, u1, v1 = map(float, (u0, v0, u1, v1))
    p = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
    return [{"type": "line", "p1": p[i], "p2": p[(i + 1) % 4]} for i in range(4)]


def quarter_disk(R):
    """Entities of a quarter disc of radius R (two radii and an arc)."""
    s = math.sqrt(0.5) * R
    return [{"type": "line", "p1": [0.0, 0.0], "p2": [R, 0.0]},
            {"type": "arc", "p1": [R, 0.0], "p2": [0.0, R], "pm": [s, s]},
            {"type": "line", "p1": [0.0, R], "p2": [0.0, 0.0]}]


TEMPLATES = {
    "rect": ("Rectangle 10 × 10 mm", lambda: rectangle(0.0, 0.0, 10e-3, 10e-3)),
    "disk": ("Disc Ø 10 mm", lambda: [{"type": "circle", "c": [0.0, 0.0], "r": 5e-3}]),
    "quarter": ("Quarter disc R 3.81 mm (Taylor bar)", lambda: quarter_disk(3.81e-3)),
    "ring": ("Ring Ø 6 / 10 mm", lambda: [{"type": "circle", "c": [0.0, 0.0], "r": 5e-3},
                                               {"type": "circle", "c": [0.0, 0.0], "r": 3e-3}]),
    "plate_hole": ("Plate 20 × 20 mm with Ø 6 mm hole", lambda: rectangle(-10e-3, -10e-3, 10e-3, 10e-3)
                   + [{"type": "circle", "c": [0.0, 0.0], "r": 3e-3}]),
}


# --------------------------------------------------------------------------
# Display surface (part not meshed: geometry only)
# --------------------------------------------------------------------------
def display_surface(src: dict, arc_step_deg: float = 3.0):
    """Closed surface of the shape (extrusion / revolution) for the display of a part that is not meshed:
    (nodes (N, 3), triangles (M, 3) oriented outwards, volume). Fine outline (arcs in steps of arc_step_deg),
    coarse interior of the profile. Pockets: features.solid_surface.
    """
    if src.get("cuts"):
        from . import features as ft
        if ft.active_cuts(src):
            return ft.solid_surface(src, arc_step_deg)
    if src["feature"].get("type") == "path":
        check_feature(src["feature"])
        from .pathsweep import display
        return display(src)
    a = analyze(src["sketch"]["entities"])
    feature = src["feature"]
    check_feature(feature)
    plane = feature_plane(feature)
    size = a["size"]
    hb = size / 60.0
    step = math.radians(arc_step_deg)
    P2, T2 = [], []
    off = 0
    for reg in a["regions"]:
        loops = []
        for lp in [reg["outer"]] + list(reg["holes"]):
            pts = []
            for c in lp:
                n = max(1, int(round(c.length() / hb)) if c.kind == "line" else
                        max(math.ceil(abs(c.sweep) / step - 1e-9), int(round(c.length() / hb))))
                pts.append(c.points(np.linspace(0.0, 1.0, n + 1))[:-1])
            loops.append(np.vstack(pts))
        P, tri = free_triangles(loops, size / 12.0)
        neg = _tri_area(P, tri) < 0
        tri = tri.copy(); tri[neg] = tri[neg][:, [0, 2, 1]]
        P2.append(P); T2.append(tri + off); off += len(P)
    P2, T2 = np.vstack(P2), np.vstack(T2)
    if feature.get("type") == "planar":                    # 2D: the profile triangles (z = 0), area
        return np.column_stack([P2, np.zeros(len(P2))]), T2, float(_tri_area(P2, T2).sum())
    e = np.vstack([T2[:, [0, 1]], T2[:, [1, 2]], T2[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    bnd = e[cnt[np.ravel(inv)] == 1]                       # boundary edges (counter-clockwise)
    rev = feature.get("type") == "revolve"
    ang = math.radians(float(feature.get("angle", 360.0))) if rev else 0.0
    n = max(1, math.ceil(ang / step - 1e-9)) if rev else 1
    nodes, idx = _layers(P2, plane, feature, n, 1e-9 * size)
    tris = []
    for k in range(n):
        a0, b0 = idx[k][bnd[:, 0]], idx[k][bnd[:, 1]]
        a1, b1 = idx[k + 1][bnd[:, 0]], idx[k + 1][bnd[:, 1]]
        tris += [np.column_stack([a0, b0, b1]), np.column_stack([a0, b1, a1])]
    full = rev and abs(ang - 2 * math.pi) < 1e-9
    if not full:
        tris += [idx[0][T2][:, [0, 2, 1]], idx[n][T2]]
    tri = np.vstack(tris)
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    x = nodes[tri]
    vol = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)
    if vol < 0:
        tri = tri[:, [0, 2, 1]]; vol = -vol
    used, inv = np.unique(tri, return_inverse=True)
    return nodes[used], inv.reshape(tri.shape), vol

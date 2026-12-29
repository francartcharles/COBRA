"""Features of sketched parts: construction planes and pockets (material removed by extruding or revolving a
sketch drawn on a plane or on a face of the part).

"sketch" source (coordinates of the part, in metres; angles in degrees):

    "datums": [{"name": "Plane-1", "type": ..., "offset": 0.0, "flip": False, "rotate": 0.0, ...}, ...]
        offset   : ref (plane) offset by offset along its normal
        face     : origin, normal (planar face picked in the 3D view)
        3points  : p1, p2, p3 (U axis of the sketch = p1 -> p2)
        angle    : ref rotated by angle about an axis: axis = "X" | "Y" | "Z" (global axis through the origin)
                   or "line" (line p1 -> p2)
        tangent  : tangent to the cylinder cyl = {"C", "A", "R"} (point of the axis, direction, radius) at the
                   azimuth angle
        normal   : normal to the line p1 -> p2, at the point p1 + t (p2 - p1)
        mid      : mid-plane between ref and ref2
      common keys: offset (offset along the final normal), flip (normal reversed), rotate (rotation of the
      sketch axes in the plane)
    "cuts": [{"name": "Pocket-1", "op": "extrude" | "revolve", "plane": "XY" | name of a plane,
              "sketch": {"entities": [...], "unit": "mm"},
              "extent": "blind" | "through" | "through_both" | "symmetric", "depth": d, "reverse": False,
              "axis": {"p1": [u, v], "p2": [u, v]}, "angle": 360.0, "suppressed": False}, ...]

Frame of a plane: origin O, sketch axes U, V, normal N = U x V. Principal planes: XY (U = x, V = y), YZ
(U = y, V = z), XZ (U = x, V = z, N = -y), as the base sketch. Extruded pocket: the material is removed on the
-N side of the plane (inwards for a picked face, whose normal points outwards); reverse: +N side. Revolved
pocket: revolution by angle about the axis of its sketch (right-hand rule; reverse: opposite direction).

Pockets compatible with the sweep (mapped or free swept hexahedral mesh, exact display surface without Gmsh):
    - extruded part, pocket extruded parallel to the extrusion (sketch on a face or a plane parallel to the
      sketch plane);
    - revolved part, pocket revolved about the same axis (sketch in a plane containing the axis);
    - revolved part, pocket extruded along the axis whose sketch is made of circles centred on the axis
      (axial drilling).
The outline of these pockets is imprinted in the profile (partition lines), the sweep is cut at the limits of
the pockets and the elements are removed. Pockets on a side face of an extruded part are meshed by an
equivalent sweep along the pocket direction (Resweep, SplitSweep). The other pockets go through OpenCASCADE
(Gmsh): exact display and free 3D mesh ("Free 3D (Gmsh)").
"""
from __future__ import annotations

import math

import numpy as np

from . import sketch as sk
from .sketch import SketchError

FEATURE_KEYS = ("datums", "cuts")
PRINCIPAL = ("XY", "YZ", "XZ")
DATUM_TYPES = {"offset": "Offset from a plane", "face": "On a face (picked in the 3D view)",
               "3points": "Through 3 points", "angle": "At an angle about an axis",
               "tangent": "Tangent to a cylindrical face", "normal": "Normal to a line, at a point",
               "mid": "Mid-plane between two planes"}
EXTENTS = {"blind": "Blind (depth)", "through": "Through all", "through_both": "Through all (both sides)",
           "symmetric": "Symmetric (depth centred on the plane)"}
BIG = 1e30


def _unit(v):
    """Unit vector of v (SketchError if zero)."""
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n <= 1e-300:
        raise SketchError("zero-length direction")
    return v / n


def rotate(v, k, th):
    """Rodrigues rotation of the vectors v (..., 3) about the unit axis k, by the angle th (rad)."""
    v = np.asarray(v, float)
    c, s = math.cos(th), math.sin(th)
    return v * c + np.cross(k, v) * s + np.outer(v @ k, k).reshape(v.shape) * (1 - c)


def _default_u(N):
    """A default U axis perpendicular to the normal N (global axis least aligned with N, projected)."""
    e = np.eye(3)[int(np.argmin(np.abs(N) + np.array([0.0, 1e-12, 2e-12])))]
    return e - (e @ N) * N


class Frame:
    """Frame of a sketch plane: origin O, axes U, V, normal N = U x V."""

    def __init__(self, O, U, N):
        """Frame of origin O and normal N; U is projected onto the plane (default axis if parallel to N)."""
        self.O = np.asarray(O, float)
        self.N = _unit(N)
        U = np.asarray(U, float) - (np.asarray(U, float) @ self.N) * self.N
        if np.linalg.norm(U) < 1e-9:
            U = _default_u(self.N)
        self.U = _unit(U)
        self.V = np.cross(self.N, self.U)

    def to3d(self, uv):
        """Plane coordinates (u, v) -> 3D points."""
        uv = np.atleast_2d(np.asarray(uv, float))
        return self.O + uv[:, :1] * self.U + uv[:, 1:2] * self.V

    def to2d(self, X):
        """3D points -> plane coordinates (u, v)."""
        R = np.atleast_2d(np.asarray(X, float)) - self.O
        return np.column_stack([R @ self.U, R @ self.V])

    def dist(self, X):
        """Signed distance of the points X to the plane (along N)."""
        return (np.atleast_2d(np.asarray(X, float)) - self.O) @ self.N

    def as_dict(self):
        """Frame as a JSON-friendly dict."""
        return {"origin": self.O.tolist(), "u": self.U.tolist(), "v": self.V.tolist(), "normal": self.N.tolist()}


def principal_frame(name):
    """Frame of a principal plane (XY, YZ, XZ)."""
    iu, iv, _ = sk.PLANES[name]
    e = np.eye(3)
    return Frame(np.zeros(3), e[iu], np.cross(e[iu], e[iv]))


def datums(src) -> list:
    """Construction planes of the source."""
    return list(src.get("datums") or [])


def active_cuts(src) -> list:
    """Pockets of the source that are not suppressed."""
    return [c for c in (src.get("cuts") or []) if not c.get("suppressed")]


def plane_names(src, upto=None) -> list:
    """Available planes: principal ones then construction planes (before the plane upto)."""
    out = list(PRINCIPAL)
    for d in datums(src):
        if d.get("name") == upto:
            break
        out.append(d["name"])
    return out


def datum_frame(src, name, _seen=()):
    """Frame of the plane "name" (principal or construction plane of the source)."""
    if name in PRINCIPAL:
        return principal_frame(name)
    d = next((x for x in datums(src) if x.get("name") == name), None)
    if d is None:
        raise SketchError(f"unknown plane '{name}'")
    if name in _seen:
        raise SketchError(f"plane '{name}' defined from itself")
    return compute_datum(src, d, _seen + (name,))


def compute_datum(src, d, _seen=()):
    """Frame of a construction plane d (see the module for the types), with flip, rotate and offset applied."""
    t = d.get("type", "offset")
    ref = lambda key: datum_frame(src, d.get(key, "XY"), _seen)          # noqa: E731
    if t == "offset":
        f = ref("ref")
        fr = Frame(f.O, f.U, f.N)
    elif t == "face":
        N = _unit(d["normal"])
        fr = Frame(d["origin"], d["u"] if d.get("u") is not None else _default_u(N), N)
    elif t == "3points":
        p1, p2, p3 = (np.asarray(d[k], float) for k in ("p1", "p2", "p3"))
        N = np.cross(p2 - p1, p3 - p1)
        if np.linalg.norm(N) <= 1e-12 * (np.linalg.norm(p2 - p1) * np.linalg.norm(p3 - p1) + 1e-300):
            raise SketchError(f"plane '{d.get('name')}': the 3 points are aligned")
        fr = Frame(p1, p2 - p1, N)
    elif t == "angle":
        f = ref("ref")
        ax = d.get("axis", "X")
        if ax in ("X", "Y", "Z"):
            P, k = np.zeros(3), np.eye(3)["XYZ".index(ax)]
        else:
            P = np.asarray(d["p1"], float)
            k = _unit(np.asarray(d["p2"], float) - P)
        th = math.radians(float(d.get("angle", 0.0)))
        O = P + rotate(f.O - P, k, th)
        fr = Frame(O, rotate(f.U, k, th), rotate(f.N, k, th))
    elif t == "tangent":
        cyl = d["cyl"]
        C, A, R = np.asarray(cyl["C"], float), _unit(cyl["A"]), float(cyl["R"])
        r0 = _unit(_default_u(A))
        b0 = np.cross(A, r0)
        th = math.radians(float(d.get("angle", 0.0)))
        rad = r0 * math.cos(th) + b0 * math.sin(th)
        fr = Frame(C + R * rad, A, rad)
    elif t == "normal":
        p1, p2 = np.asarray(d["p1"], float), np.asarray(d["p2"], float)
        N = _unit(p2 - p1)
        fr = Frame(p1 + float(d.get("t", 0.0)) * (p2 - p1), _default_u(N), N)
    elif t == "mid":
        a, b = ref("ref"), ref("ref2")
        if abs(abs(a.N @ b.N) - 1.0) > 1e-6:
            raise SketchError(f"plane '{d.get('name')}': mid-plane of two non-parallel planes")
        fr = Frame(a.O + 0.5 * float((b.O - a.O) @ a.N) * a.N, a.U, a.N)
    else:
        raise SketchError(f"unknown plane type: {t}")
    if d.get("flip"):
        fr = Frame(fr.O, fr.U, -fr.N)
    if float(d.get("rotate", 0.0)):
        fr = Frame(fr.O, rotate(fr.U, fr.N, math.radians(float(d["rotate"]))), fr.N)
    if float(d.get("offset", 0.0)):
        fr.O = fr.O + float(d["offset"]) * fr.N
    return fr


def describe_datum(d, unit=1e-3, uname="mm") -> str:
    """Short description of a construction plane (lengths in display units)."""
    t = d.get("type", "offset")
    off = float(d.get("offset", 0.0))
    s = {"offset": f"{d.get('ref', 'XY')} offset", "face": "on a face", "3points": "3 points",
         "angle": f"{d.get('ref', 'XY')} rotated {float(d.get('angle', 0.0)):g}° about "
                  f"{d.get('axis', 'X') if d.get('axis') != 'line' else 'a line'}",
         "tangent": f"tangent (R {float(d.get('cyl', {}).get('R', 0.0)) / unit:.4g} {uname}, "
                    f"azimuth {float(d.get('angle', 0.0)):g}°)",
         "normal": "normal to a line", "mid": f"mid-plane {d.get('ref')} / {d.get('ref2')}"}.get(t, t)
    if off:
        s += f", {off / unit:+.4g} {uname}"
    if d.get("flip"):
        s += ", flipped"
    return s


def describe_cut(c, unit=1e-3, uname="mm") -> str:
    """Short description of a pocket (operation, extent, plane, number of entities)."""
    n = len([e for e in c.get("sketch", {}).get("entities", []) if not e.get("construction")])
    if c.get("op", "extrude") == "extrude":
        ext = c.get("extent", "blind")
        how = (f"depth {float(c.get('depth', 0.0)) / unit:.4g} {uname}" if ext in ("blind", "symmetric")
               else EXTENTS[ext].lower())
        if ext == "symmetric":
            how += " (symmetric)"
        s = f"extruded cut, {how}"
    else:
        s = f"revolved cut {float(c.get('angle', 360.0)):g}°"
    return f"{s} — sketch on {c.get('plane', 'XY')} ({n} entities)" + (" — suppressed" if c.get("suppressed") else "")


def unique_name(src, prefix) -> str:
    """First free name prefix-k among the planes and pockets of the source."""
    taken = set(PRINCIPAL) | {d.get("name") for d in datums(src)} | {c.get("name") for c in src.get("cuts") or []}
    k = 1
    while f"{prefix}-{k}" in taken:
        k += 1
    return f"{prefix}-{k}"


def plane_users(src, name) -> list:
    """Planes and pockets that use the plane "name"."""
    out = [d["name"] for d in datums(src) if name in (d.get("ref"), d.get("ref2")) and d.get("type") in
           ("offset", "angle", "mid")]
    out += [c.get("name", "?") for c in src.get("cuts") or [] if c.get("plane") == name]
    return out


def rename_plane(src, old, new):
    """Rename the plane old to new in the references of the planes and pockets."""
    for d in datums(src):
        for k in ("ref", "ref2"):
            if d.get(k) == old:
                d[k] = new
    for c in src.get("cuts") or []:
        if c.get("plane") == old:
            c["plane"] = new


def imprint_reference(src) -> list:
    """Outlines of the pockets in the sketch plane of the part (reference geometry of the editor)."""
    try:
        if not active_cuts(src):
            return []
        prep = prepare(src)
    except SketchError:
        return []
    n = len(src["sketch"]["entities"])
    return [{**{k: v for k, v in e.items() if k not in ("partition", "imprint", "pocket")}, "reference": True}
            for e in prep["entities"][n:]]


# --------------------------------------------------------------------------
# Base part
# --------------------------------------------------------------------------
class _Base:
    """Base part of a sketched source (before its pockets): profile, plane, extrusion depth or revolution axis."""
    def __init__(self, src):
        """Analyse the sketch and the feature (extrusion: depth D; revolution: axis p1 / ax, reference radial
        direction R0, angle A, extent along the axis, maximum radius).
        """
        self.src = src
        self.feature = src["feature"]
        sk.check_feature(self.feature)
        self.plane = sk.feature_plane(self.feature)
        self.iu, self.iv, self.iw = sk.PLANES[self.plane]
        ents = src["sketch"]["entities"]
        self.entities = ents
        self.profile = [e for e in ents if not e.get("construction") and not e.get("partition")]
        self.a = sk.analyze(ents)
        self.size = self.a["size"]
        self.tol = 1e-7 * self.size
        self.polys = [sk.discretize_loop(L, self.size / 2000.0) for L in self.a["loops"]]
        self.rev = self.feature.get("type") == "revolve"
        if self.rev:
            ax = self.feature["axis"]
            self.p1 = sk.to_3d(np.array([ax["p1"]], float), self.plane)[0]
            p2 = sk.to_3d(np.array([ax["p2"]], float), self.plane)[0]
            self.ax = _unit(p2 - self.p1)
            X = sk.to_3d(np.vstack(self.polys), self.plane)
            rel = X - self.p1
            rad = rel - np.outer(rel @ self.ax, self.ax)
            k = int(np.argmax(np.linalg.norm(rad, axis=1)))
            self.R0 = _unit(rad[k])
            self.B0 = np.cross(self.ax, self.R0)
            self.A = math.radians(float(self.feature.get("angle", 360.0)))
            self.along = (float((rel @ self.ax).min()), float((rel @ self.ax).max()))
            self.rmax = float(np.linalg.norm(rad, axis=1).max())
        else:
            self.D = float(self.feature["depth"])

    def uv(self, X):
        """Sketch coordinates (u, v) of 3D points."""
        X = np.atleast_2d(X)
        return X[:, [self.iu, self.iv]]

    def to3d(self, uv):
        """3D points of sketch coordinates (u, v)."""
        return sk.to_3d(np.atleast_2d(np.asarray(uv, float)), self.plane)

    def bbox(self):
        """Bounding box (lo, hi) of the base part."""
        P = sk.to_3d(np.vstack(self.polys), self.plane)
        if self.rev:
            c = self.p1 + 0.5 * (self.along[0] + self.along[1]) * self.ax
            r = self.rmax + 0.5 * (self.along[1] - self.along[0])
            return c - r, c + r
        Q = P.copy(); Q[:, self.iw] += self.D
        allp = np.vstack([P, Q])
        return allp.min(axis=0), allp.max(axis=0)

    def theta(self, X):
        """(azimuth, radius, axial position) of points about the revolution axis."""
        rel = np.atleast_2d(X) - self.p1
        rad = rel - np.outer(rel @ self.ax, self.ax)
        return np.arctan2(rad @ self.B0, rad @ self.R0), np.linalg.norm(rad, axis=1), rel @ self.ax


def cylinders(src) -> list:
    """Cylindrical faces of the part: [{"label", "C", "A", "R"}] (arcs of an extrusion, lines parallel to the
    axis of a revolution, drillings of the compatible pockets).
    """
    try:
        b = _Base(src)
    except SketchError:
        return []
    try:
        if active_cuts(src) and prepare(src)["general"]:
            r = resweep(src)
            if r is not None:                                  # side pocket: cylinders of the equivalent sweep
                return r.cylinders()
    except SketchError:
        pass
    out = []
    if not b.rev:
        e_w = np.eye(3)[b.iw]
        ents = list(enumerate(b.profile))
        try:
            imps, _, _ = imprints(src)
        except SketchError:
            imps = []
        for im in imps:
            ents += [(None, e) for e in im["ents"]]
        for i, e in ents:
            if e["type"] not in ("arc", "circle"):
                continue
            try:
                c = sk.Curve.from_entity(e)
            except SketchError:
                continue
            lab = f"{e['type']} {i + 1} of the sketch" if i is not None else f"{e['type']} of a pocket"
            out.append({"label": f"{lab} (R = {c.r * 1e3:.4g} mm)", "C": b.to3d(c.c)[0].tolist(),
                        "A": e_w.tolist(), "R": float(c.r)})
        return out
    for i, e in enumerate(b.profile):
        if e["type"] != "line":
            continue
        P = b.to3d([e["p1"], e["p2"]])
        d = P[1] - P[0]
        if np.linalg.norm(np.cross(d, b.ax)) > 1e-9 * np.linalg.norm(d):
            continue
        _, r, _ = b.theta(P[:1])
        if r[0] <= b.tol:
            continue
        out.append({"label": f"revolved line {i + 1} (R = {r[0] * 1e3:.4g} mm)", "C": b.p1.tolist(),
                    "A": b.ax.tolist(), "R": float(r[0])})
    return out


def cylinder_angle(cyl, X) -> float:
    """Azimuth (degrees) of the point X on the cylinder (reference of compute_datum "tangent")."""
    A = _unit(cyl["A"])
    r0 = _unit(_default_u(A))
    b0 = np.cross(A, r0)
    rel = np.asarray(X, float) - np.asarray(cyl["C"], float)
    return math.degrees(math.atan2(rel @ b0, rel @ r0))


# --------------------------------------------------------------------------
# Pockets: classification and imprints in the profile
# --------------------------------------------------------------------------
def _map_entities(ents, fn):
    """Entities transformed by fn ((N, 2) -> (N, 2), rigid transformation)."""
    out = []
    for e in ents:
        if e.get("construction") or e.get("partition") or e.get("reference"):
            continue
        t = e["type"]
        if t == "circle":
            out.append({"type": "circle", "c": fn(np.array([e["c"]], float))[0].tolist(), "r": float(e["r"])})
        elif t == "line":
            P = fn(np.array([e["p1"], e["p2"]], float))
            out.append({"type": "line", "p1": P[0].tolist(), "p2": P[1].tolist()})
        elif t == "arc":
            P = fn(np.array([e["p1"], e["p2"], e["pm"]], float))
            out.append({"type": "arc", "p1": P[0].tolist(), "p2": P[1].tolist(), "pm": P[2].tolist()})
    return out


def cut_profile(cut):
    """Analysis of the sketch of a pocket (closed profile)."""
    ents = [e for e in cut.get("sketch", {}).get("entities", []) if not e.get("reference")]
    try:
        return sk.analyze(ents)
    except SketchError as exc:
        raise SketchError(f"pocket '{cut.get('name', '?')}': {exc}") from None


def _extent(cut, x0, s):
    """Interval [lo, hi] of the pocket along a direction: start x0, direction s = +/-1."""
    ext = cut.get("extent", "blind")
    d = float(cut.get("depth", 0.0))
    if ext in ("blind", "symmetric") and d <= 0:
        raise SketchError(f"pocket '{cut.get('name', '?')}': zero or negative depth")
    if ext == "blind":
        return tuple(sorted((x0, x0 + s * d)))
    if ext == "symmetric":
        return x0 - 0.5 * d, x0 + 0.5 * d
    if ext == "through":
        return (x0, BIG) if s > 0 else (-BIG, x0)
    if ext == "through_both":
        return -BIG, BIG
    raise SketchError(f"unknown pocket extent: {ext}")


def _cut_dir(cut, fr):
    """Direction of an extruded pocket: -N of its plane (+N when reversed)."""
    return fr.N if cut.get("reverse") else -fr.N


def _clip(ranges):
    """Ranges clipped to [0, 1] (empty ones dropped)."""
    out = []
    for a, b in ranges:
        a, b = max(a, 0.0), min(b, 1.0)
        if b - a > 1e-12:
            out.append((a, b))
    return out


def _angle_ranges(t0, t1, A):
    """Fractions of the base revolution (angle A) covered by the angular interval [t0, t1]."""
    if t1 - t0 >= 2 * math.pi - 1e-12:
        return [(0.0, 1.0)]
    s = t0 % (2 * math.pi)
    e = s + (t1 - t0)
    segs = [(s, min(e, 2 * math.pi))] + ([(0.0, e - 2 * math.pi)] if e > 2 * math.pi else [])
    return _clip([(a / A, b / A) for a, b in segs])


def cut_axis3d(cut, fr):
    """(point, unit direction) of the revolution axis of a pocket in 3D."""
    ax = cut.get("axis") or {"p1": [0.0, 0.0], "p2": [0.0, 1.0]}
    q = fr.to3d([ax["p1"], ax["p2"]])
    return q[0], _unit(q[1] - q[0])


def classify(src, cut, base=None):
    """Type of the pocket: "axial" (parallel to the extrusion), "coaxial" (revolution about the axis of the
    part), "axial_circles" (drilling along the axis of a revolution) or "general".
    """
    b = base or _Base(src)
    fr = datum_frame(src, cut.get("plane", "XY"))
    op = cut.get("op", "extrude")
    if not b.rev:
        if op == "extrude" and abs(abs(fr.N[b.iw]) - 1.0) < 1e-9:
            return "axial"
        return "general"
    if op == "revolve":
        q1, ac = cut_axis3d(cut, fr)
        on_plane = abs(float(fr.N @ b.ax)) < 1e-9 and abs(float((b.p1 - fr.O) @ fr.N)) <= b.tol
        par = abs(abs(float(ac @ b.ax)) - 1.0) < 1e-9
        rel = q1 - b.p1
        on_axis = np.linalg.norm(rel - (rel @ b.ax) * b.ax) <= b.tol
        return "coaxial" if on_plane and par and on_axis else "general"
    if abs(abs(float(fr.N @ b.ax)) - 1.0) < 1e-9:
        ents = [e for e in cut.get("sketch", {}).get("entities", []) if not e.get("construction")
                and not e.get("reference")]
        if ents and all(e["type"] == "circle" for e in ents):
            C = fr.to3d([e["c"] for e in ents])
            _, r, _ = b.theta(C)
            if np.all(r <= b.tol):
                return "axial_circles"
    return "general"


def imprints(src):
    """Imprints of the pockets compatible with the sweep, in the sketch plane of the part:
    ([{"name", "ents" (u, v entities), "polys" (loops, inside test), "ranges" [(f0, f1)] (fractions of the
    sweep), "full"}], general pockets, warnings).
    """
    b = _Base(src)
    out, general, warns = [], [], []
    for cut in active_cuts(src):
        name = cut.get("name", "?")
        kind = classify(src, cut, b)
        if kind == "general":
            cut_profile(cut)
            general.append(cut)
            continue
        fr = datum_frame(src, cut.get("plane", "XY"))
        dirv = _cut_dir(cut, fr)
        if kind == "axial":
            cut_profile(cut)
            ents = _map_entities(cut["sketch"]["entities"], lambda P: b.uv(fr.to3d(P)))
            lo, hi = _extent(cut, float(fr.O[b.iw]), 1.0 if dirv[b.iw] > 0 else -1.0)
            fa, fb = sorted((lo / b.D, hi / b.D))
            ranges = _clip([(fa, fb)])
        elif kind == "coaxial":
            a = cut_profile(cut)
            P = np.vstack([sk.discretize_loop(L, a["size"] / 200.0) for L in a["loops"]])
            th, r, _ = b.theta(fr.to3d(P))
            th = th[r > b.tol]
            if th.size == 0:
                raise SketchError(f"pocket '{name}': profile on the revolution axis")
            tc = float(th[0])
            dth = np.angle(np.exp(1j * (th - tc)))
            if np.abs(dth).max() > 1e-6:
                raise SketchError(f"pocket '{name}': the profile crosses the revolution axis")

            def fn(Q, tc=tc):
                """Pocket sketch coordinates -> sketch coordinates of the part (rotated back to the azimuth 0)."""
                X = fr.to3d(Q)
                return b.uv(b.p1 + rotate(X - b.p1, b.ax, -tc))
            ents = _map_entities(cut["sketch"]["entities"], fn)
            _, ac = cut_axis3d(cut, fr)
            alpha = math.radians(float(cut.get("angle", 360.0)))
            if not 0 < alpha <= 2 * math.pi + 1e-12:
                raise SketchError(f"pocket '{name}': revolution angle expected in ]0, 360]°")
            delta = alpha * (1.0 if ac @ b.ax > 0 else -1.0) * (-1.0 if cut.get("reverse") else 1.0)
            t0, t1 = sorted((tc, tc + delta))
            ranges = _angle_ranges(t0, t1, b.A)
        else:                                            # axial_circles
            es = [e for e in cut["sketch"]["entities"] if not e.get("construction") and not e.get("reference")]
            radii = sorted({round(float(e["r"]), 15) for e in es})
            ann = []
            k = len(radii) - 1
            while k >= 0:
                ann.append((radii[k - 1] if k >= 1 else -0.05 * b.size, radii[k]))
                k -= 2
            lo, hi = _extent(cut, float((fr.O - b.p1) @ b.ax), 1.0 if dirv @ b.ax > 0 else -1.0)
            m = 0.05 * b.size
            lo, hi = max(lo, b.along[0] - m), min(hi, b.along[1] + m)
            ents = []
            if hi > lo:
                for r0, r1 in ann:
                    C = [b.p1 + t * b.ax + r * b.R0 for t, r in ((lo, r0), (hi, r0), (hi, r1), (lo, r1))]
                    Q = b.uv(np.array(C))
                    ents += [{"type": "line", "p1": Q[i].tolist(), "p2": Q[(i + 1) % 4].tolist()} for i in range(4)]
            ranges = [(0.0, 1.0)] if ents else []
        if not ranges or not ents:
            warns.append(f"pocket '{name}' does not intersect the part")
            continue
        try:
            ia = sk.analyze(ents)
        except SketchError as exc:
            raise SketchError(f"pocket '{name}': {exc}") from None
        polys = [sk.discretize_loop(L, max(ia["size"], b.size) / 3000.0) for L in ia["loops"]]
        if not sk.points_in_polygons(np.vstack(polys), b.polys).any() and not _overlaps(polys, b.polys) \
                and not _crosses(ents, [sk.Curve.from_entity(e) for e in b.profile], 10 * b.tol):
            warns.append(f"pocket '{name}' does not intersect the part")
            continue
        full = ranges[0][0] <= 1e-12 and ranges[-1][1] >= 1 - 1e-12 and len(ranges) == 1
        out.append({"name": name, "ents": [{**e, "partition": True, "imprint": name} for e in ents],
                    "polys": polys, "ranges": ranges, "full": full, "kind": kind})
    return out, general, warns


def _overlaps(polys, others):
    """Is a point of the other loops inside the loops polys?"""
    return bool(sk.points_in_polygons(np.vstack(others), polys).any())


def _crosses(ents, curves, tol):
    """Does one of the entities cross one of the curves?"""
    from .partition import _intersections
    for e in ents:
        c = sk.Curve.from_entity(e)
        for d in curves:
            if _intersections(c, d, tol):
                return True
    return False


def prepare(src):
    """Meshing profile of the part with its compatible pockets:
    {"entities": base sketch + inner through pockets (holes) + outlines of the other pockets (partitions),
    "imprints": partial imprints (elements to remove), "skip": test of the empty faces, "general": general
    pockets, "warnings"}.
    """
    b = _Base(src)
    imps, general, warns = imprints(src)
    ents = [dict(e) for e in b.entities]
    base_curves = [sk.Curve.from_entity(e) for e in b.profile]
    holes, rest = [], []
    for im in imps:                                     # through pocket inside the part: hole of the profile
        plain = [{k: v for k, v in e.items() if k not in ("partition", "imprint")} for e in im["ents"]]
        ok = im["full"] and sk.points_in_polygons(np.vstack(im["polys"]), b.polys).all() \
            and not _crosses(plain, base_curves, 10 * b.tol)
        if ok:
            for other in imps:
                if other is im:
                    continue
                oc = [sk.Curve.from_entity({k: v for k, v in e.items() if k not in ("partition", "imprint")})
                      for e in other["ents"]]
                if _crosses(plain, oc, 10 * b.tol) or _overlaps(im["polys"], other["polys"]) \
                        or _overlaps(other["polys"], im["polys"]):
                    ok = False
                    break
        (holes if ok else rest).append((im, plain))
    for _, plain in holes:
        ents += [{**e, "pocket": True} for e in plain]
    for im, _ in rest:
        ents += im["ents"]
    full = [im for im, _ in rest if im["full"]]

    def skip(p):
        """Is the point p inside a through pocket (empty face)?"""
        return any(sk.points_in_polygons(np.asarray(p, float)[None], im["polys"])[0] for im in full)
    partial = [im for im, _ in rest if not im["full"]]
    return {"entities": ents, "imprints": partial, "skip": skip if full else None, "general": general,
            "warnings": warns, "base": b, "conform": bool(rest)}


def needs_occ(src) -> bool:
    """Pockets that need OpenCASCADE (compatible neither with the sweep nor with another sweep)."""
    try:
        return bool(active_cuts(src)) and bool(prepare(src)["general"]) and resweep(src) is None
    except SketchError:
        return False


_SWEEP_KEYS = ("element", "hybrid_threshold", "mesh_type", "perturbation", "seed", "mesh_size", "mesh_auto",
               "smoothing", "smooth_iters", "partition_smoothing", "transition_rows")


class Resweep:
    """Equivalent sweep of an extruded part along the direction of its side pockets.

    Virtual frame (s, z, t): s along e = w x d, z along the extrusion axis w, t along d (direction of the
    pockets, in the sketch plane). The part is swept from t_min to t_max: each section is an interval
    [a(t), b(t)] x [z_lo, z_hi] (profile monotonic along d). The mesh is made on the start section (rectangle,
    outlines of the pockets imprinted) swept in layers, then each layer is deformed in s: the zone of the pockets
    [c0, c1] is kept, the strips on either side follow a(t) and b(t).
    """

    def __init__(self, src, b, d, cuts, frames):
        """Build the virtual source (rectangle swept along d with the pockets), the pocket zone [c0, c1] with its
        margin and the sweep breaks at the vertices of the profile.
        """
        self.src, self.b = src, b
        ew = np.eye(3)[b.iw]
        self.d = d
        self.e = np.cross(ew, d)
        self.ew = ew
        P = b.to3d(np.vstack(b.polys))
        self.st = np.column_stack([P @ self.e, P @ d])            # profile (s, t), single loop
        self.poly = sk._drop_collinear(self.st)                 # straight sides: 2 vertices (fast sections)
        self.t0, self.t1 = float(self.st[:, 1].min()), float(self.st[:, 1].max())
        self.L = self.t1 - self.t0
        self.zlo, self.zhi = min(0.0, b.D), max(0.0, b.D)
        tol = 1e-6 * b.size
        A0, B0 = self._ab(self.t0 + tol)
        self.A0, self.B0 = A0, B0
        # zone of the pockets (s), margin included
        S = []
        for c, fr in zip(cuts, frames):
            a = cut_profile(c)
            Q = np.vstack([sk.discretize_loop(Lp, a["size"] / 200.0) for Lp in a["loops"]])
            S.append(fr.to3d(Q) @ self.e)
        S = np.concatenate(S)
        self._S = (float(S.min()), float(S.max()))
        self.c0, self.c1 = self._S                          # margin set further down (extent of the pockets known)
        # vertices of the profile: cuts of the sweep (exact corners)
        V = []
        for Lp in b.a["loops"]:
            for c in Lp:
                V.append(float(b.to3d(c.start)[0] @ d))
        self.breaks = sorted({round((v - self.t0) / self.L, 12) for v in V if 1e-9 < (v - self.t0) / self.L < 1 - 1e-9})
        # equivalent source (virtual frame: X = s, Y = z, Z = t - t0)
        self.alt = {"source": "sketch", "sketch": {"entities": sk.rectangle(A0, self.zlo, B0, self.zhi),
                                                   "unit": src["sketch"].get("unit", "mm")},
                    "feature": {"type": "extrude", "direction": "z", "depth": float(self.L)}, "datums": [], "cuts": []}
        for k_, (c, fr) in enumerate(zip(cuts, frames)):
            nm = f"_resweep{k_}"
            self.alt["datums"].append({"name": nm, "type": "face", "origin": self.to_virtual(fr.O[None])[0].tolist(),
                                       "normal": self.dir_virtual(fr.N).tolist(), "u": self.dir_virtual(fr.U).tolist()})
            self.alt["cuts"].append({**{k: v for k, v in c.items() if k != "plane"}, "plane": nm})
        for k in _SWEEP_KEYS:
            if k in src:
                self.alt[k] = src[k]
        h = sk.sizes3(src, b.a)[0]
        self.alt.update(sizing="size", element_size=float(h))
        if self.breaks:
            self.alt["path_cuts"] = list(self.breaks)
        # extent of the pockets along the sweep (fractions): pocket zone fixed within this extent, then
        # progressive transition to an affine deformation of the whole section
        self.prange = (0.0, 1.0)
        try:
            pa = prepare(self.alt)
            rs = [r_ for im in pa["imprints"] for r_ in im["ranges"]]
            if len(pa["entities"]) > len(self.alt["sketch"]["entities"]) and not pa["imprints"] or \
                    any(e.get("pocket") for e in pa["entities"]):
                rs.append((0.0, 1.0))
            if rs:
                self.prange = (min(r_[0] for r_ in rs), max(r_[1] for r_ in rs))
        except SketchError:
            pass
        # margin around the pockets: at most 5 % of the width, at most half of the room available in the
        # sections crossed by the pockets
        amax, bmin = A0, B0
        for f in np.linspace(self.prange[0], self.prange[1], 101):
            ab = self._ab(self.t0 + min(max(f * self.L, 1e-6 * b.size), self.L - 1e-6 * b.size))
            if ab is not None:
                amax, bmin = max(amax, ab[0]), min(bmin, ab[1])
        m = min(0.05 * (B0 - A0), 0.5 * (self._S[0] - amax), 0.5 * (bmin - self._S[1]))
        self.c0, self.c1 = self._S[0] - m, self._S[1] + m
        lab = [n for n, v in zip("XYZ", d) if abs(abs(v) - 1) < 1e-9]
        self.label = lab[0] if lab else "(" + ", ".join(f"{v + 0.0:.3g}" for v in d) + ")"

    def _ab(self, t):
        """Interval [a, b] of the section of the profile at the position t (None if the section is not a single
        interval).
        """
        r = self._ab0(t)
        if r is None:                                       # line through a vertex of the polygon: shifted
            span = float(np.ptp(self.poly[:, 1])) or 1.0
            r = self._ab0(t + 3.7e-9 * span)
        return r

    def _ab0(self, t):
        """Interval of the section at t (None when the section line meets the polygon other than twice)."""
        if getattr(self, "_AB", None) is None or self._AB[0] is not self.poly:
            self._AB = (self.poly, np.roll(self.poly, -1, axis=0))
        A, B = self._AB
        m = (A[:, 1] - t) * (B[:, 1] - t) < 0
        if not m.any():
            return None
        u = (t - A[m, 1]) / (B[m, 1] - A[m, 1])
        xs = np.sort(A[m, 0] + u * (B[m, 0] - A[m, 0]))
        if len(xs) != 2:
            return None
        return float(xs[0]), float(xs[1])

    def to_virtual(self, X):
        """Part coordinates -> virtual frame (s, z, t - t0)."""
        X = np.atleast_2d(X)
        return np.column_stack([X @ self.e, X @ self.ew, X @ self.d - self.t0])

    def dir_virtual(self, v):
        """Direction in the virtual frame."""
        return np.array([v @ self.e, v @ self.ew, v @ self.d])

    def _core(self, tt):
        """Bounds (c0, c1) of the kept zone at the abscissa tt (0 ... L) of the sweep, and interval (a, b)."""
        tol = 1e-7 * self.L
        t = self.t0 + min(max(tt, tol), self.L - tol)
        ab = self._ab(t)
        if ab is None:
            return None
        a, b_ = ab
        f = tt / self.L
        T = 0.2
        lam = 1.0 if self.prange[0] <= f <= self.prange[1] else \
            max(0.0, 1.0 - (self.prange[0] - f) / T) if f < self.prange[0] else max(0.0, 1.0 - (f - self.prange[1]) / T)
        W0 = self.B0 - self.A0
        ac0 = a + (self.c0 - self.A0) / W0 * (b_ - a)
        ac1 = a + (self.c1 - self.A0) / W0 * (b_ - a)
        return a, lam * self.c0 + (1 - lam) * ac0, lam * self.c1 + (1 - lam) * ac1, b_

    def check(self):
        """Profile monotonic along d (single-piece sections), non-empty start and end sections, pocket zone inside
        all the sections.
        """
        if self.L <= 0:
            return False
        e0, e1 = self._ab(self.t0 + 1e-3 * self.L), self._ab(self.t1 - 1e-3 * self.L)
        widths = [w_[1] - w_[0] for w_ in (self._ab(t) for t in np.linspace(self.t0, self.t1, 51)[1:-1]) if w_]
        if e0 is None or e1 is None or not widths:
            return False
        if min(e0[1] - e0[0], e1[1] - e1[0]) < 0.2 * max(widths):   # pointed end: degenerate sections
            return False
        for e in self.b.profile:                    # side perpendicular to the sweep inside the part: step
            if e["type"] != "line":
                continue
            tt = (self.b.to3d([e["p1"], e["p2"]]) @ self.d)
            if abs(tt[1] - tt[0]) <= 1e-9 * self.L and self.t0 + 1e-6 * self.L < tt[0] < self.t1 - 1e-6 * self.L:
                return False
        tol = 1e-6 * self.b.size
        if not (self.A0 < self.c0 and self.c1 < self.B0):
            return False
        verts = np.unique(self.st[:, 1])
        ts = np.concatenate([np.linspace(self.t0, self.t1, 401)[1:-1], verts - 1e-7 * self.L, verts + 1e-7 * self.L])
        for t in ts:
            if not (self.t0 + tol < t < self.t1 - tol):
                continue
            k = self._core(t - self.t0)
            if k is None or not (k[0] < k[1] - tol and k[1] < k[2] and k[2] < k[3] - tol):
                return False
        return True

    def to_real(self, Xv):
        """Nodes of the virtual frame -> coordinates of the part (deformation of the layers in s)."""
        Xv = np.asarray(Xv, float)
        out = np.empty_like(Xv)
        tt = Xv[:, 2]
        key = np.round(tt / (1e-9 * self.b.size)).astype(np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        K = []
        for k in uk:
            r = self._core(k * 1e-9 * self.b.size)
            K.append(r if r is not None else (self.A0, self.c0, self.c1, self.B0))
        K = np.array(K)[inv.ravel()]                       # (a, c0', c1', b) per node
        s = Xv[:, 0].copy()
        x0 = np.array([self.A0, self.c0, self.c1, self.B0])
        sn = s.copy()
        for j in range(3):                                 # piecewise affine map [A0, c0, c1, B0]
            m = (s >= x0[j] - 1e-300) & (s <= x0[j + 1]) if j else (s <= x0[1])
            if j == 2:
                m = s >= x0[2]
            u = (s[m] - x0[j]) / (x0[j + 1] - x0[j])
            sn[m] = K[m, j] + u * (K[m, j + 1] - K[m, j])
        s = sn
        out = s[:, None] * self.e + Xv[:, 1:2] * self.ew + (self.t0 + tt)[:, None] * self.d
        return out

    def display(self, arc_step_deg=3.0):
        """Display surface of the swept part (nodes, triangles, volume)."""
        n = max(8, int(math.ceil(self.L / (self.b.size / 60.0))))
        extra = sorted(set(self.breaks) | {round(k / n, 12) for k in range(1, n)})
        nodes, tri, _ = solid_surface(self.alt, arc_step_deg, extra_breaks=extra)
        X = self.to_real(nodes)
        x = X[tri]
        vol = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)
        if vol < 0:
            tri = tri[:, [0, 2, 1]]
        return X, tri, abs(vol)

    def cylinders(self):
        """Cylindrical faces of the equivalent sweep, in the coordinates of the part."""
        return [{**c, "C": self.to_real(np.array([c["C"]]))[0].tolist(), "A": self.d.tolist()}
                for c in cylinders(self.alt)]


_RESWEEP_CACHE = {}


def resweep(src):
    """Equivalent sweep (cached: the source is often examined again several times)."""
    import json
    try:
        key = json.dumps({k: src.get(k) for k in ("sketch", "feature", "datums", "cuts", "sizing", "element_size",
                                                  "n_plan", "n_path", "n_u", "n_v", "h_u", "h_v", "h_w", "rs_mode")},
                         sort_keys=True, default=str)
    except (TypeError, ValueError):
        return _resweep(src)
    if key not in _RESWEEP_CACHE:
        if len(_RESWEEP_CACHE) > 32:
            _RESWEEP_CACHE.clear()
        _RESWEEP_CACHE[key] = _resweep(src)
    r = _RESWEEP_CACHE[key]
    if r is not None:                                  # up-to-date mesh settings (not part of the key)
        for tgt in ([r.alt] if isinstance(r, Resweep) else [r.A.alt, r.srcB]):
            for k in _SWEEP_KEYS:
                if k in src:
                    tgt[k] = src[k]
                else:
                    tgt.pop(k, None)
    return r


def _resweep(src):
    """Extruded part whose pockets are all extruded along the same direction d of the sketch plane (hole on a
    side face) and whose profile is monotonic along d: equivalent sweep along d (Resweep), or a split sweep, or
    None.
    """
    try:
        b = _Base(src)
    except SketchError:
        return None
    cuts = active_cuts(src)
    if b.rev or not cuts or any(c.get("op", "extrude") != "extrude" for c in cuts):
        return None
    frames, d = [], None
    for c in cuts:
        fr = datum_frame(src, c.get("plane", "XY"))
        if abs(fr.N[b.iw]) > 1e-9:
            return None
        if d is None:
            d = -fr.N
        elif abs(abs(float(fr.N @ d)) - 1.0) > 1e-9:
            return None
        frames.append(fr)
    d = _unit(d)
    if len(b.a["regions"]) == 1 and not b.a["regions"][0]["holes"]:
        try:
            r = Resweep(src, b, d, cuts, frames)
            if r.check():
                if src.get("rs_mode", "split") in ("split", "free"):
                    lat = _lateral_split(src, b, d, cuts, frames, r)
                    if lat is not None:
                        return lat
                return r
            if src.get("rs_mode", "split") in ("split", "free"):
                # non-monotonic profile: pocket strip only (cuts parallel to d, conforming mesh)
                lat = _lateral_split(src, b, d, cuts, frames, r, force=True)
                if lat is not None:
                    return lat
        except (SketchError, ValueError, ZeroDivisionError):
            pass
    try:
        return _split_resweep(src, b, d, cuts, frames)
    except (SketchError, ValueError, ZeroDivisionError):
        return None


def clip_profile(entities, p, n):
    """Part of the profile on the side (x - p).n >= 0 of the line through p with normal n (u, v): entities
    (lines, arcs, circles) of its outline, or None if empty.
    """
    from .partition import arrangement, face_point
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    prof = [e for e in entities if not e.get("construction") and not e.get("partition")]
    size = sk.analyze(prof)["size"]
    t = np.array([-n[1], n[0]])
    cut = {"type": "line", "p1": (p - 4 * size * t).tolist(), "p2": (p + 4 * size * t).tolist(), "partition": True}
    faces, edges, _ = arrangement(prof + [cut])
    sel = [f for f in faces if float((face_point(f, edges) - p) @ n) > 0]
    if not sel:
        return None
    use = {}
    for f in sel:
        for cyc in [f.loop] + list(f.holes):
            for k, _ in cyc:
                use[k] = use.get(k, 0) + 1
    out = []
    for k, cnt in use.items():
        if cnt != 1:
            continue
        c = edges[k][0]
        if c.kind == "line":
            out.append({"type": "line", "p1": c.start.tolist(), "p2": c.end.tolist()})
        elif c.closed:
            out.append({"type": "circle", "c": c.c.tolist(), "r": float(c.r)})
        else:
            out.append({"type": "arc", "p1": c.start.tolist(), "pm": c.points([0.5])[0].tolist(), "p2": c.end.tolist()})
    return out


class SplitSweep:
    """Side pocket on a part whose profile is not monotonic along the direction d of the pocket, or that widens a
    lot beside the pocket: the part is cut by a plane perpendicular to d beyond the bottom of the pockets and / or
    by planes parallel to d on either side of the pocket zone; the slice of the pockets is swept along d
    (Resweep), the rest along the original extrusion; the two meshes are joined by a Tie constraint internal to
    the part (nodes of the slice tied to the faces of the rest on the cutting planes).
    planes: [(3D normal, value)] of the cutting planes (x.n = value).
    """

    def __init__(self, src, b, d, planes, A, srcB, what=""):
        """Store the slice sweep A, the source of the rest srcB and the cutting planes."""
        self.src, self.b, self.d, self.planes, self.A, self.srcB = src, b, d, planes, A, srcB
        self.ts = next((v for n, v in planes if abs(abs(float(n @ d)) - 1) < 1e-9), None)
        self.label = A.label + " near the pockets (tied to the rest of the part)"
        self.what = what

    def _on_plane(self, X):
        """Mask of the points X on one of the cutting planes."""
        X = np.asarray(X)
        m = np.zeros(len(X), bool)
        for n, v in self.planes:
            m |= np.abs(X @ n - v) <= 1e-7 * self.b.size
        return m

    def display(self, arc_step_deg=3.0):
        """Display surface of both pieces (inner cut faces removed)."""
        Xa, Ta, va = self.A.display(arc_step_deg)
        Xb, Tb, vb = sk.display_surface(self.srcB, arc_step_deg)
        Ta = Ta[~self._on_plane(Xa)[Ta].all(axis=1)]                 # cut faces (inner) removed
        Tb = Tb[~self._on_plane(Xb)[Tb].all(axis=1)]
        return np.vstack([Xa, Xb]), np.vstack([Ta, Tb + len(Xa)]), va + vb

    def cylinders(self):
        """Cylindrical faces of the slice."""
        return self.A.cylinders()


def split_region(entities, halfplanes):
    """Profile cut by lines: (entities of part A = intersection of the half-planes (x - p).n > 0, entities of the
    rest B), each None if empty. halfplanes: [(p (u, v), n (u, v))].
    """
    from .partition import arrangement, face_point
    prof = [e for e in entities if not e.get("construction") and not e.get("partition")]
    size = sk.analyze(prof)["size"]
    lines = []
    for p, n in halfplanes:
        p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
        t = np.array([-n[1], n[0]])
        lines.append({"type": "line", "p1": (p - 4 * size * t).tolist(), "p2": (p + 4 * size * t).tolist(),
                      "partition": True})
    faces, edges, _ = arrangement(prof + lines)

    def inA(f):
        """Is the face f in part A (all half-planes)?"""
        q = face_point(f, edges)
        return all(float((q - np.asarray(p, float)) @ np.asarray(n, float)) > 0 for p, n in halfplanes)

    def boundary(sel):
        """Outline entities of a set of faces (merged collinear lines), or None."""
        if not sel:
            return None
        use = {}
        for f in sel:
            for cyc in [f.loop] + list(f.holes):
                for k, _ in cyc:
                    use[k] = use.get(k, 0) + 1
        out = []
        for k, cnt in use.items():
            if cnt != 1:
                continue
            c = edges[k][0]
            if c.kind == "line":
                out.append({"type": "line", "p1": c.start.tolist(), "p2": c.end.tolist()})
            elif c.closed:
                out.append({"type": "circle", "c": c.c.tolist(), "r": float(c.r)})
            else:
                out.append({"type": "arc", "p1": c.start.tolist(), "pm": c.points([0.5])[0].tolist(),
                            "p2": c.end.tolist()})
        return _merge_collinear(out, size)
    A = [f for f in faces if inA(f)]
    B = [f for f in faces if not inA(f)]
    return boundary(A), boundary(B)


def _merge_collinear(ents, size):
    """End-to-end aligned line segments merged (cuts by lines crossing the rest)."""
    tol = 1e-9 * size
    lines = [e for e in ents if e["type"] == "line"]
    other = [e for e in ents if e["type"] != "line"]
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(len(lines)):
                if i == j:
                    continue
                a, b = lines[i], lines[j]
                if np.linalg.norm(np.subtract(a["p2"], b["p1"])) <= tol:
                    d1 = np.subtract(a["p2"], a["p1"]); d2 = np.subtract(b["p2"], b["p1"])
                    if abs(d1[0] * d2[1] - d1[1] * d2[0]) <= 1e-9 * np.linalg.norm(d1) * np.linalg.norm(d2) \
                            and float(d1 @ d2) > 0:
                        # vertex shared by another entity (corner of an arc): not merged
                        if any(np.linalg.norm(np.subtract(o.get("p1", [np.inf] * 2), a["p2"])) <= tol or
                               np.linalg.norm(np.subtract(o.get("p2", [np.inf] * 2), a["p2"])) <= tol
                               for o in other + [x for k, x in enumerate(lines) if k not in (i, j)]):
                            continue
                        lines[i] = {"type": "line", "p1": a["p1"], "p2": b["p2"]}
                        del lines[j]
                        changed = True
                        break
            if changed:
                break
    return lines + other


def _stretch(A):
    """Widening (or narrowing) of the profile on either side of the pocket zone along the sweep A: (left,
    right), ratio max width / start width of the strip (or the inverse, >= 1), the pocket zone [c0, c1] being
    assumed fixed.
    """
    w0 = (A.c0 - A.A0, A.B0 - A.c1)
    rl, rr = 1.0, 1.0
    tol = 1e-7 * A.L
    for tt in np.linspace(tol, A.L - tol, 101):
        ab = A._ab(A.t0 + tt)
        if ab is None:
            continue
        wl, wr = A.c0 - ab[0], ab[1] - A.c1
        if w0[0] > 0 and wl > 0:
            rl = max(rl, wl / w0[0], w0[0] / wl)
        if w0[1] > 0 and wr > 0:
            rr = max(rr, wr / w0[1], w0[1] / wr)
    return rl, rr


STRETCH_MAX = 1.4                                         # beyond: lateral cut beside the pocket


def _lateral_split(src, b, d, cuts, frames, A, ts=None, force=False):
    """Cut(s) parallel to d on either side of the pocket zone when the section widens (or narrows) a lot beside
    it (chamfer, draft): the slice stays little deformed, the rest is extruded normally (conforming mesh on these
    cuts). force: cuts on both sides (pocket strip only swept along d - profile non-monotonic outside the strip).
    SplitSweep, or None if useless / impossible.
    """
    if force:
        rl = rr = 2.0 * STRETCH_MAX
    else:
        rl, rr = _stretch(A)
    if max(rl, rr) <= STRETCH_MAX:
        return None
    h = float(sk.sizes3(src, b.a)[0])
    e2 = np.array([A.e[b.iu], A.e[b.iv]])
    d2 = np.array([d[b.iu], d[b.iv]])
    S0, S1 = A._S
    for g in (2.0 * h, 3.0 * h, 1.0 * h):
        hp, planes = [], []
        if ts is not None:
            hp.append((d2 * ts, -d2)); planes.append((d, ts))
        if rl > STRETCH_MAX and S0 - g > A.A0 + 0.5 * h:
            hp.append((e2 * (S0 - g), e2)); planes.append((A.e, S0 - g))
        if rr > STRETCH_MAX and S1 + g < A.B0 - 0.5 * h:
            hp.append((e2 * (S1 + g), -e2)); planes.append((A.e, S1 + g))
        if len(planes) == (1 if ts is not None else 0):
            return None
        try:
            ents_a, ents_b = split_region(b.entities, hp)
        except SketchError:
            continue
        if not ents_a or not ents_b:
            continue
        srcA = {**src, "sketch": {**src["sketch"], "entities": ents_a}}
        try:
            bA = _Base(srcA)
            if len(bA.a["regions"]) != 1 or bA.a["regions"][0]["holes"]:
                continue
            A2 = Resweep(srcA, bA, d, cuts, frames)
            if not A2.check() or (not force and max(_stretch(A2)) > max(rl, rr)):
                continue
        except (SketchError, ValueError, ZeroDivisionError):
            continue
        srcB = {k: v for k, v in src.items() if k not in FEATURE_KEYS and k not in
                ("edge_seeds", "path_cuts", "path_seeds", "path_seed", "edge_bias", "path_bias")}
        srcB["sketch"] = {**src["sketch"], "entities": ents_b}
        srcB.update(sizing="size", element_size=h)
        return SplitSweep(src, b, d, planes, A2, srcB, what="lateral")
    return None


def _split_resweep(src, b, d, cuts, frames):
    """Split of the part into a pocket slice (swept along d) + rest (extrusion), or None."""
    P = b.to3d(np.vstack(b.polys))
    tq = P @ d
    t0, t1 = float(tq.min()), float(tq.max())
    pmax = t0
    for c, fr in zip(cuts, frames):
        if c.get("extent", "blind") not in ("blind", "symmetric"):
            return None                                     # through pocket: no slice
        dirv = _cut_dir(c, fr)
        lo, hi = _extent(c, float(fr.O @ d), 1.0 if dirv @ d > 0 else -1.0)
        pmax = max(pmax, hi)
    h = float(sk.sizes3(src, b.a)[0])
    L = t1 - t0
    for margin in (max(2.0 * h, 0.1 * (pmax - t0)), max(1.0 * h, 0.05 * (pmax - t0)), 0.5 * h):
        ts = pmax + margin
        if ts >= t1 - 0.5 * h:
            continue
        # cutting plane in the sketch plane: point and normal (u, v)
        d2 = np.array([d[b.iu], d[b.iv]])
        p2 = d2 * ts                                          # d unit vector in the plane: x.d = ts
        ents_a = clip_profile(b.entities, p2, -d2)
        ents_b = clip_profile(b.entities, p2, d2)
        if not ents_a or not ents_b:
            continue
        srcA = {**src, "sketch": {**src["sketch"], "entities": ents_a}}
        try:
            bA = _Base(srcA)
            if len(bA.a["regions"]) != 1 or bA.a["regions"][0]["holes"]:
                continue
            A = Resweep(srcA, bA, d, cuts, frames)
            if not A.check():
                continue
        except (SketchError, ValueError, ZeroDivisionError):
            continue
        if src.get("rs_mode", "split") in ("split", "free"):
            lat = _lateral_split(src, b, d, cuts, frames, A, ts)
            if lat is not None:
                return lat
        srcB = {k: v for k, v in src.items() if k not in FEATURE_KEYS and k not in
                ("edge_seeds", "path_cuts", "path_seeds", "path_seed", "edge_bias", "path_bias")}
        srcB["sketch"] = {**src["sketch"], "entities": ents_b}
        srcB.update(sizing="size", element_size=h)
        _ = L
        return SplitSweep(src, b, d, [(d, ts)], A, srcB)
    return None


TIE_SLAVE, TIE_MASTER = "__tie_slave__", "__tie_master__"


def with_seeds(region_src, seeds):
    """Source of a meshing region (equivalent sweep) with its line seeds (rs_seeds[region])."""
    out = dict(region_src)
    for k in ("edge_seeds", "path_seed", "path_seeds", "edge_bias", "path_bias"):
        if seeds and seeds.get(k):
            out[k] = seeds[k]
    return out


def resweep_regions(src):
    """Meshing regions of a part with a side pocket: [(name, source of the region, virtual coordinates -> part)]
    - "A": sweep along the pocket (virtual frame), "B": rest of the part (cut); None otherwise.
    """
    try:
        if not active_cuts(src) or not prepare(src)["general"]:
            return None
    except SketchError:
        return None
    r = resweep(src)
    if r is None:
        return None
    rs = src.get("rs_seeds") or {}
    if isinstance(r, SplitSweep):
        return [("A", with_seeds(r.A.alt, rs.get("A")), r.A.to_real), ("B", with_seeds(r.srcB, rs.get("B")), None)]
    return [("A", with_seeds(r.alt, rs.get("A")), r.to_real)]


def split_build(src, r):
    """Mesh of a cut part (SplitSweep): pocket slice (Resweep) + rest (extrusion, mapped with automatic
    partitions if needed, otherwise free); node sets of the internal Tie.
    """
    perp = any(abs(abs(float(n @ r.d)) - 1) < 1e-9 for n, _ in r.planes)
    from . import progress
    with progress.scope(0.0, 0.5):
        Xa, Ba, wa = resweep_build(src, r.A, tensor=perp)
    progress.report(0.55)
    sB = with_seeds(r.srcB, (src.get("rs_seeds") or {}).get("B"))
    sB.pop("mesh_auto", None)
    sB = _conform_rest(r, Xa, sB)                       # conforming join on the cuts parallel to the pocket
    msg = ""
    from scipy.spatial import cKDTree
    ia_ = np.nonzero(r._on_plane(Xa))[0]
    tree_a = cKDTree(Xa[ia_]) if ia_.size else None

    def common(Xb_):
        """Number of nodes of Xb_ on the cutting planes that coincide with nodes of the slice."""
        if tree_a is None:
            return 0
        ib_ = np.nonzero(r._on_plane(Xb_))[0]
        return int(np.isfinite(tree_a.query(Xb_[ib_], distance_upper_bound=1e-6 * r.b.size)[0]).sum()) \
            if ib_.size else 0
    used = sB
    try:
        Xb, Bb, wb = sk._build(sB)
        if src.get("rs_partition") and (sB.get("edge_points") or sB.get("path_fracs")):
            # direct mesh that does not honour the imposed positions: attempt with partitions
            from .partition import auto_partition
            try:
                new, how = auto_partition(sB["sketch"]["entities"])
                if how is not None:
                    sC = {**sB, "sketch": {**sB["sketch"], "entities": new}}
                    Xc, Bc, wc = sk._build(sC)
                    if common(Xc) > common(Xb):
                        Xb, Bb, wb, used = Xc, Bc, wc, sC
            except SketchError:
                pass
    except SketchError as exc:
        if not src.get("rs_partition") and not src.get("mesh_auto"):
            raise SketchError(f"{exc} — rest of the part (beyond the side pockets): use Smart partition (Mesh "
                              "tab) or the free mesh") from None
        try:
            if not src.get("rs_partition"):
                raise SketchError("partitions only on request")
            from .partition import auto_partition
            new, how = auto_partition(sB["sketch"]["entities"])
            if how is None:
                raise SketchError("no partition")
            used = {**sB, "sketch": {**sB["sketch"], "entities": new}}
            Xb, Bb, wb = sk._build(used)
        except SketchError:
            used = {**sB, "mesh_type": "free"}
            Xb, Bb, wb = sk._build(used)
            msg = " (rest: free swept mesh)"
    r.used_B = used
    progress.report(0.9)
    na = len(Xa)
    # nodes common to both meshes on the cutting planes: merged (continuous mesh); the other nodes of the cuts
    # are tied (Tie)
    from scipy.spatial import cKDTree
    ia = np.nonzero(r._on_plane(Xa))[0]
    ib = np.nonzero(r._on_plane(Xb))[0]
    remap = na + np.arange(len(Xb))
    merged_a = np.zeros(0, np.int64)
    if ia.size and ib.size:
        dist, j = cKDTree(Xa[ia]).query(Xb[ib], distance_upper_bound=1e-6 * r.b.size)
        ok = np.isfinite(dist)
        remap[ib[ok]] = ia[j[ok]]
        merged_a = np.unique(ia[j[ok]])
    keep = remap >= na
    remap[keep] = na + np.arange(int(keep.sum()))
    nodes = np.vstack([Xa, Xb[keep]])
    byt = {}
    for et, c in Ba:
        byt.setdefault(et, []).append(c)
    for et, c in Bb:
        byt.setdefault(et, []).append(remap[c])
    blocks = [(et, np.vstack(cs)) for et, cs in byt.items()]
    slave = np.setdiff1d(ia, merged_a)
    master = np.unique(remap[ib])
    nmerged = int(merged_a.size)
    w = [x for x in wa if not x.startswith("pocket on a side face")] + wb
    where = (f"at {r.ts * 1e3:.4g} mm from the origin along the pocket axis" if r.ts is not None else "") + \
        (" and " if r.ts is not None and r.what == "lateral" else "") + \
        ("beside the pockets (the part widens there: cut to avoid stretched elements)" if r.what == "lateral" else "")
    conf = f"{nmerged} common nodes (continuous mesh)" + (f", {slave.size} tied nodes" if slave.size else "")
    w.append(f"pocket on a side face: part swept along {r.label}{msg} — interface {where}: {conf}; other "
             "choices: 'Side pocket' option of the Mesh dialog (single sweep, free mesh)")
    if not slave.size:
        return nodes, blocks, w, {}
    return nodes, blocks, w, {TIE_SLAVE: slave, TIE_MASTER: master}


_CONFORM_CACHE = {}


def conformed_rest(src):
    """Source of the rest of a cut part (SplitSweep) with the positions matched to the slice (preview of the
    seeds); None if the part is not cut or if the slice cannot be meshed.
    """
    import json
    r = resweep(src)
    if not isinstance(r, SplitSweep):
        return None
    try:
        key = json.dumps(src, sort_keys=True, default=str)
    except (TypeError, ValueError):
        key = None
    if key is not None and key in _CONFORM_CACHE:
        return _CONFORM_CACHE[key]
    try:
        Xa = resweep_build(src, r.A, tensor=any(abs(abs(float(n @ r.d)) - 1) < 1e-9 for n, _ in r.planes))[0]
        sB = with_seeds(r.srcB, (src.get("rs_seeds") or {}).get("B"))
        out = _conform_rest(r, Xa, sB)
    except SketchError:
        out = None
    if key is not None:
        if len(_CONFORM_CACHE) > 16:
            _CONFORM_CACHE.clear()
        _CONFORM_CACHE[key] = out
    return out


def _conform_rest(r, Xa, sB):
    """Settings of the rest of the part so that its mesh coincides with that of the slice: cuts parallel to the
    axis of the pocket entirely, perpendicular cut along its boundary (the section of the slice carries the
    pattern of the pocket, the rest a grid: interior tied by Tie). Layers of the extrusion at the heights of the
    nodes of the slice (path_fracs), nodes of the cut lines of the profile at the positions of those of the slice
    (edge_points).
    """
    b = r.b
    tol = 1e-6 * b.size
    ew = np.eye(3)[b.iw]
    pts, fr = {}, set()
    ents = sB["sketch"]["entities"]
    wl, wh = min(0.0, b.D), max(0.0, b.D)
    for n, v in r.planes:
        ia = np.abs(Xa @ n - v) <= tol
        if not ia.any():
            continue
        X = Xa[ia]
        if abs(float(n @ r.d)) > 1e-9:                    # cut perpendicular to the pocket: only the boundary of the
            se = X @ r.A.e                                # section of the slice can coincide (boundary lines)
            side = (np.abs(se - se.min()) <= tol) | (np.abs(se - se.max()) <= tol)
            fr |= {round(float(x @ ew) / b.D, 9) for x in X[side]}
            X = X[(np.abs(X @ ew - wl) <= tol) | (np.abs(X @ ew - wh) <= tol)]
        else:
            fr |= {round(float(x @ ew) / b.D, 9) for x in X}
        uv = X[:, [b.iu, b.iv]]
        for k, e in enumerate(ents):
            if e["type"] != "line" or e.get("construction"):
                continue
            P = b.to3d(np.array([e["p1"], e["p2"]], float)) if hasattr(b, "to3d") else None
            if P is None or (np.abs(P @ n - v) > tol).any():
                continue
            p1, p2 = np.asarray(e["p1"], float), np.asarray(e["p2"], float)
            dd = p2 - p1
            f = (uv - p1) @ dd / float(dd @ dd)
            f = f[(f > -1e-7) & (f < 1 + 1e-7)]
            pts[str(k)] = sorted({round(float(x), 9) for x in f} | {0.0, 1.0})
    out = dict(sB)
    if fr:
        f = sorted(fr | {0.0, 1.0})
        if f[0] >= 0.0 and f[-1] <= 1.0:
            out["path_fracs"] = f
            out.pop("path_seed", None); out.pop("path_bias", None)
    if pts:
        out["edge_points"] = pts
    return out


def tensor_partition(alt):
    """"Grid" partitions of the section of an equivalent sweep (virtual frame: rectangle) around the circular
    imprints of the pockets: square around each circle (O-grid, inner circle cut as well), sides of the square
    extended up to the boundary of the section. The opposite sides of the section then have the same divisions
    (conforming join with an extrusion). Entities with partitions, or None (non-circular imprint, circles too
    close to the boundary or to each other).
    """
    try:
        pa = prepare(alt)
    except SketchError:
        return None
    ents = alt["sketch"]["entities"]
    lo, hi = sk.sketch_bounds([e for e in ents if not e.get("construction")])
    imp = [e for e in pa["entities"] if e.get("imprint") or e.get("pocket")]
    if not imp or any(e["type"] != "circle" for e in imp):
        return None
    boxes = []
    for e in imp:
        c, r = np.asarray(e["c"], float), float(e["r"])
        dmin = float(min(c[0] - lo[0], hi[0] - c[0], c[1] - lo[1], hi[1] - c[1]))
        if dmin <= 1.15 * r:
            return None
        a = min(1.45 * r, r + 0.6 * (dmin - r))
        boxes.append((c, r, a))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ci, _, ai), (cj, _, aj) = boxes[i], boxes[j]
            if abs(ci[0] - cj[0]) < ai + aj and abs(ci[1] - cj[1]) < ai + aj:
                return None
    P = {"partition": True, "auto": True}
    lines = []

    def L(p, q):
        """Append an automatic partition line from p to q."""
        lines.append({"type": "line", "p1": [float(p[0]), float(p[1])], "p2": [float(q[0]), float(q[1])], **P})
    xs = sorted({float(c[0] + k * a) for c, _, a in boxes for k in (-1, 1)})
    ys = sorted({float(c[1] + k * a) for c, _, a in boxes for k in (-1, 1)})
    for x in xs:                                         # sides of the squares extended up to the boundary
        L((x, lo[1]), (x, hi[1]))
    for y in ys:
        L((lo[0], y), (hi[0], y))
    for c, r, a in boxes:                                # O-grid: diagonals, inner square
        b = 0.5 * r
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            q = c + r * np.sqrt(0.5) * np.array([sx, sy])
            L(c + a * np.array([sx, sy]), q)
            L(c + b * np.array([sx, sy]), q)
        for (x0, y0), (x1, y1) in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
            L(c + b * np.array([x0, y0]), c + b * np.array([x1, y1]))
    keep = [e for e in ents if not (e.get("partition") and e.get("auto"))]
    return keep + lines


def resweep_build(src, r, tensor=False):
    """Mesh by the equivalent sweep: mapped (with automatic Smart partition if needed), otherwise free swept;
    nodes brought back into the frame of the part (layers deformed along the profile). tensor: grid partitions
    first (section joined to an extrusion by a cut perpendicular to the pocket).
    """
    alt = with_seeds(r.alt, (src.get("rs_seeds") or {}).get("A"))
    mtype = alt.get("mesh_type", "structured")
    msg = f"pocket on a side face: part swept along {r.label} for the mesh"
    a2 = {k: v for k, v in alt.items() if k != "mesh_auto"}

    def run(s_):
        """Mesh the virtual source s_ and map it to the part (SketchError on inverted elements)."""
        n, b, w = sk._build(s_)
        X = r.to_real(n)
        for et, conn in b:
            v = sk.hex_volumes(X, conn) if et == "C3D8R" else sk.tet_volumes(X, conn) if et == "C3D4" else None
            if v is not None and (v <= 0).any():
                raise SketchError("swept mesh along the pockets: inverted elements")
        r.used_src = s_                                  # source actually meshed (partitions: display)
        return X, b, w
    if mtype in ("structured", "perturbed"):
        try:
            if tensor and src.get("rs_partition"):
                new = tensor_partition(a2)
                if new is not None:
                    try:
                        X, b, w = run({**a2, "sketch": {**a2["sketch"], "entities": new},
                                       "transition_fixed_boundary": True})
                        return X, b, w + [msg + " (Smart partition, grid around the pockets)"]
                    except SketchError:
                        pass
            X, b, w = run(a2)
        except SketchError as exc:
            if not src.get("rs_partition"):                # partitions only on request (Smart partition)
                if not src.get("mesh_auto"):
                    raise SketchError(f"{exc} — pocket on a side face: use Smart partition (Mesh tab) or the "
                                      "free mesh") from None
                X, b, w = run({**a2, "mesh_type": "free"})
                return X, b, w + [msg + " — mapped mesh impossible without partitions, free swept mesh"]
            new, nbad = smart_partition_cuts(a2)
            try:
                if nbad != 0:
                    raise SketchError("no partition")
                X, b, w = run({**a2, "sketch": {**a2["sketch"], "entities": new}})
                msg += " (Smart partition)"
            except SketchError:
                if not src.get("mesh_auto"):
                    raise SketchError("pocket on a side face: no valid partition found — use the free mesh") \
                        from None
                X, b, w = run({**a2, "mesh_type": "free"})
                msg += " — mapped mesh impossible, free swept mesh"
    else:
        X, b, w = run(a2)
    return X, b, w + [msg]


def sweep_breaks(prep) -> list:
    """Fractions of the sweep at the limits of the pockets."""
    out = set()
    for im in prep["imprints"]:
        for a, b in im["ranges"]:
            for f in (a, b):
                if 1e-9 < f < 1 - 1e-9:
                    out.add(round(f, 12))
    return sorted(out)


def removed(prep, centroids, fmid):
    """Mask (layers, cells) of the elements removed by the partial pockets."""
    drop = np.zeros((len(fmid), len(centroids)), bool)
    for im in prep["imprints"]:
        inside = sk.points_in_polygons(centroids, im["polys"])
        if not inside.any():
            continue
        lay = np.zeros(len(fmid), bool)
        for a, b in im["ranges"]:
            lay |= (fmid > a) & (fmid < b)
        drop[np.ix_(lay, inside)] = True
    return drop


def _plain(ents):
    """Entities without the partition / imprint / auto flags."""
    return [{k: v for k, v in e.items() if k not in ("partition", "imprint", "auto")} for e in ents]


def bad_faces_cuts(src) -> int:
    """Faces of the imprinted profile (pockets included, empty faces excluded) that do not have 4 sides."""
    from .partition import arrangement, _face_sides, face_point
    prep = prepare(src)
    faces, edges, _ = arrangement(prep["entities"])
    if prep["skip"] is not None:
        faces = [f for f in faces if not prep["skip"](face_point(f, edges))]
    return sum(1 for f in faces if f.holes or len(_face_sides(f, edges)) != 4)


def smart_partition_cuts(src):
    """"Smart partition" of a part with pockets: partitions of the profile around the outlines of the pockets
    (treated as holes) and inside each outline (O-grid of a disc...). Returns (entities of the base sketch with
    the automatic partitions, faces left without 4 sides).
    """
    from .partition import smart_partition, is_partition
    keep = [e for e in src["sketch"]["entities"] if not (is_partition(e) and e.get("auto"))]
    s0 = {**src, "sketch": {**src["sketch"], "entities": keep}}
    prep = prepare(s0)
    b = prep["base"]
    curves = [sk.Curve.from_entity(e) for e in b.profile]
    extra = [e for e in prep["entities"][len(keep):] if e.get("pocket")]     # holes (through pockets)
    groups = {}
    for e in prep["entities"][len(keep):]:
        if e.get("imprint"):
            groups.setdefault(e["imprint"], []).append(e)
    inner = []
    for name, ents in groups.items():
        plain = _plain(ents)
        try:
            ia = sk.analyze(plain)
        except SketchError:
            continue
        P = np.vstack([sk.discretize_loop(L, ia["size"] / 200.0) for L in ia["loops"]])
        if sk.points_in_polygons(P, b.polys).all() and not _crosses(plain, curves, 10 * b.tol):
            extra += plain                                    # inner outline: hole for the profile
        inner.append(plain)
    try:
        lines_a = [e for e in smart_partition(keep + extra) if is_partition(e) and e.get("auto")]
    except SketchError:
        lines_a = []
    for plain in inner:
        try:
            lines_a += [e for e in smart_partition(plain) if is_partition(e) and e.get("auto")]
        except SketchError:
            continue
    lines_b = _extend_lines(b, [e for ents in groups.values() for e in _plain(ents)] + [e for e in extra
                                                                                     if e.get("pocket")])
    from .partition import auto_partition
    pe = prep["entities"]
    res, how = auto_partition(pe, skip=prep["skip"],
                              patterns=[pe + lines_a, pe + lines_b, pe + lines_a + lines_b])
    if how is None:
        return keep, -1
    return keep + [e for e in res if is_partition(e) and e.get("auto")], 0


def _extend_lines(b, ents):
    """Straight sides of the pocket outlines extended up to the boundary of the material (or up to the outline
    of another pocket): grid of rectangular pockets, notches, shoulders.
    """
    from .partition import _ray_hit, _line, _dedupe
    polys = list(b.polys)
    try:
        ia = sk.analyze([e for e in ents if not e.get("construction")])
        polys += [sk.discretize_loop(L, b.size / 2000.0) for L in ia["loops"]]
    except SketchError:
        pass
    out = []
    for e in ents:
        if e["type"] != "line":
            continue
        p1, p2 = np.asarray(e["p1"], float), np.asarray(e["p2"], float)
        d = p2 - p1
        L = float(np.linalg.norm(d))
        if L <= b.tol:
            continue
        d /= L
        for p, dd in ((p2, d), (p1, -d)):
            q = p + 1e-6 * b.size * dd
            if not sk.points_in_polygons(q[None], b.polys)[0]:
                continue
            hit = _ray_hit(p, dd, polys, tmin=1e-6 * b.size)
            if hit is not None:
                out.append(_line(p, hit[1]))
    return _dedupe(out, b.size)


# --------------------------------------------------------------------------
# Display surface
# --------------------------------------------------------------------------
def solid_surface(src, arc_step_deg: float = 3.0, extra_breaks=()):
    """Closed surface of the part with its pockets: (nodes (N, 3), triangles (M, 3) oriented outwards, volume).
    Compatible pockets: exact computation without Gmsh; general pockets: OpenCASCADE (Gmsh).
    """
    prep = prepare(src)
    if prep["general"]:
        r = resweep(src)
        if r is not None:                                   # side pocket: sweep along another axis
            return r.display(arc_step_deg)
        return occ_display(src)
    b = prep["base"]
    if not prep["conform"] and not extra_breaks:
        return sk.display_surface({"sketch": {"entities": prep["entities"]}, "feature": b.feature})
    from .partition import arrangement, conforming_triangulation, face_point
    faces, edges, V = arrangement(prep["entities"])
    if prep["skip"] is not None:
        faces = [f for f in faces if not prep["skip"](face_point(f, edges))]
    if not faces:
        raise SketchError("the pockets remove the whole part")
    hb = b.size / 60.0
    step = math.radians(arc_step_deg)
    pts = []
    for c, _, _ in edges:
        n = max(1, int(round(c.length() / hb))) if c.kind == "line" else \
            max(math.ceil(abs(c.sweep) / step - 1e-9), int(round(c.length() / hb)), 1)
        pts.append(c.points(np.linspace(0.0, 1.0, n + 1)))
    P, tri, _, _ = conforming_triangulation(faces, edges, pts, b.size / 12.0)
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    br = sweep_breaks(prep)
    if b.rev:
        n = max(1, math.ceil(b.A / step - 1e-9))
        fr = np.unique(np.round(np.concatenate([np.linspace(0, 1, n + 1), br]), 12))
    else:
        fr = np.unique(np.round(np.array([0.0, 1.0] + br + list(extra_breaks)), 12))
    nl = len(fr) - 1
    fmid = 0.5 * (fr[:-1] + fr[1:])
    present = ~removed(prep, P[tri].mean(axis=1), fmid)
    nodes, idx = sk._layers(P, b.plane, b.feature, nl, 1e-9 * b.size, fr)
    full = b.rev and abs(b.A - 2 * math.pi) < 1e-9
    faces3, owners = [], []                      # (triangles), (layer, triangle) of the present prism
    for k in range(nl + 1):
        if full and k == nl:
            continue
        below = present[k - 1] if k > 0 else (present[nl - 1] if full else np.zeros(len(tri), bool))
        above = present[k] if k < nl else np.zeros(len(tri), bool)
        m = np.nonzero(below != above)[0]
        if m.size:
            faces3.append(idx[k][tri[m]])
            kk = np.where(above[m], k, (k - 1) % nl)
            owners.append(np.column_stack([kk, m]))
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    own = np.tile(np.arange(len(tri)), 3)
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    first = np.zeros(cnt.size, np.int64); first[1:] = np.cumsum(cnt)[:-1]
    i1 = order[first]
    i2 = np.where(cnt == 2, order[np.minimum(first + 1, len(order) - 1)], -1)
    E = e[i1]; t1 = own[i1]; t2 = np.where(i2 >= 0, own[np.maximum(i2, 0)], -1)
    for j in range(nl):
        pa = present[j, t1]
        pb = np.where(t2 >= 0, present[j, np.maximum(t2, 0)], False)
        m = np.nonzero(pa != pb)[0]
        if not m.size:
            continue
        a_, b_ = E[m, 0], E[m, 1]
        lo_, hi_ = idx[j], idx[j + 1]
        tow = np.where(pa[m], t1[m], t2[m])
        faces3 += [np.column_stack([lo_[a_], lo_[b_], hi_[b_]]), np.column_stack([lo_[a_], hi_[b_], hi_[a_]])]
        o = np.column_stack([np.full(m.size, j), tow])
        owners += [o, o]
    if not faces3:
        raise SketchError("the pockets remove the whole part")
    T = np.vstack(faces3); O = np.vstack(owners)
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T, O = T[good], O[good]
    X = nodes[T]
    nrm = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    ok = np.linalg.norm(nrm, axis=1) > 1e-14 * b.size ** 2
    T, O, X, nrm = T[ok], O[ok], X[ok], nrm[ok]
    pc = 0.5 * (nodes[idx[O[:, 0]][np.arange(len(O))[:, None], tri[O[:, 1]]]].mean(axis=1)
                + nodes[idx[O[:, 0] + 1][np.arange(len(O))[:, None], tri[O[:, 1]]]].mean(axis=1))
    flip = np.einsum("ij,ij->i", nrm, X.mean(axis=1) - pc) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    x = nodes[T]
    vol = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)
    used, inv2 = np.unique(T, return_inverse=True)
    return nodes[used], inv2.reshape(T.shape), abs(vol)


def pick_face(nodes, tri, P, M, W, H, cx, cy, cam, place, cylinders=()):
    """Face of the surface (local nodes nodes, placed P) under the pixel (cx, cy): {"point", "normal" (outward,
    turned towards the camera), "cyl" (cylinder of the part if the point is on a cylindrical face)}, or None.
    """
    hom = np.hstack([P, np.ones((P.shape[0], 1))]) @ M.T
    w = hom[:, 3:4].copy(); w[np.abs(w) < 1e-300] = 1e-300
    ndc = hom[:, :3] / w
    xq = (ndc[:, 0] + 1.0) * 0.5 * W
    yq = (1.0 - ndc[:, 1]) * 0.5 * H
    a, b, c = (np.column_stack([xq[tri[:, k]], yq[tri[:, k]]]) for k in range(3))
    v0, v1 = b - a, c - a
    v2 = np.array([cx, cy]) - a
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    l1 = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / den
    l0 = 1.0 - l1 - l2
    hit = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
    if not hit.any():
        return None
    z = l0 * ndc[tri[:, 0], 2] + l1 * ndc[tri[:, 1], 2] + l2 * ndc[tri[:, 2], 2]
    z = np.where(hit, z, np.inf)
    t = int(np.argmin(z))
    X = nodes[tri[t]]
    p = l0[t] * X[0] + l1[t] * X[1] + l2[t] * X[2]
    n = np.cross(X[1] - X[0], X[2] - X[0])
    n = n / max(np.linalg.norm(n), 1e-300)
    size = float(np.linalg.norm(np.ptp(nodes, axis=0))) or 1.0
    G = place(np.array([p, p + 1e-3 * size * n]))
    if float((G[1] - G[0]) @ (cam - G[0])) < 0:
        n = -n
    res = {"point": p.tolist(), "normal": n.tolist(), "cyl": None}
    for cy_ in cylinders:
        C, A, R = np.asarray(cy_["C"], float), np.asarray(cy_["A"], float), float(cy_["R"])
        A = A / np.linalg.norm(A)
        rel = p - C
        rad = rel - (rel @ A) * A
        nr = rad / max(np.linalg.norm(rad), 1e-300)
        if abs(np.linalg.norm(rad) - R) <= 2e-3 * size and abs(float(n @ nr)) > 0.9:
            q = C + (rel @ A) * A + R * rad / max(np.linalg.norm(rad), 1e-300)
            res.update(point=q.tolist(), normal=(rad / np.linalg.norm(rad)).tolist(), cyl=dict(cy_))
            break
    return res


# --------------------------------------------------------------------------
# Reference geometry for the sketch of a pocket
# --------------------------------------------------------------------------
def plane_reference(src, fr: Frame, exclude=None) -> list:
    """Outlines of the part in the plane fr (u, v entities of the plane, "reference"): exact profile for planes
    parallel to the sketch plane (extrusion) or containing the axis (revolution), otherwise section of the
    surface. exclude: name of the pocket being edited (ignored).
    """
    s2 = dict(src)
    s2["cuts"] = [c for c in (src.get("cuts") or []) if c.get("name") != exclude]
    try:
        b = _Base(s2)
    except SketchError:
        return []
    out = []
    try:
        imps = imprints(s2)[0]
    except SketchError:
        imps = []
    if not b.rev and abs(abs(fr.N[b.iw]) - 1.0) < 1e-9:
        ents = b.profile + _plain([e for im in imps for e in im["ents"]])
        out = _map_entities(ents, lambda P: fr.to2d(b.to3d(P)))
    elif b.rev and abs(float(fr.N @ b.ax)) < 1e-9 and abs(float((b.p1 - fr.O) @ fr.N)) <= b.tol:
        perp = fr.U - (fr.U @ b.ax) * b.ax
        if np.linalg.norm(perp) < 1e-9:
            perp = fr.V - (fr.V @ b.ax) * b.ax
        perp = _unit(perp)
        ents = b.profile + _plain([e for im in imps if im["kind"] != "axial_circles" for e in im["ents"]])
        for sgn in (1.0, -1.0):
            r = sgn * perp
            th = math.atan2(r @ b.B0, r @ b.R0) % (2 * math.pi)
            if b.A < 2 * math.pi - 1e-9 and th > b.A + 1e-9:
                continue
            out += _map_entities(ents, lambda P, th=th: fr.to2d(b.p1 + rotate(b.to3d(P) - b.p1, b.ax, th)))
    else:
        try:
            nodes, tri, _ = solid_surface(s2)
        except (SketchError, RuntimeError):
            return []
        out = section_lines(nodes, tri, fr, b.size)
    for e in out:
        e["reference"] = True
        e.pop("partition", None)
    return out


def section_lines(nodes, tri, fr: Frame, size):
    """Segments of the section of the surface by the plane (and edges of the faces lying in the plane)."""
    d = fr.dist(nodes)
    tol = 1e-7 * size
    on = np.abs(d) <= tol
    segs = []
    cop = on[tri].all(axis=1)
    if cop.any():
        t = tri[cop]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        u, cnt = np.unique(e, axis=0, return_counts=True)
        for a, b_ in u[cnt == 1]:
            segs.append((nodes[a], nodes[b_]))
    rest = tri[~cop]
    for t in rest:
        dd = d[t]
        pts = []
        for i in range(3):
            a, b_ = t[i], t[(i + 1) % 3]
            da, db = dd[i], dd[(i + 1) % 3]
            if abs(da) <= tol and abs(db) <= tol:          # edge in the plane
                segs.append((nodes[a], nodes[b_]))
                pts = []
                break
            if abs(da) <= tol:
                pts.append(nodes[a])
            elif (da > tol and db < -tol) or (da < -tol and db > tol):
                pts.append(nodes[a] + da / (da - db) * (nodes[b_] - nodes[a]))
        if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > tol:
            segs.append((pts[0], pts[1]))
    out = []
    seen = set()
    for p, q in segs:
        P = fr.to2d(np.array([p, q]))
        k = tuple(sorted([tuple(np.round(P[0] / tol).astype(np.int64)), tuple(np.round(P[1] / tol).astype(np.int64))]))
        if k in seen:
            continue
        seen.add(k)
        out.append({"type": "line", "p1": P[0].tolist(), "p2": P[1].tolist()})
    return out


def part_axis_in_plane(src, fr: Frame):
    """Revolution axis of the part in the plane fr ({"p1", "p2"} in u, v), or None if it is not in it."""
    try:
        b = _Base(src)
    except SketchError:
        return None
    if not b.rev or abs(float(fr.N @ b.ax)) > 1e-9 or abs(float((b.p1 - fr.O) @ fr.N)) > b.tol:
        return None
    Q = fr.to2d(np.array([b.p1, b.p1 + b.ax * b.size]))
    d = Q[1] - Q[0]
    return {"p1": Q[0].tolist(), "p2": (Q[0] + d / np.linalg.norm(d)).tolist()}


def default_reverse(src, fr: Frame) -> bool:
    """Direction of a new extruded pocket: towards the material (reverse if the part is on the +N side of the
    plane).
    """
    try:
        lo, hi = _Base(src).bbox()
    except SketchError:
        return False
    c = 0.5 * (lo + hi)
    return float((c - fr.O) @ fr.N) > 0


# --------------------------------------------------------------------------
# OpenCASCADE (Gmsh): general pockets
# --------------------------------------------------------------------------
def _occ_surfaces(occ, regions, to3d, tol):
    """OpenCASCADE plane surfaces of the regions (outer loop and holes), points shared within tol."""
    pts = {}

    def point(p):
        """OCC point of a sketch point (shared within the tolerance)."""
        X = to3d(np.array([p], float))[0]
        key = tuple(np.round(X / tol).astype(np.int64))
        if key not in pts:
            pts[key] = occ.addPoint(float(X[0]), float(X[1]), float(X[2]))
        return pts[key]

    def loop(L):
        """OCC curve loop of a sketch loop (arcs split into pieces of at most 120 degrees)."""
        tags = []
        for c in L:
            if c.kind == "line":
                tags.append(occ.addLine(point(c.start), point(c.end)))
                continue
            npc = max(1, math.ceil(abs(c.sweep) / (math.pi * 2 / 3)))
            cen = point(c.c)
            for k in range(npc):
                s, e = c.points(k / npc)[0], c.points((k + 1) / npc)[0]
                tags.append(occ.addCircleArc(point(s), cen, point(e)))
        return occ.addCurveLoop(tags)
    return [occ.addPlaneSurface([loop(r["outer"])] + [loop(h) for h in r["holes"]]) for r in regions]


def _vols(dimtags):
    """3D entities of a list of dimension tags."""
    return [(3, t) for d, t in dimtags if d == 3]


def occ_volumes(gmsh, src):
    """OpenCASCADE volumes of the part (sweep of the profile, then pockets removed); returns the tags."""
    occ = gmsh.model.occ
    b = _Base(src)
    tol = 1e-9 * b.size
    surfs = _occ_surfaces(occ, b.a["regions"], b.to3d, tol)
    if not b.rev:
        d = np.zeros(3); d[b.iw] = b.D
        base = _vols(occ.extrude([(2, s) for s in surfs], *map(float, d)))
    else:
        base = _vols(occ.revolve([(2, s) for s in surfs], *map(float, b.p1), *map(float, b.ax), b.A))
    lo, hi = b.bbox()
    tools = []
    for cut in active_cuts(src):
        fr = datum_frame(src, cut.get("plane", "XY"))
        a = cut_profile(cut)
        big = 4.0 * (float(np.linalg.norm(hi - lo)) + float(np.linalg.norm(fr.O - 0.5 * (lo + hi)))) + 1e-6
        if cut.get("op", "extrude") == "extrude":
            dirv = _cut_dir(cut, fr)
            lo_, hi_ = _extent(cut, 0.0, 1.0)
            lo_, hi_ = max(lo_, -big), min(hi_, big)
            shift = lo_ * dirv

            def to3d(P, shift=shift, fr=fr):
                """Pocket sketch coordinates -> 3D, shifted to the start of the extent."""
                return fr.to3d(P) + shift
            ss = _occ_surfaces(occ, a["regions"], to3d, tol)
            v = (hi_ - lo_) * dirv
            tools += _vols(occ.extrude([(2, s) for s in ss], *map(float, v)))
        else:
            q1, ac = cut_axis3d(cut, fr)
            alpha = math.radians(float(cut.get("angle", 360.0)))
            if cut.get("reverse"):
                ac = -ac
            ss = _occ_surfaces(occ, a["regions"], fr.to3d, tol)
            tools += _vols(occ.revolve([(2, s) for s in ss], *map(float, q1), *map(float, ac), alpha))
    if tools:
        out, _ = occ.cut(base, tools)
        base = _vols(out)
    occ.synchronize()
    if not base:
        raise SketchError("the pockets remove the whole part")
    return [t for _, t in base]


def occ_display(src):
    """Display surface by OpenCASCADE: (nodes, triangles, volume)."""
    from .cad import _gmsh
    try:
        gmsh = _gmsh()
    except RuntimeError:
        raise SketchError("pocket not parallel to the extrusion (or not coaxial with the revolution): "
                          "Gmsh is required to build this geometry (pip install gmsh)") from None
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cobra_features")
        vols = occ_volumes(gmsh, src)
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])) or 1.0
        gmsh.option.setNumber("Mesh.MeshSizeMax", diag / 25.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.model.mesh.generate(2)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(coords, float).reshape(-1, 3)
        tags = np.asarray(tags, np.int64)
        lut = np.full(tags.max() + 1, -1, np.int64); lut[tags] = np.arange(tags.size)
        faces = {abs(t) for v in vols for _, t in gmsh.model.getBoundary([(3, v)], oriented=False, recursive=False)}
        tris = []
        for f in sorted(faces):
            etypes, _, enodes = gmsh.model.mesh.getElements(2, f)
            tris += [lut[np.asarray(en, np.int64)].reshape(-1, 3) for et, en in zip(etypes, enodes) if int(et) == 2]
        vol = float(sum(gmsh.model.occ.getMass(3, v) for v in vols))
    finally:
        gmsh.finalize()
    if not tris:
        raise SketchError("empty geometry")
    T = np.vstack(tris)
    used, inv = np.unique(T, return_inverse=True)
    return coords[used], inv.reshape(T.shape), vol


def occ_mesh(src, h, elem):
    """Free 3D mesh (Gmsh) of the part with its pockets: (nodes, [(type, connectivity)])."""
    from .cad import _gmsh, _generate, _compact as cad_compact
    try:
        gmsh = _gmsh()
    except RuntimeError:
        raise SketchError("pocket not parallel to the extrusion (or not coaxial with the revolution): the free 3D "
                          "mesh requires Gmsh (pip install gmsh)") from None
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cobra_features")
        vols = occ_volumes(gmsh, src)
        coords, elems_of = _generate(gmsh, h, 0.5, True, elem)
        conn = np.concatenate([elems_of(v) for v in vols])
    finally:
        gmsh.finalize()
    if conn.shape[0] == 0:
        raise SketchError("empty free 3D mesh (element size too large?)")
    return cad_compact(coords, conn, elem)

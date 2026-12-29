"""Swept mesh ("sweep") of CAD volumes: structured hexahedra for extruded volumes and solids of revolution.

An imported volume (STEP, IGES, BREP) is analysed:
  - extrusion (right prism): two opposite planar faces, translated from each other, planar or cylindrical
    side faces parallel to the direction, volume = area x length;
  - revolution: coaxial circular edges; section by a half-plane containing the axis (full revolution) or
    planar end face containing the axis (partial revolution); Pappus theorem checked (volume = angle x
    distance from the section centroid to the axis x area).
The source face (or the section) is converted into a sketch in its local frame (exact lines, arcs and
circles, other curves as polylines), meshed by the sketch mesher (structured: O-rings around the holes, or
free), swept in layers, then placed back in the frame of the part. The resulting mesh is checked (total
volume and centre of mass compared with those of the CAD volume).

The core (analysis and construction) works on a neutral description of the volume (dictionaries, see
`describe_volume_gmsh`), so that it can be tested without Gmsh.
"""
from __future__ import annotations

import math

import numpy as np

from . import sketch as sk

PAR_TOL = 1e-6          # parallelism of normals / directions
VOL_TOL = 2e-4          # volume check (relative) of the detection


class SweepError(ValueError):
    """The volume cannot be meshed by sweeping (the message says why; use the free mesh)."""
    pass


# ------------------------------------------------------------------ neutral description
# body = {"volume": V, "com": (3,), "size": characteristic size,
#         "faces": [face], "circles": [(centre (3,), unit normal (3,), radius)]}
# face = {"tag": int, "type": "Plane" | "Cylinder" | ..., "area": A, "com": (3,),
#         "normal": (3,) (planar faces), "normals": (k, 3) sampled normals, "curves": [curve]}
# curve = {"type": "Line" | "Circle" | other, "pts": (m, 3) points along the curve (start ... end),
#          "closed": bool, "length": L}

def _unit(v):
    """Unit vector of v (v itself if zero)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _frame(n, prefer=None):
    """Right-handed orthonormal frame (e1, e2, n); e1 close to prefer, or to a global axis if possible."""
    n = _unit(n)
    if prefer is not None:
        e1 = np.asarray(prefer, float) - np.dot(prefer, n) * n
        if np.linalg.norm(e1) > 1e-6:
            e1 = _unit(e1)
            return e1, np.cross(n, e1), n
    k = int(np.argmin(np.abs(n)))
    g = np.zeros(3); g[k] = 1.0
    e1 = _unit(g - np.dot(g, n) * n)
    return e1, np.cross(n, e1), n


def detect_extrusion(body):
    """(source face, unit direction, length) of a right prism, otherwise None. The smallest (then lowest
    tag) source face is chosen when several pairs of faces qualify.
    """
    faces, V = body["faces"], float(body["volume"])
    size = float(body["size"])
    planar = [f for f in faces if f["type"] == "Plane" and f.get("normal") is not None]
    best = None
    for A in planar:
        nA = _unit(A["normal"])
        for B in planar:
            if B is A or abs(abs(np.dot(nA, _unit(B["normal"]))) - 1) > PAR_TOL:
                continue
            if abs(A["area"] - B["area"]) > 1e-5 * max(A["area"], 1e-300):
                continue
            dv = np.asarray(B["com"], float) - np.asarray(A["com"], float)
            L = float(np.dot(dv, nA))
            if abs(L) < 1e-9 * size:
                continue
            d = nA * math.copysign(1.0, L)
            L = abs(L)
            if np.linalg.norm(dv - L * d) > 1e-6 * size:          # translation along the normal
                continue
            if abs(V - A["area"] * L) > VOL_TOL * V:
                continue
            ok = True
            for F in faces:                                     # side faces parallel to d
                if F is A or F is B:
                    continue
                N = np.atleast_2d(F.get("normals", np.zeros((0, 3))))
                if N.size == 0 or np.max(np.abs(N @ d)) > 1e-5:      # plane, cylinder, extrusion surface...
                    ok = False
                    break
            if ok and (best is None or A["area"] < best[0]["area"] or
                       (A["area"] == best[0]["area"] and A["tag"] < best[0]["tag"])):
                best = (A, d, L)
    return best


def detect_axis(body):
    """Common axis of the circular edges (point, unit direction), otherwise None."""
    circ = body.get("circles", [])
    if not circ:
        return None
    size = float(body["size"])
    c0, a0, _ = circ[0]
    a0 = _unit(a0)
    for c, a, _ in circ[1:]:
        if abs(abs(np.dot(_unit(a), a0)) - 1) > 1e-5:
            return None
        w = np.asarray(c, float) - np.asarray(c0, float)
        if np.linalg.norm(np.cross(w, a0)) > 1e-6 * size:
            return None
    return np.asarray(c0, float), a0


def _dist_to_axis(p, axis):
    """Distance from the point p to the axis (point, unit direction)."""
    o, a = axis
    w = np.asarray(p, float) - o
    return float(np.linalg.norm(w - np.dot(w, a) * a))


def detect_revolution_caps(body, axis):
    """Partial revolution: two planar faces containing the axis -> (source face, angle in radians) or None."""
    o, a = axis
    size = float(body["size"])
    caps = [f for f in body["faces"] if f["type"] == "Plane" and f.get("normal") is not None
            and abs(np.dot(_unit(f["normal"]), a)) < 1e-6 and abs(np.dot(np.asarray(f["com"]) - o, _unit(f["normal"]))) < 1e-6 * size]
    if len(caps) != 2:
        return None
    A, B = caps
    # half-planes of the faces: radial directions of their centres
    rA = np.asarray(A["com"]) - o; rA = _unit(rA - np.dot(rA, a) * a)
    rB = np.asarray(B["com"]) - o; rB = _unit(rB - np.dot(rB, a) * a)
    ang = math.atan2(float(np.dot(np.cross(rA, rB), a)), float(np.dot(rA, rB)))
    if ang <= 0:
        ang += 2 * math.pi
    # direction from A to B or from B to A: the one containing the centre of mass of the volume
    rc = np.asarray(body["com"]) - o; rc = rc - np.dot(rc, a) * a
    if np.linalg.norm(rc) > 1e-9 * size:
        phi = math.atan2(float(np.dot(np.cross(rA, _unit(rc)), a)), float(np.dot(rA, _unit(rc))))
        if phi < 0:
            phi += 2 * math.pi
        if phi > ang:                                           # the volume is on the other side
            ang = 2 * math.pi - ang
    return A, ang


def pappus_ok(body, section_area, section_com, axis, angle):
    """True if the Pappus theorem holds within VOL_TOL: V = angle x distance(section centroid, axis) x area."""
    r = _dist_to_axis(section_com, axis)
    V = float(body["volume"])
    return abs(V - angle * r * section_area) <= VOL_TOL * V


# ------------------------------------------------------------------ face -> sketch
def _circle_3d(p1, p2, p3):
    """Centre, unit normal and radius of the circle through three 3D points (None if aligned)."""
    a, b = p2 - p1, p3 - p1
    n = np.cross(a, b)
    nn = float(np.dot(n, n))
    if nn <= 0:
        return None
    c = p1 + (np.dot(b, b) * np.cross(n, a) + np.dot(a, a) * np.cross(b, n)) / (2.0 * nn)
    return c, n / math.sqrt(nn), float(np.linalg.norm(p1 - c))


def curves_to_entities(curves, origin, e1, e2, h):
    """3D curves of a planar face -> sketch entities (u, v) in the frame (origin, e1, e2)."""
    to2 = lambda P: np.column_stack([(np.atleast_2d(P) - origin) @ e1, (np.atleast_2d(P) - origin) @ e2])  # noqa: E731
    ents = []
    for c in curves:
        P = np.asarray(c["pts"], float)
        if len(P) < 2 or c.get("length", 1.0) <= 0:
            continue
        uv = to2(P)
        if c["type"] == "Line":
            ents.append({"type": "line", "p1": uv[0].tolist(), "p2": uv[-1].tolist()})
        elif c["type"] == "Circle" and len(P) >= 3:
            if c.get("closed"):
                k = len(P)
                res = _circle_3d(P[0], P[k // 3], P[(2 * k) // 3])
                if res is None:
                    raise SweepError("degenerate circle in the CAD face")
                ctr, _, r = res
                ents.append({"type": "circle", "c": to2(ctr)[0].tolist(), "r": r})
            else:
                ents.append({"type": "arc", "p1": uv[0].tolist(), "pm": uv[len(uv) // 2].tolist(),
                             "p2": uv[-1].tolist()})
        else:                                                   # ellipse, B-spline...: polyline
            if c.get("closed"):
                uv = np.vstack([uv, uv[:1]])
            for k in range(len(uv) - 1):
                if np.linalg.norm(uv[k + 1] - uv[k]) > 0:
                    ents.append({"type": "line", "p1": uv[k].tolist(), "p2": uv[k + 1].tolist()})
    if not ents:
        raise SweepError("empty profile")
    return ents


# ------------------------------------------------------------------ construction
def plan_sweep(body, section_fn=None):
    """Analysis of the volume -> sweep plan:
    {"kind": "extrude", "curves", "origin", "e1", "e2", "n", "length"} or
    {"kind": "revolve", "curves": [...], "origin", "axis", "er", "angle"}; SweepError if it cannot be swept.
    section_fn(axis, er): curves of the section by the half-plane (axis, radial direction er) and (area,
    centroid) of that section (provided by the CAD adapter), for a full revolution.
    """
    ext = detect_extrusion(body)
    if ext is not None:
        A, d, L = ext
        # axis 1 of the local frame: longest straight edge of the face (edges aligned with the structured
        # grid)
        lines = [c for c in A["curves"] if c["type"] == "Line" and len(c["pts"]) >= 2]
        prefer = None
        if lines:
            c = max(lines, key=lambda c: np.linalg.norm(c["pts"][-1] - c["pts"][0]))
            prefer = np.asarray(c["pts"][-1], float) - np.asarray(c["pts"][0], float)
        elif abs(d[0]) < 0.9:
            prefer = [1.0, 0.0, 0.0]
        else:
            prefer = [0.0, 1.0, 0.0]
        e1, e2, n = _frame(d, prefer=prefer)
        return {"kind": "extrude", "curves": A["curves"], "origin": np.asarray(A["com"], float), "e1": e1,
                "e2": e2, "n": n, "length": L}
    axis = detect_axis(body)
    if axis is None:
        raise SweepError("the volume is neither an extrusion nor a solid of revolution (no common axis of "
                         "its circular edges) — use the free mesh")
    o, a = axis
    caps = detect_revolution_caps(body, axis)
    if caps is not None:
        A, ang = caps
        er = np.asarray(A["com"]) - o
        er = _unit(er - np.dot(er, a) * a)
        if not pappus_ok(body, A["area"], A["com"], axis, ang):
            raise SweepError("partial revolution not confirmed (Pappus volume check) — use the free mesh")
        return {"kind": "revolve", "curves": A["curves"], "origin": o, "axis": a, "er": er, "angle": ang}
    if section_fn is None:
        raise SweepError("solid of revolution: meridian section not available")
    rc = np.asarray(body["com"], float) - o
    rc = rc - np.dot(rc, a) * a
    er = _unit(rc) if np.linalg.norm(rc) > 1e-6 * body["size"] else _frame(a)[0]
    curves, area, com = section_fn(axis, er)
    if not curves or not pappus_ok(body, area, com, axis, 2 * math.pi):
        raise SweepError("solid of revolution not confirmed (Pappus volume check) — use the free mesh")
    return {"kind": "revolve", "curves": curves, "origin": o, "axis": a, "er": er, "angle": 2 * math.pi}


def build_from_plan(plan, body, h, element="C3D8R", profile_mesh="structured", n_layers=None):
    """Mesh of a sweep plan -> (nodes (N, 3), [(type, connectivity)], warnings). The profile is meshed and
    swept by the sketch mesher, placed back in the part frame (the orientation giving the right centre of
    mass is kept), then checked against the CAD volume and centre of mass.
    """
    if plan["kind"] == "extrude":
        o, e1, e2, n = plan["origin"], plan["e1"], plan["e2"], plan["n"]
        ents = curves_to_entities(plan["curves"], o, e1, e2, h)
        feature = {"type": "extrude", "direction": "z", "depth": float(plan["length"])}
        frames = [(e1, e2, n)]
    else:
        o, a, er = plan["origin"], plan["axis"], plan["er"]
        ents = curves_to_entities(plan["curves"], o, er, a, h)    # u: distance to the axis, v: axial position
        uv = np.array([p for e in ents for k in ("p1", "p2", "c") if k in e for p in [e[k]]])
        if uv.size and uv[:, 0].min() < -1e-9 * body["size"]:
            raise SweepError("the meridian section crosses the axis")
        if uv.size and uv[:, 0].min() <= 1e-9 * body["size"] and element == "C3D8R":
            element = "hybrid"                                  # hexahedra flattened on the axis -> tetrahedra
        feature = {"type": "revolve", "plane": "XY", "axis": {"p1": [0.0, 0.0], "p2": [0.0, 1.0]},
                   "angle": math.degrees(plan["angle"])}
        et = np.cross(er, a)
        frames = [(er, a, et), (er, a, -et)]                    # direction of rotation: decided by the centre of mass
    src = {"source": "sketch", "sketch": {"entities": ents}, "feature": feature, "element": element,
           "mesh_type": profile_mesh, "sizing": "size", "element_size": float(h)}
    if n_layers:
        src.update(sizing="count", n_plan=max(1, int(round(_extent(ents) / h))), n_path=int(n_layers))
    try:
        nodes_l, blocks, warns = sk.build(src)
    except sk.SketchError as exc:
        raise SweepError(f"profile mesh: {exc}") from None
    best = None
    for X, Y, Z in frames:
        nodes = o[None] + nodes_l[:, 0:1] * X[None] + nodes_l[:, 1:2] * Y[None] + nodes_l[:, 2:3] * Z[None]
        com = _mesh_com(nodes, blocks)
        err = float(np.linalg.norm(com - np.asarray(body["com"], float)))
        if best is None or err < best[0]:
            best = (err, nodes)
    err, nodes = best
    from .model import fix_orientation                          # left-handed frame: inverted elements
    blocks = [(et, fix_orientation(nodes, et, c)[0]) if et in ("C3D8R", "C3D4") else (et, c) for et, c in blocks]
    vol = _mesh_volume(nodes, blocks)
    V = float(body["volume"])
    if err > 2e-3 * body["size"]:
        raise SweepError(f"swept mesh misplaced (centre of mass {err:.3g} m from the CAD volume's)")
    if abs(vol - V) > 0.03 * V:
        raise SweepError(f"swept mesh volume {vol:.6g} m³ differs from the CAD volume {V:.6g} m³")
    kind = "extrusion" if plan["kind"] == "extrude" else f"revolution {math.degrees(plan['angle']):.0f}°"
    ne = sum(c.shape[0] for _, c in blocks)
    warns = list(warns) + [f"swept mesh ({kind}, {profile_mesh} profile): {ne} elements, volume "
                           f"{vol / V:.4f} × CAD"]
    return nodes, blocks, warns


def _extent(ents):
    """Largest extent of the end points of the sketch entities."""
    P = np.array([p for e in ents for k in ("p1", "p2") if k in e for p in [e[k]]] or [[0.0, 0.0]])
    return float(np.max(np.ptp(P, axis=0))) if len(P) > 1 else 1.0


def _mesh_volume(nodes, blocks):
    """Total volume of the mesh blocks."""
    from .model import exact_volumes
    return float(sum(np.abs(exact_volumes(nodes, et, c)).sum() for et, c in blocks))


def _mesh_com(nodes, blocks):
    """Centre of mass (uniform density) of the mesh blocks."""
    from .model import exact_volumes
    num, den = np.zeros(3), 0.0
    for et, c in blocks:
        v = np.abs(exact_volumes(nodes, et, c))
        num += (nodes[c].mean(axis=1) * v[:, None]).sum(axis=0)
        den += v.sum()
    return num / max(den, 1e-300)


def sweep_mesh(body, h, element="C3D8R", profile_mesh="structured", section_fn=None, n_layers=None):
    """Volume described by `body` -> (nodes, blocks, warnings); SweepError if it cannot be swept."""
    return build_from_plan(plan_sweep(body, section_fn), body, h, element, profile_mesh, n_layers)


# ------------------------------------------------------------------ Gmsh adapter (OpenCASCADE)
def _curve_desc(gmsh, c, h):
    """Neutral description of a Gmsh curve: type, sampled points, closed flag, length."""
    typ = gmsh.model.getType(1, c)
    lo, hi = gmsh.model.getParametrizationBounds(1, c)
    u0, u1 = float(lo[0]), float(hi[0])
    try:
        length = float(gmsh.model.occ.getMass(1, c))
    except Exception:  # noqa: BLE001
        length = 0.0
    if typ in ("Line",):
        m = 2
    elif typ == "Circle":
        m = 7
    else:
        m = max(9, 2 * int(math.ceil(length / max(h, 1e-300))) + 1)
    u = np.linspace(u0, u1, m)
    P = np.asarray(gmsh.model.getValue(1, c, u.tolist()), float).reshape(-1, 3)
    closed = bool(np.linalg.norm(P[0] - P[-1]) <= 1e-9 * max(length, 1e-300))
    return {"type": typ, "pts": P, "closed": closed, "length": length}


def _face_desc(gmsh, f, h):
    """Neutral description of a Gmsh face: type, area, centre, sampled normals, boundary curves."""
    typ = gmsh.model.getType(2, f)
    area = float(gmsh.model.occ.getMass(2, f))
    com = np.asarray(gmsh.model.occ.getCenterOfMass(2, f), float)
    lo, hi = gmsh.model.getParametrizationBounds(2, f)
    uv = [(lo[0] + (hi[0] - lo[0]) * s, lo[1] + (hi[1] - lo[1]) * t) for s in (0.2, 0.5, 0.8) for t in (0.2, 0.5, 0.8)]
    N = np.asarray(gmsh.model.getNormal(f, [x for p in uv for x in p]), float).reshape(-1, 3)
    curves = [_curve_desc(gmsh, abs(t), h) for _, t in gmsh.model.getBoundary([(2, f)], combined=False,
                                                                              oriented=False, recursive=False)]
    return {"tag": f, "type": typ, "area": area, "com": com, "normal": N[4] if typ == "Plane" else None,
            "normals": N, "curves": curves}


def describe_volume_gmsh(gmsh, v, h):
    """Neutral description of a volume of the current Gmsh model (after synchronize)."""
    faces = [abs(t) for _, t in gmsh.model.getBoundary([(3, v)], combined=False, oriented=False, recursive=False)]
    fd = [_face_desc(gmsh, f, h) for f in faces]
    circles, seen = [], set()
    for F in fd:
        for c in F["curves"]:
            if c["type"] != "Circle" or len(c["pts"]) < 3:
                continue
            P = c["pts"]
            res = _circle_3d(P[0], P[len(P) // 3], P[(2 * len(P)) // 3])
            if res is None:
                continue
            key = tuple(np.round(np.r_[res[0], res[2]] / max(h, 1e-300), 3))
            if key not in seen:
                seen.add(key)
                circles.append(res)
    V = float(gmsh.model.occ.getMass(3, v))
    com = np.asarray(gmsh.model.occ.getCenterOfMass(3, v), float)
    bb = gmsh.model.getBoundingBox(3, v)
    size = float(np.linalg.norm(np.array(bb[3:]) - np.array(bb[:3])))
    return {"volume": V, "com": com, "size": size, "faces": fd, "circles": circles}


def _gmsh_section(gmsh, v, h, size):
    """Section function by a half-plane containing the axis (full revolution)."""
    def section(axis, er):
        """Curves, area and centroid of the intersection of the volume with the half-plane (axis, er)."""
        o, a = axis
        big = 4.0 * size
        P = [o - big * a, o + big * a, o + big * a + big * er, o - big * a + big * er]
        pts = [gmsh.model.occ.addPoint(*map(float, p)) for p in P]
        lines = [gmsh.model.occ.addLine(pts[k], pts[(k + 1) % 4]) for k in range(4)]
        loop = gmsh.model.occ.addCurveLoop(lines)
        s = gmsh.model.occ.addPlaneSurface([loop])
        out, _ = gmsh.model.occ.intersect([(3, v)], [(2, s)], removeObject=False, removeTool=True)
        gmsh.model.occ.synchronize()
        surfs = [t for d, t in out if d == 2]
        curves, area, num = [], 0.0, np.zeros(3)
        for t in surfs:
            F = _face_desc(gmsh, t, h)
            curves += F["curves"]
            area += F["area"]
            num += F["area"] * F["com"]
        return curves, area, num / max(area, 1e-300)
    return section


def sweep_mesh_cad(path, mesh_size, volume=None, element="C3D8R", profile_mesh="structured", n_layers=None):
    """Swept mesh of the volume(s) of a CAD file -> list [(name, nodes, blocks, warnings)]."""
    from pathlib import Path
    from .cad import _gmsh, _load
    path = Path(path)
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        vols = _load(gmsh, path, merge=False)
        if volume is not None:
            vols = [v for v in vols if v == volume]
        out = []
        for v in vols:
            try:
                body = describe_volume_gmsh(gmsh, v, float(mesh_size))
            except Exception as exc:  # noqa: BLE001 (Gmsh API / unexpected geometry)
                raise SweepError(f"{path.name}, volume {v}: CAD analysis failed ({exc}) — use the free mesh") from None
            try:
                nodes, blocks, warns = sweep_mesh(body, float(mesh_size), element, profile_mesh,
                                                  _gmsh_section(gmsh, v, float(mesh_size), body["size"]), n_layers)
            except SweepError as exc:
                raise SweepError(f"{path.name}, volume {v}: {exc}") from None
            out.append((f"{path.stem}-vol{v}", nodes, blocks, warns))
    finally:
        gmsh.finalize()
    if not out:
        raise SweepError(f"{path.name}: no volume")
    return out

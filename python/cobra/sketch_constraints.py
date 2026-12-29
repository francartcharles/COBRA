"""Sketch constraints (fixed points, horizontal / vertical lines, length, distance, radius and angle
dimensions) and their solver.

A constraint refers to points of entities by {"ent": index, "key": "p1" | "p2" | "c"} ("c": centre of a
circle or an arc):
    {"type": "fixed", "ref": ref, "at": [u, v]}                    point fixed at these coordinates
    {"type": "length", "ent": i, "value": L}                       length of a line
    {"type": "radius", "ent": i, "value": r}                       radius of an arc or a circle
    {"type": "distance" | "hdist" | "vdist", "refs": [ra, rb], "value": d}
                                                                    distance between two points (true,
                                                                    horizontal or vertical)
    {"type": "pl_dist", "refs": [ref], "ent": i, "value": d}       distance from a point to a line
                                                                    (supporting straight line)
    {"type": "ll_dist", "ents": [i, j], "value": d}                distance between two lines (made
                                                                    parallel)
    {"type": "angle", "ents": [i, j], "value": degrees}            angle between two lines
    {"type": "horizontal" | "vertical", "ent": i}                  horizontal / vertical line
Coincident points (common end points, arc centre placed on a vertex) are a single node of the solver.
Implicit constraints kept (option): horizontal and vertical lines, existing tangencies at the arc-line and
arc-arc junctions. Solution: minimum-norm Newton (least squares on the displacements) from the current
geometry; an over-constrained or inconsistent sketch is refused without modification.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .sketch import Curve, SketchError, sketch_bounds

DIM_KINDS = {"length": "Length", "radius": "Radius", "distance": "Distance",
             "hdist": "Horizontal distance", "vdist": "Vertical distance",
             "pl_dist": "Point-line distance", "ll_dist": "Distance between lines", "angle": "Angle"}
GEOM_KINDS = {"horizontal": "Horizontal", "vertical": "Vertical", "fixed": "Fixed point"}


def _line(entities, i):
    """End points (p1, p2) of the line entity i (SketchError if the entity is not a line)."""
    e = entities[i]
    if e["type"] != "line":
        raise SketchError("constraint: a line is expected")
    return np.asarray(e["p1"], float), np.asarray(e["p2"], float)


def _signed_angle(u, w):
    """Signed angle (radians) from the 2D vector u to w."""
    return math.atan2(u[0] * w[1] - u[1] * w[0], float(np.dot(u, w)))


def entity_point(e, key):
    """Point key ("p1", "p2" or "c" = centre) of an entity."""
    if key == "c":
        if e["type"] == "circle":
            return np.asarray(e["c"], float)
        return Curve.from_entity(e).c
    return np.asarray(e[key], float)


def entity_slots(e):
    """Point keys of an entity: line p1, p2; arc p1, p2, c; circle c."""
    if e["type"] == "line":
        return ["p1", "p2"]
    if e["type"] == "arc":
        return ["p1", "p2", "c"]
    return ["c"]


def refs_at(entities, p, tol):
    """References of the points closer than tol to p (end points first, then centres)."""
    p = np.asarray(p, float)
    out = []
    for i, e in enumerate(entities):
        for k in entity_slots(e):
            try:
                q = entity_point(e, k)
            except SketchError:
                continue
            d = float(np.linalg.norm(q - p))
            if d <= tol:
                out.append((d, k == "c", {"ent": i, "key": k}))
    out.sort(key=lambda t: (t[1], t[0]))
    return [r for _, _, r in out]


def measure(entities, c):
    """Current value of the dimensioned quantity of the constraint c."""
    t = c["type"]
    if t == "length":
        e = entities[c["ent"]]
        return float(np.linalg.norm(np.subtract(e["p2"], e["p1"])))
    if t == "radius":
        e = entities[c["ent"]]
        return float(e["r"]) if e["type"] == "circle" else Curve.from_entity(e).r
    if t in ("distance", "hdist", "vdist"):
        a, b = (entity_point(entities[r["ent"]], r["key"]) for r in c["refs"])
        d = b - a
        return float(np.linalg.norm(d)) if t == "distance" else abs(float(d[0] if t == "hdist" else d[1]))
    if t == "pl_dist":
        q = entity_point(entities[c["refs"][0]["ent"]], c["refs"][0]["key"])
        a, b = _line(entities, c["ent"])
        u = _unit(b - a)
        return abs(float(u[0] * (q - a)[1] - u[1] * (q - a)[0]))
    if t == "ll_dist":
        a, b = _line(entities, c["ents"][0])
        p1, p2 = _line(entities, c["ents"][1])
        u, m = _unit(b - a), 0.5 * (p1 + p2) - a
        return abs(float(u[0] * m[1] - u[1] * m[0]))
    if t == "angle":
        a, b = _line(entities, c["ents"][0])
        p1, p2 = _line(entities, c["ents"][1])
        return abs(math.degrees(_signed_angle(_unit(b - a), _unit(p2 - p1))))
    if t in ("fixed", "horizontal", "vertical"):
        return 0.0
    raise ValueError(t)


def _foot(a, b, q):
    """Foot of the perpendicular from q to the line (a, b)."""
    d = b - a
    return a + float(np.dot(q - a, d)) / max(float(np.dot(d, d)), 1e-300) * d


def helper_segments(entities, c):
    """Helper segments drawn for a dimension (dotted lines): list of (point, point)."""
    t = c["type"]
    if t in ("distance", "hdist", "vdist"):
        a, b = (entity_point(entities[r["ent"]], r["key"]) for r in c["refs"])
        if t == "hdist":
            b = np.array([b[0], a[1]])
        elif t == "vdist":
            b = np.array([a[0], b[1]])
        return [(a, b)]
    if t == "pl_dist":
        q = entity_point(entities[c["refs"][0]["ent"]], c["refs"][0]["key"])
        a, b = _line(entities, c["ent"])
        return [(q, _foot(a, b, q))]
    if t == "ll_dist":
        a, b = _line(entities, c["ents"][0])
        p1, p2 = _line(entities, c["ents"][1])
        m = 0.5 * (p1 + p2)
        return [(m, _foot(a, b, m))]
    if t == "angle":
        a, b = _line(entities, c["ents"][0])
        p1, p2 = _line(entities, c["ents"][1])
        return [(0.5 * (a + b), 0.5 * (p1 + p2))]
    return []


def label_position(entities, c):
    """Position of the label of a constraint in the sketch."""
    t = c["type"]
    if t == "fixed":
        return entity_point(entities[c["ref"]["ent"]], c["ref"]["key"])
    if t == "length":
        e = entities[c["ent"]]
        a, b = np.asarray(e["p1"], float), np.asarray(e["p2"], float)
        d = b - a
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-300)
        return 0.5 * (a + b) + 0.06 * np.linalg.norm(d) * n
    if t in ("horizontal", "vertical"):
        a, b = _line(entities, c["ent"])
        d = b - a
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-300)
        return 0.5 * (a + b) - 0.06 * np.linalg.norm(d) * n
    if t in ("pl_dist", "ll_dist", "angle"):
        seg = helper_segments(entities, c)[0]
        return 0.5 * (seg[0] + seg[1])
    if t == "radius":
        e = entities[c["ent"]]
        if e["type"] == "circle":
            return np.asarray(e["c"], float) + np.array([0.0, float(e["r"])]) * 0.5
        return np.asarray(e["pm"], float)
    a, b = (entity_point(entities[r["ent"]], r["key"]) for r in c["refs"])
    return 0.5 * (a + b)


def references(c):
    """Entities referenced by a constraint."""
    out = set()
    if "ent" in c:
        out.add(c["ent"])
    if "ents" in c:
        out |= set(c["ents"])
    if "ref" in c:
        out.add(c["ref"]["ent"])
    for r in c.get("refs", []):
        out.add(r["ent"])
    return out


def remap_after_delete(constraints, deleted):
    """Remove the constraints of the deleted entities and renumber the others."""
    deleted = sorted(set(deleted))

    def new(i):
        """New index of the entity i once the deleted entities are removed."""
        return i - sum(1 for d in deleted if d < i)
    out = []
    for c in constraints:
        if references(c) & set(deleted):
            continue
        c = copy.deepcopy(c)
        if "ent" in c:
            c["ent"] = new(c["ent"])
        if "ref" in c:
            c["ref"]["ent"] = new(c["ref"]["ent"])
        if "refs" in c:
            for r in c["refs"]:
                r["ent"] = new(r["ent"])
        if "ents" in c:
            c["ents"] = [new(i) for i in c["ents"]]
        out.append(c)
    return out


def _unit(v):
    """Unit vector of v (zero vector if v is zero)."""
    n = np.linalg.norm(v)
    return v / n if n > 1e-300 else v * 0.0


def solve(entities, constraints, implicit=True, pins=(), max_iter=60):
    """Geometry satisfying the constraints, closest to the current geometry.
    pins: [(ref, [u, v])] points imposed temporarily (dragging). Raises SketchError if impossible.
    """
    ents = copy.deepcopy(entities)
    if not ents:
        return ents
    lo, hi = sketch_bounds(ents)
    size = max(float(np.linalg.norm(hi - lo)), 1e-12)
    tol = 1e-9 * size
    slots, pos = [], []
    for i, e in enumerate(ents):
        for k in entity_slots(e):
            slots.append((i, k)); pos.append(entity_point(e, k))
    pos = np.array(pos)
    node_of, nodes = {}, []
    for s, p in zip(slots, pos):
        for n, q in enumerate(nodes):
            if abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol:
                node_of[s] = n
                break
        else:
            node_of[s] = len(nodes); nodes.append(p)
    nn = len(nodes)
    circles = [i for i, e in enumerate(ents) if e["type"] == "circle"]
    rad_of = {i: 2 * nn + k for k, i in enumerate(circles)}
    x0 = np.concatenate([np.array(nodes).ravel(), [float(ents[i]["r"]) for i in circles]])
    ccw = {i: Curve.from_entity(e).sweep > 0 for i, e in enumerate(ents) if e["type"] == "arc"}

    def P(x, i, k):
        """Coordinates (u, v) of the solver node of the point (i, k) in the unknown vector x."""
        n = node_of[(i, k)]
        return x[2 * n:2 * n + 2]

    def node_ref(r):
        """Solver node of a point reference."""
        return node_of[(r["ent"], r["key"])]

    res = []                                             # residual functions (in metres)
    for i, e in enumerate(ents):
        if e["type"] == "arc":
            res.append(lambda x, i=i: np.linalg.norm(P(x, i, "p1") - P(x, i, "c"))
                       - np.linalg.norm(P(x, i, "p2") - P(x, i, "c")))
    for c in constraints:
        t = c["type"]
        if t == "fixed":
            n = node_ref(c["ref"]); at = np.asarray(c["at"], float)
            res += [lambda x, n=n, at=at: x[2 * n] - at[0], lambda x, n=n, at=at: x[2 * n + 1] - at[1]]
        elif t == "length":
            i, v = c["ent"], float(c["value"])
            res.append(lambda x, i=i, v=v: np.linalg.norm(P(x, i, "p2") - P(x, i, "p1")) - v)
        elif t == "radius":
            i, v = c["ent"], float(c["value"])
            if ents[i]["type"] == "circle":
                res.append(lambda x, j=rad_of[i], v=v: x[j] - v)
            else:
                res.append(lambda x, i=i, v=v: 0.5 * (np.linalg.norm(P(x, i, "p1") - P(x, i, "c"))
                                                      + np.linalg.norm(P(x, i, "p2") - P(x, i, "c"))) - v)
        elif t in ("horizontal", "vertical"):
            k = 1 if t == "horizontal" else 0
            res.append(lambda x, i=c["ent"], k=k: P(x, i, "p2")[k] - P(x, i, "p1")[k])
        elif t == "pl_dist":
            nq, i, v = node_ref(c["refs"][0]), c["ent"], float(c["value"])

            def cr(x, nq=nq, i=i):
                """Signed distance (cross product) from the point nq to the line i, as a function of x."""
                a, b = P(x, i, "p1"), P(x, i, "p2")
                u = _unit(b - a); q = x[2 * nq:2 * nq + 2] - a
                return u[0] * q[1] - u[1] * q[0]
            sgn = math.copysign(1.0, cr(x0) or 1.0)
            res.append(lambda x, f=cr, s=sgn, v=v: s * f(x) - v)
        elif t == "ll_dist":
            i, j, v = c["ents"][0], c["ents"][1], float(c["value"])
            for kk in ("p1", "p2"):
                def cr(x, i=i, j=j, kk=kk):
                    """Signed distance from the end point kk of line j to line i, as a function of x."""
                    a, b = P(x, i, "p1"), P(x, i, "p2")
                    u = _unit(b - a); q = P(x, j, kk) - a
                    return u[0] * q[1] - u[1] * q[0]
                mid = 0.5 * (P(x0, j, "p1") + P(x0, j, "p2"))
                a0, b0 = P(x0, i, "p1"), P(x0, i, "p2")
                u0 = _unit(b0 - a0)
                sgn = math.copysign(1.0, (u0[0] * (mid - a0)[1] - u0[1] * (mid - a0)[0]) or 1.0)
                res.append(lambda x, f=cr, s=sgn, v=v: s * f(x) - v)
        elif t == "angle":
            i, j = c["ents"]
            th = math.radians(float(c["value"]))

            def ang(x, i=i, j=j):
                """Signed angle between the lines i and j, as a function of x."""
                return _signed_angle(_unit(P(x, i, "p2") - P(x, i, "p1")), _unit(P(x, j, "p2") - P(x, j, "p1")))
            sgn = math.copysign(1.0, ang(x0) or 1.0)
            res.append(lambda x, f=ang, s=sgn, th=th: size * (s * f(x) - th))
        else:
            na, nb = node_ref(c["refs"][0]), node_ref(c["refs"][1])
            v = float(c["value"])
            if t == "distance":
                res.append(lambda x, a=na, b=nb, v=v: np.linalg.norm(x[2 * b:2 * b + 2] - x[2 * a:2 * a + 2]) - v)
            else:
                k = 0 if t == "hdist" else 1
                sgn = math.copysign(1.0, (x0[2 * nb + k] - x0[2 * na + k]) or 1.0)
                res.append(lambda x, a=na, b=nb, v=v, k=k, s=sgn: s * (x[2 * b + k] - x[2 * a + k]) - v)
    for r, at in pins:
        n = node_ref(r); at = np.asarray(at, float)
        res += [lambda x, n=n, at=at: x[2 * n] - at[0], lambda x, n=n, at=at: x[2 * n + 1] - at[1]]
    if implicit:
        free_dir = set()                                   # lines whose orientation is dimensioned
        for c in constraints:
            if c["type"] in ("angle", "ll_dist"):
                free_dir |= set(c["ents"])
        for i, e in enumerate(ents):                       # horizontal / vertical lines
            if e["type"] != "line" or i in free_dir:
                continue
            d = np.subtract(e["p2"], e["p1"])
            L = float(np.linalg.norm(d))
            if L > 0 and abs(d[1]) <= 1e-9 * L:
                res.append(lambda x, i=i: P(x, i, "p2")[1] - P(x, i, "p1")[1])
            elif L > 0 and abs(d[0]) <= 1e-9 * L:
                res.append(lambda x, i=i: P(x, i, "p2")[0] - P(x, i, "p1")[0])
        ends = {}
        for i, e in enumerate(ents):                       # existing tangencies at the junctions
            if e["type"] in ("line", "arc") and not e.get("construction"):
                for k in ("p1", "p2"):
                    ends.setdefault(node_of[(i, k)], []).append((i, k))
        for n, lst in ends.items():
            if len(lst) != 2 or all(ents[i]["type"] == "line" for i, _ in lst):
                continue

            def tangent(x, i, k):                          # direction of the curve when leaving the node
                """Direction of the curve i when leaving its end point k (line or arc), as a function of x."""
                e = ents[i]
                p = P(x, i, k)
                if e["type"] == "line":
                    return _unit(P(x, i, "p2" if k == "p1" else "p1") - p)
                rad = _unit(p - P(x, i, "c"))
                t_ = np.array([-rad[1], rad[0]])
                sgn = 1.0 if ccw[i] else -1.0
                return t_ * sgn * (1.0 if k == "p1" else -1.0)
            (i1, k1), (i2, k2) = lst
            t1, t2 = tangent(x0, i1, k1), tangent(x0, i2, k2)
            if abs(t1[0] * t2[1] - t1[1] * t2[0]) < 1e-6 and float(np.dot(t1, t2)) < 0:
                res.append(lambda x, a=(i1, k1), b=(i2, k2):
                           size * (tangent(x, *a)[0] * tangent(x, *b)[1] - tangent(x, *a)[1] * tangent(x, *b)[0]))
    if not res:
        return ents

    def R(x):
        """Vector of all the residuals at x."""
        return np.array([f(x) for f in res])
    x = x0.copy()
    eps = 1e-7 * size
    r = R(x)
    for it in range(max_iter):
        if np.max(np.abs(r)) <= 1e-14 * size:
            break
        J = np.empty((r.size, x.size))
        for j in range(x.size):
            xp = x.copy(); xp[j] += eps
            J[:, j] = (R(xp) - r) / eps
        dx = np.linalg.lstsq(J, -r, rcond=1e-10)[0]
        nr0 = np.linalg.norm(r)
        step = 1.0
        for _ in range(12):                                # line search
            xn = x + step * dx
            rn = R(xn)
            if np.linalg.norm(rn) < nr0 or step < 1e-3:
                break
            step *= 0.5
        x, r = xn, rn
    if np.max(np.abs(r)) > 1e-8 * size:
        raise SketchError("incompatible constraints or over-constrained sketch: change rejected")
    q = 10.0 ** math.floor(math.log10(size * 1e-12))       # numerical noise: rounded to 1e-12 of the size
    x = np.round(x / q) * q + 0.0
    # solved geometry
    for i, e in enumerate(ents):
        if e["type"] == "line":
            e["p1"], e["p2"] = [float(v) for v in P(x, i, "p1")], [float(v) for v in P(x, i, "p2")]
        elif e["type"] == "circle":
            e["c"] = [float(v) for v in P(x, i, "c")]
            e["r"] = float(x[rad_of[i]])
            if e["r"] <= 0:
                raise SketchError("zero or negative radius: change rejected")
        else:
            p1, p2, c = P(x, i, "p1"), P(x, i, "p2"), P(x, i, "c")
            rr = 0.5 * (np.linalg.norm(p1 - c) + np.linalg.norm(p2 - c))
            if rr <= tol:
                raise SketchError("zero-radius arc: change rejected")
            a1 = math.atan2(p1[1] - c[1], p1[0] - c[0]); a2 = math.atan2(p2[1] - c[1], p2[0] - c[0])
            sw = (a2 - a1) % (2 * math.pi) if ccw[i] else -((a1 - a2) % (2 * math.pi))
            am = a1 + 0.5 * sw
            e["p1"], e["p2"] = [float(v) for v in p1], [float(v) for v in p2]
            e["pm"] = [float(c[0] + rr * math.cos(am)), float(c[1] + rr * math.sin(am))]
    return ents


def tangent_arc(start, direction, end):
    """Arc starting at start, tangent to direction, up to end."""
    s, e = np.asarray(start, float), np.asarray(end, float)
    t = _unit(np.asarray(direction, float))
    n = np.array([-t[1], t[0]])
    d = e - s
    den = 2.0 * float(np.dot(n, d))
    if abs(den) <= 1e-12 * max(float(np.dot(d, d)), 1e-300) ** 0.5:
        raise SketchError("tangent arc: the end point lies on the tangent line")
    R = float(np.dot(d, d)) / den
    c = s + R * n
    a1 = math.atan2(s[1] - c[1], s[0] - c[0]); a2 = math.atan2(e[1] - c[1], e[0] - c[0])
    sw = (a2 - a1) % (2 * math.pi) if R > 0 else -((a1 - a2) % (2 * math.pi))
    am = a1 + 0.5 * sw
    r = abs(R)
    return {"type": "arc", "p1": [float(s[0]), float(s[1])], "p2": [float(e[0]), float(e[1])],
            "pm": [float(c[0] + r * math.cos(am)), float(c[1] + r * math.sin(am))]}


def end_tangent(e, key):
    """Outgoing direction at the point key (p1 / p2) of a line or an arc, in its extension."""
    c = Curve.from_entity(e)
    return c.tangent(1.0) if key == "p2" else -c.tangent(0.0)

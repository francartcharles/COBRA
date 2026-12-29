"""Local refinement of a quadrilateral mesh of the profile with conforming transitions (all quadrilaterals,
hence hexahedra after sweeping).

Each marked quadrilateral is split into 3 x 3; a neighbouring quadrilateral touching the refined zone by a
single side becomes a transition template (4 quadrilaterals: the refined side in 3, the three other sides
unchanged); a quadrilateral touched by two sides or more is added to the zone (closure), so that the
transition is always made on a single row of elements. Successive levels: factor 3, 9, 27...

Zones (u, v coordinates of the sketch):
    {"type": "box", "p1": [u, v], "p2": [u, v], "level": 1}
    {"type": "circle", "c": [u, v], "r": r, "level": 1}
    {"type": "line", "ent": i, "dist": d, "level": 1}        (closer than d to the sketch entity i)
"""
from __future__ import annotations

import numpy as np

from . import sketch as sk


def _mark(nodes, quads, zone, entities):
    """Quadrilaterals (mask) whose centre lies in the refinement zone (box, circle, or band of width
    2 dist around a sketch entity).
    """
    cen = nodes[quads].mean(axis=1)
    t = zone.get("type", "box")
    if t == "box":
        p1, p2 = np.asarray(zone["p1"], float), np.asarray(zone["p2"], float)
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        return np.all((cen >= lo) & (cen <= hi), axis=1)
    if t == "circle":
        return np.linalg.norm(cen - np.asarray(zone["c"], float), axis=1) <= float(zone["r"])
    if t == "line":
        c = sk.Curve.from_entity(entities[int(zone["ent"])])
        P = c.points(np.linspace(0.0, 1.0, 2 if c.kind == "line" else 200))
        d = sk.distance_to_segments(cen, P[:-1], P[1:])
        # elements crossed by the band (not only their centre)
        r = np.max(np.linalg.norm(nodes[quads] - cen[:, None, :], axis=2), axis=1)
        return d <= float(zone["dist"]) + 0.5 * r
    raise sk.SketchError(f"unknown refinement zone: {t}")


def _curves(entities):
    """Curves of the sketch entities (construction and reference entities excluded)."""
    out = []
    for e in entities:
        if e.get("construction") or e.get("reference"):
            continue
        try:
            out.append(sk.Curve.from_entity(e))
        except sk.SketchError:
            continue
    return out


def _on_curve(c, P, tol):
    """True for each point of P closer than tol to the curve c."""
    from .partition import _param
    return np.array([_param(c, p)[1] <= tol for p in P])


def refine_once(nodes, quads, mark, entities=()):
    """One refinement level (factor 3) of the marked quadrilaterals, transitions included.

    Returns (nodes, quads); the new inner nodes are smoothed (original nodes and boundaries fixed) when the
    smoothing keeps all elements valid; raises SketchError if elements are inverted.
    """
    nodes = np.asarray(nodes, float)
    quads = np.asarray(quads, np.int64)
    mark = np.asarray(mark, bool).copy()
    nq = len(quads)
    ekey = lambda a, b: (a, b) if a < b else (b, a)            # noqa: E731
    edges_of = [[ekey(q[k], q[(k + 1) % 4]) for k in range(4)] for q in quads.tolist()]
    adj = {}
    for i, es in enumerate(edges_of):
        for e in es:
            adj.setdefault(e, []).append(i)
    # closure: an unmarked quadrilateral touched by 2 refined sides or more is marked
    while True:
        refined = {e for i in np.nonzero(mark)[0] for e in edges_of[i]}
        add = [i for i in range(nq) if not mark[i] and sum(e in refined for e in edges_of[i]) >= 2]
        if not add:
            break
        mark[add] = True
    if not mark.any():
        return nodes, quads
    refined = {e for i in np.nonzero(mark)[0] for e in edges_of[i]}
    size = float(np.ptp(nodes, axis=0).max()) or 1.0
    tol = 1e-6 * size
    curves = _curves(entities)
    new_pts = [nodes]
    count = [len(nodes)]

    def add(P):
        """Append the points P to the node list and return their indices."""
        i = count[0]
        new_pts.append(np.atleast_2d(P))
        count[0] += len(np.atleast_2d(P))
        return np.arange(i, count[0])
    epts = {}                                                  # refined edge -> 2 nodes (from min to max)
    for e in refined:
        a, b = e
        P = nodes[a] + np.array([[1 / 3], [2 / 3]]) * (nodes[b] - nodes[a])
        for c in curves:                                       # edge on a curve (arc): points projected onto it
            if c.kind == "line":
                continue
            if _on_curve(c, nodes[[a, b]], tol).all():
                from .partition import _param
                ta, tb = _param(c, nodes[a])[0], _param(c, nodes[b])[0]
                P = c.points([ta + (tb - ta) / 3, ta + 2 * (tb - ta) / 3])
                break
        epts[e] = add(P)

    def ept(a, b):
        """The 2 intermediate nodes of the edge a -> b, in this direction."""
        ids = epts[ekey(a, b)]
        return ids if a < b else ids[::-1]
    out = []
    for i, q in enumerate(quads.tolist()):
        es = edges_of[i]
        X = nodes[q]
        bil = lambda s, t: ((1 - s) * (1 - t) * X[0] + s * (1 - t) * X[1] + s * t * X[2]      # noqa: E731
                            + (1 - s) * t * X[3])
        if mark[i]:                                            # 3 x 3
            g = np.empty((4, 4), np.int64)
            g[0, 0], g[0, 3], g[3, 3], g[3, 0] = q[0], q[1], q[2], q[3]
            g[0, 1:3] = ept(q[0], q[1])
            g[1:3, 3] = ept(q[1], q[2])
            g[3, 1:3] = ept(q[3], q[2])
            g[1:3, 0] = ept(q[0], q[3])
            inner = add(np.array([bil(s, t) for t in (1 / 3, 2 / 3) for s in (1 / 3, 2 / 3)]))
            g[1, 1], g[1, 2], g[2, 1], g[2, 2] = inner
            for r in range(3):
                for c_ in range(3):
                    out.append([g[r, c_], g[r, c_ + 1], g[r + 1, c_ + 1], g[r + 1, c_]])
            continue
        k = [j for j in range(4) if es[j] in refined]
        if not k:
            out.append(q)
            continue
        j = k[0]                                               # side j refined: rotation (j -> 0)
        v = [q[(j + m) % 4] for m in range(4)]
        Xr = nodes[v]
        bilr = lambda s, t: ((1 - s) * (1 - t) * Xr[0] + s * (1 - t) * Xr[1] + s * t * Xr[2]   # noqa: E731
                             + (1 - s) * t * Xr[3])
        a_, b_ = ept(v[0], v[1])
        c_, d_ = add(np.array([bilr(1 / 3, 0.45), bilr(2 / 3, 0.45)]))
        out += [[v[0], a_, c_, v[3]], [a_, b_, d_, c_], [b_, v[1], v[2], d_], [c_, d_, v[2], v[3]]]
    X = np.vstack(new_pts)
    Q = np.array(out, np.int64)
    fixed = sk._boundary_mask(Q, len(X))
    fixed[: len(nodes)] = True                                 # original nodes and boundaries stay in place
    Xs = sk.smooth(X, Q, iters=8, fixed=fixed, relax=0.4)
    if sk._quad_ok(Xs, Q).all():
        X = Xs
    if not sk._quad_ok(X, Q).all():
        raise sk.SketchError("local refinement: inverted elements (refinement zone on a distorted mesh)")
    return X, Q


def refine(nodes, quads, zones, entities=()):
    """Apply the refinement zones one after the other (level n: n successive splittings)."""
    if quads.shape[1] != 4:
        raise sk.SketchError("local refinement: quadrilateral profile mesh required (C3D8R or mapped mesh)")
    for z in zones or []:
        for _ in range(max(1, int(z.get("level", 1)))):
            nodes, quads = refine_once(nodes, quads, _mark(nodes, quads, z, entities), entities)
    return nodes, quads

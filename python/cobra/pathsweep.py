"""Sweep of a profile along a path (elbow, bent rail, spring).

Form:
    {"type": "path", "path": {"kind": "sketch", "plane": "XY" | "YZ" | "XZ", "offset": 0.0,
                              "entities": [chained lines / arcs, tangent to each other]},
     ...}
    {"type": "path", "path": {"kind": "helix", "axis": "z", "radius": R, "pitch": p, "turns": n,
                              "start_angle": 0.0}}

The profile (sketch u, v) is placed at the start of the path, in the plane normal to the tangent: axis u =
normal of the path plane x tangent, axis v = normal of the path plane (helix: axis of the helix). It is
carried along the path by rotation-minimizing frames (double reflection), in regular layers (cut at the
junctions of the path); closed path (planar loop): the last layer coincides with the first one. The path
must be smooth (tangent junctions: a corner would give crossed elements) and its radius of curvature larger
than the half width of the profile.
"""
from __future__ import annotations

import math

import numpy as np

from . import sketch as sk
from .sketch import SketchError, Curve


def _chain(ents):
    """Curves of the path chained end to end (oriented) and closure flag; raises SketchError when the
    entities do not form a single tangent chain (sharp corners over 3 degrees refused).
    """
    curves = [Curve.from_entity(e, i) for i, e in enumerate(ents) if not e.get("construction")]
    if not curves:
        raise SketchError("empty path: draw lines / arcs")
    if len(curves) == 1 and curves[0].closed:
        return curves, True
    size = max(float(np.ptp(np.vstack([c.points([0, 0.5, 1]) for c in curves]), axis=0).max()), 1e-300)
    tol = 1e-6 * size
    rest = curves[1:]
    chain = [curves[0]]
    while rest:                                          # extension at both ends
        end, start = chain[-1].end, chain[0].start
        for i, c in enumerate(rest):
            if np.linalg.norm(c.start - end) <= tol:
                chain.append(c); rest.pop(i); break
            if np.linalg.norm(c.end - end) <= tol:
                chain.append(c.reversed()); rest.pop(i); break
            if np.linalg.norm(c.end - start) <= tol:
                chain.insert(0, c); rest.pop(i); break
            if np.linalg.norm(c.start - start) <= tol:
                chain.insert(0, c.reversed()); rest.pop(i); break
        else:
            raise SketchError("path: the lines and arcs must form a single chain (end to end)")
    closed = np.linalg.norm(chain[-1].end - chain[0].start) <= tol
    for k in range(len(chain) - (0 if closed else 1)):
        a, b = chain[k], chain[(k + 1) % len(chain)]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a.tangent(1.0) @ b.tangent(0.0))))))
        if ang > 3.0:
            raise SketchError(f"path: sharp corner ({ang:.0f}°) between entities {a.ent + 1} and {b.ent + 1} — "
                              "add a fillet (arc) at the corner")
    return chain, closed


def path_points(path, fr_per_curve=None, n=200):
    """Helix: (points (k, 3), tangents (k, 3), abscissae (k,), reference normal, closed, cuts).
    Sketched path: (chained curves, lengths, closed, normal of the plane, offset vector, cut abscissae of the
    junctions, plane).
    """
    kind = path.get("kind", "sketch")
    if kind == "helix":
        ax = path.get("axis", "z")
        iw = "xyz".index(ax)
        iu, iv = [k for k in range(3) if k != iw]
        R, p, nt = float(path["radius"]), float(path["pitch"]), float(path["turns"])
        if R <= 0 or nt <= 0:
            raise SketchError("helix: radius and number of turns must be > 0")
        t = np.linspace(0.0, 2 * math.pi * nt, n + 1) + math.radians(float(path.get("start_angle", 0.0)))
        X = np.zeros((n + 1, 3))
        X[:, iu], X[:, iv] = R * np.cos(t), R * np.sin(t)
        X[:, iw] = p * (t - t[0]) / (2 * math.pi)
        D = np.zeros((n + 1, 3))
        D[:, iu], D[:, iv], D[:, iw] = -R * np.sin(t), R * np.cos(t), p / (2 * math.pi)
        D /= np.linalg.norm(D, axis=1)[:, None]
        L = math.hypot(2 * math.pi * R, p) * nt
        Nref = np.eye(3)[iw]
        return X, D, np.linspace(0.0, L, n + 1), Nref, False, []
    plane = path.get("plane", "XY")
    chain, closed = _chain(path.get("entities") or [])
    iu, iv, iw = sk.PLANES[plane]
    e = np.eye(3)
    Nref = np.cross(e[iu], e[iv])
    off = float(path.get("offset", 0.0)) * Nref
    lens = [c.length() for c in chain]
    cuts = list(np.cumsum(lens)[:-1])
    return chain, lens, closed, Nref, off, cuts, plane


def _frames(X, D, U0):
    """Rotation-minimizing frames (double reflection method): the axis U carried along the path."""
    U = np.zeros_like(X)
    U[0] = U0
    for i in range(len(X) - 1):
        v1 = X[i + 1] - X[i]
        c1 = float(v1 @ v1)
        if c1 < 1e-300:
            U[i + 1] = U[i]; continue
        rL = U[i] - (2.0 / c1) * float(v1 @ U[i]) * v1
        tL = D[i] - (2.0 / c1) * float(v1 @ D[i]) * v1
        v2 = D[i + 1] - tL
        c2 = float(v2 @ v2)
        u = rL - (2.0 / c2) * float(v2 @ rL) * v2 if c2 > 1e-300 else rL
        u -= float(u @ D[i + 1]) * D[i + 1]
        U[i + 1] = u / np.linalg.norm(u)
    return U


def stations(feature, n_layers, profile_size):
    """Positions of the layers along the path: (points (n + 1, 3), tangents, axes U, axes V, closed)."""
    path = feature["path"]
    if path.get("kind", "sketch") == "helix":
        X, D, s, Nref, closed, _ = path_points(path, n=n_layers)
    else:
        chain, lens, closed, Nref, off, cuts, plane = path_points(path)
        L = float(sum(lens))
        b = [0.0] + cuts + [L]
        # layers per segment (in proportion to the length, at least one; arcs: at least 1 per 10 degrees)
        cnt = []
        for k, c in enumerate(chain):
            m = max(1, int(round(n_layers * lens[k] / L)))
            if c.kind != "line":
                m = max(m, math.ceil(abs(c.sweep) / math.radians(10.0)))
            cnt.append(m)
        P2, D2 = [], []
        for k, (c, m) in enumerate(zip(chain, cnt)):
            t = np.linspace(0.0, 1.0, m + 1)[(1 if k else 0):]
            P2.append(c.points(t))
            D2.append(np.array([c.tangent(x) for x in t]))
        P2, D2 = np.vstack(P2), np.vstack(D2)
        X = sk.to_3d(P2, plane) + off
        D = sk.to_3d(D2, plane)
        D /= np.linalg.norm(D, axis=1)[:, None]
        _ = b
        # smallest radius of curvature of the arcs
        rmin = min([c.r for c in chain if c.kind != "line"] or [np.inf])
        if rmin <= 0.5 * profile_size:
            raise SketchError(f"path: radius of curvature {rmin * 1e3:.3g} mm smaller than the half-size of the "
                              "profile — the swept elements would cross")
    U0 = np.cross(Nref, D[0])
    if np.linalg.norm(U0) < 1e-9:
        U0 = np.cross(np.eye(3)[int(np.argmin(np.abs(D[0])))], D[0])
    U0 /= np.linalg.norm(U0)
    U = _frames(X, D, U0)
    if closed:                                            # loop: rotation mismatch distributed along the path (holonomy)
        V0 = np.cross(D[0], U[0])
        ang = math.atan2(float(U[-1] @ V0), float(U[-1] @ U[0]))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
        s /= s[-1]
        for i in range(len(X)):
            th = -ang * s[i]
            Vi = np.cross(D[i], U[i])
            U[i] = math.cos(th) * U[i] + math.sin(th) * Vi
    V = np.cross(D, U)
    return X, D, U, V, closed


def place(nodes2d, X, U, V):
    """Layers of the profile: (k + 1) x N 3D points."""
    return X[:, None, :] + nodes2d[None, :, 0:1] * U[:, None, :] + nodes2d[None, :, 1:2] * V[:, None, :]


def n_layers_for(feature, h, path_seed=None):
    """Number of layers along the path: the path seed if given, otherwise path length / h (at least 2)."""
    if path_seed:
        return max(1, int(path_seed))
    path = feature["path"]
    if path.get("kind", "sketch") == "helix":
        L = math.hypot(2 * math.pi * float(path["radius"]), float(path["pitch"])) * float(path["turns"])
    else:
        chain, lens, *_ = path_points(path)
        L = float(sum(lens))
    return max(2, int(round(L / h)))


def sweep_path(nodes2d, cells, feature, n, element="C3D8R"):
    """Mesh swept along the path: (nodes, connectivity). Quadrilateral profile -> hexahedra (C3D4: 24
    tetrahedra each), triangular profile -> 3 tetrahedra per prism; raises SketchError on inverted elements.
    """
    size = float(np.ptp(nodes2d, axis=0).max()) if len(nodes2d) else 1.0
    X, D, U, V, closed = stations(feature, n, size)
    k = len(X) - 1
    L3 = place(nodes2d, X, U, V)                         # (k + 1, N, 3)
    N2 = nodes2d.shape[0]
    nodes = L3.reshape(-1, 3)
    idx = np.arange((k + 1) * N2).reshape(k + 1, N2)
    if closed:
        idx[k] = idx[0]
    if cells.shape[1] == 4:
        conn = np.vstack([np.hstack([idx[j][cells], idx[j + 1][cells]]) for j in range(k)])
        v = sk.hex_volumes(nodes, conn)
        conn[v < 0] = conn[v < 0][:, [4, 5, 6, 7, 0, 1, 2, 3]]
        nodes, conn = sk._compact(nodes, conn)
        if element == "C3D4":
            from .meshgen import hex_to_tet24
            nodes, conn = hex_to_tet24(nodes, conn)
        v = sk.hex_volumes(nodes, conn) if conn.shape[1] == 8 else sk.tet_volumes(nodes, conn)
        if (v <= 0).any():
            raise SketchError("path sweep: inverted elements (path curvature too tight for the profile)")
        return nodes, conn
    t = np.sort(cells, axis=1)
    tets = []
    for j in range(k):
        lo_, hi_ = idx[j], idx[j + 1]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        tets += [np.column_stack([lo_[a], lo_[b], lo_[c], hi_[c]]), np.column_stack([lo_[a], lo_[b], hi_[b], hi_[c]]),
                 np.column_stack([lo_[a], hi_[a], hi_[b], hi_[c]])]
    conn = np.vstack(tets)
    v = sk.tet_volumes(nodes, conn)
    conn[v < 0] = conn[v < 0][:, [0, 2, 1, 3]]
    return sk._compact(nodes, conn)


def display(src):
    """Closed surface (nodes, triangles, volume) of the profile swept along the path (display)."""
    a = sk.analyze(src["sketch"]["entities"])
    size = a["size"]
    hb = size / 40.0
    P2, T2, off = [], [], 0
    for reg in a["regions"]:
        loops = []
        for lp in [reg["outer"]] + list(reg["holes"]):
            pts = []
            for c in lp:
                m = max(1, int(round(c.length() / hb))) if c.kind == "line" else \
                    max(math.ceil(abs(c.sweep) / math.radians(5.0)), int(round(c.length() / hb)), 1)
                pts.append(c.points(np.linspace(0.0, 1.0, m + 1))[:-1])
            loops.append(np.vstack(pts))
        P, tri = sk.free_triangles(loops, size / 8.0)
        neg = sk._tri_area(P, tri) < 0
        tri = tri.copy(); tri[neg] = tri[neg][:, [0, 2, 1]]
        P2.append(P); T2.append(tri + off); off += len(P)
    P2, T2 = np.vstack(P2), np.vstack(T2)
    e = np.vstack([T2[:, [0, 1]], T2[:, [1, 2]], T2[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
    bnd = e[cnt[np.ravel(inv)] == 1]
    feature = src["feature"]
    n = max(16, n_layers_for(feature, size / 6.0))
    X, D, U, V, closed = stations(feature, n, size)
    k = len(X) - 1
    L3 = place(P2, X, U, V)
    nodes = L3.reshape(-1, 3)
    N2 = len(P2)
    idx = np.arange((k + 1) * N2).reshape(k + 1, N2)
    if closed:
        idx[k] = idx[0]
    tris = []
    for j in range(k):
        a0, b0 = idx[j][bnd[:, 0]], idx[j][bnd[:, 1]]
        a1, b1 = idx[j + 1][bnd[:, 0]], idx[j + 1][bnd[:, 1]]
        tris += [np.column_stack([a0, b0, b1]), np.column_stack([a0, b1, a1])]
    if not closed:
        tris += [idx[0][T2][:, [0, 2, 1]], idx[k][T2]]
    T = np.vstack(tris)
    x = nodes[T]
    vol = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)
    if vol < 0:
        T = T[:, [0, 2, 1]]; vol = -vol
    used, inv = np.unique(T, return_inverse=True)
    return nodes[used], inv.reshape(T.shape), vol


def edges(src, place_fn):
    """Lines of the part (seeds): profile entities at both ends, lines along the path through the vertices."""
    ents = src["sketch"]["entities"]
    a = sk.analyze(ents)
    feature = src["feature"]
    n = max(16, n_layers_for(feature, a["size"] / 6.0))
    X, D, U, V, closed = stations(feature, n, a["size"])
    out = []
    verts = []
    for i, e in enumerate(ents):
        if e.get("construction"):
            continue
        try:
            c = Curve.from_entity(e, i)
        except SketchError:
            continue
        P2 = c.points(np.linspace(0.0, 1.0, 2 if c.kind == "line" else 49))
        for j in ([0] if closed else [0, len(X) - 1]):
            Q = X[j] + P2[:, :1] * U[j] + P2[:, 1:2] * V[j]
            out.append({"key": {"kind": "entity", "ent": i}, "label": f"{e['type']} {i + 1} of the profile",
                        "pts": place_fn(Q), "length": c.length(), "partition": bool(e.get("partition"))})
        if not c.closed:
            verts.append(c.start)
    seen = []
    for p in verts:
        if any(np.linalg.norm(p - q) < 1e-9 * a["size"] for q in seen):
            continue
        seen.append(p)
        Q = X + p[0] * U + p[1] * V
        out.append({"key": {"kind": "path", "seg": 0}, "label": "line along the path", "pts": place_fn(Q),
                    "length": float(np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1))), "partition": False})
    return out

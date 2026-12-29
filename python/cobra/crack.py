"""Crack propagation speed (post-processing of the results).

Crack length L(t) = curvilinear length (initial configuration), along the cracked material, between the
origin of the crack and its farthest point:
  - "damage"  : active elements whose damage (DAMAGE) reaches the threshold, and elements touching the lips
                of the discrete crack already inserted (remeshing), at each frame;
  - "remesh"  : nodes split by the local remeshing (lips of the discrete crack), at each remeshing event
                (time resolution much finer than the frames); the curve starts at the first event (length
                inserted at once, no point L = 0 before).
Origin: given, or automatic (end of the final crack on the side where it initiated).
Speed: dL/dt (L made non-decreasing), centred differences over a sliding window.
Reference: Rayleigh wave speed c_R ~ c_s (0.862 + 1.14 nu) / (1 + nu) of the material of the part.
"""
from __future__ import annotations

import json

import numpy as np

SOURCES = {"damage": "Damage ≥ threshold (field frames)", "remesh": "Split nodes of the local remeshing (events)"}


def _block_mask(res, parts):
    """Indices of the blocks kept for the measurement: non-SPH blocks of the named parts (all if empty)."""
    sel = []
    for b, ((et, c), p) in enumerate(zip(res.blocks, res.block_parts)):
        if et == "SPH":
            continue
        if parts and p not in parts:
            continue
        sel.append(b)
    return sel


def _speed(t, L, window):
    """dL/dt by linear regression over a sliding window of width window (s) centred on each time (at least
    2 points).
    """
    n = len(t)
    v = np.full(n, np.nan)
    if n < 2:
        return v
    for i in range(n):
        m = np.abs(t - t[i]) <= 0.5 * window
        if m.sum() < 2:
            j = np.argsort(np.abs(t - t[i]))[:2]
            m = np.zeros(n, bool); m[j] = True
        tt, ll = t[m], L[m]
        if np.ptp(tt) > 0:
            v[i] = np.polyfit(tt - tt.mean(), ll, 1)[0]
    return v


def _nearest_cluster(P, labels, o, rmax):
    """Mask of the group (labels) containing the point nearest to o, if it is closer than rmax."""
    dist = np.linalg.norm(P - o, axis=1)
    i = int(np.argmin(dist))
    if dist[i] > rmax:
        return np.zeros(len(P), bool)
    return labels == labels[i]


def _elem_size(res, blocks):
    """Characteristic element size: median of the largest extent (bounding box) of the elements, smallest
    value over the kept blocks (reserve blocks of the remeshing excluded).
    """
    rsv = getattr(res, "_reserve_blocks", None) or set()
    h = []
    for b, (et, c) in enumerate(res.blocks):
        if b in blocks and b not in rsv and c.size:
            P = res.nodes[c]
            h.append(float(np.median(np.ptp(P, axis=1).max(axis=1))))
    return max(min(h), 1e-30) if h else 1e-3


def _graph(P, rad):
    """Sparse graph (CSR) linking the points of P closer than rad, weighted by their distance."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    n = len(P)
    pairs = cKDTree(P).query_pairs(rad, output_type="ndarray")
    if not len(pairs):
        return sp.csr_matrix((n, n))
    w = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1) + 1e-30 * rad
    return sp.coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()


def _length(P, rad, o, rmax):
    """Curvilinear length of the crack starting at o: points P of the cracked material linked by proximity
    (radius rad); group nearest to o (closer than rmax); largest geodesic distance (along the group) from the
    point nearest to o, plus the distance from o to that point.
    """
    from scipy.sparse.csgraph import connected_components, dijkstra
    if not len(P):
        return 0.0
    g = _graph(P, rad)
    _, lab = connected_components(g, directed=False)
    dist = np.linalg.norm(P - o, axis=1)
    i = int(np.argmin(dist))
    if dist[i] > rmax:
        return 0.0
    m = np.nonzero(lab == lab[i])[0]
    if m.size == 1:
        return float(dist[i])
    sub = g[m][:, m]
    dg = dijkstra(sub, directed=False, indices=int(np.nonzero(m == i)[0][0]))
    return float(dist[i] + dg[np.isfinite(dg)].max())


def _far(P, rad, seed):
    """Point of P farthest (geodesic, in the group of P nearest to seed) from seed."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    g = _graph(P, rad)
    _, lab = connected_components(g, directed=False)
    i = int(np.argmin(np.linalg.norm(P - seed, axis=1)))
    m = np.nonzero(lab == lab[i])[0]
    dg = dijkstra(g[m][:, m], directed=False, indices=int(np.nonzero(m == i)[0][0]))
    dg[~np.isfinite(dg)] = -1.0
    return P[m[int(np.argmax(dg))]]


def _auto_origin(first, final, rad):
    """Automatic origin: rear end (initiation side, the notch in practice) of the first cracked segment: the
    point of that segment farthest from the tip of the final crack (point of the final crack farthest from
    the first segment).
    """
    c = first.mean(axis=0)
    if not len(final):
        return c
    tip = _far(final, rad, c)
    dist = np.linalg.norm(first - tip, axis=1)
    return first[int(np.argmax(dist))]


def crack_history(res, threshold: float = 0.9, origin=None, source: str = "damage", parts=None,
                  window: float | None = None) -> dict:
    """{"t", "L", "v", "origin", "source", "window"}: crack length (m) and speed (m/s) over time.

    L = curvilinear length, along the cracked material, from the origin to the farthest cracked point (curved
    crack included); only the crack passing closer than 3 element sizes to the origin is kept (the others are
    ignored). origin: (3,) in m, or None: automatic origin = rear end (initiation side: the notch in practice)
    of the first cracked segment, relative to the tip of the final crack; for a crack initiated far from any
    edge and growing in both directions, give the origin (only the longer branch is then measured from that
    point). parts: names of the parts kept (all if empty); window: width (s) of the derivation window (default:
    3 output intervals, 5 % of the duration for the remeshing events).
    Cracked material: "remesh": split nodes (lips); "damage": active elements with d >= threshold and elements
    touching a lip of the discrete crack (local remeshing) already inserted.
    """
    blocks = _block_mask(res, set(parts or []))
    o = None if origin is None else np.asarray(origin, float)
    hmed = _elem_size(res, blocks)
    rmax = 3.0 * hmed
    ev = getattr(res, "remesh_events", None) or []
    part_nodes = np.zeros(res.nnode, bool)
    for b in blocks:
        part_nodes[res.blocks[b][1].ravel()] = True
    lips = []                                         # (time, lip nodes: twins and sources)
    for te, nodes, _, _ in ev:
        tw = nodes[nodes["nsrc"] == 1]
        ids = np.concatenate([tw["id"] - 1, tw["src"][:, 0] - 1]) if tw.size else np.zeros(0, np.int64)
        lips.append((te, ids[part_nodes[ids]] if ids.size else ids, tw["x0"][part_nodes[tw["id"] - 1]]
                     if tw.size else np.zeros((0, 3))))
    snaps = []                                        # (time, cracked points)
    if source == "remesh":
        if not ev:
            raise ValueError("no local-remeshing event in these results (choose the damage criterion)")
        allp = np.zeros((0, 3))
        for te, _, x0 in lips:
            if not len(x0):
                continue
            allp = np.vstack([allp, x0])
            snaps.append((te, allp))
        if not snaps:
            raise ValueError("no node split by the remeshing in the selected part(s)")
        rad = 2.0 * hmed
        # no initiation point (L = 0): the first event inserts at once the whole band already damaged, its
        # "speed" is meaningless; L(t) starts from the length inserted at the 1st event
    else:
        X, conn, gid = [], [], []
        o_ = 0
        for b, (et, c) in enumerate(res.blocks):
            if b in blocks:
                X.append(res.nodes[c].mean(axis=1))
                cc = np.full((c.shape[0], 8), -1, np.int64); cc[:, :c.shape[1]] = c
                conn.append(cc); gid.append(np.arange(o_, o_ + c.shape[0]))
            o_ += c.shape[0]
        if not X:
            raise ValueError("no element in the selected part(s)")
        X, conn, gid = np.vstack(X), np.vstack(conn), np.concatenate(gid)
        lipnode = np.zeros(res.nnode + 1, bool)       # index -1 (missing node) -> last entry, always false
        k = 0
        for i in range(res.nframes):
            fr = res.frame(i)
            while k < len(lips) and lips[k][0] <= fr.time * (1 + 1e-9):
                lipnode[lips[k][1]] = True; k += 1
            d = np.asarray(fr.damage, float)[gid]
            ok = np.asarray(fr.status)[gid] > 0.5
            rem = getattr(fr, "removed", None)
            if rem is not None:
                ok &= ~rem[gid]
            crk = np.isfinite(d) & (d >= threshold)
            if k:
                crk |= lipnode[conn].any(axis=1)
            snaps.append((fr.time, X[np.nonzero(ok & crk)[0]]))
        if not any(len(p) for _, p in snaps):
            raise ValueError(f"no element reaches the damage threshold {threshold:g}")
        rad = 1.5 * hmed
    if o is None:                                     # automatic origin
        first = next(p for _, p in snaps if len(p))
        o = _auto_origin(first, snaps[-1][1], rad)
    t = np.array([s[0] for s in snaps], float)
    L = np.maximum.accumulate(np.array([_length(p, rad, o, rmax) for _, p in snaps], float))
    if window is None or window <= 0:
        dts = np.diff(t)
        window = 3.0 * float(np.median(dts)) if source != "remesh" and dts.size else 0.05 * float(np.ptp(t))
        window = max(window, 2.0 * float(np.median(dts)) if dts.size else 0.0)
    return {"t": t, "L": L, "v": _speed(t, L, window), "origin": o, "source": source, "window": window}


def rayleigh_speed(workdir, part=None, case=None) -> float | None:
    """Rayleigh wave speed (m/s) of the material of the part (isotropic elasticity), None otherwise; case of
    the job folder, or case when it cannot be read.
    """
    from .results import _case_file
    from . import materials as matlib
    try:
        try:
            case = json.loads(_case_file(workdir).read_text(encoding="utf-8"))
        except OSError:
            if case is None:
                raise
        p = next((q for q in case["parts"] if part is None or q["name"] == part), None)
        spec = matlib.normalize(case["materials"][p["material"]])
        if spec.get("family") == "user":
            E, nu = float(spec["vumat"]["E"]), float(spec["vumat"]["nu"])
        else:
            prm = spec["elasticity"]["params"]
            E, nu = float(prm["E"]), float(prm["nu"])
        rho = float(spec["rho"])
    except (OSError, KeyError, TypeError, ValueError, StopIteration, json.JSONDecodeError):
        return None
    cs = np.sqrt(E / (2 * (1 + nu)) / rho)
    return float(cs * (0.862 + 1.14 * nu) / (1 + nu))


def export_crack(path, h: dict) -> None:
    """Write the crack history h (time, length, speed) as .csv (separator ";") or tab-separated text."""
    sep = ";" if str(path).lower().endswith(".csv") else "\t"
    with open(path, "w", encoding="utf-8") as f:
        f.write(sep.join(["time (s)", "crack length (m)", "crack speed (m/s)"]) + "\n")
        for a, b, c in zip(h["t"], h["L"], h["v"]):
            f.write(sep.join(f"{x:.9g}" for x in (a, b, c)) + "\n")

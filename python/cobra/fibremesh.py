"""Mesh aligned on a direction (fibres of a ply): a grid of quadrilaterals whose lines follow the given angle,
connected to the outline of the profile by a band of conforming free quadrilaterals.

    nodes, quads = fibre_mesh(entities, h, angle_deg)

Core: square cells of side 2h oriented along the angle (axes e1 = fibre, e2 = normal), kept when they lie
entirely inside the profile, at least h from the outline; each one is split into 2 x 2 quadrilaterals of
side h. Band: the domain between the outline of the profile and the boundary of the core, triangulated (the
vertices of the core boundary are kept), then each triangle split into 3 quadrilaterals: the mid-points of
the core sides fall exactly on the nodes of the 2 x 2 splitting, hence a conforming all-quadrilateral mesh.
"""
from __future__ import annotations

import math

import numpy as np

from . import sketch as sk


def _core_cells(entities, h, angle):
    """Core cells of the fibre grid: returns (grid nodes X (ni, nj, 2), kept cells mask (ni-1, nj-1),
    discretized loops of the profile, sketch analysis). A cell is kept when its 4 corners are inside the
    profile at more than 0.75 h from the outline and its centre is inside; diagonal-only contacts between
    kept cells are removed so that the core boundary has no double point.
    """
    a = sk.analyze(entities)
    th = math.radians(angle)
    e1 = np.array([math.cos(th), math.sin(th)])
    e2 = np.array([-math.sin(th), math.cos(th)])
    polys = [sk.discretize_loop(L, a["size"] / 1500.0) for L in a["loops"]]
    P = np.vstack(polys)
    s1, s2 = P @ e1, P @ e2
    H = 2.0 * h
    i0, i1 = math.floor(s1.min() / H) - 1, math.ceil(s1.max() / H) + 1
    j0, j1 = math.floor(s2.min() / H) - 1, math.ceil(s2.max() / H) + 1
    I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
    X = (I * H)[..., None] * e1 + (J * H)[..., None] * e2           # grid nodes (ni, nj, 2)
    ni, nj = X.shape[:2]
    pts = X.reshape(-1, 2)
    A_ = np.vstack(polys); B_ = np.vstack([np.roll(p_, -1, axis=0) for p_ in polys])
    inside = sk.points_in_polygons(pts, polys) & (sk.distance_to_segments(pts, A_, B_) >= 0.75 * h)
    inside = inside.reshape(ni, nj)
    keep = inside[:-1, :-1] & inside[1:, :-1] & inside[1:, 1:] & inside[:-1, 1:]
    # centres of the cells inside the profile (a cell straddling a hole is excluded)
    cen = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[1:, 1:] + X[:-1, 1:]).reshape(-1, 2)
    keep &= sk.points_in_polygons(cen, polys).reshape(keep.shape)
    # no single-vertex contact between kept cells (core boundary without double point)
    for _ in range(50):
        bad = np.zeros_like(keep)
        d1 = keep[:-1, :-1] & keep[1:, 1:] & ~keep[1:, :-1] & ~keep[:-1, 1:]
        d2 = keep[1:, :-1] & keep[:-1, 1:] & ~keep[:-1, :-1] & ~keep[1:, 1:]
        bad[:-1, :-1] |= d1
        bad[1:, :-1] |= d2
        if not bad.any():
            break
        keep &= ~bad
    return X, keep, polys, a


def fibre_mesh(entities, h, angle_deg=0.0):
    """Mesh aligned on the angle angle_deg (degrees, from the u axis of the sketch): (nodes (N, 2), quads).

    Raises SketchError when the profile is too small for the element size, when the core boundary is
    irregular or the band too thin, or when the band contains inverted elements.
    """
    X, keep, polys, a = _core_cells(entities, h, angle_deg)
    ni, nj = X.shape[:2]
    if not keep.any():
        raise sk.SketchError("fibre-aligned mesh: profile too small for the element size (no grid cell inside)")
    # core: 2 x 2 cells
    gid = -np.ones((ni, nj), np.int64)
    used = np.zeros((ni, nj), bool)
    ci, cj = np.nonzero(keep)
    for di in (0, 1):
        for dj in (0, 1):
            used[ci + di, cj + dj] = True
    gid[used] = np.arange(int(used.sum()))
    nodes = [X[used]]
    nb = int(used.sum())
    # edge mid-points and cell centres
    mid = {}

    def node(P):
        """Append the point P to the node list and return its index."""
        nonlocal nb
        nodes.append(np.atleast_2d(P))
        nb += 1
        return nb - 1

    def emid(p, q):
        """Index of the mid-point node of the grid edge p-q (created once, shared by both cells)."""
        k = (min(p, q), max(p, q))
        if k not in mid:
            A_ = X.reshape(-1, 2)
            mid[k] = node(0.5 * (Xg[p] + Xg[q]))
            _ = A_
        return mid[k]
    Xg = {}
    for (i, j), g in zip(zip(*np.nonzero(used)), gid[used]):
        Xg[int(g)] = X[i, j]
    quads = []
    for i, j in zip(ci, cj):
        v0, v1, v2, v3 = gid[i, j], gid[i + 1, j], gid[i + 1, j + 1], gid[i, j + 1]
        m01, m12, m23, m30 = emid(v0, v1), emid(v1, v2), emid(v2, v3), emid(v3, v0)
        c = node(0.25 * (X[i, j] + X[i + 1, j] + X[i + 1, j + 1] + X[i, j + 1]))
        quads += [[v0, m01, c, m30], [m01, v1, m12, c], [c, m12, v2, m23], [m30, c, m23, v3]]
    core_nodes = np.vstack(nodes)
    core_q = np.array(quads, np.int64)
    # core boundary: edges of the large cells present only once -> loops
    ce = {}
    for i, j in zip(ci, cj):
        v = [gid[i, j], gid[i + 1, j], gid[i + 1, j + 1], gid[i, j + 1]]
        for k in range(4):
            e = (v[k], v[(k + 1) % 4])
            key = (min(e), max(e))
            ce[key] = ce.get(key, 0) + 1
    bedges = [k for k, n in ce.items() if n == 1]
    nbr = {}
    for p, q in bedges:
        nbr.setdefault(p, []).append(q); nbr.setdefault(q, []).append(p)
    if any(len(v) != 2 for v in nbr.values()):
        raise sk.SketchError("fibre-aligned mesh: irregular grid boundary (element size too large?)")
    loops, seen = [], set()
    for s in nbr:
        if s in seen:
            continue
        L, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nx = [q for q in nbr[cur] if q != prev]
            nxt = nx[0] if prev is not None else nbr[cur][0]
            if nxt == s:
                break
            L.append(nxt); seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(np.array([Xg[g] for g in L]))
    # band: profile outline (step 2h) + core boundaries (grid vertices)
    prof = [sk.discretize_loop(L, 2.0 * h) for L in a["loops"]]
    P, tri, final = sk.free_triangles(prof + loops, 2.0 * h, return_loops=True)
    if sum(len(x) for x in final) != sum(len(x) for x in prof + loops):
        raise sk.SketchError("fibre-aligned mesh: boundary band too thin for the element size")
    ar = sk._tri_area(P, tri)
    tri[ar < 0] = tri[ar < 0][:, [0, 2, 1]]
    bn, bq = sk.tris_to_quads(P, tri)
    # mid-points of the edges on the profile outline brought back onto the curves (arcs)
    bmask = sk._boundary_mask(bq, len(bn))
    Ap = np.vstack(prof)
    from .partition import _param
    curves = [c for L in a["loops"] for c in L if c.kind != "line"]
    for i in np.nonzero(bmask)[0]:
        if i < len(P):
            continue
        for c in curves:
            t, d = _param(c, bn[i])
            if d <= 0.3 * h:
                bn[i] = c.points([min(max(t, 0.0), 1.0)])[0]
                break
    _ = Ap
    fixed = bmask.copy()
    bn = sk.smooth(bn, bq, iters=10, fixed=fixed)
    size = float(np.ptp(np.vstack([core_nodes, bn]), axis=0).max())
    allP = np.vstack([core_nodes, bn])
    allQ = np.vstack([core_q, bq + len(core_nodes)])
    allP, allQ = sk._merge_points(allP, allQ, 1e-7 * size)
    v = sk._tri_area(allP, allQ[:, :3]) + sk._tri_area(allP, allQ[:, [0, 2, 3]])
    allQ[v < 0] = allQ[v < 0][:, [0, 3, 2, 1]]
    if not sk._quad_ok(allP, allQ).all():
        raise sk.SketchError("fibre-aligned mesh: inverted elements in the boundary band")
    return allP, allQ

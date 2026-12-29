"""Material orientation generated from the skeleton line (mean line) of a part.

    line = skeleton_line(centroids, volumes)          # polyline (k, 3) at the centroid of the sections
    axes = skeleton_axes(centroids, line)             # (nel, 3, 3): columns = axes 1, 2, 3

Skeleton line: mean line followed slice by slice - centroid (element centres weighted by their volume) of
the section perpendicular to the current direction, starting from the end of the part along its principal
axis of inertia; it follows curved parts (elbow) and stays at the centroid of the sections in widened zones
(head of a bone).

Frame of an element: nearest segment of the line to its centre; axis 1 = direction of the segment; axis 3 =
direction from the segment to the element centre, perpendicular to axis 1 (in the plane formed by the segment
and the centre); axis 2 = axis 3 x axis 1 (right-handed orthonormal frame). Element on the line (axis 3
undefined): axis 3 of the nearest neighbouring element, otherwise a fixed perpendicular direction.

Storage in a part: part["orientation"] = {"method": "skeleton", "line": [[x, y, z], ...]} (frame of the part,
before its translation / transformations).
"""
from __future__ import annotations

import numpy as np


def _project(P, line):
    """(curvilinear abscissa, segment index, projected point) of the points P on the polyline."""
    A, B = line[:-1], line[1:]
    d = B - A
    L = np.linalg.norm(d, axis=1)
    L2 = np.maximum(L ** 2, 1e-300)
    s0 = np.concatenate([[0.0], np.cumsum(L)])
    best = np.full(len(P), np.inf)
    seg = np.zeros(len(P), np.int64)
    tt = np.zeros(len(P))
    for k in range(len(A)):                              # loop over the segments (few of them)
        t = np.clip((P - A[k]) @ d[k] / L2[k], 0.0, 1.0)
        Q = A[k] + t[:, None] * d[k]
        dist = np.einsum("ij,ij->i", P - Q, P - Q)
        m = dist < best
        best[m], seg[m], tt[m] = dist[m], k, t[m]
    Q = A[seg] + tt[:, None] * d[seg]
    return s0[seg] + tt * L[seg], seg, Q


def skeleton_line(C, V=None, n_seg=None):
    """Skeleton line (polyline (k, 3)) of the element centres C (volumes V: weights): the mean line is
    followed slice by slice - start at the end of the part along its principal axis of inertia; at each step,
    the slice of elements perpendicular to the current direction (thickness = step) gives the next point, the
    centroid of the section (nearby elements only: the other branches of a curved part are ignored); the
    direction follows the line. Light final smoothing. n_seg: number of steps (default from the size).
    """
    C = np.asarray(C, float)
    V = np.ones(len(C)) if V is None else np.abs(np.asarray(V, float))
    W = V / V.sum()
    g = W @ C
    X = C - g
    M = (X * W[:, None]).T @ X
    _, vec = np.linalg.eigh(M)
    a = vec[:, -1]
    s = X @ a
    lo, hi = float(s.min()), float(s.max())
    L = hi - lo
    if L <= 0:
        return np.vstack([g, g])
    hel = float(np.mean(V) ** (1.0 / 3.0))               # mean element size
    if n_seg is None:
        n_seg = int(np.clip(round(L / (3.0 * hel)), 12, 80))
    ds = L / n_seg
    from scipy.spatial import cKDTree

    link = 3.0 * hel                                     # neighbourhood distance of the element centres

    def section(q, t, R):
        """Section of the part by the slice |(C - q).t| <= ds/2: connected piece nearest to q (the other branches
        of a curved part are ignored) -> (centroid, radius) or None.
        """
        h = (C - q) @ t
        idx = np.nonzero(np.abs(h) <= 0.5 * ds)[0]
        if not idx.size:
            return None
        Q = C[idx]
        if len(idx) > 1:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            pr = cKDTree(Q).query_pairs(link, output_type="ndarray")
            g_ = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx))) if len(pr) \
                else coo_matrix((len(idx), len(idx)))
            ncomp, lab = connected_components(g_, directed=False)
            if ncomp > 1:
                dq = np.linalg.norm(Q - q, axis=1)
                best = lab[int(np.argmin(dq))]
                if float(dq.min()) > R:
                    return None
                idx = idx[lab == best]
                Q = C[idx]
        if W[idx].sum() <= 0:
            return None
        c = (W[idx] @ Q) / W[idx].sum()
        c = c - ((c - q) @ t) * t                        # point in the plane of the slice
        r = float(np.max(np.linalg.norm(Q - c, axis=1)))
        return c, max(r, hel)
    def end_slab(sign):
        """(centroid, radius) of the end slab of the part along the principal axis (sign +1: low end, -1: high)."""
        sl = (s <= lo + ds) if sign > 0 else (s >= hi - ds)
        p_ = (W[sl] @ C[sl]) / W[sl].sum()
        p_ = p_ - ((p_ - g) @ a - ((lo + 0.5 * ds) if sign > 0 else (hi - 0.5 * ds))) * a
        rel = C[sl] - p_
        r_ = float(np.max(np.linalg.norm(rel - np.outer(rel @ a, a), axis=1)))
        return p_, r_
    pa_, ra_ = end_slab(1)
    pb_, rb_ = end_slab(-1)
    if rb_ < ra_:                                        # start from the thinner end (shaft of a bone)
        a = -a
        s = -s
        lo, hi = -hi, -lo
        p, r0 = pb_, rb_
    else:
        p, r0 = pa_, ra_
    t, R = a.copy(), max(r0, hel)
    pts = [p]
    for _ in range(4 * n_seg):
        q = pts[-1] + t * ds
        sec = section(q, t, R + 2.0 * ds)
        if sec is None:
            break
        c, r = sec
        lat = float(np.linalg.norm(c - q))
        pts.append(c)                                    # c in the plane of the slice: step ds along t
        R = 0.5 * R + 0.5 * r
        if lat > 0.5 * ds:                               # lateral jump (wide section, end of the part):
            continue                                     # direction kept
        # direction: chord over a length at least equal to the radius of the section (wide sections: the
        # direction follows the overall shape, not the variations from one slice to the next); radius of
        # curvature of the line >= 2 x radius of the section
        m = int(min(len(pts) - 1, max(1, np.ceil(1.5 * R / ds))))
        tn = pts[-1] - pts[-1 - m]
        tn /= max(np.linalg.norm(tn), 1e-300)
        cs = float(tn @ t)
        cmax = float(np.cos(min(np.radians(8.0), np.arctan(ds / (2.0 * R)))))
        if cs < cmax:                                    # limited rotation
            w_ = tn - cs * t
            w_ /= max(np.linalg.norm(w_), 1e-300)
            tn = cmax * t + np.sqrt(1 - cmax ** 2) * w_
        t = tn / np.linalg.norm(tn)
    line = np.array(pts)
    if len(line) < 2:
        return g + np.array([lo, hi])[:, None] * a
    for _ in range(2):                                   # light smoothing (ends fixed)
        line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    k_ = max(1, min(len(line) - 1, int(np.ceil(1.5 * R / ds))))
    for end, nb in ((0, k_), (-1, -1 - k_)):             # ends extended to the end of the part
        tt = line[end] - line[nb]                        # (mean direction of the last points)
        tt /= max(np.linalg.norm(tt), 1e-300)
        near = np.linalg.norm(C - line[end], axis=1) <= 2.0 * R + 2 * ds
        ext = float(np.max((C[near] - line[end]) @ tt)) if near.any() else 0.0
        if ext > 0:
            line[end] = line[end] + ext * tt
    return line


def skeleton_axes(C, line):
    """Material axes (nel, 3, 3), columns = axes 1, 2, 3, of the elements of centres C (see the module)."""
    C = np.asarray(C, float)
    line = np.asarray(line, float)
    _, seg, Q = _project(C, line)
    d = line[1:] - line[:-1]
    e1 = d[seg] / np.maximum(np.linalg.norm(d[seg], axis=1), 1e-300)[:, None]
    r = C - Q
    r -= np.einsum("ij,ij->i", r, e1)[:, None] * e1
    nr = np.linalg.norm(r, axis=1)
    scale = float(np.median(nr)) if len(nr) else 1.0
    bad = nr <= 1e-6 * max(scale, 1e-300)
    if bad.any():                                        # element on the line: axis 3 of a neighbour, otherwise a fixed direction
        good = np.nonzero(~bad)[0]
        if good.size:
            from scipy.spatial import cKDTree
            _, j = cKDTree(C[good]).query(C[bad])
            r[bad] = r[good[j]] / nr[good[j]][:, None]
            r[bad] -= np.einsum("ij,ij->i", r[bad], e1[bad])[:, None] * e1[bad]
        for i in np.nonzero(bad)[0]:
            if np.linalg.norm(r[i]) <= 1e-9:
                ref = np.eye(3)[int(np.argmin(np.abs(e1[i])))]
                r[i] = ref - (ref @ e1[i]) * e1[i]
        nr = np.linalg.norm(r, axis=1)
    e3 = r / np.maximum(nr, 1e-300)[:, None]
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=2)


def element_centroids(nodes, conn):
    """Centres of the elements (mean of their nodes)."""
    return nodes[conn].mean(axis=1)

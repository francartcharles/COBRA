"""Generators of simple structured meshes (for tests and examples), random perturbation of hexahedral
meshes, and hybrid meshes (poor hexahedra replaced by tetrahedra).

For real geometries, import an external mesh (Gmsh through meshio, .inp file, ...) and pass the nodes /
connectivity to Model.
"""
from __future__ import annotations

import numpy as np


def box_hex(lx, ly, lz, nx, ny, nz, origin=(0.0, 0.0, 0.0)):
    """Box meshed with hexahedra. Returns (nodes (N, 3), conn (E, 8))."""
    from . import meshkern
    return meshkern.box_hex(np.linspace(0, lx, nx + 1) + origin[0], np.linspace(0, ly, ny + 1) + origin[1],
                            np.linspace(0, lz, nz + 1) + origin[2])


def quarter_disk_quads(R, n_core, n_ring, core_ratio=0.5):
    """Quarter disk (x >= 0, y >= 0) meshed with quadrilaterals by an O-grid: a central square of side
    core_ratio * R and a ring of n_ring layers. Returns (nodes (N, 2), quads (M, 4)).
    """
    a = core_ratio * R
    pts = {}
    nodes = []

    def nid(key, xy):
        """Index of the node key (created at position xy the first time)."""
        if key not in pts:
            pts[key] = len(nodes)
            nodes.append(xy)
        return pts[key]

    # central square
    for j in range(n_core + 1):
        for i in range(n_core + 1):
            nid(("c", i, j), (a * i / n_core, a * j / n_core))
    quads = []
    for j in range(n_core):
        for i in range(n_core):
            quads.append([pts[("c", i, j)], pts[("c", i + 1, j)], pts[("c", i + 1, j + 1)], pts[("c", i, j + 1)]])

    # ring: boundary of the square (x=a then y=a) connected to the circle
    def inner(s):
        """Key of the node of the square boundary at the arc position s (x = a side, then y = a side)."""
        return ("c", n_core, s) if s <= n_core else ("c", 2 * n_core - s, n_core)

    ns = 2 * n_core
    ring = {}
    for s in range(ns + 1):
        p_in = np.array(nodes[pts[inner(s)]])
        th = 0.5 * np.pi * s / ns
        p_out = R * np.array([np.cos(th), np.sin(th)])
        ring[(s, 0)] = pts[inner(s)]
        for l in range(1, n_ring + 1):
            w = l / n_ring
            ring[(s, l)] = nid(("r", s, l), tuple((1 - w) * p_in + w * p_out))
    for s in range(ns):
        for l in range(n_ring):
            quads.append([ring[(s, l)], ring[(s + 1, l)], ring[(s + 1, l + 1)], ring[(s, l + 1)]])

    nodes = np.array(nodes, dtype=float)
    quads = np.array(quads, dtype=np.int64)
    # counter-clockwise orientation
    p = nodes[quads]
    area = 0.5 * np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, 1) - np.roll(p[:, :, 0], -1, 1) * p[:, :, 1], axis=1)
    quads[area < 0] = quads[area < 0][:, ::-1]
    return nodes, quads


def extrude_quads(nodes2d, quads, zs):
    """Extrusion of a 2D quadrilateral mesh along z (increasing zs) into hexahedra."""
    n2, nl = nodes2d.shape[0], len(zs)
    nodes = np.column_stack([np.tile(nodes2d, (nl, 1)), np.repeat(zs, n2)])
    conn = np.concatenate([np.hstack([quads + k * n2, quads + (k + 1) * n2]) for k in range(nl - 1)])
    return nodes, conn


def quarter_cylinder_hex(R, L, n_core, n_ring, n_z):
    """Quarter cylinder of axis z (0 <= z <= L), symmetry planes x=0 and y=0."""
    n2d, q = quarter_disk_quads(R, n_core, n_ring)
    return extrude_quads(n2d, q, np.linspace(0.0, L, n_z + 1))


def hex_to_tet24(nodes, conn):
    """Split each hexahedron into 24 tetrahedra (face centres + centre).

    The face centre nodes are shared between neighbouring hexahedra, which guarantees a conforming mesh
    whatever the orientation of the elements.
    """
    faces = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    ne, nn = conn.shape[0], nodes.shape[0]
    fnodes = conn[:, faces]                            # (ne, 6, 4)
    key = np.sort(fnodes, axis=2).reshape(-1, 4)
    ukey, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    fcent = nodes[ukey].mean(axis=1)
    ccent = nodes[conn].mean(axis=1)
    new_nodes = np.vstack([nodes, fcent, ccent])
    fid = (nn + inv).reshape(ne, 6)
    cid = nn + ukey.shape[0] + np.arange(ne)
    tets = []
    for f in range(6):
        for e in range(4):
            a = fnodes[:, f, e]
            b = fnodes[:, f, (e + 1) % 4]
            tets.append(np.column_stack([b, a, fid[:, f], cid]))   # positive volume
    return new_nodes, np.concatenate(tets)


# --------------------------------------------------------------------------
# "Random" mesh: perturbed nodes (topology kept)
# --------------------------------------------------------------------------
_HEX_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
                       [0, 4], [1, 5], [2, 6], [3, 7]])
_HEX_NB = np.array([[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]])


def hex_corner_ratios(nodes, conn):
    """Corner Jacobians of the hexahedra divided by the mean Jacobian: (E, 8), 1 for a cube."""
    x = nodes[conn]                                            # (E, 8, 3)
    ed = x[:, _HEX_NB, :] - x[:, :, None, :]                   # (E, 8, 3 neighbours, 3)
    det = np.linalg.det(np.transpose(ed, (0, 1, 3, 2)))        # (E, 8)
    return det / np.maximum(det.mean(axis=1, keepdims=True), 1e-300)


def hex_corner_min(nodes, conn):
    """Smallest corner Jacobian divided by the mean Jacobian, per hexahedron (compiled kernel)."""
    from . import meshkern
    return meshkern.hex_corner_min(nodes, conn, 0)


def perturb_hex(nodes, conn, amplitude=0.3, seed=0, min_ratio=0.2):
    """Move the nodes of a hexahedral mesh randomly: inner nodes in all directions, nodes of plane faces in
    the plane of the face; edges, corners and curved surfaces fixed (geometry and total volume exactly kept).
    Amplitude = fraction of the smallest neighbouring edge. Moves that spoil an element too much (relative
    corner Jacobian < min_ratio) are halved, iteratively.
    """
    from .interactions import side_faces
    rng = np.random.default_rng(seed)
    nodes = np.asarray(nodes, dtype=float)
    nn = nodes.shape[0]
    # smallest edge length around each node
    e = conn[:, _HEX_EDGES].reshape(-1, 2)
    le = np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1)
    h = np.full(nn, np.inf)
    np.minimum.at(h, e[:, 0], le); np.minimum.at(h, e[:, 1], le)
    # exterior faces and normals
    fn, own = side_faces([("C3D8R", conn)], [0])
    ext = fn[own[:, 2] < 0]
    p = nodes[ext]
    nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    n_sum = np.zeros((nn, 3)); n_cnt = np.zeros(nn); n_ref = np.zeros((nn, 3)); planar = np.ones(nn, bool)
    for k in range(4):
        idx = ext[:, k]
        first = n_cnt[idx] == 0
        n_ref[idx[first]] = nrm[first]
        np.add.at(n_sum, idx, nrm); np.add.at(n_cnt, idx, 1)
    for k in range(4):                                          # all the normals parallel?
        idx = ext[:, k]
        bad = np.abs(np.einsum("ij,ij->i", n_ref[idx], nrm)) < 1.0 - 1e-9
        planar[idx[bad]] = False
    boundary = n_cnt > 0
    d = rng.uniform(-1.0, 1.0, (nn, 3))
    d *= (amplitude * np.where(np.isfinite(h), h, 0.0) / np.sqrt(3.0))[:, None]
    nb = boundary & planar                                       # sliding in the plane of the face
    d[nb] -= np.einsum("ij,ij->i", d[nb], n_ref[nb])[:, None] * n_ref[nb]
    d[boundary & ~planar] = 0.0
    scale = np.ones(nn)
    for _ in range(12):
        new = nodes + d * scale[:, None]
        r = hex_corner_min(new, conn)
        bad = r < min_ratio
        if not bad.any():
            return new
        scale[np.unique(conn[bad])] *= 0.5
    scale[np.unique(conn[hex_corner_min(nodes + d * scale[:, None], conn) < min_ratio])] = 0.0
    return nodes + d * scale[:, None]


# --------------------------------------------------------------------------
# Hybrid C3D8R + C3D4 mesh: poor quality hexahedra replaced by tetrahedra
# --------------------------------------------------------------------------
_HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])


def _hex_volume(nodes, conn):
    """Volume of the hexahedra (faces triangulated around their centre; degenerate elements included)."""
    from . import meshkern
    return meshkern.hex_volumes_tri(nodes, conn)


def tet_quality(nodes, conn):
    """Quality of the tetrahedra: 6 sqrt(2) V / l_rms^3 (1 for the regular tetrahedron, <= 0 if inverted)."""
    from . import meshkern
    return meshkern.tet_quality(nodes, conn)


def hex_quality(nodes, conn):
    """Quality of the hexahedra: smallest corner Jacobian over the mean Jacobian (1: cube, 0: degenerate
    element, < 0: inverted corner).
    """
    from . import meshkern
    return meshkern.hex_corner_min(nodes, conn, 1)


def hybridize(nodes, conn, threshold=0.2, min_tet_quality=0.02):
    """Replace the hexahedra whose quality (hex_quality) is below threshold by tetrahedra, when these are
    valid and of quality >= min_tet_quality: each face is cut along the diagonal from its lowest-numbered node
    (identical splitting on both sides: conforming mesh between replaced elements, common nodes with the
    neighbouring hexahedra), then connected to an apex (a corner, or a node added at the element centre). The
    degenerate faces and tetrahedra (nodes merged on an axis of revolution) are removed. Returns (nodes,
    hexahedra, tetrahedra, statistics).
    """
    nodes = np.asarray(nodes, float)
    conn = np.asarray(conn, np.int64)
    q = hex_quality(nodes, conn)
    cand = np.nonzero(q < threshold)[0]
    stats = {"hex_total": int(conn.shape[0]), "bad": int(cand.size), "replaced": 0, "kept_bad": 0,
             "tets": 0, "q_hex_min": float(q.min()) if q.size else 1.0}
    if cand.size == 0:
        return nodes, conn, np.zeros((0, 4), np.int64), stats
    nn, m = nodes.shape[0], cand.size
    C = conn[cand]                                          # (m, 8)
    srt = np.sort(C, axis=1)
    first = np.ones_like(srt, bool); first[:, 1:] = srt[:, 1:] != srt[:, :-1]
    ctr = (nodes[srt] * first[..., None]).sum(axis=1) / first.sum(axis=1, keepdims=True)
    cid = nn + np.arange(m)
    tris = []                                               # 12 boundary triangles per element (m, 12, 3)
    for f in _HEX_FACES:
        fa = C[:, f]
        am = np.argmin(fa, axis=1)
        diag_ac = (am == 0) | (am == 2)
        a, b, c, d = fa.T
        tris.append(np.where(diag_ac[:, None], np.column_stack([a, b, c]), np.column_stack([a, b, d])))
        tris.append(np.where(diag_ac[:, None], np.column_stack([a, c, d]), np.column_stack([b, c, d])))
    tris = np.stack(tris, axis=1)
    tris = tris[:, :, [1, 0, 2]]                            # outward face -> positive volume with the apex
    allx = np.vstack([nodes, ctr])
    vref = _hex_volume(nodes, C)
    best_q = np.full(m, -np.inf); best_k = np.full(m, -1)
    options = [C[:, k] for k in range(8)] + [cid]           # apex of the star: a corner or the centre
    for k, apex in enumerate(options):
        T = np.concatenate([tris, np.repeat(apex[:, None, None], 12, axis=1)], axis=2).reshape(-1, 4)
        own = np.repeat(np.arange(m), 12)
        nondeg = ((T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
                  & (T[:, 3] != T[:, 0]) & (T[:, 3] != T[:, 1]) & (T[:, 3] != T[:, 2]))
        tq = tet_quality(allx, T)
        x = allx[T]
        vol = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0
        worst = np.full(m, np.inf)                           # inverted tetrahedron -> negative quality
        flat = np.abs(vol) <= 1e-9 * np.abs(vref[own]).clip(1e-300)
        use = nondeg & ~flat
        np.minimum.at(worst, own[use], tq[use])
        # apex coplanar with a boundary triangle without belonging to it: face split differently from the
        # neighbour (non-conforming) -> option refused
        bad = np.zeros(m, bool); bad[own[nondeg & flat]] = True
        worst[bad] = -np.inf
        better = worst > best_q
        best_q[better], best_k[better] = worst[better], k
    ok = best_q >= min_tet_quality
    stats["kept_bad"] = int((~ok).sum())
    replaced = np.zeros(conn.shape[0], bool); replaced[cand[ok]] = True
    use_ctr = ok & (best_k == 8)
    renum = np.full(m, -1, np.int64); renum[use_ctr] = nn + np.arange(int(use_ctr.sum()))
    tets = []
    for k in range(9):
        sel = np.nonzero(ok & (best_k == k))[0]
        if sel.size == 0:
            continue
        apex = C[sel, k] if k < 8 else renum[sel]
        T = np.concatenate([tris[sel], np.repeat(apex[:, None, None], 12, axis=1)], axis=2).reshape(-1, 4)
        x = np.vstack([nodes, ctr[use_ctr]])[T]
        vol = np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0
        own = np.repeat(sel, 12)
        srt = np.sort(T, axis=1)
        nondeg = (srt[:, 1:] != srt[:, :-1]).all(axis=1) & (vol > 1e-9 * np.abs(vref[own]))
        tets.append(T[nondeg])
    stats["replaced"] = int(replaced.sum())
    if not tets:
        return nodes, conn, np.zeros((0, 4), np.int64), stats
    nodes = np.vstack([nodes, ctr[use_ctr]])
    tets = np.vstack(tets)
    stats["tets"] = int(tets.shape[0])
    stats["q_tet_min"] = float(tet_quality(nodes, tets).min())
    hexes = conn[~replaced]
    stats["q_hex_min_after"] = float(q[~replaced].min()) if hexes.shape[0] else 1.0
    return nodes, hexes, tets, stats


def hybrid_blocks(nodes, conn, threshold=0.2):
    """(nodes, [(type, connectivity)], message) for the "automatic hybrid" option."""
    nodes, hexes, tets, st = hybridize(nodes, conn, threshold)
    blocks = [(t, c) for t, c in (("C3D8R", hexes), ("C3D4", tets)) if c.shape[0]]
    if st["bad"] == 0:
        msg = f"hybrid: no hexahedron with quality < {threshold:g} (all-C3D8R mesh)"
    else:
        msg = (f"hybrid: {st['replaced']} hexahedron(s) with quality < {threshold:g} replaced by "
               f"{st['tets']} C3D4 (min. quality {st.get('q_tet_min', 0):.2f})")
        if st["kept_bad"]:
            msg += f", {st['kept_bad']} kept (tetrahedral split not better)"
    return nodes, blocks, msg

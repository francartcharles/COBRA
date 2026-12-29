"""Selection of nodes with a rectangle (or circle) in the 3D view, and surface picking.

The geometric part (screen projection) is pure numpy and testable; the "visible nodes" part uses the
vtkHardwareSelector of VTK.
"""
from __future__ import annotations

import numpy as np


def project_to_widget(points: np.ndarray, M: np.ndarray, width: float, height: float):
    """Project 3D points to Qt widget coordinates (origin at the top left).
    M: 4x4 "composite projection" matrix of the camera (world -> NDC).
    """
    hom = np.hstack([points, np.ones((points.shape[0], 1))]) @ M.T
    w = hom[:, 3:4]
    w[np.abs(w) < 1e-300] = 1e-300
    ndc = hom[:, :3] / w
    xq = (ndc[:, 0] + 1.0) * 0.5 * width
    yq = (1.0 - ndc[:, 1]) * 0.5 * height
    in_front = (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)
    return xq, yq, in_front


def nodes_in_rect(points, ids, M, width, height, rect):
    """Nodes (among ids) whose projection falls into rect = (x0, y0, x1, y1) in Qt pixels."""
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    xq, yq, ok = project_to_widget(points[ids], M, width, height)
    x0, y0, x1, y1 = rect
    m = ok & (xq >= x0) & (xq <= x1) & (yq >= y0) & (yq <= y1)
    return ids[m]


def nodes_in_circle(points, ids, M, width, height, circle):
    """Nodes (among ids) whose projection falls into the circle (cx, cy, r) in Qt pixels."""
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    xq, yq, ok = project_to_widget(points[ids], M, width, height)
    cx, cy, r = circle
    m = ok & ((xq - cx) ** 2 + (yq - cy) ** 2 <= r * r)
    return ids[m]


def combine(current: np.ndarray, new: np.ndarray, mode: str) -> np.ndarray:
    """Combine a selection with a new one; mode: 'replace' | 'add' | 'remove'."""
    if mode == "add":
        return np.union1d(current, new)
    if mode == "remove":
        return np.setdiff1d(current, new)
    return np.unique(new)


def camera_matrix(renderer) -> np.ndarray:
    """4x4 composite projection matrix (world -> NDC) of the active camera of the renderer."""
    cam = renderer.GetActiveCamera()
    m = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1, 1)
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


def visible_cells(renderer, actor, area_device):
    """Ids of the cells of the actor visible in the area (x0, y0, x1, y1), in pixels of the render window
    (origin at the bottom left).
    """
    from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkSelectionNode
    from vtkmodules.vtkRenderingCore import vtkHardwareSelector
    from vtkmodules.util.numpy_support import vtk_to_numpy

    sel = vtkHardwareSelector()
    sel.SetRenderer(renderer)
    x0, y0, x1, y1 = [int(round(v)) for v in area_device]
    sel.SetArea(max(x0, 0), max(y0, 0), max(x1, 0), max(y1, 0))
    sel.SetFieldAssociation(vtkDataObject.FIELD_ASSOCIATION_CELLS)
    res = sel.Select()
    out = []
    if res is None:
        return np.zeros(0, dtype=np.int64)
    for i in range(res.GetNumberOfNodes()):
        node = res.GetNode(i)
        prop = node.GetProperties().Get(vtkSelectionNode.PROP())
        if actor is not None and prop is not None and prop is not actor:
            continue
        lst = node.GetSelectionList()
        if lst is not None and lst.GetNumberOfTuples():
            out.append(vtk_to_numpy(lst).astype(np.int64))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def snap_axis(n, deg: float = 3.0) -> np.ndarray:
    """Unit normal, snapped onto the nearest global axis when the deviation is below deg degrees."""
    n = np.asarray(n, dtype=float)
    n = n / (np.linalg.norm(n) or 1.0)
    k = int(np.argmax(np.abs(n)))
    if abs(n[k]) >= np.cos(np.radians(deg)):
        e = np.zeros(3); e[k] = 1.0
        return e
    return n


def plane_nodes(points, ids, x0, normal, tol) -> np.ndarray:
    """Nodes (among ids) closer than tol to the plane (x0, normal)."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return ids
    n = np.asarray(normal, float); n = n / (np.linalg.norm(n) or 1.0)
    d = np.abs((points[ids] - np.asarray(x0, float)) @ n)
    return ids[d <= tol]


def plane_tolerance(points, conns, frac: float = 0.05) -> float:
    """Coplanarity tolerance: fraction of the median element edge (at least 1e-9 x size)."""
    edges = []
    for c in conns:
        if c.shape[1] >= 2 and len(c):
            edges.append(np.linalg.norm(points[c[:, 1]] - points[c[:, 0]], axis=1))
    size = float(np.ptp(points, axis=0).max()) if len(points) else 1.0
    med = float(np.median(np.concatenate(edges))) if edges else size
    return max(frac * med, 1e-9 * size)


def face_normal_near(xe, pos) -> np.ndarray:
    """Normal of the face of an element (nodes xe) closest to the point pos (hexahedron, tetrahedron)."""
    xe = np.asarray(xe, float)
    if len(xe) == 8:
        faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    elif len(xe) == 4:
        faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
    else:
        return np.array([0.0, 0.0, 1.0])
    best, nb = None, np.array([0.0, 0.0, 1.0])
    for f in faces:
        p = xe[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) == 0:
            continue
        n = n / np.linalg.norm(n)
        d = abs((pos - p.mean(axis=0)) @ n)
        if best is None or d < best:
            best, nb = d, n
    return nb


def surface_faces(points, blocks, block_ids, start_node, pos=None, normal_hint=None, angle_deg: float = 30.0):
    """Geometric surface (planar or curved: cylinder, cone, sphere...) containing the node start_node: skin faces
    of the blocks block_ids, gathered step by step as long as the angle between the normals of two neighbouring
    faces (shared edge) stays below angle_deg - the surface stops at sharp edges.
    Returns (nodes of the surface, faces (nf, 4), -1 for a triangle).
    """
    from ..interactions import side_faces
    fn, own = side_faces(blocks, list(block_ids))
    F = fn[own[:, 2] < 0]
    if F.shape[0] == 0:
        return np.zeros(0, np.int64), F
    P = np.asarray(points, float)
    tri = F[:, 3] < 0
    q = np.where(tri[:, None], F[:, [0, 1, 2, 2]], F)               # triangle: 4th node = 3rd (Newell)
    x = P[q]
    nrm = np.zeros((F.shape[0], 3))
    for k in range(4):                                              # Newell normal
        a, b = x[:, k], x[:, (k + 1) % 4]
        nrm += np.cross(a, b)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
    cen = x.mean(axis=1)
    # start face: containing the node, normal closest to the clicked one (otherwise closest to the point)
    cand = np.nonzero((F == int(start_node)).any(axis=1))[0]
    if cand.size == 0:
        return np.zeros(0, np.int64), F[:0]
    if normal_hint is not None and np.all(np.isfinite(normal_hint)) and np.linalg.norm(normal_hint) > 0:
        h = np.asarray(normal_hint, float) / np.linalg.norm(normal_hint)
        f0 = int(cand[np.argmax(nrm[cand] @ h)])
    elif pos is not None:
        f0 = int(cand[np.argmin(np.linalg.norm(cen[cand] - np.asarray(pos, float), axis=1))])
    else:
        f0 = int(cand[0])
    # edges shared by two skin faces
    eds, owner = [], []
    for k in range(4):
        a, b = F[:, k], np.where(tri & (k == 2), F[:, 0], F[:, (k + 1) % 4])
        valid = ~(tri & (k == 3))
        eds.append(np.column_stack([a, b])[valid]); owner.append(np.nonzero(valid)[0])
    E = np.sort(np.vstack(eds), axis=1)
    O = np.concatenate(owner)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, O = E[order], O[order]
    same = np.all(E[1:] == E[:-1], axis=1)
    i = np.nonzero(same)[0]
    fa, fb = O[i], O[i + 1]
    cosmin = np.cos(np.radians(angle_deg))
    ok = np.einsum("ij,ij->i", nrm[fa], nrm[fb]) >= cosmin
    fa, fb = fa[ok], fb[ok]
    nb = [[] for _ in range(F.shape[0])]
    for u, v in zip(fa.tolist(), fb.tolist()):
        nb[u].append(v); nb[v].append(u)
    seen = np.zeros(F.shape[0], bool); seen[f0] = True
    stack = [f0]
    while stack:
        u = stack.pop()
        for v in nb[u]:
            if not seen[v]:
                seen[v] = True; stack.append(v)
    S = F[seen]
    ids = np.unique(S[S >= 0])
    return ids.astype(np.int64), S

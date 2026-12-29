"""Assembly of the parts: rigid transformations and positioning tools.

Each part carries an ordered list of transformations (key "transforms" of the case):
    {"type": "translate", "vector": [dx, dy, dz]}
    {"type": "rotate", "origin": [x, y, z], "axis": [ax, ay, az], "angle": degrees}

The tools below compute these transformations from points, faces (clouds of nodes), distances or angles,
in the current assembled coordinates.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Elementary transformations
# --------------------------------------------------------------------------
def rotation_matrix(axis, angle_deg) -> np.ndarray:
    """Rotation matrix (3, 3) of angle_deg degrees around axis (Rodrigues formula); raises for a zero axis."""
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n == 0:
        raise ValueError("zero rotation axis")
    a = a / n
    th = np.radians(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def apply_transform(nodes: np.ndarray, tr: dict) -> np.ndarray:
    """Apply one transformation (translate / rotate) to the nodes (n, 3); returns the new coordinates."""
    if tr["type"] == "translate":
        return nodes + np.asarray(tr["vector"], dtype=float)
    if tr["type"] == "rotate":
        o = np.asarray(tr["origin"], dtype=float)
        R = rotation_matrix(tr["axis"], tr["angle"])
        return (nodes - o) @ R.T + o
    raise ValueError(f"unknown transformation: {tr['type']}")


def apply_transforms(nodes: np.ndarray, transforms) -> np.ndarray:
    """Apply the transformations in order."""
    for tr in transforms or []:
        nodes = apply_transform(nodes, tr)
    return nodes


def describe(tr: dict) -> str:
    """Human-readable description of a transformation (for the assembly list of the GUI)."""
    if tr["type"] == "translate":
        v = tr["vector"]
        return f"translation ({v[0]:.4g}, {v[1]:.4g}, {v[2]:.4g}) m"
    o, a = tr["origin"], tr["axis"]
    return (f"rotation {tr['angle']:.4g}° around ({a[0]:.3g}, {a[1]:.3g}, {a[2]:.3g}) "
            f"through ({o[0]:.4g}, {o[1]:.4g}, {o[2]:.4g})")


# --------------------------------------------------------------------------
# Positioning tools (they return a list of transformations)
# --------------------------------------------------------------------------
def translate(vector):
    """Transformation list of a translation by vector."""
    return [{"type": "translate", "vector": [float(v) for v in vector]}]


def point_to_point(a, b):
    """Translation bringing the point a (of the moving part) onto the point b."""
    return translate(np.asarray(b, float) - np.asarray(a, float))


def along(direction, distance):
    """Translation by distance along direction."""
    d = np.asarray(direction, float)
    n = np.linalg.norm(d)
    if n == 0:
        raise ValueError("zero direction")
    return translate(d / n * float(distance))


def point_at_distance(a, b, distance):
    """Translation along the line AB so that the distance A-B becomes distance."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L = np.linalg.norm(ab)
    if L == 0:
        raise ValueError("points A and B coincide")
    return translate(ab / L * (L - float(distance)))


def rotate(origin, axis, angle_deg):
    """Transformation list of a rotation of angle_deg degrees around axis through origin."""
    return [{"type": "rotate", "origin": [float(v) for v in origin], "axis": [float(v) for v in axis],
             "angle": float(angle_deg)}]


def fit_plane(points, outward_ref=None):
    """Mean plane of a cloud of points: (centre, unit normal). If outward_ref (centre of the part) is given,
    the normal is oriented outwards (away from that point). Raises for fewer than 3 or aligned points.
    """
    P = np.asarray(points, float)
    if P.shape[0] < 3:
        raise ValueError("at least 3 nodes are needed to define a face")
    c = P.mean(axis=0)
    _, sv, vt = np.linalg.svd(P - c)
    if sv[1] < 1e-12 * max(sv[0], 1e-300):
        raise ValueError("aligned nodes: undefined face")
    n = vt[2]
    if outward_ref is not None and np.dot(n, c - np.asarray(outward_ref, float)) < 0:
        n = -n
    return c, n / np.linalg.norm(n)


def _align_rotation(n_from, n_to, origin):
    """Rotation (around origin) bringing the vector n_from onto n_to (empty list if already aligned)."""
    a, b = n_from / np.linalg.norm(n_from), n_to / np.linalg.norm(n_to)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1 - 1e-12:
        return []
    if c < -1 + 1e-12:                                   # half turn: any perpendicular axis
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        return rotate(origin, axis, 180.0)
    return rotate(origin, np.cross(a, b), np.degrees(np.arccos(c)))


def face_to_face(moving_pts, moving_center, fixed_pts, fixed_center, offset=0.0, opposed=True, center=True):
    """Face-to-face constraint ("mate"): the moving face is rotated so that its normal is opposite (or
    aligned) to the normal of the fixed face, then translated so that the planes are offset from each other
    (offset > 0: gap, < 0: overlap). center=True also aligns the centres of the faces in the plane.
    """
    cm, nm = fit_plane(moving_pts, moving_center)
    cf, nf = fit_plane(fixed_pts, fixed_center)
    target = -nf if opposed else nf
    ops = _align_rotation(nm, target, cm)
    cm2 = apply_transforms(cm[None], ops)[0]
    if center:
        dest = cf + nf * float(offset)
        ops += translate(dest - cm2)
    else:
        dist = np.dot(cm2 - cf, nf)
        ops += translate(nf * (float(offset) - dist))
    return ops


def _ray_triangles(origins, direction, A, B, C):
    """Smallest distance t >= 0 along direction from each origin to the triangles A, B, C (Moller-Trumbore,
    vectorized by chunks). +inf when there is no intersection.
    """
    d = np.asarray(direction, float)
    e1, e2 = B - A, C - A
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-30
    e1, e2, A, p, det = e1[ok], e2[ok], A[ok], p[ok], det[ok]
    inv = 1.0 / det
    q_cross = None
    out = np.full(origins.shape[0], np.inf)
    step = max(1, 2_000_000 // max(A.shape[0], 1))
    for s0 in range(0, origins.shape[0], step):
        O = origins[s0:s0 + step]
        tv = O[:, None, :] - A[None, :, :]
        u = np.einsum("nij,ij->ni", tv, p) * inv
        q_cross = np.cross(tv, e1[None, :, :])
        v = np.einsum("nij,j->ni", q_cross, d) * inv
        t = np.einsum("nij,ij->ni", q_cross, e2) * inv
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= -1e-12)
        t = np.where(hit, t, np.inf)
        out[s0:s0 + step] = t.min(axis=1)
    return out


def contact_distance(moving_nodes, moving_tris, fixed_nodes_pos, fixed_tris, direction, nodes):
    """Translation distance of the moving part along direction until the first contact with the fixed part
    (rays cast in both directions). nodes: global coordinates (the other node arguments are unused).
    """
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    mt = np.asarray(moving_tris); ft = np.asarray(fixed_tris)
    t1 = _ray_triangles(nodes[np.unique(mt)], d, nodes[ft[:, 0]], nodes[ft[:, 1]], nodes[ft[:, 2]])
    t2 = _ray_triangles(nodes[np.unique(ft)], -d, nodes[mt[:, 0]], nodes[mt[:, 1]], nodes[mt[:, 2]])
    t = min(t1.min(), t2.min())
    if not np.isfinite(t):
        raise ValueError("no contact in this direction")
    return float(t)


def bring_into_contact(nodes, moving_tris, fixed_tris, direction, clearance=0.0):
    """"Bring into contact": translation along direction up to the contact, leaving a clearance."""
    t = contact_distance(None, moving_tris, None, fixed_tris, direction, nodes)
    return along(direction, t - float(clearance))


def angle_between(n1, n2) -> float:
    """Angle in degrees between the vectors n1 and n2."""
    c = np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

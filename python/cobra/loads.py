"""Loads: pressure surfaces, concentrated forces, time amplitudes, spatial amplitudes.

Surfaces
    The exterior faces of the mesh (oriented outwards from their element) are grouped into surfaces:
      - {"type": "seed", "point": [x, y, z], "angle": 30}  : from the face nearest to the clicked point
        (or clicked node), propagation to the neighbouring faces as long as the angle between adjacent
        faces stays below "angle" (degrees) (selection "by angle");
      - {"type": "nodes", "selection": {...}}             : faces whose nodes are all in the node selection
        (mouse rectangle, part, plane, box...).
    An optional "part" key restricts the surface to one part.

Amplitudes
      - {"name", "type": "table", "data": [[t0, a0], [t1, a1], ...]}  (copy-paste from a spreadsheet)
      - {"name", "type": "expression", "expr": "sin(2*pi*5e3*t)"}       function of t, sampled
    Functions available in the expressions: sin, cos, tan, exp, log, sqrt, abs, minimum, maximum, where,
    pi, e, and the shortcuts step(t, t0), ramp(t, t0, t1), smooth(t, t0, t1) (smooth step),
    tri(t, t0, t1, t2) (triangle).
"""
from __future__ import annotations

import ast
import math

import numpy as np

from .interactions import side_faces

N_SAMPLES = 2001


# --------------------------------------------------------------------------
# Surfaces
# --------------------------------------------------------------------------
def exterior_faces(blocks, block_ids=None):
    """Exterior faces (nf, 4) (-1 in 4th column for a triangle), oriented outwards, and their owner element
    (nf, 2) = (block, element). block_ids: blocks considered (all by default).
    """
    ids = list(range(len(blocks))) if block_ids is None else list(block_ids)
    fn, own = side_faces(blocks, ids)
    ext = own[:, 2] < 0
    return fn[ext], own[ext][:, :2]


def face_normals(nodes, faces):
    """Unit normals (nf, 3) and areas (nf,) of the faces (quadrilaterals: from the diagonals). 2D edges
    (a, b, -1, -1): in-plane outward normal (b - a) x e_z and length (per unit thickness / radian: see edge_measure)."""
    faces = np.asarray(faces)
    if faces.shape[0] and faces[:, 2].max() < 0:
        d = nodes[faces[:, 1]] - nodes[faces[:, 0]]
        s = np.column_stack([d[:, 1], -d[:, 0], np.zeros(d.shape[0])])
        a = np.linalg.norm(s, axis=1)
        return s / np.maximum(a, 1e-300)[:, None], a
    tri = faces[:, 3] < 0
    q = np.where(tri[:, None], faces[:, [0, 1, 2, 2]], faces)
    p = nodes[q]
    d1 = np.where(tri[:, None], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    d2 = np.where(tri[:, None], p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    s = 0.5 * np.cross(d1, d2)
    a = np.linalg.norm(s, axis=1)
    return s / np.maximum(a, 1e-300)[:, None], a


def _face_adjacency(faces):
    """Pairs of faces (i, j) sharing an edge (2D edges: sharing a node)."""
    if faces.shape[0] and faces[:, 2].max() < 0:
        rows = np.concatenate([np.column_stack([faces[:, k], np.arange(faces.shape[0])]) for k in (0, 1)])
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        same = rows[1:, 0] == rows[:-1, 0]
        i = np.nonzero(same)[0]
        return rows[i, 1], rows[i + 1, 1]
    tri = faces[:, 3] < 0
    rows = []
    for k in range(4):
        a = faces[:, k]
        b = faces[:, (k + 1) % 4]
        if k == 2:
            b = np.where(tri, faces[:, 0], b)            # triangle: edge 3-1
        valid = (a >= 0) & (b >= 0)
        idx = np.nonzero(valid)[0]
        e = np.sort(np.column_stack([a[idx], b[idx]]), axis=1)
        rows.append(np.column_stack([e, idx]))
    edges = np.concatenate(rows)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    same = np.all(edges[1:, :2] == edges[:-1, :2], axis=1)
    i = np.nonzero(same)[0]
    return edges[i, 2], edges[i + 1, 2]


def nearest_face(nodes, faces, point) -> int:
    """Face nearest to a point (distance to its closest point; on a tie, to its centre)."""
    from .interactions import closest_points
    p = np.asarray(point, dtype=float)
    if faces.shape[0] and faces[:, 2].max() < 0:              # 2D edges: segments (a, b, b)
        q = np.where(faces < 0, faces[:, [1]], faces)
    else:
        q = np.where(faces < 0, faces[:, [0]], faces)
    t1 = q[:, [0, 1, 2]]
    t2 = np.where((faces[:, 3] < 0)[:, None], t1, q[:, [0, 2, 3]])
    d = np.full(faces.shape[0], np.inf)
    for t in (t1, t2):
        a, b, c = nodes[t[:, 0]], nodes[t[:, 1]], nodes[t[:, 2]]
        cp = closest_points(np.broadcast_to(p, a.shape), a, b, c)[0]
        d = np.minimum(d, np.linalg.norm(cp - p, axis=1))
    cen = nodes[q].mean(axis=1)
    dc = np.linalg.norm(cen - p, axis=1)
    tol = 1e-9 * max(np.ptp(nodes, axis=0).max(), 1e-300)
    cand = np.nonzero(d <= d.min() + tol)[0]
    return int(cand[np.argmin(dc[cand])])


def surface_by_angle(nodes, faces, seed_node: int | None = None, angle_deg: float = 30.0,
                     seed_face: int | None = None) -> np.ndarray:
    """Indices of the faces reached from seed_face (or from the faces containing seed_node), crossing the
    edges where the angle between normals is below angle_deg.
    """
    if faces.shape[0] == 0:
        return np.zeros(0, np.int64)
    n, _ = face_normals(nodes, faces)
    fi, fj = _face_adjacency(faces)
    ok = np.einsum("ij,ij->i", n[fi], n[fj]) >= math.cos(math.radians(angle_deg)) - 1e-12
    fi, fj = fi[ok], fj[ok]
    nb = [[] for _ in range(faces.shape[0])]
    for a, b in zip(fi.tolist(), fj.tolist()):
        nb[a].append(b); nb[b].append(a)
    if seed_face is not None:
        seeds = [int(seed_face)]
    else:
        start = np.nonzero(np.any(faces == seed_node, axis=1))[0]
        if start.size == 0:
            return np.zeros(0, np.int64)
        # node on a sharp edge: the face whose normal is closest to the mean
        nm = n[start].sum(axis=0)
        seeds = [int(start[np.argmax(n[start] @ nm)])]
    seen = np.zeros(faces.shape[0], bool)
    seen[seeds] = True
    stack = list(seeds)
    while stack:
        f = stack.pop()
        for g in nb[f]:
            if not seen[g]:
                seen[g] = True; stack.append(g)
    return np.nonzero(seen)[0]


def faces_of_nodes(faces, node_mask) -> np.ndarray:
    """Faces whose nodes are all in node_mask (booleans per node)."""
    f = np.where(faces < 0, faces[:, [0]], faces)
    return np.nonzero(np.all(node_mask[f], axis=1))[0]


def surface_faces(mesh, spec, select_nodes) -> tuple[np.ndarray, np.ndarray]:
    """Faces (nf, 4) and owners (nf, 2) of a surface definition (see the module header).
    select_nodes(mesh, selection) -> node indices (function of case.py).
    """
    part = spec.get("part")
    ids = None
    if part:
        ids = [i for i, bp in enumerate(mesh.block_parts) if bp == part]
        if not ids:
            raise ValueError(f"surface: unknown part '{part}'")
    faces, own = exterior_faces(mesh.blocks, ids)
    t = spec.get("type")
    if t == "seed":
        if faces.shape[0] == 0:
            raise ValueError("empty surface")
        f0 = nearest_face(mesh.nodes, faces, spec["point"])
        sel = surface_by_angle(mesh.nodes, faces, angle_deg=float(spec.get("angle", 30.0)), seed_face=f0)
    elif t == "nodes":
        ids_n = select_nodes(mesh, spec["selection"])
        mask = np.zeros(mesh.nnode, bool); mask[ids_n] = True
        sel = faces_of_nodes(faces, mask)
    else:
        raise ValueError(f"unknown surface type: {t}")
    return faces[sel], own[sel]


def describe_surface(spec) -> str:
    """One-line description of a surface definition."""
    if spec.get("type") == "seed":
        p = spec["point"]
        return f"by angle ({spec.get('angle', 30):g}°) from ({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})"
    return "faces of the node selection"


# --------------------------------------------------------------------------
# Amplitudes
# --------------------------------------------------------------------------
def _smooth(t, t0, t1):
    """Quintic smooth step from 0 at t0 to 1 at t1 (zero slope and curvature at both ends)."""
    x = np.clip((t - t0) / max(t1 - t0, 1e-300), 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


_EXPR_NS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "abs": np.abs, "minimum": np.minimum, "maximum": np.maximum, "where": np.where, "tanh": np.tanh,
    "arctan": np.arctan, "pi": math.pi, "e": math.e,
    "step": lambda t, t0: np.where(t >= t0, 1.0, 0.0),
    "ramp": lambda t, t0, t1: np.clip((t - t0) / max(t1 - t0, 1e-300), 0.0, 1.0),
    "smooth": _smooth,
    "tri": lambda t, t0, t1, t2: np.interp(t, [t0, t1, t2], [0.0, 1.0, 0.0]),
}


_EXPR_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Name,
               ast.Load, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
               ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
               ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert)


def _compile_formula(expr: str, variables, what: str):
    """Compile a formula after checking its syntax tree against a white list: numbers, the variables, the
    functions and constants of _EXPR_NS, arithmetic, comparisons and conditional expressions only (no attribute,
    subscript, lambda, comprehension, string or keyword argument: a case file cannot run arbitrary code)."""
    try:
        tree = ast.parse(expr, f"<{what}>", "eval")
    except SyntaxError as exc:
        raise ValueError(f"{what}: invalid formula '{expr}' ({exc.msg})") from None
    hint = f" (variables: {', '.join(variables)})"
    for nd in ast.walk(tree):
        if not isinstance(nd, _EXPR_NODES):
            raise ValueError(f"{what}: '{type(nd).__name__}' not allowed in '{expr}'")
        if isinstance(nd, ast.Name) and nd.id not in _EXPR_NS and nd.id not in variables:
            raise ValueError(f"{what}: unknown name '{nd.id}' in '{expr}'{hint}")
        if isinstance(nd, ast.Constant) and (isinstance(nd.value, bool) or not isinstance(nd.value, (int, float))):
            raise ValueError(f"{what}: only numbers are allowed as constants in '{expr}'")
        if isinstance(nd, ast.Call) and (nd.keywords or not isinstance(nd.func, ast.Name)
                                         or not callable(_EXPR_NS.get(nd.func.id))):
            raise ValueError(f"{what}: unknown function in '{expr}'")
    return compile(tree, f"<{what}>", "eval")


def eval_expression(expr: str, t: np.ndarray) -> np.ndarray:
    """Evaluate an expression of t (array) in a restricted namespace (formula checked by _compile_formula);
    raises ValueError for unknown names, forbidden constructs or non-finite values.
    """
    code = _compile_formula(expr, ("t",), "amplitude")
    val = eval(code, {"__builtins__": {}}, dict(_EXPR_NS, t=t))   # noqa: S307 (white-listed syntax tree)
    val = np.broadcast_to(np.asarray(val, dtype=float), t.shape).copy()
    if not np.all(np.isfinite(val)):
        raise ValueError(f"amplitude: non-finite values for '{expr}'")
    return val


#: spatial amplitudes of the surface loads: mapping (variables s, r of the formula)
SPATIAL_MAPPINGS = {
    "none": "None (uniform)",
    "linear": "Linear: s = (x − O)·d (signed distance along d), r = |s|",
    "radial": "Radial (spherical): r = |x − O| (distance to the point O)",
    "cylindrical": "Radial (cylindrical): r = distance to the axis (O, d), s = position along the axis",
}


def spatial_coordinates(spec: dict, P) -> tuple:
    """(s, r) at the points P (n, 3) for the spatial amplitude spec (mapping, origin, direction)."""
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    mp = spec.get("mapping", "none")
    o = np.asarray(spec.get("origin", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    X = P - o
    if mp == "radial":
        r = np.linalg.norm(X, axis=1)
        return r, r
    d = np.asarray(spec.get("direction", [1.0, 0.0, 0.0]), dtype=float).reshape(3)
    nd = float(np.linalg.norm(d))
    if not nd > 0:
        raise ValueError("spatial amplitude: zero direction")
    d = d / nd
    s = X @ d
    if mp == "cylindrical":
        return s, np.linalg.norm(X - np.outer(s, d), axis=1)
    return s, np.abs(s)


def spatial_factors(spec: dict | None, P) -> np.ndarray | None:
    """Factors of the spatial amplitude f(s, r, x, y, z) at the points P (n, 3) (face centres, initial
    configuration); None if there is no spatial amplitude. Formula: same functions as the time amplitudes
    (exp, sin, sqrt, where, minimum...), variables s, r (see SPATIAL_MAPPINGS) and x, y, z (m).
    """
    if not spec or spec.get("mapping", "none") == "none":
        return None
    expr = str(spec.get("expr", "")).strip()
    if not expr:
        raise ValueError("spatial amplitude: empty formula")
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    s, r = spatial_coordinates(spec, P)
    var = {"s": s, "r": r, "x": P[:, 0], "y": P[:, 1], "z": P[:, 2]}
    code = _compile_formula(expr, tuple(var), "spatial amplitude")
    with np.errstate(all="ignore"):
        val = eval(code, {"__builtins__": {}}, dict(_EXPR_NS, **var))   # noqa: S307 (white-listed syntax tree)
    val = np.broadcast_to(np.asarray(val, dtype=float), s.shape).copy()
    if not np.all(np.isfinite(val)):
        raise ValueError(f"spatial amplitude: non-finite values for '{expr}'")
    return val


def face_centers(nodes, faces) -> np.ndarray:
    """Centres of the faces (nf, 4) (-1 in 4th column: triangle)."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.shape[0] and faces[:, 2].max() < 0:              # 2D edges: mid-points
        return 0.5 * (nodes[faces[:, 0]] + nodes[faces[:, 1]])
    tri = faces[:, 3] < 0
    X = nodes[np.where(faces < 0, faces[:, :1], faces)]
    c = X[:, :3].sum(axis=1)
    c[~tri] += X[~tri, 3]
    return c / np.where(tri, 3.0, 4.0)[:, None]


def parse_table(text: str) -> np.ndarray:
    """Two columns (time, amplitude) pasted from a spreadsheet or a CSV: tab, semicolon, comma or space
    separators; decimal comma accepted; header lines ignored.
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "\t" in line:
            cells = line.split("\t")
        elif ";" in line:
            cells = line.split(";")
        elif line.count(",") == 1 and " " not in line:
            cells = line.split(",")                     # "0.1,2": comma separator
        else:
            cells = line.replace(",", " ").split() if line.count(",") > 1 else line.split()
        cells = [c.strip().replace(",", ".") for c in cells if c.strip()]
        try:
            vals = [float(c) for c in cells[:2]]
        except ValueError:
            if rows:
                raise ValueError(f"unreadable line: '{line}'") from None
            continue                                    # header
        if len(vals) < 2:
            raise ValueError(f"two columns expected: '{line}'")
        rows.append(vals)
    if not rows:
        raise ValueError("no value read")
    return np.array(rows, dtype=float)


def amplitude_table(amp: dict, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    """(t, a) sent to the solver for an amplitude definition (expressions sampled at N_SAMPLES points over
    [0, t_end]).
    """
    if amp["type"] == "table":
        d = np.asarray(amp["data"], dtype=float).reshape(-1, 2)
        if d.shape[0] == 0:
            raise ValueError(f"amplitude '{amp['name']}' is empty")
        if np.any(np.diff(d[:, 0]) < 0):
            raise ValueError(f"amplitude '{amp['name']}': times not increasing")
        return d[:, 0].copy(), d[:, 1].copy()
    if amp["type"] == "expression":
        t = np.linspace(0.0, t_end, N_SAMPLES)
        try:
            return t, eval_expression(amp["expr"], t)
        except SyntaxError as exc:
            raise ValueError(f"amplitude '{amp['name']}': invalid expression ({exc.msg})") from None
    raise ValueError(f"unknown amplitude type: {amp['type']}")


def describe_amplitude(amp: dict) -> str:
    """One-line description of an amplitude."""
    if amp["type"] == "table":
        return f"table ({len(amp['data'])} points)"
    return f"a(t) = {amp['expr']}"


def moment_forces(pts, moment):
    """Moment M (N.m) distributed over nodes without rotational dof: forces f_i = omega x r_i (r_i from the
    centre of the nodes) with J omega = M, J = sum(|r|^2 I - r r^T). Zero resultant and sum r_i x f_i = M (exact
    if the nodes are not aligned; otherwise the component along the axis is lost, pseudo-inverse).
    Returns (forces (n, 3), fraction of the moment not applied).
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    M = np.asarray(moment, dtype=float).reshape(3)
    r = pts - pts.mean(axis=0)
    J = np.eye(3) * np.sum(r * r) - r.T @ r
    sc = np.trace(J)
    if sc <= 0:
        return np.zeros_like(pts), (1.0 if np.any(M) else 0.0)
    w = np.linalg.pinv(J, rcond=1e-9) @ M
    f = np.cross(w, r)
    got = np.sum(np.cross(r, f), axis=0)
    nm = float(np.linalg.norm(M))
    lost = float(np.linalg.norm(M - got)) / nm if nm > 0 else 0.0
    return f, lost

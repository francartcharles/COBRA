"""Detailed analysis of the mesh of the parts (Mesh tab, "Analyze mesh...").

Per element (hexahedra C3D8R, tetrahedra C3D4):
    exact volume, scaled Jacobian (min over the corners), Cobra quality (the one of the batch meshing),
    edge ratio (longest / shortest), face angles (min, max), warpage of the quadrangular faces, dihedral
    angles (tetrahedra), characteristic length le (as in the solver: V / area of the largest face for the
    hexahedron, 3 V / largest area for the tetrahedron), wave speed of the material c = sqrt(M / rho)
    (M = K + 4/3 G, as mat_wave_modulus), stable time step le / c, size ratio with the neighbouring elements
    (abrupt transitions).
Per part: numbers of nodes and elements, unused nodes, degenerate or duplicate elements, unmerged
coincident nodes (internal cracks of the mesh), inner free faces, non-manifold edges of the surface,
disjoint pieces, outer surface, volume, mass, centre of gravity, inertia; SPH particles: number, spacing.
Optionally: overlaps between the analysed parts.

The limits (METRICS, ANGLE_LIMITS) are the usual ones of mesh preprocessors (face angles 10 / 160 degrees
for quadrangles, 5 / 170 degrees for triangles, aspect ratio 10).

The module also provides the fast shape checks used by the batch meshing (hex_shape, shape_ok, shape_ref,
element_errors) and the exports of the report (HTML, CSV).
"""
from __future__ import annotations

import math

import numpy as np

from .interactions import HEX_FACES, TET_FACES

HEX_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
TET_EDGES = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
#: (edge, opposite vertices) of the tetrahedra, for the dihedral angles
TET_DIHEDRAL = np.array([[0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3], [0, 3, 1, 2], [1, 3, 0, 2], [2, 3, 0, 1]])
CHUNK = 100_000

#: per-element metrics: (label, unit, sense of the limit, warning, error, element types, help)
METRICS = {
    "sj": ("Scaled Jacobian (min of the corners)", "-", "low", 0.2, 0.0, ("C3D8R", "C3D4"),
           "corner Jacobian / product of the edge lengths: 1 = ideal, ≤ 0 = inverted corner"),
    "quality": ("Cobra quality", "-", "low", 0.1, 0.0, ("C3D8R", "C3D4"),
                "hexahedra: min corner Jacobian / mean Jacobian; tetrahedra: 6√2 V / l_rms³ (used by the meshers)"),
    "edge_ratio": ("Aspect ratio (longest / shortest edge)", "-", "high", 10.0, 100.0, ("C3D8R", "C3D4"),
                   "elongated elements: stiff in one direction, small time step"),
    "angle_min": ("Smallest face angle", "°", "low", None, None, ("C3D8R", "C3D4"),
                  "limit 10° on quadrangles, 5° on triangles"),
    "angle_max": ("Largest face angle", "°", "high", None, None, ("C3D8R", "C3D4"),
                  "limit 160° on quadrangles, 170° on triangles"),
    "warp": ("Face warpage", "°", "high", 20.0, 45.0, ("C3D8R",),
             "angle between the two halves of a quadrangular face (non-planar face)"),
    "dihedral_min": ("Smallest dihedral angle", "°", "low", 10.0, 2.0, ("C3D4",), "sliver tetrahedra"),
    "dihedral_max": ("Largest dihedral angle", "°", "high", 165.0, 178.0, ("C3D4",), "sliver / cap tetrahedra"),
    "size_ratio": ("Size ratio with the neighbours", "-", "high", 2.5, 5.0, ("C3D8R", "C3D4"),
                   "abrupt size transition (characteristic lengths of two elements sharing a face)"),
    "le": ("Characteristic length le", "m", None, None, None, ("C3D8R", "C3D4"),
           "as in the solver: V / largest face area (hexahedra), 3 V / largest face area (tetrahedra)"),
    "dt": ("Stable time step le / c_d", "s", "dt", 0.5, 0.2, ("C3D8R", "C3D4"),
           "warning / error: below 0.5 / 0.2 × the median time step of the part (flattened elements; a "
           "fragment meshed finer is not flagged — see the line on the parts that set the time step)"),
    "volume": ("Volume", "m³", "low", None, 0.0, ("C3D8R", "C3D4"), "≤ 0: inverted element"),
}
#: face-angle limits (warning, error) per element type
ANGLE_LIMITS = {"C3D8R": {"angle_min": (10.0, 1.0), "angle_max": (160.0, 179.0)},
                "C3D4": {"angle_min": (5.0, 1.0), "angle_max": (170.0, 179.0)}}


# --------------------------------------------------------------------------
# Material: wave speed
# --------------------------------------------------------------------------
def christoffel_max(C, nd=4000) -> float:
    """Maximum wave modulus of the stiffness C (6x6 Voigt, order 11 22 33 12 23 31) over the propagation directions:
    largest eigenvalue of the Christoffel tensor C_ijkl n_j n_l (as christoffel_max of the solver; it can exceed
    max(C11, C22, C33) when the shear moduli are high)."""
    C = np.asarray(C, dtype=float)
    iv = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])
    C4 = C[iv[:, :, None, None], iv[None, None, :, :]]              # C_ijkl
    it = np.arange(nd)
    ct = 1.0 - (2.0 * it + 1.0) / nd
    st = np.sqrt(np.maximum(1.0 - ct * ct, 0.0))
    ph = it * 2.399963229728653
    n = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
    g = np.einsum("ijkl,nj,nl->nik", C4, n, n)
    return float(max(np.linalg.eigvalsh(g)[:, -1].max(), C[0, 0], C[1, 1], C[2, 2]))


def wave_speed(spec):
    """(c, modulus M, rho, note) of a material of the case (M = K + 4/3 G, as mat_wave_modulus of the solver;
    orthotropic: maximum over the propagation directions, christoffel_max; an EOS stiffer than K replaces it); (None, ...) if unknown.
    """
    from . import materials as ml
    if not spec:
        return None, None, None, "no material"
    try:
        m = ml.normalize(spec)
    except Exception:  # noqa: BLE001
        return None, None, None, "material not readable"
    rho = float(m.get("rho", 0.0) or 0.0)
    if rho <= 0:
        return None, None, rho, "no density"
    if m.get("family") == "user":
        v = m["vumat"]
        E, nu = float(v["E"]), float(v["nu"])
        M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
        note = "VUMAT reference E, ν"
    else:
        el = m["elasticity"]
        pe = {k: float(x) for k, x in el["params"].items() if isinstance(x, (int, float))}
        mod = el["model"]
        if mod in ("isotropic", "richeton"):
            E, nu = (pe["E"] if mod == "isotropic" else ml.richeton_emax(pe)), pe["nu"]
            K, G = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))
        elif mod in ("orthotropic", "transverse_isotropic"):
            o = ml.ortho_params(m)
            S = np.zeros((6, 6))
            S[0, 0], S[1, 1], S[2, 2] = 1 / o["E1"], 1 / o["E2"], 1 / o["E3"]
            S[0, 1] = S[1, 0] = -o["nu12"] / o["E1"]; S[0, 2] = S[2, 0] = -o["nu13"] / o["E1"]
            S[1, 2] = S[2, 1] = -o["nu23"] / o["E2"]
            S[3, 3], S[4, 4], S[5, 5] = 1 / o["G12"], 1 / o["G23"], 1 / o["G13"]
            C = np.linalg.inv(S)
            M = christoffel_max(C)
            K, G = None, None
        else:
            G = ml.hyper_shear_modulus(mod, el["params"] if mod == "tabular_hyper" else pe)
            K = pe.get("K", 0.0)
        if K is not None:
            M = K + 4.0 / 3.0 * G
        note = mod
        eos = m.get("eos", {}) or {}
        if eos.get("model") == "polynomial":
            K1 = float(eos["params"]["K1"])
            if K is not None and K1 > K:
                M, note = K1 + 4.0 / 3.0 * G, note + " + polynomial EOS"
        elif eos.get("model") == "gruneisen":
            Kg = rho * float(eos["params"]["C0"]) ** 2
            if K is not None and Kg > K:
                M, note = Kg + 4.0 / 3.0 * G, note + " + Mie-Grüneisen EOS"
    if not M > 0:
        return None, M, rho, "wave modulus not positive"
    return math.sqrt(M / rho), M, rho, note


#: speed used for the time step (text shown by the analysis and the report)
WAVE_SPEED_TEXT = ("c<sub>d</sub> = √(M / ρ), M = K + 4/3 G = E(1 − ν) / ((1 + ν)(1 − 2ν)): speed of the dilatational "
                   "(longitudinal, P) waves in an unbounded solid — the one of the solver's stable time step "
                   "(explicit dynamics); higher than the bar speed √(E / ρ) and the shear speed √(G / ρ)")


def reference_speeds(spec):
    """Comparison wave speeds of an isotropic material (or VUMAT): {"bar": sqrt(E/rho), "shear": sqrt(G/rho),
    "dilatational": sqrt(M/rho)}; {} if not isotropic.
    """
    from . import materials as ml
    try:
        m = ml.normalize(spec)
        rho = float(m.get("rho", 0.0) or 0.0)
        if m.get("family") == "user":
            E, nu = float(m["vumat"]["E"]), float(m["vumat"]["nu"])
        elif m["elasticity"]["model"] == "isotropic":
            E, nu = float(m["elasticity"]["params"]["E"]), float(m["elasticity"]["params"]["nu"])
        elif m["elasticity"]["model"] == "richeton":
            E, nu = ml.richeton_emax(m["elasticity"]["params"]), float(m["elasticity"]["params"]["nu"])
        else:
            return {}
    except Exception:  # noqa: BLE001
        return {}
    if rho <= 0 or E <= 0:
        return {}
    G = E / (2 * (1 + nu))
    M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    return {"bar": math.sqrt(E / rho), "shear": math.sqrt(G / rho), "dilatational": math.sqrt(M / rho)}


# --------------------------------------------------------------------------
# Per-element metrics
# --------------------------------------------------------------------------
def _norm(a):
    """Euclidean norm along the last axis."""
    return np.sqrt(np.einsum("...i,...i->...", a, a))


def _angle(u, v):
    """Angle in degrees between the vectors u and v (last axis)."""
    c = np.einsum("...i,...i->...", u, v) / np.maximum(_norm(u) * _norm(v), 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _cos(u, v):
    """Cosine of the angle between the vectors u and v (last axis)."""
    return np.einsum("...i,...i->...", u, v) / np.maximum(_norm(u) * _norm(v), 1e-300)


def _corner_table(faces, edges):
    """Corners of the faces expressed on the edges: (edge to the next vertex, sign, edge to the previous vertex, sign).
    """
    look = {}
    for i, (a, b) in enumerate(edges):
        look[(a, b)] = (i, 1.0); look[(b, a)] = (i, -1.0)
    rows = []
    for f in faces:
        k = len(f)
        for j in range(k):
            v, nx, pv = f[j], f[(j + 1) % k], f[(j - 1) % k]
            ea, sa = look[(v, nx)]
            eb, sb = look[(v, pv)]
            rows.append((ea, sa, eb, sb))
    t = np.array(rows)
    return t[:, 0].astype(int), t[:, 1], t[:, 2].astype(int), t[:, 3]


_CORNERS = {"C3D8R": _corner_table(HEX_FACES, HEX_EDGES), "C3D4": _corner_table(TET_FACES, TET_EDGES)}


def _face_cos_range(U, et):
    """(max cos, min cos) of the angles at the vertices of the faces, from the unit edge vectors U (n, ne, 3):
    min angle = arccos(max cos), max angle = arccos(min cos).
    """
    ea, sa, eb, sb = _CORNERS[et]
    c = np.einsum("nki,nki->nk", U[:, ea], U[:, eb]) * (sa * sb)
    return c.max(axis=1), c.min(axis=1)


def _metrics_chunk(X, et):
    """Metrics of the elements of a packet X (n, nn, 3) of type et (edges, face angles, warpage or dihedral
    angles, face areas).
    """
    out = {}
    edges = HEX_EDGES if et == "C3D8R" else TET_EDGES
    Ev = X[:, edges[:, 1]] - X[:, edges[:, 0]]               # (n, ne, 3)
    L = _norm(Ev)
    lmin, lmax = L.min(axis=1), L.max(axis=1)
    U = Ev / np.maximum(L, 1e-300)[..., None]
    out["edge_ratio"] = lmax / np.maximum(lmin, 1e-300)
    out["lmin"], out["lmax"] = lmin, lmax
    faces = HEX_FACES if et == "C3D8R" else TET_FACES
    cmax, cmin = _face_cos_range(U, et)
    out["angle_min"] = np.degrees(np.arccos(np.clip(cmax, -1.0, 1.0)))
    out["angle_max"] = np.degrees(np.arccos(np.clip(cmin, -1.0, 1.0)))
    P = X[:, faces]
    if et == "C3D8R":
        d1 = P[:, :, 2] - P[:, :, 0]
        d2 = P[:, :, 3] - P[:, :, 1]
        area = 0.5 * _norm(np.cross(d1, d2))                # as in the solver (diagonals)
        n1 = np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0])
        n2 = np.cross(P[:, :, 2] - P[:, :, 0], P[:, :, 3] - P[:, :, 0])
        n3 = np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 3] - P[:, :, 0])
        n4 = np.cross(P[:, :, 2] - P[:, :, 1], P[:, :, 3] - P[:, :, 1])
        cw = np.minimum(_cos(n1, n2), _cos(n3, n4)).min(axis=1)
        out["warp"] = np.degrees(np.arccos(np.clip(cw, -1.0, 1.0)))
    else:
        area = 0.5 * _norm(np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0]))
        e = X[:, TET_DIHEDRAL]                              # (n, 6, 4, 3)
        t = e[:, :, 1] - e[:, :, 0]
        t = t / np.maximum(_norm(t), 1e-300)[..., None]
        u = e[:, :, 2] - e[:, :, 0]
        v = e[:, :, 3] - e[:, :, 0]
        u = u - np.einsum("...i,...i->...", u, t)[..., None] * t
        v = v - np.einsum("...i,...i->...", v, t)[..., None] * t
        cd = _cos(u, v)
        out["dihedral_min"] = np.degrees(np.arccos(np.clip(cd.max(axis=1), -1.0, 1.0)))
        out["dihedral_max"] = np.degrees(np.arccos(np.clip(cd.min(axis=1), -1.0, 1.0)))
    out["amax"] = area.max(axis=1)
    out["area_sum"] = area.sum(axis=1)
    return out


def element_metrics(nodes, et, conn, progress=None):
    """Metrics (dictionary of arrays (n,)) of the elements conn of type et."""
    from . import meshkern
    from .model import exact_volumes
    n = len(conn)
    res = {}
    for a in range(0, n, CHUNK):
        m = _metrics_chunk(nodes[conn[a:a + CHUNK]], et)
        for k, v in m.items():
            res.setdefault(k, np.empty(n, np.float64))[a:a + CHUNK] = v
        if progress:
            progress(min(1.0, (a + CHUNK) / max(n, 1)))
    vol = exact_volumes(nodes, et, conn)
    res["volume"] = vol
    if et == "C3D8R":
        res["sj"] = meshkern.hex_corner_min(nodes, conn, 2)
        res["quality"] = meshkern.hex_corner_min(nodes, conn, 1)
        res["le"] = vol / np.maximum(res["amax"], 1e-300)
    else:
        X = nodes[conn]
        prod = np.ones(n)
        sj = np.full(n, np.inf)
        for i in range(4):
            others = [j for j in range(4) if j != i]
            prod = np.prod(_norm(X[:, others] - X[:, [i]]), axis=1)
            sj = np.minimum(sj, 6.0 * vol / np.maximum(prod, 1e-300) * math.sqrt(2.0))
        res["sj"] = sj
        res["quality"] = meshkern.tet_quality(nodes, conn)
        res["le"] = 3.0 * vol / np.maximum(res["amax"], 1e-300)
    return res


def hex_shape(nodes, conn):
    """(max face warpage in degrees, characteristic length le as in the solver) of hexahedra - fast check used
    during the trimming and the separation of the fragments.
    """
    from . import meshkern
    n = len(conn)
    warp = np.empty(n); amax = np.empty(n)
    for a in range(0, n, CHUNK):
        X = nodes[conn[a:a + CHUNK]]
        P = X[:, HEX_FACES]
        n1 = np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 2] - P[:, :, 0])
        n2 = np.cross(P[:, :, 2] - P[:, :, 0], P[:, :, 3] - P[:, :, 0])
        n3 = np.cross(P[:, :, 1] - P[:, :, 0], P[:, :, 3] - P[:, :, 0])
        n4 = np.cross(P[:, :, 2] - P[:, :, 1], P[:, :, 3] - P[:, :, 1])
        cw = np.minimum(_cos(n1, n2), _cos(n3, n4)).min(axis=1)
        warp[a:a + CHUNK] = np.degrees(np.arccos(np.clip(cw, -1.0, 1.0)))
        amax[a:a + CHUNK] = 0.5 * _norm(np.cross(P[:, :, 2] - P[:, :, 0], P[:, :, 3] - P[:, :, 1])).max(axis=1)
    vol = meshkern.hex_volumes_exact(nodes, conn) if n else np.zeros(0)
    return warp, vol / np.maximum(amax, 1e-300)


def shape_ok(nodes, et, conn, qmin, warp_max=None, le_min=None, ref=None):
    """Correct elements: quality > qmin, warpage <= warp_max, le >= le_min (hexahedra). ref = (q0, w0, le0):
    starting values - an element already worse than the limit must simply not get worse.
    """
    from .batchmesh import element_quality
    q = element_quality(nodes, et, conn)
    q_lim = qmin if ref is None else np.minimum(ref[0], qmin)
    ok = q > q_lim - (0.0 if ref is None else 1e-12)
    if et == "C3D8R" and (warp_max is not None or le_min is not None):
        w, le = hex_shape(nodes, conn)
        if warp_max is not None:
            ok &= w <= (warp_max if ref is None else np.maximum(ref[1], warp_max)) + 1e-9
        if le_min is not None:
            ok &= le >= (le_min if ref is None else np.minimum(ref[2], le_min)) - 1e-30
    return ok


def shape_ref(nodes, et, conn):
    """Starting (quality, warpage, le) of the elements (see shape_ok)."""
    from .batchmesh import element_quality
    q = element_quality(nodes, et, conn)
    if et == "C3D8R":
        w, le = hex_shape(nodes, conn)
        return q, w, le
    return q, np.zeros(len(conn)), np.full(len(conn), np.inf)


# --------------------------------------------------------------------------
# Topology (all the analysed parts in one pass: the parts have no common node)
# --------------------------------------------------------------------------
def _elem_hash(conn):
    """Signature (uint64) of the set of nodes of each element (duplicate elements)."""
    s = np.sort(conn, axis=1).astype(np.uint64)
    h = np.zeros(len(conn), np.uint64)
    with np.errstate(over="ignore"):
        for k in range(s.shape[1]):
            h = h * np.uint64(1000003) ^ (s[:, k] * np.uint64(0x9E3779B97F4A7C15))
    return h


def _edges_of_faces(F):
    """Sorted edges (n, 2) of the faces F (nf, 4), -1 in the 4th column = triangle, and the face they come from."""
    tri = F[:, 3] < 0
    rows, src = [], []
    for k in range(4):
        a = F[:, k]
        b = np.where(tri & (k == 2), F[:, 0], F[:, (k + 1) % 4])
        ok = (a >= 0) & (b >= 0) & ~(tri & (k == 3))
        rows.append(np.sort(np.column_stack([a[ok], b[ok]]), axis=1))
        src.append(np.nonzero(ok)[0])
    return np.concatenate(rows), np.concatenate(src)


def _face_areas(nodes, F):
    """Areas of the faces F (nf, 4) (quadrangles by their diagonals, -1 in the 4th column = triangle)."""
    tri = F[:, 3] < 0
    P = nodes[np.where(F < 0, F[:, :1], F)]
    ar = 0.5 * _norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))
    ar[tri] = 0.5 * _norm(np.cross(P[tri, 1] - P[tri, 0], P[tri, 2] - P[tri, 0]))
    return ar


# --------------------------------------------------------------------------
# Full analysis
# --------------------------------------------------------------------------
def limits_for(key, et):
    """(sense, warning, error) of a metric for an element type."""
    lab, unit, sense, w, e, types, _ = METRICS[key]
    if key in ("angle_min", "angle_max"):
        w, e = ANGLE_LIMITS[et][key]
    return sense, w, e


def analyze(mesh, part_names, materials=None, case_parts=None, dt_scale=0.9, t_end=None, overlaps=False,
            progress=None):
    """Analysis of the mesh of the parts part_names (MeshData). materials: {name: spec}; case_parts: parts of
    the case (material of each part); dt_scale: time-step safety factor of the solver; t_end: end time
    (number of increments); overlaps: also detect overlaps between the parts. Returns the report (dict).
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .interactions import side_faces
    from .sets import element_offsets

    def prog(f, lab):
        """Report progress (fraction, label)."""
        if progress:
            progress(min(1.0, f), lab)
    rep = {"parts": [], "elem": {}, "dt_scale": float(dt_scale), "t_end": t_end}
    offs = element_offsets(mesh.blocks)
    mats = materials or {}
    pmat = {p["name"]: p.get("material") or "" for p in (case_parts or [])}
    names = [n for n in dict.fromkeys(part_names) if n in mesh.part_ranges]
    pos_of = {n: i for i, n in enumerate(names)}
    P = len(names)
    nn = mesh.nnode
    node_part = np.full(nn, -1, np.int64)
    for n, i in pos_of.items():
        a, b = mesh.part_ranges[n]
        node_part[a:b] = i
    bidx = [i for i, bp in enumerate(mesh.block_parts) if bp in pos_of]
    bpart = {i: pos_of[mesh.block_parts[i]] for i in bidx}
    first_mat = {}
    for i in bidx:
        if mesh.block_materials[i] and bpart[i] not in first_mat:
            first_mat[bpart[i]] = mesh.block_materials[i]
    parts = []
    cpart = np.full(P, np.nan)
    ws = {}
    for k, n in enumerate(names):
        mname = pmat.get(n, "") or first_mat.get(k, "")
        if mname not in ws:
            ws[mname] = wave_speed(mats.get(mname)) + (reference_speeds(mats.get(mname)),)
        c, M, rho, note, refs = ws[mname]
        a, b = mesh.part_ranges[n]
        parts.append({"name": n, "material": mname, "c": c, "M": M, "rho": rho, "c_note": note, "types": {},
                      "nodes": int(b - a), "volume": 0.0, "topology": {}, "speeds": refs})
        if c:
            cpart[k] = c
    for i in bidx:
        et, conn = mesh.blocks[i]
        t = parts[bpart[i]]["types"]
        t[et] = t.get(et, 0) + len(conn)
    vblocks = [i for i in bidx if mesh.blocks[i][0] in ("C3D8R", "C3D4") and len(mesh.blocks[i][1])]
    nvol = sum(len(mesh.blocks[i][1]) for i in vblocks)
    # ---- per-element metrics, by packets of blocks of the same type (in parallel threads)
    import os
    from concurrent.futures import ThreadPoolExecutor
    groups = []
    for et in ("C3D8R", "C3D4"):
        bl = [i for i in vblocks if mesh.blocks[i][0] == et]
        k = 0
        while k < len(bl):
            grp, n = [], 0
            while k < len(bl) and (n == 0 or n + len(mesh.blocks[bl[k]][1]) <= CHUNK):
                grp.append(bl[k]); n += len(mesh.blocks[bl[k]][1]); k += 1
            groups.append((et, grp, n))

    def one(item):
        """Metrics of one packet of blocks (run in a worker thread)."""
        et, grp, n = item
        conn = np.vstack([mesh.blocks[i][1] for i in grp]) if len(grp) > 1 else mesh.blocks[grp[0]][1]
        m = element_metrics(mesh.nodes, et, conn)
        ep_ = np.concatenate([np.full(len(mesh.blocks[i][1]), bpart[i], np.int32) for i in grp])
        m["dt"] = m["le"] / cpart[ep_]
        for key in ("lmax", "amax", "area_sum"):
            m.pop(key, None)
        for key in list(m):
            if key != "volume":
                m[key] = m[key].astype(np.float32)
        s_ = np.sort(conn, axis=1)
        return (m, np.concatenate([offs[i] + np.arange(len(mesh.blocks[i][1])) for i in grp]), ep_,
                np.full(n, 0 if et == "C3D8R" else 1, np.int8), mesh.nodes[conn].mean(axis=1),
                (s_[:, 1:] == s_[:, :-1]).any(axis=1), _elem_hash(conn))
    chunks, gids, eparts, etypes, cents, degen, hashes = [], [], [], [], [], [], []
    done = 0
    nth = max(1, min(8, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=nth) as ex:
        for res, (_, _, n) in zip(ex.map(one, groups), groups):
            for lst, v in zip((chunks, gids, eparts, etypes, cents, degen, hashes), res):
                lst.append(v)
            done += n
            prog(0.6 * done / max(nvol, 1), f"element metrics {done}/{nvol}")
    n_el = sum(len(g) for g in gids)
    if n_el:
        keys = sorted({k for m in chunks for k in m})          # metrics specific to one type: NaN elsewhere
        for key in keys:
            arr = np.concatenate([m[key] if key in m else np.full(len(m["le"]), np.nan) for m in chunks])
            rep["elem"][key] = arr if key == "volume" else arr.astype(np.float32)
        rep["gid"] = np.concatenate(gids); rep["part"] = np.concatenate(eparts)
        rep["etype"] = np.concatenate(etypes)
        cen = np.vstack(cents); degen = np.concatenate(degen); hashes = np.concatenate(hashes)
    else:
        rep["gid"] = np.zeros(0, np.int64); rep["part"] = np.zeros(0, np.int32); rep["etype"] = np.zeros(0, np.int8)
        cen = np.zeros((0, 3)); degen = np.zeros(0, bool); hashes = np.zeros(0, np.uint64)
    del chunks, cents
    ep = rep["part"]
    lmin = rep["elem"].pop("lmin", np.zeros(0))
    # ---- mass, centre of gravity, inertia (element centres)
    prog(0.62, "mass properties")
    if n_el:
        V = rep["elem"]["volume"]
        vol = np.bincount(ep, V, minlength=P)
        g = np.column_stack([np.bincount(ep, V * cen[:, j], minlength=P) for j in range(3)]) / \
            np.maximum(vol, 1e-300)[:, None]
        r = cen - g[ep]
        rr = np.einsum("ij,ij->i", r, r)
        I6 = [np.bincount(ep, V * (rr - r[:, a] * r[:, a] if a == b else -r[:, a] * r[:, b]), minlength=P)
              for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        med_l = np.full(P, np.nan)
        order = np.argsort(ep, kind="stable")
        bounds = np.searchsorted(ep[order], np.arange(P + 1))
        for k in range(P):
            seg = lmin[order[bounds[k]:bounds[k + 1]]]
            if len(seg):
                med_l[k] = float(np.median(seg))
        for k, p in enumerate(parts):
            if not p["types"].get("C3D8R") and not p["types"].get("C3D4"):
                continue
            p["volume"] = float(vol[k])
            p["centroid"] = g[k]
            a, b = mesh.part_ranges[p["name"]]
            p["bbox"] = (mesh.nodes[a:b].min(axis=0), mesh.nodes[a:b].max(axis=0))
            if p["rho"]:
                I = np.array([[I6[0][k], I6[3][k], I6[4][k]], [I6[3][k], I6[1][k], I6[5][k]],
                              [I6[4][k], I6[5][k], I6[2][k]]]) * p["rho"]
                p["mass"] = p["rho"] * p["volume"]
                p["inertia"] = I
                p["principal_inertia"] = np.linalg.eigvalsh(I)
    else:
        med_l = np.full(P, np.nan)
    # ---- SPH particles
    for i in bidx:
        et, conn = mesh.blocks[i]
        if et != "SPH" or not len(conn):
            continue
        Pp = mesh.nodes[conn[:, 0]]
        sp = {"count": len(conn)}
        if len(Pp) > 1:
            d, _ = cKDTree(Pp).query(Pp, k=2)
            sp.update(spacing_min=float(d[:, 1].min()), spacing_mean=float(d[:, 1].mean()),
                      spacing_max=float(d[:, 1].max()))
        ax = (getattr(mesh, "block_axes", None) or [None] * len(mesh.blocks))[i]
        if ax is not None and hasattr(ax, "volume"):
            sp["volume"] = float(np.sum(ax.volume))
        parts[bpart[i]]["sph"] = sp
    # ---- topology
    prog(0.65, "topology: element faces")
    used = np.zeros(nn, bool)
    for i in bidx:
        if len(mesh.blocks[i][1]):
            used[mesh.blocks[i][1].ravel()] = True
    unused = np.bincount(node_part[(~used) & (node_part >= 0)], minlength=P)
    ndeg = np.bincount(ep[degen], minlength=P) if n_el else np.zeros(P, int)
    if n_el:
        hs = np.argsort(hashes, kind="stable")
        dupm = np.zeros(n_el, bool)
        dupm[hs[1:][hashes[hs[1:]] == hashes[hs[:-1]]]] = True
        ndup = np.bincount(ep[dupm], minlength=P)
    else:
        ndup = np.zeros(P, int)
    sr = np.ones(n_el, np.float32)
    zeros = np.zeros(P, int)
    ext_n, int_n, area, crack, open_e, nonman = zeros.copy(), zeros.copy(), np.zeros(P), zeros.copy(), \
        zeros.copy(), zeros.copy()
    coin_nodes = np.zeros(0, np.int64)
    ncoin = zeros.copy()
    comps, comp_sizes = zeros.copy(), [[] for _ in range(P)]
    if vblocks:
        vb = np.asarray(vblocks)
        F, own = side_faces([mesh.blocks[i] for i in vblocks], list(range(len(vblocks))))
        fpart = np.asarray([bpart[i] for i in vblocks])[own[:, 0]]
        ext = own[:, 2] < 0
        ext_n = np.bincount(fpart[ext], minlength=P)
        int_n = np.bincount(fpart[~ext], minlength=P)
        Fe = F[ext]
        area = np.bincount(fpart[ext], _face_areas(mesh.nodes, Fe), minlength=P)
        prog(0.75, "topology: surface edges")
        E, _ = _edges_of_faces(Fe)
        if len(E):
            key_ = E[:, 0].astype(np.int64) * nn + E[:, 1]
            uk, cnt = np.unique(key_, return_counts=True)
            epart = node_part[uk // nn]
            open_e = np.bincount(epart[cnt == 1], minlength=P)
            nonman = np.bincount(epart[cnt > 2], minlength=P)
        # size ratio with the neighbours
        inn = np.nonzero(~ext)[0]
        if len(inn) and n_el:
            posg = np.full(int(offs[-1]), -1, np.int64)
            posg[rep["gid"]] = np.arange(n_el)
            ga = posg[offs[vb[own[inn, 0]]] + own[inn, 1]]
            gb = posg[offs[vb[own[inn, 2]]] + own[inn, 3]]
            le = rep["elem"]["le"].astype(np.float64)
            rr_ = np.maximum(le[ga], le[gb]) / np.maximum(np.minimum(le[ga], le[gb]), 1e-30)
            s64 = np.ones(n_el)
            np.maximum.at(s64, ga, rr_)
            np.maximum.at(s64, gb, rr_)
            sr = s64.astype(np.float32)
        del F, own
        # unmerged coincident nodes (within one part)
        prog(0.82, "topology: coincident nodes")
        ids = np.nonzero(used & (node_part >= 0))[0]
        fin = med_l[np.isfinite(med_l)]
        tol = 1e-4 * float(fin.min()) if len(fin) else 0.0
        if tol > 0 and len(ids) > 1:
            pairs = cKDTree(mesh.nodes[ids]).query_pairs(tol, output_type="ndarray")
            if len(pairs):
                pa, pb_ = ids[pairs[:, 0]], ids[pairs[:, 1]]
                same = node_part[pa] == node_part[pb_]
                coin_nodes = np.unique(np.concatenate([pa[same], pb_[same]]))
                ncoin = np.bincount(node_part[coin_nodes], minlength=P)
                # representative of each group of coincident nodes
                from scipy.sparse.csgraph import connected_components as _cc
                loc = np.full(nn, -1, np.int64); loc[coin_nodes] = np.arange(len(coin_nodes))
                gq = coo_matrix((np.ones(int(same.sum()), np.int8), (loc[pa[same]], loc[pb_[same]])),
                                shape=(len(coin_nodes), len(coin_nodes)))
                _, clab = _cc(gq, directed=False)
                rep_of = np.arange(nn, dtype=np.int64)
                rep_of[coin_nodes] = nn + clab
        if len(coin_nodes):
            # crack: two boundary faces at the same place (same groups of coincident nodes)
            fc = np.where(Fe < 0, Fe[:, :1], Fe)
            isc = np.zeros(nn, bool); isc[coin_nodes] = True
            cand = np.nonzero(isc[fc].all(axis=1))[0]
            if len(cand):
                key = np.sort(rep_of[fc[cand]], axis=1)
                _, inv_, cnt_ = np.unique(key, axis=0, return_inverse=True, return_counts=True)
                paired = cand[cnt_[inv_.ravel()] > 1]
                crack = np.bincount(fpart[ext][paired], minlength=P)
        # disjoint pieces
        prog(0.9, "topology: disjoint pieces")
        uidx = np.nonzero(used & (node_part >= 0))[0]
        remap = np.full(nn, -1, np.int64); remap[uidx] = np.arange(len(uidx))
        rows, cols = [], []
        for i in vblocks:
            c = remap[mesh.blocks[i][1]]
            rows.append(np.repeat(c[:, 0], c.shape[1] - 1)); cols.append(c[:, 1:].ravel())
        g_ = coo_matrix((np.ones(sum(len(r) for r in rows), np.int8), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(len(uidx), len(uidx)))
        _, lab = connected_components(g_, directed=False)
        elab = np.concatenate([lab[remap[mesh.blocks[i][1][:, 0]]] for i in vblocks])
        epart_v = np.concatenate([np.full(len(mesh.blocks[i][1]), bpart[i]) for i in vblocks])
        u, cnt = np.unique(epart_v.astype(np.int64) * (lab.max() + 1) + elab, return_counts=True)
        up = u // (lab.max() + 1)
        comps = np.bincount(up, minlength=P)
        for k_ in np.nonzero(comps > 1)[0]:
            comp_sizes[k_] = np.sort(cnt[up == k_])[::-1]
    if n_el:
        rep["elem"]["size_ratio"] = sr
    for k, p in enumerate(parts):
        if not any(p["types"].get(t) for t in ("C3D8R", "C3D4")):
            p["topology"] = {"unused_nodes": int(unused[k])}
            continue
        p["topology"] = {"unused_nodes": int(unused[k]), "degenerate": int(ndeg[k]), "duplicate_elements": int(ndup[k]),
                         "coincident_nodes": int(ncoin[k]), "exterior_faces": int(ext_n[k]),
                         "interior_faces": int(int_n[k]), "surface_area": float(area[k]), "crack_faces": int(crack[k]),
                         "open_edges": int(open_e[k]), "nonmanifold_edges": int(nonman[k]),
                         "components": int(comps[k]) or 1, "component_sizes": comp_sizes[k]}
    rep["parts"] = parts
    rep["coincident_ids"] = coin_nodes
    # ---- time step
    dt = rep["elem"].get("dt", np.zeros(0))
    ok = np.isfinite(dt) & (dt > 0)
    if ok.any():
        rep["dt_min"] = float(dt[ok].min())
        rep["dt_median"] = float(np.median(dt[ok]))
        rep["dt_solver"] = rep["dt_min"] * float(dt_scale)
        if t_end:
            rep["increments"] = float(t_end) / rep["dt_solver"]
        cand = np.nonzero(ok)[0]
        rep["worst_dt"] = [int(i) for i in cand[np.argsort(dt[cand], kind="stable")[:20]]]
    if overlaps and P > 1:
        prog(0.95, "overlaps between the parts")
        from .batchmesh import mesh_overlaps
        blk = [mesh.blocks[i] for i in bidx]
        mask, bad, pairs = mesh_overlaps(mesh.nodes, blk, [mesh.block_parts[i] for i in bidx])
        rep["overlaps"] = {"elements": int(mask.sum()), "nodes": int(len(bad)), "pairs": pairs,
                           "gid": np.concatenate([offs[i] + np.arange(len(mesh.blocks[i][1])) for i in bidx])[mask]}
    rep["summary"] = summarize(rep)
    prog(1.0, "done")
    return rep


def _part_median(rep, key):
    """Median of the metric key in each part (cached in the report)."""
    cache = rep.setdefault("_part_median", {})
    if key not in cache:
        v = rep["elem"][key].astype(np.float64)
        P = len(rep["parts"])
        med = np.full(P, np.nan)
        order = np.argsort(rep["part"], kind="stable")
        b = np.searchsorted(rep["part"][order], np.arange(P + 1))
        for k in range(P):
            seg = v[order[b[k]:b[k + 1]]]
            seg = seg[np.isfinite(seg)]
            if len(seg):
                med[k] = float(np.median(seg))
        cache[key] = med
    return cache[key]


def element_errors(nodes, et, conn):
    """Elements of a mesh beyond the error limits of the analysis (same criteria as flags: time step relative
    to the median of the mesh): (mask, {metric: count}). Final check of the batch meshing.
    """
    from .interactions import side_faces
    if et not in ("C3D8R", "C3D4") or not len(conn):
        return np.zeros(len(conn), bool), {}
    m = element_metrics(nodes, et, conn)
    F, own = side_faces([(et, conn)], [0])
    inn = own[:, 2] >= 0
    le = m["le"]
    a, b = own[inn, 1], own[inn, 3]
    r = np.maximum(le[a], le[b]) / np.maximum(np.minimum(le[a], le[b]), 1e-30)
    sr = np.ones(len(conn))
    small = np.where(le[a] <= le[b], a, b)                 # size ratio: on the smaller of the two
    np.maximum.at(sr, small, r)
    m["size_ratio"] = sr
    fin = np.isfinite(le) & (le > 0)
    med = float(np.median(le[fin])) if fin.any() else 0.0
    bad = np.zeros(len(conn), bool)
    counts = {}
    for key in METRICS:
        if et not in METRICS[key][5] or key == "le":
            continue
        sense, w, e = limits_for(key, et)
        if key == "dt":
            x, lim = le, (e * med if e is not None else None)
            mk = np.isfinite(x) & (x < lim) if lim else np.zeros(len(x), bool)
        else:
            x = m.get(key)
            if x is None or e is None:
                continue
            fx = np.isfinite(x)
            mk = fx & (x <= e) if sense == "low" else fx & (x > e) if sense == "high" else np.zeros(len(x), bool)
        if mk.any():
            counts[key] = int(mk.sum())
            bad |= mk
    return bad, counts


def flags(rep, key):
    """(warnings, errors): masks of the analysed elements beyond the limits of the metric key."""
    v = rep["elem"].get(key)
    n = len(rep["gid"])
    warn = np.zeros(n, bool); err = np.zeros(n, bool)
    if v is None:
        return warn, err
    for code, et in ((0, "C3D8R"), (1, "C3D4")):
        if et not in METRICS[key][5]:
            continue
        m = rep["etype"] == code
        if not m.any():
            continue
        sense, w, e = limits_for(key, et)
        x = v[m]
        fin = np.isfinite(x)
        if sense == "low":
            ww = fin & (x < w) if w is not None else np.zeros(len(x), bool)
            ee = fin & (x <= e) if e is not None else np.zeros(len(x), bool)
        elif sense == "high":
            ww = fin & (x > w) if w is not None else np.zeros(len(x), bool)
            ee = fin & (x > e) if e is not None else np.zeros(len(x), bool)
        elif sense == "dt" and rep.get("dt_median"):
            ref = _part_median(rep, "dt")[rep["part"][m]]    # median of the part: flattened element, not a
            ww = fin & (x < w * ref)                          # fragment meshed finer
            ee = fin & (x < e * ref)
        else:
            continue
        warn[np.nonzero(m)[0][ww & ~ee]] = True
        err[np.nonzero(m)[0][ee]] = True
    return warn, err


def summarize(rep):
    """Statistics of each metric: {key: {n, min, p1, mean, median, p99, max, warn, err}}."""
    out = {}
    for key in METRICS:
        v = rep["elem"].get(key)
        if v is None:
            continue
        types = [c for c, et in ((0, "C3D8R"), (1, "C3D4")) if et in METRICS[key][5]]
        m = np.isin(rep["etype"], types) & np.isfinite(v)
        if not m.any():
            continue
        x = v[m]
        w, e = flags(rep, key)
        out[key] = {"n": int(m.sum()), "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
                    "median": float(np.median(x)), "p1": float(np.percentile(x, 1)),
                    "p99": float(np.percentile(x, 99)), "warn": int(w.sum()), "err": int(e.sum())}
    return out


def verdicts(rep):
    """List of (level "ok" | "info" | "warn" | "err", text): main findings of the report."""
    out = []
    S = rep["summary"]
    for key, s in S.items():
        lab = METRICS[key][0]
        if s["err"]:
            out.append(("err", f"{lab}: {s['err']} element(s) beyond the error limit, {s['warn']} warning(s)"))
        elif s["warn"]:
            out.append(("warn", f"{lab}: {s['warn']} element(s) beyond the warning limit"))
    groups = {}                                            # finding -> [(part, count)] (grouped)

    def add(lev, key, txt, nm, n):
        """Record a finding for the part nm (grouped later when many parts share it)."""
        groups.setdefault((lev, key, txt), []).append((nm, n))
    for p in rep["parts"]:
        t = p.get("topology", {})
        nm = p["name"]
        if p.get("c") is None and p.get("elements"):
            add("warn", "nowave", f"no wave speed ({p.get('c_note')}) — time step not estimated", nm, 1)
        for k, lev, txt in (("degenerate", "err", "degenerate element(s) (repeated nodes)"),
                            ("duplicate_elements", "err", "duplicate element(s)"),
                            ("crack_faces", "err", "free face(s) inside the volume (unmerged coincident nodes: "
                                                   "the mesh is cut there)"),
                            ("nonmanifold_edges", "warn", "non-manifold edge(s) on the surface"),
                            ("open_edges", "err", "open edge(s) on the surface (surface not closed)"),
                            ("unused_nodes", "warn", "node(s) not used by any element")):
            if t.get(k):
                add(lev, k, txt, nm, t[k])
        if t.get("coincident_nodes"):
            if t.get("crack_faces"):
                add("warn", "coin", "coincident node(s) not merged", nm, t["coincident_nodes"])
            else:                                          # duplicated hinges: no face is cut
                add("info", "coin", "coincident node(s) not merged, without free face between them (elements "
                                    "touching only by an edge or a vertex, given their own nodes: they may "
                                    "separate there)", nm, t["coincident_nodes"])
        if t.get("components", 1) > 1:
            sz = t.get("component_sizes", [])
            add("warn", "pieces", f"{t['components']} disjoint pieces (elements: "
                                  f"{', '.join(str(int(x)) for x in sz[:6])}{' …' if len(sz) > 6 else ''})", nm, 1)
    merged = {}
    for (lev, key, txt), lst in groups.items():
        if key == "pieces":
            merged.setdefault((lev, key), []).extend((nm, txt) for nm, _ in lst)
            continue
        if len(lst) <= 5:
            for nm, n in lst:
                out.append((lev, f"{nm}: {n} {txt}" if key != "nowave" else f"{nm}: {txt}"))
        else:
            tot = sum(n for _, n in lst)
            names = ", ".join(nm for nm, _ in lst[:8]) + (" …" if len(lst) > 8 else "")
            out.append((lev, f"{len(lst)} parts: {tot} {txt} — {names}" if key != "nowave"
                        else f"{len(lst)} parts: {txt} — {names}"))
    for (lev, key), lst in merged.items():
        if len(lst) <= 5:
            out.extend((lev, f"{nm}: {txt}") for nm, txt in lst)
        else:
            out.append((lev, f"{len(lst)} parts in several disjoint pieces — "
                             + "; ".join(f"{nm}: {txt.split('(')[1].rstrip(')')}" for nm, txt in lst[:6])
                             + (" …" if len(lst) > 6 else "")))
    # parts that set the time step
    if rep.get("worst_dt") and len(rep["parts"]) > 1:
        seen = []
        for i in rep["worst_dt"]:
            nm = rep["parts"][rep["part"][i]]["name"]
            if nm not in seen:
                seen.append(nm)
        e = rep["elem"]
        i0 = rep["worst_dt"][0]
        out.append(("info", f"the stable time step is set by {', '.join(seen[:6])}{' …' if len(seen) > 6 else ''} "
                            f"(smallest le = {float(e['le'][i0]):.3g} m); fragments meshed with a smaller element "
                            "size give a smaller time step — 'minimum element size' of the batch meshing bounds it"))
    ov = rep.get("overlaps")
    if ov and ov["elements"]:
        out.append(("err", f"overlaps between the parts: {ov['elements']} element(s), {ov['nodes']} node(s)"))
    if not any(l in ("warn", "err") for l, _ in out):
        out.insert(0, ("ok", "no problem found"))
    return out


def histogram(rep, key, bins=40, log=False):
    """(edges, counts) of the histogram of the metric key (relevant elements)."""
    v = rep["elem"].get(key)
    types = [c for c, et in ((0, "C3D8R"), (1, "C3D4")) if et in METRICS[key][5]]
    x = v[np.isin(rep["etype"], types) & np.isfinite(v)].astype(np.float64)
    if log:
        x = x[x > 0]
        if not len(x):
            return np.array([0.0, 1.0]), np.zeros(1, int)
        lo, hi = float(x.min()), float(x.max())
        edges = np.logspace(np.log10(lo), np.log10(hi * (1 + 1e-6)) + (1e-9 if hi == lo else 0.0), bins + 1)
    else:
        lo, hi = float(x.min()), float(x.max())
        pad = max(abs(hi), abs(lo), 1e-30) * 1e-6
        edges = np.linspace(lo, hi + pad, bins + 1)
    cnt, _ = np.histogram(x, edges)
    return edges, cnt


def to_html(rep, title="Mesh analysis"):
    """Self-contained HTML report (export)."""
    def f(x, unit=""):
        """Number with its unit, or a dash."""
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "—"
        return f"{x:.4g}{(' ' + unit) if unit and unit != '-' else ''}"
    h = [f"<h2>{title}</h2>"]
    col = {"ok": "#2a8a2a", "info": "#2a6ab0", "warn": "#b06000", "err": "#c00000"}
    sym = {"ok": "✔", "info": "ℹ", "warn": "⚠", "err": "✖"}
    h.append("<h3>Findings</h3><ul>")
    for lev, txt in verdicts(rep):
        h.append(f"<li style='color:{col[lev]}'>{sym[lev]} {txt}</li>")
    h.append("</ul>")
    if rep.get("dt_min"):
        h.append(f"<p><b>Stable time step</b> le / c<sub>d</sub> — {WAVE_SPEED_TEXT}: min {f(rep['dt_min'], 's')}, "
                 f"median {f(rep['dt_median'], 's')}; "
                 f"solver step ≈ {f(rep['dt_solver'], 's')} (factor {rep['dt_scale']:g})"
                 + (f"; ≈ {rep['increments']:.3g} increments for the end time" if rep.get("increments") else "")
                 + "</p>")
    h.append("<h3>Parts</h3>" + parts_table_html(rep))
    h.append("<h3>Element quality</h3><table border=1 cellspacing=0 cellpadding=3><tr><th>Metric</th><th>Limits "
             "(warning / error)</th><th>Min</th><th>1 %</th><th>Mean</th><th>Median</th><th>99 %</th><th>Max</th>"
             "<th>Warnings</th><th>Errors</th></tr>")
    for key, s in rep["summary"].items():
        lab, unit = METRICS[key][0], METRICS[key][1]
        h.append(f"<tr><td>{lab}</td><td>{limits_text(key)}</td>" + "".join(
            f"<td>{f(s[k], unit)}</td>" for k in ("min", "p1", "mean", "median", "p99", "max"))
            + f"<td>{s['warn']}</td><td>{s['err']}</td></tr>")
    h.append("</table>")
    if rep.get("worst_dt"):
        h.append("<h3>Elements with the smallest time step</h3>" + worst_dt_html(rep))
    return "<html><head><meta charset='utf-8'></head><body style='font-family:sans-serif'>" + "".join(h) + \
        "</body></html>"


def limits_text(key):
    """Text of the limits (warning / error) of a metric."""
    lab, unit, sense, w, e, types, _ = METRICS[key]
    if key in ("angle_min", "angle_max"):
        return " ; ".join(f"{'hex' if et == 'C3D8R' else 'tet'}: {ANGLE_LIMITS[et][key][0]:g} / "
                          f"{ANGLE_LIMITS[et][key][1]:g}°" for et in ("C3D8R", "C3D4"))
    if sense == "dt":
        return f"< {w:g} / {e:g} × median of the part"
    if sense is None:
        return "—"
    op = "<" if sense == "low" else ">"
    parts = []
    if w is not None:
        parts.append(f"{op} {w:g}")
    if e is not None:
        parts.append(f"{'≤' if sense == 'low' else '>'} {e:g}")
    return " / ".join(parts) or "—"


def parts_table_html(rep):
    """HTML table of the parts (elements, nodes, volume, mass, material, topology)."""
    def f(x, unit=""):
        """Number with its unit, or a dash."""
        if x is None:
            return "—"
        return f"{x:.4g}{(' ' + unit) if unit else ''}"
    h = ["<table border=1 cellspacing=0 cellpadding=3><tr><th>Part</th><th>Elements</th><th>Nodes</th>"
         "<th>Volume</th><th>Mass</th><th>Material, dilatational wave speed c<sub>d</sub></th><th>Surface</th><th>Pieces</th>"
         "<th>Coincident nodes</th><th>Inner free faces</th><th>Degenerate / duplicate</th></tr>"]
    for p in rep["parts"]:
        t = p.get("topology", {})
        typ = " + ".join(f"{v} {k}" for k, v in p["types"].items())
        h.append(f"<tr><td>{p['name']}</td><td>{typ}</td><td>{p['nodes']}</td><td>{f(p.get('volume'), 'm³')}</td>"
                 f"<td>{f(p.get('mass'), 'kg')}</td><td>{p['material'] or '—'}, "
                 f"{f(p.get('c'), 'm/s')}</td><td>{f(t.get('surface_area'), 'm²')}</td>"
                 f"<td>{t.get('components', '—')}</td><td>{t.get('coincident_nodes', 0)}</td>"
                 f"<td>{t.get('crack_faces', 0)}</td><td>{t.get('degenerate', 0)} / "
                 f"{t.get('duplicate_elements', 0)}</td></tr>")
    h.append("</table>")
    return "".join(h)


def worst_dt_html(rep):
    """HTML table of the elements with the smallest stable time step."""
    e = rep["elem"]
    h = ["<table border=1 cellspacing=0 cellpadding=3><tr><th>#</th><th>Element</th><th>Part</th>"
         "<th>le (m)</th><th>dt (s)</th><th>Aspect ratio</th><th>Scaled Jacobian</th></tr>"]
    for r, i in enumerate(rep["worst_dt"], 1):
        h.append(f"<tr><td>{r}</td><td>{int(rep['gid'][i]) + 1}</td><td>{rep['parts'][rep['part'][i]]['name']}</td>"
                 f"<td>{e['le'][i]:.4g}</td><td>{e['dt'][i]:.4g}</td><td>{e['edge_ratio'][i]:.3g}</td>"
                 f"<td>{e['sj'][i]:.3g}</td></tr>")
    h.append("</table>")
    return "".join(h)


def write_csv(rep, path):
    """Metrics of each analysed element (CSV, global element numbers from 1)."""
    keys = [k for k in ("volume", "sj", "quality", "edge_ratio", "angle_min", "angle_max", "warp", "dihedral_min",
                        "dihedral_max", "size_ratio", "le", "dt") if k in rep["elem"]]
    names = [p["name"] for p in rep["parts"]]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("element,part,type," + ",".join(keys) + "\n")
        n = len(rep["gid"])
        for a in range(0, n, 100_000):
            sl = slice(a, a + 100_000)
            cols = [np.char.mod("%d", rep["gid"][sl] + 1), np.asarray(names, dtype=object)[rep["part"][sl]],
                    np.where(rep["etype"][sl] == 0, "C3D8R", "C3D4")]
            vals = [np.char.mod("%.6g", rep["elem"][k][sl]) for k in keys]
            for row in zip(*cols, *vals):
                fh.write(",".join(map(str, row)) + "\n")

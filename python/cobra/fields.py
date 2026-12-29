"""Result fields that can be displayed (at the nodes or at the elements), computed from a frame. Independent
of the GUI.

The total strains (Hencky / logarithmic) are recomputed in post-processing from the displacements:
F = dx/dX at the element centre, C = F^T F, eps = 1/2 ln(C). The volumetric strain rate and the contact
quantities (pressure, opening, slip) are also computed in post-processing.
"""
from __future__ import annotations

import numpy as np

_HEX_DN = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float) / 8.0


def reference_gradients(nodes: np.ndarray, blocks) -> list[np.ndarray]:
    """dN_a/dX at the centre of each element: list (per block) of arrays (E, nnpe, 3) (None for SPH)."""
    out = []
    for etype, conn in blocks:
        if etype == "SPH":                               # particles: no element gradient
            out.append(None)
            continue
        X = nodes[conn]                                   # (E, n, 3)
        if etype == "C3D4":
            dn = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        else:
            dn = _HEX_DN
        J = np.einsum("eai,aj->eij", X, dn)               # dX_i / dxi_j
        det = np.linalg.det(J)
        h = np.abs(X - X.mean(axis=1, keepdims=True)).max(axis=(1, 2))
        ok = np.abs(det) > 1e-12 * np.maximum(h, 1e-300) ** 3   # reserve slots of the remeshing: degenerate
        Jinv = np.full_like(J, np.nan)
        if ok.any():
            Jinv[ok] = np.linalg.inv(J[ok])
        out.append(np.einsum("aj,eji->eai", dn, Jinv))    # dN_a/dX_i (NaN: degenerate element)
    return out


def log_strains(nodes, blocks, grads, u):
    """Logarithmic strains per element.
    Returns (eps_eq, max principal eps, volumetric eps, eps (E, 6) in Voigt order 11, 22, 33, 12, 23, 31).
    """
    x = nodes + u
    eqs, pmax, vol, comps = [], [], [], []
    for (etype, conn), G in zip(blocks, grads):
        if G is None:                                    # SPH particles: strains not defined here
            nan = np.full(conn.shape[0], np.nan)
            eqs.append(nan); pmax.append(nan); vol.append(nan); comps.append(np.full((conn.shape[0], 6), np.nan))
            continue
        F = np.einsum("eai,eaj->eij", x[conn], G)
        C = np.einsum("eki,ekj->eij", F, F)
        lam2, vec = np.linalg.eigh(C)
        lnl = 0.5 * np.log(np.maximum(lam2, 1e-300))      # principal strains
        eps = np.einsum("eik,ek,ejk->eij", vec, lnl, vec)
        ev = lnl.sum(axis=1)
        dev = lnl - ev[:, None] / 3.0
        eqs.append(np.sqrt(2.0 / 3.0 * (dev ** 2).sum(axis=1)))
        pmax.append(lnl.max(axis=1))
        vol.append(ev)
        comps.append(np.column_stack([eps[:, 0, 0], eps[:, 1, 1], eps[:, 2, 2],
                                      eps[:, 0, 1], eps[:, 1, 2], eps[:, 2, 0]]))
    return (np.concatenate(eqs), np.concatenate(pmax), np.concatenate(vol), np.concatenate(comps))


# Field catalogue: key -> (label, location, unit)
FIELDS = {
    "U":        ("Displacement |U|", "point", "m"),
    "U1":       ("Displacement U1", "point", "m"),
    "U2":       ("Displacement U2", "point", "m"),
    "U3":       ("Displacement U3", "point", "m"),
    "V":        ("Velocity |V|", "point", "m/s"),
    "V1":       ("Velocity V1", "point", "m/s"),
    "V2":       ("Velocity V2", "point", "m/s"),
    "V3":       ("Velocity V3", "point", "m/s"),
    "A":        ("Acceleration |A|", "point", "m/s²"),
    "A1":       ("Acceleration A1", "point", "m/s²"),
    "A2":       ("Acceleration A2", "point", "m/s²"),
    "A3":       ("Acceleration A3", "point", "m/s²"),
    "CFORCE":   ("Contact force |CF|", "point", "N"),
    "CF1":      ("Contact force CF1", "point", "N"),
    "CF2":      ("Contact force CF2", "point", "N"),
    "CF3":      ("Contact force CF3", "point", "N"),
    "MISES":    ("von Mises stress", "cell", "Pa"),
    "PRESS":    ("Pressure", "cell", "Pa"),
    "TRIAX":    ("Stress triaxiality σm/σeq", "cell", "-"),
    "LODE":     ("Lode parameter (2σ2−σ1−σ3)/(σ1−σ3)", "cell", "-"),
    "LODET":    ("Normalised Lode angle θ̄", "cell", "-"),
    "S11":      ("Stress S11", "cell", "Pa"),
    "S22":      ("Stress S22", "cell", "Pa"),
    "S33":      ("Stress S33", "cell", "Pa"),
    "S12":      ("Stress S12", "cell", "Pa"),
    "S23":      ("Stress S23", "cell", "Pa"),
    "S31":      ("Stress S31", "cell", "Pa"),
    "PEEQ":     ("Equivalent plastic strain PEEQ", "cell", "-"),
    "LE_EQ":    ("Equivalent logarithmic strain", "cell", "-"),
    "LE_MAX":   ("Max principal logarithmic strain", "cell", "-"),
    "LE_VOL":   ("Volumetric strain ln(J)", "cell", "-"),
    "LE11":     ("Logarithmic strain LE11", "cell", "-"),
    "LE22":     ("Logarithmic strain LE22", "cell", "-"),
    "LE33":     ("Logarithmic strain LE33", "cell", "-"),
    "TEMP":     ("Temperature", "cell", "K"),
    "DAMAGE":   ("Damage D", "cell", "-"),
    "EEFF":     ("Cumulative effective strain (ε_max criterion)", "cell", "-"),
    "EPDOT":    ("Equivalent plastic strain rate dPEEQ/dt", "cell", "1/s"),
    "EEDOT":    ("Effective strain rate dEEFF/dt  √(2/3 dev D : dev D)", "cell", "1/s"),
    "DENS":     ("Density ρ", "cell", "kg/m³"),
    "FT":       ("Weibull tensile strength ft (CZM)", "cell", "Pa"),
    "CSDMG":    ("Cohesive interface damage CSDMG", "point", "-"),
    "EVDOT":    ("Volumetric strain rate tr(D) = div v", "cell", "1/s"),
    "CPRESS":   ("Contact pressure CPRESS", "point", "Pa"),
    "COPEN":    ("Contact displacement CDISP - opening COPEN (gap to the facing surface, < 0: penetration)", "point", "m"),
    "CSLIP":    ("Contact displacement CDISP - slip CSLIP (tangential displacement relative to the facing surface)", "point", "m"),
}
#: contact fields computed in post-processing (exterior surface of the deformed configuration)
CONTACT_FIELDS = ("CPRESS", "COPEN", "CSLIP")


def field_info(key: str):
    """(label, location, unit) of a field, including the state variables "SDV<k>" of the VUMATs."""
    if key in FIELDS:
        return FIELDS[key]
    if key.startswith("SDV") and key[3:].isdigit():
        return (f"State variable {key} (VUMAT)", "cell", "-")
    raise KeyError(key)


KINEMATIC_FIELDS = ("A", "A1", "A2", "A3", "CFORCE", "CF1", "CF2", "CF3")


def field_requires(key: str) -> set:
    """Solver output sub-fields (OUTPUT_FIELDS) needed by a displayable field."""
    if key.startswith("SDV"):
        return {"SDV"}
    if key.startswith("LE") or key in ("U", "U1", "U2", "U3"):
        return {"U"}
    if key in ("V", "A"):
        return {f"{key}{i}" for i in (1, 2, 3)}
    if key == "CFORCE":
        return {"CF1", "CF2", "CF3"}
    if key == "CPRESS":
        return {"U", "CF1", "CF2", "CF3"}
    if key in ("COPEN", "CSLIP"):
        return {"U"}
    if key == "EVDOT":
        return {"U", "V1", "V2", "V3"}
    return {key}


def output_group(key: str) -> str:
    """Output group (GUI) of a displayable field."""
    if key.startswith("SDV"):
        return "SDV"
    if key.startswith("LE"):
        return "U"
    if key.startswith("CF"):
        return "CFORCE"
    if key in ("MISES", "PRESS", "TRIAX", "LODE", "LODET") or (key[0] == "S" and key[1:].isdigit()):
        return "S"
    if key[0] in "UVA" and (len(key) == 1 or key[1:].isdigit()):
        return key[0]
    return key


def available_fields(nsdv: int = 0, cohesive: bool = True, kinematics: bool = True, present=None) -> list[str]:
    """Fields offered; kinematics = accelerations and contact forces present (recent results);
    present: sub-fields available in the results (None: all).
    """
    keys = ([k for k in FIELDS if (cohesive or k != "CSDMG") and (kinematics or k not in KINEMATIC_FIELDS + ("CPRESS",))]
            + [f"SDV{k}" for k in range(1, nsdv + 1)])
    if present is not None:
        keys = [k for k in keys if field_requires(k) <= set(present)]
    return keys


class FieldEvaluator:
    """Computes the fields of a frame (with a per-frame cache of the strains and contact surfaces)."""

    def __init__(self, nodes, blocks):
        """nodes (N, 3) of the reference configuration and blocks [(etype, conn)] of the results."""
        self.nodes = np.asarray(nodes, dtype=float)
        self.blocks = blocks
        self._grads = None
        self._cache_key = None
        self._cache = None
        self._surf_key = None
        self._surf = None
        self._gap_key = None
        self._gap = None

    def _strains(self, frame):
        """Logarithmic strains of the frame (cached for the last frame)."""
        # key = references to the objects themselves (no id() that could be reused after release)
        key = (frame, frame.u)
        if self._cache_key is None or self._cache_key[0] is not frame or self._cache_key[1] is not frame.u:
            if self._grads is None:
                self._grads = reference_gradients(self.nodes, self.blocks)
            self._cache = log_strains(self.nodes, self.blocks, self._grads, frame.u.astype(float))
            self._cache_key = key
        return self._cache

    def evaluate(self, key: str, frame) -> np.ndarray:
        """Values of the field key for the frame: (nnode,) for a nodal field, (nelem,) for an element field.
        Raises KeyError for an unknown field or one that is not written in the results.
        """
        if key == "EVDOT":
            return self._div_v(frame)
        if key == "CPRESS":
            return self._cpress(frame)
        if key in ("COPEN", "CSLIP"):
            gap, slip = self._contact_gap(frame)
            return gap if key == "COPEN" else slip
        if key == "U":
            return np.linalg.norm(frame.u, axis=1)
        if key in ("U1", "U2", "U3"):
            return frame.u[:, int(key[1]) - 1]
        if key == "V":
            return np.linalg.norm(frame.v, axis=1)
        if key in ("V1", "V2", "V3"):
            return frame.v[:, int(key[1]) - 1]
        if key in KINEMATIC_FIELDS:
            arr = frame.a if key.startswith("A") else frame.fcon
            if arr is None:
                return np.full(frame.u.shape[0], np.nan)
            if key in ("A", "CFORCE"):
                return np.linalg.norm(arr, axis=1)
            return arr[:, int(key[-1]) - 1]
        if key in ("MISES", "PRESS", "TRIAX", "LODE", "LODET"):
            return frame.invariant(key)
        voigt = {"S11": 0, "S22": 1, "S33": 2, "S12": 3, "S23": 4, "S31": 5}
        if key in voigt:
            return frame.stress[:, voigt[key]]
        if key == "PEEQ":
            return frame.peeq
        if key == "TEMP":
            return frame.temperature
        if key == "DAMAGE":
            return frame.damage
        if key == "EEFF":
            return frame.eeff
        if key in ("EPDOT", "EEDOT", "DENS", "FT"):
            ex = getattr(frame, "extra", {}) or {}
            if key not in ex:
                raise KeyError(f"{key} not written in these results (output field not selected)")
            return ex[key]
        if key == "CSDMG":
            d = getattr(frame, "csdmg", None)
            if d is None:
                return np.full(frame.u.shape[0], np.nan)
            return d
        if key.startswith("SDV") and key[3:].isdigit():
            k = int(key[3:])
            if not 1 <= k <= frame.sdv.shape[1]:
                raise KeyError(f"{key} not in these results ({frame.sdv.shape[1]} SDV)")
            return frame.sdv[:, k - 1]
        eq, pmax, vol, comps = self._strains(frame)
        if key == "LE_EQ":
            return eq
        if key == "LE_MAX":
            return pmax
        if key == "LE_VOL":
            return vol
        if key in ("LE11", "LE22", "LE33"):
            return comps[:, int(key[2]) - 1]
        raise KeyError(key)


# ---------------------------------------------------------------------------------------------
# Fields computed in post-processing: volumetric strain rate, contact quantities
# ---------------------------------------------------------------------------------------------
_HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
_TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def exterior_surface(blocks, status, x):
    """Triangles of the exterior surface of the active elements (configuration x), oriented outwards.
    Square faces of hexahedra covered by two triangles of tetrahedra (local remeshing): internal.
    Returns (triangles, n) with n = 2 x area x unit normal of each triangle.
    """
    from .meshkern import elem_faces, face_match
    groups = {3: [], 4: []}                     # free faces: (nodes, centre of the owner element)
    off = 0
    for etype, conn in blocks:
        ne = conn.shape[0]
        act = np.asarray(status[off:off + ne]) > 0.5 if status is not None else np.ones(ne, bool)
        off += ne
        if etype == "SPH" or not act.any():
            continue
        c = conn[act] if not act.all() else conn
        tet = etype == "C3D4"
        groups[3 if tet else 4].append((c, elem_faces(c, _TET_FACES if tet else _HEX_FACES), 4 if tet else 6))
    out = {}
    for nv, items in groups.items():
        if not items:
            out[nv] = (np.zeros((0, nv), int), np.zeros((0, 3)))
            continue
        F = np.concatenate([f for _, f, _ in items]) if len(items) > 1 else items[0][1]
        first, inv = face_match(F)
        cnt = np.bincount(inv, minlength=first.size)
        free = np.nonzero(cnt[inv] == 1)[0]               # faces carried by a single active element
        starts = np.cumsum([0] + [f.shape[0] for _, f, _ in items])
        cen = np.empty((free.size, 3))
        for k, (c, f, nfe) in enumerate(items):           # centre of the owner of the free faces only
            m = (free >= starts[k]) & (free < starts[k + 1])
            cen[m] = x[c[(free[m] - starts[k]) // nfe]].mean(axis=1)
        out[nv] = (F[free, :nv], cen)
    (T, TC), (Q, QC) = out[3], out[4]
    drop_t = np.zeros(len(T), bool)
    keep_q = np.ones(len(Q), bool)
    if len(Q) and len(T):                       # free quadrilateral covered by two free triangles: internal
        tk = {tuple(r): i for i, r in enumerate(np.sort(T, axis=1).tolist())}
        for iq, q in enumerate(Q.tolist()):
            for a, b in (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))):
                i1_ = tk.get(tuple(sorted(q[k] for k in a))); i2_ = tk.get(tuple(sorted(q[k] for k in b)))
                if i1_ is not None and i2_ is not None:
                    keep_q[iq] = False; drop_t[i1_] = True; drop_t[i2_] = True
                    break
    T, TC = T[~drop_t], TC[~drop_t]
    Q, QC = Q[keep_q], QC[keep_q]
    tri = np.concatenate([T, Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if len(Q) else T
    cen = np.concatenate([TC, QC, QC]) if len(Q) else TC
    n = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    fc = x[tri].mean(axis=1)
    flip = np.einsum("ij,ij->i", n, fc - cen) < 0          # normal pointing out of the element
    tri[flip] = tri[flip][:, [0, 2, 1]]; n[flip] = -n[flip]
    return tri, n                                           # n: 2 x area x normal


def _closest_on_tri(p, a, b, c):
    """Closest point to p on the triangles (a, b, c) (vectorized, Ericson) and barycentric coordinates."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap); d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b; d3 = np.einsum("ij,ij->i", ab, bp); d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c; d5 = np.einsum("ij,ij->i", ab, cp); d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / den; w = vc / den
    u = 1 - v - w
    bary = np.stack([u, v, w], axis=1)
    # outer regions: vertices and edges
    m = (d1 <= 0) & (d2 <= 0); bary[m] = [1, 0, 0]
    m = (d3 >= 0) & (d4 <= d3); bary[m] = [0, 1, 0]
    m = (d6 >= 0) & (d5 <= d6); bary[m] = [0, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / (d1 - d3); bary[m] = np.stack([1 - t, t, 0 * t], 1)[m]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / (d2 - d6); bary[m] = np.stack([1 - t, 0 * t, t], 1)[m]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); bary[m] = np.stack([0 * t, 1 - t, t], 1)[m]
    bary = np.nan_to_num(bary, nan=1.0 / 3.0)
    q = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    return q, bary


def _fe_surface(self, frame):
    """Deformed exterior surface of the frame: (x, triangles, 2 x area normals, oriented nodal areas); the
    topology is recomputed only when the set of active elements changes.
    """
    key = (frame, frame.u)
    if self._surf_key is None or self._surf_key[0] is not frame or self._surf_key[1] is not frame.u:
        x = self.nodes + frame.u.astype(float)
        st = getattr(frame, "status", None)
        tk = None if st is None else hash((np.asarray(st) > 0.5).tobytes())
        if getattr(self, "_topo_key", 0) != tk or getattr(self, "_topo", None) is None:
            # topology (free faces of the active elements), oriented on the reference configuration:
            # recomputed only when elements are eroded / created
            self._topo = exterior_surface(self.blocks, st, self.nodes)[0]
            self._topo_key = tk
        tri = self._topo
        n2 = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]) if len(tri) else np.zeros((0, 3))
        nn = self.nodes.shape[0]
        av = np.zeros((nn, 3))
        for k in range(3):                                   # oriented nodal area: 1/3 of each triangle
            np.add.at(av, tri[:, k], n2 / 6.0)
        self._surf = (x, tri, n2, av)
        self._surf_key = key
    return self._surf


def _fe_div_v(self, frame):
    """tr(D) = tr(dv/dX F^-1) at the centre of each element (volumetric strain rate, 1/s)."""
    if frame.v is None:
        raise KeyError("EVDOT: velocities not written in these results (output field V)")
    if self._grads is None:
        self._grads = reference_gradients(self.nodes, self.blocks)
    x = self.nodes + frame.u.astype(float); v = frame.v.astype(float)
    out = []
    for (etype, conn), G in zip(self.blocks, self._grads):
        if G is None:
            out.append(np.full(conn.shape[0], np.nan)); continue
        F = np.einsum("eai,eaj->eij", x[conn], G)
        Lv = np.einsum("eai,eaj->eij", v[conn], G)           # dv/dX
        with np.errstate(all="ignore"):
            Fi = np.linalg.inv(F)
        out.append(np.einsum("eij,eji->e", Lv, Fi))
    r = np.concatenate(out)
    st = getattr(frame, "status", None)
    if st is not None:
        r = np.where(np.asarray(st) > 0.5, r, np.nan)
    return r


def _fe_cpress(self, frame):
    """Nodal contact pressure: normal (inward) component of the contact force / nodal contact area. Contact
    area = one third of the areas of the incident faces, weighted by max(0, -n.f) (projection on the direction
    of the force): at edges and corners only the faces carrying the contact count; contact normal = mean of
    the normals of these faces. Nodes off the surface or without force: 0.
    """
    return self._contact_area(frame)[0]


def _fe_contact_area(self, frame):
    """(contact pressure (nnode,), contact area (nnode,)) of the frame (see _fe_cpress)."""
    if frame.fcon is None:
        raise KeyError("CPRESS: contact forces not written in these results (output field CF)")
    x, tri, n2, av = self._surface(frame)
    nn = x.shape[0]
    p = np.zeros(nn); ap = np.zeros(nn)
    if len(tri) == 0:
        return p, ap
    f = frame.fcon.astype(float)
    fm = np.linalg.norm(f, axis=1)
    fh = f / np.maximum(fm, 1e-300)[:, None]
    at = 0.5 * np.linalg.norm(n2, axis=1)
    tn = n2 / np.maximum(2.0 * at, 1e-300)[:, None]
    nc = np.zeros((nn, 3))
    for k in range(3):
        v = tri[:, k]
        w = np.maximum(-np.einsum("ij,ij->i", tn, fh[v]), 0.0) * at / 3.0
        np.add.at(ap, v, w)
        np.add.at(nc, v, w[:, None] * tn)
    ok = (ap > 0) & (fm > 0)
    nh = nc[ok] / np.maximum(np.linalg.norm(nc[ok], axis=1), 1e-300)[:, None]
    p[ok] = np.maximum(-np.einsum("ij,ij->i", f[ok], nh), 0.0) / ap[ok]
    return p, ap

def _fe_contact_gap(self, frame):
    """COPEN / CSLIP: for each surface node, nearest triangle of the facing surface (opposite normal, not
    containing the node); COPEN = signed distance along the normal of that triangle (< 0: penetration), CSLIP =
    norm of the tangential displacement of the node relative to the facing point. Kept: triangles in front of
    the node (almost normal distance), penetration < 0.2 mean edge; nodes without facing surface closer than 2
    mean edges: NaN.
    """
    key = (frame, frame.u)
    if self._gap_key is not None and self._gap_key[0] is frame and self._gap_key[1] is frame.u:
        return self._gap
    from scipy.spatial import cKDTree
    x, tri, n2, av = self._surface(frame)
    nn = self.nodes.shape[0]
    gap = np.full(nn, np.nan); slip = np.full(nn, np.nan)
    if len(tri) == 0:
        self._gap = (gap, slip); self._gap_key = key
        return self._gap
    A = np.linalg.norm(av, axis=1)
    sn = np.nonzero(A > 0)[0]
    nh = av[sn] / A[sn, None]
    fc = x[tri].mean(axis=1)
    he = np.linalg.norm(x[tri[:, 1]] - x[tri[:, 0]], axis=1).mean()
    cap = 2.0 * he
    tn = n2 / np.maximum(np.linalg.norm(n2, axis=1), 1e-300)[:, None]
    # triangles incident to each surface node (normals of the faces of the node, not their mean: at the
    # edges the mean nodal normal leans towards the side faces)
    pos = np.full(nn, -1); pos[sn] = np.arange(sn.size)
    rn = pos[tri.ravel()]; rt = np.repeat(np.arange(len(tri)), 3)
    o = np.argsort(rn, kind="stable"); rn, rt = rn[o], rt[o]
    cnt = np.bincount(rn, minlength=sn.size)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    inc = np.full((sn.size, max(int(cnt.max()), 1)), -1)
    inc[rn, np.arange(rn.size) - start[rn]] = rt
    kq = min(2 * inc.shape[1] + 16, len(tri))                          # own triangles + coincident opposite lip
    d, idx = cKDTree(fc).query(x[sn], k=kq, distance_upper_bound=cap + he)
    idx = np.atleast_2d(idx); d = np.atleast_2d(d)
    if kq == 1:
        idx = idx.T; d = d.T
    best = np.full(sn.size, np.inf); bq = np.zeros((sn.size, 3)); bb = np.zeros((sn.size, 3))
    bt = np.full(sn.size, -1)
    u = frame.u.astype(float)
    for j in range(kq):
        t = idx[:, j]
        valid = t < len(tri)
        tt = np.where(valid, t, 0)
        T = tri[tt]
        valid &= ~np.any(T == sn[:, None], axis=1)                       # not a triangle of the node
        dots = np.einsum("ikj,ij->ik", tn[np.maximum(inc, 0)], tn[tt])
        valid &= np.any((inc >= 0) & (dots < -0.5), axis=1)                # facing surfaces
        if not valid.any():
            continue
        q, bary = _closest_on_tri(x[sn], x[T[:, 0]], x[T[:, 1]], x[T[:, 2]])
        dist = np.linalg.norm(x[sn] - q, axis=1)
        g = np.einsum("ij,ij->i", x[sn] - q, tn[tt])
        valid &= (np.abs(g) >= 0.8 * dist) | (dist < 1e-3 * he)           # node in front of the triangle (or coincident)
        valid &= g >= -0.2 * he                                           # plausible penetration
        better = valid & (dist < best)
        best[better] = dist[better]; bq[better] = q[better]; bb[better] = bary[better]; bt[better] = tt[better]
    ok = (bt >= 0) & (best <= cap)
    if ok.any():
        i = sn[ok]; T = tri[bt[ok]]; nt = tn[bt[ok]]
        gap[i] = np.einsum("ij,ij->i", x[i] - bq[ok], nt)
        up = np.einsum("ik,ikj->ij", bb[ok], u[T])
        du = u[i] - up
        du -= np.einsum("ij,ij->i", du, nt)[:, None] * nt
        slip[i] = np.linalg.norm(du, axis=1)
    self._gap = (gap, slip); self._gap_key = key
    return self._gap


FieldEvaluator._surface = _fe_surface
FieldEvaluator._div_v = _fe_div_v
FieldEvaluator._cpress = _fe_cpress
FieldEvaluator._contact_area = _fe_contact_area
FieldEvaluator._contact_gap = _fe_contact_gap

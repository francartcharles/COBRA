"""Conversion of a mesh (C3D8R / C3D4) into SPH particles.

An "SPH" part is meshed normally (generator, sketch, imported file...), then each element is replaced by
particles: k x k x k per hexahedron (centres of the sub-cells in the parametric space, volume = Jacobian x
parametric volume, exact total for a parallelepiped hexahedron) or 1 per tetrahedron (k > 1: 4 particles at
the centres of the 4 corner sub-tetrahedra plus the central octahedron). Smoothing length h = hfac x V^(1/3)
(hfac ~ 1.2 - 1.5: 40 to 100 neighbours).
"""
from __future__ import annotations

import numpy as np

SPH_DEFAULTS = {"per_edge": 1, "hfac": 1.3, "alpha": 0.5, "beta": 1.0}

#: Residual behaviour of failed particles (fragmented ceramic...): mode "none" (stress free),
#: "pressure" (compaction pressure p = K max(J_ref/J - 1, 0), no tension or shear),
#: "granular" (pressure + limited shear q <= B sigma_HEL (p/P_HEL)^M, capped at q_max).
#: K, G = 0: moduli of the material (E, nu of the VUMAT). SI units.
FAILED_MODES = {"none": 0, "pressure": 1, "granular": 2}
FAILED_DEFAULTS = {"mode": "none", "K": 0.0, "G": 0.0, "B": 0.35, "M": 1.0, "shel": 10e9, "phel": 5e9,
                   "qmax": 0.0}


def failed_record(failed: dict | None) -> np.ndarray:
    """Record (mode, K, G, B, M, sigma_HEL, P_HEL, q_max) of the failed-particle behaviour, read by
    cobra_io.f90; raises ValueError for an unknown mode or invalid parameters.
    """
    f = {**FAILED_DEFAULTS, **(failed or {})}
    mode = f["mode"]
    if mode not in FAILED_MODES:
        raise ValueError(f"SPH failed particles: unknown mode '{mode}'")
    if mode != "none":
        if f["K"] < 0 or f["G"] < 0:
            raise ValueError("SPH failed particles: negative K or G")
    if mode == "granular":
        if f["B"] < 0 or f["M"] <= 0 or f["shel"] <= 0 or f["phel"] <= 0 or f["qmax"] < 0:
            raise ValueError("SPH failed particles (granular): B >= 0, M > 0, σ_HEL > 0, P_HEL > 0, q_max >= 0")
    return np.array([FAILED_MODES[mode], f["K"], f["G"], f["B"], f["M"], f["shel"], f["phel"], f["qmax"]],
                    dtype=np.float64)

_XI = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


class ParticleData:
    """Initial volumes and smoothing lengths of the particles of an SPH block (in particle order)."""

    def __init__(self, volume, h, alpha=1.0, beta=2.0, extent=None):
        """volume, h: arrays (n,); alpha, beta: artificial viscosity coefficients; extent: half extents (n, 3)
        (default: half of the cube root of the volume).
        """
        self.volume = np.asarray(volume, float)
        # half extent (n, 3) of the volume of each particle along x, y, z (selections by plane / box)
        self.extent = (np.repeat(0.5 * self.volume[:, None] ** (1.0 / 3.0), 3, axis=1) if extent is None
                       else np.asarray(extent, float))
        self.h = np.asarray(h, float)
        self.alpha, self.beta = float(alpha), float(beta)
        self.planes = []        # symmetry planes / smooth walls: (axis 0..2, position) - mirror particles
        self.link = -1          # >= 0: reserve particles of the elements of the linked block (erosion -> SPH)
        self.failed = None      # residual behaviour of the failed particles (FAILED_DEFAULTS)


def _hex_particles(nodes, conn, k):
    """Particles of hexahedra: k^3 per element at the centres of the parametric sub-cells; returns
    (positions (E k^3, 3), volumes (E k^3,)).
    """
    x = nodes[conn]                                           # (E, 8, 3)
    g = (np.arange(k) + 0.5) / k * 2.0 - 1.0                   # centres of the sub-cells
    pts, vols = [], []
    for a in g:
        for b in g:
            for c in g:
                q = np.array([a, b, c])
                N = np.prod(1 + _XI * q, axis=1) / 8.0
                dN = np.empty((8, 3))
                for d in range(3):
                    o = [m for m in range(3) if m != d]
                    dN[:, d] = _XI[:, d] * (1 + _XI[:, o[0]] * q[o[0]]) * (1 + _XI[:, o[1]] * q[o[1]]) / 8.0
                J = np.einsum("eni,nk->eik", x, dN)
                pts.append(np.einsum("n,eni->ei", N, x))
                vols.append(np.linalg.det(J) * (2.0 / k) ** 3)
    return np.stack(pts, axis=1).reshape(-1, 3), np.abs(np.stack(vols, axis=1).reshape(-1))


def _tet_particles(nodes, conn, k):
    """Particles of tetrahedra: 1 at the centre (k <= 1) or 5 (4 corner sub-tetrahedra + octahedron)."""
    x = nodes[conn]                                           # (E, 4, 3)
    v = np.abs(np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))) / 6
    if k <= 1:
        return x.mean(axis=1), v
    # 4 corner sub-tetrahedra (scaling 1/2) + central octahedron (volume 1/2) at the centre
    pts = [0.5 * (x + x[:, [i]]).mean(axis=1) for i in range(4)] + [x.mean(axis=1)]
    vols = [v / 8.0] * 4 + [v / 2.0]
    return np.stack(pts, axis=1).reshape(-1, 3), np.stack(vols, axis=1).reshape(-1)


def mesh_to_particles(nodes, blocks, per_edge: int = 1, hfac: float = 1.3, return_source: bool = False):
    """Particles (positions (n, 3), volumes (n,), smoothing lengths (n,)) of a mesh;
    return_source: also the source of each particle (per block: (connectivity, element index of each particle)).
    """
    k = max(1, int(per_edge))
    if not 1.0 <= hfac <= 3.0:
        raise ValueError("SPH: smoothing length factor expected in [1, 3]")
    P, V, S = [], [], []
    for etype, conn in blocks:
        if etype == "SPH":
            raise ValueError("SPH: part already made of particles")
        p, v = (_tet_particles if etype == "C3D4" else _hex_particles)(np.asarray(nodes, float), conn, k)
        per = p.shape[0] // max(conn.shape[0], 1)
        src = np.repeat(np.arange(conn.shape[0]), per)
        ok = v > 0
        P.append(p[ok]); V.append(v[ok]); S.append((conn, src[ok]))
    P, V = np.concatenate(P), np.concatenate(V)
    if P.shape[0] == 0:
        raise ValueError("SPH: no particle (empty mesh)")
    if return_source:
        return P, V, hfac * V ** (1.0 / 3.0), S
    return P, V, hfac * V ** (1.0 / 3.0)


def particle_order(P, mode="morton"):
    """Permutation of the particles: "morton" (memory locality), "auto" (Morton only when the original order
    is less local: imported or free meshes...), "none", "random" (tests).
    """
    n = P.shape[0]
    if mode == "none" or n < 2:
        return np.arange(n)
    if mode == "random":
        return np.random.default_rng(0).permutation(n)
    lo = P.min(axis=0); span = float(np.max(np.ptp(P, axis=0))) or 1.0
    q = np.clip(((P - lo) / span * (2 ** 21 - 1)).astype(np.uint64), 0, 2 ** 21 - 1)

    def spread(v):                                   # interleaved bits (21 bits -> 63 bits)
        """Spread the 21 low bits of v over 63 bits (one bit every three), for the Morton code."""
        v = v & np.uint64(0x1fffff)
        v = (v | (v << np.uint64(32))) & np.uint64(0x1f00000000ffff)
        v = (v | (v << np.uint64(16))) & np.uint64(0x1f0000ff0000ff)
        v = (v | (v << np.uint64(8))) & np.uint64(0x100f00f00f00f00f)
        v = (v | (v << np.uint64(4))) & np.uint64(0x10c30c30c30c30c3)
        v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
        return v
    code = spread(q[:, 0]) | (spread(q[:, 1]) << np.uint64(1)) | (spread(q[:, 2]) << np.uint64(2))
    perm = np.argsort(code, kind="stable")
    if mode == "auto":                               # keep the original order if it is already as local
        try:                                         # mean index gap (log) between close neighbours
            from scipy.spatial import cKDTree
            sub = np.random.default_rng(0).choice(n, size=min(n, 4000), replace=False)
            k = min(13, n)

            def spread_idx(order):
                """Mean log index gap between each sampled particle and its nearest neighbours for the order."""
                inv_ = np.empty(n, np.int64); inv_[order] = np.arange(n)
                _, nb = cKDTree(P).query(P[sub], k=k)
                d = np.abs(inv_[nb[:, 1:]] - inv_[sub][:, None])
                return float(np.log1p(d).mean())
            # original order clearly better than a random order (structured mesh): kept
            if spread_idx(np.arange(n)) <= 0.7 * spread_idx(np.random.default_rng(1).permutation(n)):
                return np.arange(n)
        except ImportError:
            pass
    return perm


def convert_part(nodes, blocks, settings: dict | None = None, nsets: dict | None = None):
    """Part entirely converted: (nodes, [("SPH", conn)], ParticleData, message[, nsets]).
    nsets: node sets of the mesh, transferred to the particles (particles coming from an element with at least
    one node in the set); returned in 5th position when given.
    """
    s = {**SPH_DEFAULTS, **(settings or {})}
    P, V, h, S = mesh_to_particles(nodes, blocks, int(s["per_edge"]), float(s["hfac"]), return_source=True)
    k = max(1, int(s["per_edge"]))
    ext = np.concatenate([(np.ptp(np.asarray(nodes)[bconn], axis=1) / (2.0 * k))[src] for bconn, src in S])
    if not (s["alpha"] >= 0 and s["beta"] >= 0):
        raise ValueError("SPH: artificial viscosity coefficients must be >= 0")
    # computation order: Morton curve (Z-order) -> neighbouring particles stored side by side in memory
    perm = particle_order(P, s.get("order", "auto"))
    P, V, h, ext = P[perm], V[perm], h[perm], ext[perm]
    inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)
    conn = np.arange(P.shape[0], dtype=np.int64)[:, None]
    msg = (f"SPH: {P.shape[0]} particles ({int(s['per_edge'])}³ per hexahedron), spacing "
           f"{np.median(V) ** (1 / 3):.3g} m, smoothing length {np.median(h):.3g} m")
    pdat = ParticleData(V, h, s["alpha"], s["beta"], ext)
    pdat.failed = s.get("failed")
    out = (P, [("SPH", conn)], pdat, msg)
    if nsets is None:
        return out
    new = {}
    nn = np.asarray(nodes).shape[0]
    for name, ids in nsets.items():
        mark = np.zeros(nn, bool); mark[np.asarray(ids, dtype=np.int64)] = True
        sel, off = [], 0
        for bconn, src in S:
            hit = mark[bconn].any(axis=1)
            sel.append(off + np.nonzero(hit[src])[0]); off += src.size
        new[name] = np.sort(inv[np.concatenate(sel).astype(np.int64)])
    return out + (new,)


def reserve_particles(nodes, blocks, settings: dict | None = None):
    """"Reserve" particles for the conversion of eroded elements into SPH: one per element of each finite
    element block (same order), at the element centre, volume = element volume.
    Returns [(positions, ParticleData with link = index of the source block in blocks)].
    """
    from .model import exact_volumes
    s = {**SPH_DEFAULTS, **(settings or {})}
    out = []
    for ib, (etype, conn) in enumerate(blocks):
        if etype == "SPH":
            continue
        P = np.asarray(nodes)[conn].mean(axis=1)
        V = np.abs(exact_volumes(np.asarray(nodes), etype, conn))
        V = np.maximum(V, 1e-30)
        ext = np.ptp(np.asarray(nodes)[conn], axis=1) / 2.0
        pd = ParticleData(V, float(s["hfac"]) * V ** (1.0 / 3.0), s["alpha"], s["beta"], ext)
        pd.link = ib
        pd.dormant = True
        pd.failed = s.get("failed")
        out.append((P, pd))
    return out

"""Definition of a Cobra model and launch of the Fortran solver.

The model is written to a simple binary file ("stream" access, native byte order) that the solver reads back
as it is: no external dependency. Model collects the nodes, materials, element blocks, boundary conditions,
loads, interactions (ties, cohesive interfaces, contacts), phase-field settings and history outputs; write()
produces input.bin (layout read by src/cobra_io.f90) and run() starts the solver and returns a Results.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Codes shared with src/cobra_kinds.f90: name -> (code, nodes per element)
ELEMENT_TYPES = {"C3D8R": (1, 8), "C3D4": (2, 4), "SPH": (3, 1),
                 # 2D continuum elements (planar: plane strain CPE / plane stress CPS; axisymmetric CAX, x = radius,
                 # y = axis), nodes counter-clockwise in the (x, y) plane, z = 0
                 "CPE3": (5, 3), "CPS3": (5, 3), "CAX3": (5, 3),
                 "CPE4R": (6, 4), "CPS4R": (6, 4), "CAX4R": (6, 4),
                 "CPE4": (7, 4), "CPS4": (7, 4), "CAX4": (7, 4)}
VTK_CELL_TYPES = {"C3D8R": 12, "C3D4": 10, "SPH": 1, "CPE3": 5, "CPS3": 5, "CAX3": 5,
                  "CPE4R": 9, "CPS4R": 9, "CAX4R": 9, "CPE4": 9, "CPS4": 9, "CAX4": 9}
#: formulation of the 2D element types (record of the block in input.bin): 1 plane strain, 2 plane stress,
#: 3 axisymmetric
ELEMENT_2D = {k: {"CPE": 1, "CPS": 2, "CAX": 3}[k[:3]] for k in ELEMENT_TYPES if k[:3] in ("CPE", "CPS", "CAX")}
#: model dimension: "3D", "2D" (planar: plane strain / plane stress) or "AXI" (axisymmetric); code of input.bin
MODEL_DIMS = {"3D": 0, "2D": 1, "AXI": 2}


def is_2d(etype: str) -> bool:
    """Is the element type a 2D (planar or axisymmetric) element?"""
    return etype in ELEMENT_2D


def element_2d_type(shape: str, formulation: str, integration: str = "reduced") -> str:
    """2D element type of a mesh cell shape ("tri" / "quad"), formulation ("strain", "stress", "axi") and
    integration of the quadrilaterals ("reduced": 1 point + hourglass, "full": 2 x 2 points)."""
    pre = {"strain": "CPE", "stress": "CPS", "axi": "CAX"}[formulation]
    if shape == "tri":
        return pre + "3"
    return pre + ("4" if integration == "full" else "4R")

_DOF = {"x": 1, "y": 2, "z": 3}


# Materials: see materials.py (modular laws). Elastic / JohnsonCook are shortcuts.
from .materials import Elastic, JohnsonCook, to_records as _material_records  # noqa: E402,F401


@dataclass
class Control:
    """Settings of the computation: end time, outputs, time-step factor, hourglass and bulk viscosity."""
    t_end: float
    n_frames: int = 20                 # number of field outputs (initial state excluded), when output_interval = 0
    dt_scale: float = 0.9              # safety factor on the critical time step
    hourglass: float = 0.1             # viscous hourglass coefficient qv (C3D8R)
    bulk_viscosity: tuple[float, float] = (0.06, 1.2)
    dt_max: float = 1.0e30
    hourglass_type: str = "viscous"    # "viscous", "stiffness", "combined", "enhanced" or "none" (default of the blocks)
    hourglass_stiffness: float = 0.05  # stiffness coefficient qs
    hourglass_tangent: bool = False    # hourglass stiffness x (tangent G / elastic G) (stiffness, combined, enhanced)
    hourglass_tangent_min: float = 0.05
    #: cohesive interfaces: the critical step of the cohesive springs is combined with the one of the elements
    #: (1/dt^2 = 1/dt_elements^2 + 1/dt_springs^2: a node carries both stiffnesses) instead of taking the smaller of
    #: the two; rigorous bound, step reduced by up to 29 % when both are close. Off by default.
    cohesive_dt_combined: bool = False

    output_interval: float = 0.0       # > 0: outputs every output_interval seconds (takes precedence over n_frames)
    outputs: tuple | None = None       # output fields (keys of OUTPUT_FIELDS); None: all

    def output_mask(self) -> int:
        """Bit mask of the output fields written by the solver (required fields added; invariants dropped when
        the six stress components are written, since they are recomputed in post-processing).
        """
        return output_mask(self.outputs)

    def as_array(self) -> np.ndarray:
        """Control record of input.bin: t_end, dt_scale, output interval, qv, bulk viscosity (2), dt_max,
        hourglass type, qs, output mask, combined cohesive step (0 / 1).
        """
        if self.output_interval and self.output_interval > 0:
            out = float(self.output_interval)
        else:
            out = self.t_end / self.n_frames if self.n_frames > 0 else 0.0
        return np.array([self.t_end, self.dt_scale, out, self.hourglass,
                         self.bulk_viscosity[0], self.bulk_viscosity[1], self.dt_max,
                         HOURGLASS_TYPES[self.hourglass_type][0], self.hourglass_stiffness,
                         float(self.output_mask()), 1.0 if self.cohesive_dt_combined else 0.0], dtype=np.float64)

    def hourglass_record(self, override: dict | None = None) -> np.ndarray:
        """(type, qv, qs) of a block: setting specific to the part, otherwise the one of the computation."""
        h = {"type": self.hourglass_type, "qv": self.hourglass, "qs": self.hourglass_stiffness}
        if override:
            h.update({k: v for k, v in override.items() if v is not None})
        if h["type"] not in HOURGLASS_TYPES:
            raise ValueError(f"unknown hourglass control: {h['type']}")
        if h["qv"] < 0 or h["qs"] < 0:
            raise ValueError("negative hourglass coefficients")
        return np.array([HOURGLASS_TYPES[h["type"]][0], h["qv"], h["qs"]], dtype=np.float64)

    def hourglass_tangent_record(self, override: dict | None = None) -> np.ndarray:
        """(active, minimum ratio) of the tangent hourglass stiffness of a block."""
        on, rmin = self.hourglass_tangent, self.hourglass_tangent_min
        if override:
            if override.get("tangent") is not None:
                on = bool(override["tangent"])
            if override.get("tangent_min") is not None:
                rmin = float(override["tangent_min"])
        if not 0.0 < rmin <= 1.0:
            raise ValueError("hourglass: minimum tangent stiffness ratio expected in ]0, 1]")
        return np.array([1.0 if on else 0.0, rmin], dtype=np.float64)


# Cohesive interfaces (SI units): stiffnesses Knn, Kss, Ktt (Pa/m), initiation stresses (Pa),
# fracture energies GnC, GsC, GtC (J/m^2), Benzeggagh-Kenane exponent eta, displacement at failure (m)
COHESIVE_DEFAULTS = {"kn": 1e14, "ks": 5e13, "kt": 5e13, "criterion": "maxs", "tn0": 50e6, "ts0": 80e6, "tt0": 80e6,
                     "evolution": "bk", "gn": 300.0, "gs": 1000.0, "gt": 1000.0, "eta": 1.45, "dfail": 0.0,
                     "compression": "cohesive", "mu_p": 0.0, "mu_p_energy": False,
                     # advanced (optional): stiffness from the adjacent elements, K = moduli / t_i
                     "k_elements": False, "k_thickness": 0.0, "k_sdv": [0, 0, 0],
                     # advanced (optional): strengths / energies function of the rate of separation r (m/s):
                     # x [1 + C ln(r / r0)] for r > r0, filtered with the time constant tau, capped at r_cap
                     "rate_dep": False, "rate_ct": 0.0, "rate_cg": 0.0, "rate_ref": 1e-3, "rate_tau": 0.0,
                     "rate_cap": 0.0}
#: mu_p: pressure sensitivity of the shear initiation strengths (internal friction, Mohr-Coulomb type):
#: ts0' = ts0 + mu_p <-tn>, tt0' = tt0 + mu_p <-tn> (normal compression tn < 0 raises the shear strength;
#: 0 = usual MAXS / QUADS criteria). Typical 0.2 - 0.5 for polymer-matrix laminates.
#: mu_p_energy: the shear fracture energy is raised too, as the square of the strength ratio (ts0'/ts0)^2, so that
#: the softening is not made brittle by the compression (False by default: energies independent of the pressure).
#: normal compression of a cohesive interface before failure: "cohesive" (default) = stiffness Knn of the law
#: also in compression (validated on the ceramic / Dyneema impact: back-face velocity close to the
#: measurement); "hard" = no interpenetration (stiffness raised to the stable penalty 0.5 m_eff/dt^2, as a
#: hard normal contact)
COHESIVE_COMPRESSION = {"cohesive": "Cohesive stiffness Knn also in compression (default)",
                        "hard": "Hard (no interpenetration, stable penalty 0.5 m/dt²)"}

# Output fields: bit of the mask (cobra_model.f90, OUT_*), label - one entry per component (sub-field),
# the state variables of the VUMATs remaining a single block; U and STATUS always written
OUTPUT_FIELDS = {
    "U": (0, "U — displacement"),
    "V1": (1, "V1"), "V2": (2, "V2"), "V3": (3, "V3"),
    "A1": (4, "A1"), "A2": (5, "A2"), "A3": (6, "A3"),
    "CF1": (7, "CF1"), "CF2": (8, "CF2"), "CF3": (9, "CF3"),
    "S11": (10, "S11"), "S22": (11, "S22"), "S33": (12, "S33"), "S12": (13, "S12"), "S23": (14, "S23"),
    "S31": (15, "S31"),
    "MISES": (16, "MISES"), "PRESS": (17, "PRESS"), "TRIAX": (18, "TRIAX (triaxiality)"),
    "LODE": (19, "LODE (Lode parameter)"), "LODET": (20, "LODET (normalised Lode angle)"),
    "PEEQ": (21, "PEEQ — equivalent plastic strain"),
    "TEMP": (22, "TEMP — temperature"),
    "STATUS": (23, "STATUS — element status (eroded / active)"),
    "DAMAGE": (24, "DAMAGE — damage"),
    "EEFF": (25, "EEFF — effective strain"),
    "SDV": (26, "SDV — VUMAT state variables (all)"),
    "CSDMG": (27, "CSDMG — cohesive interface damage"),
    "EPDOT": (28, "EPDOT — equivalent plastic strain rate"),
    "EEDOT": (29, "EEDOT — effective strain rate"),
    "DENS": (30, "DENS — density"),
}
#: groups of sub-fields (interface, older cases: "V", "S"... = the whole group)
OUTPUT_GROUPS = {
    "V": ("V — velocity", ("V1", "V2", "V3")),
    "A": ("A — acceleration", ("A1", "A2", "A3")),
    "CFORCE": ("CFORCE — contact force", ("CF1", "CF2", "CF3")),
    "S": ("S — stress components", ("S11", "S22", "S33", "S12", "S23", "S31")),
    "SINV": ("Stress invariants", ("MISES", "PRESS", "TRIAX", "LODE", "LODET")),
}
STRESS_COMPONENTS = OUTPUT_GROUPS["S"][1]
STRESS_INVARIANTS = OUTPUT_GROUPS["SINV"][1]
OUTPUT_REQUIRED = ("U", "STATUS")
OUTPUT_ALL = (1 << 31) - 1


def output_mask(outputs=None) -> int:
    """Bit mask of the output fields keys (None: all); U and STATUS always written, stress invariants dropped when
    the six components are written (recomputed in post-processing)."""
    keys = list(OUTPUT_FIELDS) if outputs is None else expand_outputs(outputs)
    bad = [k for k in keys if k not in OUTPUT_FIELDS]
    if bad:
        raise ValueError(f"unknown output field(s): {', '.join(bad)}")
    keys = set(keys) | set(OUTPUT_REQUIRED)
    if set(STRESS_COMPONENTS) <= keys:          # invariants recomputed in post-processing
        keys -= set(STRESS_INVARIANTS)
    mk = 0
    for k in keys:
        mk |= 1 << OUTPUT_FIELDS[k][0]
    return mk


def expand_outputs(keys) -> list[str]:
    """Output keys -> sub-fields (the old groups "V", "A", "CFORCE", "S" are expanded; "S" of older cases =
    components and invariants).
    """
    out = []
    for k in keys:
        if k == "S":
            out += list(STRESS_COMPONENTS) + list(STRESS_INVARIANTS)
        elif k in OUTPUT_GROUPS:
            out += list(OUTPUT_GROUPS[k][1])
        else:
            out.append(k)
    return list(dict.fromkeys(out))


#: Integration of the 8-node hexahedra: reduced (C3D8R, 1 point + hourglass control) or full (C3D8,
#: 2 x 2 x 2 points with selective B-bar volumetric integration, no hourglass mode). Fortran code of the full one: 4.
HEX_INTEGRATIONS = {
    "reduced": "Reduced, 1 point (C3D8R) + hourglass control",
    "full": "Full, 2×2×2 points (C3D8, selective B-bar): no hourglass",
}
ETYPE_CODE_C3D8 = 4
#: C3D8 (2x2x2 points): element deletion rule when the material of its points fails
POINT_DELETION = {
    "first": "Element deleted at the failure of its first point",
    "all": "Failed points carry no stress; element deleted when all 8 have failed",
    "split": "Node splitting: a failed point splits its nearest node (crack along the element faces), no deletion",
}
#: node splitting: reserve of nodes (fraction of the nodes of the part) and contact between the lips (default)
SPLIT_DEFAULTS = {"reserve": 1.0, "contact": "hard", "mu": 0.0, "Gf": 0.0}

# Hourglass control of the C3D8R: Fortran code, label
HOURGLASS_TYPES = {
    "viscous": (1, "Viscous (Flanagan-Belytschko)"),
    "stiffness": (2, "Stiffness (Flanagan-Belytschko)"),
    "combined": (3, "Combined (stiffness + viscous)"),
    "enhanced": (4, "Enhanced (assumed strain)"),
    "none": (0, "None (no hourglass control)"),
}


@dataclass
class Block:
    """Element block: type, connectivity, material, part and per-block options (hourglass, distortion, axes,
    erosion, SPH data, phase-field, rigid body, remeshing reserve).
    """
    etype: str
    conn: np.ndarray       # (nel, nnpe), 0-based indices
    material: str
    part: str = ""
    hourglass: dict | None = None   # {"type", "qv", "qs"} specific to the block (otherwise: setting of the computation)
    distortion: float = 0.0         # distortion control: limit ratio (0 = off)
    axes: np.ndarray | None = None  # (nel, 3, 3) initial material axes per element: axes[:, :, k] = axis k+1
    skew_axes: bool = False         # non-orthonormal axes (conjugate stresses in the solver)
    erosion: dict | None = None     # geometric erosion: dt_ratio, jmin, jmax, smax (0 = off)
    sph: object | None = None       # SPH particles: sph.ParticleData (volumes, smoothing lengths)
    phase_field: dict | None = None  # phase-field damage (see phase_field_record)
    rigid: bool = False              # block of a rigid body (rigid part)
    remesh_reserve: bool = False     # reserve block of the local remeshing (tetrahedra created during the computation)
    rm_link: int = -1                # block of the part: index of its reserve block
    rm_nodes: tuple = (0, 0)         # reserve block: range [n0, n1[ of its nodes (0-based)
    integration: str = "reduced"     # hexahedra: "reduced" (C3D8R) or "full" (C3D8, 2x2x2 points, B-bar)
    point_deletion: str = "first"    # C3D8: element deleted at the first failed point ("first") or at the last ("all")
    #                                  or node splitting ("split")
    split_nodes: tuple = (0, 0)      # node splitting: range [n0, n1[ of the reserve nodes (0-based)
    partial_hourglass: bool = False  # C3D8 "all": viscous hourglass control of the partly failed elements
    thickness: float = 1.0           # 2D planar blocks: out-of-plane thickness (m)


PHASE_FIELD_DEFAULTS = {"model": "AT2", "Gc": 100.0, "l": 1e-3, "split": "amor", "k": 1e-6, "erode": 0.99,
                        "driving": "solver", "driving_sdv": 0, "degradation": "solver",
                        "ft": 3e6, "softening": "linear", "czm_driving": "rankine",
                        "fracture": "erosion", "cut_d": 0.95, "after_cut": "keep", "lip_contact": True,
                        "reserve": 0.03, "remesh_every": 10, "remesh_dtr": 0.3, "sc_gamma": 1.0,
                        "irreversibility": "history", "restore_dist": 2.0,
                        "ft_weibull": False, "weibull_m": 10.0, "weibull_veff": 1e-9, "weibull_mode": "random",
                        "weibull_seed": 0, "cut_criterion": "damage"}
#: crack insertion criterion (local remeshing): ridge of the field d (resolved phase-field) or nonlocal
#: maximum principal stress (mean over R = l) >= ft with cohesive lips (extrinsic law with linear softening,
#: energy Gf = Gc; phase-field not resolved: suits very brittle materials whose material length E0 Gf / ft^2
#: is smaller than the mesh)
PF_CUT_CRITERIA = {"damage": "Damage ridge (phase-field d ≥ cut threshold)",
                   "stress": "Nonlocal principal stress ≥ ft + cohesive lips (Gf), d not solved"}
#: PF-CZM: tensile strength ft distributed following a Weibull law (Weibull defect distribution):
#: ft = mean stress measured over the effective volume V_eff; element of volume V: mean ft (V_eff / V)^(1/m)
#: (size effect), random Weibull draw of modulus m around that mean, or the mean only (deterministic size
#: effect)
PF_WEIBULL_MODES = {"random": "Random draw per element (Weibull distribution, size effect)",
                    "size": "Mean strength of each element only (deterministic size effect)"}
#: irreversibility: history variable H = max psi+ (Miehe, one linear solve) or variational solve
#: (current energy, obstacle problem d_n <= d <= 1 solved by an active set)
PF_IRREVERSIBILITY = {"history": "History variable H = max ψ+ (Miehe)",
                      "variational": "Variational: current energy, bound constraints d_n ≤ d ≤ 1"}
#: fracture treatment: element erosion (d >= erode) or local remeshing along the ridge of d
#: (crossed elements re-cut into tetrahedra, nodes duplicated: discrete crack, without loss of matter)
PF_FRACTURE = {"erosion": "Element erosion (d ≥ erosion damage)",
               "remesh": "Local remeshing along the damage ridge + node splitting"}
#: after the crack insertion: d kept (discrete crack + damaged band) or stiffness restored around
#: the crack (transmitted stress kept, d = 0, the discontinuity takes over)
PF_AFTER_CUT = {"keep": "Keep the damage d (discrete crack + damaged band)",
                "restore": "Restore the stiffness near the crack (healed material, transmitted stress kept)"}
#: models: AT1, AT2 (Ambrosio-Tortorelli), CZM (Wu's phase-field cohesive zone model: strength ft,
#: energy Gc = Gf and softening law independent of l)
PF_MODELS = {"AT2": "AT2 (quadratic)", "AT1": "AT1 (linear, elastic threshold)",
             "CZM": "CZM (Wu phase-field cohesive zone: strength ft, softening law, l-independent)"}
#: energy decomposition (driving force and degradation)
PF_SPLITS = {"amor": "Volumetric / deviatoric (compression not degraded)",
             "spectral": "Spectral (positive principal strains, Miehe)",
             "starconvex": "Star-convex (Vicentini et al., parameter γ*)",
             "none": "None (total energy)"}
PF_SOFTENING = {"linear": "Linear", "exponential": "Exponential", "cornelissen": "Cornelissen (concrete)"}
PF_CZM_DRIVING = {"rankine": "Rankine: <σ1>²/(2E0) (Wu, recommended)",
                  "energy": "Positive elastic energy of the split"}
#: driving energy: "solver" (psi+ computed by the solver from the effective stress, K, G and the split) or
#: "sdv" (driving energy density computed by the VUMAT in the SDV driving_sdv, stress units of the VUMAT:
#: MPa = MJ/m^3 in mm-t-s); degradation: "solver" (g(d) and split of the solver) or "user" (user
#: subroutine vudegrade: degraded stress and hourglass factor).
PF_DRIVING = {"solver": "Solver: ψ+ from the effective stress, K, G and the split",
              "sdv": "VUMAT: driving energy density stored in an SDV"}
PF_DEGRADATION = {"solver": "Solver: g(d) = (1−d)²(1−k) + k on the split",
                  "user": "User subroutine vudegrade (VUMAT file or separate file)"}
PHASE_FIELD_SOLVER = {"tol": 1e-4, "maxit": 2000, "every": 1}


def rigid_material_check(spec: dict) -> None:
    """Rigid body: purely elastic material (isotropic, transversely isotropic or orthotropic), which sets the
    time step and the contact stiffness; no hardening, EOS or failure. Raises ValueError.
    """
    if not spec:
        return
    from . import materials as _ml
    s = _ml.normalize(spec)
    if s.get("family") == "user":
        raise ValueError("rigid body: a VUMAT material cannot be rigid (elastic material required)")
    if s["elasticity"]["model"] not in ("isotropic", "transverse_isotropic", "orthotropic"):
        raise ValueError("rigid body: isotropic, transversely isotropic or orthotropic elasticity required")
    bad = [c for c in ("hardening", "rate", "softening", "heating", "eos", "failure", "damage")
           if s[c]["model"] != "none"]
    if bad:
        raise ValueError("rigid body: purely elastic material required (remove: " + ", ".join(bad) + ")")


def weibull_strengths(pf: dict, volumes, seed_offset: int = 0) -> np.ndarray:
    """Tensile strengths (Pa) of elements of given volumes (m^3): mean stress ft over the effective volume
    V_eff, Weibull modulus m. Mean for a volume V (Weibull size effect, uniform stress: effective volume = V):
    ft (V_eff / V)^(1/m); "random" mode: Weibull draw of modulus m and of that mean,
    s = mean / Gamma(1 + 1/m) (-ln(1 - U))^(1/m), U uniform (seed weibull_seed).
    """
    import math
    p = {**PHASE_FIELD_DEFAULTS, **(pf or {})}
    m, veff, ft = float(p["weibull_m"]), float(p["weibull_veff"]), float(p["ft"])
    if not m > 0 or not veff > 0 or not ft > 0:
        raise ValueError("phase-field CZM Weibull: m, V_eff and the mean strength must be > 0")
    V = np.abs(np.asarray(volumes, dtype=float))
    if np.any(V <= 0):
        raise ValueError("phase-field CZM Weibull: element of zero volume")
    mean = ft * (veff / V) ** (1.0 / m)
    if p["weibull_mode"] == "size":
        return mean
    rng = np.random.default_rng([int(p["weibull_seed"]), int(seed_offset)])
    u = rng.random(V.size)
    return mean / math.gamma(1.0 + 1.0 / m) * (-np.log1p(-u)) ** (1.0 / m)


def phase_field_record(pf: dict, link: int = 0, nodes=(0, 0)) -> np.ndarray:
    """Phase-field record of a block, values checked: (model 1 = AT1 / 2 = AT2 / 3 = CZM, Gc, l, k, split 0 none /
    1 Amor / 2 spectral / 3 star-convex, erosion d, driving SDV, vudegrade, ft, softening 1 linear /
    2 exponential / 3 Cornelissen, Rankine, insertion criterion (0 ridge of d / 1 nonlocal stress + cohesive
    lips), remeshing 0/1, cut threshold, stiffness restored, lip contact, every N steps, minimum step of the
    created elements, reserve block (1-based; -1: this block is the reserve), reserve nodes n0, n1 (1-based),
    star-convex gamma, variational irreversibility, restore distance). Gc: toughness (J/m^2, fracture energy Gf
    of the CZM); l: internal length (m); k: residual stiffness; erode: element deleted when d >= erode (0: never).
    """
    p = {**PHASE_FIELD_DEFAULTS, **(pf or {})}
    if p["model"] not in PF_MODELS:
        raise ValueError("phase-field: model 'AT1', 'AT2' or 'CZM' expected")
    if p["split"] not in PF_SPLITS:
        raise ValueError("phase-field: energy split 'amor', 'spectral', 'starconvex' or 'none' expected")
    if p["irreversibility"] not in PF_IRREVERSIBILITY:
        raise ValueError("phase-field: irreversibility 'history' or 'variational' expected")
    if p["split"] == "starconvex" and not float(p["sc_gamma"]) >= -1.0:
        raise ValueError("phase-field star-convex split: γ* >= -1 expected")
    if not (float(p["Gc"]) > 0 and float(p["l"]) > 0):
        raise ValueError("phase-field: Gc and l must be > 0")
    if not 0.0 <= float(p["k"]) < 0.1:
        raise ValueError("phase-field: residual stiffness k expected in [0, 0.1[")
    if not (float(p["erode"]) == 0.0 or 0.5 <= float(p["erode"]) <= 1.0):
        raise ValueError("phase-field: erosion damage expected in [0.5, 1] (0 = no erosion)")
    if p["driving"] not in PF_DRIVING or p["degradation"] not in PF_DEGRADATION:
        raise ValueError("phase-field: driving energy 'solver' / 'sdv', degradation 'solver' / 'user' expected")
    sdv = int(p["driving_sdv"]) if p["driving"] == "sdv" else 0
    if p["driving"] == "sdv" and sdv < 1:
        raise ValueError("phase-field: number (>= 1) of the SDV holding the driving energy expected")
    czm = p["model"] == "CZM"
    if czm and not float(p["ft"]) > 0:
        raise ValueError("phase-field CZM: tensile strength ft must be > 0")
    if czm and p.get("ft_weibull"):
        if not float(p["weibull_m"]) >= 1.0:
            raise ValueError("phase-field CZM Weibull: modulus m >= 1 expected")
        if not float(p["weibull_veff"]) > 0:
            raise ValueError("phase-field CZM Weibull: effective volume V_eff > 0 expected (m³)")
        if p["weibull_mode"] not in PF_WEIBULL_MODES:
            raise ValueError("phase-field CZM Weibull: mode 'random' or 'size' expected")
    if p["softening"] not in PF_SOFTENING or p["czm_driving"] not in PF_CZM_DRIVING:
        raise ValueError("phase-field CZM: softening 'linear' / 'exponential' / 'cornelissen', driving "
                         "'rankine' / 'energy' expected")
    if p["fracture"] not in PF_FRACTURE or p["after_cut"] not in PF_AFTER_CUT:
        raise ValueError("phase-field: fracture 'erosion' / 'remesh', after the cut 'keep' / 'restore' expected")
    rm = p["fracture"] == "remesh"
    if p.get("cut_criterion", "damage") not in PF_CUT_CRITERIA:
        raise ValueError("phase-field remeshing: cut criterion 'damage' or 'stress' expected")
    scut = rm and p.get("cut_criterion", "damage") == "stress"
    if scut and not czm:
        raise ValueError("phase-field remeshing: the stress criterion with cohesive lips requires the CZM model "
                         "(tensile strength ft, fracture energy Gc = Gf)")
    if rm:
        if not 0.0 < float(p["cut_d"]) <= 1.0:
            raise ValueError("phase-field remeshing: cut threshold expected in ]0, 1]")
        if not 0.0 < float(p["reserve"]) <= 1.0:
            raise ValueError("phase-field remeshing: reserve (fraction of the elements that may be cut) expected in ]0, 1]")
        if int(p["remesh_every"]) < 1:
            raise ValueError("phase-field remeshing: check interval (steps) must be >= 1")
        if not 0.0 <= float(p["remesh_dtr"]) <= 1.0:
            raise ValueError("phase-field remeshing: minimum step ratio of the new elements expected in [0, 1]")
        if not 0.5 <= float(p["restore_dist"]) <= 20.0:
            raise ValueError("phase-field remeshing: restore distance (× l) expected in [0.5, 20]")
        if p["degradation"] == "user" and p["after_cut"] == "restore" and not scut:
            raise ValueError("phase-field remeshing: 'restore' not available with the user degradation (vudegrade)")
    rmrec = ([1.0, float(p["cut_d"]), 1.0 if p["after_cut"] == "restore" and not scut else 0.0, 1.0 if p["lip_contact"] else 0.0,
              float(int(p["remesh_every"])), float(p["remesh_dtr"]), float(link), float(nodes[0]), float(nodes[1])]
             if rm else [0.0] * 9) + [float(p["sc_gamma"]) if p["split"] == "starconvex" else 0.0,
                1.0 if p["irreversibility"] == "variational" else 0.0,
                float(p["restore_dist"]) if rm else 0.0]
    return np.array([{"AT1": 1.0, "AT2": 2.0, "CZM": 3.0}[p["model"]], float(p["Gc"]), float(p["l"]), float(p["k"]),
                     {"none": 0.0, "amor": 1.0, "spectral": 2.0, "starconvex": 3.0}[p["split"]], float(p["erode"]), float(sdv),
                     1.0 if p["degradation"] == "user" else 0.0, float(p["ft"]) if czm else 0.0,
                     float(list(PF_SOFTENING).index(p["softening"]) + 1),
                     1.0 if p["czm_driving"] == "rankine" else 0.0, 1.0 if scut else 0.0] + rmrec, dtype=np.float64)


EROSION_KEYS = ("dt_ratio", "jmin", "jmax", "smax")
EROSION_SHAPE = "jcorner"           # minimum normalised corner Jacobian (hexahedra), relative to the initial shape


def erosion_record(ero: dict | None) -> np.ndarray:
    """(dt_ratio, jmin, jmax, smax) of a block, 0 = criterion off; values checked."""
    e = {k: float((ero or {}).get(k, 0.0) or 0.0) for k in EROSION_KEYS}
    if not 0.0 <= e["dt_ratio"] < 1.0:
        raise ValueError("erosion: critical time step ratio expected in [0, 1[")
    if e["jmin"] < 0 or e["jmin"] >= 1.0:
        raise ValueError("erosion: minimum V/V0 expected in [0, 1[")
    if e["jmax"] and e["jmax"] <= 1.0:
        raise ValueError("erosion: maximum V/V0 expected > 1 (0 = off)")
    if e["smax"] < 0:
        raise ValueError("erosion: negative maximum stress")
    jc = float((ero or {}).get(EROSION_SHAPE, 0.0) or 0.0)
    if not 0.0 <= jc < 1.0:
        raise ValueError("erosion: minimum corner Jacobian expected in [0, 1[")
    return np.array([e[k] for k in EROSION_KEYS], dtype=np.float64)


def erosion_shape(ero: dict | None) -> float:
    """Minimum corner-Jacobian erosion criterion of a block (0 = off)."""
    return float((ero or {}).get(EROSION_SHAPE, 0.0) or 0.0)


# --------------------------------------------------------------------------
# Signed volumes (check of the element orientation)
# --------------------------------------------------------------------------
def exact_volumes(nodes: np.ndarray, etype: str, conn: np.ndarray) -> np.ndarray:
    """Volume of each element: exact for the tetrahedron and for the trilinear hexahedron (2 x 2 x 2 Gauss
    integration of the Jacobian, polynomial of degree <= 2 per direction).
    """
    if etype != "C3D8R":
        return element_volumes(nodes, etype, conn)
    from . import meshkern
    return meshkern.hex_volumes_exact(nodes, conn)


def body_volumes(nodes: np.ndarray, etype: str, conn: np.ndarray, dim: str = "3D", thickness: float = 1.0):
    """Volume of the body represented by each element: 3D: element volume; planar 2D: area x thickness;
    axisymmetric: 2 pi r_c A (Pappus, r_c: centroid radius; exact for the triangle)."""
    v = exact_volumes(nodes, etype, conn)
    if not is_2d(etype):
        return v
    if dim == "AXI" or etype.startswith("CAX"):
        P = nodes[conn][:, :, :2]
        if conn.shape[1] == 3:
            rc = P[:, :, 0].mean(axis=1)
        else:                                  # centroid of the quadrilateral (two triangles)
            def _a(u, w):
                """Signed area of the triangle of edge vectors u, w."""
                return 0.5 * (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
            a1 = _a(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            a2 = _a(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0])
            r1 = (P[:, 0, 0] + P[:, 1, 0] + P[:, 2, 0]) / 3.0
            r2 = (P[:, 0, 0] + P[:, 2, 0] + P[:, 3, 0]) / 3.0
            rc = np.where(np.abs(a1 + a2) > 0, (a1 * r1 + a2 * r2) / np.where(a1 + a2 == 0, 1.0, a1 + a2),
                          P[:, :, 0].mean(axis=1))
        return 2.0 * np.pi * rc * v
    return v * float(thickness)


def element_volumes(nodes: np.ndarray, etype: str, conn: np.ndarray) -> np.ndarray:
    """Signed volume of each element (exact for the tetrahedron, one-point approximation for the hexahedron,
    enough to detect an inverted orientation).
    """
    from . import meshkern
    if etype == "SPH":
        return np.full(conn.shape[0], np.nan)
    if is_2d(etype):                                      # signed area (counter-clockwise > 0)
        p = nodes[conn][:, :, :2]
        x, y = p[:, :, 0], p[:, :, 1]
        return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
    if etype == "C3D4":
        return meshkern.tet_volumes(nodes, conn)
    if etype == "C3D8R":
        return meshkern.hex_volumes_1pt(nodes, conn)
    raise ValueError(etype)


def fix_orientation(nodes: np.ndarray, etype: str, conn: np.ndarray) -> tuple[np.ndarray, int]:
    """Flip the elements of negative volume. Returns (corrected conn, number flipped); no element flipped: the
    original array (no copy, large meshes), otherwise a corrected copy.
    """
    neg = element_volumes(nodes, etype, conn) < 0
    if not neg.any():
        return conn, 0
    conn = conn.copy()
    if is_2d(etype):
        conn[neg] = conn[neg][:, ::-1]
    elif etype == "C3D4":
        conn[neg] = conn[neg][:, [0, 2, 1, 3]]
    else:
        conn[neg] = conn[neg][:, [4, 5, 6, 7, 0, 1, 2, 3]]
    return conn, int(neg.sum())


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class Model:
    """Explicit finite element model.

    Example ::

        m = Model(nodes)
        m.add_material("steel", JohnsonCook(...))
        m.add_block("C3D8R", conn, "steel")
        m.set_initial_velocity([0, 0, -200.0])
        m.fix_velocity(m.nodes_where(lambda x, y, z: z < 1e-9), "z")
        res = m.run("computation", Control(t_end=50e-6))
    """

    def __init__(self, nodes, dim: str = "3D"):
        """Model on the nodes (N, 3) (2D models: (N, 2) accepted, z = 0); materials, blocks, conditions and
        interactions are added afterwards. dim: "3D", "2D" (planar) or "AXI" (axisymmetric, x = radius >= 0,
        y = axis of revolution; forces, masses and energies of the full ring)."""
        if dim not in MODEL_DIMS:
            raise ValueError(f"unknown model dimension: {dim} (available: {list(MODEL_DIMS)})")
        self.dim = dim
        nodes = np.asarray(nodes, dtype=np.float64)
        if dim != "3D" and nodes.ndim == 2 and nodes.shape[1] == 2:
            nodes = np.column_stack([nodes, np.zeros(nodes.shape[0])])
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("nodes must be an (N, 3) array")
        if dim != "3D":
            self.nodes[:, 2] = 0.0
        self.materials: dict[str, object] = {}
        self.blocks: list[Block] = []
        self.v0 = np.zeros_like(self.nodes)
        self.T0n = np.full(self.nodes.shape[0], np.nan)     # initial nodal temperature (NaN = from the material)
        self._bc: list[tuple] = []  # (nodes, dof, value, amplitude name)
        self.ties: list[tuple] = []          # (slaves, master nodes (n,3), w (n,3))
        self.cohesives: list[tuple] = []     # (parameters (14,), slaves, master nodes (n,3), w (n,3), areas (n,))
        self.contacts: list[dict] = []
        self.phase_field_solver = dict(PHASE_FIELD_SOLVER)   # tolerance, max iterations, every N steps
        self.pcontacts: list[dict] = []
        self.set_histories: list[dict] = []   # sets with their own output frequency (sethist.bin); pcontacts: contacts between SPH particles
        self.amplitudes: dict[str, tuple] = {}
        self.pressures: list[tuple] = []
        self.forces: list[tuple] = []
        self.couplings: list[tuple] = []     # (nodes, blocked translations (3,), blocked rotations (3,))

    @property
    def nnode(self) -> int:
        """Number of nodes."""
        return self.nodes.shape[0]

    # --- definition ---------------------------------------------------------
    def add_material(self, name: str, mat: dict) -> None:
        """mat: modular law dictionary (see materials.py), e.g. JohnsonCook(...)."""
        self.materials[name] = mat

    def add_block(self, etype: str, conn, material: str, check_orientation: bool = True, part: str = "",
                  hourglass: dict | None = None, distortion: float = 0.0, axes=None, skew_axes: bool = False,
                  erosion: dict | None = None, sph=None, phase_field: dict | None = None,
                  rigid: bool = False, integration: str = "reduced", point_deletion: str = "first",
                  partial_hourglass: bool = False, thickness: float = 1.0) -> None:
        """Add an element block (connectivity 0-based, checked and reoriented if check_orientation).

        distortion: distortion control (limit ratio r in ]0, 1[, 0.1 advised; 0 = off): compression penalty when
        V/V0 < r and additional hourglass stiffness when a normalised corner Jacobian goes below r (C3D8R).
        axes: (nel, 3, 3) initial material frame of each element (columns = axes 1, 2, 3 in global coordinates,
        orthonormal) for orthotropic materials; replaces the axes of the material.
        skew_axes: non-orthogonal unit axes accepted (non-orthonormal frame: strains projected on the axes, conjugate
        stresses; slightly more expensive computation).
        erosion: geometric erosion independent of the law, {"dt_ratio": r, "jmin": a, "jmax": b, "smax": s}
        (0 = criterion off): element deleted when its critical time step < r x its initial step, when V/V0 < a or
        > b, or when the Mises stress or |p| > s (Pa).
        sph: ParticleData for SPH blocks; phase_field: phase-field damage settings; rigid: rigid-body block.
        integration: hexahedra (etype "C3D8R") only, "reduced" (1 point + hourglass control) or "full" (C3D8:
        2 x 2 x 2 points, selective B-bar volumetric integration, no hourglass mode, hourglass settings ignored;
        the outputs are the volume averages of the points).
        point_deletion: fully integrated hexahedra only, "split": node splitting instead of deletion (the node nearest
            to a failed point is duplicated, see split_options), "first" (element deleted as soon as the material of one
        of its 8 points has failed) or "all" (a failed point no longer carries stress, its state is frozen, and the
        element is deleted when its 8 points have failed).
        partial_hourglass: with point_deletion "all", viscous hourglass control (Flanagan-Belytschko, coefficient of
        the block hourglass setting times the failed fraction of the points) of the partly failed elements, whose
        failed points no longer restrain the hourglass modes.
        2D element types (CPE*, CPS*, CAX*): 2D models only (CAX* in an "AXI" model, CPE* / CPS* in a "2D" one);
        thickness: out-of-plane thickness of the planar blocks (m); CPE4 / CPS4 / CAX4: point_deletion as the C3D8.
        """
        if etype in ELEMENT_2D:
            if self.dim == "3D":
                raise ValueError(f"{etype}: 2D element in a 3D model (Model(nodes, dim='2D' or 'AXI'))")
            if (ELEMENT_2D[etype] == 3) != (self.dim == "AXI"):
                raise ValueError(f"{etype}: axisymmetric elements (CAX*) only, and all, in an axisymmetric model")
            if ELEMENT_2D[etype] != 3 and not thickness > 0:
                raise ValueError(f"{etype}: thickness must be > 0")
            if etype == "SPH" or sph is not None:
                raise ValueError("SPH particles are not available in 2D models")
        elif self.dim != "3D":
            raise ValueError(f"{etype}: 3D element in a 2D model (use CPE*, CPS* or CAX* elements)")
        if point_deletion not in POINT_DELETION:
            raise ValueError(f"unknown point deletion rule: {point_deletion} (available: {list(POINT_DELETION)})")
        if point_deletion == "split":
            full2d = etype in ELEMENT_2D and etype[-1] == "4"
            if not (full2d or (etype == "C3D8R" and integration == "full")):
                raise ValueError("node splitting: fully integrated hexahedra (C3D8) or quadrilaterals (CPE4, CPS4, "
                                 "CAX4) only")
            if phase_field:
                raise ValueError("node splitting: not with the phase-field damage (use its local remeshing)")
        if integration not in HEX_INTEGRATIONS:
            raise ValueError(f"unknown hexahedron integration: {integration} (available: {list(HEX_INTEGRATIONS)})")
        if distortion and not 0.0 < distortion < 1.0:
            raise ValueError("distortion control: ratio expected in ]0, 1[")
        erosion_record(erosion)
        if phase_field:
            if etype == "SPH":
                raise ValueError("phase-field damage: not available for SPH particles")
            phase_field_record(phase_field)
        if etype not in ELEMENT_TYPES:
            raise ValueError(f"unknown element type: {etype} (available: {list(ELEMENT_TYPES)})")
        conn = np.ascontiguousarray(conn, dtype=np.int64)
        nnpe = ELEMENT_TYPES[etype][1]
        if conn.ndim != 2 or conn.shape[1] != nnpe:
            raise ValueError(f"{etype}: connectivity (nel, {nnpe}) expected")
        if conn.min() < 0 or conn.max() >= self.nnode:
            raise ValueError("connectivity out of bounds")
        if rigid:
            if etype == "SPH":
                raise ValueError("rigid body: not available for SPH particles")
            spec = self.materials.get(material, {})
            rigid_material_check(spec)
        if etype == "SPH":                      # particles: volumes and smoothing lengths required
            from .sph import ParticleData
            if not isinstance(sph, ParticleData) or sph.volume.shape != (conn.shape[0],) \
                    or sph.h.shape != (conn.shape[0],):
                raise ValueError("SPH block: particle volumes and smoothing lengths (ParticleData) required")
            if np.unique(conn).size != conn.shape[0]:
                raise ValueError("SPH block: one node per particle expected")
            check_orientation = False
            axes = None
        if check_orientation:
            conn, nflip = fix_orientation(self.nodes, etype, conn)
            if nflip:
                print(f"[cobra] {nflip} {etype} element(s) reoriented")
        if axes is not None:
            axes = np.asarray(axes, dtype=np.float64)
            if axes.shape != (conn.shape[0], 3, 3):
                raise ValueError("material axes: (nel, 3, 3) array expected")
            if skew_axes:
                if not np.allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-6) or np.linalg.det(axes).min() < 0.05:
                    raise ValueError("non-orthonormal material axes: unit axes and a non-degenerate right-handed frame expected")
            elif not np.allclose(np.einsum("eki,ekj->eij", axes, axes), np.eye(3), atol=1e-6):
                raise ValueError("material axes: orthonormal frames expected")
        self.blocks.append(Block(etype, conn, material, part, hourglass, float(distortion or 0.0), axes,
                                 bool(skew_axes and axes is not None), dict(erosion) if erosion else None,
                                 sph if etype == "SPH" else None, dict(phase_field) if phase_field else None,
                                 bool(rigid)))
        if etype == "C3D8R":
            self.blocks[-1].integration = integration
            if integration == "full":
                self.blocks[-1].point_deletion = point_deletion
                self.blocks[-1].partial_hourglass = bool(partial_hourglass) and point_deletion == "all"
        if etype in ELEMENT_2D:
            self.blocks[-1].thickness = float(thickness) if ELEMENT_2D[etype] != 3 else 1.0
            if etype[-1] == "4":                 # fully integrated quadrilateral: point deletion rule
                self.blocks[-1].point_deletion = point_deletion

    def nodes_where(self, predicate) -> np.ndarray:
        """Indices of the nodes satisfying predicate(x, y, z) (vectorised numpy operations)."""
        x, y, z = self.nodes.T
        return np.nonzero(predicate(x, y, z))[0]

    def set_initial_velocity(self, velocity, nodes=None) -> None:
        """Initial velocity (m/s) of the given nodes (all nodes by default)."""
        idx = slice(None) if nodes is None else np.asarray(nodes)
        self.v0[idx] = np.asarray(velocity, dtype=np.float64)

    def set_initial_temperature(self, T: float, nodes=None) -> None:
        """Initial temperature (K) of the given nodes; the temperature of an element is the mean of its defined
        nodes (otherwise the T0 of its material).
        """
        idx = slice(None) if nodes is None else np.asarray(nodes)
        self.T0n[idx] = float(T)

    def add_tie(self, slave_nodes, master_tris, tol: float) -> int:
        """Tie constraint: slave nodes projected onto master triangles (within tol). Returns the number of slave
        nodes not tied (too far from the master surface).
        """
        from .interactions import tie_data
        slave, mn, w, nfree = tie_data(self.nodes, np.asarray(slave_nodes), np.asarray(master_tris), tol)
        if slave.size:
            self.ties.append((slave, mn, w))
        return nfree

    def _coh_elements(self, slave, mn, sblocks, mblocks):
        """(4, ns) references of the elements on both sides of each spring (1-based block, 1-based element of the
        block; 0: none): slave side, an element of the slave blocks holding the slave node (the one with most nodes
        on the interface, i.e. a face on it); master side, an element of the master blocks holding all the nodes of
        the master triangle."""
        ns = slave.size
        eref = np.zeros((ns, 4), dtype=np.int32)
        onif = np.zeros(self.nodes.shape[0], bool); onif[slave] = True; onif[mn.ravel()] = True
        best = np.full(ns, -1)
        pos = np.full(self.nodes.shape[0], -1); pos[slave] = np.arange(ns)
        for ib in sblocks:
            conn = self.blocks[ib].conn
            score = onif[conn].sum(axis=1)
            for k in range(conn.shape[1]):
                j = pos[conn[:, k]]
                ok = j >= 0
                jj, ee, sc = j[ok], np.nonzero(ok)[0], score[ok]
                order = np.argsort(sc, kind="stable")
                jj, ee, sc = jj[order], ee[order], sc[order]   # last write = highest score
                upd = sc > best[jj]
                eref[jj[upd], 0] = ib + 1; eref[jj[upd], 1] = ee[upd] + 1; best[jj[upd]] = sc[upd]
        key = {}
        for j in range(ns):
            key.setdefault(tuple(sorted(set(mn[j].tolist()))), []).append(j)
        for ib in mblocks:
            conn = self.blocks[ib].conn
            has = onif[conn]
            cand = np.nonzero(has.sum(axis=1) >= 2)[0]
            for e in cand:
                cs = set(conn[e].tolist())
                for kk in list(key):
                    if set(kk) <= cs:
                        for j in key.pop(kk):
                            eref[j, 2] = ib + 1; eref[j, 3] = e + 1
                if not key:
                    break
        return eref

    def add_cohesive(self, slave_nodes, master_tris, tol: float, params: dict, slave_faces=None,
                     slave_conns=None, slave_blocks=None, master_blocks=None) -> tuple[int, int]:
        """Cohesive interface (delamination): slave nodes projected onto master triangles (within tol),
        traction-separation law (see COHESIVE_DEFAULTS, SI units). slave_faces (nf, 4): slave faces used to compute
        the tributary areas. slave_conns: connectivities of the slave elements, to orient the normal of each master
        triangle towards the slave side (opening = tension). Returns (tied nodes, untied nodes); self.coh_flipped:
        reoriented triangles. slave_blocks / master_blocks: indices (in self.blocks) of the blocks of each side, for
        the option "stiffness from the adjacent elements" (k_elements).
        """
        from .interactions import tie_data
        from .loads import face_normals
        slave, mn, w, nfree = tie_data(self.nodes, np.asarray(slave_nodes), np.asarray(master_tris), tol)
        self.coh_flipped = 0
        if slave.size == 0:
            return 0, nfree
        if slave_conns:
            # opening direction: the normal of the master triangle must point towards the slave material
            # (centre of the slave elements around the node). A master face of opposite orientation
            # (left-handed element numbering, inward normal) would take tension for (undamaged) compression
            # and compression for tension (failure at tn0).
            acc = np.zeros((self.nodes.shape[0], 3)); cnt = np.zeros(self.nodes.shape[0])
            for c in slave_conns:
                c = np.asarray(c)
                cen = self.nodes[c].mean(axis=1)
                for k in range(c.shape[1]):
                    np.add.at(acc, c[:, k], cen); np.add.at(cnt, c[:, k], 1.0)
            inside = acc[slave] / np.maximum(cnt[slave], 1.0)[:, None] - self.nodes[slave]
            x1, x2, x3 = (self.nodes[mn[:, i]] for i in range(3))
            seg = mn[:, 2] == mn[:, 1]                     # 2D segments (a, b, b): normal (b - a) x e_z
            nrm = np.cross(x2 - x1, x3 - x1)
            d = x2 - x1
            nrm[seg] = np.column_stack([d[seg, 1], -d[seg, 0], np.zeros(int(seg.sum()))])
            flip = (np.einsum("ij,ij->i", nrm, inside) < 0) & (cnt[slave] > 0)
            if flip.any():
                mn = mn.copy(); w = w.copy()
                f3, f2 = flip & ~seg, flip & seg
                mn[f3, 1], mn[f3, 2] = mn[f3, 2].copy(), mn[f3, 1].copy()
                w[f3, 1], w[f3, 2] = w[f3, 2].copy(), w[f3, 1].copy()
                mn[f2, 0], mn[f2, 1] = mn[f2, 1].copy(), mn[f2, 0].copy()       # segment reversed
                mn[f2, 2] = mn[f2, 1]
                w[f2, 0], w[f2, 1] = w[f2, 1].copy(), w[f2, 0].copy()
            self.coh_flipped = int(flip.sum())
        p = {**COHESIVE_DEFAULTS, **params}
        area = np.zeros(self.nodes.shape[0])
        if slave_faces is not None and len(slave_faces):
            sf = np.asarray(slave_faces)
            tied = np.zeros(self.nodes.shape[0], bool); tied[slave] = True
            ok = np.where(sf >= 0, tied[np.maximum(sf, 0)], True).all(axis=1)   # faces of the interface
            sf = sf[ok]
            _, a = face_normals(self.nodes, sf)
            if sf.shape[0] and sf[:, 2].max() < 0:      # 2D edges: length x thickness, or 2 pi r ds (axisymmetric)
                wa, wb = self._edge_shares(sf)[0]
                np.add.at(area, sf[:, 0], a * wa)
                np.add.at(area, sf[:, 1], a * wb)
            else:
                nv = (sf >= 0).sum(axis=1)
                for k in range(4):
                    m_ = sf[:, k] >= 0
                    np.add.at(area, sf[m_, k], a[m_] / nv[m_])
        A = area[slave]
        if np.any(A <= 0):
            raise ValueError("cohesive interface: zero tributary area for some slave nodes")
        crit = {"none": 0, "maxs": 1, "quads": 2}[p["criterion"]]
        evol = {"bk": 1, "independent": 2, "displacement": 3}[p["evolution"]]
        for k in ("kn", "ks", "kt"):
            if p[k] <= 0:
                raise ValueError("cohesive interface: zero or negative stiffnesses")
        if float(p.get("mu_p", 0.0)) < 0:
            raise ValueError("cohesive interface: negative pressure sensitivity mu_p")
        if crit and min(p["tn0"], p["ts0"], p["tt0"]) <= 0:
            raise ValueError("cohesive interface: zero or negative initiation stresses")
        if crit and evol < 3 and (p["gn"] <= 0 or (evol == 1 and min(p["gs"], p["gt"]) <= 0)):
            raise ValueError("cohesive interface: zero or negative fracture energies")
        if crit and evol == 3 and p["dfail"] <= 0:
            raise ValueError("cohesive interface: zero displacement at failure")
        par = np.array([p["kn"], p["ks"], p["kt"], p["tn0"], p["ts0"], p["tt0"], p["gn"], p["gs"], p["gt"],
                        p["eta"], p["dfail"], crit, evol, 1.0 if p.get("compression", "cohesive") == "hard" else 0.0,
                        float(p.get("mu_p", 0.0)), 1.0 if p.get("mu_p_energy") else 0.0],
                       dtype=np.float64)
        kel = bool(p.get("k_elements")); rdep = bool(p.get("rate_dep"))
        ksdv = [int(x) for x in (list(p.get("k_sdv") or []) + [0, 0, 0])[:3]]
        eref = None
        if kel:
            if float(p.get("k_thickness", 0.0)) <= 0:
                raise ValueError("cohesive interface: stiffness from the elements needs a thickness of the interface > 0")
            if any(k < 0 for k in ksdv):
                raise ValueError("cohesive interface: negative SDV index")
            vumat = [self.blocks[i].material for i in (slave_blocks or []) + (master_blocks or [])
                     if self.materials.get(self.blocks[i].material, {}).get("family") == "user"]
            if vumat and (ksdv[0] < 1 or ksdv[1] < 1):
                raise ValueError(f"cohesive interface: stiffness from the elements with a VUMAT material "
                                 f"({vumat[0]}): give the SDVs holding En and Gs (and Gt)")
            eref = self._coh_elements(slave, mn, slave_blocks or [], master_blocks or [])
        if rdep:
            if float(p.get("rate_ref", 0.0)) <= 0:
                raise ValueError("cohesive interface: reference rate of separation > 0 expected")
            if min(float(p.get("rate_tau", 0.0)), float(p.get("rate_cap", 0.0))) < 0:
                raise ValueError("cohesive interface: negative filter time or rate cap")
        adv = np.array([1.0 if kel else 0.0, float(p.get("k_thickness", 0.0)), *ksdv,
                        1.0 if rdep else 0.0, float(p.get("rate_ct", 0.0)), float(p.get("rate_cg", 0.0)),
                        float(p.get("rate_ref", 1e-3)), float(p.get("rate_cap", 0.0)), float(p.get("rate_tau", 0.0)),
                        0.0], dtype=np.float64)
        self.cohesives.append((par, slave, mn, w, A, adv, eref))
        return int(slave.size), nfree

    def add_contact(self, master_part: str, slave_part: str, mu: float = 0.0, normal: str = "hard",
                    kfac: float = 0.1, xi: float = 0.1, ktfac: float = 0.5, adjust: bool = True,
                    coh: int = 0) -> None:
        """Volumetric contact between two parts (names given to add_block).

        A node of the (current) surface of slave_part is in contact as soon as it enters an active element of
        master_part; the surfaces are rebuilt by the solver after erosion.
        normal: "hard" (kinematic, no penetration) or "penalty" (stiffness kfac.m/dt^2, 0.05 - 0.2: beyond,
        instability and energy creation; damping xi); mu: Coulomb friction, tangential by penalty (stiffness
        ktfac.m/dt^2); adjust: move the initially penetrating slave nodes without strain.
        master_part == slave_part: SELF-CONTACT of the part (initial adjustment disabled).
        coh: number (1, 2...) of the cohesive interface this contact takes over from after failure (only the nodes
        of the interface whose springs are broken are then treated).
        """
        if normal not in ("hard", "penalty"):
            raise ValueError("normal: 'hard' or 'penalty'")
        for p in (master_part, slave_part):
            if not any(b.part == p for b in self.blocks):
                raise ValueError(f"unknown part: {p}")
        self._add_particle_contact(master_part, slave_part, mu, xi)
        if self.is_sph(master_part):            # SPH particles: slave side only (no surface)
            return
        self.contacts.append({"master": master_part, "slave": slave_part, "mu": float(mu), "kfac": float(kfac),
                              "xi": float(xi), "ktfac": float(ktfac), "kinematic": normal == "hard",
                              "adjust": bool(adjust) and master_part != slave_part,
                              "self": master_part == slave_part, "coh": int(coh)})

    def _add_particle_contact(self, a: str, b: str, mu: float, xi: float) -> None:
        """Particle-particle contact between the SPH blocks of two parts (SPH parts, particles coming from erosion):
        without a master surface, these bodies would not see each other otherwise. A single entry per pair of
        parts; self-contact: between different SPH blocks of the part.
        """
        ba = [i for i, bl in enumerate(self.blocks) if bl.part == a and bl.etype == "SPH"]
        bb = [i for i, bl in enumerate(self.blocks) if bl.part == b and bl.etype == "SPH"]
        if not ba or not bb or (a == b and len(ba) < 2):
            return
        key = frozenset((a, b))
        if any(frozenset((c["a"], c["b"])) == key for c in self.pcontacts):
            return
        self.pcontacts.append({"a": a, "b": b, "ba": ba, "bb": bb, "kfac": 0.5, "xi": float(xi),
                               "mu": float(mu), "self": a == b})

    def add_set_history(self, name: str, kind: str, ids, dt: float, outputs=None) -> None:
        """History output specific to a set (every dt seconds, independently of the frames): nodes (kind "node") or
        elements (global 0-based indices, order of the blocks). The solver also writes the elements around the nodes
        and the nodes of the elements (element fields brought to the nodes, logarithmic strains).
        outputs: output fields of the set (keys of OUTPUT_FIELDS / OUTPUT_GROUPS); None: those of the job.
        """
        if outputs is not None:
            output_mask(outputs)                  # unknown keys: ValueError
            outputs = list(outputs)
        dt = float(dt)
        if not dt > 0:
            raise ValueError(f"set '{name}': history output interval must be > 0")
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        if ids.size == 0:
            raise ValueError(f"set '{name}': empty set")
        from .sets import elements_of_nodes
        if kind == "node":
            elems = elements_of_nodes([(b.etype, b.conn) for b in self.blocks], ids, self.nnode, "any")
            nodes = ids
        else:
            elems = ids
            nodes = np.zeros(0, np.int64)
        off = np.concatenate([[0], np.cumsum([b.conn.shape[0] for b in self.blocks])])
        if elems.size and elems.max() >= off[-1]:
            raise ValueError(f"set '{name}': element out of range")
        en = [self.blocks[b].conn[elems[(elems >= off[b]) & (elems < off[b + 1])] - off[b]].ravel()
              for b in range(len(self.blocks))]
        nodes = np.unique(np.concatenate([nodes] + en))
        self.set_histories.append({"name": name, "kind": kind, "ids": ids, "dt": dt,
                                   "nodes": nodes, "elems": np.sort(elems), "outputs": outputs})

    def is_sph(self, part: str) -> bool:
        """Is the part made only of SPH particles?"""
        bl = [b for b in self.blocks if b.part == part]
        return bool(bl) and all(b.etype == "SPH" for b in bl)

    # --- loads -----------------------------------------------------------
    def add_amplitude(self, name: str, t, a) -> None:
        """Tabulated amplitude (linear interpolation, constant value outside the interval)."""
        t = np.asarray(t, dtype=np.float64).ravel(); a = np.asarray(a, dtype=np.float64).ravel()
        if t.size == 0 or t.size != a.size:
            raise ValueError(f"amplitude '{name}': t and a columns empty or of different sizes")
        if np.any(np.diff(t) < 0):
            raise ValueError(f"amplitude '{name}': times must be increasing")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(a))):
            raise ValueError(f"amplitude '{name}': non-finite values")
        self.amplitudes[name] = (t, a)

    def _amp_id(self, amplitude):
        """1-based index of an amplitude (0: none); ValueError if unknown."""
        if not amplitude:
            return 0
        if amplitude not in self.amplitudes:
            raise ValueError(f"unknown amplitude: {amplitude}")
        return list(self.amplitudes).index(amplitude) + 1

    def add_pressure(self, faces, owners, p: float, amplitude: str = "", direction=None, factors=None) -> None:
        """Pressure p (Pa, > 0 in compression) on faces (nf, 4) oriented outwards of their element (-1 in the 4th
        column: triangle); owners (nf, 2) = owning (block, element).
        direction (3,): surface traction p (Pa) along this vector (fixed direction) instead of the normal.
        factors (nf,): spatial amplitude (factor multiplying p on each face), 1 by default.
        """
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 4)
        owners = np.asarray(owners, dtype=np.int64).reshape(-1, 2)
        if faces.shape[0] == 0:
            raise ValueError("pressure: no face")
        self._amp_id(amplitude)
        if direction is not None:
            d = np.asarray(direction, dtype=np.float64).reshape(3)
            nd = float(np.linalg.norm(d))
            if not nd > 0 or not np.isfinite(nd):
                raise ValueError("surface traction: zero direction")
            direction = d / nd
        if factors is not None:
            factors = np.asarray(factors, dtype=np.float64).ravel()
            if factors.size != faces.shape[0] or not np.all(np.isfinite(factors)):
                raise ValueError("pressure: spatial amplitude: one finite factor per face expected")
        if self.dim == "2D" and faces[:, 2].max() < 0:      # planar 2D edges: thickness of the owning block
            th = np.array([float(self.blocks[int(b)].thickness) for b in owners[:, 0]])
            factors = th if factors is None else factors * th
        self.pressures.append((faces, owners, float(p), amplitude, direction, factors))

    def node_thickness(self) -> np.ndarray:
        """Out-of-plane thickness at each node (planar 2D models: thickness of the blocks containing the node,
        the largest one; 1 elsewhere)."""
        t = np.ones(self.nnode)
        if self.dim == "2D":
            t[:] = 0.0
            for b in self.blocks:
                np.maximum.at(t, b.conn.ravel(), float(b.thickness))
            t[t <= 0] = 1.0
        return t

    def _edge_shares(self, edges):
        """Shares (w_a, w_b) of the measure of 2D edges (a, b) given to their two nodes: planar: thickness / 2;
        axisymmetric: 2 pi (2 r_a + r_b) / 6 and 2 pi (r_a + 2 r_b) / 6 (consistent integration over the ring)."""
        a, b = np.asarray(edges)[:, 0], np.asarray(edges)[:, 1]
        if self.dim == "AXI":
            ra, rb = self.nodes[a, 0], self.nodes[b, 0]
            return [(2 * np.pi * (2 * ra + rb) / 6.0, 2 * np.pi * (ra + 2 * rb) / 6.0)]
        th = self.node_thickness()
        t = 0.5 * (th[a] + th[b])
        return [(0.5 * t, 0.5 * t)]

    def add_force(self, nodes, force, amplitude: str = "") -> None:
        """Concentrated force (N) applied to EACH of the given nodes, multiplied by the amplitude."""
        nodes = np.unique(np.asarray(nodes, dtype=np.int64).ravel())
        if nodes.size == 0:
            raise ValueError("force: no node")
        self._amp_id(amplitude)
        self.forces.append((nodes, np.asarray(force, dtype=np.float64).reshape(3), amplitude, 0))

    def add_nodal_vectors(self, nodes, forces, amplitude: str = "") -> None:
        """Different forces (N) per node: forces (n, 3) for nodes (n,) (distributed moment)."""
        nodes = np.asarray(nodes, dtype=np.int64).ravel()
        forces = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
        if nodes.size == 0 or forces.shape[0] != nodes.size:
            raise ValueError("nodal forces: no node or size mismatch")
        self._amp_id(amplitude)
        self.forces.append((nodes, forces, amplitude, 1))

    def add_gravity(self, nodes, g, amplitude: str = "") -> None:
        """Gravity: acceleration g (m/s^2, vector) -> force m_node g on the given nodes."""
        nodes = np.unique(np.asarray(nodes, dtype=np.int64).ravel())
        if nodes.size == 0:
            raise ValueError("gravity: no node")
        self._amp_id(amplitude)
        self.forces.append((nodes, np.asarray(g, dtype=np.float64).reshape(3), amplitude, 2))

    def _element_temperatures(self, b):
        """Initial temperature of each element of block b (mean of its defined nodes, else the material T0), or
        None when no nodal temperature is set.
        """
        if not np.isfinite(self.T0n).any():
            return None
        Tn = self.T0n[b.conn]
        defined = np.isfinite(Tn)
        if not defined.any():
            return None
        cnt = defined.sum(axis=1)
        Te = np.where(cnt > 0, np.nansum(np.where(defined, Tn, 0.0), axis=1) / np.maximum(cnt, 1), np.nan)
        from .materials import normalize
        Te[~np.isfinite(Te)] = normalize(self.materials[b.material])["T0"]
        return Te

    def add_coupling(self, nodes, trans: str = "", rot: str = "") -> None:
        """Rigid coupling ("displacement / rotation" BC with blocked rotation): the nodes form a rigid body bound to
        their centre of mass (kinematic coupling), translations (trans) and rotations (rot) blocked along the given
        axes ("x", "xz"...), the others free.
        """
        nodes = np.unique(np.asarray(nodes, dtype=np.int64).ravel())
        if nodes.size < 2:
            raise ValueError("rigid coupling: at least 2 nodes expected")
        for prev, _, _ in self.couplings:
            if np.intersect1d(prev, nodes).size:
                raise ValueError("rigid coupling: a node belongs to two couplings (merge the selections)")
        if any(np.isin(nodes, b.conn).any() for b in self.blocks if b.rigid):
            raise ValueError("rigid coupling: nodes of a rigid part")
        self.couplings.append((nodes, tuple(a in trans for a in "xyz"), tuple(a in rot for a in "xyz")))

    def fix_velocity(self, nodes, dofs: str = "xyz", value: float = 0.0, amplitude: str = "") -> None:
        """Prescribed velocity (0 = clamped / symmetry / rigid wall) on the given degrees of freedom; with an
        amplitude: v(t) = value x amplitude(t) (velocities at mid-step: amplitude at t + dt/2)."""
        nodes = np.atleast_1d(np.asarray(nodes, dtype=np.int64))
        for d in dofs:
            self._bc.append((nodes, _DOF[d], float(value), amplitude or ""))

    def axis_nodes(self) -> np.ndarray:
        """Axisymmetric model: nodes of the elements lying on the axis (x = 0, within 1e-9 of the model size)."""
        if self.dim != "AXI" or not self.blocks:
            return np.zeros(0, np.int64)
        used = np.unique(np.concatenate([b.conn.ravel() for b in self.blocks]))
        tol = 1e-9 * max(float(np.ptp(self.nodes[used], axis=0).max()), 1e-30)
        return used[np.abs(self.nodes[used, 0]) <= tol]

    def _bc_arrays(self, with_amp: bool = False):
        """(0-based node, dof 1..3, value[, 1-based amplitude, 0 = constant]) without duplicates; the last
        definition wins. Axisymmetric model: the radial velocity of the nodes on the axis is set to zero (added
        first: a user condition on these nodes wins)."""
        bcs = [b if len(b) == 4 else (*b, "") for b in self._bc]
        ax = self.axis_nodes()
        if ax.size:
            bcs.insert(0, (ax, 1, 0.0, ""))
        if not bcs:
            e = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
            return (*e, np.zeros(0, np.int64)) if with_amp else e
        nodes = np.concatenate([b[0] for b in bcs])
        dofs = np.concatenate([np.full(b[0].size, b[1]) for b in bcs])
        vals = np.concatenate([np.full(b[0].size, b[2]) for b in bcs])
        amps = np.concatenate([np.full(b[0].size, self._amp_id(b[3]) if with_amp else 0) for b in bcs])
        if self.dim != "3D":                 # 2D: the out-of-plane motion is blocked by the solver
            keep = dofs != 3
            nodes, dofs, vals, amps = nodes[keep], dofs[keep], vals[keep], amps[keep]
        key = nodes * 3 + (dofs - 1)
        # np.unique keeps the first occurrence: reversed to keep the last one
        _, idx = np.unique(key[::-1], return_index=True)
        idx = key.size - 1 - idx
        if with_amp:
            return nodes[idx], dofs[idx], vals[idx], amps[idx]
        return nodes[idx], dofs[idx], vals[idx]

    # --- writing ------------------------------------------------------------
    def _ensure_reserve(self) -> None:
        """Phase-field parts in "remeshing" mode: reserve block of simplices (same material, same phase-field) and
        reserve nodes appended at the end of the array (only once). 3D (C3D8R / C3D4 parts): tetrahedra C3D4, 32
        per element that may be cut and 10 nodes; 2D (quadrilaterals / triangles): triangles of the same
        formulation and thickness (CPE3, CPS3, CAX3), 16 per element and 6 nodes. Size: reserve x number of
        elements of the part (elements that may be cut).
        """
        if getattr(self, "_rm_done", False):
            return
        self._rm_done = True
        self.rm_messages = []
        self._split_reserve()
        ok = ("C3D8R", "C3D4") + tuple(ELEMENT_2D)
        parts = []
        for b in self.blocks:
            if b.phase_field and b.phase_field.get("fracture") == "remesh" and b.etype in ok \
                    and not b.remesh_reserve and b.part not in parts:
                parts.append(b.part)
        for part in parts:
            ids = [i for i, b in enumerate(self.blocks) if b.part == part and b.etype in ok and b.phase_field]
            pf = {**PHASE_FIELD_DEFAULTS, **self.blocks[ids[0]].phase_field}
            mats = {self.blocks[i].material for i in ids}
            if len(mats) > 1:
                raise ValueError(f"part '{part}': local remeshing needs a single material")
            two_d = self.blocks[ids[0]].etype in ELEMENT_2D
            if two_d:
                forms = {self.blocks[i].etype[:3] for i in ids}
                thick = {float(self.blocks[i].thickness) for i in ids}
                if len(forms) > 1 or len(thick) > 1 or any(self.blocks[i].etype not in ELEMENT_2D for i in ids):
                    raise ValueError(f"part '{part}': local remeshing needs a single 2D formulation and thickness")
                etype_r, per, nper, name = forms.pop() + "3", 16, 6, "triangles"
            else:
                etype_r, per, nper, name = "C3D4", 32, 10, "tetrahedra"
            nel = sum(self.blocks[i].conn.shape[0] for i in ids)
            ncut = max(32, int(np.ceil(float(pf["reserve"]) * nel)))
            ntet = int(np.ceil(per * ncut / 128.0)) * 128
            nres = nper * ncut
            n0 = self.nnode
            anchor = self.nodes[self.blocks[ids[0]].conn[0, 0]]
            self.nodes = np.ascontiguousarray(np.vstack([self.nodes, np.repeat(anchor[None, :], nres, axis=0)]))
            self.v0 = np.vstack([self.v0, np.zeros((nres, 3))])
            self.T0n = np.concatenate([self.T0n, np.full(nres, np.nan)])
            ci = len(self.blocks)
            nn = 3 if two_d else 4
            self.blocks.append(Block(etype_r, np.full((ntet, nn), n0, dtype=np.int64), self.blocks[ids[0]].material,
                                     part, None, 0.0, None, False, dict(self.blocks[ids[0]].erosion)
                                     if self.blocks[ids[0]].erosion else None, None, dict(pf), False,
                                     True, -1, (n0, n0 + nres)))
            if two_d:
                self.blocks[-1].thickness = float(self.blocks[ids[0]].thickness)
            for i in ids:
                self.blocks[i].rm_link = ci
            self.rm_messages.append(f"part '{part}': phase-field fracture by local remeshing, reserve of {ntet} "
                                    f"{name} and {nres} nodes (up to ~{ncut} cut elements)")

    def _split_reserve(self) -> None:
        """Node splitting blocks: reserve nodes appended at the end of the array (fraction split_options["reserve"]
        of the nodes of the part, at least 64), one range per part shared by its splitting blocks."""
        opts = getattr(self, "split_options", {})
        done = {}
        for b in self.blocks:
            if b.point_deletion != "split":
                continue
            if b.part not in done:
                ids = [i for i, c in enumerate(self.blocks) if c.part == b.part and c.point_deletion == "split"]
                nn = np.unique(np.concatenate([self.blocks[i].conn.ravel() for i in ids])).size
                frac = float({**SPLIT_DEFAULTS, **opts.get(b.part, {})}["reserve"])
                nres = max(64, int(np.ceil(frac * nn)))
                n0 = self.nnode
                anchor = self.nodes[b.conn[0, 0]]
                self.nodes = np.ascontiguousarray(np.vstack([self.nodes, np.repeat(anchor[None, :], nres, axis=0)]))
                self.v0 = np.vstack([self.v0, np.zeros((nres, 3))])
                self.T0n = np.concatenate([self.T0n, np.full(nres, np.nan)])
                done[b.part] = (n0, n0 + nres)
                self.rm_messages.append(f"part '{b.part}': failure by node splitting, reserve of {nres} nodes")
            b.split_nodes = done[b.part]

    def block_table(self) -> str:
        """"number<TAB>part (material, n el.)" per block, solver numbering (1-based)."""
        return "".join(f"{i}\tpart {b.part or '?'} (material {b.material}, {len(b.conn)} el. "
                       f"{'C3D8' if b.etype == 'C3D8R' and b.integration == 'full' else b.etype})\n"
                       for i, b in enumerate(self.blocks, 1))

    def write(self, path, control: Control) -> None:
        """Write the model to the binary input file path (read by src/cobra_io.f90), plus blocks.txt,
        weibull.npz and sethist_def.npz next to it when needed.
        """
        self._ensure_reserve()
        mats = list(self.materials)
        for b in self.blocks:
            if b.material not in self.materials:
                raise ValueError(f"unknown material: {b.material}")
        i4 = lambda *v: np.asarray(v, dtype=np.int32).tobytes()
        try:                                    # names of the blocks for the solver messages
            Path(path).with_name("blocks.txt").write_text(self.block_table(), encoding="utf-8")
        except OSError:
            pass
        with open(path, "wb") as f:
            f.write(b"COBRAIN2")
            f.write(i4(24))
            f.write(np.append(control.as_array(), float(MODEL_DIMS[self.dim])).tobytes())
            f.write(i4(self.nnode))
            # large arrays: buffer written directly (no tobytes() copy)
            f.write(memoryview(np.ascontiguousarray(self.nodes, dtype=np.float64)))   # (N,3) C = (3,N) Fortran
            v0 = self.v0
            if self.dim != "3D":
                v0 = self.v0.copy(); v0[:, 2] = 0.0
                if self.dim == "AXI" and np.any(self.nodes[:, 0] < -1e-12 * max(np.ptp(self.nodes[:, 0]), 1e-30)):
                    raise ValueError("axisymmetric model: nodes with a negative radius (x < 0)")
            f.write(memoryview(np.ascontiguousarray(v0, dtype=np.float64)))
            f.write(i4(len(mats)))
            from .vumat import cmname
            vorder = [Path(x).resolve() for x in self.vumat_order()]
            # file compiled with persistent variables: serial calls for ALL its materials
            saved = {Path(v["vumat"]["file"]).resolve() for v in self.materials.values()
                     if v.get("family") == "user" and v.get("vumat", {}).get("static_locals")}
            for name in mats:
                f.write(cmname(name).ljust(80).encode("ascii"))     # name (cmname of the VUMATs)
                try:
                    spec = self.materials[name]
                    vi = 0
                    if spec.get("family") == "user" and spec.get("vumat", {}).get("file"):
                        fp = Path(spec["vumat"]["file"]).resolve()
                        vi = vorder.index(fp) if fp in vorder else 0
                        if fp in saved and not spec["vumat"].get("static_locals"):
                            spec = {**spec, "vumat": {**spec["vumat"], "static_locals": True}}
                    f.write(_material_records(spec, vumat_index=vi))
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"material '{name}': {exc}") from None
            f.write(i4(len(self.blocks)))
            for b in self.blocks:
                code = ELEMENT_TYPES[b.etype][0]
                if b.etype == "C3D8R" and b.integration == "full":
                    code = ETYPE_CODE_C3D8              # fully integrated hexahedron (same geometry)
                f.write(i4(code, b.conn.shape[0], mats.index(b.material) + 1))
                f.write(memoryview(np.add(b.conn, 1, dtype=np.int32, casting="unsafe")))
                Te = self._element_temperatures(b)
                f.write(i4(0 if Te is None else 1))
                if Te is not None:
                    f.write(Te.astype(np.float64).tobytes())
                f.write(i4(0 if b.axes is None else (2 if b.skew_axes else 1)))
                if b.axes is not None:              # Q(3, 3) Fortran (columns) = axes[e].T in C
                    f.write(np.ascontiguousarray(np.transpose(b.axes, (0, 2, 1))).astype(np.float64).tobytes())
                f.write(control.hourglass_record(b.hourglass).tobytes())
                f.write(np.array([1.0 if b.distortion > 0 else 0.0, b.distortion or 0.1]).tobytes())
                f.write(erosion_record(b.erosion).tobytes())
                f.write(control.hourglass_tangent_record(b.hourglass).tobytes())
                rule = (2.0 if b.partial_hourglass else 1.0) if b.point_deletion == "all" else \
                    (3.0 if b.point_deletion == "split" else 0.0)
                f.write(np.array([erosion_shape(b.erosion), rule],
                                 dtype=np.float64).tobytes())
                if b.etype in ELEMENT_2D:            # 2D block: formulation, thickness
                    f.write(np.array([float(ELEMENT_2D[b.etype]), float(b.thickness)], dtype=np.float64).tobytes())
                if b.point_deletion == "split":      # node splitting: reserve nodes (1-based, inclusive), Gf of the lips
                    gf = float({**SPLIT_DEFAULTS, **getattr(self, "split_options", {}).get(b.part, {})}["Gf"])
                    f.write(np.array([b.split_nodes[0] + 1.0, float(b.split_nodes[1]), max(gf, 0.0), 0.0],
                                     dtype=np.float64).tobytes())
                if b.etype == "SPH":
                    f.write(b.sph.volume.astype(np.float64).tobytes())
                    f.write(b.sph.h.astype(np.float64).tobytes())
                    f.write(np.array([b.sph.alpha, b.sph.beta], dtype=np.float64).tobytes())
                    f.write(i4(int(getattr(b.sph, "link", -1)) + 1))      # source FE block (0: none)
                    planes = getattr(b.sph, "planes", [])
                    f.write(i4(len(planes)))
                    for ax_, val in planes:
                        f.write(np.array([float(ax_), float(val)], dtype=np.float64).tobytes())
                    from .sph import failed_record
                    f.write(failed_record(getattr(b.sph, "failed", None)).tobytes())
            bn, bd, bv, ba = self._bc_arrays(with_amp=True)
            f.write(i4(bn.size))
            if bn.size:
                f.write((bn + 1).astype(np.int32).tobytes())
                f.write(bd.astype(np.int32).tobytes())
                f.write(bv.astype(np.float64).tobytes())
                f.write(ba.astype(np.int32).tobytes())
            f.write(i4(len(self.ties)))
            for slave, mn, w in self.ties:
                f.write(i4(slave.size))
                f.write((slave + 1).astype(np.int32).tobytes())
                f.write((np.ascontiguousarray(mn) + 1).astype(np.int32).tobytes())   # (n,3) C = (3,n) F
                f.write(np.ascontiguousarray(w, dtype=np.float64).tobytes())
            f.write(i4(len(self.cohesives)))
            for par, slave, mn, w, A, adv, eref in self.cohesives:
                f.write(par.tobytes())
                f.write(i4(slave.size))
                f.write((slave + 1).astype(np.int32).tobytes())
                f.write((np.ascontiguousarray(mn) + 1).astype(np.int32).tobytes())
                f.write(np.ascontiguousarray(w, dtype=np.float64).tobytes())
                f.write(np.ascontiguousarray(A, dtype=np.float64).tobytes())
                f.write(adv.tobytes())
                if eref is not None:
                    f.write(np.ascontiguousarray(eref, dtype=np.int32).tobytes())
            f.write(i4(len(self.contacts)))
            sf_cache = {}
            if self.contacts:
                from .interactions import side_faces
                blist = [(b.etype, b.conn) for b in self.blocks]
            for c in self.contacts:
                f.write(np.array([c["mu"], c["kfac"], c["xi"], c["ktfac"], 1.0 if c["kinematic"] else 0.0,
                                  1.0 if c["adjust"] else 0.0, 1.0 if c.get("self") else 0.0,
                                  float(c.get("coh", 0))],
                                 dtype=np.float64).tobytes())
                for part in (c["master"], c["slave"]):
                    ids = [i for i, b in enumerate(self.blocks) if b.part == part]
                    if part not in sf_cache:                      # faces of a part: computed once
                        sf_cache[part] = side_faces(blist, [i for i in ids if not self.blocks[i].remesh_reserve])
                    fn, own = sf_cache[part]
                    f.write(i4(len(ids)))
                    f.write((np.asarray(ids) + 1).astype(np.int32).tobytes())
                    f.write(i4(fn.shape[0]))
                    f.write((fn + 1).astype(np.int32).tobytes())       # -1 -> 0 (triangle / no owner)
                    f.write((own + 1).astype(np.int32).tobytes())
            f.write(i4(len(self.amplitudes)))
            for t, a in self.amplitudes.values():
                f.write(i4(t.size))
                f.write(t.tobytes()); f.write(a.tobytes())
            f.write(i4(len(self.pressures)))
            for faces, owners, p, amp, dr, fac in self.pressures:
                f.write(i4(faces.shape[0], self._amp_id(amp)))
                f.write(np.array([p, 0.0 if dr is None else 1.0, *(dr if dr is not None else (0, 0, 0))],
                                 dtype=np.float64).tobytes())
                f.write((faces + 1).astype(np.int32).tobytes())        # -1 -> 0: triangle
                f.write((owners + 1).astype(np.int32).tobytes())
                f.write(i4(0 if fac is None else 1))                   # spatial amplitude per face
                if fac is not None:
                    f.write(fac.astype(np.float64).tobytes())
            f.write(i4(len(self.forces)))
            for nodes, fv, amp, mode in self.forces:
                f.write(i4(nodes.size, self._amp_id(amp), mode))
                f.write(np.ascontiguousarray(fv, dtype=np.float64).tobytes())   # (n,3) C = (3,n) Fortran
                f.write((nodes + 1).astype(np.int32).tobytes())
            f.write(i4(len(self.pcontacts)))                         # contacts between SPH particles
            for c in self.pcontacts:
                f.write(np.array([c["kfac"], c["xi"], c["mu"], 1.0 if c["self"] else 0.0]).tobytes())
                for ids in (c["ba"], c["bb"]):
                    f.write(i4(len(ids)))
                    f.write((np.asarray(ids) + 1).astype(np.int32).tobytes())
            pfb = [(i, b) for i, b in enumerate(self.blocks) if b.phase_field]   # phase-field damage
            wb_out = {}
            f.write(i4(len(pfb)))
            if pfb:
                ps = {**PHASE_FIELD_SOLVER, **self.phase_field_solver}
                f.write(np.array([ps["tol"], ps["maxit"], ps["every"]], dtype=np.float64).tobytes())
                for i, b in pfb:
                    f.write(i4(i + 1))
                    if b.remesh_reserve:
                        rec = phase_field_record(b.phase_field, -1, (b.rm_nodes[0] + 1, b.rm_nodes[1]))
                    elif b.rm_link >= 0:
                        rec = phase_field_record(b.phase_field, b.rm_link + 1)
                    else:
                        rec = phase_field_record({**b.phase_field, "fracture": "erosion"})
                    f.write(rec.tobytes())
                    pfx = {**PHASE_FIELD_DEFAULTS, **b.phase_field}          # PF-CZM: Weibull strengths
                    if pfx["model"] == "CZM" and pfx.get("ft_weibull"):
                        if b.remesh_reserve:                # reserve: strengths taken from the parents at the cut
                            fte = np.full(b.conn.shape[0], float(pfx["ft"]))
                        else:
                            fte = weibull_strengths(pfx, exact_volumes(self.nodes, b.etype, b.conn), i)
                        f.write(i4(1)); f.write(fte.astype(np.float64).tobytes())
                        wb_out[f"fte{i}"] = fte
                    else:
                        f.write(i4(0))
            # sets with their own output (negative count: output fields of each set follow its elements)
            f.write(i4(-len(self.set_histories)))
            for h in self.set_histories:
                f.write(np.array([h["dt"]], dtype=np.float64).tobytes())
                f.write(i4(h["nodes"].size)); f.write((h["nodes"] + 1).astype(np.int32).tobytes())
                f.write(i4(h["elems"].size)); f.write((h["elems"] + 1).astype(np.int32).tobytes())
                f.write(i4(output_mask(h["outputs"]) if h.get("outputs") is not None else control.output_mask()))
            rb = {}                                                  # rigid bodies: blocks per part
            for i, b in enumerate(self.blocks):
                if b.rigid:
                    rb.setdefault(b.part or f"block{i}", []).append(i + 1)
            f.write(i4(len(rb)))
            for ids in rb.values():
                f.write(i4(len(ids)))
                for i in ids:
                    f.write(i4(i))
            f.write(i4(len(self.couplings)))                         # rigid couplings (BC)
            for nodes, ft, fr in self.couplings:
                f.write(i4(nodes.size, *[int(bool(v)) for v in (*ft, *fr)]))
                f.write((nodes + 1).astype(np.int32).tobytes())
        wb = Path(path).parent / "weibull.npz"          # Weibull strengths (FT field of the results)
        if wb_out:
            np.savez_compressed(wb, **wb_out)
        elif wb.exists():
            wb.unlink()
        defs = Path(path).parent / "sethist_def.npz"
        if self.set_histories:                    # names, types and entities of the sets (reading of the results)
            import json as _json
            meta = [{"name": h["name"], "kind": h["kind"], "dt": h["dt"]} for h in self.set_histories]
            arr = {}
            for i, h in enumerate(self.set_histories):
                arr[f"ids{i}"] = h["ids"]; arr[f"nodes{i}"] = h["nodes"]; arr[f"elems{i}"] = h["elems"]
            np.savez_compressed(defs, meta=np.array(_json.dumps(meta)), **arr)
        elif defs.exists():
            defs.unlink()

    def save_mesh(self, path) -> None:
        """Save the mesh (nodes, blocks with type, part, material and reserve flags) to mesh.npz."""
        self._ensure_reserve()
        data = {"nodes": self.nodes, "nblock": len(self.blocks)}
        for i, b in enumerate(self.blocks):
            data[f"conn{i}"] = b.conn
            data[f"etype{i}"] = b.etype
            data[f"part{i}"] = b.part
            data[f"material{i}"] = b.material
            if b.remesh_reserve:
                data[f"reserve{i}"] = np.array(b.rm_nodes, dtype=np.int64)
        np.savez(path, **data)

    # --- execution ----------------------------------------------------------
    def run(self, workdir, control: Control, exe=None, threads: int | None = None, quiet: bool = False,
            restart: bool = True, restart_dt: float = 0.0):
        """Write the model, launch the solver and return a Results object. restart: restart file written at the
        end of the computation (and every restart_dt s of simulated time if > 0), for restart.continue_run.
        """
        from .results import Results

        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        clean_results(workdir)
        self.write(workdir / "input.bin", control)
        self.save_mesh(workdir / "mesh.npz")
        exe = self.executable(exe)
        (workdir / "exe.txt").write_text(str(Path(exe).resolve()), encoding="utf-8")
        env = dict(os.environ)
        env.setdefault("OMP_STACKSIZE", "64M")      # stack of the OpenMP threads (VUMAT, large packets)
        for k in ("COBRA_RESTART_FROM", "COBRA_T_END"):
            env.pop(k, None)
        env["COBRA_RESTART"] = "1" if restart else "0"
        if restart and restart_dt > 0:
            env["COBRA_RESTART_DT"] = repr(float(restart_dt))
        if threads:
            env["OMP_NUM_THREADS"] = str(threads)
        if vumat_debug(self.materials):
            env["COBRA_VUMAT_FPE"] = "1"            # invalid operations of the VUMATs trapped (source line)
        tr = [s["vumat"] for s in self.materials.values()
              if s.get("family") == "user" and int(s.get("vumat", {}).get("trace_elem", 0) or 0) > 0]
        if tr and "COBRA_VUMAT_TRACE" not in os.environ:   # complete inputs / outputs of one element (log)
            env["COBRA_VUMAT_TRACE"] = f"{int(tr[0]['trace_elem'])},{int(tr[0].get('trace_calls', 6) or 6)}"
        # current directory = computation directory: the files opened by a VUMAT (fort.7, logs...) are
        # written there, as in a classical computation directory
        wd = Path(workdir).resolve()
        cmd = [str(Path(exe).resolve()), str(wd / "input.bin"), str(wd)]
        with open(workdir / "solver.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(wd),
                                    env=env, text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                log.write(line)
                if not quiet:
                    sys.stdout.write(line)
            proc.wait()
        if proc.returncode != 0:
            from .vumat import vumat_fault
            text = (workdir / "solver.log").read_text(encoding="utf-8", errors="replace")
            fault = vumat_fault(text)
            tail = [ln.strip() for ln in text.splitlines() if ln.strip()][-3:]
            raise RuntimeError(f"the solver failed (code {proc.returncode}), see {workdir / 'solver.log'}"
                               + (f"\nVUMAT stopped: {fault}" if fault else "")
                               + ("\nlast solver messages: " + " | ".join(tail) if tail else ""))
        return Results(workdir)


def _model_executable(self, exe=None, log=None) -> Path:
    """Executable to use: the one linked with the VUMAT(s) when a user material is present (compiled on demand,
    see vumat.py), otherwise the standard executable. Bound as Model.executable.
    """
    from .vumat import vumat_files, ensure_executable
    files = self.vumat_order()
    if not files:
        return find_executable(exe)
    from .vumat import scan
    for name, spec in self.materials.items():
        if spec.get("family") != "user" or not any(b.material == name for b in self.blocks):
            continue
        info = scan(spec["vumat"]["file"])
        if int(spec["vumat"]["nstatev"]) < info["nstatev"]:
            raise ValueError(f"material '{name}': the VUMAT writes SDVs up to {info['nstatev']}, "
                             f"NSTATEV = {int(spec['vumat']['nstatev'])} is too small")
    # persistent local variables: per file (only the VUMATs that need them are called serially)
    used = {k: v for k, v in self.materials.items() if v.get("family") == "user" and any(b.material == k for b in self.blocks)}
    stat = {str(Path(v["vumat"]["file"]).resolve()) for v in used.values() if v["vumat"].get("static_locals")}
    if exe:
        return Path(exe)
    debug = any(bool(s["vumat"].get("debug")) for s in self.materials.values() if s.get("family") == "user")
    from .vumat import degrade_files
    degs = degrade_files(used, files)
    return ensure_executable(files if len(files) > 1 else files[0], log, static_locals=stat, debug=debug,
                             degrade=degs)


def vumat_debug(materials: dict) -> bool:
    """Does a VUMAT material request the diagnostic build (source lines, trapped operations)?"""
    return any(bool(s.get("vumat", {}).get("debug")) for s in materials.values() if s.get("family") == "user")


def _vumat_order(self) -> list[str]:
    """Distinct VUMAT files of the materials used, in the order of the dispatcher (1, 2...). Bound as
    Model.vumat_order.
    """
    from .vumat import vumat_files
    return vumat_files({k: v for k, v in self.materials.items() if any(b.material == k for b in self.blocks)})


RESULT_FILES = ("results.bin", "history.csv", "cohesive.bin", "sethist.bin", "solver.log", "vumat_build.log", "remesh.bin",
                "restart_1.bin", "restart_2.bin", "STOP", "exe.txt")


def clean_results(workdir) -> None:
    """Delete the results of a previous computation in the directory (otherwise a file of another model, e.g.
    cohesive.bin of a case with interfaces, would be read with the new results).
    """
    for name in RESULT_FILES:
        try:
            (Path(workdir) / name).unlink()
        except FileNotFoundError:
            pass


Model.executable = _model_executable
Model.vumat_order = _vumat_order


def find_executable(exe=None) -> Path:
    """Find the executable: argument, variable COBRA_EXE, build/ directory of the repository, PATH."""
    candidates = []
    if exe:
        candidates.append(Path(exe))
    for var in ("COBRA_EXE", "EXFEM_EXE"):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]))
    root = Path(__file__).resolve().parents[2]
    for name in ("cobra", "cobra.exe"):
        candidates += [root / "build" / name, root / "build" / "Release" / name]
    found = shutil.which("cobra")
    if found:
        candidates.append(Path(found))
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("Cobra executable not found: build it with CMake or set COBRA_EXE")

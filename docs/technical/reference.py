"""Reference tables of the documentation generated from the Python sources (run before building the PDF).

    python reference.py      -> chapters/_ref_*.tex

The tables list every material model with all its parameters (key, meaning, unit, default), the models allowed
per family, the presets of the material library with their parameters and sources, the defaults of the case
sections (control, interactions, phase-field, SPH...), the output fields, the console options and the test suite.
They are regenerated from the code, so they cannot drift from it.
"""
from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cobra import case as C
from cobra import cohesive as CO
from cobra import composite as CP
from cobra import console as CS
from cobra import loads as L
from cobra import materials as M
from cobra import model as MD
from cobra import remesh as RM
from cobra import sets as ST
from cobra import sph as S

OUT = HERE / "chapters"

# ---------------------------------------------------------------------------------------------- text -> LaTeX
GREEK = {"α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\varepsilon", "θ": r"\theta",
         "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ρ": r"\rho", "σ": r"\sigma", "χ": r"\chi", "ψ": r"\psi",
         "Δ": r"\Delta", "Θ": r"\Theta", "Σ": r"\Sigma", "η": r"\eta", "ξ": r"\xi", "τ": r"\tau", "φ": r"\varphi",
         "κ": r"\kappa", "ω": r"\omega", "Γ": r"\Gamma", "π": r"\pi"}
SYMB = {"°": r"$^\circ$", "±": r"$\pm$", "²": r"$^2$", "³": r"$^3$", "·": r"$\cdot$", "½": r"$\frac12$",
        "×": r"$\times$", "—": "---", "–": "--", "…": r"\ldots{}", "ⁿ": r"$^n$", "₂": r"$_2$", "−": "$-$",
        "≤": r"$\leq$", "≥": r"$\geq$", "ᵐ": r"$^m$", "→": r"$\to$", "⟨": r"$\langle$", "⟩": r"$\rangle$",
        "√": r"$\surd$", "∞": r"$\infty$", "≈": r"$\approx$", "’": "'", "‘": "`", "“": "``", "”": "''",
        "Ī": r"$\bar{I}$", "∂": r"$\partial$", "⅔": r"$\frac23$", "⅓": r"$\frac13$", "ₚ": r"$_p$",
        "\u00a0": "~", "≠": r"$\neq$", "∫": r"$\int$", "⁻": r"$^-$", "¹": r"$^1$", "ⁱ": r"$^i$"}
ACCENT_OK = "ÁáéíøüšèàçÉôöäîïñ"
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
           ">": r"\textgreater{}", "|": r"\textbar{}"}


def tex(s) -> str:
    """Plain (unicode) text -> LaTeX text: specials escaped, Greek letters and symbols in math mode, combining
    dot / bar accents on the preceding letter."""
    s = str(s)
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if nxt in ("\u0307", "\u0304"):                   # combining dot above / macron
            base = GREEK.get(c, c)
            acc = r"\dot" if nxt == "\u0307" else r"\bar"
            out.append(f"${acc}{{{base}}}$")
            i += 2
            continue
        if c in GREEK:
            out.append(f"${GREEK[c]}$")
        elif c in SYMB:
            out.append(SYMB[c])
        elif c in SPECIAL:
            out.append(SPECIAL[c])
        elif ord(c) < 128 or c in ACCENT_OK:
            out.append(c)
        else:
            raise ValueError(f"no LaTeX mapping for {c!r} (U+{ord(c):04X}) in {s!r}")
        i += 1
    return re.sub(r"\$\$", "", "".join(out))      # merge adjacent math groups


def num(v) -> str:
    """Number -> LaTeX (scientific notation as a x 10^n)."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == 0:
            return "0"
        if math.isinf(v):
            return r"$\infty$"
        a = abs(v)
        if 1e-3 <= a < 1e5:
            t = f"{v:.6g}"
            return t.replace("-", "$-$") if t.startswith("-") else t
        m, e = f"{v:.4e}".split("e")
        m = m.rstrip("0").rstrip(".")
        e = int(e)
        if m in ("1", "-1"):
            return f"${'-' if m == '-1' else ''}10^{{{e}}}$"
        return f"${m}\\times10^{{{e}}}$"
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], (list, tuple)):
            return f"table ({len(v)} points)"
        return "(" + ", ".join(num(x) for x in v) + ")"
    if v is None:
        return "---"
    return r"\code{" + tex(v) + "}"


def code(s) -> str:
    return r"\code{" + tex(s).replace("--", "-{}-") + "}"


def longtable(spec: str, head: list[str], rows: list[list[str]], caption: str = "", label: str = "",
              size: str = r"\small") -> str:
    if "raggedright" not in spec:
        spec = spec.replace("p{", r">{\raggedright\arraybackslash}p{")
    h = " & ".join(head) + r" \\"
    cap = (rf"\caption{{{caption}}}" + (rf"\label{{{label}}}" if label else "") + r"\\") if caption else ""
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"{{{size}\n\\begin{{longtable}}{{{spec}}}\n{cap}\n\\toprule\n{h}\n\\midrule\\endfirsthead\n"
            f"\\toprule\n{h}\n\\midrule\\endhead\n\\bottomrule\\endfoot\n{body}\n\\end{{longtable}}\n}}\n")


# ---------------------------------------------------------------------------------------------- materials
CAT_ORDER = ["elasticity", "hardening", "rate", "softening", "network", "heating", "eos", "failure", "damage"]
FAM_ORDER = ["metal", "polymer", "ceramic", "elastomer", "composite", "other", "user"]
FAM_SHORT = {"metal": "Met.", "polymer": "Pol.", "ceramic": "Cer.", "elastomer": "Ela.", "composite": "Com.",
             "other": "Oth.", "user": "User"}


def unit(u: str) -> str:
    if u in ("-", ""):
        return "--"
    if u == "choice":
        return "choice"
    if u == "table":
        return "table"
    return tex(u)


def default(key, u, v) -> str:
    if u == "choice":
        ch = M.CHOICES.get(key, {})
        return tex(ch.get(float(v), v)) if ch else num(v)
    if u == "table":
        return f"table ({len(v)} points)"
    return num(v)


def families_of(cat: str, model: str) -> str:
    fams = []
    for f in FAM_ORDER:
        allowed = M.FAMILIES[f][1].get(cat)
        if allowed is None or model in allowed:
            fams.append(FAM_SHORT[f])
    return ", ".join(fams)


def materials_catalogue() -> str:
    parts = [r"% generated by reference.py: do not edit", ""]
    for cat in CAT_ORDER:
        code_, label, models = M.CATEGORIES[cat]
        parts.append(rf"\section{{{tex(label)}}}\label{{ref:cat:{cat}}}")
        parts.append(rf"Category key \code{{{tex(cat)}}} (Fortran category code {code_}); "
                     rf"{len(models)} models. Case syntax: \code{{\"{tex(cat)}\": "
                     r"\{\"model\": <key>, \"params\": \{...\}\}}.")
        parts.append("")
        for mk, (mcode, mlabel, params) in models.items():
            parts.append(rf"\subsection*{{{tex(mlabel)}}}")
            parts.append(rf"\addcontentsline{{toc}}{{subsection}}{{{tex(mlabel.split('  ')[0])}}}")
            parts.append(rf"Key \code{{{tex(mk)}}}, code {mcode}; families: {families_of(cat, mk)}.")
            if not params:
                parts.append(r"\par No parameter.\par")
                continue
            rows = [[code(p[0]), tex(p[1]), unit(p[2]), default(p[0], p[2], p[3])] for p in params]
            parts.append(longtable(r"p{2.2cm}p{8.1cm}p{1.3cm}p{2.3cm}", ["Key", "Meaning", "Unit", "Default"], rows))
    return "\n".join(parts)


def families_matrix() -> str:
    rows = []
    for cat in CAT_ORDER:
        _, label, models = M.CATEGORIES[cat]
        rows.append([rf"\multicolumn{{8}}{{l}}{{\textbf{{{tex(label)}}}}}"] + [])
        for mk in models:
            r = [code(mk)]
            for f in FAM_ORDER:
                allowed = M.FAMILIES[f][1].get(cat)
                r.append(r"$\bullet$" if (allowed is None or mk in allowed) else "")
            rows.append(r)
    head = ["Model"] + [FAM_SHORT[f] for f in FAM_ORDER]
    txt = longtable("l" + "c" * len(FAM_ORDER), head, rows,
                    caption="Models offered in each family (Met.: metals, Pol.: polymers, Cer.: ceramics, Ela.: "
                            "elastomers, Com.: composites, Oth.: other, User: user material). The family only "
                            "filters the forms of the interface; the solver accepts any combination.",
                    label="tab:families")
    fixed = ", ".join(f"{code(f)}: " + ", ".join(f"{c} = {code(v)}" for c, v in d.items())
                      for f, d in M.FAMILY_DEFAULTS.items())
    return ("% generated by reference.py\n" + txt +
            f"\nDefault models of a new material: {', '.join(f'{c} = {code(v)}' for c, v in M.DEFAULT_MODELS.items())}"
            f"; family-specific defaults: {fixed}.\n")


def _param_string(spec: dict) -> str:
    out = []
    for cat in CAT_ORDER:
        blk = spec.get(cat)
        if not blk or blk.get("model", "none") == "none":
            continue
        mk = blk["model"]
        models = M.CATEGORIES[cat][2]
        plist = models.get(mk, (0, mk, []))[2]
        units = {p[0]: p[2] for p in plist}
        vals = []
        for k, v in (blk.get("params") or {}).items():
            u = units.get(k, "")
            if u == "table" or (isinstance(v, list) and v and isinstance(v[0], list)):
                vals.append(f"{code(k)} = table ({len(v)} pts)")
            elif u == "choice":
                vals.append(f"{code(k)} = {default(k, u, v)}")
            else:
                vals.append(f"{code(k)} = {num(v)}")
        out.append(rf"\emph{{{tex(cat)}}}: {code(mk)}" + (" (" + ", ".join(vals) + ")" if vals else ""))
    return "; ".join(out)


def library() -> str:
    parts = ["% generated by reference.py", ""]
    byfam = {}
    for name, spec in M.PRESETS.items():
        byfam.setdefault(spec["family"], []).append((name, spec))
    for f in FAM_ORDER:
        if f not in byfam:
            continue
        parts.append(rf"\section{{{tex(M.FAMILIES[f][0])}}}")
        for name, spec in byfam[f]:
            parts.append(rf"\paragraph{{{tex(name)}}}")
            parts.append(rf"$\rho = {num(float(spec['rho'])).strip('$')}$~kg/m$^3$, "
                         rf"$T_0 = {num(float(spec.get('T0', 293.0))).strip('$')}$~K. " + _param_string(spec) + ".")
            if spec.get("source"):
                parts.append(r"\par{\footnotesize\textit{Source:} " + tex(spec["source"]) + "}")
            if spec.get("description"):
                parts.append(r"\par{\footnotesize\textit{Note:} " + tex(spec["description"]) + "}")
            parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------- defaults
def dict_table(d: dict, caption: str, meaning: dict | None = None, label: str = "") -> str:
    rows = []
    for k, v in d.items():
        r = [code(k), num(v) if not isinstance(v, str) else code(v)]
        if meaning is not None:
            r.append(tex(meaning.get(k, "")))
        rows.append(r)
    head = ["Key", "Default"] + (["Meaning"] if meaning is not None else [])
    spec = "p{3.3cm}p{2.9cm}p{8.3cm}" if meaning is not None else "ll"
    return longtable(spec, head, rows, caption=caption, label=label)


def choice_table(d: dict, caption: str, label: str = "") -> str:
    rows = []
    for k, v in d.items():
        if isinstance(v, tuple):
            v = " ".join(str(x) for x in v if not isinstance(x, (list, dict)))
        rows.append([code(k), tex(v)])
    return longtable("p{3.4cm}p{11.4cm}", ["Value", "Meaning"], rows, caption=caption, label=label)


CONTROL_MEANING = {
    "t_end": "end time of the job (s)", "n_frames": "number of field outputs over the job (output_mode = count)",
    "dt_scale": "safety factor f on the critical time step, dt = f dt_crit",
    "hourglass_type": "default hourglass control of the C3D8R parts (viscous, stiffness, combined, enhanced, none)",
    "hourglass": "viscous hourglass coefficient qv", "hourglass_stiffness": "stiffness hourglass coefficient qs",
    "bv1": "linear bulk viscosity coefficient b1", "bv2": "quadratic bulk viscosity coefficient b2",
    "threads": "OpenMP threads (0 = all the cores)",
    "output_mode": "count (n_frames evenly spaced) or interval (every output_dt seconds)",
    "output_dt": "interval between field outputs when output_mode = interval (s)",
    "hourglass_tangent": "hourglass stiffness scaled by the tangent shear modulus G_t/G (stiffness, combined, "
                         "enhanced controls)",
    "hourglass_tangent_min": "minimum ratio G_t/G of the tangent hourglass stiffness",
    "cohesive_dt_combined": "combine the critical step of the cohesive springs with that of the elements "
                            "(1/dt² = 1/dt_e² + 1/dt_s²) instead of the smaller of the two",
    "outputs": "list of output fields (keys of the output field table); absent: all",
    "restart": "write restart files at the end of the job and on a clean stop",
    "restart_dt": "also write a restart file every restart_dt seconds of simulated time (0: end only)",
    "workdir": "job folder (relative to the case file)",
}

COHESIVE_MEANING = {
    "kn": "normal stiffness Knn (Pa/m)", "ks": "shear stiffness Kss (Pa/m)", "kt": "shear stiffness Ktt (Pa/m)",
    "criterion": "damage initiation: maxs, quads or none (elastic interface)",
    "tn0": "normal initiation stress (Pa)", "ts0": "first shear initiation stress (Pa)",
    "tt0": "second shear initiation stress (Pa)",
    "evolution": "damage evolution: bk (energy, Benzeggagh-Kenane), independent (energy, mode independent), "
                 "displacement", "gn": "mode I fracture energy GnC (J/m²)", "gs": "mode II fracture energy GsC (J/m²)",
    "gt": "mode III fracture energy GtC (J/m²)", "eta": "Benzeggagh-Kenane exponent η",
    "dfail": "effective displacement at failure (m), evolution = displacement",
    "compression": "normal compression before failure: cohesive (stiffness Knn) or hard (no interpenetration)",
    "mu_p": "pressure sensitivity of the shear strengths: ts0' = ts0 + μp⟨−tn⟩",
    "mu_p_energy": "shear fracture energy scaled by (ts0'/ts0)² as well",
    "k_elements": "advanced: stiffness from the adjacent elements, K = modulus / t_i, recomputed at every step",
    "k_thickness": "advanced: interface thickness t_i (m)",
    "k_sdv": "advanced, VUMAT materials: numbers of the SDVs holding En, Gs, Gt (0 = not given)",
    "rate_dep": "advanced: strengths and energies function of the rate of separation",
    "rate_ct": "rate coefficient Ct of the strengths", "rate_cg": "rate coefficient CG of the energies",
    "rate_ref": "reference rate of separation r0 (m/s)", "rate_tau": "filter time constant τ of the rate (s; 0: none)",
    "rate_cap": "cap of the rate factors (0: none)", "tol": "position tolerance of the slave nodes (m; 0: automatic)",
    "contact_after": "hard contact between the parts after failure", "mu": "friction coefficient after failure",
}
CONTACT_MEANING = {
    "normal": "normal behaviour: hard (kinematic predictor-corrector) or penalty",
    "mu": "Coulomb friction coefficient", "ktfac": "tangential penalty stiffness (× m/dt²)",
    "kfac": "normal penalty stiffness, fraction of the stable penalty m/dt² (0.05--0.2)",
    "xi": "damping of the penalty contact (fraction of critical)",
    "symmetric": "each side is master and slave in turn",
    "adjust": "initial overlaps removed by moving the slave nodes onto the master surface",
    "parts": "general contact: parts concerned (empty: all the parts, including those added later)",
    "self_contact": "general contact: self-contact of every part as well",
    "skip_bonded": "general contact: pairs already bonded (tie, cohesive) skipped", "tol": "position tolerance (m; 0: automatic)",
}
PF_MEANING = {
    "model": "AT2, AT1 or PFCZM (Wu)", "Gc": "critical energy release rate Gc (J/m²)", "l": "internal length l (m)",
    "split": "energy split: amor, spectral, star, none", "k": "residual stiffness k",
    "erode": "erosion damage threshold (fracture = erosion)", "driving": "driving energy: solver or user (SDV)",
    "driving_sdv": "SDV holding ψ+ (driving = user)", "degradation": "solver or user (vudegrade)",
    "ft": "tensile strength ft (PF-CZM, Pa)", "softening": "PF-CZM softening: linear, exponential, cornelissen",
    "czm_driving": "PF-CZM driving force: rankine or energy", "fracture": "erosion or remesh (local remeshing)",
    "cut_d": "damage threshold of the cut (local remeshing)", "after_cut": "keep (damage kept) or restore (stiffness restored)",
    "lip_contact": "contact between the crack lips", "reserve": "reserve of new elements (fraction of the part)",
    "remesh_every": "remeshing check every N steps", "remesh_dtr": "minimum dt ratio of the created tetrahedra (mass added below)",
    "sc_gamma": "star-convex parameter γ*", "irreversibility": "history (H = max ψ+) or variational (active set)",
    "restore_dist": "restoration distance k (in l) around the crack", "ft_weibull": "Weibull strengths",
    "weibull_m": "Weibull modulus m", "weibull_veff": "effective volume V_eff of the mean strength (m³)",
    "weibull_mode": "random draw per element, or mean only", "weibull_seed": "random seed",
    "cut_criterion": "damage (crest of d) or stress (non-local principal stress, cohesive lips)",
}
SPH_MEANING = {"per_edge": "particles per element edge k (k³ per element)", "hfac": "smoothing length factor h0 / spacing",
               "alpha": "Monaghan artificial viscosity α", "beta": "Monaghan artificial viscosity β",
               "mode": "failed particles: none, pressure (compaction), granular", "K": "bulk modulus (0: material)",
               "G": "shear modulus (0: material)", "B": "granular strength coefficient B", "M": "granular exponent M",
               "shel": "σ_HEL (Pa)", "phel": "P_HEL (Pa)", "qmax": "cap of the granular strength (Pa; 0: none)"}
SPLIT_MEANING = {"reserve": "reserve of new nodes (fraction of the nodes of the part, at least 64)",
                 "contact": "contact between the lips: hard, penalty or none", "mu": "friction between the lips",
                 "Gf": "cohesive release energy of the new lips (J/m²; 0: lips free at once)"}
VUMAT_MEANING = {
    "file": "VUMAT source file (.for, .f, .f90)", "units": "SI or mm (mm-t-s-MPa: conversions at the call)",
    "E": "Young's modulus for the time step and the hourglass (Pa)", "nu": "Poisson's ratio",
    "nstatev": "number of state variables NSTATEV", "delete_sdv": "SDV of the deletion flag (element deleted at 0)",
    "peeq_sdv": "SDV shown as PEEQ", "damage_sdv": "SDV shown as DAMAGE", "eps_max": "unused (0)",
    "props": "list of PROPS", "static_locals": "persistent local variables (implicit SAVE, serial calls)",
    "init_call": "first call at t = 0, dt = 0: keep or skip", "trace_elem": "element traced (0 = none)",
    "trace_calls": "number of traced calls", "debug": "debug build (bounds checks, floating-point traps)",
    "ortho_ref": "optional orthotropic reference stiffness E1...G23", "degrade_file": "separate file of vudegrade",
}


def defaults_chapter() -> str:
    from dataclasses import fields
    p = ["% generated by reference.py", ""]
    ctrl = dict(C.CONTROL_DEFAULTS)
    for f in fields(MD.Control):
        if f.name in ("t_end",):
            continue
        key = {"bulk_viscosity": None, "dt_max": None, "output_interval": None}.get(f.name, f.name)
        if key and key not in ctrl:
            ctrl[key] = f.default
    ctrl.setdefault("restart", False)
    ctrl.setdefault("restart_dt", 0.0)
    p.append(r"\subsection{Job settings (\code{control})}\label{ref:control}")
    p.append(dict_table(ctrl, "Keys of the \\code{control} section of a case and their defaults.", CONTROL_MEANING))
    p.append(r"\subsection{Interactions}\label{ref:interactions}")
    for kind, title in (("tie", "Tie constraint"), ("contact", "Contact pair"), ("general", "General contact"),
                        ("cohesive", "Cohesive interface")):
        mean = COHESIVE_MEANING if kind == "cohesive" else CONTACT_MEANING
        p.append(dict_table(C.INTERACTION_DEFAULTS[kind], f"{title}: keys of an interaction of type "
                            f"\\code{{{kind}}} and their defaults.", mean))
    p.append(choice_table(CO.CRITERIA, "Cohesive initiation criteria (\\code{criterion})."))
    p.append(choice_table(CO.EVOLUTIONS, "Cohesive damage evolutions (\\code{evolution})."))
    p.append(choice_table(MD.COHESIVE_COMPRESSION, "Normal compression of a cohesive interface (\\code{compression})."))
    p.append(choice_table({k: v[0] for k, v in CO.UNITS.items()},
                          "Units of a pasted \\code{*Surface Interaction} block."))
    p.append("Interaction properties gather the behaviour shared by several interactions: kind \\code{contact} "
             "(keys " + ", ".join(code(k) for k in C.PROPERTY_KEYS["contact"]) + ") and kind \\code{cohesive} (all "
             "the cohesive keys above, plus " + code("contact_after") + " and " + code("mu") + ").\n")
    p.append(r"\subsection{Parts: elements, formulation and element controls}\label{ref:parts}")
    p.append(choice_table(MD.HOURGLASS_TYPES, "Hourglass controls (\\code{hourglass\\_type}, part \\code{hourglass.type})."))
    p.append(choice_table(MD.HEX_INTEGRATIONS, "Integration of the hexahedra (part key \\code{integration})."))
    p.append(choice_table(MD.POINT_DELETION, "Deletion rule of the fully integrated elements (part key "
                                             "\\code{point\\_deletion})."))
    p.append(dict_table(MD.SPLIT_DEFAULTS, "Node splitting options (part key \\code{split}).", SPLIT_MEANING))
    rows = [[code(k), str(v[0]), str(v[1])] for k, v in MD.ELEMENT_TYPES.items()]
    p.append(longtable("lll", ["Element", "Solver code", "Nodes"], rows,
                       caption="Element types of the solver model (C3D8 is a C3D8R block with full integration)."))
    p.append(choice_table(C.MODEL_TYPES, "Model types (case key \\code{model\\_type})."))
    p.append(choice_table(C.PLANE_FORMULATIONS, "Formulation of a part of a 2D planar model (part key \\code{plane})."))
    p.append(dict_table(S.SPH_DEFAULTS, "SPH formulation of a part (part key \\code{sph}).", SPH_MEANING))
    p.append(dict_table(S.FAILED_DEFAULTS, "Residual behaviour of the failed SPH particles (\\code{sph.failed}).",
                        SPH_MEANING))
    p.append(r"Geometric erosion (part key \code{erosion}): " + ", ".join(code(k) for k in MD.EROSION_KEYS) +
             r" --- element deleted when its critical step falls below \code{dt\_ratio} times its initial step, "
             r"when $V/V_0$ leaves [\code{jmin}, \code{jmax}], or when the von Mises stress or $|p|$ exceeds "
             r"\code{smax}; 0 disables a criterion. Distortion control: part key \code{distortion} (ratio $r$).")
    p.append(r"\subsection{Phase-field fracture}\label{ref:phasefield}")
    p.append(dict_table(MD.PHASE_FIELD_DEFAULTS, "Keys of the part section \\code{phase\\_field} and their defaults.",
                        PF_MEANING))
    for d, cap in ((MD.PF_MODELS, "model"), (MD.PF_SPLITS, "split"), (MD.PF_SOFTENING, "softening"),
                   (MD.PF_CZM_DRIVING, "czm\\_driving"), (MD.PF_DRIVING, "driving"),
                   (MD.PF_DEGRADATION, "degradation"), (MD.PF_IRREVERSIBILITY, "irreversibility"),
                   (MD.PF_FRACTURE, "fracture"), (MD.PF_AFTER_CUT, "after\\_cut"),
                   (MD.PF_CUT_CRITERIA, "cut\\_criterion"), (MD.PF_WEIBULL_MODES, "weibull\\_mode")):
        p.append(choice_table(d, f"Phase-field option \\code{{{cap}}}."))
    p.append(dict_table(MD.PHASE_FIELD_SOLVER, "Solver of the damage field (tolerance, iterations, update period)."))
    p.append(r"\subsection{User materials}\label{ref:vumatdefaults}")
    p.append(dict_table(M.VUMAT_DEFAULTS, "Keys of the \\code{vumat} section of a user material.", VUMAT_MEANING))
    p.append(r"\subsection{Geometry and meshing}\label{ref:meshing}")
    rows = [[code(k), tex(v["label"]), ", ".join(v["dims"]),
             ", ".join(f"{code(a)} = {num(b)}" for a, b in v["params"].items())] for k, v in C.MESH_GENERATORS.items()]
    p.append(longtable("p{2.6cm}p{4.2cm}p{1.3cm}p{6.1cm}", ["Generator", "Description", "Models", "Parameters"], rows,
                       caption="Mesh generators (source \\code{generator})."))
    p.append(choice_table(C.MESH_TYPES, "Mesh types of the sketched parts and generators."))
    p.append(choice_table(RM.METHODS, "Remeshing methods of imported meshes."))
    p.append(choice_table({k: f"{v[0]}: {v[1]}" for k, v in CP.LAYUPS.items()}, "Predefined lay-ups of the laminates."))
    p.append(choice_table(CP.FRAMES, "Frames of the plies of a laminate."))
    p.append(r"\subsection{Conditions, loads and sets}\label{ref:conditions}")
    p.append(choice_table({k: v[0] for k, v in C.BC_KINDS.items()}, "Boundary condition types (\\code{kind})."))
    p.append(longtable("p{3.4cm}p{11.4cm}", ["Kind", "Definition"],
                       [[code(k), tex({"force": "concentrated force: vector, distribution total or per_node",
                                       "moment": "couple of forces about the centre of the selection",
                                       "pressure": "follower pressure on a surface (positive inwards)",
                                       "traction": "surface traction of given direction",
                                       "gravity": "body acceleration (m/s²) on the selection"}[k])]
                        for k in C.LOAD_KINDS], caption="Load kinds (\\code{loads[].kind})."))
    p.append(choice_table(L.SPATIAL_MAPPINGS, "Spatial amplitudes of the surface loads (\\code{mapping})."))
    fn = {"sin, cos, tan, exp, log, sqrt, abs, tanh, arctan": "usual functions of numpy",
          "minimum(a, b), maximum(a, b), where(c, a, b)": "element-wise minimum / maximum, conditional",
          "pi, e": "constants", "step(t, t0)": "0 before t0, 1 after",
          "ramp(t, t0, t1)": "linear ramp from 0 at t0 to 1 at t1", "smooth(t, t0, t1)":
          "quintic smooth step 0 → 1 (zero slope and curvature at both ends)",
          "tri(t, t0, t1, t2)": "triangle 0 → 1 → 0"}
    p.append(longtable("p{5.4cm}p{9.4cm}", ["Function", "Meaning"], [[code(k), tex(v)] for k, v in fn.items()],
                       caption=f"Functions of the analytical amplitudes (expressions of t, sampled on "
                               f"{L.N_SAMPLES} points)."))
    p.append(choice_table(ST.REDUCTIONS, "Reductions of the set histories."))
    p.append(choice_table(ST.CRITERIA, "Criteria of the sets created from the results."))
    p.append(choice_table(ST.FRAME_MODES, "Frames considered by a criterion."))
    p.append(r"\subsection{Output fields}\label{ref:outputs}")
    rows = [[code(k), str(b), tex(lab)] for k, (b, lab) in MD.OUTPUT_FIELDS.items()]
    p.append(longtable("p{2.2cm}p{1.2cm}p{11.4cm}", ["Key", "Bit", "Field"], rows,
                       caption="Output fields written by the solver (bit of the output mask); U and STATUS are "
                               "always written.", label="tab:outfields"))
    rows = [[code(k), tex(v[0]), ", ".join(v[1])] for k, v in MD.OUTPUT_GROUPS.items()]
    p.append(longtable("p{2.2cm}p{5.4cm}p{7.2cm}", ["Group", "Label", "Sub-fields"], rows,
                       caption="Groups of output fields (older cases and the interface)."))
    return "\n".join(p)


def console_chapter() -> str:
    pa = CS.parser()
    rows = []
    for g in pa._action_groups:
        acts = [a for a in g._group_actions if a.dest != "help"]
        if not acts:
            continue
        title = g.title if g.title not in ("positional arguments", "options") else "general"
        rows.append([rf"\multicolumn{{2}}{{l}}{{\textbf{{{tex(title)}}}}}"])
        for a in acts:
            names = ", ".join(a.option_strings) or a.dest
            if a.metavar:
                names += " " + a.metavar
            rows.append([code(names), tex(a.help or "")])
    return "% generated by reference.py\n" + longtable("p{4.9cm}p{8.9cm}", ["Option", "Effect"], rows,
                                                        caption="Options of \\code{cobra\\_job.py}.",
                                                        label="tab:console")


# ---------------------------------------------------------------------------------------------- tests
TESTS = {
    "test_2d.py": "2D plane strain (CPE), plane stress (CPS) and axisymmetric (CAX) elements, 3 and 4 nodes, reduced "
                  "(hourglass) or full 2 × 2 integration: patch tests, 2D impact against 3D, Taylor bar CAX4R "
                  "against C3D8R, cohesive interface, phase-field.",
    "test_assembly.py": "Assembly tools: translations, rotations, face to face, snap, interpenetration check.",
    "test_axisym_convert.py": "Conversion of a 3D model into a 2D axisymmetric model: quarter cylinder (factor "
                              "2π/D = 4 on the concentrated forces, impact identical to 3D), revolved sketch, "
                              "non-axisymmetric part, automatic axis, radial hole, overlaps, part inside another.",
    "test_batchmesh.py": "Batch meshing of fragments: trimmed voxels, separation of overlapping fragments, closed "
                         "voids, outputs (.npz, .inp), parts of the model.",
    "test_bc_amplitude.py": "Prescribed velocities with a time amplitude: v(t) = value × a(t), restart in the "
                            "middle of the plateau, rigid part, import of *Boundary, type=VELOCITY, amplitude=.",
    "test_bc_coupling.py": "Displacement / rotation conditions (rigid coupling) and spatial amplitude of surface "
                           "loads.",
    "test_c3d8.py": "Fully integrated hexahedra (C3D8, selective B-bar): model records, import, patch test, wave, "
                    "stiff hourglass mode, period of a cantilever against a numpy reference.",
    "test_cad_retry.py": "CAD meshing: fallback strategies of Gmsh tried in order, clear message, bounding-box "
                         "display of a geometry that cannot be triangulated.",
    "test_cohesive.py": "Cohesive interfaces: parsing of a *Surface Interaction block, energies dissipated in "
                        "modes I, II and mixed (BK), MAXS / QUADS, displacement evolution, orientation of the "
                        "master face, hard compression, pressure sensitivity μp, orphan nodes.",
    "test_cohesive_adv.py": "Advanced cohesive options: stiffness from the adjacent elements (isotropic, "
                            "orthotropic, Richeton, VUMAT SDVs), energy conserved, rate-dependent strengths and "
                            "energies, restart.",
    "test_composite.py": "Laminates: lay-ups, composite frame, ply axes, stresses against the rotated orthotropic "
                         "stiffness, global / local / non-orthonormal frames, VUMAT.",
    "test_console.py": "Console mode: options applied to the case, input files, solver environment, clean stop "
                       "on Ctrl+C (fake solver).",
    "test_contact.py": "Tie, hard and penalty contact, friction, initial overlaps, initial temperature, symmetry "
                       "corner.",
    "test_contact_fields.py": "Post-processing fields EVDOT, CPRESS, COPEN, CSLIP.",
    "test_cooperative.py": "Cooperative yield of amorphous polymers (Richeton) with softening M(εp) and the "
                           "hyperelastic network in parallel (Gent N(T), Yeoh, Gent, Arruda-Boyce, Ogden, table).",
    "test_diagnostics.py": "Diagnostic messages: block / part and SDVs of a diverging VUMAT, critical element "
                           "when the time step collapses.",
    "test_effwave.py": "Effective wave modulus of the user materials (critical step).",
    "test_eltest.py": "Single-element tests of every built-in law against the theoretical response.",
    "test_erosion_geo.py": "Geometric erosion (critical step, V/V0, maximum stress) and contact of deeply "
                           "penetrated nodes.",
    "test_failure.py": "Johnson-Cook failure (erosion) and persistent material library.",
    "test_features.py": "Pockets and datum planes of sketched parts: exact volumes, swept meshing.",
    "test_geometry_display.py": "Parts not meshed: geometry surface for display, meshing at run time.",
    "test_gui_logic.py": "Logic of the interface without Qt: cases, parts, materials, selections, fields.",
    "test_help.py": "Consistency of the contextual help.",
    "test_hg_softening.py": "Tangent hourglass stiffness and distortion control with a softening law.",
    "test_hourglass.py": "Viscous, stiffness, combined and enhanced hourglass; erosion safeguards (ε_max, volume).",
    "test_inp_assembly.py": "Import of an assembly .inp: instances, ply orientations, split by material.",
    "test_inp_conditions.py": "Import of the conditions of an .inp: *Boundary, *Initial Conditions, *Cload, "
                              "*Dsload, *Dload, *Amplitude.",
    "test_inp_export.py": "Export of the meshed model as .inp (SI and mm-t-s-MPa), read back by the import; 2D "
                          "and axisymmetric models.",
    "test_inp_interactions.py": "Import of the interactions of an .inp: surfaces, contact pairs with cohesive "
                                "property, tie, general contact.",
    "test_inp_materials.py": "Import of the materials of an .inp (units converted): elasticity, hyperelasticity, "
                             "plasticity, rate, EOS, failure, user materials.",
    "test_interaction_props.py": "Interaction properties, import, group edit (behaviour copied to the selection, "
                                 "common material of several parts).",
    "test_jobqueue.py": "Job queue: order, statuses, persistence, distinct folders.",
    "test_journal.py": "Journal (.rpy): differences of the case recorded and replayed.",
    "test_kinematic_fields.py": "Accelerations and contact forces in the results (A, CFORCE).",
    "test_loads.py": "Pressure, forces, amplitudes, work of the prescribed velocities, self-contact.",
    "test_loads_extra.py": "Gravity, surface traction, moment.",
    "test_mesh_modes.py": "Bias, Winslow smoothing, local refinement, medial axis, voxels, fibre-aligned mesh, "
                          "sweep along a path, plies remeshed along their fibres.",
    "test_mesh_output.py": "Distortion control, fixed-interval outputs, unstructured meshes.",
    "test_mesh_seeds.py": "Divisions per direction and line seeds.",
    "test_meshcheck.py": "Mesh analysis: quality, stable time step, topology, overlaps, mass.",
    "test_meshkern.py": "Compiled meshing kernels identical to the numpy fallback.",
    "test_node_split.py": "Node splitting of fully integrated elements (C3D8, CPS4 / CPE4).",
    "test_orientation.py": "Material orientation from the skeleton line.",
    "test_ortho_ref.py": "Orthotropic reference stiffness of the user materials.",
    "test_ortho_wave.py": "Plane wave through the thickness of an orthotropic ply (bulk viscosity on M(n)).",
    "test_outputs.py": "Selection of the output fields (mask), reduced file.",
    "test_partition.py": "Partitions of sketch profiles and Smart partition.",
    "test_pf_czm.py": "Phase-field: spectral split and PF-CZM.",
    "test_pf_remesh.py": "Phase-field fracture by local remeshing (3D).",
    "test_pf_remesh_2d.py": "Phase-field fracture by local remeshing in 2D (CPE, CPS, CAX).",
    "test_pf_stress_cut.py": "Insertion on non-local principal stress with cohesive lips.",
    "test_pf_user.py": "Phase-field driven by the user material (driving energy SDV, vudegrade).",
    "test_phasefield.py": "Phase-field AT1 / AT2 solved implicitly, coupled to the explicit scheme.",
    "test_point_deletion.py": "Deletion rule of the C3D8 (first point / all points).",
    "test_presets.py": "Material library: completeness, admissibility, sources, JH-2 consistency, polymer EOS, "
                       "one single-element test per family.",
    "test_randmesh.py": "Random unstructured meshing without Gmsh.",
    "test_remesh.py": "Remeshing of an imported mesh (voxels, Delaunay, Gmsh).",
    "test_restart.py": "Restart: run stopped at T/2 and continued equals the direct run (erosion, general contact, "
                       "cohesive interface, set history); stop request.",
    "test_richeton.py": "Richeton modulus E(T, ε̇) of amorphous polymers.",
    "test_rigid.py": "Rigid bodies: exact rigid motion, momentum and angular momentum, impact, fixed rigid block.",
    "test_set_outputs.py": "Output fields per set (sethist.bin), fast histories of large sets.",
    "test_sets.py": "Node and element sets: evaluation, storage, time histories, export.",
    "test_sketch.py": "Sketch geometries: profiles, extrusion, revolution, structured / random / free meshes, editor.",
    "test_sketch_holes.py": "Structured meshes of profiles with holes (O-grids).",
    "test_smart_partition.py": "Smart partition on varied profiles and parts with pockets.",
    "test_solver.py": "Complete solver: plane wave in hexahedra and tetrahedra, rigid translation.",
    "test_sph.py": "SPH particles: conversion, objectivity, impact on a finite element plate, VUMAT with deletion.",
    "test_sph_failed.py": "Failed SPH particles: compaction and granular behaviour.",
    "test_suppress.py": "Disabled model items kept in the case, ignored by the analysis.",
    "test_surface_io.py": "Reading of STL, PLY, VTK and VTU surfaces.",
    "test_surface_pick.py": "Picking of geometric surfaces bounded by sharp edges.",
    "test_sweep.py": "Swept hexahedral meshing of CAD volumes (synthetic descriptions).",
    "test_vumat.py": "User materials against the built-in law, deletion SDV, Mie-Grüneisen EOS.",
    "test_vumat_debug.py": "Debug build of a VUMAT: faulty line, SDV out of bounds, history of the critical element.",
    "test_vumat_multi.py": "Several VUMAT files in one job: generated dispatcher, homonyms renamed.",
    "test_vumat_scan.py": "Analysis of the PROPS of a VUMAT.",
    "test_xyplot.py": "X/Y curves of the results.",
}


def tests_chapter() -> str:
    rows = []
    total = 0
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        t = ast.parse(f.read_text(encoding="utf-8"))
        n = sum(1 for x in t.body if isinstance(x, ast.FunctionDef) and x.name.startswith("test"))
        total += n
        rows.append([code(f.name), str(n), tex(TESTS.get(f.name, "---"))])
    return ("% generated by reference.py\n" +
            longtable("p{4.0cm}p{0.8cm}p{9.7cm}", ["Module", "Tests", "Content"], rows,
                      caption=f"Modules of the Python test suite ({len(rows)} modules, {total} test functions).",
                      label="tab:tests"))


if __name__ == "__main__":
    files = {"_ref_materials.tex": materials_catalogue(), "_ref_families.tex": families_matrix(),
             "_ref_library.tex": library(), "_ref_defaults.tex": defaults_chapter(),
             "_ref_console.tex": console_chapter(), "_ref_tests.tex": tests_chapter()}
    for name, txt in files.items():
        (OUT / name).write_text(txt + "\n", encoding="utf-8")
        print(name, len(txt))

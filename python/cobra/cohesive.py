"""Cohesive interfaces (delamination): parameters, and reading of a *Surface Interaction block (.inp).

Correspondence with an .inp file (surface-based cohesive behaviour):
    *Surface Interaction, name=...
    *Surface Behavior, pressure-overclosure=HARD       -> hard contact after failure (contact_after)
    *Cohesive Behavior                                  -> Knn, Kss, Ktt (stiffnesses per unit area)
     26100, 8770, 8770
    *Damage Initiation, criterion=MAXS | QUADS          -> tn0, ts0, tt0 (initiation stresses)
     50, 30, 30
    *Damage Evolution, type=ENERGY, mixed mode behavior=BK, power=1.   -> GnC, GsC, GtC; eta = power
     9.8, 0.372, 0.372
    (type=DISPLACEMENT: effective displacement at failure; without "mixed mode behavior": a single Gc)

Units of the .inp: SI (m, Pa, J/m2) or mm-t-s-MPa (stiffnesses in N/mm3 = MPa/mm, stresses in MPa, energies
in N/mm = mJ/mm2), converted to SI.
"""
from __future__ import annotations

import re

from .model import COHESIVE_DEFAULTS

UNITS = {"si": ("SI (m, Pa, J/m²)", 1.0, 1.0, 1.0, 1.0),
         "mm": ("mm-t-s-MPa (K in N/mm³, t in MPa, G in N/mm)", 1e9, 1e6, 1e3, 1e-3)}
CRITERIA = {"maxs": "MAXS: maximum nominal stress", "quads": "QUADS: quadratic criterion",
            "none": "None (elastic interface, no damage)"}
EVOLUTIONS = {"bk": "Energy, Benzeggagh-Kenane (BK) mixed mode", "independent": "Energy, mode-independent",
              "displacement": "Displacement at failure"}


def _numbers(line):
    """Numbers of a data line of an .inp keyword (comma or space separated)."""
    return [float(x) for x in re.split(r"[,\s]+", line.strip()) if x]


def parse_inp(text: str, units: str = "mm") -> dict:
    """SI parameters of a *Surface Interaction block pasted from an .inp file.

    units: "mm" (mm-t-s-MPa) or "si". Returns the cohesive parameters completed with COHESIVE_DEFAULTS;
    raises ValueError for an unsupported criterion or mixed-mode law, or when *Cohesive Behavior is missing.
    """
    _, fk, fs, fg, fl = UNITS[units]
    out = {"criterion": "none", "contact_after": False}
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("**")]
    i = 0
    while i < len(lines):
        ln = lines[i]
        low = ln.lower().replace(" ", "")
        data = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith("*"):
            data += _numbers(lines[j]); j += 1
        if low.startswith("*surfaceinteraction"):
            m = re.search(r"name\s*=\s*([^,]+)", ln, re.I)
            if m:
                out["name"] = m.group(1).strip()
        elif low.startswith("*surfacebehavior"):
            if "pressure-overclosure=hard" in low or "pressure-overclosure" not in low:
                out["contact_after"] = True
        elif low.startswith("*cohesivebehavior"):
            if not data:
                raise ValueError("*Cohesive Behavior: stiffnesses missing (default stiffnesses not supported)")
            k = data + [data[-1]] * (3 - len(data))
            out.update(kn=k[0] * fk, ks=k[1] * fk, kt=k[2] * fk)
        elif low.startswith("*damageinitiation"):
            m = re.search(r"criterion=(\w+)", low)
            crit = (m.group(1) if m else "maxs").lower()
            if crit not in ("maxs", "quads"):
                raise ValueError(f"*Damage Initiation: criterion {crit.upper()} not supported (MAXS or QUADS)")
            if len(data) < 3:
                raise ValueError("*Damage Initiation: three stresses expected (tn0, ts0, tt0)")
            out.update(criterion=crit, tn0=data[0] * fs, ts0=data[1] * fs, tt0=data[2] * fs)
        elif low.startswith("*damageevolution"):
            m = re.search(r"type=(\w+)", low)
            typ = (m.group(1) if m else "energy").lower()
            if typ == "displacement":
                out.update(evolution="displacement", dfail=data[0] * fl)
            else:
                mm = re.search(r"mixedmodebehavior=(\w+)", low)
                mix = (mm.group(1) if mm else "").lower()
                pw = re.search(r"power=([0-9.eE+-]+)", low)
                if mix == "bk":
                    g = data + [data[-1]] * (3 - len(data))
                    out.update(evolution="bk", gn=g[0] * fg, gs=g[1] * fg, gt=g[2] * fg,
                               eta=float(pw.group(1)) if pw else 1.0)
                elif mix in ("", "modeindependent"):
                    out.update(evolution="independent", gn=data[0] * fg, gs=data[0] * fg, gt=data[0] * fg)
                else:
                    raise ValueError(f"*Damage Evolution: mixed-mode behaviour {mix.upper()} not supported (BK)")
        i = j
    if "kn" not in out:
        raise ValueError("block without *Cohesive Behavior")
    return {**COHESIVE_DEFAULTS, **out}


def describe(p: dict) -> str:
    """One-line summary of cohesive parameters (stiffnesses, initiation criterion, fracture energies)."""
    if p.get("k_elements"):
        s = f"K = moduli of the adjacent elements / {float(p.get('k_thickness', 0.0)):.3g} m"
        if any(int(x) > 0 for x in (p.get("k_sdv") or [])):
            s += " (VUMAT SDVs " + "/".join(str(int(x)) for x in p["k_sdv"]) + ")"
    else:
        s = f"K = {p['kn']:.3g} / {p['ks']:.3g} / {p['kt']:.3g} Pa/m"
    if p.get("criterion", "maxs") != "none":
        s += f", {p['criterion'].upper()} t0 = {p['tn0'] / 1e6:.4g} / {p['ts0'] / 1e6:.4g} / {p['tt0'] / 1e6:.4g} MPa"
        if float(p.get("mu_p", 0.0)) > 0:
            s += f" (shear + {float(p['mu_p']):g} × compression" + (
                ", shear energy × ratio²)" if p.get("mu_p_energy") else ")")
        if p.get("evolution") == "displacement":
            s += f", δf = {p['dfail']:.3g} m"
        elif p.get("evolution") == "independent":
            s += f", Gc = {p['gn']:.4g} J/m²"
        else:
            s += f", BK Gc = {p['gn']:.4g} / {p['gs']:.4g} / {p['gt']:.4g} J/m², η = {p['eta']:g}"
        if p.get("rate_dep"):
            s += (f", rate-dependent t0 (Ct = {float(p.get('rate_ct', 0)):g}) and G (CG = "
                  f"{float(p.get('rate_cg', 0)):g}) above {float(p.get('rate_ref', 1e-3)):.3g} m/s")
    return s

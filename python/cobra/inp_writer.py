"""Export of the assembled, meshed case to an .inp keyword input file (explicit dynamics).

Structure (one *Part per Cobra part, one *Instance per part at the identity, sets and surfaces in the assembly):
  - *Node / *Element (C3D8R, C3D8 for full integration, C3D4, CPE*, CPS*, CAX*; SPH particles: PC3D), *Elset and
    *Solid Section per material (thickness of the planar parts), material orientations of the composites as a
    *Distribution of element orientations (*Orientation);
  - *Material: density, elasticity (isotropic, engineering constants, hyperelastic Neo-Hooke / Mooney-Rivlin / Yeoh /
    Arruda-Boyce / Ogden), plasticity (tabular, Johnson-Cook with its thermal softening), rate dependence (Johnson-
    Cook, Cowper-Symonds), specific heat and inelastic heat fraction, Us-Up equation of state, damage initiation
    (Johnson-Cook, ductile, maximum principal stress, Hashin) with element deletion; user materials (*User
    Material, *Depvar with the deletion variable); a model that has no keyword equivalent is reported;
  - *Amplitude (tabulated), *Initial Conditions (velocity, temperature);
  - *Step / *Dynamic, Explicit (adiabatic when the plastic heating is on), *Bulk Viscosity;
  - *Boundary (ENCASTRE, PINNED, XSYMM..., type=VELOCITY with amplitude), *Cload, *Dsload (pressure, element-based
    surfaces), *Dload GRAV;
  - interactions: *Tie (surfaces = exterior faces of the two parts), contact (*Contact with *Contact Inclusions
    of the pairs, or ALL EXTERIOR for the general contact, *Surface Interaction with *Friction), cohesive interfaces
    (*Surface Interaction with *Cohesive Behavior, *Damage Initiation MAXS / QUADS, *Damage Evolution ENERGY BK,
    *Contact Pair);
  - *Output requests (field: frames of the case; history: energies).
Units: SI (m, kg, s, Pa, N) or mm-t-s-MPa (lengths x 1e3, stresses / 1e6, densities / 1e12, velocities x 1e3,
energies in mJ). The VUMAT constants are written as given (in the units of the VUMAT).
"""
from __future__ import annotations

import re

import numpy as np

from .interactions import HEX_FACES, TET_FACES

QUAD_E = [(0, 1), (1, 2), (2, 3), (3, 0)]
TRI_E = [(0, 1), (1, 2), (2, 0)]


class _Units:
    """Scale factors of the exported quantities."""

    def __init__(self, units):
        mm = units == "mm"
        self.L = 1e3 if mm else 1.0
        self.S = 1e-6 if mm else 1.0
        self.rho = 1e-12 if mm else 1.0
        self.V = 1e3 if mm else 1.0
        self.F = 1.0
        self.cp = 1e6 if mm else 1.0        # J/(kg K) -> mJ/(t K)
        self.A = 1e3 if mm else 1.0        # accelerations m/s2 -> mm/s2
        self.G = 1e-3 if mm else 1.0       # energies per area J/m2 -> mJ/mm2 (N/mm)
        self.K = 1e-9 if mm else 1.0       # stiffness per area Pa/m -> MPa/mm
        self.name = units


def _nm(s):
    """Name valid in the keyword format (letters, digits, _ and -, starting with a letter)."""
    s = re.sub(r"[^A-Za-z0-9_\-]", "_", str(s)).strip("_") or "X"
    return s if s[0].isalpha() else "P_" + s


def _lines(vals, per=8, fmt="{:.10g}"):
    """Values in lines of at most `per` values."""
    vals = list(vals)
    return "\n".join(", ".join(fmt.format(v) for v in vals[i:i + per]) for i in range(0, len(vals), per))


def _ids(ids, per=16):
    """Integer ids in lines of 16."""
    return _lines([int(i) for i in ids], per, "{:d}")


def _etype(et, part, warns=None):
    """Element type of the keyword file for a Cobra block type (types of the explicit element library: the
    fully integrated 2D quadrangles CPE4 / CPS4 / CAX4 do not exist there and are written reduced)."""
    full = part.get("integration") == "full"
    if et == "C3D8R" and full:
        return "C3D8"
    if et in ("CPE4", "CPS4", "CAX4") or (et in ("CPE4R", "CPS4R", "CAX4R") and full):
        if warns is not None:
            warns.append(f"part {part.get('name', '')}: fully integrated {et.rstrip('R')} not available in explicit "
                         f"dynamics: written as {et.rstrip('R')}R")
        return et.rstrip("R") + "R"
    if et == "SPH":
        return "PC3D"
    if et == "hybrid":
        return "C3D8R"
    return et


def _faces_of(et):
    """Local faces (S1, S2, ...) of an element type as node index tuples."""
    if et in ("C3D8R", "C3D8"):
        return [tuple(f) for f in HEX_FACES]
    if et == "C3D4":
        return [tuple(f) for f in TET_FACES]
    if et.startswith(("CPE", "CPS", "CAX")):
        return QUAD_E if et.endswith(("4R", "4")) else TRI_E
    return []


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def _material(name, mat, u: _Units, warns):
    """Keyword lines of a material."""
    out = [f"*Material, name={_nm(name)}", "*Density", f"{float(mat.get('rho', 1000.0)) * u.rho:.10g},"]
    if mat.get("family") == "user" or "vumat" in mat:
        v = mat.get("vumat", {})
        props = list(v.get("props", []))
        if (v.get("units", "SI") == "mm") != (u.name == "mm"):
            warns.append(f"material {name}: VUMAT constants written as given ({v.get('units', 'SI')} units) while "
                         f"the file is in {u.name} units: to be checked")
        nst = int(v.get("nstatev", 0))
        dl = int(v.get("delete_sdv", 0))
        out += ["*Depvar" + (f", delete={dl}" if dl > 0 else ""), f"{max(nst, 1)},"]
        out += [f"*User Material, constants={len(props)}", _lines(props) if props else ""]
        return [ln for ln in out if ln != ""]
    p = lambda cat: (mat.get(cat) or {}).get("params", {})
    m = lambda cat: (mat.get(cat) or {}).get("model", "none")
    el = m("elasticity")
    pe = p("elasticity")
    if el in ("isotropic", "richeton"):
        E = pe.get("E", pe.get("E0", 0.0))
        out += ["*Elastic", f"{E * u.S:.10g}, {pe.get('nu', 0.3):.10g}"]
        if el == "richeton":
            warns.append(f"material {name}: Richeton modulus exported as its reference value E")
    elif el == "orthotropic":
        k = ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13", "G23")
        vals = [pe[c] * (u.S if c[0] in "EG" else 1.0) for c in k]
        out += ["*Elastic, type=ENGINEERING CONSTANTS", _lines(vals)]
    elif el in ("neo_hooke", "mooney_rivlin", "yeoh", "arruda_boyce", "ogden2", "ogden3"):
        K = pe.get("K", 1e9)
        D1 = 2.0 / (K * u.S) if K > 0 else 0.0
        if el == "neo_hooke":
            out += ["*Hyperelastic, NEO HOOKE", f"{pe['mu'] / 2 * u.S:.10g}, {D1:.10g}"]
        elif el == "mooney_rivlin":
            out += ["*Hyperelastic, MOONEY-RIVLIN", f"{pe['C10'] * u.S:.10g}, {pe['C01'] * u.S:.10g}, {D1:.10g}"]
        elif el == "yeoh":
            out += ["*Hyperelastic, YEOH",
                    f"{pe['C10'] * u.S:.10g}, {pe['C20'] * u.S:.10g}, {pe['C30'] * u.S:.10g}, {D1:.10g}, 0., 0."]
        elif el == "arruda_boyce":
            out += ["*Hyperelastic, ARRUDA-BOYCE", f"{pe['mu'] * u.S:.10g}, {pe['lambda_m']:.10g}, {D1:.10g}"]
        else:
            n = 2 if el == "ogden2" else 3
            terms = []
            for i in range(1, n + 1):
                terms += [pe.get(f"mu{i}", 0.0) * u.S, pe.get(f"alpha{i}", 1.0)]
            out += [f"*Hyperelastic, OGDEN, N={n}", _lines(terms + [D1] + [0.0] * (n - 1))]
    else:
        warns.append(f"material {name}: elasticity '{el}' has no keyword equivalent (isotropic E, ν written)")
        out += ["*Elastic", f"{pe.get('E', 1e9) * u.S:.10g}, {pe.get('nu', 0.3):.10g}"]
    hd, ph = m("hardening"), p("hardening")
    sf, ps = m("softening"), p("softening")
    if hd == "ludwik" and sf == "johnson_cook":
        out += ["*Plastic, hardening=JOHNSON COOK",
                (f"{ph['A'] * u.S:.10g}, {ph['B'] * u.S:.10g}, {ph['n']:.10g}, {ps.get('m', 1.0):.10g}, "
                 f"{ps.get('Tmelt', 1800.0):.10g}, {ps.get('Tref', 293.0):.10g}")]
    elif hd in ("perfect", "linear", "ludwik", "voce", "tabular"):
        if hd == "perfect":
            rows = [(ph["sy0"], 0.0)]
        elif hd == "tabular":
            rows = [(s, e) for e, s in ph.get("table", [])]
        else:
            ep = np.r_[0.0, np.geomspace(1e-4, 2.0, 40)]
            if hd == "linear":
                sy = ph["sy0"] + ph["H"] * ep
            elif hd == "ludwik":
                sy = ph["A"] + ph["B"] * ep ** ph["n"]
            else:
                sy = ph.get("sy0", 0.0) + ph.get("Q", 0.0) * (1 - np.exp(-ph.get("b", 0.0) * ep))
                if "Q" not in ph:
                    warns.append(f"material {name}: Voce hardening parameters not recognised")
            rows = list(zip(sy, ep))
        out += ["*Plastic"] + [f"{s * u.S:.10g}, {e:.10g}" for s, e in rows]
        if sf not in ("none", None):
            warns.append(f"material {name}: thermal softening '{sf}' not exported (only with Johnson-Cook "
                         "hardening)")
    elif hd not in ("none", None):
        warns.append(f"material {name}: hardening '{hd}' has no keyword equivalent, not exported")
    rt, pr = m("rate"), p("rate")
    if rt == "johnson_cook":
        out += ["*Rate Dependent, type=JOHNSON COOK", f"{pr['C']:.10g}, {pr.get('epsdot0', 1.0):.10g}"]
    elif rt == "cowper_symonds":
        out += ["*Rate Dependent, type=POWER LAW", f"{pr['D']:.10g}, {pr['p']:.10g}"]
    elif rt not in ("none", None):
        warns.append(f"material {name}: rate dependence '{rt}' not exported")
    if m("heating") == "adiabatic":
        out += ["*Specific Heat", f"{p('heating')['Cp'] * u.cp:.10g},",
                "*Inelastic Heat Fraction", f"{p('heating').get('chi', 0.9):.10g},"]
    if m("eos") == "gruneisen":
        q = p("eos")
        out += ["*Eos, type=USUP", f"{q['C0'] * u.V:.10g}, {q['S1']:.10g}, {q.get('gamma0', 0.0):.10g}"]
        if q.get("S2", 0.0) or q.get("S3", 0.0):
            warns.append(f"material {name}: Grüneisen S2, S3 not exported (linear Us-Up)")
    elif m("eos") not in ("none", None):
        warns.append(f"material {name}: equation of state '{m('eos')}' not exported")
    fl, pf = m("failure"), p("failure")
    if fl != "none" and fl is not None:
        if fl == "johnson_cook":
            out += ["*Damage Initiation, criterion=JOHNSON COOK",
                    _lines([pf["D1"], pf["D2"], pf["D3"], pf["D4"], pf["D5"], pf.get("Tmelt", 1800.0),
                            pf.get("Tref", 293.0), pf.get("epsdot0", 1.0)])]
        elif fl == "peeq":
            out += ["*Damage Initiation, criterion=DUCTILE", f"{pf['eps_f']:.10g}, 0., 0."]
        elif fl == "principal_stress":
            out += ["*Damage Initiation, criterion=MAXPS", f"{pf['sigma_t'] * u.S:.10g},"]
        elif fl == "hashin":
            out += ["*Damage Initiation, criterion=HASHIN",
                    _lines([pf[k] * u.S for k in ("Xt", "Xc", "Yt", "Yc", "S12", "S23")])]
        else:
            warns.append(f"material {name}: failure '{fl}' not exported")
            return out
        out += ["*Damage Evolution, type=DISPLACEMENT", "0.,"]
    return out


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def export_inp(case: dict, mesh, path, units: str = "SI"):
    """Write the assembled, meshed case (mesh: MeshData of build_mesh, parts meshed) to the keyword file path.
    units: "SI" or "mm" (mm-t-s-MPa). Returns the list of messages (what could not be exported)."""
    from .case import is_enabled, select_nodes
    from .loads import amplitude_table, surface_faces
    u = _Units(units)
    warns = []
    parts = {p["name"]: p for p in case.get("parts", []) if is_enabled(p)}
    X = mesh.nodes * u.L
    two_d = case.get("model_type", "3D") != "3D"
    nd = 2 if two_d else 3
    # ---- parts: local numbering
    pinfo = {}                                   # name -> (inst, global node ids, local id of global (dict arr))
    space = {"3D": "3D", "2D": "2D planar", "AXI": "2D axisymmetric (x = radius, y = axis of revolution)"}.get(
        case.get("model_type", "3D"), "3D")
    lines = ["*Heading", f"** {case.get('name', 'model')} exported by Cobra ({u.name} units)",
             f"** Model space: {space}" + ("; axisymmetric: forces, masses and energies of the full 360 deg body"
                                          if case.get("model_type") == "AXI" else ""),
             "*Preprint, echo=NO, model=NO, history=NO, contact=NO"]
    eid_of = {}                                  # (block, element) -> (part, local element id)
    for name, part in parts.items():
        bl = [b for b, bp in enumerate(mesh.block_parts) if bp == name]
        if not bl:
            continue
        if any(mesh.blocks[b][0] == "SURF" for b in bl):
            warns.append(f"part {name}: not meshed (geometry only): not exported")
            continue
        used = np.unique(np.concatenate([np.asarray(mesh.blocks[b][1]).ravel() for b in bl]))
        used = used[used >= 0]
        loc = np.full(mesh.nnode, -1, np.int64)
        loc[used] = np.arange(1, used.size + 1)
        pn = _nm(name)
        inst = pn + "-1"
        pinfo[name] = (inst, used, loc)
        lines += [f"*Part, name={pn}", "*Node"]
        if two_d:
            lines += [f"{i + 1:d}, {x:.12g}, {y:.12g}" for i, (x, y, _z) in enumerate(X[used])]
        else:
            lines += [f"{i + 1:d}, {x:.12g}, {y:.12g}, {z:.12g}" for i, (x, y, z) in enumerate(X[used])]
        e0 = 0
        secs = {}
        ori = []
        for b in bl:
            et, conn = mesh.blocks[b]
            conn = np.asarray(conn)
            et2 = _etype(et, part, warns)
            ids = np.arange(e0 + 1, e0 + conn.shape[0] + 1)
            lines.append(f"*Element, type={et2}")
            lines += [f"{i:d}, " + ", ".join(str(int(loc[n])) for n in row) for i, row in zip(ids, conn)]
            for k in range(conn.shape[0]):
                eid_of[(b, k)] = (name, int(ids[k]))
            mat = mesh.block_materials[b] or part.get("material", "")
            secs.setdefault(mat, []).append(ids)
            ax = mesh.block_axes[b] if b < len(mesh.block_axes) else None
            if isinstance(ax, np.ndarray):
                ori.append((ids, ax))
            e0 += conn.shape[0]
        lines += [f"*Elset, elset={pn}_ALL, generate", f"1, {e0}, 1"]
        if ori:
            lines += [f"*Distribution Table, name={pn}_ORI_T", "coord3d, coord3d",
                      f"*Distribution, name={pn}_ORI_D, location=ELEMENT, table={pn}_ORI_T",
                      ", 1., 0., 0., 0., 1., 0."]
            for ids, ax in ori:
                for i, Q in zip(ids, ax):
                    a, b2 = Q[:, 0], Q[:, 1]
                    lines.append(f"{i:d}, {a[0]:.9g}, {a[1]:.9g}, {a[2]:.9g}, {b2[0]:.9g}, {b2[1]:.9g}, {b2[2]:.9g}")
            lines += [f"*Orientation, name={pn}_ORI, system=RECTANGULAR", f"{pn}_ORI_D", "3, 0."]
        for k, (mat, idl) in enumerate(secs.items()):
            es = f"{pn}_SEC{k + 1}"
            lines += [f"*Elset, elset={es}", _ids(np.concatenate(idl))]
            th = ""
            if mesh.blocks[bl[0]][0].startswith(("CPE", "CPS")):
                th = f"\n{float(part.get('thickness', 1.0)) * u.L:.10g},"
            lines.append(f"*Solid Section, elset={es}, material={_nm(mat)}"
                         + (f", orientation={pn}_ORI" if ori else "") + th)
            if not th:
                lines.append(",")
        if part.get("rigid"):
            warns.append(f"part {name}: rigid part exported as a deformable one")
        lines.append("*End Part")
    # ---- materials (used ones)
    mats = case.get("materials", {})
    used_m = sorted({m for b, m in enumerate(mesh.block_materials) if mesh.block_parts[b] in pinfo and m}
                    | {p.get("material") for n, p in parts.items() if n in pinfo and p.get("material")})
    mat_lines = []
    heat = user = fail = False
    for mn in used_m:
        mat = mats.get(mn) or mats.get(mn.split(" / ")[-1]) if mn else None
        if mat is None:
            warns.append(f"material {mn}: not found")
            continue
        heat |= (mat.get("heating") or {}).get("model") == "adiabatic"
        user |= mat.get("family") == "user" or "vumat" in mat
        fail |= (mat.get("failure") or {}).get("model", "none") not in ("none", None) or user
        mat_lines += _material(mn, mat, u, warns)
    # ---- assembly: instances, sets, surfaces
    asm = ["*Assembly, name=Assembly"]
    for name, (inst, _, _) in pinfo.items():
        asm += [f"*Instance, name={inst}, part={_nm(name)}", "*End Instance"]
    nset_cache = {}

    def nset(label, ids):
        """Assembly node set of the global nodes ids (one sub-set per instance, combined). Returns its name."""
        ids = np.unique(np.asarray(ids, np.int64))
        key = (label, ids.tobytes())
        if key in nset_cache:
            return nset_cache[key]
        nm = _nm(label)
        subs = []
        for inst, _, loc in pinfo.values():
            li = loc[ids]
            li = li[li > 0]
            if li.size:
                sn = f"{nm}_{len(subs) + 1}"
                asm.extend([f"*Nset, nset={sn}, instance={inst}", _ids(li)])
                subs.append(sn)
        if not subs:
            nset_cache[key] = None
            return None
        if len(subs) > 1:
            asm.extend([f"*Nset, nset={nm}", ", ".join(subs)])
        else:
            asm[-2] = asm[-2].replace(f"nset={subs[0]},", f"nset={nm},")
        nset_cache[key] = nm
        return nm

    def surface(label, faces, owners):
        """Element-based surface of the faces (nf, 4) with owners (block, element). Returns its name."""
        nm = _nm(label)
        bys = {}
        for f, (b, k) in zip(faces, owners):
            et = mesh.blocks[b][0]
            conn = np.asarray(mesh.blocks[b][1])[k]
            fset = {int(n) for n in f if n >= 0}
            for j, loc_f in enumerate(_faces_of(et)):
                if {int(conn[i]) for i in loc_f} == fset:
                    pn_, eid = eid_of[(b, int(k))]
                    bys.setdefault((pinfo[pn_][0], j + 1), []).append(eid)
                    break
        if not bys:
            return None
        rows = []
        for (inst, j), eids in bys.items():
            es = f"_{nm}_S{j}_{inst.replace('-', '_')}"
            asm.extend([f"*Elset, elset={es}, internal, instance={inst}", _ids(sorted(set(eids)))])
            rows.append(f"{es}, S{j}")
        asm.extend([f"*Surface, type=ELEMENT, name={nm}"] + rows)
        return nm

    def part_surface(pname):
        """Surface of all the exterior faces of a part."""
        if pname not in pinfo:
            return None
        sf, own = surface_faces(mesh, {"type": "nodes", "part": pname, "selection": {"type": "part", "name": pname}},
                                select_nodes)
        return surface(f"S_{pname}", sf, own)
    # ---- interactions
    inter = []                                    # model data (properties)
    step_int = []                                 # step data (contact definitions)
    incl, assign = [], []
    general = None
    for it in case.get("interactions", []):
        if not is_enabled(it):
            continue
        t = it.get("type")
        nm = _nm(it.get("name", t))
        if t == "general":
            general = it
            continue
        ms, ss = part_surface(it.get("master", "")), part_surface(it.get("slave", ""))
        if ms is None or ss is None:
            warns.append(f"interaction {it.get('name', '')}: part not exported")
            continue
        if t == "tie":
            inter += [f"*Tie, name={nm}, adjust=no, position tolerance={float(it.get('tol', 0.0)) * u.L or 1e-6 * u.L:.6g}",
                      f"{ss}, {ms}"]
        elif t == "contact":
            ip = f"IP_{nm}"
            inter += [f"*Surface Interaction, name={ip}", "*Friction", f"{float(it.get('mu', 0.0)):.6g},"]
            incl.append(f"{ss}, {ms}")
            assign.append(f"{ss}, {ms}, {ip}")
        elif t == "cohesive":
            ip = f"IP_{nm}"
            crit = {"maxs": "MAXS", "quads": "QUADS"}.get(it.get("criterion", "quads"), "QUADS")
            inter += [f"*Surface Interaction, name={ip}", "*Cohesive Behavior",
                      f"{it['kn'] * u.K:.10g}, {it['ks'] * u.K:.10g}, {it['kt'] * u.K:.10g}",
                      f"*Damage Initiation, criterion={crit}",
                      f"{it['tn0'] * u.S:.10g}, {it['ts0'] * u.S:.10g}, {it['tt0'] * u.S:.10g}",
                      f"*Damage Evolution, type=ENERGY, mixed mode behavior=BK, power={float(it.get('eta', 2.0)):.6g}",
                      f"{it['gn'] * u.G:.10g}, {it['gs'] * u.G:.10g}, {it['gt'] * u.G:.10g}"]
            if it.get("mu", 0.0):
                inter += ["*Friction", f"{float(it['mu']):.6g},"]
            step_int += [f"*Contact Pair, interaction={ip}, mechanical constraint=PENALTY, cpset={nm}", f"{ss}, {ms}"]
            if it.get("k_elements") or it.get("rate_dep"):
                warns.append(f"interaction {it.get('name', '')}: advanced options (stiffness from the elements, "
                             "rate dependence) not exported")
        else:
            warns.append(f"interaction {it.get('name', '')}: type '{t}' not exported")
    if general is not None or incl:
        step_int.append("*Contact")
        if general is not None:
            ip = "IP_GENERAL"
            inter += [f"*Surface Interaction, name={ip}", "*Friction", f"{float(general.get('mu', 0.0)):.6g},"]
            step_int += ["*Contact Inclusions, ALL EXTERIOR", "*Contact Property Assignment", f", , {ip}"]
        if incl:
            if general is None:
                step_int += ["*Contact Inclusions"] + incl
            step_int += ["*Contact Property Assignment"] + assign
    # ---- amplitudes
    amps = []
    t_end = float(case["control"]["t_end"])
    used_amp = {ld.get("amplitude") for ld in case.get("loads", [])} | {b.get("amplitude") for b in case.get("bcs", [])}
    for a in case.get("amplitudes", []):
        if a["name"] in used_amp:
            tt, vv = amplitude_table(a, t_end)
            amps += [f"*Amplitude, name={_nm(a['name'])}, definition=TABULAR",
                     _lines([x for pair in zip(tt, vv) for x in pair])]
    # ---- initial conditions
    ics = []
    for iv in case.get("initial_velocities", []):
        if not is_enabled(iv):
            continue
        ns = nset(f"IV_{iv['name']}", select_nodes(mesh, iv["selection"]))
        if ns is None:
            continue
        ics.append("*Initial Conditions, type=VELOCITY")
        ics += [f"{ns}, {k + 1}, {float(v) * u.V:.10g}" for k, v in enumerate(iv["velocity"][:nd]) if v != 0.0]
        if not any(iv["velocity"][:nd]):
            ics.pop()
    for it in case.get("initial_temperatures", []):
        if not is_enabled(it):
            continue
        ns = nset(f"IT_{it['name']}", select_nodes(mesh, it["selection"]))
        if ns is not None:
            ics += ["*Initial Conditions, type=TEMPERATURE", f"{ns}, {float(it.get('value', it.get('T', 293.0))):.10g}"]
    # ---- step
    c = case["control"]
    sf = float(c.get("dt_scale", 1.0) or 1.0)
    step = ["*Step, name=Step-1, nlgeom=YES",
            "*Dynamic, Explicit" + (f", scale factor={sf:.4g}" if sf != 1.0 else "") + (", adiabatic" if heat else ""),
            f", {t_end:.10g}", "*Bulk Viscosity", f"{float(c.get('bv1', 0.06)):.6g}, {float(c.get('bv2', 1.2)):.6g}"]
    if case.get("model_type") == "AXI":
        # nodes on the axis of revolution: radial displacement blocked (done automatically by Cobra)
        tol = 1e-9 * max(float(np.ptp(mesh.nodes, axis=0).max()), 1e-30)
        used_all = np.concatenate([v[1] for v in pinfo.values()]) if pinfo else np.zeros(0, np.int64)
        on_axis = used_all[np.abs(mesh.nodes[used_all, 0]) <= tol]
        ns = nset("AXIS", on_axis) if on_axis.size else None
        if ns is not None:
            step += ["** nodes on the axis of revolution (r = 0): radial displacement blocked", "*Boundary",
                     f"{ns}, XSYMM"]
    for bc in case.get("bcs", []):
        if not is_enabled(bc):
            continue
        ns = nset(f"BC_{bc['name']}", select_nodes(mesh, bc["selection"]))
        if ns is None:
            warns.append(f"boundary condition {bc['name']}: no node")
            continue
        kind = bc.get("kind", "velocity")
        if two_d and kind == "zsymm":
            continue
        if kind in ("encastre", "pinned", "xsymm", "ysymm", "zsymm"):
            step += ["*Boundary", f"{ns}, {kind.upper()}"]
        else:
            val = float(bc.get("value", 0.0)) * (u.V if kind == "velocity" else 1.0)
            amp = bc.get("amplitude", "") if kind == "velocity" and val != 0.0 else ""
            head = "*Boundary" + (", type=VELOCITY" if kind == "velocity" else "") + (
                f", amplitude={_nm(amp)}" if amp else "")
            step.append(head)
            for d in bc.get("dofs", "xyz"):
                if two_d and d == "z":
                    continue
                k = "xyz".index(d) + 1
                step.append(f"{ns}, {k}, {k}, {val:.10g}")
            for d in ("" if two_d else bc.get("rdofs", "") or ""):
                k = "xyz".index(d) + 4
                step.append(f"{ns}, {k}, {k}, 0.")
    for ld in case.get("loads", []):
        if not is_enabled(ld):
            continue
        k = ld.get("kind")
        amp = f", amplitude={_nm(ld['amplitude'])}" if ld.get("amplitude") else ""
        if k == "force":
            ids = select_nodes(mesh, ld["selection"])
            ns = nset(f"F_{ld['name']}", ids)
            if ns is None:
                continue
            n = max(len(np.unique(ids)), 1)
            f = np.asarray(ld["vector"], float) * u.F / (n if ld.get("distribution", "total") == "total" else 1)
            step.append("*Cload" + amp)
            step += [f"{ns}, {j + 1}, {f[j]:.10g}" for j in range(nd) if f[j] != 0.0]
        elif k == "pressure":
            sf, own = surface_faces(mesh, ld["surface"], select_nodes)
            sn = surface(f"SP_{ld['name']}", sf, own)
            if sn is None:
                continue
            step += ["*Dsload" + amp, f"{sn}, P, {float(ld['value']) * u.S:.10g}"]
            if ld.get("spatial"):
                warns.append(f"load {ld['name']}: spatial distribution not exported (uniform value)")
        elif k == "gravity":
            g = np.asarray(ld["vector"], float) * u.A
            if two_d:
                g[2] = 0.0
            gn = float(np.linalg.norm(g))
            if gn > 0:
                for name in pinfo:
                    step += ["*Dload" + amp, (f"{pinfo[name][0]}.{_nm(name)}_ALL, GRAV, {gn:.10g}, "
                                              f"{g[0] / gn:.6g}, {g[1] / gn:.6g}, {g[2] / gn:.6g}")]
        else:
            warns.append(f"load {ld.get('name', '')}: kind '{k}' not exported")
    step += step_int
    nfr = max(int(c.get("n_frames", 50)), 1)
    step += [f"*Output, field, number interval={nfr}", "*Node Output", "U, V, A, RF",
             "*Element Output, directions=YES",
             "S, LE, PEEQ" + (", STATUS" if fail else "") + (", SDV" if user else "") + (", TEMP" if heat else ""),
             "*Output, history, time interval=" + f"{t_end / 200:.6g}", "*Energy Output",
             "ALLKE, ALLIE, ALLWK, ALLPD, ALLAE, ALLVD, ALLFD, ETOTAL", "*End Step"]
    asm.append("*End Assembly")
    text = "\n".join(lines + asm + amps + mat_lines + inter + ics + step) + "\n"
    with open(path, "w", encoding="ascii", errors="replace") as fh:
        fh.write(text)
    return warns

"""Reading of an .inp input file: meshes, parts and instances, NSET / ELSET, interactions, boundary
conditions, loads and materials.

Supported cases:
  - "flat" file (without *PART): a single part, named after the file;
  - file with *PART / *ASSEMBLY / *INSTANCE: one Cobra part per instance, with the translation and the
    rotation of the instance (translation applied before the rotation), and the NSETs defined in the part
    or in the assembly (instance=...);
  - "independent" instances whose mesh is defined in the *INSTANCE block;
  - material orientations: *ORIENTATION (RECTANGULAR or CYLINDRICAL, points a, b and origin c, additional
    rotation about a local axis), discrete per element (*DISTRIBUTION, location=ELEMENT), assigned by
    *SOLID SECTION, orientation=...; composite sections with one ply per region (ply angle or own
    orientation, stacking direction); the axes follow the rotation of the instance;
  - a part with several sections of different materials is split into one Cobra part per material
    ("instance / material") so that distinct materials can be assigned to them.

The mesh reading stops at *END ASSEMBLY. The compatible interactions are read back (inp_interactions):
  - *Surface (type ELEMENT or NODE, in the parts or the assembly), *Elset / *Nset instance=...;
  - *Surface Interaction: *Friction (mu), *Surface Behavior (hard or penalty contact),
    *Cohesive Behavior + *Damage Initiation / *Damage Evolution (cohesive interface);
  - *Contact Pair (slave, master) -> contact or cohesive interface depending on the property;
  - *Tie (slave, master; position tolerance) -> Tie constraint;
  - general contact *Contact / *Contact Inclusions / *Contact Property Assignment.
Cobra interactions apply to whole parts: a surface of the .inp is mapped to the part(s) that carry it; for
cohesive interfaces and Tie constraints, only the facing faces (within the tolerance) are actually bonded.
Boundary conditions, initial conditions, loads and amplitudes (inp_conditions) and materials
(inp_materials) are converted to the format of the case where possible, with messages for the rest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import re

import numpy as np

# Type in the .inp -> Cobra type (unavailable elements are converted with a warning)
INP_TYPES = {
    "C3D8R": "C3D8R", "C3D8": "C3D8R", "C3D8I": "C3D8R", "C3D8H": "C3D8R", "C3D8RH": "C3D8R",
    "C3D4": "C3D4", "C3D4H": "C3D4",
    # 2D (plane strain CPE, plane stress CPS, axisymmetric CAX): 3-node triangles and 4-node quadrilaterals
    **{f"{f}{s}": f"{f}{s}" for f in ("CPE", "CPS", "CAX") for s in ("3", "4", "4R")},
    **{f"{f}{s}": f"{f}{t}" for f in ("CPE", "CPS", "CAX") for s, t in (("3H", "3"), ("4H", "4"), ("4I", "4"),
                                                                       ("4RH", "4R"))},
}
#: number of nodes of the Cobra types read from an .inp
_NNODE = {"C3D8R": 8, "C3D4": 4, **{k: (3 if k.endswith("3") else 4) for k in INP_TYPES if k[:3] in ("CPE", "CPS",
                                                                                                   "CAX")}}
#: .inp hexahedra read as fully integrated (part "integration": "full"; geometry type C3D8R)
FULL_HEX_TYPES = ("C3D8", "C3D8H", "C3D8I")


@dataclass
class InpPart:
    """One mesh read from the .inp: nodes, blocks, node sets, material axes per block and section material."""
    name: str
    nodes: np.ndarray                                         # (N, 3)
    blocks: list = field(default_factory=list)                # [(Cobra type, conn (E, n) 0-based)]
    nsets: dict = field(default_factory=dict)                 # name -> 0-based indices
    block_axes: list = field(default_factory=list)            # per block: axes (E, 3, 3) or None
    material: str = ""                                        # material of the section (information)
    full_hex: bool = False                                    # fully integrated hexahedra (C3D8, C3D8H, C3D8I)
    thickness: float = 0.0                                    # 2D plane elements: section thickness (0: not given)


@dataclass
class InpModel:
    """Content of an .inp: parts, warnings, and the raw interaction / condition / load / material data used by
    inp_interactions, inp_conditions and inp_materials.
    """
    parts: list
    warnings: list = field(default_factory=list)
    surfaces: dict = field(default_factory=dict)              # name -> [(instance key, eids|None, nids|None)]
    props: dict = field(default_factory=dict)                 # *Surface Interaction: name -> {"name", "lines"}
    pairs: list = field(default_factory=list)                 # *Contact Pair / *Tie
    general: list = field(default_factory=list)               # general contact
    bcs: list = field(default_factory=list)                   # *Boundary: (params, lines)
    ics: list = field(default_factory=list)                   # *Initial Conditions: (params, lines)
    loads: list = field(default_factory=list)                 # *Cload / *Dsload / *Dload: (keyword, params, lines)
    amplitudes: dict = field(default_factory=dict)            # *Amplitude: name -> (params, lines)
    nsteps: int = 0
    materials: dict = field(default_factory=dict)             # *Material: name -> [(keyword, params, lines)]

    def part_names(self):
        """Names of the parts."""
        return [p.name for p in self.parts]


class _Raw:
    """Raw data of one scope (flat file, *PART or independent *INSTANCE) while reading."""
    def __init__(self):
        """Empty containers for the nodes, elements, sets, orientations, distributions, sections and surfaces."""
        self.node_ids, self.node_xyz = [], []
        self.elems = {}          # type -> [(numbers (E,), connectivity (E, n))] per *ELEMENT block
        self.nsets, self.elsets = {}, {}
        self.orients = {}        # name -> {"system", "a", "b", "c", "rot": (axis, angle), "dist": name}
        self.dists = {}          # name -> {"default": (a, b), element id: (a, b)}
        self.sections = []       # {"elset", "material", "orientation", "angle", "stack"}
        self.surfaces = {}       # NAME -> {"type": "ELEMENT" | "NODE", "items": [(ref, face)]}
        self.full_hex = False    # C3D8 / C3D8H / C3D8I elements read (full integration)
        self.thickness = 0.0     # thickness of the (2D) solid section


_MAT_SUB = {"*DENSITY", "*ELASTIC", "*PLASTIC", "*RATE DEPENDENT", "*DAMAGE INITIATION", "*DAMAGE EVOLUTION",
            "*SPECIFIC HEAT", "*INELASTIC HEAT FRACTION", "*EOS", "*EOS COMPACTION", "*HYPERELASTIC", "*DEPVAR",
            "*USER MATERIAL", "*CONDUCTIVITY", "*EXPANSION", "*SHEAR FAILURE", "*TENSILE FAILURE", "*DAMPING",
            "*VISCOELASTIC", "*VISCOUS", "*HYPERFOAM", "*CRUSHABLE FOAM", "*CRUSHABLE FOAM HARDENING",
            "*DRUCKER PRAGER", "*DRUCKER PRAGER HARDENING", "*MOHR COULOMB", "*BRITTLE CRACKING",
            "*BRITTLE FAILURE", "*BRITTLE SHEAR", "*CONCRETE DAMAGED PLASTICITY", "*CONCRETE TENSION STIFFENING",
            "*CONCRETE COMPRESSION HARDENING", "*USER DEFINED FIELD", "*USER OUTPUT VARIABLES", "*DAMAGE STABILIZATION",
            "*FAIL STRAIN", "*FAIL STRESS", "*REGULARIZE", "*POROUS METAL PLASTICITY", "*CYCLIC HARDENING",
            "*HYPOELASTIC", "*DIELECTRIC", "*LATENT HEAT", "*ANISOTROPIC HYPERELASTIC", "*MULLINS EFFECT"}

_SI_SUB = {"*FRICTION", "*SURFACE BEHAVIOR", "*COHESIVE BEHAVIOR", "*DAMAGE INITIATION", "*DAMAGE EVOLUTION",
           "*DAMAGE STABILIZATION", "*CONTACT DAMPING", "*SURFACE SMOOTHING"}


def _unit(v):
    """Unit vector of v (v itself if zero)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _frame_from_ab(a, b):
    """Axes (columns 1, 2, 3): 1 along a, plane 1-2 containing b (*ORIENTATION convention)."""
    e1 = _unit(a)
    e3 = _unit(np.cross(e1, b))
    return np.column_stack([e1, np.cross(e3, e1), e3])


def _rot_about(Q, axis, angle_deg):
    """Rotation of the frame Q by an angle about its local axis (1, 2 or 3)."""
    if not angle_deg:
        return Q
    i = int(axis) - 1
    j, k = (i + 1) % 3, (i + 2) % 3
    t = np.radians(angle_deg)
    out = Q.copy()
    out[:, j] = np.cos(t) * Q[:, j] + np.sin(t) * Q[:, k]
    out[:, k] = -np.sin(t) * Q[:, j] + np.cos(t) * Q[:, k]
    return out


def _orientation_axes(o, centroids, eids, dists, warnings, where):
    """Axes (E, 3, 3) of an *ORIENTATION for some elements (centres in the coordinates of the part)."""
    E = centroids.shape[0]
    if o.get("dist"):
        d = dists.get(o["dist"].upper())
        if d is None:
            warnings.append(f"{where}: distribution {o['dist']} not found, orientation ignored")
            return None
        out = np.empty((E, 3, 3))
        for k, e in enumerate(eids):
            a, b = d.get(int(e), d.get("default", (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))))
            out[k] = _frame_from_ab(a, b)
    elif o["system"] == "RECTANGULAR":
        Q = _frame_from_ab(np.subtract(o["a"], o["c"]), np.subtract(o["b"], o["c"]))
        out = np.repeat(Q[None], E, axis=0)
    elif o["system"] == "CYLINDRICAL":
        # a, b: two points of the axis; local axes 1 radial, 2 circumferential, 3 axial
        a, b = np.asarray(o["a"], float), np.asarray(o["b"], float)
        ax = _unit(b - a)
        rel = centroids - a
        rad = rel - (rel @ ax)[:, None] * ax
        rn = np.linalg.norm(rad, axis=1, keepdims=True)
        rad = np.where(rn > 0, rad / np.maximum(rn, 1e-300), _unit(np.cross(ax, [1.0, 0, 0]) if abs(ax[0]) < 0.9
                                                                    else np.cross(ax, [0, 1.0, 0])))
        out = np.stack([rad, np.cross(ax, rad), np.repeat(ax[None], E, axis=0)], axis=2)
    else:
        warnings.append(f"{where}: orientation system {o['system']} not supported (RECTANGULAR, CYLINDRICAL)")
        return None
    if o.get("rot"):
        out = np.array([_rot_about(q, *o["rot"]) for q in out])
    return out


def _params(line: str) -> dict:
    """Parameters of a keyword line: {NAME: value} (flags without value map to "")."""
    out = {}
    for item in line.split(",")[1:]:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip().upper()] = v.strip().strip('"')
        elif item.strip():
            out[item.strip().upper()] = ""
    return out


def _tokens(lines):
    """All the values of data lines (comma or space separated)."""
    vals = []
    for ln in lines:
        vals.extend(x for x in ln.replace(",", " ").split())
    return vals


def _ids(data, generate):
    """(numbers, references to other sets) of the data of an *NSET / *ELSET (GENERATE: start, end, step)."""
    vals = _tokens(data)
    if generate:
        nums = [int(v) for v in vals]
        ids = []
        for i in range(0, len(nums), 3):
            a, b = nums[i], nums[i + 1]
            c = nums[i + 2] if i + 2 < len(nums) else 1
            ids.extend(range(a, b + 1, c))
        return ids, []
    ids, names = [], []
    for v in vals:
        try:
            ids.append(int(v))
        except ValueError:
            names.append(v)          # reference to another set
    return ids, names


def _rotation_matrix(a, b, angle_deg):
    """Rotation matrix of angle_deg degrees about the axis from a to b."""
    axis = np.asarray(b, float) - np.asarray(a, float)
    axis /= np.linalg.norm(axis)
    th = np.radians(angle_deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _transform(nodes, t, R):
    """Instance transformation (translation line, then rotation line) applied to nodes."""
    if len(t) >= 1:
        nodes = nodes + np.array([float(x) for x in _tokens([t[0]])[:3]])
    if len(t) >= 2 and R is not None:
        r = [float(x) for x in _tokens([t[1]])[:7]]
        nodes = (nodes - np.array(r[0:3])) @ R.T + np.array(r[0:3])
    return nodes


_KWLINE = re.compile(r"^[ \t]*\*.*$", re.M)


def _sections(path):
    """[[keyword line, [data lines]]] (** comments and empty lines ignored)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    sections, cur = [], None
    pos = 0

    def data(chunk):
        """Data lines of a chunk of text (comments and empty lines removed)."""
        return [x for x in (ln.strip() for ln in chunk.splitlines()) if x and not x.startswith("**")]

    for m in _KWLINE.finditer(text):
        if cur is not None:
            cur[1].extend(data(text[pos:m.start()]))
        pos = m.end()
        kw = m.group(0).strip()
        if kw.startswith("**"):
            continue                                   # comment: the data continue
        cur = [kw, []]
        sections.append(cur)
    if cur is not None:
        cur[1].extend(data(text[pos:]))
    return sections


def _elem_arrays(raw):
    """{type: (numbers (E,), connectivity (E, n))} of the elements read."""
    out = {}
    for etype, chunks in raw.elems.items():
        out[etype] = (np.concatenate([i for i, _ in chunks]), np.concatenate([c for _, c in chunks]))
    return out


def _build(raw: _Raw, name: str, warnings: list, extra_nsets=None) -> InpPart:
    """InpPart of a raw scope: nodes renumbered 0-based, blocks, NSETs (references resolved) and node sets of
    the ELSETs; extra_nsets: NSETs defined in the assembly for this instance.
    """
    if not raw.node_ids:
        raise ValueError(f"part '{name}': no node")
    ids = np.concatenate([np.atleast_1d(np.asarray(x, dtype=np.int64)) for x in raw.node_ids])
    xyz = np.concatenate([np.asarray(x, dtype=float).reshape(-1, 3) for x in raw.node_xyz])
    lut = np.full(ids.max() + 1, -1, dtype=np.int64)
    lut[ids] = np.arange(ids.size)
    if (lut[ids] != np.arange(ids.size)).any():
        raise ValueError(f"part '{name}': duplicate node numbers")
    blocks, beids = [], []
    for etype, (eid, nid) in _elem_arrays(raw).items():
        if nid.max() >= lut.size or (lut[nid] < 0).any():
            raise ValueError(f"part '{name}': element referring to a non-existent node")
        blocks.append((etype, lut[nid]))
        beids.append(eid)
    sets_raw = dict(raw.nsets)
    for k, v in (extra_nsets or {}).items():
        sets_raw.setdefault(k, ([], []))
        sets_raw[k] = (sets_raw[k][0] + v[0], sets_raw[k][1] + v[1])

    # NSETs defined by reference to other NSETs: simple resolution (one level)
    nsets = {}
    upper = {k.upper(): k for k in sets_raw}
    for setname, (sids, refs) in sets_raw.items():
        parts_ = [np.asarray(sids, dtype=np.int64)]
        for r in refs:
            if r.upper() in upper:
                parts_.append(np.asarray(sets_raw[upper[r.upper()]][0], dtype=np.int64))
        arr = np.concatenate(parts_) if parts_ else np.zeros(0, np.int64)
        arr = arr[(arr > 0) & (arr < lut.size)]
        arr = arr[lut[arr] >= 0]
        nsets[setname] = np.unique(lut[arr])
    # ELSET -> set of the nodes of the elements (handy to select a zone)
    for setname, (eids, _) in raw.elsets.items():
        if not len(eids):
            continue
        ea = np.asarray(eids, dtype=np.int64)
        nn = [conn[np.isin(be, ea)].ravel() for (_, conn), be in zip(blocks, beids)]
        nn = np.concatenate(nn) if nn else np.zeros(0, np.int64)
        if nn.size:
            nsets.setdefault(f"{setname} (ELSET nodes)", np.unique(nn))
    part = InpPart(name, xyz, blocks, nsets)
    part.full_hex = raw.full_hex
    part.thickness = raw.thickness
    part._beids = beids
    part._raw = raw
    part.nids = ids
    return part


def _elset_ids(raw, name):
    """Element numbers of an ELSET (references to other ELSETs resolved on one level)."""
    key = next((k for k in raw.elsets if k.upper() == name.upper()), None)
    if key is None:
        return set()
    ids, refs = raw.elsets[key]
    out = set(ids)
    for r in refs:
        k2 = next((k for k in raw.elsets if k.upper() == r.upper()), None)
        if k2:
            out |= set(raw.elsets[k2][0])
    return out


def _apply_sections(part, warnings, R=None):
    """Material axes per element (oriented sections); split by material. Returns a list of parts."""
    raw = part._raw
    nodes = part.nodes
    secs = raw.sections
    if not secs:
        part.block_axes = [None] * len(part.blocks)
        part.eids = np.sort(np.concatenate(part._beids)) if part._beids else np.zeros(0, np.int64)
        part.beids = list(part._beids)
        return [part]
    nb = len(part.blocks)
    matnames = []
    emat = [np.full(len(e), -1, np.int64) for e in part._beids]          # material index per element
    eax = [None] * nb                                                    # axes (E, 3, 3) per block
    hasax = [np.zeros(len(e), bool) for e in part._beids]
    any_axes = False
    for sec in secs:
        ids = _elset_ids(raw, sec["elset"])
        if not ids:
            warnings.append(f"{part.name}: section ELSET {sec['elset']} not found or empty")
            continue
        ida = np.fromiter(ids, dtype=np.int64, count=len(ids))
        if sec["material"] not in matnames:
            matnames.append(sec["material"])
        mi = matnames.index(sec["material"])
        masks = [np.isin(e, ida) for e in part._beids]
        for b in range(nb):
            emat[b][masks[b]] = mi
        oname = sec.get("orientation")
        if not oname and sec.get("angle") is None:
            continue
        o = raw.orients.get((oname or "").upper()) if oname else None
        if oname and o is None:
            warnings.append(f"{part.name}: orientation {oname} not found (section {sec['elset']})")
            continue
        for b, ((etype, conn), eids) in enumerate(zip(part.blocks, part._beids)):
            m = masks[b]
            if not m.any():
                continue
            cen = nodes[conn[m]].mean(axis=1)
            if o is not None:
                Q = _orientation_axes(o, cen, eids[m], raw.dists, warnings, f"{part.name}, section {sec['elset']}")
            else:
                Q = np.repeat(np.eye(3)[None], int(m.sum()), axis=0)
            if Q is None:
                continue
            if sec.get("angle"):                           # ply angle about the stacking direction
                Q = np.array([_rot_about(q, sec.get("stack", 3), sec["angle"]) for q in Q])
            if R is not None:
                Q = np.einsum("ij,ejk->eik", R, Q)
            if eax[b] is None:
                eax[b] = np.repeat(np.eye(3)[None], len(eids), axis=0)
            eax[b][m] = Q
            hasax[b] |= m
            any_axes = True
    used_m = sorted({int(i) for e in emat for i in np.unique(e)})
    names_of = lambda i: matnames[i] if i >= 0 else ""                     # noqa: E731
    mats = sorted({names_of(i) for i in used_m})
    groups = mats if len(mats) > 1 else [None]
    if len(mats) > 1:
        warnings.append(f"{part.name}: {len(mats)} materials in the sections -> one part per material")
    out = []
    warned = False
    for g in groups:
        gi = None if g is None else [i for i in used_m if names_of(i) == g]
        blocks, baxes, beids = [], [], []
        for b, ((etype, conn), eids) in enumerate(zip(part.blocks, part._beids)):
            m = np.ones(len(eids), bool) if g is None else np.isin(emat[b], gi)
            if not m.any():
                continue
            blocks.append((etype, conn[m]))
            beids.append(eids[m])
            if any_axes:
                ax = eax[b][m] if eax[b] is not None else np.repeat(np.eye(3)[None], int(m.sum()), axis=0)
                if not hasax[b][m].all() and not warned:
                    warnings.append(f"{part.name}: elements without orientation (global axes used by default)")
                    warned = True
                baxes.append(ax)
            else:
                baxes.append(None)
        if not blocks:
            continue
        if g is None:
            p = InpPart(part.name, nodes, blocks, part.nsets, baxes, mats[0] if mats else "")
            p.nids = part.nids
        else:
            used = np.unique(np.concatenate([c.ravel() for _, c in blocks]))
            remap = np.full(nodes.shape[0], -1, np.int64); remap[used] = np.arange(used.size)
            nsets = {k: remap[v][remap[v] >= 0] for k, v in part.nsets.items()}
            p = InpPart(f"{part.name}-{g or 'no material'}", nodes[used], [(t, remap[c]) for t, c in blocks],
                        {k: v for k, v in nsets.items() if v.size}, baxes, g)
            p.nids = part.nids[used]
        p.eids = np.sort(np.concatenate(beids))
        p.beids = beids
        p.full_hex = part.full_hex
        p.thickness = part.thickness
        out.append(p)
    return out


_CACHE = {}


def read_inp(path) -> InpModel:
    """Read an .inp (cached: an unchanged file is read only once, which avoids reading it again for each imported
    instance and for the interactions / conditions / materials). The returned model is shared: do not modify it.
    """
    path = Path(path).resolve()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _CACHE:
        for k in [k for k in _CACHE if k[0] == key[0]]:
            del _CACHE[k]
        while len(_CACHE) >= 2:
            del _CACHE[next(iter(_CACHE))]
        _CACHE[key] = _read_inp(path)
    return _CACHE[key]


def _read_inp(path) -> InpModel:
    """Parse the .inp file path (uncached, see read_inp)."""
    path = Path(path)
    sections = _sections(path)
    warnings = []
    flat = _Raw()
    parts_raw = {}
    instances = []           # dict(name, part, transform lines, raw (independent instance))
    asm_nsets = {}           # instance -> {nset: (ids, refs)}
    ctx = flat
    cur_inst = None
    seen_types = set()
    asm_elsets = {}          # instance -> {elset: (ids, refs)}
    props, pairs, general = {}, [], []
    bcs, ics, loads, amps, nsteps = [], [], [], {}, 0
    mats, cur_mat = {}, None
    cur_si = None
    after = False            # after *END ASSEMBLY: only the interactions, conditions and materials are read
    part_of = {}             # _Raw -> key (instance / part) for the surfaces

    for head, data in sections:
        kw = " ".join(head.split(",")[0].strip().upper().split())
        prm = _params(head)
        # ---- materials
        if cur_mat is not None and kw in _MAT_SUB:
            cur_mat.append((kw, prm, data))
            continue
        cur_mat = None
        if kw == "*MATERIAL":
            cur_mat = mats[prm.get("NAME", f"Material-{len(mats) + 1}")] = []
            continue
        # ---- interactions (in and after the assembly)
        if kw in _SI_SUB and cur_si is not None:
            cur_si["lines"].append(head); cur_si["lines"].extend(data)
            continue
        cur_si = None
        if kw == "*SURFACE INTERACTION":
            nm = prm.get("NAME", f"IntProp-{len(props) + 1}")
            cur_si = props[nm.upper()] = {"name": nm, "lines": [head]}
            continue
        if kw in ("*CONTACT PAIR", "*TIE"):
            for ln in data:
                tok = [x.strip() for x in ln.split(",") if x.strip()]
                if len(tok) >= 2:
                    pairs.append({"kind": "tie" if kw == "*TIE" else "pair", "slave": tok[0], "master": tok[1],
                                  "prop": prm.get("INTERACTION", ""), "name": prm.get("NAME", ""),
                                  "tol": prm.get("POSITION TOLERANCE"), "adjust": prm.get("ADJUST", "")})
            continue
        if kw == "*CONTACT":
            general.append({"all": False, "incl": [], "assign": []})
            continue
        if kw == "*CONTACT INCLUSIONS":
            if not general:
                general.append({"all": False, "incl": [], "assign": []})
            if "ALL EXTERIOR" in prm or not data:
                general[-1]["all"] = True
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                if any(tok):
                    general[-1]["incl"].append((tok[0], tok[1] if len(tok) > 1 else ""))
            continue
        if kw == "*CONTACT PROPERTY ASSIGNMENT":
            if not general:
                general.append({"all": True, "incl": [], "assign": []})
            for ln in data:
                tok = [x.strip() for x in ln.split(",")] + ["", "", ""]
                if tok[2]:
                    general[-1]["assign"].append((tok[0], tok[1], tok[2]))
            continue
        # ---- boundary conditions, initial conditions, loads, amplitudes
        if kw == "*BOUNDARY":
            bcs.append((prm, data)); continue
        if kw == "*INITIAL CONDITIONS":
            ics.append((prm, data)); continue
        if kw in ("*CLOAD", "*DSLOAD", "*DLOAD"):
            loads.append((kw, prm, data)); continue
        if kw == "*AMPLITUDE":
            amps[prm.get("NAME", f"Amp-{len(amps) + 1}")] = (prm, data); continue
        if kw == "*STEP":
            nsteps += 1; continue
        if after:
            continue
        if kw == "*END ASSEMBLY":                       # the rest of the model data: not read as mesh
            after = True
            continue
        if kw == "*SURFACE":
            nm = prm.get("NAME", "").upper()
            items = []
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                if tok and tok[0]:
                    items.append((tok[0], tok[1].upper() if len(tok) > 1 else ""))
            ctx.surfaces[nm] = {"type": prm.get("TYPE", "ELEMENT").upper(), "items": items,
                                "name": prm.get("NAME", "")}
            continue
        if kw == "*ORIENTATION":
            nm = prm.get("NAME", "").upper()
            o = {"system": prm.get("SYSTEM", "RECTANGULAR").upper(), "a": [1.0, 0, 0], "b": [0, 1.0, 0],
                 "c": [0.0, 0, 0], "rot": None, "dist": None}
            if prm.get("DEFINITION", "COORDINATES").upper() not in ("COORDINATES",):
                warnings.append(f"{path.name}: orientation {nm}: definition={prm['DEFINITION']} not supported")
            if data:
                first = [x.strip() for x in data[0].split(",") if x.strip()]
                try:
                    v = [float(x) for x in first]
                    o["a"], o["b"] = v[0:3], v[3:6]
                    if len(v) >= 9:
                        o["c"] = v[6:9]
                except ValueError:
                    o["dist"] = first[0]                    # discrete orientation (*DISTRIBUTION)
                if len(data) > 1:
                    r = [float(x) for x in data[1].replace(",", " ").split()[:2]]
                    if len(r) == 2 and r[1] != 0:
                        o["rot"] = (int(r[0]), r[1])
            ctx.orients[nm] = o
            continue
        if kw == "*DISTRIBUTION":
            nm = prm.get("NAME", "").upper()
            if prm.get("LOCATION", "ELEMENT").upper() != "ELEMENT":
                continue
            d = {}
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                vals = [float(x) for x in tok[1:7] if x]
                if len(vals) < 6:
                    continue
                a, b = np.array(vals[0:3]), np.array(vals[3:6])
                if tok[0] == "":
                    d["default"] = (a, b)
                else:
                    try:
                        d[int(tok[0].split(".")[-1])] = (a, b)
                    except ValueError:
                        pass
            ctx.dists[nm] = d
            continue
        if kw == "*SOLID SECTION":
            sec = {"elset": prm.get("ELSET", ""), "material": prm.get("MATERIAL", ""),
                   "orientation": prm.get("ORIENTATION"), "angle": None, "stack": 3}
            if "COMPOSITE" not in prm and data:          # first data line: thickness (plane elements)
                try:
                    th = float(data[0].split(",")[0])
                    if th > 0:
                        ctx.thickness = th
                except ValueError:
                    pass
            if "COMPOSITE" in prm:
                sd = prm.get("STACK DIRECTION", "3")
                sec["stack"] = int(sd) if sd in ("1", "2", "3") else 3
                plies = [[x.strip() for x in ln.split(",")] for ln in data if ln.strip()]
                if len(plies) > 1:
                    warnings.append(f"{path.name}: composite section {sec['elset']} with {len(plies)} plies in the "
                                    "same elements: one ply per element only (first ply kept) — "
                                    "split the plies into regions (one ELSET per ply)")
                if plies:
                    ply = plies[0]
                    if len(ply) >= 3 and ply[2]:
                        sec["material"] = ply[2]
                    if len(ply) >= 4 and ply[3]:
                        try:
                            sec["angle"] = float(ply[3])
                        except ValueError:
                            sec["orientation"] = ply[3]      # orientation specific to the ply
            ctx.sections.append(sec)
            continue
        if kw in ("*SHELL SECTION", "*MEMBRANE SECTION", "*BEAM SECTION", "*COHESIVE SECTION"):
            warnings.append(f"{path.name}: {kw[1:].title()} {prm.get('ELSET', '')} not supported (solid elements "
                            "C3D8R / C3D4 only)")
            continue
        if kw == "*PART":
            ctx = parts_raw.setdefault(prm.get("NAME", f"Part-{len(parts_raw) + 1}"), _Raw())
        elif kw == "*END PART":
            ctx = flat
        elif kw == "*INSTANCE":
            cur_inst = {"name": prm.get("NAME", f"Instance-{len(instances) + 1}"), "part": prm.get("PART"),
                        "transform": data, "raw": _Raw()}
            instances.append(cur_inst)
            ctx = cur_inst["raw"]
        elif kw == "*END INSTANCE":
            ctx = flat
            cur_inst = None
        elif kw == "*NODE":
            if not data:
                continue
            cnt = {ln.rstrip(", ").count(",") for ln in data}
            if cnt == {3}:                                   # lines "id, x, y, z": vectorised reading
                v = np.array(",".join(ln.rstrip(", ") for ln in data).split(","), dtype=float).reshape(-1, 4)
                ctx.node_ids.append(v[:, 0].astype(np.int64))
                ctx.node_xyz.append(v[:, 1:4])
            else:
                for ln in data:
                    v = ln.replace(",", " ").split()
                    ctx.node_ids.append(int(v[0]))
                    xyz = [float(x) for x in v[1:4]]
                    ctx.node_xyz.append(xyz + [0.0] * (3 - len(xyz)))
        elif kw == "*ELEMENT":
            atype = prm.get("TYPE", "").upper()
            etype = INP_TYPES.get(atype)
            if etype is None:
                warnings.append(f"{path.name}: element type {atype} not supported, ignored")
                continue
            if atype in FULL_HEX_TYPES:
                ctx.full_hex = True
                if atype not in seen_types:
                    warnings.append(f"{path.name}: {atype} read as a fully integrated hexahedron (C3D8: 2×2×2 "
                                    "points, selective B-bar)" + (" — hybrid / incompatible-mode formulation not "
                                                                  "available" if atype != "C3D8" else ""))
            elif atype != etype and atype not in seen_types:
                warnings.append(f"{path.name}: {atype} converted to {etype}")
            seen_types.add(atype)
            nn = _NNODE[etype]
            txt = ",".join(ln.rstrip(", ") for ln in data)
            rows = np.array(txt.replace(" ", "").replace("\t", "").split(","), dtype=np.int64).reshape(-1, nn + 1)
            ctx.elems.setdefault(etype, []).append((rows[:, 0].copy(), rows[:, 1:].copy()))
            if "ELSET" in prm:
                e = ctx.elsets.setdefault(prm["ELSET"], ([], []))
                e[0].extend(rows[:, 0].tolist())
        elif kw in ("*NSET", "*ELSET"):
            key = "NSET" if kw == "*NSET" else "ELSET"
            name = prm.get(key, "")
            ids, refs = _ids(data, "GENERATE" in prm)
            if "INSTANCE" in prm and kw == "*NSET":
                d = asm_nsets.setdefault(prm["INSTANCE"], {}).setdefault(name, ([], []))
                d[0].extend(ids); d[1].extend(refs)
            elif "INSTANCE" in prm:
                d = asm_elsets.setdefault(prm["INSTANCE"], {}).setdefault(name, ([], []))
                d[0].extend(ids); d[1].extend(refs)
            else:
                target = ctx.nsets if kw == "*NSET" else ctx.elsets
                d = target.setdefault(name, ([], []))
                d[0].extend(ids); d[1].extend(refs)

    parts = []
    if instances:
        for inst in instances:
            raw = inst["raw"] if inst["raw"].node_ids else parts_raw.get(inst["part"])
            if raw is None:
                warnings.append(f"instance {inst['name']}: part {inst['part']} not found")
                continue
            p = _build(raw, inst["name"], warnings, asm_nsets.get(inst["name"]))
            inst["_raw"] = raw
            t = inst["transform"]
            R = None
            nodes0 = p.nodes
            if len(t) >= 1:
                p.nodes = p.nodes + np.array([float(x) for x in _tokens([t[0]])[:3]])
            if len(t) >= 2:
                r = [float(x) for x in _tokens([t[1]])[:7]]
                R = _rotation_matrix(r[0:3], r[3:6], r[6])
                p.nodes = (p.nodes - np.array(r[0:3])) @ R.T + np.array(r[0:3])
            moved = p.nodes
            p.nodes = nodes0                           # orientations: centres in the frame of the part
            sub = _apply_sections(p, warnings, R)
            for q in sub:                              # assembled coordinates
                if q.nodes is nodes0:
                    q.nodes = moved
                else:
                    q.nodes = _transform(q.nodes, t, R)
            for q in sub:
                q.inst = inst["name"]
            parts += sub
    elif parts_raw:
        for name, raw in parts_raw.items():
            if raw.node_ids:
                sub = _apply_sections(_build(raw, name, warnings), warnings)
                for q in sub:
                    q.inst = name
                parts += sub
    if flat.node_ids:
        sub = _apply_sections(_build(flat, path.stem, warnings), warnings)
        for q in sub:
            q.inst = ""
        parts += sub
    if not parts:
        raise ValueError(f"{path.name}: no mesh found")
    model = InpModel(parts, warnings, props=props, pairs=pairs, general=general, bcs=bcs, ics=ics, loads=loads,
                     amplitudes=amps, nsteps=nsteps, materials=mats)
    model._scopes = {"flat": flat, "parts": parts_raw, "instances": {i["name"]: i for i in instances},
                     "asm_elsets": asm_elsets, "asm_nsets": asm_nsets}
    for kw, prm, data in loads:                       # *Dload Pn on an ELSET -> element surface
        if kw == "*DLOAD":
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                if len(tok) >= 3 and re.fullmatch(r"P[1-6]", tok[1].upper()):
                    flat.surfaces.setdefault(f"_DLOAD_{tok[0]}_{tok[1]}".upper(),
                                             {"type": "ELEMENT", "items": [(tok[0], "S" + tok[1][1])],
                                              "name": f"_DLOAD_{tok[0]}_{tok[1]}"})
    _surface_nsets(model)
    return model


# --------------------------------------------------------------------------
# Interactions (*Surface, *Surface Interaction, *Contact Pair, *Tie, general contact)
# --------------------------------------------------------------------------
def _ci(d, name):
    """Case-insensitive lookup in a dict; None if missing."""
    k = next((k for k in d if k.upper() == name.upper()), None)
    return None if k is None else d[k]


def _inst_key(sc, name):
    """Actual key of an instance (or of a part when there are no instances) from a case-insensitive name."""
    for k in sc["instances"]:
        if k.upper() == name.upper():
            return k
    if not sc["instances"]:
        for k in sc["parts"]:
            if k.upper() == name.upper():
                return k
    return None


def _inst_raw(sc, key):
    """Raw data of the instance / part key (flat file for "")."""
    if key in sc["instances"]:
        return sc["instances"][key].get("_raw")
    if key in sc["parts"]:
        return sc["parts"][key]
    return sc["flat"] if key == "" else None


def _set_ids(store, name):
    """Numbers of a set (ids, refs) of a dict name -> (ids, refs), references resolved on one level."""
    v = _ci(store, name)
    if v is None:
        return None
    out = set(v[0])
    for r in v[1]:
        w = _ci(store, r)
        if w is not None:
            out |= set(w[0])
    return out


def _resolve_item(model, ref, typ, inst, depth, warns):
    """Items [(instance key, eids | None, nids | None)] of one entry ref of a surface (number, set, set of an
    instance "inst.set", or another surface).
    """
    sc = model._scopes
    node = typ == "NODE"
    try:                                               # element / node number
        i = int(float(ref))
        key = inst if inst is not None else ""
        return [(key, None, {i})] if node else [(key, {i}, None)]
    except ValueError:
        pass
    found = []
    if inst is None:
        if "." in ref:
            a, b = ref.split(".", 1)
            key = _inst_key(sc, a)
            if key is not None:
                return _resolve_item(model, b, typ, key, depth + 1, warns)
        store = sc["asm_nsets"] if node else sc["asm_elsets"]
        for key, sets in store.items():
            ids = _set_ids(sets, ref)
            if ids is not None:
                found.append((_inst_key(sc, key) or key, None, ids) if node else (_inst_key(sc, key) or key, ids, None))
        if not found:
            raw = sc["flat"]
            ids = _set_ids(raw.nsets if node else raw.elsets, ref)
            if ids is not None:
                found.append(("", None, ids) if node else ("", ids, None))
    else:
        raw = _inst_raw(sc, inst)
        if raw is not None:
            ids = _set_ids(raw.nsets if node else raw.elsets, ref)
            if ids is None and node is False and inst in sc["asm_elsets"]:
                ids = _set_ids(sc["asm_elsets"][inst], ref)
            if ids is None and node and inst in sc["asm_nsets"]:
                ids = _set_ids(sc["asm_nsets"][inst], ref)
            if ids is not None:
                found.append((inst, None, ids) if node else (inst, ids, None))
    if not found:                                      # surface made of other surfaces
        sub = _resolve_surface(model, ref, inst, depth + 1, warns)
        if sub:
            return sub
        warns.append(f"surface: set {ref} not found")
    return found


def _resolve_surface(model, name, inst=None, depth=0, warns=None):
    """Elements / nodes of a surface: [(instance key, eids | None, nids | None, face)] or None if unknown."""
    warns = [] if warns is None else warns
    if depth > 12:
        return None
    sc = model._scopes
    raw = sc["flat"] if inst is None else _inst_raw(sc, inst)
    surf = None if raw is None else raw.surfaces.get(name.upper())
    if surf is None and inst is None and "." in name:
        a, b = name.split(".", 1)
        key = _inst_key(sc, a)
        if key is not None:
            return _resolve_surface(model, b, key, depth + 1, warns)
    if surf is None:
        if inst is None and _inst_key(sc, name) is not None and not sc["flat"].surfaces.get(name.upper()):
            return [(_inst_key(sc, name), None, None, "")]   # instance name: whole instance
        return None
    out = []
    for ref, _face in surf["items"]:
        for t in _resolve_item(model, ref, surf["type"], inst, depth, warns):
            out.append(t if len(t) == 4 else (*t, _face))
    return out


def surface_parts(model, name, warns=None):
    """Names of the parts (InpPart.name) carrying the surface name."""
    items = _resolve_surface(model, name, None, 0, warns)
    if items is None:
        return None
    out = []
    for key, eids, nids, *_ in items:
        for p in model.parts:
            if getattr(p, "inst", None) != key:
                continue
            if eids is not None and not np.isin(getattr(p, "eids", np.zeros(0, np.int64)),
                                                np.fromiter(eids, np.int64, len(eids))).any():
                continue
            if nids is not None and not np.isin(getattr(p, "nids", np.zeros(0)), list(nids)).any():
                continue
            if p.name not in out:
                out.append(p.name)
    return out


def _prop(model, name, units, warns):
    """Interaction property: {"cohesive": params | None, "mu", "normal", "contact_after"}."""
    out = {"cohesive": None, "mu": 0.0, "normal": "hard", "contact_after": True, "name": name}
    pr = model.props.get(name.upper()) if name else None
    if pr is None:
        if name:
            warns.append(f"interaction property {name} not found: frictionless hard contact")
        return out
    lines = pr["lines"]
    for i, ln in enumerate(lines):
        if not ln.startswith("*"):
            continue
        kw = " ".join(ln.split(",")[0].upper().split())
        prm = _params(ln)
        data = []
        for nx in lines[i + 1:]:
            if nx.startswith("*"):
                break
            data += [x for x in nx.replace(",", " ").split()]
        if kw == "*FRICTION":
            if "ROUGH" in prm:
                out["mu"] = 1.0
                warns.append(f"{pr['name']}: ROUGH friction replaced by μ = 1")
            elif data:
                try:
                    out["mu"] = float(data[0])
                except ValueError:
                    pass
            if len(data) > 1:
                warns.append(f"{pr['name']}: dependent friction (pressure, slip rate…): constant μ = {out['mu']:g}")
        elif kw == "*SURFACE BEHAVIOR":
            po = prm.get("PRESSURE-OVERCLOSURE", "HARD").upper()
            if po != "HARD":
                out["normal"] = "penalty"
                warns.append(f"{pr['name']}: pressure-overclosure={po} replaced by a penalty contact")
        elif kw in ("*DAMAGE STABILIZATION", "*CONTACT DAMPING", "*SURFACE SMOOTHING"):
            warns.append(f"{pr['name']}: {kw[1:].title()} ignored")
    if any(" ".join(l.split(",")[0].upper().split()) == "*COHESIVE BEHAVIOR" for l in lines):
        from .cohesive import parse_inp
        try:
            out["cohesive"] = parse_inp("\n".join(lines), units)
            out["contact_after"] = out["cohesive"].get("contact_after", True)
        except ValueError as exc:
            warns.append(f"{pr['name']}: cohesive behaviour not imported ({exc})")
    return out


def _edge(p):
    """Characteristic edge length (smallest of the mean edges along the directions of the element)."""
    if not p.blocks:
        return 1.0
    et, c = p.blocks[0]
    c = c[:2000]
    pairs = ((0, 1), (0, 3), (0, 4)) if et == "C3D8R" else ((0, 1), (0, 2), (0, 3))
    h = [float(np.linalg.norm(p.nodes[c[:, a]] - p.nodes[c[:, b]], axis=1).mean()) for a, b in pairs]
    h = [v for v in h if v > 0]
    return min(h) if h else 1.0


def _near(pa, pb, tol):
    """Are some nodes of the parts pa and pb closer than tol?"""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pa.nodes).query(pb.nodes, distance_upper_bound=tol)
    return bool(np.isfinite(d).any())


def inp_interactions(model, name_map=None, scale=1.0):
    """Cobra interactions (dicts of the case) deduced from the .inp. name_map: InpPart name -> part name in the
    case. Returns (interactions, messages).
    """
    from .case import INTERACTION_DEFAULTS
    msgs, warns = [], []
    name_map = name_map or {p.name: p.name for p in model.parts}
    byname = {p.name: p for p in model.parts}
    units = "mm" if abs(scale - 1e-3) < 1e-12 else "si"
    if (model.pairs or model.general) and units == "si" and abs(scale - 1.0) > 1e-12:
        warns.append(f"scale factor {scale:g}: interaction properties assumed in SI units")
    hcache = {}

    def h(n):
        """Characteristic edge length of the part n (cached)."""
        if n not in hcache:
            hcache[n] = _edge(byname[n])
        return hcache[n]

    def coincident(a, b):
        """Do the parts a and b have coincident nodes (bonded interfaces)?"""
        return _near(byname[a], byname[b], 0.05 * min(h(a), h(b)))

    def close(a, b):
        """Are the parts a and b close to each other (contact candidates)?"""
        return _near(byname[a], byname[b], 2.0 * max(h(a), h(b)))

    out, seen = [], set()

    def add(it):
        """Append an interaction (once per type and pair of parts), completed with the defaults."""
        key = (it["type"], frozenset((it["master"], it["slave"])))
        if key in seen:
            return
        seen.add(key)
        base = {k: v for k, v in INTERACTION_DEFAULTS[it["type"]].items()}
        base.update(it)
        out.append(base)

    def parts_of(surf):
        """Parts of the case carrying the surface surf."""
        r = surface_parts(model, surf, warns)
        if r is None:
            warns.append(f"surface {surf} not found")
            return []
        return [n for n in r if n in name_map]

    def make(kind_prop, m, s, name, tol=0.0):
        """Create a Tie, cohesive interface or contact between the parts m and s from a property."""
        cm, cs = name_map[m], name_map[s]
        if kind_prop == "tie":
            add({"name": name, "type": "tie", "master": cm, "slave": cs, "tol": tol})
            return
        pr = kind_prop
        if pr["cohesive"] is not None:
            cp = {k: v for k, v in pr["cohesive"].items() if k != "name"}
            add({**cp, "name": name, "type": "cohesive", "master": cm, "slave": cs,
                 "contact_after": pr["contact_after"], "mu": pr["mu"], "tol": tol, "_inp_prop": pr.get("name", "")})
        else:
            add({"name": name, "type": "contact", "master": cm, "slave": cs, "mu": pr["mu"],
                 "normal": pr["normal"], "symmetric": True, "_inp_prop": pr.get("name", "")})

    for pa in model.pairs:
        S, M = parts_of(pa["slave"]), parts_of(pa["master"])
        combos = [(m, s) for m in M for s in S if m != s]
        if any(m == s for m in M for s in S) and pa["kind"] == "pair":
            for n in set(M) & set(S):
                pr = _prop(model, pa["prop"], units, warns)
                if pr["cohesive"] is None:
                    add({"name": f"{pa['prop'] or 'Self-contact'} ({name_map[n]})", "type": "contact",
                         "master": name_map[n], "slave": name_map[n], "mu": pr["mu"], "normal": pr["normal"],
                         "symmetric": True, "_inp_prop": pr.get("name", "")})
        if pa["kind"] == "tie":
            tol = float(pa["tol"]) * scale if pa.get("tol") else 0.0
            if len(combos) > 1:
                combos = [(m, s) for m, s in combos if _near(byname[m], byname[s], tol / scale if tol else
                                                              0.05 * min(h(m), h(s)))]
            for m, s in combos:
                nm = pa["name"] or "Tie"
                make("tie", m, s, nm if len(combos) == 1 else f"{nm} ({name_map[s]}/{name_map[m]})", tol)
            if not combos:
                warns.append(f"*Tie {pa['name']} ({pa['slave']} / {pa['master']}): no matching part")
            continue
        pr = _prop(model, pa["prop"], units, warns)
        if len(combos) > 1:
            combos = [(m, s) for m, s in combos if (coincident(m, s) if pr["cohesive"] else close(m, s))]
        for m, s in combos:
            make(pr, m, s, f"{pa['prop'] or 'Contact'} ({name_map[s]}/{name_map[m]})")
        if not combos and not (set(M) & set(S)):
            warns.append(f"*Contact Pair {pa['slave']} / {pa['master']}: no matching part")

    for g in model.general:
        default = next((p for a, b, p in g["assign"] if not a and not b), "")
        specific = []
        for a, b, p in g["assign"]:
            if a or b:
                specific.append((set(parts_of(a)) if a else None, set(parts_of(b)) if b else None, p))
        pr0 = _prop(model, default, units, warns) if default else \
            {"cohesive": None, "mu": 0.0, "normal": "hard", "contact_after": True, "name": ""}
        if g["all"]:
            names = [p.name for p in model.parts if p.name in name_map]
            cand = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
        else:
            cand = []
            for a, b in g["incl"]:
                A = parts_of(a)
                B = parts_of(b) if b else A
                cand += [(x, y) for x in A for y in B if x != y]
        bonded = {frozenset((it["master"], it["slave"])) for it in out if it["type"] in ("tie", "cohesive")}
        for a, b in cand:
            pname = default
            for A, B, p in specific:
                if (A is None or a in A) and (B is None or b in B) or (A is None or b in A) and (B is None or a in B):
                    pname = p
            if g["all"] and pname == default and pr0["cohesive"] is None:
                continue                                  # covered by the "general contact" interaction
            pr = _prop(model, pname, units, warns) if pname else \
                {"cohesive": None, "mu": 0.0, "normal": "hard", "contact_after": True, "name": ""}
            if pr["cohesive"] is not None and coincident(a, b):
                make(pr, a, b, f"{pname} ({name_map[b]}/{name_map[a]})")
            elif frozenset((name_map[a], name_map[b])) not in bonded:     # bonded parts: contact useless
                if pr["cohesive"] is not None and not pr["contact_after"]:
                    continue
                make({**pr, "cohesive": None}, a, b, f"General contact ({name_map[b]}/{name_map[a]})")
        if g["all"] and (pr0["cohesive"] is None or pr0["contact_after"]):
            from .case import INTERACTION_DEFAULTS as _ID
            gen = {**_ID["general"], "name": "General contact" + (f" ({default})" if default else ""),
                   "type": "general", "parts": [name_map[n] for n in names], "mu": pr0["mu"],
                   "normal": pr0["normal"], "self_contact": False, "skip_bonded": True,
                   "_inp_prop": pr0.get("name", "")}
            out.append(gen)
            warns.append("general contact (ALL EXTERIOR): imported as a 'general contact' interaction on the "
                         "imported parts; self-contact is not enabled (option of the interaction)")

    counts = {}
    for it in out:
        counts[it["type"]] = counts.get(it["type"], 0) + 1
    if out:
        msgs.append("Imported interactions: " + ", ".join(f"{n} {t}" for t, n in counts.items()))
        msgs.append("The .inp surfaces are mapped to whole parts (only facing faces are bonded "
                    "for Tie and cohesive interfaces)")
    return out, msgs + list(dict.fromkeys(warns))


# --------------------------------------------------------------------------
# Surfaces -> node sets of the faces (pressures), boundary conditions, loads
# --------------------------------------------------------------------------
_FACES = {"C3D8R": {"S1": [0, 1, 2, 3], "S2": [4, 7, 6, 5], "S3": [0, 4, 5, 1], "S4": [1, 5, 6, 2],
                    "S5": [2, 6, 7, 3], "S6": [3, 7, 4, 0]},
          "C3D4": {"S1": [0, 1, 2], "S2": [0, 3, 1], "S3": [1, 3, 2], "S4": [2, 3, 0]}}
for _k, _n in _NNODE.items():               # 2D elements: faces = edges (S1 = nodes 1-2, S2 = 2-3, ...)
    if _k[:3] in ("CPE", "CPS", "CAX"):
        _FACES[_k] = {f"S{i + 1}": [i, (i + 1) % _n] for i in range(_n)}


def surface_nset_name(name):
    """Name of the node set created for a surface."""
    return f"{name} (surface)"


def _surface_nodes(model, name, warns):
    """{InpPart name: local indices of the nodes of the faces of the surface}."""
    items = _resolve_surface(model, name, None, 0, warns)
    if not items:
        return {}
    out = {}
    for key, eids, nids, face in items:
        for p in model.parts:
            if getattr(p, "inst", None) != key:
                continue
            sel = []
            if nids is not None:
                pos = np.nonzero(np.isin(p.nids, list(nids)))[0]
                sel.append(pos)
            else:
                for (etype, conn), be in zip(p.blocks, getattr(p, "beids", [])):
                    m = np.ones(len(be), bool) if eids is None else np.isin(be, list(eids))
                    if not m.any():
                        continue
                    loc = _FACES.get(etype, {}).get(face.upper()) if face else None
                    sel.append(conn[m][:, loc].ravel() if loc is not None else conn[m].ravel())
            if sel:
                v = np.unique(np.concatenate(sel))
                if v.size:
                    out[p.name] = np.union1d(out.get(p.name, np.zeros(0, np.int64)), v)
    return out


def _surface_nsets(model):
    """Add to the parts one NSET "<surface> (surface)" per assembly surface (loaded faces)."""
    flat = model._scopes["flat"]
    names = [s.get("name") or k for k, s in flat.surfaces.items()]
    for kw, prm, data in model.loads:
        if kw == "*DSLOAD":
            names += [ln.split(",")[0].strip() for ln in data if ln.strip()]
    warns = []
    for nm in dict.fromkeys(names):
        for pname, v in _surface_nodes(model, nm, warns).items():
            p = next(q for q in model.parts if q.name == pname)
            p.nsets.setdefault(surface_nset_name(nm), v)


def _nset_targets(model, name):
    """[(InpPart name, NSET name in the part)] for a node set referenced in the assembly."""
    sc = model._scopes
    out = []
    if "." in name:
        a, b = name.split(".", 1)
        key = _inst_key(sc, a)
        if key is not None:
            for p in model.parts:
                if p.inst == key:
                    k = next((k for k in p.nsets if k.upper() == b.upper()), None)
                    if k is not None:
                        out.append((p.name, k))
            if out:
                return out
            try:                                        # isolated node "instance.number"
                nid = int(b)
                return [(p.name, ("node", nid)) for p in model.parts if p.inst == key and nid in set(p.nids.tolist())]
            except ValueError:
                return []
    insts = [k for k, sets in sc["asm_nsets"].items() if _ci(sets, name) is not None]
    for p in model.parts:
        if (p.inst in insts) or (not sc["instances"] and p.inst in ("", ) + tuple(sc["parts"])):
            k = next((k for k in p.nsets if k.upper() == name.upper()), None)
            if k is not None and p.nsets[k].size:
                out.append((p.name, k))
    return out


_DOF = "xyz"


def _num(v, default=0.0):
    """float(v), or default when v is not a number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def inp_conditions(model, name_map=None, scale=1.0):
    """Boundary conditions, initial conditions, loads and amplitudes of the .inp, in the format of the case.
    Returns (dict {"bcs", "initial_velocities", "initial_temperatures", "loads", "amplitudes"}, messages).
    """
    name_map = name_map or {p.name: p.name for p in model.parts}
    warns = []
    out = {"bcs": [], "initial_velocities": [], "initial_temperatures": [], "loads": [], "amplitudes": []}
    units = "mm" if abs(scale - 1e-3) < 1e-12 else "si"
    fp = 1e6 if units == "mm" else 1.0                # pressure: MPa -> Pa
    fl = 1e-3 if units == "mm" else 1.0               # length: mm -> m (gravity, moments)
    if model.nsteps > 1:
        warns.append(f"{model.nsteps} steps: conditions of all steps combined (Cobra: a single step)")

    def sel_of(pname, k):
        """Selection of the case for the NSET k of the part pname (None for an isolated node)."""
        if isinstance(k, tuple):
            return None
        return {"type": "nset", "name": f"{name_map[pname]}.{k}"}

    def targets(ref):
        """(part, NSET) targets of a set reference (warning when not found)."""
        t = [(p, k) for p, k in _nset_targets(model, ref) if p in name_map]
        if not t:
            warns.append(f"set {ref} not found (or isolated node): ignored")
        return [(p, k) for p, k in t if not isinstance(k, tuple)]

    used_amp = set()
    # ---- *Boundary
    sym = {"ENCASTRE": ("encastre", None), "PINNED": ("pinned", None), "XSYMM": ("xsymm", None),
           "YSYMM": ("ysymm", None), "ZSYMM": ("zsymm", None), "XASYMM": ("velocity", "yz"),
           "YASYMM": ("velocity", "xz"), "ZASYMM": ("velocity", "xy")}
    for prm, data in model.bcs:
        typ = prm.get("TYPE", "DISPLACEMENT").upper()
        bamp = prm.get("AMPLITUDE", "") if typ == "VELOCITY" else ""
        for ln in data:
            tok = [x.strip() for x in ln.split(",")]
            if not tok or not tok[0]:
                continue
            ref = tok[0]
            word = tok[1].upper() if len(tok) > 1 else ""
            if word in sym:
                kind, dofs = sym[word]
                value = 0.0
            else:
                try:
                    d1 = int(_num(tok[1], 0)); d2 = int(_num(tok[2], d1)) if len(tok) > 2 and tok[2] else d1
                except IndexError:
                    continue
                value = _num(tok[3], 0.0) if len(tok) > 3 else 0.0
                dofs = "".join(_DOF[d - 1] for d in range(d1, d2 + 1) if 1 <= d <= 3)
                if not dofs:
                    continue                                  # rotations: irrelevant for solid elements
                if typ == "VELOCITY":
                    kind, value = "velocity", value * scale
                elif value != 0.0:
                    warns.append(f"*Boundary {ref}: non-zero prescribed displacement ({value:g}) not imported "
                                 "(prescribe a velocity)")
                    continue
                else:
                    kind = {"xyz": "encastre", "x": "xsymm", "y": "ysymm", "z": "zsymm"}.get(dofs, "velocity")
            tg = targets(ref)
            for pname, k in tg:
                bc = {"name": f"{ref} {word or typ.lower()}" if len(tg) == 1 else
                      f"{ref} {word or typ.lower()} ({name_map[pname]})",
                      "kind": kind, "selection": sel_of(pname, k), "dofs": dofs or BC_DOFS(kind), "value": value,
                      "amplitude": bamp if (kind == "velocity" and value != 0.0) else ""}
                out["bcs"].append(bc)
                if bc["amplitude"]:
                    used_amp.add(bamp)
    # ---- *Initial Conditions
    for prm, data in model.ics:
        typ = prm.get("TYPE", "").upper()
        if typ == "VELOCITY":
            vel = {}
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                if len(tok) >= 3 and tok[0]:
                    d = int(_num(tok[1], 0))
                    if 1 <= d <= 3:
                        vel.setdefault(tok[0], [0.0, 0.0, 0.0])[d - 1] = _num(tok[2]) * scale
            for ref, v in vel.items():
                for pname, k in targets(ref):
                    out["initial_velocities"].append({"name": f"{ref} velocity ({name_map[pname]})",
                                                      "selection": sel_of(pname, k), "velocity": v})
        elif typ == "TEMPERATURE":
            for ln in data:
                tok = [x.strip() for x in ln.split(",")]
                if len(tok) >= 2 and tok[0]:
                    for pname, k in targets(tok[0]):
                        out["initial_temperatures"].append({"name": f"{tok[0]} T0 ({name_map[pname]})",
                                                            "selection": sel_of(pname, k), "T": _num(tok[1])})
        else:
            warns.append(f"*Initial Conditions, type={typ or '?'} not supported (VELOCITY, TEMPERATURE)")
    # ---- loads
    for kw, prm, data in model.loads:
        amp = prm.get("AMPLITUDE", "")
        if prm.get("FOLLOWER") is not None and kw == "*CLOAD":
            warns.append("*Cload, follower: fixed-direction force")
        for ln in data:
            tok = [x.strip() for x in ln.split(",")]
            if len(tok) < 3 or not (tok[0] or (kw == "*DLOAD" and tok[1].upper() == "GRAV")):
                continue
            if kw == "*CLOAD":
                d = int(_num(tok[1], 0))
                if 4 <= d <= 6:                          # moment: couple of forces on the nodes of the set
                    vec = [0.0, 0.0, 0.0]; vec[d - 4] = _num(tok[2]) * fl   # N.mm -> N.m
                    for pname, k in targets(tok[0]):
                        out["loads"].append({"name": f"{tok[0]} M{d - 3} ({name_map[pname]})", "kind": "moment",
                                             "vector": vec, "selection": sel_of(pname, k), "amplitude": amp})
                        used_amp.add(amp)
                    warns.append(f"*Cload {tok[0]}, dof {d}: moment applied as a couple of forces on the set nodes "
                                 f"(no rotational dof; a single reference node cannot carry it)")
                    continue
                if not 1 <= d <= 3:
                    warns.append(f"*Cload {tok[0]}: degree of freedom {tok[1]} ignored")
                    continue
                vec = [0.0, 0.0, 0.0]; vec[d - 1] = _num(tok[2])
                for pname, k in targets(tok[0]):
                    out["loads"].append({"name": f"{tok[0]} F{d} ({name_map[pname]})", "kind": "force",
                                         "vector": vec, "distribution": "per_node", "selection": sel_of(pname, k),
                                         "amplitude": amp})
                    used_amp.add(amp)
                continue
            lab = tok[1].upper()
            if kw == "*DLOAD" and lab == "GRAV":
                vals = [_num(x) if x else 0.0 for x in (tok[3:6] + ["", "", ""])[:3]]
                g = _num(tok[2]) * fl                          # mm/s^2 -> m/s^2
                vec = [g * c for c in vals]
                if not any(vec):
                    warns.append(f"*Dload {tok[0]}, GRAV: zero vector ignored"); continue
                pn = next((p for p in name_map if tok[0] and p.upper() == tok[0].upper()), None)
                sel = {"type": "part", "name": name_map[pn]} if pn else {"type": "all"}
                if tok[0] and pn is None:
                    warns.append(f"*Dload {tok[0]}, GRAV: element set not resolved, gravity applied to the whole model")
                out["loads"].append({"name": "Gravity" + (f" ({name_map[pn]})" if pn else ""), "kind": "gravity",
                                     "vector": vec, "selection": sel, "amplitude": amp})
                used_amp.add(amp)
                continue
            if kw == "*DSLOAD" and lab == "P":
                sname = tok[0]
            elif kw == "*DLOAD" and re.fullmatch(r"P[1-6]", lab):
                sname = f"_DLOAD_{tok[0]}_{tok[1]}"
            else:
                warns.append(f"{kw[1:].title()} {tok[0]}, {tok[1]}: load type not supported (pressures P, Pn, GRAV)")
                continue
            nset = surface_nset_name(sname)
            hit = [p for p in model.parts if p.name in name_map and nset in p.nsets]
            if not hit:
                warns.append(f"pressure on {tok[0]}: surface not found")
            for p in hit:
                out["loads"].append({"name": f"{tok[0]} P ({name_map[p.name]})" if kw == "*DSLOAD" else
                                     f"{tok[0]} {lab} ({name_map[p.name]})", "kind": "pressure",
                                     "value": _num(tok[2]) * fp, "amplitude": amp,
                                     "surface": {"type": "nodes", "part": name_map[p.name],
                                                 "selection": {"type": "nset", "name": f"{name_map[p.name]}.{nset}"}}})
                used_amp.add(amp)
    # ---- amplitudes used
    for nm in sorted(a for a in used_amp if a):
        key = next((k for k in model.amplitudes if k.upper() == nm.upper()), None)
        if key is None:
            warns.append(f"amplitude {nm} not found: constant load / velocity")
            for ld in out["loads"] + out["bcs"]:
                if ld.get("amplitude") == nm:
                    ld["amplitude"] = ""
            continue
        prm, data = model.amplitudes[key]
        defin = prm.get("DEFINITION", "TABULAR").upper()
        vals = [float(x) for x in _tokens(data) if x]
        if defin not in ("TABULAR", "SMOOTH STEP") or len(vals) < 2:
            warns.append(f"amplitude {nm}: definition {defin} not supported, constant load / velocity")
            for ld in out["loads"] + out["bcs"]:
                if ld.get("amplitude") == nm:
                    ld["amplitude"] = ""
            continue
        if defin == "SMOOTH STEP":
            warns.append(f"amplitude {nm}: SMOOTH STEP interpolated linearly")
        pts = [[vals[i], vals[i + 1]] for i in range(0, len(vals) - 1, 2)]
        out["amplitudes"].append({"name": nm, "type": "table", "data": pts})
    for k in ("bcs", "initial_velocities", "initial_temperatures", "loads"):
        seen = {}
        for it in out[k]:                                  # unique names
            n = it["name"]; seen[n] = seen.get(n, 0) + 1
            if seen[n] > 1:
                it["name"] = f"{n}-{seen[n]}"
    msgs = []
    n = {k: len(v) for k, v in out.items() if v}
    if n:
        lab = {"bcs": "boundary condition(s)", "initial_velocities": "initial velocity(ies)",
               "initial_temperatures": "initial temperature(s)", "loads": "load(s)",
               "amplitudes": "amplitude(s)"}
        msgs.append("Imported: " + ", ".join(f"{v} {lab[k]}" for k, v in n.items()))
    return out, msgs + list(dict.fromkeys(warns))


def BC_DOFS(kind):
    """Degrees of freedom of a boundary condition kind."""
    return {"encastre": "xyz", "pinned": "xyz", "xsymm": "x", "ysymm": "y", "zsymm": "z"}.get(kind, "xyz")


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def _rows(data):
    """Data lines as lists of numbers (empty fields -> 0)."""
    out = []
    for ln in data:
        row = []
        for x in ln.split(","):
            x = x.strip()
            if x == "":
                row.append(0.0)
                continue
            try:
                row.append(float(x))
            except ValueError:
                row.append(x)
        out.append(row)
    return out


def _flat_nums(data):
    """All the numbers of data lines (non-numeric fields skipped)."""
    vals = []
    for ln in data:
        for x in ln.split(","):
            x = x.strip()
            if x:
                try:
                    vals.append(float(x))
                except ValueError:
                    pass
    return vals


def _family_for(mods):
    """First material family that allows all the chosen models (otherwise "other")."""
    from .materials import FAMILIES, allowed_models
    for fam in ("metal", "polymer", "composite", "elastomer", "ceramic"):
        if all(m in allowed_models(fam, cat) for cat, m in mods.items()):
            return fam
    return "other"


def _material_spec(name, opts, scale, warns):
    """Cobra specification (dict) of a *Material, or None if it cannot be converted."""
    from .materials import default_module, normalize, VUMAT_DEFAULTS
    mm = abs(scale - 1e-3) < 1e-12
    fs = 1e6 if mm else 1.0                 # stresses, moduli: MPa -> Pa
    frho = 1e12 if mm else 1.0              # t/mm^3 -> kg/m^3
    fv = 1e-3 if mm else 1.0                # mm/s -> m/s
    fcp = 1e-6 if mm else 1.0               # mJ/(t.K) -> J/(kg.K)
    o = {}
    for kw, prm, data in opts:
        o.setdefault(kw, []).append((prm, data))

    def first(kw):
        """(params, data) of the first option kw of the material, or (None, None)."""
        return o[kw][0] if kw in o else (None, None)

    W = lambda m: warns.append(f"material {name}: {m}")     # noqa: E731
    rho = 0.0
    prm, data = first("*DENSITY")
    if data:
        v = _flat_nums(data[:1])
        rho = v[0] * frho if v else 0.0
    if rho <= 0:
        W("*Density missing: ρ to be given")
        rho = 1000.0
    T0 = 293.0
    # ---- VUMAT
    if "*USER MATERIAL" in o:
        prm, data = first("*USER MATERIAL")
        props = _flat_nums(data)
        nc = int(_num(prm.get("CONSTANTS"), len(props)))
        if nc != len(props):
            W(f"*User Material: constants={nc} but {len(props)} values read")
        v = dict(VUMAT_DEFAULTS)
        v.update(units="mm" if mm else "SI", props=props)
        dprm, ddata = first("*DEPVAR")
        if ddata is not None:
            dv = _flat_nums(ddata[:1])
            v["nstatev"] = int(dv[0]) if dv else 0
            v["delete_sdv"] = int(_num(dprm.get("DELETE"), 0))
        if len(props) >= 2 and props[0] > 0 and 0.0 < props[1] < 0.5:
            v["E"], v["nu"] = props[0] * fs, props[1]
            W(f"VUMAT: E = PROPS(1), ν = PROPS(2) assumed (time step) — to be checked")
        else:
            W("VUMAT: E and ν (time step, hourglass) to be given")
        W("VUMAT: source file to be given")
        extra = [k for k in o if k not in ("*DENSITY", "*USER MATERIAL", "*DEPVAR")]
        if extra:
            W(f"options ignored with the VUMAT: {', '.join(k[1:].title() for k in extra)}")
        return {"family": "user", "rho": rho, "T0": T0, "vumat": v}
    mods = {}
    spec = {"rho": rho, "T0": T0}

    def put(cat, model, **params):
        """Set the model of a category with its parameters."""
        mods[cat] = model
        d = default_module(cat, model)
        d["params"].update({k: float(x) for k, x in params.items()})
        spec[cat] = d

    # ---- elasticity
    prm, data = first("*ELASTIC")
    if data is not None:
        typ = prm.get("TYPE", "ISOTROPIC").upper()
        v = _flat_nums(data)
        if len(data) > 1 and typ == "ISOTROPIC":
            W("temperature-dependent *Elastic: first line kept")
        if typ == "ISOTROPIC" and len(v) >= 2:
            put("elasticity", "isotropic", E=v[0] * fs, nu=v[1])
        elif typ == "ENGINEERING CONSTANTS" and len(v) >= 9:
            put("elasticity", "orthotropic", E1=v[0] * fs, E2=v[1] * fs, E3=v[2] * fs, nu12=v[3], nu13=v[4],
                nu23=v[5], G12=v[6] * fs, G13=v[7] * fs, G23=v[8] * fs)
        elif typ == "LAMINA" and len(v) >= 6:
            E1, E2, nu12, G12, G13, G23 = v[:6]
            nu23 = min(max(E2 / (2 * G23) - 1.0, 0.0), 0.49) if G23 > 0 else 0.4
            put("elasticity", "orthotropic", E1=E1 * fs, E2=E2 * fs, E3=E2 * fs, nu12=nu12, nu13=nu12, nu23=nu23,
                G12=G12 * fs, G13=G13 * fs, G23=G23 * fs)
            W(f"*Elastic LAMINA: E3 = E2, ν13 = ν12, ν23 = E2/(2 G23) − 1 = {nu23:.3g}")
        else:
            W(f"*Elastic type={typ} not supported")
    prm, data = first("*HYPERELASTIC")
    if data is not None:
        v = _flat_nums(data)
        if "NEO HOOKE" in prm and len(v) >= 2:
            put("elasticity", "neo_hooke", mu=2 * v[0] * fs, K=(2.0 / v[1]) * fs if v[1] > 0 else 1e9)
        elif "MOONEY-RIVLIN" in prm and len(v) >= 3:
            put("elasticity", "mooney_rivlin", C10=v[0] * fs, C01=v[1] * fs,
                K=(2.0 / v[2]) * fs if v[2] > 0 else 1e9)
        elif "YEOH" in prm and len(v) >= 4:
            put("elasticity", "yeoh", C10=v[0] * fs, C20=v[1] * fs, C30=v[2] * fs,
                K=(2.0 / v[3]) * fs if v[3] > 0 else 1e9)
        elif ("ARRUDA-BOYCE" in prm or "ARRUDA BOYCE" in prm) and len(v) >= 3:
            put("elasticity", "arruda_boyce", mu=v[0] * fs, lambda_m=v[1], K=(2.0 / v[2]) * fs if v[2] > 0 else 1e9)
        elif "OGDEN" in prm:
            try:
                n = int(float(prm.get("N", "1") or 1))
            except ValueError:
                n = 1
            if 1 <= n <= 3 and len(v) >= 2 * n + 1:
                d1 = v[2 * n]
                K = (2.0 / d1) * fs if d1 > 0 else 1e9
                if n <= 2:
                    mu2, a2 = (v[2] * fs, v[3]) if n == 2 else (0.0, 1.0)
                    put("elasticity", "ogden2", mu1=v[0] * fs, alpha1=v[1], mu2=mu2, alpha2=a2, K=K)
                else:
                    put("elasticity", "ogden3", mu1=v[0] * fs, alpha1=v[1], mu2=v[2] * fs, alpha2=v[3],
                        mu3=v[4] * fs, alpha3=v[5], K=K)
            else:
                W(f"*Hyperelastic OGDEN N={n}: 1 to 3 terms supported")
        else:
            W("*Hyperelastic: NEO HOOKE, MOONEY-RIVLIN, YEOH, ARRUDA-BOYCE and OGDEN (N ≤ 3, coefficients) "
              "are supported")
    if "elasticity" not in mods:
        W("no convertible elasticity: material not imported")
        return None
    # ---- plasticity
    prm, data = first("*PLASTIC")
    if data is not None:
        hard = prm.get("HARDENING", "ISOTROPIC").upper()
        rows = [r for r in _rows(data) if r and all(isinstance(x, float) for x in r[:2])]
        if hard == "JOHNSON COOK":
            v = _flat_nums(data)
            v += [0.0] * (6 - len(v))
            A, B, n, m, Tm, Tt = v[:6]
            put("hardening", "ludwik", A=A * fs, B=B * fs, n=n)
            if m > 0 and Tm > Tt:
                put("softening", "johnson_cook", m=m, Tref=Tt, Tmelt=Tm)
                T0 = Tt if Tt > 0 else T0
        elif hard == "ISOTROPIC" and rows:
            if any(len(r) > 2 for r in rows):
                W("temperature / rate dependent *Plastic: extra columns ignored")
            sig = np.array([r[0] for r in rows]) * fs
            ep = np.array([r[1] if len(r) > 1 else 0.0 for r in rows])
            if len(rows) == 1 or np.allclose(sig, sig[0]):
                put("hardening", "perfect", sy0=sig[0])
            elif len(rows) == 2:
                put("hardening", "linear", sy0=sig[0], H=(sig[1] - sig[0]) / max(ep[1] - ep[0], 1e-30))
            else:
                order = np.argsort(ep, kind="stable")
                ep, sig = ep[order], sig[order]
                keep = np.r_[True, np.diff(ep) > 0]           # duplicated strains: first value kept
                if not keep.all():
                    W("tabular *Plastic: repeated plastic strains removed")
                ep, sig = ep[keep], sig[keep]
                put("hardening", "tabular")
                spec["hardening"]["params"]["table"] = [[float(a), float(b)] for a, b in zip(ep, sig)]
                W(f"tabular *Plastic ({ep.size} points) read as piecewise-linear hardening (power-law trend "
                  "beyond the last point)")
        else:
            W(f"*Plastic hardening={hard} not supported (tabular isotropic or JOHNSON COOK)")
        if mods.get("elasticity") != "isotropic" and "hardening" in mods:
            W("J2 plasticity incompatible with the chosen elasticity: ignored")
            mods.pop("hardening"); spec.pop("hardening")
    prm, data = first("*RATE DEPENDENT")
    if data is not None and "hardening" in mods:
        typ = prm.get("TYPE", "POWER LAW").upper()
        v = _flat_nums(data)
        if typ == "JOHNSON COOK" and len(v) >= 2:
            put("rate", "johnson_cook", C=v[0], epsdot0=v[1])
        elif typ == "POWER LAW" and len(v) >= 2:
            put("rate", "cowper_symonds", D=v[0], p=v[1])
        else:
            W(f"*Rate Dependent type={typ} not supported")
    # ---- thermal
    cp = None
    prm, data = first("*SPECIFIC HEAT")
    if data:
        v = _flat_nums(data[:1])
        cp = v[0] * fcp if v else None
    prm, data = first("*INELASTIC HEAT FRACTION")
    if "hardening" in mods and cp:
        chi = _flat_nums(data[:1])[0] if data else 0.9
        put("heating", "adiabatic", Cp=cp, chi=chi)
    # ---- equation of state
    prm, data = first("*EOS")
    if data is not None:
        typ = prm.get("TYPE", "").upper()
        v = _flat_nums(data)
        if typ == "USUP" and len(v) >= 3:
            put("eos", "gruneisen", C0=v[0] * fv, S1=v[1], S2=0.0, S3=0.0, gamma0=v[2], a=0.0)
        else:
            W(f"*Eos type={typ} not supported (USUP)")
    # ---- failure
    for prm, data in o.get("*DAMAGE INITIATION", []):
        crit = prm.get("CRITERION", "").upper()
        v = _flat_nums(data)
        if crit == "JOHNSON COOK" and len(v) >= 5:
            v += [0.0] * (8 - len(v))
            d1, d2, d3, d4, d5, Tm, Tt, e0 = v[:8]
            put("failure", "johnson_cook", D1=d1, D2=d2, D3=d3, D4=d4, D5=d5, epsdot0=e0 or 1.0,
                Tref=Tt or 293.0, Tmelt=Tm or 1800.0)
        elif crit == "DUCTILE" and v:
            put("failure", "peeq", eps_f=v[0])
            W("*Damage Initiation DUCTILE: εf = first value (no triaxiality dependence)")
        elif crit == "HASHIN" and len(v) >= 6:
            put("failure", "hashin", Xt=v[0] * fs, Xc=v[1] * fs, Yt=v[2] * fs, Yc=v[3] * fs, S12=v[4] * fs,
                S23=v[5] * fs)
        elif crit == "MAXPS" and v:
            put("failure", "principal_stress", sigma_t=v[0] * fs)
        else:
            W(f"*Damage Initiation criterion={crit} not supported (JOHNSON COOK, DUCTILE, HASHIN, MAXPS)")
    for prm, data in o.get("*SHEAR FAILURE", []):
        v = _flat_nums(data)
        if prm.get("TYPE", "").upper() == "JOHNSON COOK" and len(v) >= 5 and "failure" not in mods:
            put("failure", "johnson_cook", D1=v[0], D2=v[1], D3=v[2], D4=v[3], D5=v[4])
    if "failure" in mods:
        W(f"failure {mods['failure']}: erosion ε_max = {spec['failure']['params']['eps_max']:g} (to be adjusted)")
    known = {"*DENSITY", "*ELASTIC", "*HYPERELASTIC", "*PLASTIC", "*RATE DEPENDENT", "*SPECIFIC HEAT",
             "*INELASTIC HEAT FRACTION", "*EOS", "*DAMAGE INITIATION", "*SHEAR FAILURE", "*DAMAGE EVOLUTION",
             "*CONDUCTIVITY", "*EXPANSION", "*DEPVAR"}
    extra = [k for k in o if k not in known]
    if extra:
        W(f"options not imported: {', '.join(k[1:].title() for k in extra)}")
    spec["family"] = _family_for(mods)
    spec["T0"] = T0
    spec["description"] = "imported from an .inp"
    return normalize(spec)


def inp_materials(model, scale=1.0):
    """Materials of the .inp converted to the cobra format. Returns ({name: spec}, messages)."""
    from .materials import validate
    warns, out = [], {}
    for name, opts in model.materials.items():
        try:
            spec = _material_spec(name, opts, scale, warns)
        except Exception as exc:  # noqa: BLE001
            warns.append(f"material {name}: not imported ({exc})")
            continue
        if spec is None:
            continue
        if spec.get("family") != "user":
            try:
                validate(spec)
            except ValueError as exc:
                warns.append(f"material {name}: {exc}")
        out[name] = spec
    msgs = [f"Imported materials: {', '.join(out)}"] if out else []
    return out, msgs + warns

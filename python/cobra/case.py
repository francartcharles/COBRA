"""Description of a computation case, independent of the graphical interface.

A case is a JSON-serialisable dictionary (.cobra.json file):

    {
      "parts": [
        {"name": "Projectile", "material": "Copper",
         "sources": [ {"source": "generator", "generator": "quarter_cylinder", "params": {...}, "element": "C3D8R"}
                    | {"source": "inp", "path": "a.inp", "instance": "Part-1-1" | null, "scale": 0.001}
                    | {"source": "npz", "path": "m.npz", "scale": 1.0} ],
         "translate": [0, 0, 0], "merge_tol": 1e-9,
         "hourglass": {"type": "stiffness", "qv": 0.1, "qs": 0.05,
                       "tangent": False, "tangent_min": 0.05}   (optional: otherwise setting of the computation),
         "integration": "reduced" | "full"   (hexahedra: C3D8R + hourglass control, or C3D8 fully integrated),
         "point_deletion": "first" | "all" | "split"   (C3D8 / CPE4...: element deleted at the first or at the last
                                         failed point, or node splitting: the failed point splits its node),
         "split": {"reserve": 1.0, "contact": "hard" | "penalty" | "none", "mu": 0.0, "Gf": 0.0}   (node
                                         splitting: reserve of nodes as a fraction of the nodes of the part,
                                         contact between the lips, cohesive release energy of the lips),
         "partial_hourglass": true           (C3D8 "all": hourglass control of the partly failed elements)}
      ],
      "materials": {"Copper": {...modular law, see materials.py...}},
      "bcs": [{"name", "selection", "dofs", "value", "amplitude": ""}],   (velocity: v(t) = value x amplitude(t))
      "initial_velocities": [{"name", "selection", "velocity": [vx, vy, vz]}],
      "loads": [{"name", "kind": "pressure", "value": p, "surface": {...see loads.py}, "amplitude": ""},
                {"name", "kind": "traction", "value": t, "direction": [dx, dy, dz], "surface": {...}},
                {"name", "kind": "force", "vector": [fx, fy, fz], "distribution": "total"|"per_node",
                 "selection": {...}, "amplitude": "ramp"},
                {"name", "kind": "moment", "vector": [mx, my, mz], "selection": {...}},   (couple of forces)
                {"name", "kind": "gravity", "vector": [gx, gy, gz], "selection": {...}}], (m/s^2)
      "amplitudes": [{"name": "ramp", "type": "table", "data": [[0, 0], [1e-5, 1]]},
                     {"name": "sine", "type": "expression", "expr": "sin(2*pi*1e4*t)"}],
      "control": {"t_end", "n_frames", "dt_scale", "hourglass_type", "hourglass", "hourglass_stiffness",
                  "bv1", "bv2", "threads"},
      "workdir": "runs/my_case"
    }

A part gathers one or more sources: several sources (or an .inp with several instances without "instance")
are MERGED into a single mesh (coincident nodes within merge_tol). Distinct parts stay independent: without
contact, they do not interact.

Node selections (optional "part" key to restrict to one part):
    {"type": "all"} | {"type": "part", "name": "..."}
    {"type": "plane", "axis": "x"|"y"|"z", "value": 0.0, "tol": 1e-9}
    {"type": "box", "min": [x, y, z], "max": [x, y, z]}
    {"type": "cylinder", "axis": "z", "radius_min": 0.0, "radius_max": 1.0}
    {"type": "nset", "name": "Part.NSET"}
    {"type": "nodes", "ids": [...], "nnode": N}                (selection with the mouse)

All quantities are in consistent SI units (m, kg, s, Pa, K). The module also builds the meshes of the parts
(build_mesh), the solver model (build_model), checks the case before a run (check_case) and computes the mesh
seeds and partition lines shown before meshing.
"""
from __future__ import annotations

import copy
import json
import os
import math
from pathlib import Path

import numpy as np

from . import meshgen
from . import materials as matlib
from .model import Model, Control, COHESIVE_DEFAULTS
from .loads import surface_faces, amplitude_table

AXES = {"x": 0, "y": 1, "z": 2}

MESH_GENERATORS = {
    "quarter_cylinder": {
        "label": "Quarter cylinder (z axis, symmetries x=0 and y=0)",
        "params": {"R": 3.81e-3, "L": 25.4e-3, "n_core": 4, "n_ring": 4, "n_z": 50}},
    "box": {
        "label": "Box",
        "params": {"lx": 10e-3, "ly": 10e-3, "lz": 10e-3, "nx": 10, "ny": 10, "nz": 10}},
    "rectangle": {
        "label": "Rectangle (2D models; axisymmetric: x = radius, y = axis)",
        "params": {"lx": 10e-3, "ly": 10e-3, "nx": 10, "ny": 10}, "dims": ("2D", "AXI")},
}
for _g in MESH_GENERATORS.values():
    _g.setdefault("dims", ("3D",))

# Model types: 3D, plane (2D: plane strain / plane stress per part), axisymmetric (x = radius, y = axis)
MODEL_TYPES = {"3D": "3D", "2D": "2D planar", "AXI": "2D axisymmetric"}
PLANE_FORMULATIONS = {"strain": "Plane strain", "stress": "Plane stress"}


def model_type(case: dict) -> str:
    """Model type of the case ("3D" when not specified)."""
    t = str(case.get("model_type") or "3D").upper()
    return t if t in MODEL_TYPES else "3D"


def generators_for(dim: str) -> dict:
    """Mesh generators available for a model type."""
    return {k: v for k, v in MESH_GENERATORS.items() if dim in v["dims"]}


def default_element(dim: str) -> str:
    """Default element of a new source for a model type."""
    return {"3D": "C3D8R", "2D": "CPE4R", "AXI": "CAX4R"}.get(dim, "C3D8R")


def element_choices(dim: str) -> list:
    """Element types offered for a model type (2D: the shape and integration; the formulation comes from the
    model type and the part: plane strain / plane stress / axisymmetric)."""
    if dim == "3D":
        return ["C3D8R", "C3D8", "C3D4"]
    pre = "CAX" if dim == "AXI" else "CPE"
    return [pre + "4R", pre + "4", pre + "3"]

# Types of boundary conditions -> (label, blocked directions; None = free choice)
# For solid elements (without rotations), clamped and pinned conditions block the same degrees of freedom (U1
# = U2 = U3 = 0).
BC_KINDS = {
    "encastre": ("Encastre (U1 = U2 = U3 = 0)", "xyz"),
    "pinned": ("Pinned (U1 = U2 = U3 = 0)", "xyz"),
    "xsymm": ("X symmetry (U1 = 0)", "x"),
    "ysymm": ("Y symmetry (U2 = 0)", "y"),
    "zsymm": ("Z symmetry (U3 = 0)", "z"),
    "velocity": ("Prescribed velocity", None),
    # translations and rotations free or blocked per axis; blocked rotation: rigid coupling of the selection
    # to its centre of mass (solid elements have no rotational dof)
    "displacement": ("Displacement / rotation (U1-U3, UR1-UR3 free or blocked)", None),
}

INTERACTION_DEFAULTS = {
    "tie": {"tol": 0.0},                                                  # 0 = automatic
    "cohesive": {"tol": 0.0, **COHESIVE_DEFAULTS, "contact_after": True, "mu": 0.0},
    "contact": {"normal": "hard", "mu": 0.0, "ktfac": 0.5, "kfac": 0.1, "xi": 0.1, "symmetric": True,
                "adjust": True},
    # general contact: one symmetric pair per pair of parts (parts = []: all the parts)
    "general": {"parts": [], "normal": "hard", "mu": 0.0, "ktfac": 0.5, "kfac": 0.1, "xi": 0.1, "adjust": True,
                "self_contact": False, "skip_bonded": True},
}


#: interaction properties: named, shared parameter set used by several interactions; editing the property
#: updates all the interactions that use it. Kind of property -> interaction types concerned, and parameters
#: carried by the property (the geometry - parts, position tolerance, symmetry - stays specific to each
#: interaction).
PROPERTY_TYPES = {"contact": ("contact", "general"), "cohesive": ("cohesive",)}
PROPERTY_KEYS = {"contact": ("normal", "mu", "ktfac", "kfac", "xi", "adjust"),
                 "cohesive": tuple(COHESIVE_DEFAULTS) + ("contact_after", "mu")}


def property_kind(it_type: str):
    """Kind of property applicable to an interaction type (None for a Tie)."""
    return next((k for k, types in PROPERTY_TYPES.items() if it_type in types), None)


def property_defaults(kind: str) -> dict:
    """Default parameters of a property of the given kind (contact or cohesive)."""
    src = INTERACTION_DEFAULTS["contact" if kind == "contact" else "cohesive"]
    return {k: src[k] for k in PROPERTY_KEYS[kind]}


def find_property(case: dict, name: str, kind: str | None = None):
    """Interaction property of the case with this name (and kind), or None."""
    for p in case.get("interaction_properties", []):
        if p.get("name") == name and (kind is None or p.get("kind") == kind):
            return p
    return None


def apply_properties(case: dict) -> list[str]:
    """Copy the parameters of each property into the interactions that reference it; returns the names of the
    interactions whose property cannot be found (reference removed, parameters kept).
    """
    missing = []
    for it in case.get("interactions", []):
        name = it.get("property")
        if not name:
            continue
        kind = property_kind(it.get("type", ""))
        prop = find_property(case, name, kind) if kind else None
        if prop is None:
            missing.append(it.get("name", ""))
            it.pop("property", None)
            continue
        vals = {**property_defaults(kind), **prop}
        it.update({k: vals[k] for k in PROPERTY_KEYS[kind]})
    return missing


def _material_side(nodes, conns, ids):
    """Mean of the centres of the elements around each node of ids (nan without element)."""
    acc = np.zeros((nodes.shape[0], 3)); cnt = np.zeros(nodes.shape[0])
    for c in conns:
        c = np.asarray(c)
        cen = nodes[c].mean(axis=1)
        for k in range(c.shape[1]):
            np.add.at(acc, c[:, k], cen); np.add.at(cnt, c[:, k], 1.0)
    ids = np.asarray(ids)
    with np.errstate(invalid="ignore", divide="ignore"):
        return acc[ids] / cnt[ids][:, None]


def _facing(nodes, mt, st, mconn, sconn):
    """Master triangles mt (n, 3) facing the slave triangles st (n, 3) on which their centres project: the master
    and slave materials (centres of the elements around the nodes of each triangle) lie on opposite sides of the
    plane of the master triangle (2D segments (a, b, b): normal (b - a) x e_z)."""
    a, b, c = (nodes[mt[:, i]] for i in range(3))
    nrm = np.cross(b - a, c - a)
    seg = mt[:, 2] == mt[:, 1]
    d = b - a
    nrm[seg] = np.column_stack([d[seg, 1], -d[seg, 0], np.zeros(int(seg.sum()))])
    cen = (a + b + c) / 3.0
    um = np.nanmean(np.stack([_material_side(nodes, mconn, mt[:, i]) for i in range(3)]), axis=0) - cen
    us = np.nanmean(np.stack([_material_side(nodes, sconn, st[:, i]) for i in range(3)]), axis=0) - cen
    pm, ps = np.einsum("ij,ij->i", nrm, um), np.einsum("ij,ij->i", nrm, us)
    ok = ~(np.isfinite(pm) & np.isfinite(ps))          # no information: kept
    return ok | (pm * ps < 0)


def assign_material(case: dict, parts, material: str) -> int:
    """Give the material to the named parts; returns the number of parts changed."""
    if material not in case.get("materials", {}):
        raise ValueError(f"unknown material '{material}'")
    names, n = set(parts), 0
    for p in case.get("parts", []):
        if p.get("name") in names and p.get("material") != material:
            p["material"] = material
            n += 1
    return n


def copy_interaction_params(case: dict, rows, src: dict) -> tuple[int, int]:
    """Copy the behaviour parameters of the interaction src (contact / cohesive law or interaction property, Tie
    tolerance) to the interactions of the given rows of the same kind. The geometry of each interaction (name,
    parts, symmetry, position tolerance of contacts and cohesive interfaces) is kept. Returns (changed, skipped
    of another kind)."""
    kind = property_kind(src.get("type", ""))
    keys = PROPERTY_KEYS[kind] if kind else ("tol",)
    n = skipped = 0
    for r in rows:
        it = case["interactions"][r]
        if it is src:
            continue
        ok = property_kind(it.get("type", "")) == kind if kind else it.get("type") == src.get("type")
        if not ok:
            skipped += 1
            continue
        it.update({k: copy.deepcopy(src[k]) for k in keys if k in src})
        if kind and src.get("property"):
            it["property"] = src["property"]
        else:
            it.pop("property", None)
        n += 1
    return n, skipped


def properties_from_import(case: dict, its: list) -> list[str]:
    """Interactions imported from an .inp: one interaction property per *Surface Interaction (and per kind:
    contact / cohesive), assigned to the interactions that use it. An existing property with the same name, kind
    and values is reused. Returns the names of the created properties.
    """
    props = case.setdefault("interaction_properties", [])
    created, by_key = [], {}
    for it in its:
        src = it.pop("_inp_prop", "") or ""
        kind = property_kind(it.get("type", ""))
        if not src or not kind:
            continue
        vals = {**property_defaults(kind), **{k: it[k] for k in PROPERTY_KEYS[kind] if k in it}}
        key = (src, kind, json.dumps(vals, sort_keys=True, default=str))
        if key not in by_key:
            name = None
            for p in props:
                pv = {**property_defaults(kind), **{k: p[k] for k in PROPERTY_KEYS[kind] if k in p}}
                if p.get("kind") == kind and p.get("name", "").split(" (")[0] == src and pv == vals:
                    name = p["name"]; break
            if name is None:
                taken = {p["name"] for p in props}
                name = src if src not in taken else f"{src} ({kind})"
                k = 2
                while name in taken:
                    name = f"{src} ({kind} {k})"; k += 1
                props.append({"name": name, "kind": kind, **vals})
                created.append(name)
            by_key[key] = name
        it["property"] = by_key[key]
    return created


def property_users(case: dict, name: str) -> list:
    """Interactions that use the property name."""
    return [it for it in case.get("interactions", []) if it.get("property") == name]


def interaction_parts(it, all_parts) -> list:
    """Parts concerned by an interaction (master, slave; list of the general contact)."""
    if it.get("type") == "general":
        lst = it.get("parts") or list(all_parts)
        return [p for p in lst if p in set(all_parts)]
    return [p for p in (it.get("master"), it.get("slave")) if p]


def general_pairs(it, all_parts, interactions):
    """Pairs (a, b) of parts of a general contact, without the pairs already bonded (Tie, cohesive interface
    with contact after failure) if skip_bonded, nor those that have an explicit contact.
    """
    parts = interaction_parts(it, all_parts)
    taken = set()
    for o in interactions:
        if o is it:
            continue
        t = o.get("type")
        if t == "contact" or (it.get("skip_bonded", True) and t in ("tie", "cohesive")):
            taken.add(frozenset((o.get("master"), o.get("slave"))))
    out = [(a, b) for i, a in enumerate(parts) for b in parts[i + 1:] if frozenset((a, b)) not in taken]
    if it.get("self_contact"):
        out += [(a, a) for a in parts if frozenset((a,)) not in taken]
    return out

CONTROL_DEFAULTS = {"t_end": 80e-6, "n_frames": 40, "dt_scale": 0.9, "hourglass_type": "viscous",
                    "hourglass": 0.1, "hourglass_stiffness": 0.05, "bv1": 0.06, "bv2": 1.2, "threads": 0,
                    "output_mode": "count", "output_dt": 2e-6}


def default_case() -> dict:
    """Default case: copper Taylor bar at 190 m/s."""
    return {
        "parts": [{"name": "Bar", "material": "OFHC copper",
                   "sources": [{"source": "generator", "generator": "quarter_cylinder",
                                "params": dict(MESH_GENERATORS["quarter_cylinder"]["params"]), "element": "C3D8R"}],
                   "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9}],
        "materials": {"OFHC copper": {**copy.deepcopy(matlib.PRESETS["OFHC copper (Johnson-Cook 1983)"]),
                                      "preset": "OFHC copper (Johnson-Cook 1983)"}},
        "bcs": [
            {"name": "Symmetry x=0", "kind": "xsymm",
             "selection": {"type": "plane", "axis": "x", "value": 0.0, "tol": 1e-9}, "dofs": "x", "value": 0.0},
            {"name": "Symmetry y=0", "kind": "ysymm",
             "selection": {"type": "plane", "axis": "y", "value": 0.0, "tol": 1e-9}, "dofs": "y", "value": 0.0},
            {"name": "Rigid wall z=0", "kind": "zsymm",
             "selection": {"type": "plane", "axis": "z", "value": 0.0, "tol": 1e-9}, "dofs": "z", "value": 0.0},
        ],
        "initial_velocities": [
            {"name": "Projectile", "selection": {"type": "all"}, "velocity": [0.0, 0.0, -190.0]},
        ],
        "initial_temperatures": [],
        "interactions": [],
        "control": dict(CONTROL_DEFAULTS),
        "workdir": "runs/gui_case",
        "model_type": "3D",
    }


def empty_case() -> dict:
    """Empty case (start of the interface, "New")."""
    return {"parts": [], "materials": {}, "bcs": [], "initial_velocities": [], "initial_temperatures": [],
            "interactions": [], "interaction_properties": [], "loads": [], "sets": [], "amplitudes": [],
            "control": dict(CONTROL_DEFAULTS),
            "workdir": "runs/gui_case", "model_type": "3D"}


def migrate(case: dict) -> dict:
    """Convert a case of the old format (a single "mesh" and a single "material") and complete missing keys."""
    case = copy.deepcopy(case)
    if "mesh" in case and "parts" not in case:
        mat = matlib.normalize(case.pop("material"))
        name = case.get("material_name", "Material-1")
        case["materials"] = {name: mat}
        case["parts"] = [{"name": "Part-1", "material": name, "sources": [case.pop("mesh")],
                          "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9}]
    case.setdefault("materials", {})
    case["materials"] = {k: matlib.normalize(v) for k, v in case["materials"].items()}
    case.setdefault("bcs", [])
    for bc in case["bcs"]:
        bc.setdefault("kind", "velocity")
        bc["dofs"], bc["value"] = bc_dofs(bc)
        if bc["kind"] == "displacement":
            bc.setdefault("rdofs", "")
    case.setdefault("initial_temperatures", [])
    case.setdefault("interactions", [])
    for it in case["interactions"]:
        for k, v in INTERACTION_DEFAULTS[it["type"]].items():
            it.setdefault(k, v)
    case.setdefault("interaction_properties", [])
    for pr in case["interaction_properties"]:
        for k, v in property_defaults(pr.get("kind", "contact")).items():
            pr.setdefault(k, v)
    apply_properties(case)
    case.setdefault("initial_velocities", [])
    case.setdefault("loads", [])
    case.setdefault("sets", [])
    case.setdefault("amplitudes", [])
    for ld in case["loads"]:
        ld.setdefault("amplitude", "")
        if ld.get("kind") == "force":
            ld.setdefault("distribution", "total")
    for bc in case.get("bcs", []):
        bc.setdefault("amplitude", "")
    ctrl = dict(CONTROL_DEFAULTS)
    ctrl.update(case.get("control", {}))
    case["control"] = ctrl
    case.setdefault("workdir", "runs/gui_case")
    case["model_type"] = model_type(case)              # not specified: 3D
    for p in case.get("parts", []):
        p.setdefault("translate", [0.0, 0.0, 0.0])
        p.setdefault("merge_tol", 1e-9)
        p.setdefault("transforms", [])
        if any(v != 0 for v in p["translate"]):          # old translation -> assembly list
            p["transforms"].insert(0, {"type": "translate", "vector": [float(v) for v in p["translate"]]})
            p["translate"] = [0.0, 0.0, 0.0]
    return case


def bc_dofs(bc: dict):
    """Effective (directions, value) of a boundary condition."""
    kind = bc.get("kind", "velocity")
    fixed = BC_KINDS[kind][1]
    if fixed is not None:
        return fixed, 0.0
    if kind == "displacement":
        return bc.get("dofs", ""), 0.0
    return bc.get("dofs", "xyz"), float(bc.get("value", 0.0))


#: keys of the case whose (string) values are file paths: mesh / CAD sources, VUMAT and vudegrade sources
FILE_KEYS = ("path", "file", "degrade_file")


def _where(chain) -> str:
    """Readable description of the place of a file in the case (part / material...)."""
    head = chain[0] if chain else ""
    if head == "parts" and len(chain) > 1:
        return f"part '{chain[1]}'"
    if head == "materials" and len(chain) > 1:
        return f"material '{chain[1]}'"
    return " / ".join(str(c) for c in chain[:2]) or "case"


def referenced_files(case: dict) -> list:
    """Files referenced by the case: [(location tuple, key, path text, description)], in the order of the case.
    location: keys / indices of the dict holding the path."""
    out = []

    def walk(obj, loc, chain):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in FILE_KEYS and isinstance(v, str) and v.strip():
                    out.append((loc, k, v, _where(chain)))
                elif isinstance(v, (dict, list)):
                    walk(v, loc + (k,), chain + ([obj.get("name", k)] if k != "sources" else []))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                nm = v.get("name", i) if isinstance(v, dict) else i
                walk(v, loc + (i,), chain + [nm])
    for key in ("parts", "materials"):
        walk(case.get(key, {}), (key,), [key])
    return out


def resolve_file(text: str, base_dir=None) -> Path:
    """Path of a file of the case (relative paths: relative to the folder of the case file)."""
    p = Path(text)
    if base_dir is not None and not p.is_absolute():
        p = Path(base_dir) / p
    return p


def missing_files(case: dict, base_dir=None) -> dict:
    """{path text: [descriptions of its users]} of the files of the case that do not exist."""
    out = {}
    for _, _, txt, where in referenced_files(case):
        if not resolve_file(txt, base_dir).exists():
            users = out.setdefault(txt, [])
            if where not in users:
                users.append(where)
    return out


def relocate_file(case: dict, old: str, new) -> int:
    """Replace the path text old by new everywhere in the case (in place); returns the number of replacements."""
    n = 0
    for loc, key, txt, _ in referenced_files(case):
        if txt == old:
            d = case
            for k in loc:
                d = d[k]
            d[key] = str(new)
            n += 1
    return n


def search_missing(case: dict, folders, base_dir=None, recursive: bool = True) -> dict:
    """Look for the missing files of the case by name in folders (sub-folders included when recursive), and
    relocate the ones found (in place). Returns {old path text: new path}."""
    found = {}
    for old in list(missing_files(case, base_dir)):
        name = Path(old.replace("\\", "/")).name
        for d in folders:
            d = Path(d)
            cands = [d / name] if (d / name).exists() else (list(d.rglob(name))[:1] if recursive and d.is_dir() else [])
            if cands:
                new = cands[0].resolve()
                relocate_file(case, old, new)
                found[old] = new
                break
    return found


EMBED_PREFIX = "embedded:"


def embed_cache_dir() -> Path:
    """Folder where the files embedded in self-contained cases are extracted (COBRA_EMBED_DIR, default: cobra_embedded
    in the temporary folder). Content-addressed: <sha256>/<file name>, written once."""
    import tempfile
    return Path(os.environ.get("COBRA_EMBED_DIR") or Path(tempfile.gettempdir()) / "cobra_embedded")


def is_user_code(loc) -> bool:
    """The file at location loc (referenced_files) is a user subroutine source (VUMAT, vudegrade of a material)."""
    return bool(loc) and loc[0] == "materials"


def embed_files(case: dict, base_dir=None, user_code: bool = False) -> tuple:
    """Copy of the case with the contents of the external files it references (meshes .inp / .npz, CAD, surfaces;
    user subroutine sources — VUMAT, vudegrade — only when user_code) stored in it, compressed (zlib + base64,
    section "embedded_files"), the paths being replaced by "embedded:<id>/<name>". The user subroutines not stored
    keep their path (the case then still depends on them). Returns (case, {path: size in bytes}, [missing paths])."""
    import base64
    import copy as _copy
    import hashlib
    import zlib
    out = _copy.deepcopy(case)
    out.pop("embedded_files", None)
    out.pop("self_contained", None)
    out.pop("embed_user_code", None)
    store, sizes, missing, done = {}, {}, [], {}
    for loc, key, txt, _ in referenced_files(out):
        if txt.startswith(EMBED_PREFIX) or (is_user_code(loc) and not user_code):
            continue
        f = resolve_file(txt, base_dir)
        if not f.is_file():
            missing.append(txt)
            continue
        if txt not in done:
            data = f.read_bytes()
            h = hashlib.sha256(data).hexdigest()
            store.setdefault(h, {"name": f.name, "size": len(data), "zlib_b64":
                                 base64.b64encode(zlib.compress(data, 6)).decode("ascii")})
            done[txt] = f"{EMBED_PREFIX}{h}/{f.name}"
            sizes[str(f)] = len(data)
        d = out
        for k in loc:
            d = d[k]
        d[key] = done[txt]
    out["embedded_files"] = store
    out["self_contained"] = True
    if user_code:
        out["embed_user_code"] = True
    return out, sizes, missing


def extract_embedded(case: dict) -> dict:
    """Files embedded in a self-contained case written to embed_cache_dir() (once per content) and the paths
    "embedded:..." replaced by the extracted files; the "embedded_files" section is removed from the case kept in
    memory (it stays marked "self_contained": True so that it is saved self-contained again)."""
    import base64
    import hashlib
    import zlib
    store = case.pop("embedded_files", None)
    if not store:
        return case
    root = embed_cache_dir()
    paths = {}
    for h, e in store.items():
        f = root / h / e["name"]
        if not (f.is_file() and f.stat().st_size == int(e.get("size", -1))):
            data = zlib.decompress(base64.b64decode(e["zlib_b64"]))
            if hashlib.sha256(data).hexdigest() != h:
                raise ValueError(f"embedded file {e['name']}: corrupted data")
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, f)
        paths[h] = str(f)
    for loc, key, txt, _ in referenced_files(case):
        if txt.startswith(EMBED_PREFIX):
            h = txt[len(EMBED_PREFIX):].split("/", 1)[0]
            if h in paths:
                d = case
                for k in loc:
                    d = d[k]
                d[key] = paths[h]
    case["self_contained"] = True
    return case


def save_case(case: dict, path, embed: bool = False, base_dir=None, user_code=None) -> dict:
    """Save the case as indented JSON (UTF-8). embed: self-contained case, the external files it references being
    stored in it (embed_files; base_dir: folder of the relative paths, default that of the case file being
    saved; user_code: also the user subroutine sources, default: setting "embed_user_code" of the case). Returns
    {path: size} of the embedded files (empty without embed)."""
    sizes = {}
    if embed:
        uc = bool(case.get("embed_user_code")) if user_code is None else bool(user_code)
        case, sizes, _ = embed_files(case, base_dir if base_dir is not None else Path(path).resolve().parent, uc)
    else:
        case = ({k: v for k, v in case.items() if k not in ("self_contained", "embed_user_code")}
                if "embedded_files" not in case else case)
    Path(path).write_text(json.dumps(case, indent=2 if not embed else 1, ensure_ascii=False), encoding="utf-8")
    return sizes


def load_case(path) -> dict:
    """Load a case file (migrated to the current format); files embedded in a self-contained case are extracted
    (extract_embedded)."""
    return extract_embedded(migrate(json.loads(Path(path).read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------
def merge_coincident(nodes, blocks, tol):
    """Merge the nodes closer than tol. Returns (nodes, blocks, old->new)."""
    n = nodes.shape[0]
    if tol <= 0 or n == 0:
        return nodes, blocks, np.arange(n)
    rep = np.arange(n)                       # representative of each node
    for shift in (0.0, 0.5):                 # two shifted grids: catch the pairs straddling a cell boundary
        q = np.floor(nodes[rep] / tol + shift).astype(np.int64)
        _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        rep = rep[first[inv.ravel()]]
    mapping = rep
    keep = np.unique(mapping)
    new_index = np.full(n, -1, dtype=np.int64)
    new_index[keep] = np.arange(keep.size)
    mapping = new_index[mapping]
    new_nodes = nodes[keep]
    new_blocks = [(et, mapping[c]) for et, c in blocks]
    return new_nodes, new_blocks, mapping


class SubMesh:
    """Mesh read from one source: name, nodes, blocks, node sets and material axes per block."""
    def __init__(self, name, nodes, blocks, nsets=None, block_axes=None):
        """Store the mesh data (block_axes: one (nel, 3, 3) array or None per block)."""
        self.name, self.nodes, self.blocks, self.nsets = name, nodes, blocks, nsets or {}
        self.block_axes = block_axes or [None] * len(blocks)     # material axes (nel, 3, 3) per block


MESH_TYPES = {"structured": "Structured (mapped)", "perturbed": "Random: perturbed nodes (same topology)",
              "random": "Random: unstructured, random element orientation (no Gmsh)",
              "free": "Free unstructured (Gmsh)",
              "radial": "Radial: scaled copy of the face meshed inside, lines normal to its outline outside (box)",
              "voxel": "Cartesian grid (voxels): hexahedra aligned with the axes, stepped or trimmed boundary"}


def counts_from_size(gen: str, p: dict, h: float) -> dict:
    """Numbers of divisions of the structured generator for a target element size h (m)."""
    if h <= 0:
        raise ValueError("zero or negative element size")
    q = dict(p)
    n = lambda length: max(1, int(round(float(length) / h)))      # noqa: E731
    if gen == "box":
        q.update(nx=n(p["lx"]), ny=n(p["ly"]), nz=n(p["lz"]))
    elif gen == "rectangle":
        q.update(nx=n(p["lx"]), ny=n(p["ly"]))
    elif gen == "quarter_cylinder":
        # O-grid: central square of side R/2 (n_core divisions), ring of thickness R/2 (n_ring)
        q.update(n_core=n(0.5 * float(p["R"])), n_ring=n(0.5 * float(p["R"])), n_z=n(p["L"]))
    else:
        raise ValueError(gen)
    return q


def counts_from_size3(gen: str, p: dict, src: dict) -> dict:
    """Divisions of the generator for element sizes per direction: box h_x, h_y, h_z; quarter cylinder h_r (in
    the section) and h_z (along the axis).
    """
    q = dict(p)
    n = lambda length, h: max(1, int(round(float(length) / h)))   # noqa: E731
    if gen == "box":
        hs = [float(src.get(k, 0.0)) for k in ("h_x", "h_y", "h_z")]
        if min(hs) <= 0:
            raise ValueError("zero or negative element size")
        q.update(nx=n(p["lx"], hs[0]), ny=n(p["ly"], hs[1]), nz=n(p["lz"], hs[2]))
    elif gen == "rectangle":
        hs = [float(src.get(k, 0.0)) for k in ("h_x", "h_y")]
        if min(hs) <= 0:
            raise ValueError("zero or negative element size")
        q.update(nx=n(p["lx"], hs[0]), ny=n(p["ly"], hs[1]))
    elif gen == "quarter_cylinder":
        hr, hz = float(src.get("h_r", 0.0)), float(src.get("h_z", 0.0))
        if min(hr, hz) <= 0:
            raise ValueError("zero or negative element size")
        q.update(n_core=n(0.5 * float(p["R"]), hr), n_ring=n(0.5 * float(p["R"]), hr), n_z=n(p["L"], hz))
    else:
        raise ValueError(gen)
    return q


def default_free_size(gen: str, p: dict) -> float:
    """Free mesh size equivalent to the numbers of divisions of the structured generator."""
    if gen == "box":
        return float(min(p["lx"] / p["nx"], p["ly"] / p["ny"], p["lz"] / p["nz"]))
    if gen == "rectangle":
        return float(min(p["lx"] / p["nx"], p["ly"] / p["ny"]))
    if gen == "quarter_cylinder":
        return float(min(p["R"] / (p["n_core"] + p["n_ring"]), p["L"] / p["n_z"]))
    raise ValueError(gen)


def read_source(src: dict, base_dir=None) -> list[SubMesh]:
    """Read a mesh source; an .inp may return several instances. Imported mesh with "remesh": volume remeshed
    (outer surface kept, interior meshed with the chosen method).
    """
    subs = _read_source(src, base_dir)
    if src.get("remesh") and src.get("source") in IMPORTED_KINDS:
        from .remesh import remesh
        out = []
        for sm in subs:
            from . import progress
            with progress.scope(0.05, 1.0):
                nodes, blocks, msg = remesh(sm.nodes, sm.blocks, src["remesh"])
            new = SubMesh(sm.name, nodes, blocks)
            new.warnings = list(getattr(sm, "warnings", []) or []) + [f"{sm.name}: {msg}"] + \
                ([f"{sm.name}: node sets of the imported mesh dropped by the remeshing"] if sm.nsets else [])
            out.append(new)
        return out
    return subs


IMPORTED_KINDS = ("inp", "npz")


def _rectangle_mesh(src, p, mtype, elem):
    """2D rectangle [0, lx] x [0, ly] (z = 0): nx x ny quadrilaterals (triangles: each split in two), perturbed or
    free (sketch mesher)."""
    from .sketch import build as sk_build, rectangle, TWO_D_ELEMENTS
    if elem not in TWO_D_ELEMENTS:
        raise ValueError(f"rectangle: 2D element expected (got {elem})")
    if src.get("sizing") == "size":
        p = counts_from_size("rectangle", p, float(src.get("element_size", 0.0)))
    elif src.get("sizing") == "size3":
        p = counts_from_size3("rectangle", p, src)
    lx, ly, nx, ny = float(p["lx"]), float(p["ly"]), int(p["nx"]), int(p["ny"])
    if min(lx, ly) <= 0 or min(nx, ny) < 1:
        raise ValueError("rectangle: dimensions > 0 and divisions >= 1 expected")
    if mtype in ("structured", "perturbed"):
        x, y = np.meshgrid(np.linspace(0.0, lx, nx + 1), np.linspace(0.0, ly, ny + 1), indexing="ij")
        nodes = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        n0 = (i * (ny + 1) + j).ravel()
        conn = np.column_stack([n0, n0 + ny + 1, n0 + ny + 2, n0 + 1]).astype(np.int64)
        if mtype == "perturbed":
            rng = np.random.default_rng(int(src.get("seed", 0)))
            a = float(src.get("perturbation", 0.3)) * 0.5 * min(lx / nx, ly / ny)
            inner = (nodes[:, 0] > 1e-12 * lx) & (nodes[:, 0] < lx * (1 - 1e-12)) & \
                (nodes[:, 1] > 1e-12 * ly) & (nodes[:, 1] < ly * (1 - 1e-12))
            nodes[inner, :2] += rng.uniform(-a, a, (int(inner.sum()), 2))
        if elem.endswith("3"):
            conn = np.vstack([conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]])
        return SubMesh("rectangle", nodes, [(elem, conn)])
    if mtype != "free":
        raise ValueError(f"rectangle: mesh type '{mtype}' not available (structured, perturbed or free)")
    h = float(src.get("mesh_size") or 0.0) or default_free_size("rectangle", p)
    nodes, blocks, warns = sk_build({"source": "sketch", "sketch": {"entities": rectangle(0.0, 0.0, lx, ly)},
                                     "feature": {"type": "planar"}, "element": elem, "mesh_type": "free",
                                     "sizing": "size", "element_size": h})
    sm = SubMesh("rectangle", nodes, blocks)
    sm.warnings = list(warns)
    return sm


def _read_source(src: dict, base_dir=None) -> list[SubMesh]:
    """Read a mesh source (generator, sketch, laminate, .inp, .npz, CAD, surface file) without remeshing."""
    kind = src.get("source", "generator")
    if kind == "generator":
        p, gen = src["params"], src["generator"]
        mtype = src.get("mesh_type", "structured")
        elem = src.get("element", "C3D8R")
        if gen == "rectangle":                    # 2D: structured / perturbed / free mesh of the rectangle
            return [_rectangle_mesh(src, p, mtype, elem)]
        if elem == "hybrid":                      # hexahedra, the bad ones replaced by tetrahedra
            sub = read_source({**src, "element": "C3D8R"}, base_dir)[0]
            nodes, blocks, msg = meshgen.hybrid_blocks(sub.nodes, sub.blocks[0][1],
                                                       float(src.get("hybrid_threshold", 0.2)))
            sm = SubMesh(gen, nodes, blocks)
            sm.warnings = [msg]
            return [sm]
        if mtype == "voxel":                       # Cartesian grid on the surface of the generator
            from .voxel import voxel_mesh
            ds = display_source(src, base_dir)
            h = float(src.get("element_size", 0.0)) if src.get("sizing") == "size" else default_free_size(gen, p)
            e_ = elem if elem in ("C3D8R", "C3D4") else "C3D8R"
            nodes, conn, msg = voxel_mesh(ds[0].nodes, ds[0].blocks[0][1], h, trim=bool(src.get("voxel_trim", True)),
                                          element=e_)
            sm = SubMesh(gen, nodes, [(e_, conn)])
            sm.warnings = [msg]
            return [sm]
        if src.get("sizing") == "size":            # divisions deduced from the target element size
            p = counts_from_size(gen, p, float(src.get("element_size", 0.0)))
        elif src.get("sizing") == "size3":         # sizes per direction
            p = counts_from_size3(gen, p, src)
        if mtype == "free":                       # free mesh (Gmsh), prescribed mesh size
            from .cad import mesh_primitive
            h = float(src.get("mesh_size") or 0.0) or (float(src.get("element_size", 0.0))
                                                         if src.get("sizing") == "size" else 0.0) \
                or default_free_size(gen, p)
            nodes, blocks = mesh_primitive(gen, p, h, elem)
            return [SubMesh(gen, nodes, blocks)]
        if mtype == "random":                     # unstructured, random element axes (randmesh)
            from .randmesh import random_mesh
            h = float(src.get("mesh_size") or 0.0) or (float(src.get("element_size", 0.0))
                                                         if src.get("sizing") == "size" else 0.0) \
                or default_free_size(gen, p)
            nodes, conn, msg = random_mesh(gen, p, h, int(src.get("seed", 0)), elem)
            sm = SubMesh(gen, nodes, [(elem, conn)])
            sm.warnings = [msg]
            return [sm]
        if mtype == "radial":                     # face meshed radially then extruded (equivalent sketch)
            if gen != "box":
                raise ValueError("radial mesh: available for the box (the quarter cylinder is already an O-grid)")
            ax = src.get("radial_axis", "z")
            lx, ly, lz = float(p["lx"]), float(p["ly"]), float(p["lz"])
            nx, ny, nz = int(p["nx"]), int(p["ny"]), int(p["nz"])
            (lu, nu_), (lv, nv), (lw, nw) = {"z": ((lx, nx), (ly, ny), (lz, nz)), "x": ((ly, ny), (lz, nz), (lx, nx)),
                                              "y": ((lx, nx), (lz, nz), (ly, ny))}[ax]
            from .sketch import build as sk_build, rectangle
            h = min(lu / nu_, lv / nv)
            sk_src = {"source": "sketch", "sketch": {"entities": rectangle(0.0, 0.0, lu, lv)},
                      "feature": {"type": "extrude", "direction": ax, "depth": lw}, "element": elem,
                      "mesh_type": "radial", "sizing": "count", "n_plan": max(1, int(round(max(lu, lv) / h))),
                      "n_path": nw, "radial_factor": float(src.get("radial_factor", 0.5)),
                      "radial_bias": float(src.get("radial_bias", 1.0)),
                      "radial_outline": src.get("radial_outline", "inner"),
                      "radial_rounding": float(src.get("radial_rounding", 0.0))}
            nodes, blocks, warns = sk_build(sk_src)
            sm = SubMesh(gen, nodes, blocks)
            sm.warnings = warns
            return [sm]
        if gen == "quarter_cylinder":
            nodes, conn = meshgen.quarter_cylinder_hex(float(p["R"]), float(p["L"]), int(p["n_core"]),
                                                       int(p["n_ring"]), int(p["n_z"]))
        elif gen == "box":
            nodes, conn = meshgen.box_hex(float(p["lx"]), float(p["ly"]), float(p["lz"]),
                                          int(p["nx"]), int(p["ny"]), int(p["nz"]))
        else:
            raise ValueError(f"unknown generator: {gen}")
        if mtype == "perturbed":                  # nodes moved randomly (topology kept)
            nodes = meshgen.perturb_hex(nodes, conn, float(src.get("perturbation", 0.3)), int(src.get("seed", 0)))
        elif mtype != "structured":
            raise ValueError(f"unknown mesh type: {mtype}")
        if elem == "C3D4":
            nodes, conn = meshgen.hex_to_tet24(nodes, conn)
        return [SubMesh(gen, nodes, [(elem, conn)])]
    if kind == "composite":                        # laminate: base ply replicated along the stacking axis
        from .composite import build as build_composite
        nodes, blocks, axes, warns = build_composite(src, base_dir)
        sm = SubMesh("composite", nodes, blocks, block_axes=axes)
        sm.warnings = warns
        return [sm]
    if kind == "sketch":                           # sketched profile extruded / revolved
        from .sketch import build
        nodes, blocks, warns = build(src)
        sm = SubMesh("esquisse", nodes, blocks, nsets=dict(getattr(warns, "nsets", {}) or {}))
        sm.warnings = warns
        return [sm]
    path = Path(src["path"])
    if base_dir is not None and not path.is_absolute():
        path = Path(base_dir) / path
    scale = float(src.get("scale", 1.0))
    if kind == "inp":
        from .inp_reader import read_inp
        m = read_inp(path)
        parts = m.parts
        if src.get("instance"):
            parts = [p for p in parts if p.name == src["instance"]]
            if not parts:
                raise ValueError(f"{path.name}: instance '{src['instance']}' not found "
                                 f"(available: {', '.join(m.part_names())})")
        out = [SubMesh(p.name, p.nodes * scale, p.blocks, p.nsets, block_axes=p.block_axes or None) for p in parts]
        if out:
            out[0].warnings = m.warnings
        return out
    if kind == "cad" and src.get("cad_mesh") == "voxel":       # Cartesian grid
        from .cad import display_surface_cad
        from .voxel import voxel_mesh
        out = []
        for name, V, T, _ in display_surface_cad(path, merge=bool(src.get("merge", False)), volume=src.get("volume")):
            elem = src.get("element", "C3D8R")
            e_ = elem if elem in ("C3D8R", "C3D4") else "C3D8R"
            nodes, conn, msg = voxel_mesh(V, T, float(src["mesh_size"]) / scale, trim=bool(src.get("voxel_trim", True)),
                                          element=e_)
            sm = SubMesh(name, nodes * scale, [(e_, conn)])
            sm.warnings = [f"{name}: {msg}"]
            out.append(sm)
        return out
    if kind == "cad" and src.get("cad_mesh") == "sweep":       # swept hexahedra (extrusion / revolution)
        from .sweep import sweep_mesh_cad
        if src.get("merge") and src.get("volume") is None:
            from .cad import cad_volumes
            if len(cad_volumes(path)) > 1:
                raise ValueError(f"{path.name}: swept mesh: one volume per part (import the file without merging)")
        res = sweep_mesh_cad(path, float(src["mesh_size"]), volume=src.get("volume"),
                             element=src.get("element", "C3D8R"), profile_mesh=src.get("profile_mesh", "structured"))
        out = []
        for name, nodes, blocks, warns in res:
            sm = SubMesh(name, nodes * scale, blocks)
            sm.warnings = [f"{name}: {w}" for w in warns]
            out.append(sm)
        return out
    if kind == "cad":
        from .cad import mesh_cad
        elem = src.get("element", "C3D4")
        res = mesh_cad(path, float(src["mesh_size"]), merge=bool(src.get("merge", False)),
                       volume=src.get("volume"), element="C3D8R" if elem == "hybrid" else elem)
        out = []
        for name, nodes, blocks in res:
            sm = SubMesh(name, nodes * scale, blocks)
            if elem == "hybrid":
                n2, b2, msg = meshgen.hybrid_blocks(sm.nodes, blocks[0][1], float(src.get("hybrid_threshold", 0.2)))
                sm = SubMesh(name, n2, b2); sm.warnings = [f"{name}: {msg}"]
            out.append(sm)
        return out
    if kind == "npz":
        d = np.load(path)
        if "nblock" in d:
            blocks = [(str(d[f"etype{i}"]), d[f"conn{i}"]) for i in range(int(d["nblock"]))]
        else:
            conn = d["conn"]
            blocks = [("C3D8R" if conn.shape[1] == 8 else "C3D4", conn)]
        return [SubMesh(path.stem, d["nodes"] * scale, blocks)]
    raise ValueError(f"unknown mesh source: {kind}")


class _GeomInfo:
    """Data of a "SURF" block (display surface of a part that is not meshed): volume of the geometry."""

    def __init__(self, volume):
        """Volume of the geometry (m^3)."""
        self.volume = float(volume)


GEOMETRY_ETYPE = "SURF"          # block of triangles: geometry only (part not meshed, display)


def is_meshed(part: dict) -> bool:
    """Is the part meshed? ("meshed": False = geometry only, mesh to be made in the Mesh tab)."""
    return part.get("meshed", True) is not False


def display_source(src: dict, base_dir=None):
    """Display surface of a geometric source (sketch, generator, CAD): [SubMesh] with a SURF block, or None (mesh
    file, laminate: displayed meshed).
    """
    from . import sketch as sk
    kind = src.get("source")
    out = []
    if kind == "sketch":
        n, t, v = sk.display_surface(src)
        out.append(("sketch", n, t, v))
    elif kind == "generator":
        p, gen = src["params"], src["generator"]
        if gen == "box":
            ents = sk.rectangle(0.0, 0.0, float(p["lx"]), float(p["ly"]))
            depth = float(p["lz"])
        elif gen == "quarter_cylinder":
            ents = sk.quarter_disk(float(p["R"]))
            depth = float(p["L"])
        else:
            return None
        n, t, v = sk.display_surface({"sketch": {"entities": ents}, "feature": {"type": "extrude", "direction": "z",
                                                                               "depth": depth}})
        out.append((gen, n, t, v))
    elif kind == "cad":
        from .cad import display_surface_cad
        path = Path(src["path"])
        if base_dir is not None and not path.is_absolute():
            path = Path(base_dir) / path
        out += display_surface_cad(path, merge=bool(src.get("merge", False)), volume=src.get("volume"))
    else:
        return None
    scale = float(src.get("scale", 1.0)) if kind == "cad" else 1.0
    subs = []
    for name, n, t, v in out:
        sm = SubMesh(name, np.asarray(n, float) * scale, [(GEOMETRY_ETYPE, np.asarray(t, np.int64))],
                     block_axes=[_GeomInfo(v * scale ** 3)])
        subs.append(sm)
    return subs


def part_local_mesh(part: dict, base_dir=None):
    """Mesh of the part in its own frame (before the translation / transformations of the part)."""
    p = {k: v for k, v in part.items() if k not in ("translate", "transforms", "orientation")}
    return build_part_mesh(p, base_dir)


def part_to_global(P, part: dict):
    """Points of the own frame of the part -> global coordinates (translation then transformations)."""
    from .assembly import apply_transforms
    P = np.asarray(P, float) + np.asarray(part.get("translate", [0.0, 0.0, 0.0]), float)
    return apply_transforms(P, part.get("transforms", []))


def generate_skeleton_orientation(part: dict, base_dir=None) -> dict:
    """Material orientation by skeleton line: {"method": "skeleton", "line": [...]} computed on the mesh of the
    part (element centres weighted by their volume).
    """
    from .orient import skeleton_line
    from .model import exact_volumes
    nodes, blocks = part_local_mesh(part, base_dir)[:2]
    C, V = [], []
    for et, c in blocks:
        if not str(et).startswith("C3D") or not len(c):
            continue
        C.append(nodes[c].mean(axis=1))
        try:
            V.append(np.abs(exact_volumes(nodes, et, c)))
        except Exception:  # noqa: BLE001
            V.append(np.ones(len(c)))
    if not C:
        raise ValueError(f"part '{part['name']}': no solid element to orient")
    line = skeleton_line(np.vstack(C), np.concatenate(V))
    return {"method": "skeleton", "line": line.tolist()}


def build_part_mesh(part: dict, base_dir=None, display: bool = False):
    """Assemble the sources of a part (merging the coincident nodes if there are several).
    display=True and part not meshed ("meshed": False): surface of the geometry (SURF block) instead of the
    mesh.
    """
    subs, warnings = [], []
    from .assembly import apply_transforms
    geom = display and not is_meshed(part)
    from . import progress
    nsrc = max(len(part["sources"]), 1)
    for isrc, src in enumerate(part["sources"]):
        with progress.scope(isrc / nsrc, (isrc + 1) / nsrc):
            s = display_source(src, base_dir) if geom else None
            if s is None:
                s = read_source(src, base_dir)
        for sm in s:
            warnings += [f"part '{part['name']}': {w}" if w.startswith(("hybrid", "hybride", "random")) else w
                         for w in getattr(sm, "warnings", [])]
            if src.get("transforms"):                 # position specific to the source (merged parts)
                sm.nodes = apply_transforms(sm.nodes, src["transforms"])
                if any(a is not None for a in sm.block_axes):
                    from .composite import rotation_of_transforms
                    Rt = rotation_of_transforms(src["transforms"])
                    sm.block_axes = [a if not isinstance(a, np.ndarray) else np.einsum("ij,ejk->eik", Rt, a)
                                     for a in sm.block_axes]
        subs += s
    nodes_l, blocks, nsets, off, axes = [], [], {}, 0, []
    for sm in subs:
        nodes_l.append(sm.nodes)
        blocks += [(et, c + off if off else c) for et, c in sm.blocks]   # (large meshes: no useless copy)
        axes += list(getattr(sm, "block_axes", None) or [None] * len(sm.blocks))
        prefix = f"{sm.name}." if len(subs) > 1 else ""
        for k, v in sm.nsets.items():
            nsets[prefix + k] = v + off if off else v
        off += sm.nodes.shape[0]
    nodes = np.vstack(nodes_l) if len(nodes_l) > 1 else np.asarray(nodes_l[0], dtype=float)
    if len(subs) > 1:
        n0 = nodes.shape[0]
        nodes, blocks, mapping = merge_coincident(nodes, blocks, float(part.get("merge_tol", 1e-9)))
        nsets = {k: np.unique(mapping[v]) for k, v in nsets.items()}
        if nodes.shape[0] < n0:
            warnings.append(f"part '{part['name']}': {n0 - nodes.shape[0]} nodes merged")
    ori = part.get("orientation") or {}
    if ori.get("method") == "skeleton" and ori.get("line") and not all(et == GEOMETRY_ETYPE for et, _ in blocks):
        from .orient import skeleton_axes                # orientation by the skeleton line (local frame)
        line = np.asarray(ori["line"], float)
        axes = list(axes)
        for ib, (et, c) in enumerate(blocks):
            if str(et).startswith("C3D") and axes[ib] is None:
                axes[ib] = skeleton_axes(nodes[c].mean(axis=1), line)
    tr = np.asarray(part.get("translate", [0.0, 0.0, 0.0]), dtype=float)
    if np.any(tr != 0):
        nodes = nodes + tr
    nodes = apply_transforms(nodes, part.get("transforms", []))
    if part.get("transforms") and any(a is not None for a in axes):
        from .composite import rotation_of_transforms
        Rt = rotation_of_transforms(part["transforms"])
        axes = [a if not isinstance(a, np.ndarray) else np.einsum("ij,ejk->eik", Rt, a) for a in axes]
    only_geom = all(et == GEOMETRY_ETYPE for et, _ in blocks)
    if only_geom:                                # geometry only: neither SPH particles nor reserve
        return nodes, blocks, nsets, warnings, axes
    if part.get("erosion_to_sph") and part.get("formulation") != "sph" and not part.get("rigid"):   # eroded elements -> SPH
        from .sph import reserve_particles
        nb0 = len(blocks)
        for P, pd in reserve_particles(nodes, blocks, part.get("sph")):
            off = nodes.shape[0]
            nodes = np.vstack([nodes, P])
            blocks = blocks + [("SPH", np.arange(off, off + P.shape[0], dtype=np.int64)[:, None])]
            axes = list(axes) + [pd]
        warnings.append(f"part '{part['name']}': eroded elements converted to SPH particles "
                        f"({sum(c.shape[0] for _, c in blocks[nb0:])} in reserve)")
    if part.get("formulation") == "sph":        # elements replaced by SPH particles
        from .sph import convert_part
        nodes, blocks, pdata, msg, nsets = convert_part(nodes, blocks, part.get("sph"), nsets)
        warnings.append(f"part '{part['name']}': {msg}")
        if nsets:
            warnings.append(f"part '{part['name']}': node sets transferred to the particles of the elements "
                            "touching them")
        axes = [pdata]
    return nodes, blocks, nsets, warnings, axes


class MeshData:
    """Assembly of the parts: global nodes, blocks, parts, node sets."""

    def __init__(self, nodes, blocks, block_parts=None, block_materials=None, part_ranges=None,
                 nsets=None, warnings=None, block_axes=None):
        """Store the assembled mesh (blocks: [(etype, global conn)]; part_ranges: {part: (first, end) node})."""
        self.nodes = np.asarray(nodes, dtype=float)
        self.block_axes = block_axes or [None] * len(blocks)   # material axes per element (composites)
        self.blocks = blocks                                   # [(etype, global conn)]
        self.block_parts = block_parts or [""] * len(blocks)
        self.block_materials = block_materials or [""] * len(blocks)
        self.part_ranges = part_ranges or {"": (0, self.nodes.shape[0])}
        self.nsets = nsets or {}
        self.warnings = warnings or []

    @property
    def nnode(self):
        """Number of nodes."""
        return self.nodes.shape[0]

    @property
    def nelem(self):
        """Number of elements."""
        return sum(c.shape[0] for _, c in self.blocks)

    @property
    def part_names(self):
        """Names of the parts."""
        return list(self.part_ranges)

    def bounds(self):
        """Bounding box (min, max) of the nodes."""
        return self.nodes.min(axis=0), self.nodes.max(axis=0)

    def part_nodes(self, name):
        """Global indices of the nodes of a part."""
        a, b = self.part_ranges[name]
        return np.arange(a, b)


def is_enabled(item: dict) -> bool:
    """Is the case item active? ("enabled": False = disabled: kept in the case, ignored in the computation)"""
    return item.get("enabled", True) is not False


ITEM_LISTS = {"bcs": "boundary condition", "initial_velocities": "initial velocity",
              "initial_temperatures": "initial temperature", "loads": "load", "sets": "set",
              "interactions": "interaction"}


def subset_mesh(mesh: MeshData, keep_parts) -> MeshData:
    """Mesh restricted to the parts keep_parts (node numbering compacted, order kept)."""
    keep = [p for p in mesh.part_names if p in set(keep_parts)]
    if keep == mesh.part_names:
        return mesh
    new_id = np.full(mesh.nnode, -1, dtype=np.int64)
    ranges, off, nodes_l = {}, 0, []
    for p in keep:
        a, b = mesh.part_ranges[p]
        new_id[a:b] = np.arange(off, off + b - a)
        nodes_l.append(mesh.nodes[a:b]); ranges[p] = (off, off + b - a); off += b - a
    blocks, bparts, bmats, baxes = [], [], [], []
    for (et, c), bp, bm, ax in zip(mesh.blocks, mesh.block_parts, mesh.block_materials, mesh.block_axes):
        if bp in ranges:
            blocks.append((et, new_id[c])); bparts.append(bp); bmats.append(bm); baxes.append(ax)
    nsets = {k: new_id[v][new_id[v] >= 0] for k, v in mesh.nsets.items() if k.split(".")[0] in ranges}
    out = MeshData(np.vstack(nodes_l) if nodes_l else np.zeros((0, 3)), blocks, bparts, bmats, ranges, nsets,
                   list(mesh.warnings), baxes)
    out.node_map = new_id
    emap, off, offn = [], 0, 0
    for (et, c), bp in zip(mesh.blocks, mesh.block_parts):
        n = c.shape[0]
        if bp in ranges:
            emap.append(np.arange(offn, offn + n)); offn += n
        else:
            emap.append(np.full(n, -1, dtype=np.int64))
        off += n
    out.elem_map = np.concatenate(emap).astype(np.int64) if emap else np.zeros(0, np.int64)
    return out


def active_case(case: dict, mesh: MeshData | None = None):
    """Case reduced to the active items (parts, interactions, BCs, initial conditions, loads, sets not
    disabled), and the corresponding mesh. Items that depend on a disabled part are removed too; the manual node
    selections are renumbered. Returns (case, mesh or None, messages).
    """
    out = copy.deepcopy(case)
    notes = []
    for nm in apply_properties(out):
        notes.append(f"interaction '{nm}': interaction property not found, its own parameters are used")
    off_parts = [p["name"] for p in case["parts"] if not is_enabled(p)]
    out["parts"] = [p for p in out["parts"] if is_enabled(p)]
    on_parts = [p["name"] for p in out["parts"]]
    removed = set(off_parts)
    counts = {}
    if off_parts:
        counts["part(s)"] = len(off_parts)
    for key, label in ITEM_LISTS.items():
        lst = out.get(key, [])
        n0 = len(lst)
        out[key] = [it for it in lst if is_enabled(it)]
        if n0 - len(out[key]):
            counts[label + "(s)"] = n0 - len(out[key])
    sub = None
    if mesh is not None:
        sub = subset_mesh(mesh, on_parts) if removed else mesh

    def fix_sel(sel):
        """Selection adapted to the reduced mesh, or None if it only concerns disabled parts."""
        if not removed:
            return sel
        t = sel.get("type", "all")
        if t == "part" and sel.get("name") in removed:
            return None
        if sel.get("part") in removed:
            return None
        if t == "nset" and str(sel.get("name", "")).split(".")[0] in removed:
            return None
        if t == "nodes" and sub is not None and hasattr(sub, "node_map"):
            ids = np.asarray(sel.get("ids", []), dtype=np.int64)
            ids = ids[(ids >= 0) & (ids < mesh.nnode)]
            new = sub.node_map[ids]
            new = new[new >= 0]
            if new.size == 0:
                return None
            sel = dict(sel, ids=new.tolist(), nnode=sub.nnode)
        if t == "elements" and sub is not None and hasattr(sub, "elem_map"):
            ids = np.asarray(sel.get("ids", []), dtype=np.int64)
            ids = ids[(ids >= 0) & (ids < sub.elem_map.size)]
            new = sub.elem_map[ids]
            new = new[new >= 0]
            if new.size == 0:
                return None
            sel = dict(sel, ids=new.tolist(), nelem=sub.nelem)
        return sel

    def keep(item, key, label):
        """Keep the item if its selection key still applies (renumbered), otherwise note why it is ignored."""
        sel = fix_sel(item[key])
        if sel is None:
            notes.append(f"{label} '{item.get('name', '')}' ignored: only on disabled part(s)")
            return False
        item[key] = sel
        return True

    for key, label in (("bcs", "boundary condition"), ("initial_velocities", "initial velocity"),
                       ("initial_temperatures", "initial temperature"), ("sets", "set")):
        out[key] = [it for it in out.get(key, []) if keep(it, "selection", label)]
    loads = []
    for ld in out.get("loads", []):
        if ld.get("kind") in SURFACE_LOADS:
            srf = ld["surface"]
            if srf.get("part") in removed:
                notes.append(f"load '{ld.get('name', '')}' ignored: surface on a disabled part"); continue
            if srf.get("type") == "nodes":
                sel = fix_sel(srf["selection"])
                if sel is None:
                    notes.append(f"load '{ld.get('name', '')}' ignored: only on disabled part(s)"); continue
                srf["selection"] = sel
            elif srf.get("type") == "seed" and not srf.get("part") and removed and mesh is not None:
                try:                                   # surface found on the full mesh: on which part?
                    from .loads import surface_faces
                    _, own = surface_faces(mesh, srf, select_nodes)
                    bl = {mesh.block_parts[int(b)] for b in np.unique(own[:, 0]) if b >= 0}
                    if bl and bl <= removed:
                        notes.append(f"load '{ld.get('name', '')}' ignored: surface on a disabled part"); continue
                    if len(bl) == 1:
                        srf["part"] = next(iter(bl))
                except Exception:  # noqa: BLE001
                    pass
        elif not keep(ld, "selection", "load"):
            continue
        loads.append(ld)
    out["loads"] = loads
    ints = []
    for it in out.get("interactions", []):
        if it["type"] == "general":
            if it.get("parts"):
                lst = [p for p in it["parts"] if p not in removed]
                if not lst:
                    notes.append(f"general contact '{it['name']}' ignored: all its parts are disabled"); continue
                it["parts"] = lst
        elif it.get("master") in removed or it.get("slave") in removed:
            notes.append(f"interaction '{it['name']}' ignored: part "
                         f"'{it['master'] if it.get('master') in removed else it['slave']}' is disabled")
            continue
        ints.append(it)
    out["interactions"] = ints
    if counts:
        notes.insert(0, "Disabled (not taken into account): " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return out, sub, notes


def build_mesh(case: dict, base_dir=None, display: bool = False) -> MeshData:
    """Mesh of all the parts; display=True (interface): the parts that are not meshed are represented by the
    surface of their geometry (SURF blocks, not computable).
    """
    nodes_l, blocks, bparts, bmats, ranges, nsets, warnings, baxes = [], [], [], [], {}, {}, [], []
    off = 0
    names = set()
    from . import progress
    npart = max(len(case["parts"]), 1)
    for ip, part in enumerate(case["parts"]):
        if part["name"] in names:
            raise ValueError(f"duplicate part name: {part['name']}")
        names.add(part["name"])
        with progress.scope(ip / npart, (ip + 1) / npart, f"part '{part['name']}'"):
            try:
                nodes, pblocks, pnsets, w, pax = build_part_mesh(part, base_dir, display)
            except Exception as exc:
                if part["name"] in str(exc):
                    raise
                raise type(exc)(f"part '{part['name']}': {exc}") from exc
        warnings += w
        baxes += pax
        nodes_l.append(nodes)
        for et, c in pblocks:
            blocks.append((et, c + off if off else c)); bparts.append(part["name"]); bmats.append(part.get("material", ""))
        for k, v in pnsets.items():
            nsets[f"{part['name']}.{k}"] = v + off if off else v
        ranges[part["name"]] = (off, off + nodes.shape[0])
        off += nodes.shape[0]
    if not nodes_l:
        raise ValueError("no part defined")
    return MeshData(np.vstack(nodes_l) if len(nodes_l) > 1 else nodes_l[0], blocks, bparts, bmats, ranges, nsets,
                    warnings, baxes)


def parts_from_files(paths, merge: bool, scale: float = 1.0, existing_names=(), mesh_size: float = 1e-3,
                     element: str = "C3D4") -> list[dict]:
    """Parts to create for a list of imported files (.inp, .npz, CAD STEP/IGES/BREP).
    merge=False: one part per .npz file, per .inp instance and per CAD volume;
    merge=True: a single part (coincident nodes merged, CAD volumes meshed conformingly).
    mesh_size: mesh size (m) for the CAD files.
    """
    from .cad import CAD_EXTENSIONS
    from .inp_reader import read_inp
    taken = set(existing_names)

    def unique(n):
        """Name n made unique among the existing ones (suffix -2, -3...)."""
        base, k = n, 2
        while n in taken:
            n = f"{base}-{k}"; k += 1
        taken.add(n)
        return n

    srcs = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() in CAD_EXTENSIONS:
            if merge:
                srcs.append((p.stem, {"source": "cad", "path": str(p), "mesh_size": mesh_size, "merge": True, "element": element,
                                      "scale": scale}))
            else:
                from .cad import cad_volumes
                vols = cad_volumes(p)
                for v in vols:
                    name = p.stem if len(vols) == 1 else f"{p.stem}-vol{v}"
                    srcs.append((name, {"source": "cad", "path": str(p), "mesh_size": mesh_size, "merge": False, "element": element,
                                        "volume": v, "scale": scale}))
        elif p.suffix.lower() == ".inp":
            if merge:
                srcs.append((p.stem, {"source": "inp", "path": str(p), "instance": None, "scale": scale}))
            else:
                for ip in read_inp(p).parts:
                    srcs.append((ip.name, {"source": "inp", "path": str(p), "instance": ip.name, "scale": scale,
                                           "inp_material": ip.material, "full_hex": ip.full_hex,
                                           "_2d": ("stress" if any(str(et).startswith("CPS") for et, _ in ip.blocks)
                                                   else "strain") if any(str(et)[:3] in ("CPE", "CPS", "CAX")
                                                                         for et, _ in ip.blocks) else None,
                                           "_th": float(getattr(ip, "thickness", 0.0) or 0.0) * scale}))
        else:
            srcs.append((p.stem, {"source": "npz", "path": str(p), "scale": scale}))
    if merge:
        name = unique(Path(paths[0]).stem if len(paths) == 1 else "Merged")
        return [{"name": name, "material": "", "sources": [s for _, s in srcs],
                 "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9}]
    parts = []
    for n, s in srcs:
        full = s.pop("full_hex", False)        # .inp instance of C3D8 elements: fully integrated hexahedra
        plane, th = s.pop("_2d", None), s.pop("_th", 0.0)
        part = {"name": unique(n), "material": "", "sources": [s], "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9}
        if s.get("inp_material"):
            part["inp_material"] = s["inp_material"]
        if full:
            part["integration"] = "full"
        if plane:                              # 2D elements: plane stress (CPS) / strain, section thickness
            part["plane"] = plane
            if th > 0:
                part["thickness"] = th
        parts.append(part)
    return parts


def interactions_from_inp(path, parts, scale: float = 1.0, existing_names=()):
    """Interactions (Tie, contact, cohesive interfaces) of an .inp for the parts of the case created by
    parts_from_files (merge=False). Returns (interactions, messages).
    """
    from .inp_reader import read_inp, inp_interactions
    path = Path(path)
    name_map = {}
    for p in parts:
        for s in p.get("sources", []):
            if s.get("source") == "inp" and s.get("instance") and Path(s["path"]).resolve() == path.resolve():
                name_map[s["instance"]] = p["name"]
    its, msgs = inp_interactions(read_inp(path), name_map, scale)
    taken = set(existing_names)
    for it in its:                                # unique names
        base, k, n = it["name"], 2, it["name"]
        while n in taken:
            n = f"{base}-{k}"; k += 1
        it["name"] = n; taken.add(n)
    return its, msgs


def conditions_from_inp(path, parts, scale: float = 1.0):
    """Boundary conditions, initial conditions (velocity, temperature), loads (forces *Cload, pressures *Dsload /
    *Dload) and amplitudes of an .inp for the parts created by parts_from_files. Returns (dict of case lists,
    messages).
    """
    from .inp_reader import read_inp, inp_conditions
    path = Path(path)
    name_map = {}
    for p in parts:
        for s in p.get("sources", []):
            if s.get("source") == "inp" and s.get("instance") and Path(s["path"]).resolve() == path.resolve():
                name_map[s["instance"]] = p["name"]
    return inp_conditions(read_inp(path), name_map, scale)


def materials_from_inp(path, scale: float = 1.0):
    """Materials (*Material) of an .inp converted to the Cobra format: ({name: spec}, messages)."""
    from .inp_reader import read_inp, inp_materials
    return inp_materials(read_inp(Path(path)), scale)


def merge_imported(case: dict, data: dict) -> None:
    """Add imported lists to the case (names made unique; amplitudes renamed if needed)."""
    ren = {}
    names = {a["name"] for a in case.setdefault("amplitudes", [])}
    for a in data.get("amplitudes", []):
        n, k = a["name"], 2
        while n in names:
            n = f"{a['name']}-{k}"; k += 1
        ren[a["name"]] = n; names.add(n)
        case["amplitudes"].append({**a, "name": n})
    for key in ("bcs", "initial_velocities", "initial_temperatures", "loads"):
        lst = case.setdefault(key, [])
        taken = {x["name"] for x in lst}
        for it in data.get(key, []):
            it = dict(it)
            if it.get("amplitude"):
                it["amplitude"] = ren.get(it["amplitude"], it["amplitude"])
            n, k = it["name"], 2
            while n in taken:
                n = f"{it['name']}-{k}"; k += 1
            it["name"] = n; taken.add(n)
            lst.append(it)


# --------------------------------------------------------------------------
# Selections
# --------------------------------------------------------------------------
def particle_radius(mesh) -> np.ndarray:
    """Half extent (nnode, 3) of the volume of each SPH particle node along x, y, z (0: finite element nodes)."""
    r = getattr(mesh, "_prad", None)
    if r is not None and r.shape == (mesh.nnode, 3):
        return r
    r = np.zeros((mesh.nnode, 3))
    for (et, c), ax in zip(mesh.blocks, getattr(mesh, "block_axes", None) or [None] * len(mesh.blocks)):
        if et == "SPH" and hasattr(ax, "extent"):
            r[c[:, 0]] = ax.extent * 1.01
    try:
        mesh._prad = r
    except AttributeError:
        pass
    return r


def select_nodes(mesh: MeshData, sel: dict) -> np.ndarray:
    """Indices (0-based, global) of the nodes matching a selection."""
    t = sel.get("type", "all")
    if t == "nodes":
        ids = np.asarray(sel.get("ids", []), dtype=np.int64)
        if sel.get("nnode") not in (None, mesh.nnode):
            raise ValueError("manual selection made on another mesh: select again")
        return ids[(ids >= 0) & (ids < mesh.nnode)]
    if t == "elements":                         # elements picked with the mouse: their nodes
        return np.unique(np.concatenate([np.zeros(0, np.int64)] + [
            c[ids].ravel() for c, ids in _block_elements(mesh, sel)]))
    if t == "nset":
        name = sel["name"]
        if name not in mesh.nsets:
            matches = [k for k in mesh.nsets if k.endswith("." + name)]
            if len(matches) != 1:
                raise KeyError(f"unknown NSET: {name}")
            name = matches[0]
        return mesh.nsets[name]
    if t == "part":
        if sel["name"] not in mesh.part_ranges:
            raise KeyError(f"unknown part: {sel['name']}")
        return mesh.part_nodes(sel["name"])

    a0, b0 = 0, mesh.nnode
    if sel.get("part"):
        if sel["part"] not in mesh.part_ranges:
            raise KeyError(f"unknown part: {sel['part']}")
        a0, b0 = mesh.part_ranges[sel["part"]]
    if t == "all":
        return np.arange(a0, b0)
    x = mesh.nodes[a0:b0]                                  # view (nodes of a part: contiguous range)
    # SPH particles: at the centre of their volume; a particle whose volume touches the selection surface
    # (half spacing) is selected (symmetries, clamps on a face...)
    rad = particle_radius(mesh)[a0:b0] if any(et == "SPH" for et, _ in mesh.blocks) else np.zeros((1, 3))

    def pick(m):                                           # local mask -> global indices
        """Global indices of the nodes of the local mask m."""
        return np.nonzero(m)[0] + a0
    if t == "plane":
        a = AXES[sel["axis"]]
        return pick(np.abs(x[:, a] - float(sel["value"])) <= float(sel.get("tol", 1e-9)) + rad[:, a])
    if t == "box":
        lo, hi = np.asarray(sel["min"], float), np.asarray(sel["max"], float)
        return pick(np.all((x >= lo - rad) & (x <= hi + rad), axis=1))
    if t == "cylinder":
        a = AXES[sel.get("axis", "z")]
        o = [i for i in range(3) if i != a]
        r = np.hypot(x[:, o[0]], x[:, o[1]])
        rr = np.hypot(rad[:, o[0]], rad[:, o[1]])
        return pick((r >= float(sel.get("radius_min", 0.0)) - rr) & (r <= float(sel["radius_max"]) + rr))
    raise ValueError(f"unknown selection type: {t}")


def selected_elements(mesh: MeshData, sel: dict) -> np.ndarray:
    """Global indices (block order) of the elements of an "elements" selection (mouse)."""
    ids = np.asarray(sel.get("ids", []), dtype=np.int64)
    if sel.get("nelem") not in (None, mesh.nelem):
        raise ValueError("element selection made on another mesh: select again")
    return np.unique(ids[(ids >= 0) & (ids < mesh.nelem)])


def _block_elements(mesh: MeshData, sel: dict):
    """(block connectivity, local indices) of the selected elements, per block."""
    ids = selected_elements(mesh, sel)
    off = 0
    for _, c in mesh.blocks:
        m = (ids >= off) & (ids < off + c.shape[0])
        if m.any():
            yield c, ids[m] - off
        off += c.shape[0]


def describe_selection(sel: dict) -> str:
    """Short human-readable description of a selection."""
    t = sel.get("type", "all")
    suffix = f" (part {sel['part']})" if sel.get("part") else ""
    if t == "all":
        return "all nodes" + suffix
    if t == "part":
        return f"part {sel['name']}"
    if t == "plane":
        return f"plane {sel['axis']} = {sel['value']:g}" + suffix
    if t == "box":
        return f"box {sel['min']} → {sel['max']}" + suffix
    if t == "cylinder":
        return f"cylinder axis {sel.get('axis', 'z')}, r ≤ {sel['radius_max']:g}" + suffix
    if t == "nset":
        return f"NSET {sel['name']}"
    if t == "nodes":
        return f"manual selection ({len(sel.get('ids', []))} nodes)"
    if t == "elements":
        return f"manual selection ({len(sel.get('ids', []))} elements)"
    return t


# --------------------------------------------------------------------------
# Construction of the model
# --------------------------------------------------------------------------
def make_control(ctrl: dict) -> Control:
    """Control of the solver from the "control" dict of the case."""
    return Control(t_end=float(ctrl["t_end"]), n_frames=int(ctrl["n_frames"]),
                   dt_scale=float(ctrl["dt_scale"]), hourglass=float(ctrl.get("hourglass", 0.1)),
                   bulk_viscosity=(float(ctrl["bv1"]), float(ctrl["bv2"])),
                   hourglass_type=ctrl.get("hourglass_type", "viscous"),
                   hourglass_stiffness=float(ctrl.get("hourglass_stiffness", 0.05)),
                   hourglass_tangent=bool(ctrl.get("hourglass_tangent", False)),
                   cohesive_dt_combined=bool(ctrl.get("cohesive_dt_combined", False)),
                   outputs=(tuple(ctrl["outputs"]) if ctrl.get("outputs") is not None else None),
                   output_interval=(float(ctrl.get("output_dt", 0.0)) if ctrl.get("output_mode") == "interval"
                                    else 0.0))


def point_deletion(part: dict) -> str:
    """Failure rule of the fully integrated hexahedra / quadrilaterals of a part: "first" (default, element deleted at
    its first failed point), "all" (at the last) or "split" (node splitting instead of deletion)."""
    v = part.get("point_deletion")
    return v if v in ("all", "split") else "first"


def hex_integration(part: dict) -> str:
    """Integration of the hexahedra of a part: "reduced" (C3D8R, default) or "full" (C3D8, 2 x 2 x 2 points,
    selective B-bar, no hourglass control). SPH parts and rigid bodies keep the reduced one."""
    if part.get("formulation") == "sph" or part.get("rigid"):
        return "reduced"
    return "full" if part.get("integration") == "full" else "reduced"


def model_element(etype: str, dim: str, opts: dict) -> str:
    """Element type of a mesh block in a model of type dim: 2D elements take the formulation of the model and the
    part (axisymmetric; plane strain / plane stress: opts["plane"]), keeping their shape and integration; 3D
    elements in a 2D model (and conversely): error."""
    from .model import ELEMENT_2D, element_2d_type
    if dim == "3D":
        if etype in ELEMENT_2D:
            raise ValueError(f"2D element {etype} in a 3D model (choose a 2D model type when opening the project)")
        return etype
    if etype not in ELEMENT_2D:
        raise ValueError(f"element {etype} not available in a 2D model (2D elements: CPE / CPS / CAX 3, 4, 4R)")
    form = "axi" if dim == "AXI" else ("stress" if opts.get("plane") == "stress" else "strain")
    shape = "tri" if etype.endswith("3") else "quad"
    full = not etype.endswith("R") or opts.get("integration") == "full"
    return element_2d_type(shape, form, "full" if full else "reduced")


def build_model(case: dict, mesh: MeshData | None = None, base_dir=None) -> Model:
    """Solver model of the case: materials, blocks (with their per-part options), initial conditions, BCs,
    loads, interactions, SPH data, phase-field settings and history outputs.
    """
    mesh = mesh or build_mesh(case, base_dir)
    dim = model_type(case)
    m = Model(mesh.nodes, dim=dim)
    cc = case.get("control", {})
    for k in ("tol", "maxit", "every"):                 # implicit solve of the phase-field
        if f"pf_{k}" in cc:
            m.phase_field_solver[k] = float(cc[f"pf_{k}"])
    for name, spec in case["materials"].items():
        m.add_material(name, matlib.normalize(spec))
    part_hourglass = {p["name"]: p["hourglass"] for p in case["parts"] if p.get("hourglass")}
    part_dc = {p["name"]: float(p.get("distortion", 0.0) or 0.0) for p in case["parts"]}
    part_ero = {p["name"]: p["erosion"] for p in case["parts"] if p.get("erosion")}
    part_rigid = {p["name"] for p in case["parts"] if p.get("rigid")}
    part_int = {p["name"]: hex_integration(p) for p in case["parts"]}
    part_pdel = {p["name"]: point_deletion(p) for p in case["parts"]}
    part_phg = {p["name"]: bool(p.get("partial_hourglass")) for p in case["parts"]}
    m.split_options = {p["name"]: dict(p.get("split") or {}) for p in case["parts"] if point_deletion(p) == "split"}
    part_pf = {p["name"]: {k: v for k, v in p["phase_field"].items() if k != "enabled"}
               for p in case["parts"] if (p.get("phase_field") or {}).get("enabled")}
    part_2d = {p["name"]: {"plane": p.get("plane", "strain"), "thickness": float(p.get("thickness", 1.0) or 1.0),
                         "integration": hex_integration(p)} for p in case["parts"]}
    baxes = getattr(mesh, "block_axes", None) or [None] * len(mesh.blocks)
    part_bl = {}                                  # (model) indices of the blocks of each part, in order
    for (etype, conn), part, mat, ax in zip(mesh.blocks, mesh.block_parts, mesh.block_materials, baxes):
        if mat not in case["materials"]:
            raise ValueError(f"part '{part}': material '{mat or '(none)'}' not defined")
        sph = None
        if etype == "SPH":
            sph, ax = ax, None
            if getattr(sph, "link", -1) >= 0 and getattr(sph, "dormant", False):
                import copy as _cp
                sph = _cp.copy(sph)                   # local index (part) -> index of the block in the model
                sph.link = part_bl[part][sph.link]
        skew = ax is not None and not np.allclose(np.einsum("eki,ekj->eij", ax, ax), np.eye(3), atol=1e-6)
        try:
            etype = model_element(etype, dim, part_2d.get(part, {}))
            m.add_block(etype, conn, mat, part=part, thickness=part_2d.get(part, {}).get("thickness", 1.0), hourglass=part_hourglass.get(part),
                        distortion=part_dc.get(part, 0.0), axes=ax, skew_axes=skew,
                        erosion=None if part in part_rigid else part_ero.get(part),
                        sph=sph, phase_field=part_pf.get(part) if etype != "SPH" and part not in part_rigid else None,
                        rigid=part in part_rigid and etype != "SPH",
                        integration=part_int.get(part, "reduced") if etype == "C3D8R" else "reduced",
                        point_deletion=part_pdel.get(part, "first"),
                        partial_hourglass=part_phg.get(part, False))
        except ValueError as exc:
            raise ValueError(f"part '{part}': {exc}") from None
        part_bl.setdefault(part, []).append(len(m.blocks) - 1)
    for iv in case.get("initial_velocities", []):
        m.set_initial_velocity(iv["velocity"], select_nodes(mesh, iv["selection"]))
    sph_node = np.full(mesh.nnode, -1, dtype=np.int64)        # SPH block of each particle node
    reserve = np.zeros(mesh.nnode, bool)                       # particles in reserve (erosion -> SPH)
    for ib, b in enumerate(m.blocks):
        if b.etype == "SPH":
            sph_node[b.conn[:, 0]] = ib
            if getattr(b.sph, "dormant", False):
                reserve[b.conn[:, 0]] = True
    m.messages_bc = []
    for bc in case.get("bcs", []):
        nodes = select_nodes(mesh, bc["selection"])
        dofs, value = bc_dofs(bc)
        sel = bc["selection"]
        if (nodes.size and len(dofs) == 1 and value == 0.0 and sel.get("type") == "plane"
                and sel.get("axis") == dofs and (sph_node[nodes] >= 0).any()):
            # symmetry / smooth wall on SPH particles: mirror plane (ghost particles) instead of blocking the
            # first layer of particles (which is not on the plane)
            ax = AXES[dofs]
            for ib in np.unique(sph_node[nodes][sph_node[nodes] >= 0]):
                pl = (ax, float(sel["value"]))
                if pl not in m.blocks[ib].sph.planes:
                    m.blocks[ib].sph.planes.append(pl)
                m.messages_bc.append(f"boundary condition '{bc.get('name', '')}': symmetry plane "
                                     f"{dofs} = {float(sel['value']):g} for the SPH particles of part "
                                     f"'{m.blocks[ib].part}' (mirror particles)")
            nodes = nodes[sph_node[nodes] < 0]
        nodes = nodes[~reserve[nodes]]          # particles in reserve: free (created during the run)
        if bc.get("kind") == "displacement" and bc.get("rdofs"):
            nodes = nodes[sph_node[nodes] < 0]
            if nodes.size < 2:
                raise ValueError(f"boundary condition '{bc.get('name', '')}': a blocked rotation needs at "
                                 f"least 2 nodes (rigid coupling of the selection)")
            try:
                m.add_coupling(nodes, dofs, bc["rdofs"])
            except ValueError as exc:
                raise ValueError(f"boundary condition '{bc.get('name', '')}': {exc}") from None
            m.messages_bc.append(f"boundary condition '{bc.get('name', '')}': rigid coupling of {nodes.size} "
                                 f"nodes to their centre of mass (U blocked: {dofs or 'none'}, "
                                 f"UR blocked: {bc['rdofs']})")
            continue
        if dofs and nodes.size:
            amp = bc.get("amplitude", "") if value != 0.0 else ""
            if amp and amp not in m.amplitudes:
                a = next((a for a in case.get("amplitudes", []) if a["name"] == amp), None)
                if a is None:
                    raise ValueError(f"boundary condition '{bc.get('name', '')}': unknown amplitude '{amp}'")
                m.add_amplitude(amp, *amplitude_table(a, float(case["control"]["t_end"])))
            m.fix_velocity(nodes, dofs, value, amp)
    for it in case.get("initial_temperatures", []):
        m.set_initial_temperature(float(it["T"]), select_nodes(mesh, it["selection"]))
    m.messages = m.messages_bc + add_interactions(m, case.get("interactions", []), mesh)
    add_loads(m, case, mesh)
    from .sets import evaluate_set
    for st in case.get("sets", []):             # sets with their own output frequency
        dt = float(st.get("output_dt", 0.0) or 0.0)
        if dt > 0:
            ids = evaluate_set(mesh, st, select_nodes)
            if ids.size == 0:
                raise ValueError(f"set '{st['name']}': empty (history output requested)")
            outs = st.get("outputs")              # output fields of the set (None: those of the job)
            m.add_set_history(st["name"], st.get("kind", "node"), ids, dt, outputs=outs)
            m.messages.append(f"Set '{st['name']}': history output every {dt:.3g} s ({ids.size} "
                              f"{'nodes' if st.get('kind', 'node') == 'node' else 'elements'}; fields: "
                              f"{', '.join(outs) if outs is not None else 'those of the job'})")
    return m


def evaluate_sets(case: dict, mesh: MeshData) -> dict:
    """{name: ("node" | "element", 0-based indices)} of the sets of the case on a mesh."""
    from .sets import evaluate_set
    out = {}
    for st in case.get("sets", []):
        out[st["name"]] = (st.get("kind", "node"), evaluate_set(mesh, st, select_nodes))
    return out


SURFACE_LOADS = ("pressure", "traction")
LOAD_KINDS = ("force", "moment", "pressure", "traction", "gravity")


def add_loads(model: Model, case: dict, mesh: MeshData) -> None:
    """Amplitudes, pressures and forces of the case. The faces are taken on the blocks of the model
    (connectivities possibly reoriented).
    """
    t_end = float(case["control"]["t_end"])
    used = {ld.get("amplitude") for ld in case.get("loads", []) if ld.get("amplitude")}
    for a in case.get("amplitudes", []):
        if a["name"] in used and a["name"] not in model.amplitudes:
            model.add_amplitude(a["name"], *amplitude_table(a, t_end))
    mesh_m = MeshData.__new__(MeshData)
    mesh_m.__dict__.update(mesh.__dict__)
    mesh_m.blocks = [(b.etype, b.conn) for b in model.blocks]
    for ld in case.get("loads", []):
        amp = ld.get("amplitude", "")
        if ld["kind"] in SURFACE_LOADS:
            faces, own = surface_faces(mesh_m, ld["surface"], select_nodes)
            if faces.shape[0] == 0:
                raise ValueError(f"{ld['kind']} '{ld['name']}': no exterior face selected")
            from .loads import spatial_factors, face_centers
            try:
                fac = spatial_factors(ld.get("spatial"), face_centers(model.nodes, faces))
            except ValueError as exc:
                raise ValueError(f"{ld['kind']} '{ld['name']}': {exc}") from None
            model.add_pressure(faces, own, float(ld["value"]), amp,
                               direction=ld.get("direction", [0, 0, -1]) if ld["kind"] == "traction" else None,
                               factors=fac)
        elif ld["kind"] == "moment":
            from .loads import moment_forces
            nodes = select_nodes(mesh, ld["selection"])
            if nodes.size == 0:
                raise ValueError(f"moment '{ld['name']}': no node selected")
            fv, _ = moment_forces(mesh.nodes[nodes], ld["vector"])
            model.add_nodal_vectors(nodes, fv, amp)
        elif ld["kind"] == "gravity":
            nodes = select_nodes(mesh, ld.get("selection", {"type": "all"}))
            if nodes.size == 0:
                raise ValueError(f"gravity '{ld['name']}': no node selected")
            model.add_gravity(nodes, ld["vector"], amp)
        elif ld["kind"] == "force":
            nodes = select_nodes(mesh, ld["selection"])
            if nodes.size == 0:
                raise ValueError(f"force '{ld['name']}': no node selected")
            f = np.asarray(ld["vector"], dtype=float)
            if ld.get("distribution", "total") == "total":
                f = f / nodes.size
            model.add_force(nodes, f, amp)
        else:
            raise ValueError(f"load '{ld.get('name', '')}': unknown type {ld.get('kind')}")


def part_surface(model: Model, part: str):
    """Outer triangles (outward normal) and surface nodes of a part of the model."""
    from .interactions import exterior_triangles
    blocks = [(b.etype, b.conn) for b in model.blocks if b.part == part]
    if not blocks:
        raise ValueError(f"unknown part: {part}")
    tris = exterior_triangles(blocks)
    inner = getattr(model, "internal_tie_nodes", {}).get(part)
    if inner is not None and len(inner):           # faces of the internal tie: not contact surfaces
        m = np.zeros(model.nodes.shape[0], bool); m[inner] = True
        tris = tris[~m[tris].all(axis=1)]
    return tris, np.unique(tris)


def add_interactions(model: Model, interactions, mesh: MeshData) -> list[str]:
    """Add Tie constraints, cohesive interfaces and contact pairs to the model. Returns information messages."""
    from .interactions import mean_edge_length
    msgs = []
    tied = set()
    surfaces = {}

    def surf(p):
        """Surface of the part p (cached)."""
        if p not in surfaces:
            surfaces[p] = part_surface(model, p)
        return surfaces[p]

    from .features import TIE_SLAVE, TIE_MASTER
    from .interactions import exterior_triangles
    internal = {}
    for key, sl in mesh.nsets.items():         # internal ties of the cut parts (side pocket)
        if not key.endswith("." + TIE_SLAVE):
            continue
        part = key[: -len(TIE_SLAVE) - 1]
        ma = mesh.nsets.get(f"{part}.{TIE_MASTER}")
        if ma is None or not len(sl) or not len(ma):
            continue
        blocks = [(b.etype, b.conn) for b in model.blocks if b.part == part]
        tri = exterior_triangles(blocks)
        mset = np.zeros(model.nodes.shape[0], bool); mset[np.asarray(ma)] = True
        mt = tri[mset[tri].all(axis=1)]
        if not mt.shape[0]:
            continue
        tol = 0.1 * mean_edge_length(model.nodes, mt)
        nfree = model.add_tie(np.asarray(sl), mt, tol)
        nt = model.ties[-1][0].size if model.ties else 0
        tied.update(model.ties[-1][0].tolist() if model.ties else [])
        internal[part] = np.union1d(sl, ma)
        msgs.append(f"Part '{part}': internal tie between the pocket slice and the rest ({nt} node(s) tied, "
                    f"{nfree} outside the tolerance)")
    model.internal_tie_nodes = internal
    for it in interactions:                    # SPH particles: neither Tie nor cohesive interface
        if it["type"] in ("tie", "cohesive") and (model.is_sph(it["master"]) or model.is_sph(it["slave"])):
            raise ValueError(f"{it['type']} '{it['name']}': not available with an SPH part "
                             f"(use a contact)")
    for it in interactions:
        if it["type"] != "tie":
            continue
        mt, _ = surf(it["master"])
        _, sn = surf(it["slave"])
        sn = np.setdiff1d(sn, np.fromiter(tied, dtype=np.int64, count=len(tied)))
        tol = float(it.get("tol", 0.0)) or 0.1 * mean_edge_length(model.nodes, mt)
        nfree = model.add_tie(sn, mt, tol)
        nt = model.ties[-1][0].size if model.ties else 0
        tied.update(model.ties[-1][0].tolist() if model.ties else [])
        msgs.append(f"Tie '{it['name']}': {nt} slave node(s) tied, {nfree} outside the tolerance ({tol:.3g} m)")
    for it in interactions:                    # cohesive interfaces (delamination)
        if it["type"] != "cohesive":
            continue
        from .loads import exterior_faces
        mt, _ = surf(it["master"])
        st, sn = surf(it["slave"])
        sn = np.setdiff1d(sn, np.fromiter(tied, dtype=np.int64, count=len(tied)))
        tol = float(it.get("tol", 0.0)) or 0.1 * mean_edge_length(model.nodes, mt)
        # master triangles of the interface only (centre within tol of the slave surface): a slave node on an
        # edge must not be attached to a side face
        from .interactions import project_on_surface
        cen = model.nodes[mt].mean(axis=1)
        ext = np.vstack([model.nodes, cen])
        f_, _, _ = project_on_surface(ext, model.nodes.shape[0] + np.arange(cen.shape[0]), st, tol)
        keep = f_ >= 0
        # ... and with the two materials on opposite sides of the master triangle: a side face of a thin master
        # element whose centre is within tol of the coplanar side face of the slave part is not an interface face
        # (its springs would open along the plane of the plies)
        mconn = [b.conn for b in model.blocks if b.part == it["master"]]
        sconn = [b.conn for b in model.blocks if b.part == it["slave"]]
        if keep.any() and mconn and sconn:
            keep[keep] = _facing(model.nodes, mt[keep], st[f_[keep]], mconn, sconn)
        mt = mt[keep]
        if mt.shape[0] == 0:
            raise ValueError(f"cohesive interface '{it['name']}': master and slave surfaces more than "
                             f"{tol:.3g} m apart")
        sblocks = [(b.etype, b.conn) for b in model.blocks if b.part == it["slave"]]
        sfaces, _ = exterior_faces(sblocks)
        params = {k: it[k] for k in COHESIVE_DEFAULTS if k in it}
        nlink, nfree = model.add_cohesive(sn, mt, tol, params, sfaces, [c for _, c in sblocks],
                                          slave_blocks=[i for i, b in enumerate(model.blocks) if b.part == it["slave"]],
                                          master_blocks=[i for i, b in enumerate(model.blocks)
                                                         if b.part == it["master"]])
        if nlink == 0:
            raise ValueError(f"cohesive interface '{it['name']}': no slave node within {tol:.3g} m "
                             f"of the master surface")
        from .cohesive import describe as cdesc
        msgs.append(f"Cohesive interface '{it['name']}': {nlink} slave node(s) bonded ({cdesc({**COHESIVE_DEFAULTS, **params})})")
        if getattr(model, "coh_flipped", 0):
            msgs.append(f"  WARNING: {model.coh_flipped} of {nlink} master facets had an inward normal (left-handed "
                        f"element numbering?): reoriented so that opening = tension")
        if it.get("contact_after", True):
            for master, slave in ((it["master"], it["slave"]), (it["slave"], it["master"])):
                model.add_contact(master, slave, mu=float(it.get("mu", 0.0)), normal="hard", adjust=False,
                                  coh=len(model.cohesives))
            msgs.append(f"  hard contact between {it['master']} and {it['slave']} (after interface failure)")
    all_parts = list(dict.fromkeys(b.part for b in model.blocks))
    for it in interactions:                    # general contact: one symmetric pair per pair of parts
        if it["type"] != "general":
            continue
        pairs = general_pairs(it, all_parts, interactions)
        for a, b in pairs:
            for master, slave in ((a, b), (b, a)) if a != b else ((a, a),):
                model.add_contact(master, slave, mu=float(it.get("mu", 0.0)), normal=it.get("normal", "hard"),
                                  kfac=float(it.get("kfac", 0.1)), xi=float(it.get("xi", 0.1)),
                                  ktfac=float(it.get("ktfac", 0.5)), adjust=bool(it.get("adjust", True)))
        kind = "hard" if it.get("normal", "hard") == "hard" else "penalty"
        nself = sum(1 for a, b in pairs if a == b)
        msgs.append(f"General contact '{it['name']}' ({kind}): {len(interaction_parts(it, all_parts))} parts, "
                    f"{len(pairs) - nself} symmetric pair(s)" + (f" + {nself} self-contact(s)" if nself else "")
                    + f", μ = {float(it.get('mu', 0.0)):g}")
    for it in interactions:
        if it["type"] != "contact":
            continue
        pairs = [(it["master"], it["slave"])]
        self_c = it["master"] == it["slave"]
        if it.get("symmetric", True) and not self_c:
            pairs.append((it["slave"], it["master"]))
        for master, slave in pairs:
            model.add_contact(master, slave, mu=float(it.get("mu", 0.0)), normal=it.get("normal", "hard"),
                              kfac=float(it.get("kfac", 0.1)), xi=float(it.get("xi", 0.1)),
                              ktfac=float(it.get("ktfac", 0.5)), adjust=bool(it.get("adjust", True)))
        kind = "hard" if it.get("normal", "hard") == "hard" else "penalty"
        if self_c:
            msgs.append(f"Self-contact '{it['name']}' ({kind}): {it['master']}, μ = {float(it.get('mu', 0.0)):g}")
        else:
            msgs.append(f"Contact '{it['name']}' ({kind}): {it['master']} / {it['slave']}"
                        f"{' (symmetric)' if it.get('symmetric', True) else ''}, μ = {float(it.get('mu', 0.0)):g}")
    from .model import SPLIT_DEFAULTS
    for pname, so in getattr(model, "split_options", {}).items():   # node splitting: contact between the lips
        so = {**SPLIT_DEFAULTS, **so}
        if not any(b.part == pname and b.point_deletion == "split" for b in model.blocks):
            continue
        if so["contact"] == "none":
            msgs.append(f"Node splitting '{pname}': no contact between the lips")
        elif any(c["master"] == pname and c["slave"] == pname for c in model.contacts):
            msgs.append(f"Node splitting '{pname}': lips handled by the existing self-contact of the part")
        else:
            model.add_contact(pname, pname, mu=float(so["mu"]), normal=so["contact"], adjust=False)
            msgs.append(f"Node splitting '{pname}': contact between the lips (self-contact, {so['contact']}, "
                        f"μ = {float(so['mu']):g})")
    for c in model.pcontacts:
        msgs.append(f"  SPH particle contact: {c['a']}" + (" (between its SPH blocks)" if c["self"] else f" / {c['b']}"))
    return msgs


def part_blocks(mesh: MeshData, part: str):
    """Blocks of the mesh that belong to a part."""
    return [(et, c) for (et, c), bp in zip(mesh.blocks, mesh.block_parts) if bp == part]


def check_overlaps(case: dict, mesh: MeshData, pairs=None):
    """Initial interpenetrations: [(master, slave, number of nodes, max depth, mean edge)].
    pairs: pairs of parts to test (default: those of the contacts).
    """
    from .interactions import interpenetration, exterior_triangles, mean_edge_length
    if pairs is None:
        pairs = []
        for it in case.get("interactions", []):
            if it["type"] == "contact" and it.get("master") != it.get("slave") \
                    and it.get("master") in mesh.part_ranges and it.get("slave") in mesh.part_ranges:
                pairs.append((it["master"], it["slave"]))
                if it.get("symmetric", True):
                    pairs.append((it["slave"], it["master"]))
        allp = list(mesh.part_ranges)
        for it in case.get("interactions", []):
            if it["type"] == "general":
                for a, b in general_pairs(it, allp, case.get("interactions", [])):
                    if a != b:
                        pairs += [(a, b), (b, a)]
    out = []
    for master, slave in pairs:
        n, depth = interpenetration(mesh.nodes, part_blocks(mesh, slave), part_blocks(mesh, master))
        if n:
            h = mean_edge_length(mesh.nodes, exterior_triangles(part_blocks(mesh, master)))
            out.append((master, slave, n, depth, h))
    return out


def vumat_units_warning(v: dict) -> str:
    """Consistency between the unit system chosen for a VUMAT and its PROPS: the modulus E (field in SI, for the
    time step) must appear in the PROPS in Pa (SI) or in MPa (mm-t-s). Returns a warning or "".
    """
    E = float(v.get("E", 0) or 0)
    props = [abs(float(x)) for x in v.get("props", []) if x]
    if 0 < E < 1e7:
        return ("E = %.3g Pa for the time step is very low: this field is always in Pa (SI), even if the "
                "VUMAT is in mm-t-s-MPa (wrong time step and hourglass)" % E)
    if E <= 0 or not props:
        return ""
    near = lambda target: any(0.2 * target <= p <= 5 * target for p in props)        # noqa: E731
    units = v.get("units", "SI")
    if units == "SI" and near(E / 1e6) and not near(E):
        return ("the PROPS seem to be in MPa (a value close to E = %.3g Pa / 1e6) whereas the units of the "
                "VUMAT are SI: choose 'mm, t, s, MPa' otherwise the stresses will be 10⁶ times too low" % E)
    if units == "mm" and near(E) and not near(E / 1e6):
        return ("the PROPS seem to be in Pa (a value close to E = %.3g Pa) whereas the units of the VUMAT "
                "are mm-t-s-MPa: choose 'SI' otherwise the stresses will be 10⁶ times too high" % E)
    return ""


def is_mesh_info(w: str) -> bool:
    """Purely informative mesh message (statistics: SPH particles, random mesh, hybrid) - not a point to check,
    unless a defect is reported.
    """
    if "off the original surface" in w:
        return False
    return any(k in w for k in ("hybrid", "SPH: ", "random mesh:", "node sets transferred", "swept mesh (",
                                "eroded elements converted to SPH"))


def check_case(case: dict, mesh: MeshData, overlaps: bool = True) -> list[str]:
    """Warnings before a run."""
    msgs = [w for w in mesh.warnings if not is_mesh_info(w)]     # mesh information: not blocking
    for part in case["parts"]:
        if part.get("material") not in case["materials"]:
            msgs.append(f"part '{part['name']}': no material assigned")
        elif any(s.get("source") == "composite" for s in part["sources"]):
            spec_ = matlib.normalize(case["materials"][part["material"]])
            el = spec_.get("elasticity", {}).get("model")
            if el not in ("orthotropic", "transverse_isotropic") and spec_.get("family") != "user":
                msgs.append(f"part '{part['name']}': laminate with a non-orthotropic material "
                            f"(ply orientations have no effect)")
    from .model import rigid_material_check
    for part in case["parts"]:                  # rigid bodies: purely elastic material
        if part.get("rigid"):
            try:
                rigid_material_check(case["materials"].get(part.get("material"), {}))
            except ValueError as exc:
                msgs.append(f"part '{part['name']}': {exc}")
            if (part.get("phase_field") or {}).get("enabled") or part.get("erosion") or part.get("erosion_to_sph"):
                msgs.append(f"part '{part['name']}': rigid body: erosion / phase-field settings ignored")
        elif hex_integration(part) == "full" and part.get("hourglass"):
            msgs.append(f"part '{part['name']}': C3D8 full integration: hourglass setting ignored")
    hinted = set()                              # anisotropic VUMAT without reference stiffness
    for bp, bm, ax in zip(mesh.block_parts, mesh.block_materials, mesh.block_axes):
        spec_ = case["materials"].get(bm, {})
        if (ax is not None and spec_.get("family") == "user" and not spec_.get("vumat", {}).get("ortho_ref")
                and bm not in hinted):
            hinted.add(bm)
            msgs.append(f"material '{bm}': VUMAT used with material axes (plies / orientation, part '{bp}') "
                        f"without an orthotropic reference stiffness: the time step and the hourglass use the "
                        f"isotropic E, ν (hourglass modes of the plies too stiff or too soft). Give E1…G23 "
                        f"in the material (VUMAT box, 'Fill from PROPS')")
    for name, spec in case["materials"].items():
        try:
            matlib.validate(matlib.normalize(spec))
        except (ValueError, KeyError) as exc:
            msgs.append(f"material '{name}': {exc}")
        if spec.get("family") == "user" and spec.get("vumat", {}).get("static_locals"):
            msgs.append(f"material '{name}': 'Local variables persist between calls' is ticked: the VUMAT calls of "
                        f"this material run one at a time (serial, other OpenMP threads idle): the job can be "
                        f"several times slower. Untick it unless the VUMAT really reuses local variables "
                        f"between increments")
        if spec.get("family") == "user":
            w = vumat_units_warning(matlib.normalize(spec)["vumat"])
            if w:
                msgs.append(f"material '{name}': {w}")
            f = Path(spec.get("vumat", {}).get("file", ""))
            if not f.is_file():
                msgs.append(f"material '{name}': VUMAT file not found ({f})")
            else:
                from .vumat import scan
                v = matlib.normalize(spec)["vumat"]
                info = scan(f, v["props"])
                if info["nstatev"] > int(v["nstatev"]):
                    msgs.append(f"material '{name}': the VUMAT uses SDVs up to {info['nstatev']} but "
                                f"NSTATEV = {int(v['nstatev'])} (writing out of the array: job impossible)")
                if info["nprops"] > len(v["props"]):
                    msgs.append(f"material '{name}': the VUMAT reads props({len(v['props']) + 1}.."
                                f"{info['nprops']}) which are not given (value 0: risk of division "
                                f"by zero, elements deleted from the start)")
                for o in info.get("overflow", []):
                    msgs.append(f"material '{name}': with the given PROPS, {o} (out-of-bounds write in the VUMAT)")
    names = {p["name"] for p in case["parts"]}
    allp = [p["name"] for p in case["parts"]]
    for part in case["parts"]:                  # phase-field damage: mesh, VUMAT
        pf = part.get("phase_field") or {}
        if not pf.get("enabled"):
            continue
        if part.get("formulation") == "sph":
            msgs.append(f"part '{part['name']}': phase-field damage is not available for SPH particles")
            continue
        sizes = []
        for (et, conn), bp in zip(mesh.blocks, mesh.block_parts):
            if bp == part["name"] and et in ("C3D8R", "C3D4") and len(conn):
                x = mesh.nodes[conn[:, :2]]
                sizes.append(float(np.linalg.norm(x[:, 1] - x[:, 0], axis=1).mean()))
        l = float(pf.get("l", 0.0))
        if sizes and l > 0 and max(sizes) > 0.5 * l:
            msgs.append(f"part '{part['name']}': phase-field length l = {l:.3g} m but element size ≈ "
                        f"{max(sizes):.3g} m: the damage band is not resolved (mesh size ≤ l/2 advised), the "
                        f"fracture energy is overestimated")
        if pf.get("fracture") == "remesh":
            if part.get("erosion_to_sph"):
                msgs.append(f"part '{part['name']}': phase-field fracture by local remeshing: the conversion of "
                            f"eroded elements to SPH only concerns elements eroded by the other criteria")
            nel = sum(len(c) for (et, c), bp in zip(mesh.blocks, mesh.block_parts) if bp == part["name"])
            res = float(pf.get("reserve", 0.03))
            msgs.append(f"part '{part['name']}': phase-field fracture by local remeshing (cut at d ≥ "
                        f"{float(pf.get('cut_d', 0.95)):g}, {'stiffness restored' if pf.get('after_cut') == 'restore' else 'damage kept'} "
                        f"after the cut): reserve of ~{int((16 if model_type(case) != '3D' else 32) * max(32, res * nel))} "
                        f"{'triangles' if model_type(case) != '3D' else 'tetrahedra'} written in the results "
                        f"(up to ~{int(max(32, res * nel))} cut elements; increase 'reserve' for long cracks)")
        spec = case["materials"].get(part.get("material"), {})
        pdrv, pdeg = pf.get("driving", "solver"), pf.get("degradation", "solver")
        if (pdrv == "sdv" or pdeg == "user") and spec.get("family") != "user":
            msgs.append(f"part '{part['name']}': phase-field driving energy from an SDV / user degradation "
                        f"(vudegrade) need a VUMAT material")
        if spec.get("family") == "user":
            v = matlib.normalize(spec)["vumat"]
            if pdrv == "sdv" and not 1 <= int(pf.get("driving_sdv", 0)) <= int(v["nstatev"]):
                msgs.append(f"part '{part['name']}': phase-field driving-energy SDV {pf.get('driving_sdv', 0)} "
                            f"outside [1, NSTATEV = {int(v['nstatev'])}]")
            if pdeg == "user":
                from .vumat import scan
                try:
                    ok = scan(v["file"])["has_vudegrade"] or bool(v.get("degrade_file")
                                                                  and scan(v["degrade_file"])["has_vudegrade"])
                except OSError:
                    ok = True                      # missing file: reported elsewhere
                if not ok:
                    msgs.append(f"part '{part['name']}': user phase-field degradation but no 'subroutine "
                                f"vudegrade' in the VUMAT file nor in a degradation file")
            if pdeg == "user":
                pass                               # the VUMAT and vudegrade handle the damage themselves
            elif int(v.get("damage_sdv", 0)) or int(v.get("delete_sdv", 0)):
                msgs.append(f"part '{part['name']}': phase-field damage with a VUMAT that has its own damage / "
                            f"deletion SDV: the VUMAT must return the undamaged (effective) stress, the solver "
                            f"applies the degradation g(d); otherwise the damage is counted twice")
    for part in case["parts"]:                  # erosion -> SPH without self-contact: free particles
        if not part.get("erosion_to_sph") or part.get("formulation") == "sph":
            continue
        selfc = any((it["type"] == "general" and it.get("self_contact") and part["name"] in interaction_parts(it, allp))
                    or (it["type"] == "contact" and it.get("master") == it.get("slave") == part["name"])
                    for it in case.get("interactions", []))
        if not selfc:
            msgs.append(f"part '{part['name']}': eroded elements become SPH particles but the part has no "
                        f"self-contact: the particles will not interact with the remaining elements of their "
                        f"own part (tick 'self-contact' in the general contact)")
    for it in case.get("interactions", []):
        if it["type"] in ("general", "contact") and it.get("normal", "hard") == "penalty" \
                and float(it.get("kfac", 0.1)) > 0.2:
            msgs.append(f"contact '{it['name']}': penalty stiffness {float(it['kfac']):g} x m/dt² > 0.2: explicit "
                        f"penalty contact becomes unstable (energy created, see the energy balance); use 0.05 – 0.2 "
                        f"or the hard (kinematic) contact")
        if it["type"] == "general":
            miss = [p for p in it.get("parts") or [] if p not in names]
            if miss:
                msgs.append(f"general contact '{it['name']}': part(s) not found: {', '.join(miss)}")
            continue
        for role in ("master", "slave"):
            if it.get(role) not in names:
                msgs.append(f"interaction '{it['name']}': {role} part '{it.get(role)}' not found")
        if it.get("master") == it.get("slave") and it["type"] in ("tie", "cohesive"):
            msgs.append(f"Tie constraint '{it['name']}': identical master and slave")
    for kind, items in (("BC", case.get("bcs", [])), ("initial velocity", case.get("initial_velocities", [])),
                        ("initial temperature", case.get("initial_temperatures", []))):
        for it in items:
            try:
                n = select_nodes(mesh, it["selection"]).size
            except Exception as exc:  # noqa: BLE001
                msgs.append(f"{kind} '{it.get('name', '')}': {exc}")
                continue
            if n == 0:
                msgs.append(f"{kind} '{it.get('name', '')}': no node selected")
    amps = {a["name"] for a in case.get("amplitudes", [])}
    for a in case.get("amplitudes", []):
        try:
            amplitude_table(a, float(case["control"]["t_end"]))
        except (ValueError, KeyError, TypeError) as exc:
            msgs.append(f"amplitude '{a.get('name', '')}': {exc}")
    for ld in case.get("loads", []):
        if ld.get("amplitude") and ld["amplitude"] not in amps:
            msgs.append(f"load '{ld['name']}': unknown amplitude '{ld['amplitude']}'")
        try:
            if ld["kind"] in SURFACE_LOADS:
                n = surface_faces(mesh, ld["surface"], select_nodes)[0].shape[0]
                what = "no exterior face"
            else:
                nodes = select_nodes(mesh, ld.get("selection", {"type": "all"}))
                n = nodes.size
                what = "no node selected"
                if ld["kind"] == "moment" and n:
                    from .loads import moment_forces
                    _, lost = moment_forces(mesh.nodes[nodes], ld["vector"])
                    if lost > 1e-6:
                        msgs.append(f"moment '{ld['name']}': nodes (nearly) aligned or single node, "
                                    f"{100 * lost:.0f}% of the moment cannot be applied (no rotational dof)")
        except Exception as exc:  # noqa: BLE001
            msgs.append(f"load '{ld.get('name', '')}': {exc}")
            continue
        if n == 0:
            msgs.append(f"load '{ld.get('name', '')}': {what}")
    for bc in case.get("bcs", []):
        if bc.get("amplitude") and bc["amplitude"] not in amps:
            msgs.append(f"boundary condition '{bc.get('name', '')}': unknown amplitude '{bc['amplitude']}'")
    moving_bc = any(abs(float(b.get("value", 0.0))) > 0 for b in case.get("bcs", []))
    if not case.get("initial_velocities") and not case.get("loads") and not moving_bc:
        msgs.append("no initial velocity, no load: nothing will move")
    for st in case.get("sets", []):
        try:
            from .sets import evaluate_set
            if evaluate_set(mesh, st, select_nodes).size == 0:
                msgs.append(f"set '{st['name']}': empty")
        except Exception as exc:  # noqa: BLE001
            msgs.append(f"set '{st.get('name', '')}': {exc}")
    if overlaps:
        for master, slave, n, depth, h in check_overlaps(case, mesh):
            if depth <= 1e-6 * h:                   # coincident surfaces (initial contact): nothing to report
                continue
            if depth > 0.5 * h:
                msgs.append(f"DEEP initial overlap: {n} node(s) of '{slave}' inside '{master}' "
                            f"(up to {depth:.3g} m, mean edge {h:.3g} m) — reposition the parts "
                            f"(Assembly tab, 'Snap'), otherwise elements will be crushed")
            else:
                msgs.append(f"initial overlap: {n} node(s) of '{slave}' inside '{master}' (up to "
                            f"{depth:.3g} m) — they will be moved onto the surface at start-up")
    if len(case["parts"]) > 1:
        linked = {p for it in case.get("interactions", []) for p in interaction_parts(it, list(names))}
        alone = [p["name"] for p in case["parts"] if p["name"] not in linked]
        if alone:
            msgs.append(f"part(s) without interaction (will not touch any other part): {', '.join(alone)}")
    return msgs


# --------------------------------------------------------------------------
# Geometric lines of a part (mesh seeds picked with the mouse)
# --------------------------------------------------------------------------
def _place(points, src, part):
    """Global coordinates of points of a source (transformations of the source, then of the part)."""
    from .assembly import apply_transforms
    P = np.asarray(points, float)
    if src.get("transforms"):
        P = apply_transforms(P, src["transforms"])
    tr = np.asarray(part.get("translate", [0.0, 0.0, 0.0]), dtype=float)
    if np.any(tr != 0):
        P = P + tr
    return apply_transforms(P, part.get("transforms", []))


def _rs_part_edges(part, src):
    """Lines of a part with a side pocket: lines of the meshing regions (slice swept along the pocket, rest)."""
    from .features import resweep_regions
    regs = resweep_regions(src)
    if regs is None:
        return None
    out = []
    for name, rsrc, to_real in regs:
        for e in part_edges({"name": "_", "sources": [rsrc]}):
            P = np.asarray(e["pts"], float)
            if to_real is not None:                          # non-linear morphing: line resampled
                t = np.linspace(0.0, 1.0, 33)[:, None]
                P = to_real(np.vstack([P[:1]] + [a + t[1:] * (b - a) for a, b in zip(P[:-1], P[1:])]))
            lab = e["label"]
            if name == "A":                                  # virtual frame: section swept along the pocket
                lab = (f"section edge {e['key']['ent'] + 1}" if e["key"]["kind"] == "entity" else
                       "edge along the pocket axis") + (" (pocket slice)" if len(regs) > 1 else "")
            else:
                lab = "rest of the part: " + lab
            out.append({**e, "key": {"kind": "rs", "reg": name, "sub": e["key"]}, "label": lab,
                        "pts": _place(P, src, part), "rs_cuts": bool(rsrc.get("path_cuts")),
                        "length": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))})
    return out


def seed_points(part: dict, use_mesh: bool = True) -> list:
    """Mesh seeds of the lines of the part (before meshing): [{"pts": (k, 3), "seeded": seed imposed by the
    user}] - division points of the lines according to the settings of the source (line seeds, sweep seeds,
    divisions of the generator, otherwise element size).
    """
    from . import sketch as sk
    srcs = part.get("sources", [])
    if len(srcs) != 1:
        return []
    src = srcs[0]
    kind = src.get("source")
    if kind == "sketch" and src.get("cuts"):                # side pocket: seeds of the meshing regions
        from .features import resweep_regions
        regs = resweep_regions(src)
        if regs is not None:
            out = []
            for name, rsrc, to_real in regs:
                for e in seed_points({"name": "_", "sources": [rsrc]}):
                    P = to_real(e["pts"]) if to_real is not None else e["pts"]
                    out.append({**e, "pts": _place(P, src, part)})
            # actual positions (partitions of the pocket, join of the regions): read on the mesh (slow:
            # use_mesh=False for the immediate preview, the interface computes them in the background)
            return _mesh_seed_points(part, src, out) if use_mesh else out
    return _seed_points(part, src, kind)


_SEED_MESH_CACHE = {}


def _rs_mesh_nodes(src, key):
    """Mesh nodes of a part with a side pocket (cached); the sources actually meshed (partitions) stay attached
    to the equivalent sweep (features.resweep).
    """
    from . import sketch as sk
    from .features import resweep
    r = resweep(src)
    fresh = r is not None and (getattr(r, "used_src", None) is None if not hasattr(r, "A")
                               else getattr(r.A, "used_src", None) is None or getattr(r, "used_B", None) is None)
    if key not in _SEED_MESH_CACHE or fresh:
        try:
            nodes = sk.build(src)[0]
        except Exception:  # noqa: BLE001 (meshing impossible: planned seeds)
            nodes = None
        if len(_SEED_MESH_CACHE) > 8:
            _SEED_MESH_CACHE.clear()
        _SEED_MESH_CACHE[key] = nodes
    return _SEED_MESH_CACHE[key]


def partition_lines(part: dict, use_mesh: bool = True) -> list:
    """Partition lines of the part before meshing (global coordinates, polylines (k, 3)): drawn lines and Smart
    partition lines of the sketch, cuts of the sweep; part with a side pocket: partitions of the meshing regions
    as the mesh uses them (computed: use_mesh=True, slow).
    """
    srcs = part.get("sources", [])
    if len(srcs) != 1:
        return []
    src = srcs[0]
    if src.get("source") != "sketch":
        return []
    if needs_mesh_seeds(part):
        if not use_mesh:
            return [np.asarray(e["pts"], float) for e in part_edges(part) if e.get("partition")]
        import json
        from .features import resweep, SplitSweep
        try:
            key = json.dumps(src, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return []
        if _rs_mesh_nodes(src, key) is None:
            return [np.asarray(e["pts"], float) for e in part_edges(part) if e.get("partition")]
        r = resweep(src)
        regs = [(r.A, getattr(r.A, "used_src", None), r.A.to_real), (None, getattr(r, "used_B", None), None)] \
            if isinstance(r, SplitSweep) else [(r, getattr(r, "used_src", None), r.to_real)]
        out = []
        for _, rsrc, to_real in regs:
            if rsrc is None:
                continue
            for e in part_edges({"name": "_", "sources": [rsrc]}):
                if not e.get("partition"):
                    continue
                P = np.asarray(e["pts"], float)
                if to_real is not None:
                    t = np.linspace(0.0, 1.0, 33)[:, None]
                    P = to_real(np.vstack([P[:1]] + [a + t[1:] * (b - a) for a, b in zip(P[:-1], P[1:])]))
                out.append(_place(P, src, part))
        return out
    return [np.asarray(e["pts"], float) for e in part_edges(part) if e.get("partition")]


def needs_mesh_seeds(part: dict) -> bool:
    """Are the seeds read on the mesh (part with a side pocket)?"""
    srcs = part.get("sources", [])
    if len(srcs) != 1 or srcs[0].get("source") != "sketch" or not srcs[0].get("cuts"):
        return False
    from .features import resweep_regions
    try:
        return resweep_regions(srcs[0]) is not None
    except Exception:  # noqa: BLE001
        return False


def _mesh_seed_points(part, src, approx):
    """Seeds of a part with a side pocket read on its mesh (partitions of the pocket, join of the regions: actual
    positions of the nodes along each line); fallback: planned positions approx.
    """
    import json
    from . import sketch as sk
    try:
        key = json.dumps(src, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return approx
    nodes = _rs_mesh_nodes(src, key)
    if nodes is None:
        return approx
    edges = part_edges(part)
    if len(edges) != len(approx):
        return approx
    X = _place(nodes, src, part)
    size = float(np.ptp(X, axis=0).max()) or 1.0
    tol = 1e-6 * size
    out = []
    for e, ap in zip(edges, approx):
        P = np.asarray(e["pts"], float)
        A_, B_ = P[:-1], P[1:]
        lo, hi = P.min(axis=0) - tol, P.max(axis=0) + tol
        cand = np.nonzero(np.all((X >= lo) & (X <= hi), axis=1))[0]
        if not cand.size:
            out.append(ap); continue
        Q = X[cand]
        d = B_ - A_
        L2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
        t = np.clip(np.einsum("kij,ij->ki", Q[:, None, :] - A_[None], d) / L2, 0.0, 1.0)
        F = A_[None] + t[..., None] * d[None]
        dist = np.linalg.norm(F - Q[:, None, :], axis=2)
        k = dist.argmin(axis=1)
        on = dist[np.arange(len(Q)), k] <= tol
        if on.sum() < 2:
            out.append(ap); continue
        sc = np.concatenate([[0.0], np.cumsum(np.sqrt(L2))])
        par = sc[k[on]] + t[np.nonzero(on)[0], k[on]] * np.sqrt(L2[k[on]])
        Qs = Q[on][np.argsort(par)]
        out.append({**ap, "pts": Qs, "n": len(Qs) - 1})
    return out


def _seed_points(part, src, kind):
    """Planned seed points of the lines of a source of the given kind (sketch, generator...)."""
    from . import sketch as sk
    if kind == "sketch":
        try:
            a = sk.analyze(src["sketch"]["entities"])
            h, n_path, hdir, hw = sk.sizes3(src, a)
        except sk.SketchError:
            return []
        seeds = {str(k): int(v) for k, v in (src.get("edge_seeds") or {}).items()}
        pseeds = {str(k): int(v) for k, v in (src.get("path_seeds") or {}).items()}
        cuts = sk.path_cuts(src)
        if src["feature"].get("type") == "path" and not src.get("path_seed"):
            n_path = None                                    # layers: length of the path / size
    elif kind == "generator":
        p = dict(src["params"])
        if src.get("sizing") == "size":
            p = counts_from_size(src["generator"], p, float(src.get("element_size", 0.0)))
        elif src.get("sizing") == "size3":
            p = counts_from_size3(src["generator"], p, src)
    else:
        return []
    out = []
    ebias = (src.get("edge_bias") or {}) if kind == "sketch" else {}
    for e in part_edges(part):
        key = e["key"]
        seeded = False
        bias = None
        if kind == "sketch":
            bias = ebias.get(str(key["ent"])) if key["kind"] == "entity" else src.get("path_bias")
        if kind == "sketch":
            if key["kind"] == "entity":
                if str(key["ent"]) in seeds:
                    n, seeded = seeds[str(key["ent"])], True
                else:
                    n = max(1, int(round(e["length"] / (h if hdir is None else min(hdir)))))
                    ent = src["sketch"]["entities"][key["ent"]]
                    if ent["type"] != "line":
                        try:
                            n = max(n, sk.Curve.from_entity(ent).min_segments())
                        except sk.SketchError:
                            pass
            else:
                sg = str(key.get("seg", 0))
                if cuts and sg in pseeds:
                    n, seeded = pseeds[sg], True
                elif src.get("path_seed") and not cuts:
                    n, seeded = int(src["path_seed"]), True
                else:
                    n = n_path if (n_path and not cuts) else max(1, int(round(e["length"] / (hw or h))))
        else:
            try:
                if key["kind"] == "axis":
                    n = int(p["n" + key["axis"]])
                else:
                    n = {"arc": 2 * int(p["n_core"]), "radial": int(p["n_core"]) + int(p["n_ring"]),
                         "z": int(p["n_z"])}[key["what"]]
            except (KeyError, ValueError):
                continue
        P = np.asarray(e["pts"], float)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        sc = np.concatenate([[0.0], np.cumsum(seg)])
        if sc[-1] <= 0:
            continue
        fr_ = sk.bias_fractions(int(n), float(bias.get("ratio", 1.0)), bias.get("mode", "single"),
                                bool(bias.get("flip"))) if bias else np.linspace(0.0, 1.0, int(n) + 1)
        if kind == "sketch":                                    # imposed positions (conforming join)
            ep = (src.get("edge_points") or {}).get(str(key.get("ent"))) if key["kind"] == "entity" else None
            if ep and len(P) == 2:
                fr_, n = np.asarray(ep, float), len(ep) - 1
            elif key["kind"] == "path" and src.get("path_fracs") and not sk.path_cuts(src):
                fr_ = np.asarray(src["path_fracs"], float); n = len(fr_) - 1
        tq = fr_ * sc[-1]
        seeded = seeded or bool(bias)
        Q = np.column_stack([np.interp(tq, sc, P[:, j]) for j in range(3)])
        out.append({"pts": Q, "seeded": seeded, "n": int(n)})
    return out


def part_edges(part: dict) -> list:
    """Geometric lines of the part, in global coordinates: [{"key": ..., "label": str, "pts": (k, 3), "length": L}].
    key: {"kind": "entity", "ent": i} (line / arc / circle i of the sketch), {"kind": "path"} (edges of the
    sweep), {"kind": "axis", "axis": "x"|"y"|"z"} (box generator), {"kind": "qc", "what": "arc"|"radial"|"z"}
    (quarter cylinder). Unsupported sources: [].
    """
    from . import sketch as sk
    srcs = part.get("sources", [])
    if len(srcs) != 1:
        return []
    src = srcs[0]
    out = []
    kind = src.get("source")
    if kind == "generator":
        p, gen = src["params"], src["generator"]
        if gen == "box":
            lx, ly, lz = float(p["lx"]), float(p["ly"]), float(p["lz"])
            for ax, d in (("x", (lx, 0, 0)), ("y", (0, ly, 0)), ("z", (0, 0, lz))):
                others = [k for k in range(3) if d[k] == 0]
                for a in (0, 1):
                    for b in (0, 1):
                        o = np.zeros(3)
                        o[others[0]] = a * (lx, ly, lz)[others[0]]
                        o[others[1]] = b * (lx, ly, lz)[others[1]]
                        P = np.vstack([o, o + np.asarray(d, float)])
                        out.append({"key": {"kind": "axis", "axis": ax}, "label": f"edge along {ax.upper()}",
                                    "pts": _place(P, src, part), "length": float(np.linalg.norm(d))})
        elif gen == "quarter_cylinder":
            R, L = float(p["R"]), float(p["L"])
            th = np.linspace(0.0, 0.5 * math.pi, 33)
            for z in (0.0, L):
                arc = np.column_stack([R * np.cos(th), R * np.sin(th), np.full_like(th, z)])
                out.append({"key": {"kind": "qc", "what": "arc"}, "label": "outer arc", "pts": _place(arc, src, part),
                            "length": 0.5 * math.pi * R})
                for P in (np.array([[0, 0, z], [R, 0, z]]), np.array([[0, 0, z], [0, R, z]])):
                    out.append({"key": {"kind": "qc", "what": "radial"}, "label": "radius",
                                "pts": _place(P, src, part), "length": R})
            for P in (np.array([[R, 0, 0], [R, 0, L]]), np.array([[0, R, 0], [0, R, L]]), np.array([[0, 0, 0], [0, 0, L]])):
                out.append({"key": {"kind": "qc", "what": "z"}, "label": "edge along the axis",
                            "pts": _place(P, src, part), "length": L})
    elif kind == "sketch":
        if src.get("cuts"):
            rs = _rs_part_edges(part, src)
            if rs is not None:
                return rs
        ents = src["sketch"]["entities"]
        feature = src["feature"]
        if feature.get("type") == "path":
            from .pathsweep import edges as path_edges
            return out + path_edges(src, lambda P: _place(P, src, part))
        plane = sk.feature_plane(feature)
        rev = feature.get("type") == "revolve"
        full = rev and abs(float(feature.get("angle", 360.0)) - 360.0) < 1e-9
        size = sk.analyze(ents)["size"]
        bounds = [0.0] + sk.path_cuts(src) + [1.0]
        fr, at = [0.0], [0]                       # sampling positions; index of each cut
        for k in range(len(bounds) - 1):
            m = max(2, int(math.ceil(float(feature.get("angle", 360.0)) * (bounds[k + 1] - bounds[k]) / 5.0))) if rev else 1
            fr += list(np.linspace(bounds[k], bounds[k + 1], m + 1)[1:])
            at.append(len(fr) - 1)
        fr = np.array(fr)
        n_path = len(fr) - 1
        verts = []
        for i, e in enumerate(ents):
            if e.get("construction"):
                continue
            try:
                c = sk.Curve.from_entity(e, i)
            except sk.SketchError:
                continue
            P2 = c.points(np.linspace(0.0, 1.0, 2 if c.kind == "line" else 49))
            nodes, idx = sk._layers(P2, plane, feature, n_path, 1e-9 * size, fr)
            part_ = bool(e.get("partition"))
            for j, k in enumerate(at):
                if full and j == len(at) - 1:
                    continue
                cut = 0 < j < len(at) - 1
                out.append({"key": {"kind": "entity", "ent": i},
                            "label": f"{'partition ' if part_ else ''}{e['type']} {i + 1} of the sketch"
                                     + (" (sweep cut)" if cut else ""),
                            "pts": _place(nodes[idx[k]], src, part), "length": c.length(),
                            "partition": part_ or cut})
            if not c.closed:
                verts.append((c.start, part_)); verts.append((c.end, part_))
        if verts:
            q = 1e-9 * size
            seen = {}
            for p, pp in verts:
                key_ = tuple(np.round(np.asarray(p) / q).astype(np.int64))
                seen[key_] = seen.get(key_, True) and pp           # vertex of partitions only
            V = np.array([np.array(k_) * q for k_ in seen])
            only_part = list(seen.values())
            nodes, idx = sk._layers(V, plane, feature, n_path, 1e-9 * size, fr)
            for j in range(len(V)):
                for sgi in range(len(at) - 1):
                    P = nodes[idx[at[sgi]:at[sgi + 1] + 1, j]]
                    if np.ptp(P, axis=0).max() <= 1e-9 * size:      # vertex on the revolution axis
                        continue
                    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
                    lab = "revolution edge" if rev else "extrusion edge"
                    out.append({"key": {"kind": "path", "seg": sgi}, "label": lab + (f" (segment {sgi + 1})" if len(at) > 2 else ""),
                                "pts": _place(P, src, part), "length": L, "partition": bool(only_part[j])})
    return out

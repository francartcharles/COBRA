"""Laminates: a part is used as the elementary ply, replicated in adjacent layers along the stacking axis,
with a sequence of orientations.

Composite frame: axis 3 = stacking axis (global X, Y or Z), axis 1 of the frame (X_c) = 0 degree direction
chosen among the two other global axes (in the plane of the contact faces of the plies, parallel to their
sides), Y_c = Z_c x X_c. Ply of angle theta: material axis 1 (fibres) = cos theta X_c + sin theta Y_c,
axis 2 = Z_c x axis 1, axis 3 = Z_c (rotation around the stacking axis, right-hand rule). The moduli E1,
E2, E3, G12... of the orthotropic material are expressed in these axes.

Ply frame (frame):
    "global"     : constant composite frame (orthonormal) - default;
    "local"      : follows the curvature of the plies, orthonormal: axis 3 = local normal to the ply faces,
                   axis 1 of the composite projected on the local tangent plane;
    "local_skew" : non-orthonormal: axes 1 and 2 tangent to the plies (as "local"), axis 3 = stacking axis
                   (direction of the translation between plies); the solver then works with conjugate
                   stresses (Q^-1 sigma Q^-T), a little more expensive.
Stacking step: ply thickness measured along the stacking axis (gap between its lower and upper faces, also
valid for a curved ply) or a given distance ("pitch", >= thickness: gap between plies, to be bonded by Tie
or contact).

Mesh source:
    {"source": "composite", "base": {base part: sources, translate, transforms, merge_tol},
     "axis": "z", "zero": "x", "angles": [0, 90, 90, 0], "ply": None | k,
     "frame": "global" | "local" | "local_skew", "pitch": None | distance}
ply = None: all the plies in one part (common nodes at the interfaces), one block per ply;
ply = k: only ply k (separate parts, bonded afterwards by Tie or contact).
"aligned": True (separate plies only, base ply = sketch extruded along the stacking axis): each ply is
remeshed with a mesh aligned on its fibres (mesh_type "fibre", angle of the ply) - the meshes of the plies
differ, hence separate parts bonded by Tie.
"""
from __future__ import annotations

import math
import re

import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}

LAYUPS = {
    "[0]": ("Unidirectional [0]", [0]),
    "[0/90]": ("Cross-ply [0/90]", [0, 90]),
    "[0/90]s": ("Symmetric cross-ply [0/90]s", [0, 90, 90, 0]),
    "[90/0]": ("Cross-ply [90/0]", [90, 0]),
    "[±45]": ("Angle-ply [+45/−45]", [45, -45]),
    "[±45]s": ("Symmetric angle-ply [+45/−45]s", [45, -45, -45, 45]),
    "[0/45/90/-45]": ("Quasi-isotropic [0/45/90/−45]", [0, 45, 90, -45]),
    "[0/45/90/-45]s": ("Symmetric quasi-isotropic [0/45/90/−45]s", [0, 45, 90, -45, -45, 90, 45, 0]),
    "[45/0/-45/90]s": ("Quasi-isotropic [45/0/−45/90]s", [45, 0, -45, 90, 90, -45, 0, 45]),
    "[0/60/-60]": ("Quasi-isotropic [0/60/−60]", [0, 60, -60]),
    "[0/45/90/45/90]": ("[0/45/90/45/90]", [0, 45, 90, 45, 90]),
    "[0/±45/90]s": ("[0/±45/90]s", [0, 45, -45, 90, 90, -45, 45, 0]),
    "[0/0/90]": ("[0₂/90]", [0, 0, 90]),
}


def parse_layup(text: str) -> list[float]:
    """"0, 45, 90, -45", "[0/+-45/90]s", "[0/90]2s"... -> list of angles (degrees). Supports +-/-+ pairs,
    repetitions (_n or xn), a repetition count after the bracket and the symmetry suffix s.
    """
    t = text.strip().replace("−", "-").replace(" ", "")
    m = re.fullmatch(r"\[?([^\]]*)\]?(\d*)(s?)", t, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"unreadable sequence: {text!r}")
    body, rep, sym = m.group(1), m.group(2), m.group(3)
    angles = []
    for tok in re.split(r"[/,;]", body):
        if not tok:
            continue
        mult = 1
        mm = re.fullmatch(r"(.+?)(?:_|x)(\d+)", tok)
        if mm:
            tok, mult = mm.group(1), int(mm.group(2))
        if tok.startswith("±") or tok.startswith("+-"):
            a = float(tok.lstrip("±+-"))
            vals = [a, -a]
        elif tok.startswith("∓") or tok.startswith("-+"):
            a = float(tok.lstrip("∓-+"))
            vals = [-a, a]
        else:
            vals = [float(tok)]
        angles += vals * mult
    if not angles:
        raise ValueError("empty sequence")
    angles *= int(rep) if rep else 1
    if sym:
        angles = angles + angles[::-1]
    return angles


def ply_angles(sequence, n_plies: int) -> list[float]:
    """Sequence repeated (truncated) up to n_plies plies."""
    seq = list(sequence)
    if n_plies < 1:
        raise ValueError("number of plies < 1")
    return [float(seq[k % len(seq)]) for k in range(n_plies)]


def composite_frame(axis: str, zero: str) -> np.ndarray:
    """Composite frame (columns X_c, Y_c, Z_c) in global coordinates."""
    if axis not in AXES or zero not in AXES or axis == zero:
        raise ValueError("stacking axis and 0° direction: two different global axes expected")
    Z = np.eye(3)[AXES[axis]]
    X = np.eye(3)[AXES[zero]]
    return np.column_stack([X, np.cross(Z, X), Z])


def ply_axes(theta_deg: float, frame: np.ndarray) -> np.ndarray:
    """Material axes (columns 1, 2, 3) of a ply of angle theta in the composite frame."""
    t = math.radians(theta_deg)
    X, Y, Z = frame.T
    a1 = math.cos(t) * X + math.sin(t) * Y
    return np.column_stack([a1, np.cross(Z, a1), Z])


FRAMES = {"global": "Global: constant composite axes (orthonormal)",
          "local": "Local: follows the ply curvature (orthonormal)",
          "local_skew": "Local non-orthonormal: tangent fibres, axis 3 = stacking axis (more expensive)"}


def _nearest(P, Q):
    """Index of the point of Q nearest to each point of P (k-d tree, brute force without scipy)."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(Q).query(P)[1]
    except ImportError:
        out = np.empty(P.shape[0], np.int64)
        for s0 in range(0, P.shape[0], 512):
            d = ((P[s0:s0 + 512, None, :] - Q[None, :, :]) ** 2).sum(axis=2)
            out[s0:s0 + 512] = d.argmin(axis=1)
        return out


def _surfaces(nodes, blocks, ax):
    """Upper and lower outer faces (outward normal along +- stacking axis): centres, unit normals, nodes."""
    from .loads import exterior_faces, face_normals
    f, _ = exterior_faces(blocks)
    n, _ = face_normals(nodes, f)
    ff = np.where(f[:, 3:] < 0, f[:, [0, 1, 2, 2]], f)
    c = nodes[ff].mean(axis=1)
    top, bot = n[:, ax] > 0.2, n[:, ax] < -0.2
    if not top.any() or not bot.any():
        raise ValueError("composite: lower / upper ply faces not found along the stacking axis")
    return (c[top], n[top], np.unique(ff[top])), (c[bot], n[bot], np.unique(ff[bot]))


def measure_thickness(nodes, blocks, axis: str) -> float:
    """Ply thickness along the stacking axis: median gap between each node of the upper face and the
    nearest node of the lower face in the perpendicular plane (flat or curved ply).
    """
    ax = AXES[axis]
    (_, _, tn), (_, _, bn) = _surfaces(nodes, blocks, ax)
    keep = [i for i in range(3) if i != ax]
    j = _nearest(nodes[tn][:, keep], nodes[bn][:, keep])
    dz = nodes[tn, ax] - nodes[bn[j], ax]
    dz = dz[dz > 0]
    if dz.size == 0:
        raise ValueError("composite: ply thickness cannot be measured")
    return float(np.median(dz))


def local_frames(nodes, blocks, axis: str, zero: str, skew=False):
    """Local composite frame of each element (list per block of arrays (nel, 3, 3)): axis 3 = normal to the
    ply faces (mean of the normals of the nearest upper and lower faces), axis 1 = 0 degree direction projected
    on the tangent plane; skew: axis 3 replaced by the stacking axis.
    """
    ax = AXES[axis]
    (tc, tnrm, _), (bc, bnrm, _) = _surfaces(nodes, blocks, ax)
    F = composite_frame(axis, zero)
    out = []
    for _, conn in blocks:
        c = nodes[conn].mean(axis=1)
        n = tnrm[_nearest(c, tc)] - bnrm[_nearest(c, bc)]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        x = F[:, 0][None, :] - (n @ F[:, 0])[:, None] * n
        bad = np.linalg.norm(x, axis=1) < 1e-6                    # 0 degree direction parallel to the normal: axis 2 used
        x[bad] = (F[:, 1][None, :] - (n @ F[:, 1])[:, None] * n)[bad]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = np.cross(n, x)
        third = np.repeat(F[:, 2][None, :], conn.shape[0], axis=0) if skew else n
        out.append(np.stack([x, y, third], axis=2))               # (nel, 3, 3): columns = local X_c, Y_c, Z_c
    return out


def _rotate_ply(frames, theta_deg):
    """Rotate local frames (nel, 3, 3) by theta_deg around their axis 3 (ply orientation)."""
    t = math.radians(theta_deg)
    X, Y, Z = frames[:, :, 0], frames[:, :, 1], frames[:, :, 2]
    a1 = math.cos(t) * X + math.sin(t) * Y
    a2 = -math.sin(t) * X + math.cos(t) * Y
    return np.stack([a1, a2, Z], axis=2)


def aligned_base(src: dict, theta_deg: float) -> dict:
    """Base part remeshed with a mesh aligned on the fibres of the ply of angle theta (option "aligned")."""
    from . import sketch as sk
    from .sketch import SketchError
    base = dict(src["base"])
    srcs = base.get("sources") or []
    if len(srcs) != 1 or srcs[0].get("source") != "sketch":
        raise ValueError("fibre-aligned plies: the base ply must be a single sketched part")
    s0 = srcs[0]
    feat = s0["feature"]
    if feat.get("type", "extrude") != "extrude":
        raise ValueError("fibre-aligned plies: the base ply must be an extrusion")
    iu, iv, iw = sk.PLANES[sk.feature_plane(feat)]
    frame = composite_frame(src.get("axis", "z"), src.get("zero", "x"))
    R = rotation_of_transforms(base.get("transforms") or [])
    if abs(abs(float((R @ np.eye(3)[iw]) @ frame[:, 2])) - 1.0) > 1e-6:
        raise ValueError("fibre-aligned plies: the extrusion of the base ply must be along the stacking axis")
    t = math.radians(theta_deg)
    a1 = R.T @ (math.cos(t) * frame[:, 0] + math.sin(t) * frame[:, 1])     # fibre in the frame of the sketch
    ang = math.degrees(math.atan2(float(a1[iv]), float(a1[iu])))
    if s0.get("cuts") and any(not c.get("suppressed") for c in s0["cuts"]):
        raise SketchError("fibre-aligned plies: pockets not supported on the base ply")
    s1 = {k: v for k, v in s0.items() if k not in ("partitions",)}
    s1.update({"mesh_type": "fibre", "fibre_angle": ang, "element": "C3D8R"})
    s1.pop("mesh_auto", None)
    if s1.get("sizing") not in ("size", "size3"):          # element size: largest dimension / n_plan
        a = sk.analyze(s0["sketch"]["entities"])
        s1["sizing"], s1["element_size"] = "size", a["lmax"] / int(s0.get("n_plan", 10))
    s1["n_path"] = s0.get("n_path", 1)
    return {**base, "sources": [s1]}


def build(src: dict, base_dir=None):
    """Mesh of a composite source -> (nodes, blocks, axes per block, warnings)."""
    from .case import build_part_mesh, merge_coincident
    if src.get("aligned"):
        if src.get("ply") is None:
            raise ValueError("fibre-aligned plies need separate parts per ply (the ply meshes differ): "
                             "choose 'one part per ply'")
        k = int(src["ply"])
        theta = float(src["angles"][k])
        sub = {**src, "aligned": False, "base": aligned_base(src, theta), "angles": [theta], "ply": 0}
        if not sub.get("thickness"):                     # thickness and pitch of the original base ply
            b0 = dict(src["base"]); b0.setdefault("name", "base")
            n0, bk0, _, _, _ = build_part_mesh(b0, base_dir)
            sub["thickness"] = measure_thickness(n0, bk0, src.get("axis", "z"))
        nodes, blocks, axl, warns = build(sub, base_dir)
        pitch = float(src.get("pitch") or sub["thickness"])
        d = np.zeros(3); d[AXES[src.get("axis", "z")]] = k * pitch
        return nodes + d, blocks, axl, list(warns) + [f"ply {k + 1}: mesh aligned on the fibres ({theta:g}°)"]
    base = dict(src["base"]); base.setdefault("name", "base")
    nodes, blocks, _, warns, _ = build_part_mesh(base, base_dir)
    axis, zero = src.get("axis", "z"), src.get("zero", "x")
    ax = AXES[axis]
    frame = composite_frame(axis, zero)
    t = float(src.get("thickness") or measure_thickness(nodes, blocks, axis))
    pitch = float(src.get("pitch") or t)
    if t <= 0 or pitch <= 0:
        raise ValueError("composite: zero ply thickness")
    if pitch < t * (1 - 1e-6):
        raise ValueError(f"composite: stacking distance {pitch:.4g} m smaller than the ply thickness "
                         f"({t:.4g} m): interpenetrating plies")
    mode = src.get("frame", "global")
    loc = local_frames(nodes, blocks, axis, zero, skew=mode == "local_skew") if mode != "global" else None
    angles = [float(a) for a in src["angles"]]
    plies = range(len(angles)) if src.get("ply") is None else [int(src["ply"])]
    nl, bl, axl, off = [], [], [], 0
    for k in plies:
        d = np.zeros(3); d[ax] = k * pitch
        nl.append(nodes + d)
        Q = ply_axes(angles[k], frame)
        for ib, (et, c) in enumerate(blocks):
            bl.append((et, c + off))
            axl.append(_rotate_ply(loc[ib], angles[k]) if loc is not None else np.repeat(Q[None], c.shape[0], axis=0))
        off += nodes.shape[0]
    allnodes = np.vstack(nl)
    if len(nl) > 1 and pitch <= t * (1 + 1e-6):
        tol = 1e-6 * t
        allnodes, bl, _ = merge_coincident(allnodes, bl, tol)
    return allnodes, bl, axl, warns


def rotation_of_transforms(transforms) -> np.ndarray:
    """Rotation (3, 3) equivalent to a sequence of rigid transformations (assembly)."""
    from .assembly import apply_transforms
    pts = np.vstack([np.zeros(3), np.eye(3)])
    q = apply_transforms(pts, transforms)
    return (q[1:] - q[0]).T


def describe(src: dict) -> str:
    """One-line description of a composite source (laminate or single ply)."""
    a = src["angles"]
    k = src.get("ply")
    seq = "/".join(f"{x:g}" for x in a)
    extra = f", {FRAMES.get(src.get('frame', 'global'), '').split(':')[0].lower()} axes"
    if src.get("pitch"):
        extra += f", pitch {float(src['pitch']) * 1e3:.4g} mm"
    if k is None:
        return f"laminate of {len(a)} plies [{seq}], stacking {src.get('axis', 'z').upper()}, 0° along " \
               f"{src.get('zero', 'x').upper()}{extra}"
    return f"ply {k + 1}/{len(a)} ({a[k]:g}°) of a laminate [{seq}], stacking {src.get('axis', 'z').upper()}"

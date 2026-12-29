"""Reading of Cobra results and export to ParaView (.vtu / .pvd), in pure numpy.

Frames are read on demand (no full loading into memory), which keeps the module usable for models with
several million elements.

Files of a result directory:
    mesh.npz         nodes, element blocks (type, connectivity, part, material, reserve flags)
    results.bin      header + fixed-size frames (time, U, nodal channels, element channels, SDV)
    history.csv      global history (energies, ...) written by the solver
    cohesive.bin     optional: damage of the cohesive interfaces per frame
    remesh.bin       optional: local remeshing events (phase-field)
    weibull.npz      optional: Weibull strengths of the elements (PF-CZM)
    sethist.bin      optional: sets with their own output frequency
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .model import VTK_CELL_TYPES, ELEMENT_TYPES

_ETYPE_NAMES = {1: "C3D8R", 2: "C3D4", 3: "SPH", 4: "C3D8R"}   # 4: fully integrated hexahedron (C3D8)



def _case_file(workdir) -> Path:
    """Case file saved with the results (current name, or the name used by previous versions)."""
    p = Path(workdir) / "case.cobra.json"
    return p if p.exists() or not (Path(workdir) / "case.exfem.json").exists() else Path(workdir) / "case.exfem.json"

def stress_invariants(s: np.ndarray) -> dict:
    """Stress invariants of (E, 6) stresses [11, 22, 33, 12, 23, 31].

    MISES q; PRESS p = -tr/3; TRIAX = sigma_m / q; LODE = Lode parameter (2 s2 - s1 - s3)/(s1 - s3)
    (s1 >= s2 >= s3: -1 tension, 0 shear, +1 compression); LODET = normalised Lode angle 1 - 6 theta/pi with
    cos(3 theta) = 27 J3 / (2 q^3) (+1 tension, 0 shear, -1 compression). NaN where q ~ 0.
    Returns {name: float32 array (E,)}.
    """
    s = np.asarray(s, np.float64)
    sm = s[:, :3].mean(axis=1)
    d = s[:, :3] - sm[:, None]
    j2 = 0.5 * (d ** 2).sum(axis=1) + (s[:, 3:] ** 2).sum(axis=1)
    q = np.sqrt(3.0 * np.maximum(j2, 0.0))
    j3 = (d[:, 0] * d[:, 1] * d[:, 2] + 2.0 * s[:, 3] * s[:, 4] * s[:, 5] - d[:, 0] * s[:, 4] ** 2
          - d[:, 1] * s[:, 5] ** 2 - d[:, 2] * s[:, 3] ** 2)
    ok = q > 1e-9 * np.maximum(np.abs(sm), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        qs = np.where(ok, q, 1.0)
        xi = np.clip(13.5 * j3 / qs ** 3, -1.0, 1.0)
        th = np.arccos(xi) / 3.0
        c1, c2, c3 = np.cos(th), np.cos(th - 2 * np.pi / 3), np.cos(th + 2 * np.pi / 3)
        nan = np.float64(np.nan)
        out = {"MISES": q, "PRESS": -sm, "TRIAX": np.where(ok, sm / qs, nan),
               "LODE": np.where(ok, (2 * c2 - c1 - c3) / (c1 - c3), nan),
               "LODET": np.where(ok, 1.0 - 6.0 * th / np.pi, nan)}
    return {k: v.astype(np.float32) for k, v in out.items()}


class Frame:
    """One frame of results.

    Nodal fields: u, v (N, 3) (a, fcon: accelerations and contact forces, or None).
    Element fields (order of the blocks, then original order): stress (E, 6) [11, 22, 33, 12, 23, 31],
    peeq (E,), temperature (E,), status, damage, eeff, sdv (E, NSDV). Components not written: NaN.
    inv: invariants written directly by the solver (MISES, PRESS, TRIAX, LODE, LODET) when the six components
    are not written; otherwise they are recomputed from stress (cached).
    """

    def __init__(self, time, u, v, stress, peeq, temperature, status=None, damage=None, eeff=None, sdv=None,
                 a=None, fcon=None, inv=None, extra=None):
        """Store the fields of one frame (missing optional fields get neutral defaults)."""
        self.time, self.u, self.v = time, u, v
        self.a, self.fcon = a, fcon               # accelerations, contact forces (N, 3); None: older results
        self.stress, self.peeq, self.temperature = stress, peeq, temperature
        self.status = np.ones(len(peeq), np.float32) if status is None else status   # 1 active, 0 eroded
        self.damage = np.zeros(len(peeq), np.float32) if damage is None else damage
        self.eeff = np.zeros(len(peeq), np.float32) if eeff is None else eeff        # effective strain
        # state variables of the VUMATs (E, NSDV); NaN for the elements without a VUMAT
        self.sdv = np.zeros((len(peeq), 0), np.float32) if sdv is None else sdv
        self.inv = dict(inv or {})
        self.extra = dict(extra or {})            # strain rates EPDOT, EEDOT (when written)
        self.removed = None                       # (remeshing) elements that do not exist at this time: free reserve slots,
                                                  # elements replaced by tetrahedra
        self._invc = None

    def invariant(self, key: str) -> np.ndarray:
        """Invariant key (MISES, PRESS, TRIAX, LODE, LODET): written by the solver, otherwise recomputed from stress.
        """
        if key in self.inv:
            return self.inv[key]
        if self._invc is None:
            self._invc = stress_invariants(self.stress)
        return self._invc[key]

    @property
    def pressure(self) -> np.ndarray:
        """Pressure p = -tr(sigma)/3 (E,)."""
        return self.invariant("PRESS")

    @property
    def mises(self) -> np.ndarray:
        """von Mises equivalent stress (E,)."""
        return self.invariant("MISES")

    @property
    def triaxiality(self) -> np.ndarray:
        """Stress triaxiality sigma_m / q (E,)."""
        return self.invariant("TRIAX")

    @property
    def lode(self) -> np.ndarray:
        """Lode parameter (E,)."""
        return self.invariant("LODE")

    @property
    def lode_angle(self) -> np.ndarray:
        """Normalised Lode angle (E,)."""
        return self.invariant("LODET")


# Frame format (COBRARS7 / COBRASH2): bit -> sub-field name (OUTPUT_FIELDS of model.py)
_NEW_BITS = {"U": 0, "V1": 1, "V2": 2, "V3": 3, "A1": 4, "A2": 5, "A3": 6, "CF1": 7, "CF2": 8, "CF3": 9,
             "S11": 10, "S22": 11, "S33": 12, "S12": 13, "S23": 14, "S31": 15, "MISES": 16, "PRESS": 17,
             "TRIAX": 18, "LODE": 19, "LODET": 20, "PEEQ": 21, "TEMP": 22, "STATUS": 23, "DAMAGE": 24,
             "EEFF": 25, "SDV": 26, "CSDMG": 27, "EPDOT": 28, "EEDOT": 29, "DENS": 30}
_NODAL = ("V1", "V2", "V3", "A1", "A2", "A3", "CF1", "CF2", "CF3")
_ELEM = ("S11", "S22", "S33", "S12", "S23", "S31", "MISES", "PRESS", "TRIAX", "LODE", "LODET",
         "PEEQ", "TEMP", "STATUS", "DAMAGE", "EEFF", "EPDOT", "EEDOT", "DENS")    # order in the file
_SCOMP = _ELEM[:6]
_SINV = _ELEM[6:11]
# older formats (COBRARS1-6 / COBRASH1): one bit per group
_OLD_BITS = {"U": 0, "V": 1, "A": 2, "CFORCE": 3, "S": 4, "PEEQ": 5, "TEMP": 6, "STATUS": 7, "DAMAGE": 8,
             "EEFF": 9, "SDV": 10, "CSDMG": 11}
_OLD_GROUPS = {"V": ("V1", "V2", "V3"), "A": ("A1", "A2", "A3"), "CFORCE": ("CF1", "CF2", "CF3"), "S": _SCOMP}


def _channels(mask: int, new: bool) -> tuple[list, list, set]:
    """(nodal channels, element channels in file order, written sub-fields) of an output mask.

    new: format COBRARS7 / COBRASH2 (one bit per sub-field), otherwise older format (one bit per group).
    """
    if new:
        written = {n for n, b in _NEW_BITS.items() if mask >> b & 1}
        nod = [n for n in _NODAL if n in written]
        ele = [n for n in _ELEM if n in written]
        return nod, ele, written
    groups = {n for n, b in _OLD_BITS.items() if mask >> b & 1}
    nod = [c for g in ("V", "A", "CFORCE") if g in groups for c in _OLD_GROUPS[g]]
    ele = (list(_SCOMP) if "S" in groups else []) + [n for n in ("PEEQ", "TEMP", "STATUS", "DAMAGE", "EEFF")
                                                     if n in groups]
    written = set(nod) | set(ele) | {n for n in ("U", "SDV", "CSDMG") if n in groups}
    return nod, ele, written


def _available(written: set) -> set:
    """Available sub-fields: the written ones, plus the invariants that can be recomputed (six components written)."""
    out = set(written)
    if set(_SCOMP) <= out:
        out |= set(_SINV)
    return out


_RM_NODE = np.dtype([("id", "<i4"), ("nsrc", "<i4"), ("src", "<i4", 8), ("w", "<f8", 8), ("x0", "<f8", 3)])
_RM_ELEM = np.dtype([("block", "<i4"), ("orig", "<i4"), ("nnpe", "<i4"), ("conn", "<i4", 8)])


_RM_PAR = np.dtype([("block", "<i4"), ("orig", "<i4")])
_RM_HDR = np.dtype([("tag", "<i4"), ("t", "<f8"), ("nn", "<i4"), ("ne", "<i4"), ("np", "<i4")])


def _rm_records(data):
    """Raw events of remesh.bin: [(t, nodes, elements, parents, end offset, Weibull strengths or None)].

    Reading stops at the first incomplete record (file still being written by the solver).
    """
    pos, out = 16, []
    while pos + _RM_HDR.itemsize <= len(data):
        h = np.frombuffer(data, _RM_HDR, 1, pos)[0]
        if int(h["tag"]) != 2:
            break
        nn, ne, npr = int(h["nn"]), int(h["ne"]), int(h["np"])
        q = pos + _RM_HDR.itemsize
        end = q + nn * _RM_NODE.itemsize + ne * _RM_ELEM.itemsize + npr * _RM_PAR.itemsize
        if end > len(data):
            break                                        # incomplete record (computation still running)
        nodes = np.frombuffer(data, _RM_NODE, nn, q).copy(); q += nn * _RM_NODE.itemsize
        elems = np.frombuffer(data, _RM_ELEM, ne, q).copy(); q += ne * _RM_ELEM.itemsize
        pars = np.frombuffer(data, _RM_PAR, npr, q).copy()
        fte = None
        if end + _RM_HDR.itemsize <= len(data):            # PF-CZM Weibull: strengths of the created elements
            h3 = np.frombuffer(data, _RM_HDR, 1, end)[0]
            if int(h3["tag"]) == 3:
                n3 = int(h3["nn"]); e3 = end + _RM_HDR.itemsize + 8 * n3
                if e3 > len(data):
                    break
                fte = np.frombuffer(data, "<f8", n3, end + _RM_HDR.itemsize).copy()
                end = e3
        out.append((float(h["t"]), nodes, elems, pars, end, fte))
        pos = end
    return out


def read_remesh(workdir, res=None) -> list:
    """Events of the local remeshing (remesh.bin): [(t, new nodes, created / modified elements, replaced elements)].

    If res (Results) is given: the final connectivities of the elements and the initial positions of the new
    nodes are written into res.blocks / res.nodes (display: inactive elements hidden before their creation, nodes
    created later interpolated from their sources in each frame), together with the creation / replacement times
    of the elements (res.remesh_born, res.remesh_gone) and the Weibull strengths of the created elements.
    """
    path = Path(workdir) / "remesh.bin"
    if not path.exists():
        return []
    data = path.read_bytes()
    if len(data) < 16 or data[:8] != b"COBRARM1":
        return []
    recs = _rm_records(data)
    ev = [r[:4] for r in recs]
    if res is not None and ev:
        res.nodes = np.array(res.nodes, dtype=float, copy=True)
        blocks = [(et, np.array(c, copy=True)) for et, c in res.blocks]
        off = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in blocks])]).astype(np.int64)
        born = np.full(int(off[-1]), -np.inf)
        gone = np.full(int(off[-1]), np.inf)
        reserve = set(getattr(res, "_reserve_blocks", set()))
        for i in reserve:                                # reserve slots: born when they are created
            born[off[i]:off[i + 1]] = np.inf
        for t, nodes, elems, pars in ev:
            res.nodes[nodes["id"] - 1] = nodes["x0"]
            for r in elems:
                b, o, k = int(r["block"]) - 1, int(r["orig"]) - 1, int(r["nnpe"])
                blocks[b][1][o, :k] = r["conn"][:k] - 1
                if b in reserve and born[off[b] + o] == np.inf:
                    born[off[b] + o] = t
            for r in pars:
                gone[off[int(r["block"]) - 1] + int(r["orig"]) - 1] = t
        res.blocks = blocks
        res.remesh_born, res.remesh_gone = born, gone
        ft = getattr(res, "weibull_ft", None)             # Weibull strengths of the created elements
        if ft is not None:
            for (t, nodes, elems, pars), r in zip(ev, recs):
                if r[5] is None:
                    continue
                for k, rr in enumerate(elems[:r[5].size]):
                    ft[off[int(rr["block"]) - 1] + int(rr["orig"]) - 1] = r[5][k]
    return ev


def remesh_end_offset(workdir, t_r: float) -> int | None:
    """Size of remesh.bin restricted to the events t <= t_r (restart of a computation); None without the file."""
    path = Path(workdir) / "remesh.bin"
    if not path.exists():
        return None
    data = path.read_bytes()
    pos = 16
    for t, _, _, _, end, _ in _rm_records(data):
        if t > t_r * (1 + 1e-9) + 1e-30:
            break
        pos = end
    return pos


def _fill_future_nodes(events, fr) -> None:
    """Nodes created after the time of the frame: displacement (velocity, acceleration) interpolated from their
    sources (positions identical to those of the mesh at that time); contact forces set to zero.
    """
    arrs = [a for a in (fr.u, fr.v, fr.a) if a is not None]
    for t, nodes, _, _ in events:
        if t <= fr.time * (1 + 1e-9) + 1e-30:
            continue
        ids = nodes["id"] - 1
        src = np.maximum(nodes["src"] - 1, 0)
        w = nodes["w"]
        for _ in range(3):                                # sources created in the same event
            for a in arrs:
                a[ids] = np.einsum("nk,nkd->nd", w, a[src].astype(np.float64)).astype(a.dtype)
        if fr.fcon is not None:
            fr.fcon[ids] = 0


def _decode(rd, nn, ne, nod, ele, nsdv, has_sdv, t, old=False) -> Frame:
    """Decode one frame (after its time value): U, nodal channels, element channels, SDV.

    rd(k) reads k float32 values; old: older formats (nodal vectors (N, 3) and stresses (E, 6) interleaved).
    """
    nan = np.float32(np.nan)
    u = rd(3 * nn).reshape(nn, 3)
    vec = {"V": None, "A": None, "CF": None}
    vals = {}
    if old:
        for g in ("V", "A", "CF"):
            if g + "1" in nod:
                vec[g] = rd(3 * nn).reshape(nn, 3)
        rest = list(ele)
        if "S11" in ele:
            s6 = rd(6 * ne).reshape(ne, 6)
            for k, n in enumerate(_SCOMP):
                vals[n] = s6[:, k]
            rest = [n for n in ele if n not in _SCOMP]
        for n in rest:
            vals[n] = rd(ne)
    else:
        for n in nod:
            g = n[:-1]
            if vec[g] is None:
                vec[g] = np.full((nn, 3), nan, np.float32)
            vec[g][:, int(n[-1]) - 1] = rd(nn)
        vals = {n: rd(ne) for n in ele}
    sv = rd(ne * nsdv).reshape(ne, nsdv) if has_sdv else np.zeros((ne, 0), np.float32)
    if any(n in vals for n in _SCOMP):
        s = np.full((ne, 6), nan, np.float32)
        for k, n in enumerate(_SCOMP):
            if n in vals:
                s[:, k] = vals[n]
    else:
        s = np.full((ne, 6), nan, np.float32)
    inv = {n: vals[n] for n in _SINV if n in vals}
    get = lambda n, d: vals[n] if n in vals else np.full(ne, d, np.float32)
    v = vec["V"] if vec["V"] is not None else np.full((nn, 3), nan, np.float32)
    return Frame(t, u, v, s, get("PEEQ", nan), get("TEMP", nan), get("STATUS", 1.0), get("DAMAGE", nan),
                 get("EEFF", nan), sv, vec["A"], vec["CF"], inv,
                 {n: vals[n] for n in ("EPDOT", "EEDOT", "DENS") if n in vals})


class Results:
    """Results of a Cobra computation (directory workdir), read on demand.

    Attributes: nodes, blocks [(etype, conn)], block_parts, block_materials, nnode, nelem, nframes, times,
    fields (available sub-fields), history (structured array of history.csv or None), cohesive interfaces,
    remesh_events and Weibull strengths. frame(i) returns a Frame; iteration yields all the frames.
    """
    def __init__(self, workdir):
        """Open the results of the directory workdir: mesh, header, history, cohesive data, Weibull strengths and remeshing events.
        """
        self.workdir = Path(workdir)
        mesh = np.load(self.workdir / "mesh.npz")
        self.nodes = mesh["nodes"]
        nb = int(mesh["nblock"])
        self.blocks = [(str(mesh[f"etype{i}"]), mesh[f"conn{i}"]) for i in range(nb)]
        self.block_parts = [str(mesh[f"part{i}"]) if f"part{i}" in mesh else "" for i in range(nb)]
        self.block_materials = [str(mesh[f"material{i}"]) if f"material{i}" in mesh else "" for i in range(nb)]
        self._path = self.workdir / "results.bin"
        self._read_header()
        self.history = self._read_history()
        self._read_cohesive_header()
        self._reserve_blocks = {i for i in range(nb) if f"reserve{i}" in mesh}
        self.weibull_ft = None                    # PF-CZM: Weibull strengths of the elements (weibull.npz)
        pw = self.workdir / "weibull.npz"
        if pw.exists():
            try:
                z = np.load(pw)
                nel = [c.shape[0] for _, c in self.blocks]
                ft = np.full(int(sum(nel)), np.nan)
                off_ = np.concatenate([[0], np.cumsum(nel)]).astype(np.int64)
                for k in z.files:
                    b = int(k[3:])
                    if b < len(nel) and z[k].size == nel[b]:
                        ft[off_[b]:off_[b + 1]] = z[k]
                self.weibull_ft = ft
                self.fields = set(getattr(self, "fields", set())) | {"FT"}
            except (OSError, ValueError, KeyError):
                self.weibull_ft = None
        self.remesh_events = read_remesh(self.workdir, self)       # local remeshing (phase-field)
        if self._reserve_blocks and not self.remesh_events:       # reserve never used
            off = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in self.blocks])]).astype(np.int64)
            self.remesh_born = np.full(int(off[-1]), -np.inf)
            self.remesh_gone = np.full(int(off[-1]), np.inf)
            for i in self._reserve_blocks:
                self.remesh_born[off[i]:off[i + 1]] = np.inf

    def _read_cohesive_header(self):
        """Cohesive interfaces (cohesive.bin, optional): slave nodes, master triangles and weights of each
        interface; names taken from case.cobra.json ("cohesive" interactions, in order). The file is ignored when it
        does not match the mesh or the case (directory reused by another computation).
        """
        self.cohesive_nodes = None
        self.cohesive = []
        p = self.workdir / "cohesive.bin"
        if not p.exists() or "CSDMG" not in self.fields:
            return
        with open(p, "rb") as f:
            magic = f.read(8).replace(b"EXFEM", b"COBRA")       # results of previous versions
            if magic == b"COBRACZ1":                       # old format: slaves only
                n = int(np.fromfile(f, np.int32, 1)[0])
                sl = np.fromfile(f, np.int32, n).astype(np.int64)
                self.cohesive = [{"slave": sl, "mn": None, "w": None}]
            elif magic == b"COBRACZ2":
                nc = int(np.fromfile(f, np.int32, 1)[0])
                for _ in range(nc):
                    ns = int(np.fromfile(f, np.int32, 1)[0])
                    sl = np.fromfile(f, np.int32, ns).astype(np.int64)
                    mn = np.fromfile(f, np.int32, 3 * ns).astype(np.int64).reshape(ns, 3)
                    w = np.fromfile(f, np.float64, 3 * ns).reshape(ns, 3)
                    self.cohesive.append({"slave": sl, "mn": mn, "w": w})
            else:
                return
            self._czhdr = f.tell()
        # file of another computation (reused directory): node numbers outside the mesh or interfaces missing
        # from the case
        stale = any(c["slave"].size and (c["slave"].max() >= self.nnode or
                                         (c["mn"] is not None and c["mn"].max() >= self.nnode))
                    for c in self.cohesive)
        try:
            import json
            case = json.loads(_case_file(self.workdir).read_text(encoding="utf-8"))
            ncz = sum(1 for it in case.get("interactions", []) if it.get("type") == "cohesive")
            stale = stale or ncz != len(self.cohesive)
        except (OSError, ValueError, KeyError):
            pass
        if stale or not self.cohesive:
            self.cohesive = []
            return
        self.cohesive_nodes = np.concatenate([c["slave"] for c in self.cohesive])
        n = self.cohesive_nodes.size
        self._czsize = 8 + 4 * n
        names = []
        try:
            import json
            case = json.loads(_case_file(self.workdir).read_text(encoding="utf-8"))
            names = [it["name"] for it in case.get("interactions", []) if it.get("type") == "cohesive"]
        except (OSError, ValueError, KeyError):
            pass
        for k, c in enumerate(self.cohesive):
            c["name"] = names[k] if k < len(names) else f"Interface {k + 1}"

    def cohesive_interface_damage(self, i: int) -> list:
        """Damage of the slave nodes of each interface for frame i (list of arrays)."""
        if self.cohesive_nodes is None:
            return []
        if i < 0:
            i += self.nframes
        with open(self.workdir / "cohesive.bin", "rb") as f:
            f.seek(self._czhdr + i * self._czsize + 8)
            d = np.fromfile(f, np.float32, self.cohesive_nodes.size)
        if d.size != self.cohesive_nodes.size:
            return [np.zeros(c["slave"].size, np.float32) for c in self.cohesive]
        out, off = [], 0
        for c in self.cohesive:
            out.append(d[off:off + c["slave"].size]); off += c["slave"].size
        return out

    def cohesive_damage(self, i: int, interface=None) -> np.ndarray | None:
        """CSDMG at the nodes (NaN outside the interfaces): value of the slave nodes, and on the master faces the
        weighted mean of the slaves attached to them (both sides of the interface are coloured). interface: index of
        a single interface, or None for all.
        """
        if self.cohesive_nodes is None:
            return None
        out = np.full(self.nnode, np.nan, np.float32)
        acc = np.zeros(self.nnode); wsum = np.zeros(self.nnode)
        for k, (c, d) in enumerate(zip(self.cohesive, self.cohesive_interface_damage(i))):
            if interface is not None and k != interface:
                continue
            np.fmax.at(out, c["slave"], d)
            if c["mn"] is not None:
                np.add.at(acc, c["mn"].ravel(), (c["w"] * d[:, None]).ravel())
                np.add.at(wsum, c["mn"].ravel(), c["w"].ravel())
        m = wsum > 1e-12
        vals = (acc[m] / wsum[m]).astype(np.float32)
        out[m] = np.where(np.isnan(out[m]), vals, np.fmax(out[m], vals))
        return out

    # --- reading ------------------------------------------------------------
    def _read_header(self) -> None:
        """Read the header of results.bin: version, sizes, blocks, output mask, frame size and times."""
        with open(self._path, "rb") as f:
            magic = f.read(8).replace(b"EXFEM", b"COBRA")       # results of previous versions
            vers = {b"COBRARS%d" % k: k for k in range(1, 8)}
            if magic not in vers:
                raise ValueError("invalid results file")
            k = vers[magic]
            ver, nn, ne, nb = np.fromfile(f, np.int32, 4)
            info = np.fromfile(f, np.int32, 2 * nb).reshape(nb, 2)
            self.nsdv = int(np.fromfile(f, np.int32, 1)[0]) if k >= 4 else 0
            if k >= 6:
                mask = int(np.fromfile(f, np.int32, 1)[0])
            else:                                   # older formats: fixed fields
                names = ["U", "V", "S", "PEEQ", "TEMP"] + (["STATUS"] if k >= 2 else []) \
                    + (["DAMAGE"] if k >= 3 else []) + (["EEFF", "SDV", "CSDMG"] if k >= 4 else ["CSDMG"]) \
                    + (["A", "CFORCE"] if k >= 5 else [])
                mask = sum(1 << _OLD_BITS[n] for n in names)
            self._hdr = f.tell()
        self._nod, self._ele, written = _channels(mask, k >= 7)
        self._old = k < 7
        if not self.nsdv:
            written.discard("SDV")
        self._has_sdv = "SDV" in written
        self.fields = _available(written)            # available sub-fields (written or recomputable)
        self.has_kinematics = bool(set(_NODAL[3:]) & self.fields)
        self.nnode, self.nelem = int(nn), int(ne)
        for (etype, conn), (code, nel) in zip(self.blocks, info):
            ok = (ELEMENT_TYPES[etype][0] == int(code) or (int(code) == 4 and etype == "C3D8R")) if etype in ELEMENT_TYPES \
                else _ETYPE_NAMES.get(int(code)) == etype
            assert ok and conn.shape[0] == nel, "mesh and results inconsistent"
        self._fsize = 4 + 8 + 4 * ((3 + len(self._nod)) * self.nnode
                                   + (len(self._ele) + (self.nsdv if self._has_sdv else 0)) * self.nelem)
        avail = self._path.stat().st_size - self._hdr
        self.nframes = avail // self._fsize
        self.times = np.array([self._read_time(i) for i in range(self.nframes)])

    def _read_time(self, i: int) -> float:
        """Time of frame i."""
        with open(self._path, "rb") as f:
            f.seek(self._hdr + i * self._fsize + 4)
            return float(np.fromfile(f, np.float64, 1)[0])

    def frame(self, i: int) -> Frame:
        """Frame i (negative index from the end); fields not written (deselected for output) are NaN (None for
        A / CFORCE). Adds the cohesive damage, the remeshing state and the Weibull strengths.
        """
        if i < 0:
            i += self.nframes
        with open(self._path, "rb") as f:
            f.seek(self._hdr + i * self._fsize)
            tag = np.fromfile(f, np.int32, 1)[0]
            assert tag == 1
            t = float(np.fromfile(f, np.float64, 1)[0])
            fr = _decode(lambda k: np.fromfile(f, np.float32, k), self.nnode, self.nelem, self._nod, self._ele,
                         self.nsdv, self._has_sdv, t, old=self._old)
        fr.csdmg = self.cohesive_damage(i) if "CSDMG" in self.fields else None
        if self.remesh_events:                     # nodes created after the frame: interpolated from their sources
            _fill_future_nodes(self.remesh_events, fr)
        if getattr(self, "weibull_ft", None) is not None:   # Weibull strengths (static field)
            fr.extra = dict(getattr(fr, "extra", None) or {}); fr.extra["FT"] = self.weibull_ft
        if getattr(self, "remesh_born", None) is not None:   # free slots / replaced elements
            tt = fr.time * (1 + 1e-9) + 1e-30
            fr.removed = (self.remesh_born > tt) | (self.remesh_gone <= tt)
        return fr

    def subset(self, nodes_g, elems_g) -> "SubResults":
        """Reader of the frames restricted to the nodes nodes_g and elements elems_g (global 0-based ids): only these
        entries are read from results.bin (large sets, fast histories)."""
        return SubResults(self, nodes_g, elems_g)

    def __len__(self) -> int:
        """Number of frames."""
        return self.nframes

    def __iter__(self):
        """Iterate over all the frames."""
        for i in range(self.nframes):
            yield self.frame(i)

    def _read_history(self):
        """History (history.csv) as a structured numpy array, tolerant of an incomplete last line; None if absent."""
        p = self.workdir / "history.csv"
        if not p.exists() or p.stat().st_size == 0:
            return None
        try:
            return np.genfromtxt(p, delimiter=",", names=True)
        except ValueError:                           # computation running: last line incomplete
            import io
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            ncol = len(lines[0].split(","))
            good = [lines[0]] + [ln for ln in lines[1:] if len(ln.split(",")) == ncol]
            return np.genfromtxt(io.StringIO("\n".join(good)), delimiter=",", names=True)

    # --- ParaView export ----------------------------------------------------
    def to_vtk(self, outdir=None, basename: str = "cobra", deformed: bool = True) -> Path:
        """Write a .vtu series (one per frame) and a .pvd file to open in ParaView; returns the .pvd path.

        deformed: points moved by the displacement of each frame.
        """
        if sys.byteorder != "little":
            raise RuntimeError("VTU export implemented for little-endian machines only")
        outdir = Path(outdir) if outdir else self.workdir / "vtk"
        outdir.mkdir(parents=True, exist_ok=True)
        conn = np.concatenate([c.ravel() for _, c in self.blocks]).astype(np.int64)
        offsets = np.cumsum(np.concatenate([np.full(c.shape[0], c.shape[1]) for _, c in self.blocks])).astype(np.int64)
        types = np.concatenate([np.full(c.shape[0], VTK_CELL_TYPES[e], np.uint8) for e, c in self.blocks])
        entries = []
        F = self.fields
        for i, fr in enumerate(self):
            name = f"{basename}_{i:04d}.vtu"
            pts = self.nodes + fr.u if deformed else self.nodes
            _write_vtu(outdir / name, pts.astype(np.float32), conn, offsets, types,
                       point_data={k: a for k, a in (("displacement", fr.u), ("velocity", fr.v if {"V1", "V2", "V3"} & F
                                                                              else None),
                                                     ("acceleration", fr.a), ("contact_force", fr.fcon))
                                   if a is not None},
                       cell_data={**({"stress": fr.stress} if set(_SCOMP) & F else {}),
                                  **{k: fr.invariant(n) for k, n in (("mises", "MISES"), ("pressure", "PRESS"),
                                                                     ("triaxiality", "TRIAX"), ("lode", "LODE"),
                                                                     ("lode_angle", "LODET")) if n in F},
                                  **{k: a for k, a, n in (("peeq", fr.peeq, "PEEQ"), ("temperature", fr.temperature, "TEMP"),
                                                          ("status", fr.status, "STATUS"), ("damage", fr.damage, "DAMAGE"),
                                                          ("eeff", fr.eeff, "EEFF")) if n in F},
                                  **{k.lower(): v for k, v in fr.extra.items()},
                                  **{f"SDV{k + 1}": fr.sdv[:, k] for k in range(fr.sdv.shape[1])}})
            entries.append(f'    <DataSet timestep="{fr.time:.9e}" file="{name}"/>')
        pvd = outdir / f"{basename}.pvd"
        pvd.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" version="1.0" byte_order="LittleEndian">\n'
                       "  <Collection>\n" + "\n".join(entries) + "\n  </Collection>\n</VTKFile>\n")
        return pvd


def _write_vtu(path, points, conn, offsets, types, point_data, cell_data) -> None:
    """VTU XML file with raw binary data in 'appended' mode (UInt64 headers)."""
    blobs, xml_arrays, offset = [], {"points": [], "cells": [], "pd": [], "cd": []}, 0

    def add(group, name, arr, ncomp=1):
        """Register one data array (XML description + binary blob) in group."""
        nonlocal offset
        arr = np.ascontiguousarray(arr)
        vtype = {np.dtype(np.float32): "Float32", np.dtype(np.float64): "Float64",
                 np.dtype(np.int64): "Int64", np.dtype(np.uint8): "UInt8"}[arr.dtype]
        comp = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
        xml_arrays[group].append(f'<DataArray type="{vtype}" Name="{name}"{comp} format="appended" offset="{offset}"/>')
        raw = arr.tobytes()
        blobs.append(np.uint64(len(raw)).tobytes() + raw)
        offset += 8 + len(raw)

    add("points", "Points", points, 3)
    add("cells", "connectivity", conn)
    add("cells", "offsets", offsets)
    add("cells", "types", types)
    for k, a in point_data.items():
        a = np.asarray(a, np.float32)
        add("pd", k, a, a.shape[1] if a.ndim == 2 else 1)
    for k, a in cell_data.items():
        a = np.asarray(a, np.float32)
        add("cd", k, a, a.shape[1] if a.ndim == 2 else 1)

    j = "\n        ".join
    head = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{types.size}">
      <Points>
        {j(xml_arrays['points'])}
      </Points>
      <Cells>
        {j(xml_arrays['cells'])}
      </Cells>
      <PointData Vectors="velocity">
        {j(xml_arrays['pd'])}
      </PointData>
      <CellData Tensors="stress">
        {j(xml_arrays['cd'])}
      </CellData>
    </Piece>
  </UnstructuredGrid>
  <AppendedData encoding="raw">
   _"""
    with open(path, "wb") as f:
        f.write(head.encode())
        for b in blobs:
            f.write(b)
        f.write(b"\n  </AppendedData>\n</VTKFile>\n")


# --------------------------------------------------------------------------
# Frames restricted to a subset of the model (large sets)
# --------------------------------------------------------------------------
def _sub_mesh(results, nodes_g, elems_g):
    """(blocks, block_parts) of the sub-mesh made of the elements elems_g (sorted global ids) with their nodes
    renumbered in nodes_g (sorted, containing all their nodes)."""
    off = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in results.blocks])])
    blocks, parts = [], []
    bparts = list(getattr(results, "block_parts", []) or [])
    pos = np.full(int(results.nnode), -1, np.int64)           # global node -> local index (direct lookup)
    pos[nodes_g] = np.arange(nodes_g.size)
    for b, (et, conn) in enumerate(results.blocks):
        lo, hi = np.searchsorted(elems_g, [off[b], off[b + 1]])
        sel = elems_g[lo:hi] - off[b]
        if sel.size:
            blocks.append((et, pos[conn[sel]]))
            parts.append(bparts[b] if b < len(bparts) else "")
    return blocks, parts


def _subset_frame(fr: Frame, ni, ei) -> Frame:
    """Frame fr restricted to the nodes ni and elements ei."""
    take = lambda a, idx: None if a is None else a[idx]
    out = Frame(fr.time, fr.u[ni], take(fr.v, ni), fr.stress[ei], fr.peeq[ei], fr.temperature[ei], fr.status[ei],
                fr.damage[ei], fr.eeff[ei], fr.sdv[ei], take(fr.a, ni), take(fr.fcon, ni),
                {k: v[ei] for k, v in fr.inv.items()},
                {k: (v[ei] if np.ndim(v) and len(v) == len(fr.peeq) else v) for k, v in fr.extra.items()})
    out.removed = take(fr.removed, ei)
    return out


class SubResults:
    """Frames of a Results restricted to a subset of nodes and elements, with the interface of Results used by
    FieldEvaluator and sets.set_history (nodes, blocks, nnode, nelem, nframes, times, frame(i), fields).

    Only the requested entries are read from results.bin (memory map, indexed reads): the histories of sets of
    hundreds of thousands of entities do not decode nor evaluate the whole model at each frame.
    """

    def __init__(self, results, nodes_g, elems_g):
        """Subset of results: nodes nodes_g, elements elems_g (global ids; all the nodes of the elements must be in
        nodes_g)."""
        self.res = results
        self.nodes_g = np.unique(np.asarray(nodes_g, np.int64))
        self.elems_g = np.unique(np.asarray(elems_g, np.int64))
        self.nodes = np.asarray(results.nodes, float)[self.nodes_g]
        self.nnode, self.nelem = self.nodes_g.size, self.elems_g.size
        self.blocks, self.block_parts = _sub_mesh(results, self.nodes_g, self.elems_g)
        self.nframes, self.times = results.nframes, results.times
        self.fields, self.nsdv = results.fields, results.nsdv
        self.has_kinematics = getattr(results, "has_kinematics", False)
        self.cohesive_nodes = None
        # direct indexed reading: current format, no remeshing (otherwise whole frame read, then restricted)
        self._direct = not getattr(results, "_old", True) and not getattr(results, "remesh_events", None)
        self._mm = None

    def _view(self, off, count):
        """float32 view of count values at byte offset off of results.bin (memory map)."""
        if self._mm is None:
            self._mm = np.memmap(self.res._path, np.uint8, mode="r")
        return np.frombuffer(self._mm, np.float32, count, off)

    def frame(self, i: int) -> Frame:
        """Frame i restricted to the subset."""
        r = self.res
        if i < 0:
            i += self.nframes
        if not self._direct:
            return _subset_frame(r.frame(i), self.nodes_g, self.elems_g)
        nn, ne, ni, ei = r.nnode, r.nelem, self.nodes_g, self.elems_g
        base = r._hdr + i * r._fsize
        if self._mm is None:
            self._mm = np.memmap(r._path, np.uint8, mode="r")
        t = float(np.frombuffer(self._mm, np.float64, 1, base + 4)[0])
        o = base + 12
        u = self._view(o, 3 * nn).reshape(nn, 3)[ni]; o += 12 * nn
        nan = np.float32(np.nan)
        vec = {"V": None, "A": None, "CF": None}
        for n in r._nod:
            g = n[:-1]
            if vec[g] is None:
                vec[g] = np.full((ni.size, 3), nan, np.float32)
            vec[g][:, int(n[-1]) - 1] = self._view(o, nn)[ni]; o += 4 * nn
        vals = {}
        for n in r._ele:
            vals[n] = self._view(o, ne)[ei]; o += 4 * ne
        m = ei.size
        sv = (self._view(o, ne * r.nsdv).reshape(ne, r.nsdv)[ei] if r._has_sdv
              else np.zeros((m, 0), np.float32))
        s = np.full((m, 6), nan, np.float32)
        for k, n in enumerate(_SCOMP):
            if n in vals:
                s[:, k] = vals[n]
        inv = {n: vals[n] for n in _SINV if n in vals}
        get = lambda n, d: vals[n] if n in vals else np.full(m, d, np.float32)
        v = vec["V"] if vec["V"] is not None else np.full((ni.size, 3), nan, np.float32)
        extra = {n: vals[n] for n in ("EPDOT", "EEDOT", "DENS") if n in vals}
        if getattr(r, "weibull_ft", None) is not None:
            extra["FT"] = np.asarray(r.weibull_ft)[ei]
        return Frame(t, u, v, s, get("PEEQ", nan), get("TEMP", nan), get("STATUS", 1.0), get("DAMAGE", nan),
                     get("EEFF", nan), sv, vec["A"], vec["CF"], inv, extra)

    def __len__(self):
        """Number of frames."""
        return self.nframes


# --------------------------------------------------------------------------
# Sets with their own output frequency (sethist.bin)
# --------------------------------------------------------------------------
class SetHistory:
    """Fine history of a set (written by the solver every dt).

    Sub-mesh of the set (nodes of the set, neighbouring elements / elements of the set and their nodes) and
    reduced frames, with the same interface as Results (nodes, blocks, nnode, nframes, times, frame(i)) so that
    FieldEvaluator and set_history can be reused. ids: entities of the set (original numbers); local_ids: their
    indices in the sub-mesh.
    """

    def __init__(self, name, kind, ids, dt, nodes_g, elems_g, results, frames, fields, nsdv):
        """Sub-mesh and reduced frames of a set with its own output frequency."""
        self.name, self.kind, self.ids, self.dt = name, kind, np.asarray(ids, np.int64), float(dt)
        self.nodes_g, self.elems_g = np.asarray(nodes_g, np.int64), np.asarray(elems_g, np.int64)
        self.nodes = np.asarray(results.nodes, float)[self.nodes_g]
        self.nnode = self.nodes_g.size
        off = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in results.blocks])])
        self.blocks, self.block_parts = [], []
        for b, (et, conn) in enumerate(results.blocks):
            sel = self.elems_g[(self.elems_g >= off[b]) & (self.elems_g < off[b + 1])] - off[b]
            if sel.size:
                self.blocks.append((et, np.searchsorted(self.nodes_g, conn[sel]).astype(np.int64)))
                self.block_parts.append(results.block_parts[b] if b < len(results.block_parts) else "")
        self.nelem = self.elems_g.size
        self.local_ids = (np.searchsorted(self.nodes_g, self.ids) if kind == "node"
                          else np.searchsorted(self.elems_g, self.ids))
        self._frames = frames
        self.times = np.array([f.time for f in frames])
        self.nframes = len(frames)
        self.fields, self.nsdv = fields, nsdv
        self.has_kinematics = bool({"A", "CFORCE"} & fields)

    def frame(self, i: int) -> Frame:
        """Frame i of the set."""
        return self._frames[i]

    def __len__(self):
        """Number of frames."""
        return self.nframes


def load_set_histories(workdir, results) -> dict:
    """{name: SetHistory} of the sets with their own output in a computation (empty if there are none)."""
    import json
    wd = Path(workdir)
    pb, pd = wd / "sethist.bin", wd / "sethist_def.npz"
    if not pb.exists() or not pd.exists():
        return {}
    d = np.load(pd)
    meta = json.loads(str(d["meta"]))
    size = pb.stat().st_size
    with open(pb, "rb") as f:
        magic = f.read(8)
        if magic not in (b"COBRASH1", b"COBRASH2", b"COBRASH3"):
            return {}
        nhs, mask, nsdv = (int(x) for x in np.fromfile(f, np.int32, 3))
        defs, chans = [], []
        for _ in range(nhs):
            dt = float(np.fromfile(f, np.float64, 1)[0])
            nn, ne = (int(x) for x in np.fromfile(f, np.int32, 2))
            mk = int(np.fromfile(f, np.int32, 1)[0]) if magic == b"COBRASH3" else mask   # fields of the set
            defs.append((dt, np.fromfile(f, np.int32, nn).astype(np.int64), np.fromfile(f, np.int32, ne).astype(np.int64)))
            nod, ele, written = _channels(mk, magic != b"COBRASH1")
            if not nsdv:
                written.discard("SDV")
            chans.append((nod, ele, written, _available(written)))
        frames = [[] for _ in range(nhs)]
        while True:
            tag = np.fromfile(f, np.int32, 1)
            if tag.size == 0:
                break
            if int(tag[0]) == 0:                     # end marker: followed by the records of a restart run when the
                if f.tell() + 12 <= size:            # file was not truncated at the restart time (older versions)
                    continue
                break
            if not 0 < int(tag[0]) <= nhs:
                break
            i = int(tag[0]) - 1
            tt = np.fromfile(f, np.float64, 1)
            if tt.size == 0:
                break
            nn, ne = defs[i][1].size, defs[i][2].size
            nod, ele, written, _ = chans[i]

            def rd(k):
                """Read k float32 values; ValueError when the file is truncated."""
                a = np.fromfile(f, np.float32, k)
                if a.size != k:
                    raise ValueError("truncated")
                return a
            try:
                fr = _decode(rd, nn, ne, nod, ele, nsdv, "SDV" in written, float(tt[0]), old=magic == b"COBRASH1")
            except ValueError:                       # incomplete record (interrupted computation)
                break
            fs = frames[i]
            while fs and fs[-1].time >= fr.time * (1.0 - 1e-9):   # restart run: records it rewrites replaced
                fs.pop()
            fs.append(fr)
    out = {}
    for i, mt in enumerate(meta[:nhs]):
        dt, ng, eg = defs[i]
        out[mt["name"]] = SetHistory(mt["name"], mt["kind"], d[f"ids{i}"], dt, ng, eg, results, frames[i],
                                     chans[i][3], nsdv if "SDV" in chans[i][2] else 0)
    return out

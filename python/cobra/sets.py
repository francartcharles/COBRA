"""Sets of nodes and elements, and time histories of quantities on these sets.

Definition in the case:
    "sets": [{"name": "Face", "kind": "node", "selection": {...node selection...}},
             {"name": "Zone", "kind": "element", "selection": {...}, "rule": "all" | "any",
              "output_dt": 1e-7, "outputs": ["MISES", "PEEQ"]}]
("output_dt" > 0: own history output written by the solver in sethist.bin; "outputs": its fields, absent = those
of the job.)
An element set contains the elements of which ALL (rule = "all") or AT LEAST ONE (rule = "any") of the
nodes belong to the node selection (mouse, part, plane, box, cylinder, NSET...).

The numbers (0-based) are frozen when the job is launched, in <folder>/sets.npz, so that the results remain
usable even if the case is modified afterwards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REDUCTIONS = {"all": "All entities", "mean": "Mean", "min": "Minimum", "max": "Maximum",
              "sum": "Sum"}


def element_offsets(blocks) -> np.ndarray:
    """Offsets of the blocks in the global element numbering: [0, n1, n1 + n2, ...] (length nblock + 1)."""
    return np.concatenate([[0], np.cumsum([c.shape[0] for _, c in blocks])])


def elements_of_nodes(blocks, node_ids, nnode: int, rule: str = "all") -> np.ndarray:
    """Elements (global indices, block order) of which all / at least one node are in node_ids."""
    mask = np.zeros(nnode, bool)
    mask[np.asarray(node_ids, dtype=np.int64)] = True
    out, off = [], 0
    for _, conn in blocks:
        inside = mask[conn]
        sel = inside.all(axis=1) if rule == "all" else inside.any(axis=1)
        out.append(np.nonzero(sel)[0] + off)
        off += conn.shape[0]
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def evaluate_set(mesh, s: dict, select_nodes) -> np.ndarray:
    """Ids of the set s on the mesh: unique node ids for a node set, global element ids for an element set
    (select_nodes(mesh, selection) evaluates the node selection).
    """
    if s["selection"].get("type") == "elements" and s.get("kind", "node") == "element":
        from .case import selected_elements          # elements picked with the mouse: taken as they are
        return selected_elements(mesh, s["selection"])
    nodes = select_nodes(mesh, s["selection"])
    if s.get("kind", "node") == "node":
        return np.unique(nodes)
    return elements_of_nodes(mesh.blocks, nodes, mesh.nnode, s.get("rule", "all"))


def save_sets(path, sets: dict) -> None:
    """sets: {name: (kind, ids)} -> npz file (ids) + json metadata (names, kinds)."""
    arrays = {f"ids{i}": np.asarray(ids, dtype=np.int64) for i, (_, (_, ids)) in enumerate(sets.items())}
    meta = [{"name": n, "kind": k} for n, (k, _) in sets.items()]
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_sets(path) -> dict:
    """Sets saved by save_sets: {name: (kind, ids)} (empty dictionary if the file does not exist)."""
    p = Path(path)
    if not p.exists():
        return {}
    d = np.load(p)
    meta = json.loads(str(d["meta"]))
    return {m["name"]: (m["kind"], d[f"ids{i}"]) for i, m in enumerate(meta)}


# --------------------------------------------------------------------------
# Time histories
# --------------------------------------------------------------------------
class NodeElementMap:
    """Node <-> element averages (to read an element field on a node set, and conversely)."""

    def __init__(self, blocks, nnode):
        """blocks: [(etype, conn)] of the mesh; nnode: number of nodes."""
        self.blocks = blocks
        self.nnode = nnode
        self._rows = self._cols = None

    def _build(self):
        """Build the (node, element) incidence lists of all blocks."""
        rows, cols, off = [], [], 0
        for _, conn in self.blocks:
            ne, nn = conn.shape
            rows.append(conn.ravel())
            cols.append(np.repeat(np.arange(ne) + off, nn))
            off += ne
        self._rows, self._cols = np.concatenate(rows), np.concatenate(cols)

    def cell_to_nodes(self, data, nodes, active=None):
        """Average, at the requested nodes, of the values of the neighbouring active elements."""
        if self._rows is None:
            self._build()
        sel = np.zeros(self.nnode, bool); sel[nodes] = True
        m = sel[self._rows] & np.isfinite(data[self._cols])
        if active is not None:
            m &= active[self._cols] > 0.5
        s = np.zeros(self.nnode); c = np.zeros(self.nnode)
        np.add.at(s, self._rows[m], data[self._cols[m]])
        np.add.at(c, self._rows[m], 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (s / c)[nodes]

    def nodes_to_cells(self, data, elems):
        """Average of the nodal values data over the nodes of each requested element (global ids elems)."""
        off = element_offsets(self.blocks)
        out = np.empty(len(elems))
        for b, (_, conn) in enumerate(self.blocks):
            m = (elems >= off[b]) & (elems < off[b + 1])
            if m.any():
                out[m] = data[conn[elems[m] - off[b]]].mean(axis=1)
        return out


#: fields that need the whole model (contact surfaces, cohesive interfaces): no restricted reading
GLOBAL_FIELDS = ("CPRESS", "COPEN", "CSLIP", "CSDMG")


def set_support(blocks, nnode: int, kind: str, ids):
    """(nodes, elements) needed to evaluate the fields on the entities ids (global 0-based ids, sorted): node set =
    its nodes, the elements around them and their nodes; element set = its elements and their nodes."""
    ids = np.unique(np.asarray(ids, np.int64))
    if kind == "node":
        elems = elements_of_nodes(blocks, ids, nnode, "any")
    else:
        elems = ids
    off = element_offsets(blocks)
    en = [conn[elems[(elems >= off[b]) & (elems < off[b + 1])] - off[b]].ravel()
          for b, (_, conn) in enumerate(blocks)]
    nodes = np.unique(np.concatenate([ids if kind == "node" else np.zeros(0, np.int64)] + en))
    return nodes, np.sort(elems)


def _incidence(blocks, nnode: int, kind: str, ids):
    """Sparse averaging operator of a set (built once): node set -> (n_ids x n_elements) incidence of the elements
    around each node; element set -> (n_ids x n_nodes) matrix of the node averages of each element."""
    from scipy import sparse
    ids = np.asarray(ids, np.int64)
    off = element_offsets(blocks)
    if kind == "node":
        pos = np.full(nnode, -1, np.int64)
        pos[ids] = np.arange(ids.size)
        rows, cols = [], []
        for b, (_, conn) in enumerate(blocks):
            r = pos[conn]                                  # (ne, nnpe) row of each node of the set, -1 otherwise
            e, a = np.nonzero(r >= 0)
            rows.append(r[e, a]); cols.append(e + off[b])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        return sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(ids.size, int(off[-1])))
    rows, cols, vals = [], [], []
    for b, (_, conn) in enumerate(blocks):
        m = (ids >= off[b]) & (ids < off[b + 1])
        if m.any():
            k = np.nonzero(m)[0]
            c = conn[ids[m] - off[b]]
            rows.append(np.repeat(k, c.shape[1])); cols.append(c.ravel())
            vals.append(np.full(c.size, 1.0 / c.shape[1]))
    if not rows:
        return sparse.csr_matrix((ids.size, nnode))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ids.size, nnode))


def _reduce_row(v, how):
    """Reduction of the values of one frame over the entities (NaN ignored)."""
    import warnings
    if how == "all":
        return v
    f = {"mean": np.nanmean, "min": np.nanmin, "max": np.nanmax, "sum": np.nansum}[how]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([f(v)]) if v.size else np.array([np.nan])


def set_history(results, evaluator, kind: str, ids, keys, field_info, progress=None, how: str = "all"):
    """Values of the fields keys on the entities ids for all the frames.

    Returns (times (T,), {key: (T, n)}), or (T, 1) per key when how is a reduction ("mean", "min", "max", "sum":
    computed frame by frame, the (T, n) table of large sets is never stored). kind: "node" or "element";
    field_info(key) -> (..., location); progress(i, n) is called after each frame.

    Large sets: the frames of a Results are read only on the set and the entities needed by the derived fields
    (Results.subset: indexed reading of results.bin), the fields are evaluated on this sub-mesh only, and the
    element -> node / node -> element averages use a sparse operator built once.
    """
    from . import progress as _prog
    from .fields import FieldEvaluator
    ids = np.asarray(ids, dtype=np.int64)
    keys = list(keys)
    src, ev, loc_ids = results, evaluator, ids
    if hasattr(results, "subset") and not set(keys) & set(GLOBAL_FIELDS):
        nodes_g, elems_g = set_support(results.blocks, results.nnode, kind, ids)
        src = results.subset(nodes_g, elems_g)
        ev = FieldEvaluator(src.nodes, src.blocks)
        loc_ids = np.searchsorted(nodes_g if kind == "node" else elems_g, ids)
    A = _incidence(src.blocks, src.nnode, kind, loc_ids)
    ncol = ids.size if how == "all" else 1
    dtype = np.float32 if how == "all" else np.float64       # (T, n) tables of large sets: half the memory
    out = {k: np.empty((src.nframes, ncol), dtype) for k in keys}
    loc = {k: field_info(k)[1] for k in keys}
    for i in range(src.nframes):
        fr = src.frame(i)
        st = np.asarray(fr.status) > 0.5
        for k in keys:
            data = np.asarray(ev.evaluate(k, fr), dtype=float)
            if kind == "node":
                if loc[k] == "point":
                    v = data[loc_ids]
                else:                                         # mean of the active neighbouring elements
                    w = (st & np.isfinite(data)).astype(float)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = (A @ np.where(w > 0, data, 0.0)) / (A @ w)
            else:
                if loc[k] == "cell":
                    v = np.where(st[loc_ids], data[loc_ids], np.nan)
                else:                                         # mean of the nodes of each element
                    v = A @ data
            out[k][i] = _reduce_row(v, how)
        if progress is not None:
            progress(i + 1, src.nframes)
        _prog.report((i + 1) / max(src.nframes, 1), "set history")
    return np.asarray(src.times, dtype=float), out


def reduce_history(values: np.ndarray, how: str) -> np.ndarray:
    """(T, n) -> (T, n) ("all") or (T, 1) (mean, min, max, sum over the entities, NaN ignored)."""
    if how == "all":
        return values
    f = {"mean": np.nanmean, "min": np.nanmin, "max": np.nanmax, "sum": np.nansum}[how]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return f(values, axis=1)[:, None]


def export_history(path, times, data: dict, kind: str, ids, how: str = "all", units: dict | None = None) -> int:
    """Write a time / columns table as .csv (separator ";", the decimal comma is not used) or .txt (tabs).
    Returns the number of data columns.
    """
    path = Path(path)
    sep = ";" if path.suffix.lower() == ".csv" else "\t"
    label = "N" if kind == "node" else "E"
    cols, header = [np.asarray(times)], ["time (s)"]
    for k, v in data.items():
        r = reduce_history(v, how)
        u = f" ({units[k]})" if units and units.get(k) else ""
        if how == "all":
            for j, e in enumerate(ids):
                header.append(f"{k} {label}{int(e) + 1}{u}")
                cols.append(r[:, j])
        else:
            header.append(f"{k} {REDUCTIONS[how].lower()}{u}")
            cols.append(r[:, 0])
    table = np.column_stack(cols)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(sep.join(header) + "\n")
        for row in table:
            f.write(sep.join("" if not np.isfinite(x) else f"{x:.9g}" for x in row) + "\n")
    return len(header) - 1


# --------------------------------------------------------------------------
# Sets created from the results (criterion on a field)
# --------------------------------------------------------------------------
CRITERIA = {">=": "≥ value", "<=": "≤ value", "between": "between value 1 and value 2",
            "outside": "outside [value 1, value 2]"}
FRAME_MODES = {"current": "at the displayed frame", "any": "at least at one frame", "all": "at every frame"}


def select_from_results(results, evaluator, key: str, kind: str, frames, op: str, v1: float, v2: float = 0.0,
                        field_info=None, parts=None, progress=None) -> np.ndarray:
    """Entities (nodes or elements, 0-based ids) whose field key meets the criterion op on the given frames:
    frames = (list of frame indices, mode "any" / "all"). Element field on a node set: mean of the active
    neighbouring elements; nodal field on elements: mean of their nodes. Eroded elements (and undefined values)
    are never selected. parts: restriction to the named parts (None: all).
    """
    idx, mode = frames
    if op not in CRITERIA:
        raise ValueError(f"unknown criterion {op}")
    lo, hi = (min(v1, v2), max(v1, v2)) if op in ("between", "outside") else (v1, v1)
    n_ent = results.nnode if kind == "node" else sum(c.shape[0] for _, c in results.blocks)
    allowed = np.ones(n_ent, bool)
    if parts is not None:
        bparts = list(getattr(results, "block_parts", [""] * len(results.blocks)))
        emask = np.concatenate([np.full(c.shape[0], bp in parts) for (_, c), bp in zip(results.blocks, bparts)])
        if kind == "node":
            allowed[:] = False
            for (_, c), bp in zip(results.blocks, bparts):
                if bp in parts:
                    allowed[c.ravel()] = True
        else:
            allowed = emask
    nem = NodeElementMap(results.blocks, results.nnode)
    acc = None
    loc = field_info(key)[1]
    for j, i in enumerate(idx):
        fr = results.frame(int(i))
        data = np.asarray(evaluator.evaluate(key, fr), dtype=float)
        st = np.asarray(fr.status) > 0.5
        if kind == "node":
            val = data if loc == "point" else nem.cell_to_nodes(np.where(st, data, np.nan), np.arange(results.nnode), fr.status)
        else:
            val = data if loc == "cell" else nem.nodes_to_cells(data, np.arange(n_ent))
            val = np.where(st, val, np.nan)
        with np.errstate(invalid="ignore"):
            ok = {">=": val >= lo, "<=": val <= lo, "between": (val >= lo) & (val <= hi),
                  "outside": (val < lo) | (val > hi)}[op] & np.isfinite(val)
        acc = ok if acc is None else (acc | ok if mode == "any" else acc & ok)
        if progress is not None:
            progress(j + 1, len(idx))
    if acc is None:
        return np.zeros(0, np.int64)
    return np.nonzero(acc & allowed)[0].astype(np.int64)

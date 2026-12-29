"""X/Y curves of the results: any quantity plotted against any other (force / displacement, stress / strain, ...)
and not only against time.

A source is a time series described by a dict:

    {"kind": "time"}                                          time (s)
    {"kind": "energy", "key": "internal"}                     energy balance (history of the computation)
    {"kind": "set", "set": name, "field": key, "how": "mean", "sampling": "frames" | "set"}
                                                              field on a set reduced by mean / min / max / sum
    {"kind": "entity", "type": "node" | "element", "id": 12, "field": key}
                                                              field on one node / element (1-based number)

plus an optional "scale" factor (e.g. -1, 1e3 for mm). A curve is an X source and a Y source: the curve uses the
time points of Y; when X has other time points (set output vs field frames, energy history), X is interpolated
linearly at the times of Y (points outside the time range of X dropped).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .fields import FieldEvaluator, available_fields, field_info
from .sets import REDUCTIONS, set_history

ENERGY_KEYS = {"kinetic": "kinetic energy", "internal": "internal energy", "hourglass": "hourglass energy",
               "bulk_viscosity": "bulk viscosity energy", "contact": "contact energy",
               "external_work": "external work", "cohesive": "cohesive interface energy",
               "total": "total energy (− external work)"}
SOURCE_KINDS = {"time": "Time", "set": "Field on a set (reduced)", "entity": "Field on a node / an element",
                "energy": "Energy balance"}
XY_REDUCTIONS = {k: v for k, v in REDUCTIONS.items() if k != "all"}


class XYSources:
    """Evaluation of the sources of X/Y curves on loaded results (values cached per source).

    results: Results; res_sets: {name: (kind, ids)}; set_hist: {name: own set output} (optional); evaluator:
    FieldEvaluator of the results (optional); run(title, func): runs a long computation (progress) - default
    func().
    """

    def __init__(self, results, res_sets=None, set_hist=None, evaluator=None, run=None):
        """Sources on the results (sets and own set outputs as loaded by the results window)."""
        self.results = results
        self.res_sets = res_sets or {}
        self.set_hist = set_hist or {}
        self.ev = evaluator or FieldEvaluator(results.nodes, results.blocks)
        self.run = run or (lambda _title, func: func())
        self._cache = {}
        self._evals = {}

    # --- description ------------------------------------------------------
    @staticmethod
    def label(src: dict) -> str:
        """Axis label of a source (quantity, where, unit; scale factor shown)."""
        k = src.get("kind", "time")
        sc = float(src.get("scale", 1.0))
        tail = "" if sc == 1.0 else f" × {sc:g}"
        if k == "time":
            return f"time (s){tail}"
        if k == "energy":
            return f"{ENERGY_KEYS.get(src['key'], src['key'])} (J){tail}"
        lab, _, unit = field_info(src["field"])[:3]
        if k == "set":
            how = XY_REDUCTIONS.get(src.get("how", "mean"), src.get("how", "mean")).lower()
            return f"{src['field']} {how} on '{src['set']}' ({unit}){tail}"
        typ = "node" if src.get("type", "node") == "node" else "element"
        return f"{src['field']} at {typ} {int(src['id'])} ({unit}){tail}"

    def fields(self, src: dict | None = None) -> list[str]:
        """Field keys available for a set / entity source (own set output: fields written for the set)."""
        r = self.results
        if src and src.get("kind") == "set" and src.get("sampling") == "set":
            h = self.set_hist.get(src.get("set"))
            if h is not None:
                return available_fields(h.nsdv, False, h.has_kinematics, h.fields)
        return available_fields(getattr(r, "nsdv", 0), getattr(r, "cohesive_nodes", None) is not None,
                                getattr(r, "has_kinematics", False), getattr(r, "fields", None))

    def energy_keys(self) -> list[str]:
        """Energy quantities of the history of the computation."""
        h = getattr(self.results, "history", None)
        names = getattr(getattr(h, "dtype", None), "names", None) or ()
        return [k for k in ENERGY_KEYS if k in names]

    # --- evaluation -------------------------------------------------------
    def series(self, src: dict) -> tuple[np.ndarray, np.ndarray]:
        """(times (s), values) of a source, scale factor applied (ValueError if not available)."""
        t, v = self._raw(src)
        return t, v * float(src.get("scale", 1.0))

    def _raw(self, src: dict):
        """Unscaled (times, values) of a source (cached)."""
        k = src.get("kind", "time")
        key = tuple(sorted((a, str(b)) for a, b in src.items() if a != "scale"))
        if key in self._cache:
            return self._cache[key]
        r = self.results
        if k == "time":
            t = np.asarray(r.times, float)
            out = (t, t.copy())
        elif k == "energy":
            h = getattr(r, "history", None)
            if h is None or src["key"] not in (h.dtype.names or ()):
                raise ValueError(f"energy '{src['key']}' not available in the history of the computation")
            out = (np.asarray(h["time"], float), np.asarray(h[src["key"]], float))
        elif k == "set":
            out = self._set(src)
        elif k == "entity":
            typ = src.get("type", "node")
            i = int(src["id"]) - 1
            n = r.nnode if typ == "node" else r.nelem
            if not 0 <= i < n:
                raise ValueError(f"{typ} {i + 1} does not exist (1 to {n})")
            self._check_field(src["field"], self.fields())
            t, d = self.run(f"{src['field']} at {typ} {i + 1}",
                            lambda: set_history(r, self.ev, typ, np.array([i]), [src["field"]], field_info))
            out = (np.asarray(t, float), np.asarray(d[src["field"]], float)[:, 0])
        else:
            raise ValueError(f"unknown source kind '{k}'")
        self._cache[key] = out
        return out

    @staticmethod
    def _check_field(f, avail):
        """ValueError when the field is not in the results."""
        if f not in avail:
            raise ValueError(f"field '{f}' not available in these results")

    def _set(self, src):
        """Reduced field on a set (field frames or own set output)."""
        name = src["set"]
        if name not in self.res_sets:
            raise ValueError(f"unknown set '{name}'")
        kind, ids = self.res_sets[name]
        how = src.get("how", "mean")
        if how not in XY_REDUCTIONS:
            raise ValueError(f"reduction '{how}' unknown (mean, min, max, sum)")
        h = self.set_hist.get(name) if src.get("sampling", "frames") == "set" else None
        if src.get("sampling", "frames") == "set" and h is None:
            raise ValueError(f"set '{name}' has no own output: choose the field frames")
        if h is not None:
            res, local, kind = h, h.local_ids, h.kind
            ev = self._evals.setdefault(name, FieldEvaluator(h.nodes, h.blocks))
        else:
            res, local, ev = self.results, ids, self.ev
        self._check_field(src["field"], self.fields(src))
        t, d = self.run(f"History of set '{name}'",
                        lambda: set_history(res, ev, kind, local, [src["field"]], field_info, how=how))
        return np.asarray(t, float), np.asarray(d[src["field"]], float)[:, 0]

    def curve(self, xsrc: dict, ysrc: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t, x, y) of the curve: time points of Y, X interpolated there when its time points differ (points outside
        its range and non-finite values dropped)."""
        ty, y = self.series(ysrc)
        if xsrc.get("kind", "time") == "time":
            x = ty * float(xsrc.get("scale", 1.0))
        else:
            tx, xv = self.series(xsrc)
            if tx.shape == ty.shape and np.allclose(tx, ty, rtol=0, atol=1e-15 + 1e-9 * abs(ty).max()):
                x = xv
            else:
                ok = np.isfinite(xv)
                tx, xv = tx[ok], xv[ok]
                if tx.size == 0:
                    raise ValueError("X has no finite value")
                o = np.argsort(tx, kind="stable")
                x = np.interp(ty, tx[o], xv[o], left=np.nan, right=np.nan)
        keep = np.isfinite(x) & np.isfinite(y)
        return ty[keep], x[keep], y[keep]


def default_name(xsrc: dict, ysrc: dict) -> str:
    """Name of a curve built from its sources."""
    return f"{XYSources.label(ysrc)} vs {XYSources.label(xsrc)}"


def export_xy(path, curves) -> int:
    """Write X/Y curves as .csv (separator ";") or .txt (tabs): for each curve the columns time, X, Y (curves of
    different lengths padded with empty cells). curves: [(name, t, x, y, xlabel, ylabel)]. Returns the number of
    rows."""
    path = Path(path)
    sep = ";" if path.suffix.lower() == ".csv" else "\t"
    header, cols = [], []
    for name, t, x, y, xl, yl in curves:
        header += [f"{name}: time (s)", f"{name}: {xl}", f"{name}: {yl}"]
        cols += [np.asarray(t, float), np.asarray(x, float), np.asarray(y, float)]
    n = max((c.size for c in cols), default=0)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(sep.join(h.replace(sep, ",") for h in header) + "\n")
        for i in range(n):
            f.write(sep.join(f"{c[i]:.9g}" if i < c.size else "" for c in cols) + "\n")
    return n

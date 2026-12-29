"""Cobra graphical interface: parts, mesh, assembly, materials, boundary conditions, loads, interactions, run
and visualisation of the results.

Start:  python -m cobra.gui  (or  cobra-gui,  or  lancer_interface.py)
Dependencies: pip install pyside6 pyvista pyvistaqt

MainWindow holds the case (dict, see case.py), builds one tab per step of the model on the left and the 3D
view (PyVista) on the right; the meshing, the analyses and the solver run in background threads or processes
so that the window stays responsive.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np

from . import theme as th                   # sets QT_API=pyside6 before pyvistaqt
from PySide6 import QtCore, QtGui, QtWidgets

import pyvista as pv
from pyvistaqt import QtInteractor

from .. import materials as matlib
from .. import assembly as asm
from ..case import (INTERACTION_DEFAULTS, general_pairs, interaction_parts, properties_from_import, property_kind,
                    property_users, apply_properties, find_property, assign_material,
                    copy_interaction_params)
from ..case import is_enabled, active_case, is_meshed
from ..case import (empty_case, build_mesh, build_model, select_nodes, describe_selection, check_case,
                    BC_KINDS, check_overlaps, part_blocks,
                    make_control, parts_from_files, interactions_from_inp, conditions_from_inp, merge_imported,
                    materials_from_inp,
                    MESH_GENERATORS)
from ..case import save_case as save_case_file, load_case as load_case_file
from ..fields import FIELDS, FieldEvaluator, field_info, available_fields
from .. import loads as ldlib
from ..model import VTK_CELL_TYPES, HOURGLASS_TYPES
from .plotwin import CurvePlots, legend_html_color
from ..results import Results
from . import picking
from . import helpdoc
from ..cad import CAD_EXTENSIONS, gmsh_available
from .widgets import (FloatEdit, CheckListButton, BCDialog, VelocityDialog, TemperatureDialog, InteractionDialog,
                      PartDialog, ImportDialog, MaterialEditor, MaterialLibraryDialog, LoadDialog, AmplitudeDialog, SetDialog,
                      LOAD_TYPES, LOAD_LABELS, default_load,
                      SelectionContext, hline, no_edit_table, table_item, set_model_dim, ask_model_type,
                      ask_start)
from ..case import model_type, MODEL_TYPES, default_element

def _keep_enabled(old: dict, new: dict) -> dict:
    """Item modified by a dialog: keep the disabled state of the old one."""
    if not is_enabled(old):
        new["enabled"] = False
    return new


def _parts_key(parts) -> str:
    """Signature of the parts to know whether the mesh must be rebuilt (the enabled / disabled state is not part of it).
    """
    return json.dumps([{k: v for k, v in p.items() if k != "enabled"} for p in parts], sort_keys=True)


ENABLE_TABLES = [("parts_table", "parts"), ("int_table", "interactions"), ("bc_table", "bcs"),
                 ("iv_table", "initial_velocities"), ("temp_table", "initial_temperatures"),
                 ("load_table", "loads"), ("set_table", "sets")]

BC_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324"]
PART_COLORS = ["#b8c7d9", "#e3c08d", "#a8d5a2", "#d9a5b3", "#c7b8e0", "#9fd3d6", "#e8e09a", "#c9c9c9"]
#: beyond this, outlines of the parts computed in one pass over the whole surface (models with thousands of
#: fragments)
OUTLINE_PER_PART_MAX = 60
#: beyond this, the batch meshing switches on the "performance" mode (outer faces only)
BATCH_PERF_PARTS = 200
SEL_COLOR = "#ff2020"


def _n_eroded(frame) -> int:
    """Eroded elements of a frame (excluding the reserve of the local remeshing and the elements replaced by tetrahedra).
    """
    dead = np.asarray(frame.status) < 0.5
    rem = getattr(frame, "removed", None)
    if rem is not None:
        dead &= ~rem
    return int(dead.sum())


class _LayoutWatcher(QtCore.QObject):
    """Event filter: calls fn when the layout of a widget changes (size of the content)."""

    def __init__(self, fn):
        """Filter calling fn."""
        super().__init__()
        self._fn = fn

    def eventFilter(self, obj, ev):  # noqa: N802
        """Call fn on layout requests and show events."""
        if ev.type() in (QtCore.QEvent.Type.LayoutRequest, QtCore.QEvent.Type.Show):
            self._fn()
        return False


def _table_begin(t, n):
    """Filling of a large table: updates suspended, rows created at once."""
    t.setUpdatesEnabled(False)
    t.setRowCount(0)
    t.setRowCount(n)


def _table_end(t):
    """End of the filling: column widths measured on the first rows only (thousands of parts)."""
    try:
        t.horizontalHeader().setResizeContentsPrecision(200)
    except AttributeError:
        pass
    t.resizeColumnsToContents()
    t.setUpdatesEnabled(True)


def make_grid(nodes, blocks) -> pv.UnstructuredGrid:
    """PyVista unstructured grid of the blocks [(etype, conn)] (SPH as vertices, SURF as triangles)."""
    # VTK cell array [n, i1..in, n, ...] filled in a single allocation (large meshes)
    tot = sum(c.shape[0] * (c.shape[1] + 1) for _, c in blocks)
    cells = np.empty(tot, dtype=np.int64)
    types = np.empty(sum(c.shape[0] for _, c in blocks), dtype=np.uint8)
    o = oc = 0
    for etype, conn in blocks:
        ne, n = conn.shape
        v = cells[o:o + ne * (n + 1)].reshape(ne, n + 1)
        v[:, 0] = n
        v[:, 1:] = conn
        types[oc:oc + ne] = VTK_CELL_TYPES.get(etype, 9 if etype == "S4" else 5)   # SURF, S3: triangles
        o += ne * (n + 1); oc += ne
    return pv.UnstructuredGrid(cells, types, np.asarray(nodes, dtype=float).copy())


def _event_pos(ev):
    """Position of a mouse event as a QPoint (Qt 5 / 6)."""
    return ev.position().toPoint() if hasattr(ev, "position") else ev.pos()


def _source_label(s):
    """Short label of a mesh source (generator, sketch, file...)."""
    kind = s.get("source")
    if kind == "generator":
        return s["generator"]
    if kind == "sketch":
        return "sketch " + ("extruded" if s["feature"].get("type") == "extrude" else "revolved")
    if kind == "composite":
        n = len(s["angles"])
        return f"laminate {n} plies" if s.get("ply") is None else f"ply {s['ply'] + 1}/{n} ({s['angles'][s['ply']]:g}°)"
    return Path(s["path"]).name + (f"[{s['instance']}]" if s.get("instance") else "")



#: most frequent Windows process exit codes (NTSTATUS)
_NTSTATUS = {0xC0000005: "access violation (out-of-bounds memory access)",
             0xC00000FD: "stack overflow",
             0xC0000374: "heap corruption (out-of-bounds write detected by Windows)",
             0xC0000409: "stack buffer overrun / fail-fast (memory corruption)",
             0xC0000017: "not enough memory",
             0xC000013A: "interrupted (Ctrl+C / console closed)",
             0xC0000094: "integer division by zero",
             0xC000008E: "floating-point division by zero",
             0xC0000090: "invalid floating-point operation"}


def parse_time_us(txt: str) -> float:
    """Entered time -> microseconds: plain number = us; suffixes s, ms, us, ns."""
    t = txt.strip().replace(",", ".").replace(" ", "")
    if not t:
        raise ValueError("enter a time")
    fac = 1.0
    for suf, f in (("µs", 1.0), ("us", 1.0), ("ms", 1e3), ("ns", 1e-3), ("s", 1e6)):
        if t.lower().endswith(suf):
            t, fac = t[:-len(suf)], f
            break
    try:
        return float(t) * fac
    except ValueError:
        raise ValueError(f"invalid time: {txt!r} (e.g. 12.5, 12.5 µs, 1.25e-5 s)") from None


def frame_from_time(times, t_us: float) -> int:
    """Index of the frame whose time is closest to t_us (microseconds)."""
    import numpy as _np
    tt = _np.asarray(times, dtype=float) * 1e6
    return int(_np.argmin(_np.abs(tt - t_us)))


def exit_code_text(code, status=None) -> str:
    """Readable exit code of the solver (Windows NTSTATUS codes: crash without a solver message)."""
    try:
        c = int(code) & 0xFFFFFFFF
    except (TypeError, ValueError):
        return f"exit code {code}"
    txt = f"exit code {int(code)} (0x{c:08X})"
    if c in _NTSTATUS:
        txt += ": " + _NTSTATUS[c]
    try:
        from PySide6 import QtCore as _qc
        if status == _qc.QProcess.ExitStatus.CrashExit:
            txt += ", process crashed"
    except Exception:  # noqa: BLE001
        pass
    return txt

class movie_writer:
    """Frame-by-frame animation writer: MP4 (imageio + imageio-ffmpeg, encoder chosen explicitly) or animated GIF
    (Pillow). The images are arrays (H, W, 3|4).
    """

    def __init__(self, path: str, fps: int):
        """Writer for path at fps frames per second (GIF if the extension is .gif)."""
        self.path, self.fps, self.frames, self.w = path, int(fps), [], None
        if path.lower().endswith(".gif"):
            try:
                from PIL import Image  # noqa: F401
            except ImportError:
                raise RuntimeError("GIF: Pillow required (pip install pillow)") from None
            return
        try:
            import imageio.v2 as iio
            self.w = iio.get_writer(path, format="FFMPEG", mode="I", fps=self.fps, quality=8,
                                    macro_block_size=1, codec="libx264", pixelformat="yuv420p")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"MP4 unavailable ({exc}).\nInstall: pip install imageio imageio-ffmpeg\n"
                               "(or choose the animated GIF export)") from None

    def append(self, img):
        """Append one image (cropped to even dimensions for H.264)."""
        img = np.ascontiguousarray(img[..., :3])
        if self.w is None:
            self.frames.append(img)
            return
        h, w = img.shape[:2]                         # H.264 / yuv420p: even dimensions
        self.w.append_data(img[: h - h % 2, : w - w % 2])

    def close(self):
        """Finish the file."""
        if self.w is not None:
            self.w.close()
            return
        if self.frames:
            from PIL import Image
            ims = [Image.fromarray(f) for f in self.frames]
            ims[0].save(self.path, save_all=True, append_images=ims[1:], duration=int(round(1000 / self.fps)),
                        loop=0)


class SelectionBand(QtWidgets.QWidget):
    """Selection rectangle or circle: frameless transparent overlay above the OpenGL view (tooltip-type window:
    no frame, no title, no taskbar entry, not activated; a parentless QRubberBand showed as an empty window on
    some systems)."""

    def __init__(self, circle=False):
        """Frameless transparent top-level widget."""
        super().__init__(None, QtCore.Qt.WindowType.ToolTip | QtCore.Qt.WindowType.FramelessWindowHint
                         | QtCore.Qt.WindowType.WindowStaysOnTopHint
                         | QtCore.Qt.WindowType.WindowTransparentForInput
                         | QtCore.Qt.WindowType.NoDropShadowWindowHint)
        self.circle = circle
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, ev):  # noqa: N802
        """Draw the outline (blue, light fill)."""
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(30, 120, 255), 2 if self.circle else 1))
        p.setBrush(QtGui.QColor(30, 120, 255, 40))
        if self.circle:
            p.drawEllipse(self.rect().adjusted(2, 2, -3, -3))
        else:
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()


class RectPicker(QtCore.QObject):
    """Event filter: in selection mode, a left drag draws a rectangle (or a circle) (the other buttons and the
    wheel keep their zoom / pan role).
    """

    def __init__(self, widget, callback):
        """Filter on widget; callback(rect or circle) at the end of the drag."""
        super().__init__(widget)
        self.w = widget
        self.callback = callback
        self.band = None
        self.cband = None
        self.band_w = None
        self.origin = None
        self.active = False
        self.shape = "rect"                          # "rect" or "circle"
        self.last_circle = None                      # (cx, cy, r) in pixels of the widget

    def set_active(self, on: bool):
        """Enable / disable the selection mode (cursor and band)."""
        if on == self.active:
            return
        self.active = on
        if on:
            self.w.installEventFilter(self)
            self.w.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        else:
            self.w.removeEventFilter(self)
            self.w.unsetCursor()
            if self.band_w is not None:
                self.band_w.hide()
            self.origin = None

    def eventFilter(self, obj, ev):  # noqa: N802
        """Left press / move / release: draw the band and report the area at the end."""
        E = QtCore.QEvent.Type
        t = ev.type()
        left = QtCore.Qt.MouseButton.LeftButton
        circle = self.shape == "circle"
        if t == E.MouseButtonPress and ev.button() == left:
            self.origin = _event_pos(ev)
            self.last_circle = None
            if circle:
                if self.cband is None:
                    self.cband = SelectionBand(circle=True)
                self.band_w = self.cband
            else:
                if self.band is None:
                    # top-level overlay: stays visible above the OpenGL window
                    self.band = SelectionBand()
                self.band_w = self.band
            self.band_w.setGeometry(QtCore.QRect(self.w.mapToGlobal(self.origin), QtCore.QSize(1, 1)))
            self.band_w.show()
            return True
        if t == E.MouseMove and self.origin is not None:
            p = _event_pos(ev)
            if circle:                               # circle centred on the start point
                r = int(round(((p.x() - self.origin.x()) ** 2 + (p.y() - self.origin.y()) ** 2) ** 0.5))
                c = self.w.mapToGlobal(self.origin)
                self.band_w.setGeometry(QtCore.QRect(c.x() - r - 2, c.y() - r - 2, 2 * r + 5, 2 * r + 5))
            else:
                self.band_w.setGeometry(QtCore.QRect(self.w.mapToGlobal(self.origin),
                                                     self.w.mapToGlobal(p)).normalized())
            return True
        if t == E.MouseButtonRelease and self.origin is not None and ev.button() == left:
            p = _event_pos(ev)
            if circle:
                r = ((p.x() - self.origin.x()) ** 2 + (p.y() - self.origin.y()) ** 2) ** 0.5
                cx, cy = self.origin.x(), self.origin.y()
                self.last_circle = (cx, cy, r) if r >= 4 else None
                ri = int(round(r))
                rect = QtCore.QRect(QtCore.QPoint(cx - ri, cy - ri), QtCore.QPoint(cx + ri, cy + ri))
            else:
                self.last_circle = None
                rect = QtCore.QRect(self.origin, p).normalized()
            self.band_w.hide()
            self.origin = None
            self.callback(rect, ev.modifiers())
            return True
        if t in (E.MouseButtonDblClick,) and ev.button() == left:
            return True
        return False


def chart_with_legend(parent, entries, charts_widget):
    """Chart + legend beside it (outside the curves): entries = [(label, colour)]."""
    w = QtWidgets.QWidget(parent)
    h = QtWidgets.QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(charts_widget, 1)
    if entries:
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        for lab, col in entries:
            hexc = legend_html_color(col)
            row = QtWidgets.QLabel(f"<span style='color:{hexc}; font-size:16px'>&#9644;</span>&nbsp;{lab}")
            v.addWidget(row)
        v.addStretch()
        sc = QtWidgets.QScrollArea()
        sc.setWidget(box); sc.setWidgetResizable(True)
        sc.setMaximumWidth(300); sc.setMinimumWidth(170)
        sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        h.addWidget(sc)
    return w


class SetHistoryDialog(QtWidgets.QDialog):
    """Time histories of quantities on a set (all the entities or reduced), curves and CSV / TXT export."""

    MAX_CURVES = 30

    def __init__(self, win):
        """Dialog for the main window win (sets of the case and of the results)."""
        super().__init__(win)
        from ..sets import REDUCTIONS
        self.win = win
        self.setWindowTitle("Set histories")
        self.resize(560, 620)
        lay = QtWidgets.QVBoxLayout(self)
        f = QtWidgets.QFormLayout()
        self.set_combo = QtWidgets.QComboBox()
        for name, (kind, ids) in win.res_sets.items():
            self.set_combo.addItem(f"{name}  ({'nodes' if kind == 'node' else 'elements'}, {len(ids)})", name)
        f.addRow("Set", self.set_combo)
        self.source = QtWidgets.QComboBox()
        self.source.setToolTip("Set output: values written by the solver at the set's own interval (finer than\n"
                               "the frames); field frames: values read in the field output frames.")
        f.addRow("Time sampling", self.source)
        self.set_combo.currentIndexChanged.connect(lambda *_: self._fill_source())
        self._fill_source()
        self.reduce = QtWidgets.QComboBox()
        for k, lab in REDUCTIONS.items():
            self.reduce.addItem(lab, k)
        self.reduce.setCurrentIndex(self.reduce.findData("mean"))
        f.addRow("Values", self.reduce)
        lay.addLayout(f)
        lay.addWidget(QtWidgets.QLabel("Quantities (tick):"))
        self.fields = QtWidgets.QListWidget()
        self.keys = available_fields(getattr(win.results, "nsdv", 0), getattr(win.results, "cohesive_nodes", None) is not None,
                                     getattr(win.results, "has_kinematics", False), getattr(win.results, "fields", None))
        cur = win.field_combo.currentData()
        for k in self.keys:
            lab, _, unit = field_info(k)
            it = QtWidgets.QListWidgetItem(f"{k} — {lab} [{unit}]")
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked if k == cur else QtCore.Qt.CheckState.Unchecked)
            self.fields.addItem(it)
        lay.addWidget(self.fields, 1)
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Plot", self.plot), ("Export CSV / TXT…", self.export), ("Close", self.reject)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f_=fn: f_()); row.addWidget(b)
        lay.addLayout(row)
        self.info = QtWidgets.QLabel("")
        lay.addWidget(self.info)
        self._cache, self._times, self._evals = {}, {}, {}

    def _fill_source(self):
        """Fill the list of quantities available for the chosen set."""
        name = self.set_combo.currentData()
        h = getattr(self.win, "set_hist", {}).get(name)
        self.source.clear()
        if h is not None and h.nframes:
            self.source.addItem(f"Set output (every {h.dt * 1e6:.4g} µs, {h.nframes} points)", "set")
        self.source.addItem(f"Field frames ({self.win.results.nframes} points)", "frames")

    def selected_keys(self):
        """Keys of the checked quantities."""
        out = []
        for i, k in enumerate(self.keys):
            if self.fields.item(i).checkState() == QtCore.Qt.CheckState.Checked:
                out.append(k)
        return out

    def compute(self, set_name=None, keys=None):
        """(times, {key: (T, n)}, kind, ids) - computation cached per (set, key)."""
        from ..sets import set_history
        set_name = set_name or self.set_combo.currentData()
        keys = keys if keys is not None else self.selected_keys()
        if not keys:
            raise ValueError("tick at least one quantity")
        kind, ids = self.win.res_sets[set_name]
        src = self.source.currentData() if set_name == self.set_combo.currentData() else "frames"
        h = getattr(self.win, "set_hist", {}).get(set_name) if src == "set" else None
        if h is not None:                          # own output of the set: sub-mesh and reduced frames
            res, local, kind, ids = h, h.local_ids, h.kind, h.ids
            ev = self._evals.setdefault(set_name, FieldEvaluator(h.nodes, h.blocks))
            avail = set(available_fields(h.nsdv, False, h.has_kinematics, h.fields))
            miss = [k for k in keys if k not in avail]
            if miss:
                raise ValueError(f"not written in the own output of set '{set_name}': {', '.join(miss)}\n"
                                 "(fields chosen for the set when it was defined): choose 'Field frames' as time "
                                 "sampling, or add these fields to the set")
        else:
            res, local, ev = self.win.results, ids, self.win.evaluator
        # reductions (mean, min, max, sum) computed frame by frame: the (T, n) table of large sets is not kept
        how = self.reduce.currentData() if hasattr(self, "reduce") else "all"
        todo = [k for k in keys if (set_name, src, how, k) not in self._cache
                and (set_name, src, "all", k) not in self._cache]
        if todo:
            t, data = self.win._run_with_progress(
                f"History of set '{set_name}'", lambda: set_history(res, ev, kind, local, todo, field_info, how=how))
            self._times[(set_name, src)] = t
            for k in todo:
                self._cache[(set_name, src, how, k)] = data[k]
        get = lambda k: self._cache.get((set_name, src, how, k), self._cache.get((set_name, src, "all", k)))
        return self._times[(set_name, src)], {k: get(k) for k in keys}, kind, ids

    def plot(self):
        """Plot the selected histories with the chosen reduction."""
        from ..sets import reduce_history
        try:
            t, data, kind, ids = self.compute()
        except Exception as exc:  # noqa: BLE001
            self.win.error("Sets", exc); return
        how = self.reduce.currentData()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Set '{self.set_combo.currentData()}'")
        dlg.resize(1000, min(320 * len(data), 900))
        lay = QtWidgets.QVBoxLayout(dlg)
        plots = CurvePlots(dlg, nrows=len(data))
        colors = ["b", "r", "g", "m", "c", "k", "y"]
        lab = "N" if kind == "node" else "E"
        cut = False
        entries = {}
        for i, (k, v) in enumerate(data.items()):
            r = reduce_history(v, how)
            n = r.shape[1]
            if how == "all" and n > self.MAX_CURVES:
                cut = True
            for j in range(min(n, self.MAX_CURVES)):
                name = f"{lab}{int(ids[j]) + 1}" if how == "all" else self.reduce.currentText().lower()
                y = r[:, j]
                if np.isfinite(y).any():
                    plots.line(i, t * 1e6, y, color=colors[j % len(colors)], label=name, width=2)
                    entries.setdefault(name, colors[j % len(colors)])
            label, _, unit = field_info(k)
            plots.labels(i, title=label, xlabel="time (µs)", ylabel=f"{k} ({unit})")
        plots.draw()
        lay.addWidget(chart_with_legend(dlg, list(entries.items()), plots.widget()))
        if cut:
            lay.addWidget(QtWidgets.QLabel(f"Display limited to the first {self.MAX_CURVES} entities "
                                           "(the export contains all of them)."))
        dlg.finished.connect(lambda *_: plots.close())
        dlg.show()

    def export(self, path=None):
        """Export the histories to CSV / TXT."""
        from ..sets import export_history
        try:
            t, data, kind, ids = self.compute()
        except Exception as exc:  # noqa: BLE001
            self.win.error("Sets", exc); return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export", f"{self.set_combo.currentData()}.csv",
                                                            "CSV (separator ;) (*.csv);;Text (tabs) (*.txt)")
            if not path:
                return
        n = export_history(path, t, data, kind, ids, self.reduce.currentData(),
                           units={k: field_info(k)[2] for k in data})
        self.info.setText(f"{n} column(s) × {len(t)} time points written to {path}")
        return path


class XYSourceEditor(QtWidgets.QGroupBox):
    """Editor of one source of an X/Y curve (cobra.xyplot): time, field on a set (reduced), field on a node /
    element, energy balance; scale factor."""

    def __init__(self, title, sources, win, parent=None):
        """Group box title ("X" / "Y") on the XYSources sources of the results window win."""
        super().__init__(title, parent)
        from ..xyplot import SOURCE_KINDS, XY_REDUCTIONS, ENERGY_KEYS
        self.src, self.win = sources, win
        f = QtWidgets.QFormLayout(self)
        self.kind = QtWidgets.QComboBox()
        for k, lab in SOURCE_KINDS.items():
            if k == "set" and not sources.res_sets:
                continue
            if k == "energy" and not sources.energy_keys():
                continue
            self.kind.addItem(lab, k)
        f.addRow("Quantity", self.kind)
        self.stack = QtWidgets.QStackedWidget()
        self.pages = {}
        # time
        w = QtWidgets.QLabel("time of the results (s)"); self.stack.addWidget(w); self.pages["time"] = w
        # set
        w = QtWidgets.QWidget(); g = QtWidgets.QFormLayout(w); g.setContentsMargins(0, 0, 0, 0)
        self.set_name = QtWidgets.QComboBox()
        for name, (kind, ids) in sources.res_sets.items():
            self.set_name.addItem(f"{name}  ({'nodes' if kind == 'node' else 'elements'}, {len(ids)})", name)
        g.addRow("Set", self.set_name)
        self.sampling = QtWidgets.QComboBox()
        g.addRow("Time sampling", self.sampling)
        self.set_field = QtWidgets.QComboBox()
        g.addRow("Field", self.set_field)
        self.how = QtWidgets.QComboBox()
        for k, lab in XY_REDUCTIONS.items():
            self.how.addItem(lab, k)
        g.addRow("Value", self.how)
        self.set_name.currentIndexChanged.connect(lambda *_: self._fill_sampling())
        self.sampling.currentIndexChanged.connect(lambda *_: self._fill_fields(self.set_field, self._set_src()))
        self.stack.addWidget(w); self.pages["set"] = w
        # entity
        w = QtWidgets.QWidget(); g = QtWidgets.QFormLayout(w); g.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.etype = QtWidgets.QComboBox(); self.etype.addItem("Node", "node"); self.etype.addItem("Element", "element")
        self.eid = QtWidgets.QSpinBox(); self.eid.setRange(1, max(sources.results.nnode, sources.results.nelem))
        b = QtWidgets.QPushButton("Probed")
        b.setToolTip("Node / element picked with the Probe tool")
        b.clicked.connect(lambda *_: self._from_probe())
        row.addWidget(self.etype); row.addWidget(self.eid, 1); row.addWidget(b)
        g.addRow("Number", row)
        self.ent_field = QtWidgets.QComboBox()
        g.addRow("Field", self.ent_field)
        self.stack.addWidget(w); self.pages["entity"] = w
        # energy
        w = QtWidgets.QWidget(); g = QtWidgets.QFormLayout(w); g.setContentsMargins(0, 0, 0, 0)
        self.energy = QtWidgets.QComboBox()
        for k in sources.energy_keys():
            self.energy.addItem(ENERGY_KEYS[k], k)
        g.addRow("Energy", self.energy)
        self.stack.addWidget(w); self.pages["energy"] = w
        f.addRow(self.stack)
        self.scale = FloatEdit(1.0, "scale factor")
        self.scale.setToolTip("Multiplies the values (e.g. −1 to change the sign, 1e3 for mm, 1e6 for µs, 1e-6 for MPa)")
        f.addRow("Scale factor", self.scale)
        self.kind.currentIndexChanged.connect(lambda *_: self.stack.setCurrentWidget(self.pages[self.kind.currentData()]))
        self._fill_sampling()
        self._fill_fields(self.ent_field, None)
        self.stack.setCurrentWidget(self.pages[self.kind.currentData() or "time"])

    def _fill_sampling(self):
        """Time samplings of the chosen set (own set output when written)."""
        self.sampling.blockSignals(True)
        self.sampling.clear()
        h = self.src.set_hist.get(self.set_name.currentData())
        if h is not None and h.nframes:
            self.sampling.addItem(f"Set output (every {h.dt * 1e6:.4g} µs, {h.nframes} points)", "set")
        self.sampling.addItem(f"Field frames ({self.src.results.nframes} points)", "frames")
        self.sampling.blockSignals(False)
        self._fill_fields(self.set_field, self._set_src())

    def _set_src(self):
        """Partial set source (fields available)."""
        return {"kind": "set", "set": self.set_name.currentData(), "sampling": self.sampling.currentData()}

    def _fill_fields(self, combo, src):
        """Fields of the results (or of the own output of the set), current one kept."""
        cur = combo.currentData() or self.win.field_combo.currentData()
        combo.clear()
        for k in self.src.fields(src):
            lab, _, unit = field_info(k)
            combo.addItem(f"{k} — {lab} [{unit}]", k)
        i = combo.findData(cur)
        combo.setCurrentIndex(max(i, 0))

    def _from_probe(self):
        """Node or element of the probed point."""
        pr = getattr(self.win, "_probe", None)
        if not pr:
            self.win.error("X/Y curves", "pick a point with the Probe tool first"); return
        self.eid.setValue((pr[1] if self.etype.currentData() == "node" else pr[0]) + 1)

    def source(self) -> dict:
        """Source dict of the editor (ValueError on an invalid scale factor)."""
        k = self.kind.currentData() or "time"
        out = {"kind": k}
        if k == "set":
            out.update(set=self.set_name.currentData(), sampling=self.sampling.currentData(),
                       field=self.set_field.currentData(), how=self.how.currentData())
        elif k == "entity":
            out.update(type=self.etype.currentData(), id=int(self.eid.value()), field=self.ent_field.currentData())
        elif k == "energy":
            out.update(key=self.energy.currentData())
        sc = self.scale.value()
        if sc != 1.0:
            out["scale"] = sc
        return out

    def set_source(self, src: dict):
        """Show a source dict."""
        def pick(combo, v):
            i = combo.findData(v)
            if i >= 0:
                combo.setCurrentIndex(i)
        pick(self.kind, src.get("kind", "time"))
        k = src.get("kind", "time")
        if k == "set":
            pick(self.set_name, src.get("set")); pick(self.sampling, src.get("sampling", "frames"))
            pick(self.set_field, src.get("field")); pick(self.how, src.get("how", "mean"))
        elif k == "entity":
            pick(self.etype, src.get("type", "node")); self.eid.setValue(int(src.get("id", 1)))
            pick(self.ent_field, src.get("field"))
        elif k == "energy":
            pick(self.energy, src.get("key"))
        self.scale.setValue(float(src.get("scale", 1.0)))


class XYPlotDialog(QtWidgets.QDialog):
    """X/Y curves of the results: any quantity against any other (force / displacement, stress / strain...), several
    curves on the same chart, CSV / TXT export. The curves are kept for the session of the results."""

    COLORS = ["b", "r", "g", "m", "c", "k", "#ff7f0e", "#8c564b", "#17becf", "#bcbd22"]

    def __init__(self, win):
        """Dialog for the main window win (results, sets, probe)."""
        super().__init__(win)
        from ..xyplot import XYSources
        self.win = win
        self.setWindowTitle("X/Y curves")
        self.resize(640, 720)
        self.src = XYSources(win.results, getattr(win, "res_sets", {}), getattr(win, "set_hist", {}),
                             win.evaluator, run=win._run_with_progress)
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.xed = XYSourceEditor("X (abscissa)", self.src, win)
        self.yed = XYSourceEditor("Y (ordinate)", self.src, win)
        if self.yed.kind.count() > 1:
            self.yed.kind.setCurrentIndex(1)
        row.addWidget(self.xed); row.addWidget(self.yed)
        lay.addLayout(row)
        r2 = QtWidgets.QHBoxLayout()
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("curve name (automatic if empty)")
        r2.addWidget(QtWidgets.QLabel("Name")); r2.addWidget(self.name, 1)
        for txt, fn in (("Add curve", self.add), ("Replace selected", self.replace), ("Swap X / Y", self.swap)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f_=fn: f_()); r2.addWidget(b)
        lay.addLayout(r2)
        lay.addWidget(QtWidgets.QLabel("Curves (ticked ones are plotted / exported; X interpolated at the times of Y "
                                       "when their time points differ):"))
        self.list = QtWidgets.QListWidget()
        self.list.currentRowChanged.connect(lambda i: self._show(i))
        lay.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Remove", self.remove), ("Plot", self.plot), ("Export CSV / TXT…", self.export),
                        ("Close", self.reject)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f_=fn: f_()); row.addWidget(b)
        lay.addLayout(row)
        self.info = QtWidgets.QLabel(""); self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.curves = getattr(win, "xy_curves", None)
        if self.curves is None or getattr(win, "_xy_workdir", None) != win.results.workdir:
            self.curves = []
        for c in self.curves:
            self._add_item(c)

    def _add_item(self, c):
        """List item of a curve (checkable)."""
        it = QtWidgets.QListWidgetItem(c["name"])
        it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
        it.setCheckState(QtCore.Qt.CheckState.Checked)
        self.list.addItem(it)

    def _store(self):
        """Keep the curves in the main window (reopening the dialog)."""
        self.win.xy_curves = self.curves
        self.win._xy_workdir = self.win.results.workdir

    def _current(self):
        """Curve dict from the editors (sources checked by computing them)."""
        from ..xyplot import default_name
        xs, ys = self.xed.source(), self.yed.source()
        self.src.curve(xs, ys)
        return {"name": self.name.text().strip() or default_name(xs, ys), "x": xs, "y": ys}

    def add(self):
        """Add the curve of the editors."""
        try:
            c = self._current()
        except Exception as exc:  # noqa: BLE001
            self.win.error("X/Y curves", exc); return
        self.curves.append(c); self._add_item(c); self._store()
        self.list.setCurrentRow(self.list.count() - 1)
        self.name.clear()

    def replace(self):
        """Replace the selected curve by the one of the editors."""
        i = self.list.currentRow()
        if i < 0:
            self.add(); return
        try:
            c = self._current()
        except Exception as exc:  # noqa: BLE001
            self.win.error("X/Y curves", exc); return
        self.curves[i] = c; self.list.item(i).setText(c["name"]); self._store()

    def remove(self):
        """Remove the selected curve."""
        i = self.list.currentRow()
        if i >= 0:
            self.curves.pop(i); self.list.takeItem(i); self._store()

    def swap(self):
        """Exchange the X and Y sources of the editors."""
        xs, ys = self.xed.source(), self.yed.source()
        self.xed.set_source(ys); self.yed.set_source(xs)

    def _show(self, i):
        """Show the selected curve in the editors."""
        if 0 <= i < len(self.curves):
            c = self.curves[i]
            self.xed.set_source(c["x"]); self.yed.set_source(c["y"]); self.name.setText(c["name"])

    def _data(self):
        """[(name, t, x, y, xlabel, ylabel)] of the ticked curves (the editors' curve when none)."""
        sel = [c for i, c in enumerate(self.curves)
               if self.list.item(i).checkState() == QtCore.Qt.CheckState.Checked]
        if not sel:
            sel = [self._current()]
        out = []
        for c in sel:
            t, x, y = self.src.curve(c["x"], c["y"])
            out.append((c["name"], t, x, y, self.src.label(c["x"]), self.src.label(c["y"])))
        return out

    def plot(self):
        """Plot the ticked curves on one chart."""
        try:
            data = self._data()
        except Exception as exc:  # noqa: BLE001
            self.win.error("X/Y curves", exc); return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("X/Y curves")
        dlg.resize(1000, 620)
        lay = QtWidgets.QVBoxLayout(dlg)
        plots = CurvePlots(dlg)
        entries = []
        for j, (name, t, x, y, xl, yl) in enumerate(data):
            col = self.COLORS[j % len(self.COLORS)]
            if x.size:
                plots.line(0, x, y, color=col, label=name, width=2)
                if x.size <= 60:
                    plots.scatter(0, x, y, color=col, size=6, style="o", label=name)
            entries.append((f"{name} ({x.size} points)", col))
        xls, yls = {d[4] for d in data}, {d[5] for d in data}
        plots.labels(0, xlabel=xls.pop() if len(xls) == 1 else "X (see the legend)",
                     ylabel=yls.pop() if len(yls) == 1 else "Y (see the legend)")
        plots.draw()
        lay.addWidget(chart_with_legend(dlg, entries, plots.widget()))
        dlg.finished.connect(lambda *_: plots.close())
        dlg.show()
        return dlg

    def export(self, path=None):
        """Export the ticked curves (time, X, Y per curve) to CSV / TXT."""
        from ..xyplot import export_xy
        try:
            data = self._data()
        except Exception as exc:  # noqa: BLE001
            self.win.error("X/Y curves", exc); return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export", "xy_curves.csv",
                                                            "CSV (separator ;) (*.csv);;Text (tabs) (*.txt)")
            if not path:
                return
        n = export_xy(path, data)
        self.info.setText(f"{len(data)} curve(s), {n} rows written to {path}")
        return path


class CrackSpeedDialog(QtWidgets.QDialog):
    """Crack length L(t) and propagation speed dL/dt (cobra.crack), curves with the Rayleigh wave speed of the
    material as reference, CSV / TXT export.
    """

    def __init__(self, win):
        """Dialog for the main window win (source of the crack, origin, smoothing)."""
        super().__init__(win)
        from ..crack import SOURCES
        self.win = win
        res = win.results
        self.setWindowTitle("Crack propagation speed")
        self.resize(520, 460)
        lay = QtWidgets.QVBoxLayout(self)
        f = QtWidgets.QFormLayout()
        self.source = QtWidgets.QComboBox()
        for k, lab in SOURCES.items():
            if k == "remesh" and not getattr(res, "remesh_events", None):
                continue
            self.source.addItem(lab, k)
        if getattr(res, "remesh_events", None):
            self.source.setCurrentIndex(self.source.findData("remesh"))
        self.source.setToolTip("Damage: elements whose damage reaches the threshold, at each field frame.\n"
                               "Remeshing: nodes split by the local remeshing (crack lips), at each remeshing\n"
                               "event (much finer time resolution than the frames).")
        f.addRow("Crack tip from", self.source)
        self.thr = FloatEdit(0.9, "damage threshold")
        self.thr.setToolTip("Damage threshold of the cracked material (damage criterion only).")
        f.addRow("Damage threshold", self.thr)
        self.parts = QtWidgets.QComboBox()
        self.parts.addItem("all parts", "")
        for p in sorted({p for p in res.block_parts if p}):
            self.parts.addItem(p, p)
        f.addRow("Part", self.parts)
        self.auto = QtWidgets.QCheckBox("automatic (first cracked point)")
        self.auto.setChecked(True)
        f.addRow("Crack origin", self.auto)
        row = QtWidgets.QHBoxLayout()
        self.org = [FloatEdit(0.0, f"origin {c}") for c in "xyz"]
        for c, e in zip("xyz", self.org):
            row.addWidget(QtWidgets.QLabel(c)); row.addWidget(e)
        b = QtWidgets.QPushButton("Probed node")
        b.setToolTip("Origin = initial position of the node picked with the Probe tool.")
        b.clicked.connect(lambda *_: self._from_probe())
        row.addWidget(b)
        f.addRow("Origin (mm)", row)
        self.auto.toggled.connect(lambda on: [e.setEnabled(not on) for e in self.org])
        for e in self.org:
            e.setEnabled(False)
        self.window = FloatEdit(0.0, "window")
        self.window.setToolTip("Width (µs) of the sliding window of the linear fit giving dL/dt\n"
                               "(0: automatic, 3 output intervals / 5 % of the duration for remeshing events).\n"
                               "A wider window smooths the speed.")
        f.addRow("Derivative window (µs)", self.window)
        lay.addLayout(f)
        self.source.currentIndexChanged.connect(lambda *_: self.thr.setEnabled(self.source.currentData() == "damage"))
        self.thr.setEnabled(self.source.currentData() == "damage")
        lay.addWidget(QtWidgets.QLabel("Crack length = largest distance (initial configuration) between the origin\n"
                                       "and the cracked material connected to it; other cracks are ignored."))
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Plot", self.plot), ("Export CSV / TXT…", self.export), ("Close", self.reject)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f_=fn: f_()); row.addWidget(b)
        lay.addLayout(row)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.hist = None

    def _from_probe(self):
        """Take the origin of the crack from the probed point."""
        pr = getattr(self.win, "_probe", None)
        if not pr:
            self.win.error("Crack speed", "pick a node with the Probe tool first"); return
        x = self.win.results.nodes[pr[1]]
        self.auto.setChecked(False)
        for e, v in zip(self.org, x):
            e.setValue(v * 1e3)

    def compute(self):
        """Crack history of the current results with the chosen settings."""
        from ..crack import crack_history, rayleigh_speed
        o = None if self.auto.isChecked() else np.array([e.value() for e in self.org]) * 1e-3
        part = self.parts.currentData()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            h = crack_history(self.win.results, threshold=self.thr.value(), origin=o,
                              source=self.source.currentData(), parts=[part] if part else None,
                              window=self.window.value() * 1e-6)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        h["cR"] = rayleigh_speed(self.win.results.workdir, part or None, getattr(self.win, "case", None))
        self.hist = h
        v = h["v"][np.isfinite(h["v"])]
        o = h["origin"] * 1e3
        txt = (f"origin ({o[0]:.3g}, {o[1]:.3g}, {o[2]:.3g}) mm, final length {h['L'][-1] * 1e3:.4g} mm, "
               f"max speed {v.max() if v.size else 0.0:.4g} m/s (window {h['window'] * 1e6:.3g} µs)")
        if h["cR"]:
            txt += f", Rayleigh speed c_R = {h['cR']:.4g} m/s"
        self.info.setText(txt)
        return h

    def plot(self):
        """Plot L(t) and dL/dt with the Rayleigh speed."""
        try:
            h = self.compute()
        except Exception as exc:  # noqa: BLE001
            self.win.error("Crack speed", exc); return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Crack propagation")
        dlg.resize(1000, 700)
        lay = QtWidgets.QVBoxLayout(dlg)
        plots = CurvePlots(dlg, nrows=2)
        t = h["t"] * 1e6
        entries = [("crack length", "b"), ("crack speed", "r")]
        plots.line(0, t, h["L"] * 1e3, color="b", width=2, label="crack length")
        plots.labels(0, title="Crack length", xlabel="time (µs)", ylabel="crack length (mm)")
        plots.line(1, t, h["v"], color="r", width=2, label="crack speed")
        if h.get("cR"):
            plots.line(1, [t[0], t[-1]], [h["cR"]] * 2, color="k", width=1, style="--", label="Rayleigh speed")
            entries.append((f"Rayleigh speed c_R = {h['cR']:.0f} m/s", "k"))
        plots.labels(1, title="Crack speed dL/dt", xlabel="time (µs)", ylabel="crack speed (m/s)")
        plots.draw()
        lay.addWidget(chart_with_legend(dlg, entries, plots.widget()))
        dlg.finished.connect(lambda *_: plots.close())
        dlg.show()
        return dlg

    def export(self, path=None):
        """Export the crack history to CSV / TXT."""
        from ..crack import export_crack
        try:
            h = self.compute()
        except Exception as exc:  # noqa: BLE001
            self.win.error("Crack speed", exc); return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export", "crack_speed.csv",
                                                            "CSV (separator ;) (*.csv);;Text (tabs) (*.txt)")
            if not path:
                return
        export_crack(path, h)
        self.info.setText(self.info.text() + f"\n{len(h['t'])} time points written to {path}")
        return path


class ResultSetDialog(QtWidgets.QDialog):
    """Set of nodes or elements defined by a criterion on a result field (displayed frame, at least one frame, all
    the frames), possibly restricted to the displayed parts. Saved with the results (sets_results.npz): histories
    and export as for the sets defined before the computation.
    """

    def __init__(self, win):
        """Dialog for the main window win (source, field, criterion, frames)."""
        super().__init__(win)
        from ..sets import CRITERIA, FRAME_MODES
        self.win, self.created = win, None
        self.setWindowTitle("Create set from results")
        self.setMinimumWidth(480)
        f = QtWidgets.QFormLayout(self)
        n = 1
        while f"ResSet-{n}" in win.res_sets:
            n += 1
        self.name = QtWidgets.QLineEdit(f"ResSet-{n}")
        f.addRow("Name", self.name)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Node set", "node"); self.kind.addItem("Element set", "element")
        f.addRow("Type", self.kind)
        msel = getattr(win, "res_manual_sel", np.zeros(0, np.int64))
        mel = getattr(win, "res_manual_elems", np.zeros(0, np.int64))
        self.source = QtWidgets.QComboBox()
        self.source.addItem("Field criterion", "field")
        self.source.addItem(f"Mouse selection on the results ({msel.size} nodes, {mel.size} elements)", "mouse")
        self.source.addItem("Mouse selection AND field criterion", "both")
        if msel.size or mel.size:
            self.source.setCurrentIndex(1)
        if mel.size and not msel.size:
            self.kind.setCurrentIndex(1)
        f.addRow("Entities", self.source)
        self.rule = QtWidgets.QComboBox()
        self.rule.addItem("elements whose nodes are ALL selected", "all")
        self.rule.addItem("elements with AT LEAST ONE selected node", "any")
        f.addRow("Elements from the selection", self.rule)
        self.field = QtWidgets.QComboBox()
        res = win.results
        self.keys = available_fields(getattr(res, "nsdv", 0), getattr(res, "cohesive_nodes", None) is not None,
                                     getattr(res, "has_kinematics", False), getattr(res, "fields", None))
        self.keys = [k for k in self.keys if k != "CSDMG"]
        for k in self.keys:
            lab, _, unit = field_info(k)
            self.field.addItem(f"{k} — {lab} [{unit}]", k)
        cur = win.field_combo.currentData()
        if cur in self.keys:
            self.field.setCurrentIndex(self.keys.index(cur))
        f.addRow("Field", self.field)
        self.op = QtWidgets.QComboBox()
        for k, lab in CRITERIA.items():
            self.op.addItem(lab, k)
        f.addRow("Criterion", self.op)
        self.v1 = FloatEdit(0.0, "value 1"); self.v2 = FloatEdit(0.0, "value 2")
        f.addRow("Value 1 (field unit)", self.v1)
        f.addRow("Value 2", self.v2)
        self.mode = QtWidgets.QComboBox()
        for k, lab in FRAME_MODES.items():
            self.mode.addItem(lab, k)
        f.addRow("Satisfied", self.mode)
        self.parts_only = QtWidgets.QCheckBox("Only the displayed parts (Displayed parts filter)")
        self.parts_only.setChecked(True)
        f.addRow(self.parts_only)
        self.open_hist = QtWidgets.QCheckBox("Then plot / export its field histories (Set histories…)")
        self.open_hist.setChecked(True)
        f.addRow(self.open_hist)
        self.info = QtWidgets.QLabel("")
        f.addRow(self.info)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Count"); b.clicked.connect(lambda *_: self._count())
        row.addWidget(b)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok); bb.rejected.connect(self.reject)
        row.addWidget(bb)
        f.addRow(row)
        self.op.currentIndexChanged.connect(lambda *_: self.v2.setEnabled(self.op.currentData() in ("between", "outside")))
        self.v2.setEnabled(False)
        for w_ in (self.source, self.kind):
            w_.currentIndexChanged.connect(lambda *_: self._enable())
        self._enable()

    def _enable(self):
        """Enable the widgets relevant to the source (field criterion or current selection)."""
        src = self.source.currentData()
        for w_ in (self.field, self.op, self.v1, self.mode, self.parts_only):
            w_.setEnabled(src != "mouse")
        self.v2.setEnabled(src != "mouse" and self.op.currentData() in ("between", "outside"))
        self.rule.setEnabled(src != "field" and self.kind.currentData() == "element")

    def _parts(self):
        """Displayed parts when the restriction is checked, otherwise None."""
        if not self.parts_only.isChecked():
            return None
        pf = getattr(self.win, "part_filter", None)
        if pf is None or pf.all_checked():
            return None
        return pf.checked()

    def _evaluate(self, count_only=False):
        """Evaluate the criterion: (kind, ids) of the set (count only: number of entities)."""
        from ..sets import select_from_results, elements_of_nodes
        res = self.win.results
        src = self.source.currentData()
        msel = getattr(self.win, "res_manual_sel", np.zeros(0, np.int64))
        mel = getattr(self.win, "res_manual_elems", np.zeros(0, np.int64))
        if src != "field" and msel.size == 0 and mel.size == 0:
            raise ValueError("nothing selected on the results: turn on 'Selection' (view toolbar) in the Results tab and drag "
                             "a rectangle / circle or click a node / an element")
        if src != "field":                         # chosen nodes and elements: merged
            if self.kind.currentData() == "node":
                mids = np.union1d(np.unique(msel), self.win._nodes_of_elements(mel))
            else:
                mids = np.union1d(elements_of_nodes(res.blocks, msel, res.nnode, self.rule.currentData())
                                  if msel.size else np.zeros(0, np.int64), np.unique(mel))
            if src == "mouse":
                self.info.setText(f"{mids.size} {'nodes' if self.kind.currentData() == 'node' else 'elements'} selected")
                return mids
        else:
            mids = None
        mode = self.mode.currentData()
        if mode == "current":
            fi = self.win.frame_slider.value() if hasattr(self.win, "frame_slider") else res.nframes - 1
            frames = ([fi], "any")
        else:
            frames = (list(range(res.nframes)), mode)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            ids = select_from_results(res, self.win.evaluator, self.field.currentData(), self.kind.currentData(),
                                      frames, self.op.currentData(), self.v1.value(), self.v2.value(),
                                      field_info=field_info, parts=self._parts())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if mids is not None:
            ids = np.intersect1d(ids, mids)
        self.info.setText(f"{ids.size} {'nodes' if self.kind.currentData() == 'node' else 'elements'} selected")
        return ids

    def _count(self):
        """Show the number of matching entities."""
        try:
            self._evaluate(count_only=True)
        except Exception as exc:  # noqa: BLE001
            self.info.setText(f"<span style='color:#b00'>{exc}</span>")

    def _ok(self):
        """Create the set and save it with the results."""
        name = self.name.text().strip()
        if not name:
            QtWidgets.QMessageBox.warning(self, "Set", "empty set name"); return
        if name in self.win.res_sets:
            QtWidgets.QMessageBox.warning(self, "Set", f"'{name}' already exists"); return
        try:
            ids = self._evaluate()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Set", str(exc)); return
        if ids.size == 0:
            QtWidgets.QMessageBox.warning(self, "Set", "no entity satisfies the criterion"); return
        self.created = (name, self.kind.currentData(), ids)
        self.accept()


class _JournalFilter(QtCore.QObject):
    """Application event filter: after each mouse click or key release, the journal checks whether the case changed."""
    def __init__(self, win):
        """Filter of the window win."""
        super().__init__(win)
        self._win = win

    def eventFilter(self, obj, ev):  # noqa: N802
        """Schedules a journal check (the event is not consumed)."""
        t = ev.type()
        if t == QtCore.QEvent.Type.MouseButtonRelease:
            self._win._journal_schedule()
        elif t == QtCore.QEvent.Type.KeyRelease:     # validation / deletion keys, shortcuts (not every typed character)
            K = QtCore.Qt.Key
            if ev.key() in (K.Key_Return, K.Key_Enter, K.Key_Tab, K.Key_Delete, K.Key_Escape) \
                    or ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
                self._win._journal_schedule()
        return False


class MainWindow(QtWidgets.QMainWindow):
    """Main window: tabs of the model on the left, 3D view on the right, menus and toolbars."""
    def __init__(self, case: dict | None = None):
        """Build the window for the case (default case if None)."""
        super().__init__()
        self.setWindowTitle("Cobra — explicit fast dynamics")
        self.resize(1550, 920)

        self.case = case or empty_case()
        self.project_path: Path | None = None
        self.mesh = None
        self.grid = None
        self.surf = None
        self._part_volumes = {}
        self.surf_actor = None
        self._mesh_parts = None
        self.manual_sel = np.zeros(0, dtype=np.int64)
        self.manual_elems = np.zeros(0, dtype=np.int64)
        self.current_material = None
        self.results = None
        self.res_grid = None
        self.evaluator = None
        self.frame = None
        self.process = None
        self._prep_busy = False
        self._prep_log = []
        self.journal = None                 # journal of the operations (.rpy), started by start_journal
        self._replaying = False
        self._jpending = False
        from ..jobqueue import JobQueue
        self._jobq = JobQueue(Path.home() / ".cobra_queue.json")   # job queue (kept between sessions)
        self._queue_active = False
        self._queue_current = None
        self._prep_queue = False

        central = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(central)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        hl.addWidget(split)
        self.setCentralWidget(central)

        # tabs on the left, vertical labels; width of the panel adjusted to the content of the current tab
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setTabPosition(QtWidgets.QTabWidget.TabPosition.West)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setDocumentMode(True)
        self.tabs.setMinimumWidth(420)
        split.addWidget(self.tabs)
        self._main_split = split
        self._user_left = 0                          # width chosen with the mouse (minimum kept)
        split.splitterMoved.connect(lambda pos, idx: setattr(self, "_user_left", split.sizes()[0]))

        view = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(view)
        vl.setContentsMargins(0, 0, 0, 0)
        self.view_toolbar = QtWidgets.QToolBar()
        vl.addWidget(self.view_toolbar)
        self.view_toolbar2 = QtWidgets.QToolBar()
        vl.addWidget(self.view_toolbar2)
        self.plotter = QtInteractor(view)
        self._set_background()
        self.plotter.show_axes()
        vl.addWidget(self.plotter.interactor)
        split.addWidget(view)
        split.setStretchFactor(1, 1)
        self.picker = RectPicker(self.plotter.interactor, self._on_rect)

        self._build_view_toolbar()
        self._build_parts_tab()
        self._build_mesh_tab()
        self._build_assembly_tab()
        self._build_material_tab()
        self._build_interactions_tab()
        self._build_bc_tab()
        self._build_velocity_tab()
        self._build_loads_tab()
        self._build_sets_tab()
        self._build_run_tab()
        self._build_results_tab()
        self._fit_filter = _LayoutWatcher(self._schedule_fit)
        for i in range(self.tabs.count()):         # content resized -> width of the panel adjusted again
            w_ = self.tabs.widget(i)
            inner = w_.widget() if isinstance(w_, QtWidgets.QScrollArea) else w_
            if inner is not None:
                inner.installEventFilter(self._fit_filter)
        self.tabs.currentChanged.connect(lambda *_: self._schedule_fit())
        QtCore.QTimer.singleShot(0, self._fit_panel)
        self._setup_enable_tables()
        self._build_menus()
        self.menuBar().addMenu(self._help_menu)              # Help menu last
        self._dialog_help = helpdoc.DialogHelp(lambda an, w: self.show_help(an, w), self._tab_anchor, self)
        QtWidgets.QApplication.instance().installEventFilter(self._dialog_help)
        self.tabs.currentChanged.connect(self._tab_changed)

        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.timeout.connect(self._anim_step)

        self.apply_case(self.case)
        from .. import meshkern
        self.statusBar().showMessage(f"Ready — {meshkern.status()}")
        QtCore.QTimer.singleShot(0, lambda: self.regenerate_mesh(reset_camera=True))

    # ======================================================================
    # View toolbar and menus
    # ======================================================================
    def _view_actions(self):
        """[(full label, short label, function)] of the view buttons (standard views, fit, ...)."""
        p = self.plotter
        return [
            ("Isometric", "Iso", lambda: p.view_isometric()),
            ("XY plane", "XY", lambda: p.view_xy()),
            ("XY plane (opposite side)", "−XY", lambda: p.view_xy(negative=True)),
            ("YZ plane", "YZ", lambda: p.view_yz()),
            ("YZ plane (opposite side)", "−YZ", lambda: p.view_yz(negative=True)),
            ("XZ plane", "XZ", lambda: p.view_xz()),
            ("XZ plane (opposite side)", "−XZ", lambda: p.view_xz(negative=True)),
            ("Fit", "Fit", lambda: p.reset_camera()),
        ]

    def _build_view_toolbar(self):
        """Build the toolbar of the 3D view."""
        tb = self.view_toolbar
        for full, short, fn in self._view_actions():
            a = tb.addAction(short)
            a.setToolTip(full)
            a.triggered.connect(lambda *_, f=fn: (f(), self.plotter.render()))
        self.parallel_action = tb.addAction("Parallel")
        self.parallel_action.setCheckable(True)
        self.parallel_action.setToolTip("Parallel (orthographic) projection")
        self.parallel_action.toggled.connect(self._toggle_parallel)
        self.dark_action = QtGui.QAction("Dark mode", self)
        self.dark_action.setCheckable(True)
        self.dark_action.setChecked(th.is_dark())
        self.dark_action.setShortcut(QtGui.QKeySequence("Ctrl+Shift+N"))
        self.dark_action.setToolTip("Dark mode / light mode (Ctrl+Shift+N)")
        self.dark_action.toggled.connect(lambda on: th.apply("nuit" if on else "jour"))
        tb.addAction(self.dark_action)
        th.on_change(self._on_theme_changed)
        tb.addSeparator()
        self.select_action = tb.addAction("Selection")
        self.select_action.setCheckable(True)
        self.select_action.setToolTip("Mouse selection, in the model view and in the Results view: nodes in a\n"
                                      "rectangle / circle, a node or an element by click, or elements in an area\n"
                                      "(target menu next to it). Shift: add   Ctrl: remove   (right button / wheel: zoom)\n"
                                      "'Set…' then creates a set from the selection.")
        self.select_action.toggled.connect(self._toggle_select)
        self.sel_target = QtWidgets.QComboBox()
        self.sel_target.addItem("Nodes (area)", "nodes")
        self.sel_target.addItem("Node (click)", "node")
        self.sel_target.addItem("Element (click)", "elem")
        self.sel_target.addItem("Elements (area)", "elems")
        self.sel_target.addItem("Plane of a part (click a node)", "plane")
        self.sel_target.addItem("Surface of a part, planar or curved (click a node)", "surface")
        self.sel_target.setToolTip(
            "What the mouse selects (model view and results view, 'Selection' button):\n"
            " - Nodes (area): nodes inside the rectangle / circle;\n"
            " - Node (click): the node nearest to the clicked point (like the probe);\n"
            " - Element (click): the clicked element;\n"
            " - Elements (area): elements whose visible faces are in the area (through the thickness:\n"
            "   elements whose centre is inside);\n"
            " - Plane of a part (click a node): all the nodes of that part lying in the plane of the clicked face\n"
            "   through the clicked node (whole planar face, symmetry plane, clamped face…; model view);\n"
            " - Surface of a part (click a node): the geometric face through the clicked node, planar or curved\n"
            "   (cylinder, cone, sphere…): skin faces gathered as long as the angle between neighbouring faces stays\n"
            "   below the edge angle — it stops at the sharp edges (model view).\n"
            "Shift + click: add, Ctrl + click: remove. Then 'Set…' creates a node or element set\n"
            "(model: Sets tab, with its own history output; results: set for 'Set histories…').")
        self.sel_target.currentIndexChanged.connect(lambda *_: self._target_changed())
        tb.addWidget(self.sel_target)
        self.sel_angle = QtWidgets.QDoubleSpinBox()
        self.sel_angle.setRange(1.0, 89.0); self.sel_angle.setValue(30.0); self.sel_angle.setSuffix("°")
        self.sel_angle.setDecimals(0)
        self.sel_angle.setToolTip("Surface selection: edge angle. Two neighbouring skin faces belong to the same\n"
                                  "surface if their normals differ by less than this angle (a curved surface meshed\n"
                                  "with N elements around turns by 360/N degrees per element: keep the angle above\n"
                                  "that, and below the angle of the sharp edges that bound the surface).")
        self.sel_angle_action = tb.addWidget(self.sel_angle)
        self.sel_angle_action.setVisible(False)
        self.sel_shape = QtWidgets.QComboBox()
        self.sel_shape.addItem("▭ Rectangle", "rect")
        self.sel_shape.addItem("◯ Circle", "circle")
        self.sel_shape.setToolTip("Selection shape: rectangle (drag from one corner to the other) or circle\n"
                                  "(drag from the centre)")
        self.sel_shape.currentIndexChanged.connect(lambda *_: setattr(self.picker, "shape", self.sel_shape.currentData()))
        tb.addWidget(self.sel_shape)
        self.sel_mode = QtWidgets.QComboBox()
        self.sel_mode.addItem("Replace", "replace")
        self.sel_mode.addItem("Add", "add")
        self.sel_mode.addItem("Remove (deselect)", "remove")
        self.sel_mode.setToolTip("Effect on the current selection (Shift: add, Ctrl: remove)")
        tb.addWidget(self.sel_mode)
        self.through_combo = QtWidgets.QComboBox()
        self.through_combo.addItem("Visible nodes", False)
        self.through_combo.addItem("Through the thickness", True)
        tb.addWidget(self.through_combo)
        a = tb.addAction("Clear")
        a.setToolTip("Clear the current selection (nodes and elements)")
        a.triggered.connect(lambda *_: self._clear_selection())
        a = tb.addAction("Set…")
        a.setToolTip("Create a set from the current mouse selection: model view -> set of the case (Sets tab,\n"
                     "own history output possible); results view -> result set (Set histories…)")
        a.triggered.connect(lambda *_: self._set_from_view())
        self.sel_label = QtWidgets.QLabel("  0 node selected")
        tb.addWidget(self.sel_label)
        tb.addSeparator()
        self.probe_action = tb.addAction("Probe")
        self.probe_action.setCheckable(True)
        self.probe_action.setToolTip("Results: click on the model to read the displayed field value\n"
                                     "at the element and at the nearest node (right button / wheel: zoom).")
        self.probe_action.toggled.connect(self._toggle_probe)
        self.measure_action = tb.addAction("Measure")
        self.measure_action.setCheckable(True)
        self.measure_action.setToolTip("Distance between two nodes: click a first node, then a second one\n"
                                       "(model or results view; a third click starts a new measurement)")
        self.measure_action.toggled.connect(self._toggle_measure)
        self._measure = []
        self._build_cut_toolbar()

    # ------------------------------------------------------------------ transparency and cuts
    def _build_cut_toolbar(self):
        """Build the second toolbar: opacity and cutting planes."""
        tb = self.view_toolbar2
        tb.addWidget(QtWidgets.QLabel(" Opacity "))
        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(5, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setMaximumWidth(140)
        self.opacity_slider.setToolTip("Transparency of the model and results (100 % = opaque)")
        self.opacity_spin = QtWidgets.QSpinBox()           # value typed with the keyboard, linked to the slider
        self.opacity_spin.setRange(5, 100)
        self.opacity_spin.setValue(100)
        self.opacity_spin.setSuffix(" %")
        self.opacity_spin.setToolTip("Opacity of the model and results (5 – 100 %): type a value or use the slider")
        self.opacity_spin.setKeyboardTracking(False)        # applied on Enter / focus loss
        self.opacity_slider.valueChanged.connect(lambda v: self._opacity_changed(v, "slider"))
        self.opacity_spin.valueChanged.connect(lambda v: self._opacity_changed(v, "spin"))
        tb.addWidget(self.opacity_slider)
        tb.addWidget(self.opacity_spin)
        tb.addSeparator()
        self.perf_cb = QtWidgets.QCheckBox("Performance")
        self.perf_cb.setToolTip("Mesh performance mode: only the outer faces of the volume elements are sent to the\n"
                                "display (far fewer cells: smoother rotation of large models). Cuts then show the\n"
                                "skin only (hollow); selections and results are not affected.")
        self.perf_cb.toggled.connect(lambda *_: self._perf_toggled())
        tb.addWidget(self.perf_cb)
        self.outline_cb = QtWidgets.QCheckBox("Outlines")
        self.outline_cb.setChecked(True)
        self.outline_cb.setToolTip("Geometric edges of the parts as dark lines (borders, sharp edges and silhouette of\n"
                                   "smooth surfaces seen from the camera, updated when the view rotates), to tell them\n"
                                   "apart without showing the mesh: untick 'Show mesh edges' (Parts / Results\n"
                                   "tab) to keep the outlines only.")
        tb.addWidget(self.outline_cb)
        self.outline_angle = QtWidgets.QSpinBox()
        self.outline_angle.setRange(5, 89)
        self.outline_angle.setValue(5)
        self.outline_angle.setSuffix("°")
        self.outline_angle.setToolTip("Angle between faces above which an edge is drawn (sharp edge)")
        tb.addWidget(self.outline_angle)
        self.outline_cb.toggled.connect(lambda *_: self._view_changed())
        self.outline_angle.valueChanged.connect(lambda *_: self._view_changed() if self.outline_cb.isChecked() else None)
        self._outline_cache = None
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Cut "))
        # cumulative cutting planes: menu with check boxes (perpendicular to X, Y, Z, given normal), position
        # and side per plane
        self.cut_btn = QtWidgets.QToolButton()
        self.cut_btn.setText("Planes ▾")
        self.cut_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.cut_btn.setToolTip("Cutting planes: several can be active at the same time (each with its position\n"
                                "and side); combination of the planes at the bottom of the menu")
        menu = QtWidgets.QMenu(self.cut_btn)
        self.cut_planes = {}
        for key, lab in (("x", "⟂ X"), ("y", "⟂ Y"), ("z", "⟂ Z"), ("custom", "n =")):
            row = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(row)
            hl.setContentsMargins(6, 2, 6, 2)
            on = QtWidgets.QCheckBox(lab)
            on.setMinimumWidth(52)
            hl.addWidget(on)
            normal = None
            if key == "custom":
                normal = [FloatEdit(v, f"normal {c}") for v, c in ((1.0, "x"), (0.0, "y"), (0.0, "z"))]
                for e in normal:
                    e.setMaximumWidth(48)
                    e.editingFinished.connect(self._view_changed)
                    hl.addWidget(e)
            pos = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            pos.setRange(0, 1000)
            pos.setValue(500)
            pos.setMinimumWidth(160)
            pos.setToolTip("Position of the plane along its normal (within the bounding box)")
            hl.addWidget(pos, 1)
            val = FloatEdit(0.0, "plane position")         # position typed with the keyboard (m), linked to the slider
            val.setMaximumWidth(86)
            val.setToolTip("Position of the plane along its normal (m): type a value and press Enter,\n"
                           "or move the slider")
            hl.addWidget(val)
            hl.addWidget(QtWidgets.QLabel("m"))
            flip = QtWidgets.QCheckBox("Flip")
            flip.setToolTip("Keep the other side of this plane")
            hl.addWidget(flip)
            act = QtWidgets.QWidgetAction(menu)
            act.setDefaultWidget(row)
            menu.addAction(act)
            self.cut_planes[key] = {"on": on, "pos": pos, "label": val, "flip": flip, "normal": normal,
                                    "exact": None, "range": None}
            for sig in (on.toggled, flip.toggled):
                sig.connect(lambda *_: self._view_changed())
            pos.valueChanged.connect(lambda *_, k=key: self._cut_slider(k))
            val.editingFinished.connect(lambda k=key: self._cut_typed(k))
        self.cut_normal = self.cut_planes["custom"]["normal"]
        menu.addSeparator()
        row = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(row)
        hl.setContentsMargins(6, 2, 6, 2)
        hl.addWidget(QtWidgets.QLabel("Several planes (half-space):"))
        self.cut_combine = QtWidgets.QComboBox()
        self.cut_combine.addItem("keep the common side (successive cuts)", "and")
        self.cut_combine.addItem("remove only the common corner (open view)", "or")
        self.cut_combine.setToolTip("Successive cuts: what remains is on the kept side of every plane.\n"
                                    "Common corner: only the region beyond all the planes is removed\n"
                                    "(e.g. X + Y planes: a quarter of the model is cut away to look inside)")
        self.cut_combine.currentIndexChanged.connect(lambda *_: self._view_changed())
        hl.addWidget(self.cut_combine)
        act = QtWidgets.QWidgetAction(menu)
        act.setDefaultWidget(row)
        menu.addAction(act)
        a_none = menu.addAction("No cut (untick all)")
        a_none.triggered.connect(lambda *_: self._cut_clear())
        self.cut_btn.setMenu(menu)
        tb.addWidget(self.cut_btn)
        self.cut_mode = QtWidgets.QComboBox()
        self.cut_mode.addItem("Half-space", "clip")
        self.cut_mode.addItem("Slice (plane only)", "slice")
        self.cut_mode.setToolTip("Half-space: the part on the normal side is removed;\n"
                                 "slice: only the sections by the planes are shown")
        tb.addWidget(self.cut_mode)
        self.cut_label = QtWidgets.QLabel("")
        tb.addWidget(self.cut_label)
        self.cut_whole = QtWidgets.QCheckBox("Whole elements")
        self.cut_whole.setChecked(True)
        self.cut_whole.setToolTip("Cut by whole elements (otherwise: exact cut by the planes)")
        tb.addWidget(self.cut_whole)
        self.cut_show_plane = QtWidgets.QCheckBox("Plane")
        self.cut_show_plane.setToolTip("Show the cutting planes")
        tb.addWidget(self.cut_show_plane)
        for w in (self.cut_mode.currentIndexChanged, self.cut_whole.toggled, self.cut_show_plane.toggled):
            w.connect(lambda *_: self._view_changed())
        self._cut_enable()
        try:
            self.plotter.enable_depth_peeling()            # correct transparency of overlapping surfaces
        except Exception:  # noqa: BLE001
            pass

    def _outline_edges(self, mesh):
        """Geometric edges of each part (boundaries + sharp edges beyond the chosen angle), computed on the surface of
        each part separately: the limits between parts appear. Also returns the surfaces of the parts, for their
        silhouette (view dependent).
        """
        out, surfs = [], []
        try:
            surf = mesh if isinstance(mesh, pv.PolyData) else mesh.extract_surface()
            pid = np.asarray(surf.cell_data["part_id"])
            ang = float(self.outline_angle.value())
            parts = np.unique(pid)
            if parts.size > OUTLINE_PER_PART_MAX:
                # many parts (fragments): the parts have no common node, so the edges of the whole surface are
                # those of each part - a single computation, a single drawn object (instead of splitting the
                # surface and drawing each part); no silhouette (recomputed at each move of the view)
                e = surf.extract_feature_edges(feature_angle=ang, boundary_edges=True, non_manifold_edges=True,
                                               feature_edges=True, manifold_edges=False)
                return ([e] if e.n_cells else []), []
            for k in parts:
                sub = surf.extract_cells(np.nonzero(pid == k)[0]).extract_surface()
                surfs.append(sub)
                e = sub.extract_feature_edges(feature_angle=ang, boundary_edges=True, non_manifold_edges=True,
                                              feature_edges=True, manifold_edges=False)
                if e.n_cells:
                    out.append(e)
        except Exception:  # noqa: BLE001
            return [], surfs
        return out, surfs

    def _add_silhouette(self, surf):
        """Silhouette of the surface seen from the current camera (apparent outline of smooth surfaces: cylinders,
        ogives...), recomputed automatically when the view rotates.
        """
        try:
            try:
                from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette
                from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
            except ImportError:
                from vtk import vtkPolyDataSilhouette, vtkActor, vtkPolyDataMapper
            alg = vtkPolyDataSilhouette()
            alg.SetInputData(surf)
            alg.SetCamera(self.plotter.renderer.GetActiveCamera())
            alg.SetEnableFeatureAngle(False)              # sharp edges: drawn elsewhere
            alg.SetBorderEdges(False)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(alg.GetOutputPort())
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.ScalarVisibilityOff()
            actor = vtkActor()
            actor.SetMapper(mapper)
            oc = th.qcolor("outline")
            actor.GetProperty().SetColor(oc.redF(), oc.greenF(), oc.blueF())
            actor.GetProperty().SetLineWidth(1.6)
            actor.SetPickable(False)
            self.plotter.add_actor(actor, reset_camera=False, pickable=False)
        except Exception:  # noqa: BLE001 (VTK without this filter: edges only)
            pass

    def _draw_outlines(self, mesh, cache_key=None):
        """Draw the outlines (and silhouettes) of the parts of mesh (cached by cache_key)."""
        if not self.outline_cb.isChecked() or mesh is None:
            return
        key = (cache_key, self.outline_angle.value()) if cache_key is not None else None
        if key is not None and self._outline_cache is not None and self._outline_cache[0] == key:
            edges, surfs = self._outline_cache[1]
        else:
            edges, surfs = self._outline_edges(mesh)
            if key is not None:
                self._outline_cache = (key, (edges, surfs))
        for e in edges:
            self.plotter.add_mesh(e, color=th.color("outline"), line_width=1.6, reset_camera=False, pickable=False)
        for sf in surfs:
            self._add_silhouette(sf)

    def _cut_active(self):
        """Keys of the active cutting planes."""
        return [k for k, c in self.cut_planes.items() if c["on"].isChecked()]

    def _cut_clear(self):
        """Disable all the cutting planes."""
        for c in self.cut_planes.values():
            c["on"].blockSignals(True); c["on"].setChecked(False); c["on"].blockSignals(False)
        self._view_changed()

    def _cut_slider(self, key):
        """Slider of a plane moved: the position typed with the keyboard no longer applies."""
        self.cut_planes[key]["exact"] = None
        self._view_changed()

    def _cut_typed(self, key):
        """Position of a plane typed with the keyboard (m): applied exactly, slider placed as close as possible."""
        cp = self.cut_planes[key]
        try:
            v = cp["label"].value()
        except ValueError:
            return
        if cp["exact"] is not None and abs(cp["exact"] - v) <= 1e-15 * max(1.0, abs(v)):
            return
        cp["exact"] = v
        rng = cp.get("range")
        if rng and rng[1] > rng[0]:
            cp["pos"].blockSignals(True)
            cp["pos"].setValue(int(round(1000 * min(max((v - rng[0]) / (rng[1] - rng[0]), 0.0), 1.0))))
            cp["pos"].blockSignals(False)
        if not cp["on"].isChecked():                     # typing a value activates the plane
            cp["on"].blockSignals(True); cp["on"].setChecked(True); cp["on"].blockSignals(False)
        self._view_changed()

    def _cut_enable(self):
        """Enable the cut widgets according to the active planes."""
        act = self._cut_active()
        on = bool(act)
        for w in [self.cut_mode, self.cut_whole, self.cut_show_plane]:
            w.setEnabled(on)
        self.cut_combine.setEnabled(len(act) > 1)
        for k, c in self.cut_planes.items():
            for w in [c["pos"], c["flip"]] + (c["normal"] or []):
                w.setEnabled(c["on"].isChecked())
        names = {"x": "X", "y": "Y", "z": "Z", "custom": "n"}
        self.cut_btn.setText(("Planes: " + "+".join(names[k] for k in act) if act else "Planes") + " ▾")
        if not on:
            self.cut_label.setText("")

    def _view_changed(self):
        """View options changed: refresh the view."""
        self._cut_enable()
        self.refresh_view()

    def _opacity_changed(self, v, origin):
        """Opacity slider and field synchronised (without double refresh)."""
        other = self.opacity_spin if origin == "slider" else self.opacity_slider
        if other.value() != v:
            other.blockSignals(True); other.setValue(int(v)); other.blockSignals(False)
        self._view_changed()

    def view_opacity(self) -> float:
        """Opacity of the view (0 ... 1)."""
        return self.opacity_slider.value() / 100.0

    def _cut_plane(self, points):
        """Active cutting planes: list of (unit normal, origin, reversed side), or None."""
        out, labels = [], []
        pts = np.asarray(points, float)
        if pts.size == 0:
            return None
        c = pts.mean(axis=0)
        for k, cp in self.cut_planes.items():
            if not cp["on"].isChecked():
                continue
            if k == "custom":
                try:
                    n = np.array([e.value() for e in cp["normal"]], float)
                except ValueError:
                    continue
            else:
                n = np.eye(3)["xyz".index(k)]
            if np.linalg.norm(n) == 0:
                continue
            n = n / np.linalg.norm(n)
            proj = pts @ n
            lo, hi = float(proj.min()), float(proj.max())
            cp["range"] = (lo, hi)
            sv = cp["exact"] if cp.get("exact") is not None else lo + (hi - lo) * cp["pos"].value() / 1000.0
            origin = c + (sv - float(c @ n)) * n
            if not cp["label"].hasFocus():               # field being edited: not overwritten
                cp["label"].blockSignals(True); cp["label"].setValue(sv); cp["label"].blockSignals(False)
            labels.append(f"{'XYZ'['xyz'.index(k)] if k != 'custom' else 'n'} = {sv:.4g}")
            out.append((n, origin, cp["flip"].isChecked()))
        self.cut_label.setText("  " + ", ".join(labels) + " m " if labels else "")
        return out or None

    def _apply_cut(self, grid, points=None):
        """Mesh cut by the active planes (cumulated half-spaces or slices); grid unchanged without cut. Returns (mesh,
        planes). points: cloud used to place the planes (default: that of grid).
        """
        planes = self._cut_plane(grid.points if points is None else points)
        if planes is None:
            return grid, None
        try:
            if self.cut_mode.currentData() == "slice":     # union of the sections
                parts = [grid.slice(normal=n, origin=o) for n, o, _ in planes]
                parts = [q for q in parts if q.n_cells]
                if not parts:
                    out = grid.slice(normal=planes[0][0], origin=planes[0][1])
                else:
                    out = parts[0] if len(parts) == 1 else parts[0].merge(parts[1:])
            elif len(planes) == 1:
                n, o, fl = planes[0]
                out = grid.clip(normal=n, origin=o, invert=not fl, crinkle=self.cut_whole.isChecked())
            elif self.cut_whole.isChecked():               # whole elements: cell centres
                cc = np.asarray(grid.cell_centers().points)
                kept = [((cc - o) @ n <= 0) != fl for n, o, fl in planes]
                m = np.logical_and.reduce(kept) if self.cut_combine.currentData() == "and" else np.logical_or.reduce(kept)
                out = grid.extract_cells(np.nonzero(m)[0])
            elif self.cut_combine.currentData() == "and":  # exact successive cuts
                out = grid
                for n, o, fl in planes:
                    out = out.clip(normal=n, origin=o, invert=not fl)
            else:                                           # union of the kept sides: disjoint pieces
                pieces, rest = [], grid
                for n, o, fl in planes:
                    pieces.append(rest.clip(normal=n, origin=o, invert=not fl))
                    rest = rest.clip(normal=n, origin=o, invert=fl)
                pieces = [q for q in pieces if q.n_cells]
                out = pieces[0] if len(pieces) == 1 else (pieces[0].merge(pieces[1:]) if pieces else rest.extract_cells([]))
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Cut failed: {exc}", 8000)
            return grid, None
        return out, planes

    def _draw_cut_plane(self, plane, points):
        """Draw the cutting planes as transparent squares."""
        if plane is None or not self.cut_show_plane.isChecked():
            return
        size = float(np.linalg.norm(np.ptp(np.asarray(points, float), axis=0))) or 1.0
        for n, o, _ in plane:
            try:
                self.plotter.add_mesh(pv.Plane(center=o, direction=n, i_size=1.2 * size, j_size=1.2 * size),
                                      color="#3070c0", opacity=0.15, reset_camera=False, pickable=False)
            except Exception:  # noqa: BLE001
                pass

    def _out_group_sync(self, gk):
        """Group box checked when all its components are."""
        from ..model import OUTPUT_GROUPS
        gcb = self.out_groups.get(gk)
        if gcb is not None:
            gcb.setChecked(all(self.out_checks[k].isChecked() for k in OUTPUT_GROUPS[gk][1]))

    def _out_mode_changed(self):
        """Output mode changed (number of frames or interval)."""
        iv = self.out_mode.currentData() == "interval"
        self.ctrl_fields["n_frames"].setEnabled(not iv)
        self.out_dt.setEnabled(iv)

    def _toggle_parallel(self, on):
        """Toggle the parallel projection."""
        if on:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        self.plotter.render()

    def _toggle_measure(self, on):
        """Toggle the distance measurement mode."""
        if on:
            for a in (self.select_action, self.probe_action):
                if a.isChecked():
                    a.setChecked(False)
        self._measure = []
        self.picker.set_active(on)
        self.statusBar().showMessage("Measure: click a first node, then a second one. Turn the mode off to rotate "
                                     "the view." if on else "Ready")
        self.refresh_view()

    def _node_at(self, rect):
        """Visible node closest to the click (model view), or None."""
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        r = 10
        M = picking.camera_matrix(self.plotter.renderer)
        cand = self._visible_nodes((cx - r, cy - r, cx + r, cy + r), W, H)
        ids = picking.nodes_in_rect(self.mesh.nodes, cand, M, W, H, (cx - r, cy - r, cx + r, cy + r))
        if ids.size == 0:
            return None
        xq, yq, _ = picking.project_to_widget(self.mesh.nodes[ids], M, W, H)
        return int(ids[np.argmin((xq - cx) ** 2 + (yq - cy) ** 2)])

    def _result_node_at(self, rect):
        """Node of the displayed result closest to the clicked point (element under the cursor), or None."""
        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
        except ImportError:
            from vtk import vtkCellPicker
        if getattr(self, "_res_actor", None) is None:
            return None
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(self._res_actor)
        picker.Pick(cx * ratio, (H - cy) * ratio, 0, self.plotter.renderer)
        cid = picker.GetCellId()
        if cid < 0 or cid >= self._shown_cells.size:
            return None
        g = int(self._shown_cells[cid])
        pos = np.array(picker.GetPickPosition(), dtype=float)
        b, loc_e, _, _ = self._elem_location(g)
        conn = self.results.blocks[b][1][loc_e]
        x = self.results.nodes[conn] + self._shown[5] * self.frame.u[conn].astype(float)
        return int(conn[np.argmin(np.linalg.norm(x - pos, axis=1))])

    def _measure_click(self, rect):
        """Click in measurement mode: add a node (model or results view)."""
        in_res = self.tabs.currentIndex() == self.results_tab_index and self.results is not None
        try:
            nd = self._result_node_at(rect) if in_res else (self._node_at(rect) if self.mesh is not None else None)
        except Exception as exc:  # noqa: BLE001
            self.error("Measure", exc)
            return
        if nd is None:
            self.statusBar().showMessage("Measure: no node under the cursor", 5000)
            return
        if len(self._measure) >= 2:
            self._measure = []
        self._measure.append((nd, "results" if in_res else "model"))
        if len(self._measure) == 2 and self._measure[0][1] != self._measure[1][1]:
            self._measure = [self._measure[1]]               # change of view: new measurement
        txt = self._measure_text()
        self.statusBar().showMessage(txt.replace("\n", "   "), 0)
        if len(self._measure) == 2:
            self.log.appendPlainText("Measure: " + txt.replace("\n", " | "))
        self._draw_measure()
        self.plotter.render()

    def _measure_points(self):
        """Displayed positions (deformed at the scale of the view) and real ones (initial + U) of the measured nodes.
        """
        out = []
        for nd, where in self._measure:
            if where == "results" and self.results is not None and getattr(self, "frame", None) is not None:
                x0 = self.results.nodes[nd].astype(float)
                u = self.frame.u[nd].astype(float)
                scale = self._shown[5] if getattr(self, "_shown", None) else 1.0
                out.append((x0 + scale * u, x0 + u, x0))
            elif self.mesh is not None and nd < self.mesh.nnode:
                x = self.mesh.nodes[nd].astype(float)
                out.append((x, x, x))
        return out

    def _measure_text(self):
        """Text of the measurement (distances, components)."""
        pts = self._measure_points()
        if not pts:
            return ""
        nds = [nd + 1 for nd, _ in self._measure]
        if len(pts) == 1:
            x = pts[0][1]
            return f"Node {nds[0]}: ({x[0]:.6g}, {x[1]:.6g}, {x[2]:.6g}) m — click a second node"
        d = pts[1][1] - pts[0][1]
        txt = (f"Nodes {nds[0]} → {nds[1]}: distance {np.linalg.norm(d):.6g} m\n"
               f"dx = {d[0]:.6g}  dy = {d[1]:.6g}  dz = {d[2]:.6g} m")
        if self._measure[0][1] == "results":
            d0 = pts[1][2] - pts[0][2]
            txt += f"\ninitial distance {np.linalg.norm(d0):.6g} m (t = {self.frame.time * 1e6:.4g} µs)"
        return txt

    def _draw_measure(self):
        """Draw the measured points, the line and the text."""
        p = self.plotter
        for nm in ("measure_line", "measure_pts", "measure_text"):
            try:
                p.remove_actor(nm, render=False)
            except Exception:  # noqa: BLE001
                pass
        if not self.measure_action.isChecked() or not self._measure:
            return
        in_res = self.tabs.currentIndex() == self.results_tab_index
        if (self._measure[0][1] == "results") != in_res:
            return
        pts = np.array([q[0] for q in self._measure_points()])
        if pts.size == 0:
            return
        p.add_points(pts, color="#ffcc00", point_size=14, render_points_as_spheres=True, name="measure_pts",
                     reset_camera=False, pickable=False)
        if len(pts) == 2:
            p.add_mesh(pv.Line(pts[0], pts[1]), color="#ffcc00", line_width=3, name="measure_line",
                       reset_camera=False, pickable=False)
        p.add_text(self._measure_text(), position="lower_right", font_size=th.font("info"),
                   color=th.color("text"), name="measure_text")

    def _toggle_probe(self, on):
        """Toggle the probe mode (other picking modes switched off)."""
        if on:
            for a in (self.select_action, self.measure_action, getattr(self, "res_sel_btn", None)):
                if a is not None and a.isChecked():
                    a.setChecked(False)
            if self.results is None:
                self.statusBar().showMessage("Probe: load results first", 6000)
            elif self.tabs.currentIndex() != self.results_tab_index:
                self.tabs.setCurrentIndex(self.results_tab_index)
        self.picker.set_active(on)
        self.statusBar().showMessage("Probe: click on an element of the model. Turn the mode off to rotate the view."
                                     if on else "Ready")

    def _toggle_select(self, on):
        """Toggle the selection mode (on the results in the Results tab)."""
        rb = getattr(self, "res_sel_btn", None)
        if self.tabs.currentIndex() == self.results_tab_index and self.results is not None and rb is not None:
            if rb.isChecked() != bool(on):              # Results view: selection on the results
                rb.setChecked(bool(on))
            return
        if on and getattr(self, "probe_action", None) is not None and self.probe_action.isChecked():
            self.probe_action.setChecked(False)
        if on and getattr(self, "measure_action", None) is not None and self.measure_action.isChecked():
            self.measure_action.setChecked(False)
        if on and self.tabs.currentIndex() == self.results_tab_index:
            self.tabs.setCurrentIndex(self.bc_tab_index)
        self.picker.set_active(on)
        self.statusBar().showMessage(
            "Selection: drag with the left button (Shift = add, Ctrl = remove). "
            "Turn the mode off to rotate the view." if on else "Ready")

    # ======================================================================
    # Help
    # ======================================================================
    TAB_ANCHORS = {"Parts": "parts", "Mesh": "mesh", "Assembly": "assembly", "Materials": "materials",
                   "Interactions": "interactions", "Boundary conditions": "bc", "Initial conditions": "initial",
                   "Loads": "loads", "Sets": "sets", "Job": "job", "Results": "results"}

    def _tab_anchor(self) -> str:
        """Help section of the current tab."""
        return self.TAB_ANCHORS.get(self.tabs.tabText(self.tabs.currentIndex()), "start")

    def show_help(self, anchor="start", parent=None):
        """Open the help window at a section. From a modal dialog the window is its child (usable while the
        dialog is open); otherwise one window is kept for the session."""
        modal = parent if isinstance(parent, QtWidgets.QDialog) and parent.isModal() else None
        if modal is None:
            modal = QtWidgets.QApplication.activeModalWidget()
            if isinstance(modal, helpdoc.HelpDialog):
                modal = None
        if modal is not None:
            dlg = getattr(modal, "_help_window", None)
            if dlg is None:
                dlg = modal._help_window = helpdoc.HelpDialog(modal)
            dlg.show_section(anchor)
            return dlg
        if getattr(self, "_help", None) is None:
            self._help = helpdoc.HelpDialog(self)
        self._help.show_section(anchor)
        return self._help

    def _build_menus(self):
        """Build the menus (File, Edit, View, Tools, Help)."""
        m = self.menuBar().addMenu("&File")
        for txt, fn, sc in [("New case", self.new_case, "Ctrl+N"), ("Open case…", self.open_case, "Ctrl+O"),
                            ("Save case", self.save_case, "Ctrl+S"),
                            ("Save case as…", self.save_case_as, None), (None, None, None),
                            ("Model type (3D / 2D / axisymmetric)…", self.change_model_type, None),
                            ("Convert to 2D axisymmetric…", self.convert_to_axi, None),
                            (None, None, None),
                            ("Replay journal (.rpy)…", self.replay_journal, None),
                            ("Show journal file", self.show_journal, None), (None, None, None),
                            ("Import meshes…", lambda: self._journaled(self.import_files, "File > Import meshes"),
                             "Ctrl+I"),
                            ("Load results…", self.open_results_dialog, None),
                            ("Export to ParaView", self.export_vtk, None),
                            ("Export the meshed model (.inp)…", self.export_inp, None),
                            ("Screenshot…", self.screenshot, None), (None, None, None),
                            ("Quit", self.close, "Ctrl+Q")]:
            if txt is None:
                m.addSeparator(); continue
            a = m.addAction(txt); a.triggered.connect(lambda *_, f=fn: f())
            if sc:
                a.setShortcut(QtGui.QKeySequence(sc))
            if fn == self.convert_to_axi:
                self._axi_action = a
        v = self.menuBar().addMenu("&View")
        for i, (full, _, fn) in enumerate(self._view_actions()):
            a = v.addAction(full)
            a.triggered.connect(lambda *_, f=fn: (f(), self.plotter.render()))
            if i < 7:
                a.setShortcut(QtGui.QKeySequence(f"Ctrl+{i + 1}"))
            if i in (0, 6):
                v.addSeparator()
        v.addAction(self.parallel_action)
        v.addAction(self.dark_action)
        a = v.addAction("Display settings…"); a.triggered.connect(lambda *_: self.display_settings())
        v.addAction(self.measure_action)
        a = v.addAction("Axes"); a.setCheckable(True); a.setChecked(True)
        a.toggled.connect(lambda on: self.plotter.show_axes() if on else self.plotter.hide_axes())
        a = v.addAction("Full screen"); a.setShortcut(QtGui.QKeySequence("F11"))
        a.triggered.connect(lambda *_: self.showMaximized() if self.isFullScreen() else self.showFullScreen())
        hm = self.menuBar().addMenu("&Help")
        a = hm.addAction("Help on the current tab or dialog")
        a.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_F1))
        a.triggered.connect(lambda *_: self.show_help(self._tab_anchor()))
        hm.addSeparator()
        for label, anchor in (("Quick start", "start"), ("Elements and hourglass", "elements"),
                              ("Materials", "materials"), ("Contact and interactions", "interactions"),
                              ("Explicit time integration", "solver"), ("Results", "results"),
                              ("Troubleshooting", "troubleshooting")):
            a = hm.addAction(label)
            a.triggered.connect(lambda *_, an=anchor: self.show_help(an))
        self._help_menu = hm
        s = self.menuBar().addMenu("&Selection")
        s.addAction(self.select_action)
        a = s.addAction("Enable all model items")
        a.setToolTip("Re-enable every disabled part, interaction, BC, initial condition, load and set")
        a.triggered.connect(lambda *_: self.enable_all_items())
        s.addSeparator()
        a = s.addAction("Clear selection")
        a.triggered.connect(lambda *_: self.set_manual_selection(np.zeros(0, dtype=np.int64)))
        a = s.addAction("New BC from selection…"); a.triggered.connect(lambda *_: self._bc_from_sel())
        a = s.addAction("New initial velocity from selection…")
        a.triggered.connect(lambda *_: self._iv_from_sel())

    # ======================================================================
    # Tabs
    # ======================================================================
    def _schedule_fit(self):
        """Schedule a fit of the panel width (once per event loop)."""
        if not getattr(self, "_fit_pending", False):
            self._fit_pending = True
            QtCore.QTimer.singleShot(0, self._fit_panel)

    def _fit_panel(self):
        """Panel of the tabs widened (or narrowed) to the width of the content of the current tab: nothing is cut on
        the right; at most 70 % of the window (3D view kept).
        """
        self._fit_pending = False
        split = getattr(self, "_main_split", None)
        w = self.tabs.currentWidget()
        if split is None or w is None:
            return
        inner = w.widget() if isinstance(w, QtWidgets.QScrollArea) else w
        if inner is None:
            return
        need = inner.sizeHint().width()
        if isinstance(w, QtWidgets.QScrollArea):
            need += 2 * w.frameWidth() + self.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent)
        need += self.tabs.tabBar().sizeHint().width() + 8
        sizes = split.sizes()
        total = sum(sizes)
        if total <= 0:
            return
        left = int(min(max(need, self.tabs.minimumWidth(), self._user_left), 0.7 * total))
        if abs(left - sizes[0]) > 2:
            split.setSizes([left, total - left])

    def _scroll(self, widget, title):
        """Scroll area containing widget, with a title."""
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(widget)
        self.tabs.addTab(sa, title)
        return self.tabs.count() - 1

    def _buttons(self, lay, items):
        """Row of push buttons [(text, function)] added to lay."""
        row = QtWidgets.QHBoxLayout()
        for txt, fn in items:
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda *_, f=fn: f())
            row.addWidget(b)
        lay.addLayout(row)

    def _build_parts_tab(self):
        """Parts tab: table of the parts and their actions."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "parts", "Parts: geometry, mesh and options of each body"))
        lay.addWidget(QtWidgets.QLabel("Each part has its own mesh and material. Several meshes gathered "
                                       "in the same part are merged (coincident nodes)."))
        self.parts_table = no_edit_table(["Name", "Material", "Elements", "Nodes", "Volume (m³)", "Mass (kg)", "Position",
                                          "Sources"],
                                         multi=True)
        lay.addWidget(self.parts_table)
        self._buttons(lay, [("Add geometry…", self._part_add_geometry),
                            ("Import files…", self.import_files)])
        self._buttons(lay, [("Edit…", self._part_edit), ("Delete", self._part_delete),
                            ("Merge selection", self._part_merge)])
        self._buttons(lay, [("Material of the selected parts…", self._part_material)])
        lay.addWidget(QtWidgets.QLabel("<small>Multiple selection: Ctrl / Shift + click, Ctrl + A to select all."
                                       "</small>"))
        self._buttons(lay, [("Composite laminate from a part…", self._part_composite)])
        self._3d_only = [b_ for b_ in w.findChildren(QtWidgets.QPushButton)
                         if b_.text().startswith("Composite laminate")]
        self.parts_table.doubleClicked.connect(lambda *_: self._part_edit())
        # features of the sketched part: construction planes, pockets
        lay.addWidget(hline())
        lay.addWidget(QtWidgets.QLabel("<b>Features</b> of the selected sketched part (double-click to edit):"))
        self._buttons(lay, [("Pocket (cut)…", self._feat_new_cut), ("Datum plane…", self._feat_new_datum)])
        self.feat_list = QtWidgets.QListWidget()
        self.feat_list.setMaximumHeight(150)
        self.feat_list.setToolTip("Datum planes and pockets of the part, in order: each pocket removes material from\n"
                                  "the extruded / revolved volume (sketch on a principal plane, a datum plane or a face)")
        self.feat_list.doubleClicked.connect(lambda *_: self._feat_edit())
        lay.addWidget(self.feat_list)
        self._feat_items = []
        self._buttons(lay, [("Edit feature…", self._feat_edit), ("Suppress / resume", self._feat_toggle),
                            ("Delete feature", self._feat_delete)])
        self.show_datums_cb = QtWidgets.QCheckBox("Show the datum planes in the 3D view")
        self.show_datums_cb.setChecked(True)
        self.show_datums_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_datums_cb)
        self.parts_table.itemSelectionChanged.connect(lambda *_: self._feat_fill())
        self.mass_info = QtWidgets.QLabel("")
        lay.addWidget(self.mass_info)
        lay.addWidget(QtWidgets.QLabel("Mesh, element formulation (SPH), hourglass, distortion, erosion and "
                                       "phase-field damage: Mesh tab."))
        lay.addWidget(hline())
        self.show_axes_cb = QtWidgets.QCheckBox("Show material axes at the nodes (axis 1 red, 2 green, 3 blue)")
        self.show_axes_cb.setToolTip("Material axes of the parts whose orientation is defined per element (plies "
                                     "of a laminate): arrows at every node of every ply")
        self.show_axes_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_axes_cb)
        lay.addStretch()
        self.parts_tab_index = self._scroll(w, "Parts")

    def _build_mesh_tab(self):
        """Mesh tab: meshing of the parts (elements, type, divisions) and element settings (finite element / SPH
        formulation, hourglass, distortion, geometric erosion, phase-field damage).
        """
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "mesh", "Mesh generation, quality analysis, material orientation"))
        lay.addWidget(QtWidgets.QLabel("Mesh and element settings of each part (double-click a row to edit)."))
        self.mesh_table = no_edit_table(["Part", "Elements", "Nodes", "Mesh", "Formulation", "Controls",
                                         "Phase-field"], multi=True)
        lay.addWidget(self.mesh_table)
        self._buttons(lay, [("Edit mesh…", self._mesh_edit),
                            ("Element controls of the selection…", self._part_controls)])
        self.show_seeds_cb = QtWidgets.QCheckBox("Show the mesh seeds of the lines (red: line seeds, yellow: element "
                                                 "size / divisions)")
        self.show_seeds_cb.setChecked(True)
        self.show_seeds_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_seeds_cb)
        self._buttons(lay, [("Mesh selected parts", lambda: self._mesh_set(True)),
                            ("Mesh all parts", lambda: self._mesh_set(True, every=True)),
                            ("Delete mesh (geometry only)", lambda: self._mesh_set(False))])
        self._buttons(lay, [("Regenerate mesh", lambda: self.regenerate_mesh()),
                            ("Batch meshing…", self._batch_mesh)])
        lay.addWidget(hline())
        self.show_overlap_cb = QtWidgets.QCheckBox("Show the mesh overlaps between parts (elements in red)")
        self.show_overlap_cb.setToolTip("Elements of a part with a node inside the volume of another part (computed in\n"
                                        "the background; touching surfaces are not overlaps)")
        self.show_overlap_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_overlap_cb)
        self.overlap_info = QtWidgets.QLabel("")
        self.overlap_info.setWordWrap(True)
        lay.addWidget(self.overlap_info)
        self._buttons(lay, [("Analyze mesh of the selected parts…", self._analyze_mesh)])
        self._buttons(lay, [("Generate material orientation", self._gen_orientation),
                            ("Remove orientation", self._del_orientation)])
        self.show_skel_cb = QtWidgets.QCheckBox("Show the skeleton lines and the material axes (1 red, 2 green, "
                                                "3 blue)")
        self.show_skel_cb.setToolTip(
            "Generate material orientation: a skeleton line is computed at the barycentre of the sections of the\n"
            "selected parts (cyan line). For each element, axis 1 follows the nearest segment of the line, axis 3\n"
            "points from the segment towards the element (perpendicular to axis 1, in the plane of the segment and\n"
            "the element), axis 2 completes the orthonormal frame. Used by orthotropic / anisotropic materials.")
        self.show_skel_cb.setChecked(True)
        self.show_skel_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_skel_cb)
        self.mesh_table.doubleClicked.connect(lambda *_: self._mesh_edit())
        self.mesh_info = QtWidgets.QLabel("—")
        self.mesh_info.setWordWrap(True)
        lay.addWidget(self.mesh_info)
        lay.addWidget(hline())
        self.show_edges_cb = QtWidgets.QCheckBox("Show mesh edges")
        self.show_edges_cb.setChecked(True)
        self.show_edges_cb.toggled.connect(lambda *_: self.refresh_view())
        lay.addWidget(self.show_edges_cb)
        lay.addStretch()
        self.mesh_tab_index = self._scroll(w, "Mesh")

    def _build_assembly_tab(self):
        """Assembly tab: transformations of the parts and positioning tools."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "assembly", "Exact positioning of the parts"))
        f = QtWidgets.QFormLayout()
        self.asm_move = QtWidgets.QComboBox()
        self.asm_ref = QtWidgets.QComboBox()
        f.addRow("Part to move", self.asm_move)
        f.addRow("Reference part", self.asm_ref)
        lay.addLayout(f)

        box = QtWidgets.QGroupBox("Points (click in the 3D view: nearest node)")
        g = QtWidgets.QGridLayout(box)
        self.pt = {}
        for r, key in enumerate("AB"):
            fields = [FloatEdit(0.0, f"{key}{c}") for c in "xyz"]
            self.pt[key] = fields
            g.addWidget(QtWidgets.QLabel(f"{key}"), r, 0)
            for j, e in enumerate(fields):
                g.addWidget(e, r, 1 + j)
            b = QtWidgets.QPushButton("Pick…")
            b.clicked.connect(lambda *_, k=key: self._start_pick(k))
            g.addWidget(b, r, 4)
        self.asm_measure = QtWidgets.QLabel("Distance A–B: —")
        g.addWidget(self.asm_measure, 2, 0, 1, 5)
        lay.addWidget(box)

        box = QtWidgets.QGroupBox("Translation")
        g = QtWidgets.QFormLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.asm_vec = [FloatEdit(0.0, f"d{c}") for c in "xyz"]
        for e in self.asm_vec:
            row.addWidget(e)
        b = QtWidgets.QPushButton("Apply"); b.clicked.connect(lambda *_: self._asm_apply("vector"))
        row.addWidget(b)
        g.addRow("Vector (m)", row)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Bring A onto B"); b.clicked.connect(lambda *_: self._asm_apply("a_to_b"))
        row.addWidget(b)
        self.asm_dist = FloatEdit(0.0, "distance")
        row.addWidget(QtWidgets.QLabel("d (m)")); row.addWidget(self.asm_dist)
        b = QtWidgets.QPushButton("Move by d along A→B"); b.clicked.connect(lambda *_: self._asm_apply("along_ab"))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Put A at d from B"); b.clicked.connect(lambda *_: self._asm_apply("a_at_d"))
        row.addWidget(b)
        g.addRow(row)
        lay.addWidget(box)

        box = QtWidgets.QGroupBox("Rotation")
        g = QtWidgets.QHBoxLayout(box)
        self.asm_axis = QtWidgets.QComboBox()
        self.asm_axis.addItems(["X through A", "Y through A", "Z through A", "Axis A→B"])
        self.asm_angle = FloatEdit(90.0, "angle")
        g.addWidget(self.asm_axis); g.addWidget(QtWidgets.QLabel("angle (°)")); g.addWidget(self.asm_angle)
        b = QtWidgets.QPushButton("Apply"); b.clicked.connect(lambda *_: self._asm_apply("rotate"))
        g.addWidget(b)
        lay.addWidget(box)

        box = QtWidgets.QGroupBox("Face to face (faces = nodes selected with the rectangle)")
        g = QtWidgets.QFormLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.face_ids = {"move": np.zeros(0, np.int64), "ref": np.zeros(0, np.int64)}
        self.face_lbl = {}
        for key, txt in (("move", "Moving face"), ("ref", "Reference face")):
            b = QtWidgets.QPushButton(f"{txt} ← selection")
            b.clicked.connect(lambda *_, k=key: self._take_face(k))
            lbl = QtWidgets.QLabel("—")
            self.face_lbl[key] = lbl
            row.addWidget(b); row.addWidget(lbl)
        g.addRow(row)
        row = QtWidgets.QHBoxLayout()
        self.asm_offset = FloatEdit(0.0, "offset")
        self.asm_opposed = QtWidgets.QCheckBox("Opposite normals"); self.asm_opposed.setChecked(True)
        self.asm_center = QtWidgets.QCheckBox("Centre"); self.asm_center.setChecked(True)
        row.addWidget(QtWidgets.QLabel("Gap (m)")); row.addWidget(self.asm_offset)
        row.addWidget(self.asm_opposed); row.addWidget(self.asm_center)
        b = QtWidgets.QPushButton("Apply"); b.clicked.connect(lambda *_: self._asm_apply("mate"))
        row.addWidget(b)
        g.addRow(row)
        self.face_angle = QtWidgets.QLabel("Angle between faces: —")
        g.addRow(self.face_angle)
        lay.addWidget(box)

        box = QtWidgets.QGroupBox("Snap (translate until contact with the reference part)")
        g = QtWidgets.QHBoxLayout(box)
        self.asm_dir = QtWidgets.QComboBox()
        self.asm_dir.addItems(["−Z", "+Z", "−X", "+X", "−Y", "+Y", "A→B"])
        self.asm_clear = FloatEdit(0.0, "gap")
        g.addWidget(QtWidgets.QLabel("Direction")); g.addWidget(self.asm_dir)
        g.addWidget(QtWidgets.QLabel("gap (m)")); g.addWidget(self.asm_clear)
        b = QtWidgets.QPushButton("Snap"); b.clicked.connect(lambda *_: self._asm_apply("contact"))
        g.addWidget(b)
        lay.addWidget(box)

        box = QtWidgets.QGroupBox("Part transformations")
        v = QtWidgets.QVBoxLayout(box)
        self.asm_list = QtWidgets.QListWidget()
        self.asm_list.setMaximumHeight(110)
        v.addWidget(self.asm_list)
        self._buttons(v, [("Undo last", self._asm_undo), ("Reset position", self._asm_reset),
                          ("Check interpenetrations", self._asm_check)])
        lay.addWidget(box)
        lay.addStretch()
        self.asm_move.currentIndexChanged.connect(lambda *_: (self._asm_fill_list(), self.refresh_view()))
        for k in "AB":
            for e in self.pt[k]:
                e.editingFinished.connect(lambda *_: (self._asm_update_measure(), self.refresh_view()))
        self._pick_target = None
        self.asm_tab_index = self._scroll(w, "Assembly")

    # --- assembly: tools --------------------------------------------------------
    def _asm_parts_fill(self):
        """Fill the part combos of the assembly tools."""
        names = [p["name"] for p in self.case["parts"]]
        for cb in (self.asm_move, self.asm_ref):
            cur = cb.currentText()
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(names)
            if cur in names:
                cb.setCurrentText(cur)
            cb.blockSignals(False)
        if self.asm_ref.currentText() == self.asm_move.currentText() and len(names) > 1:
            self.asm_ref.setCurrentIndex(1 if self.asm_move.currentIndex() == 0 else 0)
        self._asm_fill_list()

    def _asm_part(self):
        """Part dict chosen as the moving part."""
        name = self.asm_move.currentText()
        for p in self.case["parts"]:
            if p["name"] == name:
                return p
        return None

    def _asm_fill_list(self):
        """List of the transformations of the moving part."""
        self.asm_list.clear()
        p = self._asm_part()
        if p is not None:
            for tr in p.get("transforms", []):
                self.asm_list.addItem(asm.describe(tr))

    def _point(self, key):
        """Point of the field group key (m)."""
        return np.array([e.value() for e in self.pt[key]])

    def _asm_update_measure(self):
        """Distance A-B shown."""
        try:
            d = np.linalg.norm(self._point("B") - self._point("A"))
            self.asm_measure.setText(f"Distance A–B: {d:.6g} m")
        except ValueError:
            pass

    def _start_pick(self, key):
        """Start picking a node (point A / B) or a face in the 3D view."""
        if self.mesh is None:
            return
        self._pick_target = key
        self._pick_prev = self.select_action.isChecked()
        self.picker.set_active(True)
        self.statusBar().showMessage(f"Click on a node in the 3D view to define point {key}")

    def _finish_pick(self, rect):
        """Pick finished: point, face or edge stored."""
        key, self._pick_target = self._pick_target, None
        if key == "edge":
            self._finish_edge_pick(rect)
            return
        if key == "surface":
            self._finish_surface_pick(rect)
            return
        if not self._pick_prev:
            self.picker.set_active(False)
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        r = 10
        try:
            M = picking.camera_matrix(self.plotter.renderer)
            cand = self._visible_nodes((cx - r, cy - r, cx + r, cy + r), W, H)
            ids = picking.nodes_in_rect(self.mesh.nodes, cand, M, W, H, (cx - r, cy - r, cx + r, cy + r))
            if ids.size == 0:
                self.statusBar().showMessage("No node under the cursor", 5000)
                return
            xq, yq, _ = picking.project_to_widget(self.mesh.nodes[ids], M, W, H)
            nd = ids[np.argmin((xq - cx) ** 2 + (yq - cy) ** 2)]
        except Exception as exc:  # noqa: BLE001
            self.error("Point selection", exc)
            return
        for e, v in zip(self.pt[key], self.mesh.nodes[nd]):
            e.setValue(v)
        self._asm_update_measure()
        self.statusBar().showMessage(f"Point {key} = node {nd}", 5000)
        self.refresh_view()

    def _take_face(self, key):
        """Take the face of the part as the nodes of the current selection."""
        part = self.asm_move.currentText() if key == "move" else self.asm_ref.currentText()
        if self.mesh is None or part not in self.mesh.part_ranges:
            return
        a, b = self.mesh.part_ranges[part]
        ids = self.manual_sel[(self.manual_sel >= a) & (self.manual_sel < b)]
        if ids.size < 3:
            self.error("Face", f"select at least 3 nodes of the face of '{part}' with the rectangle")
            return
        self.face_ids[key] = ids
        self.face_lbl[key].setText(f"{ids.size} nodes ({part})")
        self._asm_update_face_angle()
        self.refresh_view()

    def _face(self, key):
        """(nodes of the face, centre of the part) for the face key."""
        part = self.asm_move.currentText() if key == "move" else self.asm_ref.currentText()
        a, b = self.mesh.part_ranges[part]
        ids = self.face_ids[key]
        if ids.size < 3 or ids.min() < a or ids.max() >= b:
            raise ValueError("face not defined (or on another part): use '← selection'")
        return self.mesh.nodes[ids], self.mesh.nodes[a:b].mean(axis=0)

    def _asm_update_face_angle(self):
        """Angle between the moving face and the fixed face shown."""
        try:
            _, n1 = asm.fit_plane(*self._face("move"))
            _, n2 = asm.fit_plane(*self._face("ref"))
            self.face_angle.setText(f"Angle between the face normals: {asm.angle_between(n1, n2):.4g}°")
        except (ValueError, KeyError):
            self.face_angle.setText("Angle between faces: —")

    def _asm_apply(self, kind):
        """Apply a positioning tool (translation, point to point, face to face, contact, rotation...)."""
        part = self._asm_part()
        if part is None or self.mesh is None:
            return
        try:
            A, B = self._point("A"), self._point("B")
            if kind == "vector":
                ops = asm.translate([e.value() for e in self.asm_vec])
            elif kind == "a_to_b":
                ops = asm.point_to_point(A, B)
            elif kind == "along_ab":
                ops = asm.along(B - A, self.asm_dist.value())
            elif kind == "a_at_d":
                ops = asm.point_at_distance(A, B, self.asm_dist.value())
            elif kind == "rotate":
                i = self.asm_axis.currentIndex()
                axis = [np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], B - A][i]
                ops = asm.rotate(A, axis, self.asm_angle.value())
            elif kind == "mate":
                pm, cm = self._face("move")
                pr, cr = self._face("ref")
                ops = asm.face_to_face(pm, cm, pr, cr, offset=self.asm_offset.value(),
                                       opposed=self.asm_opposed.isChecked(), center=self.asm_center.isChecked())
            elif kind == "contact":
                ref = self.asm_ref.currentText()
                if ref == part["name"]:
                    raise ValueError("choose a different reference part")
                dirs = {"−Z": [0, 0, -1], "+Z": [0, 0, 1], "−X": [-1, 0, 0], "+X": [1, 0, 0],
                        "−Y": [0, -1, 0], "+Y": [0, 1, 0]}
                d = dirs.get(self.asm_dir.currentText(), B - A)
                from ..interactions import exterior_triangles
                tm = exterior_triangles(part_blocks(self.mesh, part["name"]))
                tr = exterior_triangles(part_blocks(self.mesh, ref))
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    ops = asm.bring_into_contact(self.mesh.nodes, tm, tr, d, self.asm_clear.value())
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            else:
                return
        except Exception as exc:  # noqa: BLE001
            self.error("Assembly", exc)
            return
        part.setdefault("transforms", []).extend(ops)
        self._after_transform()

    def _after_transform(self):
        """Transformation applied: mesh regenerated, list refreshed."""
        if self.regenerate_mesh():
            self._asm_fill_list()
            self._asm_update_face_angle()

    def _asm_undo(self):
        """Undo the last transformation of the moving part."""
        part = self._asm_part()
        if part and part.get("transforms"):
            part["transforms"].pop()
            self._after_transform()

    def _asm_reset(self):
        """Remove all the transformations of the moving part."""
        part = self._asm_part()
        if part and part.get("transforms"):
            part["transforms"] = []
            self._after_transform()

    def _asm_check(self):
        """Check the initial interpenetrations of the contacts."""
        if self.mesh is None:
            return
        names = self.mesh.part_names
        pairs = [(a, b) for a in names for b in names if a != b]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            ov = check_overlaps(self.case, self.mesh, pairs)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not ov:
            QtWidgets.QMessageBox.information(self, "Interpenetrations", "No interpenetration between parts.")
            return
        lines = [f"• {n} node(s) of '{s_}' inside '{m_}', max depth {d:.4g} m (mean edge {h:.3g} m)"
                 for m_, s_, n, d, h in ov]
        QtWidgets.QMessageBox.warning(self, "Interpenetrations", "\n".join(lines))

    def _draw_assembly_markers(self):
        """Draw the picked points and faces of the assembly tools."""
        if self.tabs.currentIndex() != self.asm_tab_index or self.mesh is None:
            return
        p = self.plotter
        names = self.mesh.part_names
        mv = self.asm_move.currentText()
        if mv in names:
            pid = np.asarray(self.surf.cell_data["part_id"])
            sub = self.surf.extract_cells(np.nonzero(pid == names.index(mv))[0])
            p.add_mesh(sub, color="#2a9d8f", opacity=0.35, reset_camera=False, pickable=False)
        for key, col in (("A", "#e63946"), ("B", "#1d3557")):
            try:
                pt = self._point(key)
            except ValueError:
                continue
            p.add_points(pt[None], color=col, point_size=16, render_points_as_spheres=True,
                         reset_camera=False, pickable=False)
        for key, col in (("move", "#f4a261"), ("ref", "#8338ec")):
            ids = self.face_ids.get(key, np.zeros(0, np.int64))
            if ids.size and ids.max() < self.mesh.nnode:
                p.add_points(self.mesh.nodes[ids], color=col, point_size=9, render_points_as_spheres=True,
                             reset_camera=False, pickable=False)

    def _build_material_tab(self):
        """Materials tab: list of the materials and material editor."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(helpdoc.header_row(self.show_help, "materials", "Material = modules (elasticity × hardening × rate × temperature × EOS × failure)"))
        self.mat_list = QtWidgets.QListWidget()
        self.mat_list.setMaximumWidth(190)
        self.mat_list.setMaximumWidth(230)
        left.addWidget(QtWidgets.QLabel("Case materials"))
        left.addWidget(self.mat_list)
        for txt, fn in [("New", self._mat_new), ("Duplicate", self._mat_dup),
                        ("Rename…", self._mat_rename), ("Delete", self._mat_del)]:
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f=fn: f()); left.addWidget(b)
        left.addWidget(hline())
        left.addWidget(QtWidgets.QLabel("Persistent library"))
        for txt, fn in [("From library…", self._mat_from_library),
                        ("Save to library…", self._mat_to_library)]:
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f=fn: f()); left.addWidget(b)
        self.mat_used = QtWidgets.QLabel()
        self.mat_used.setWordWrap(True)
        self.mat_used.setMaximumWidth(230)
        left.addWidget(self.mat_used)
        left.addStretch()
        lay.addLayout(left)
        right = QtWidgets.QVBoxLayout()
        self.mat_editor = MaterialEditor()
        right.addWidget(self.mat_editor)
        right.addWidget(QtWidgets.QLabel(
            "σy = H(εp, p, D) · R(ε̇p) · Θ(T)   —   Johnson-Cook = Ludwik + JC rate + JC softening "
            "+ adiabatic heating.\nFailure: the element is deleted (eroded) as soon as the criterion is reached "
            "(Johnson-Cook: D = Σ Δεp / εf ≥ 1).\nPresets come from the literature or are indicative: "
            "check them for your grade."))
        lay.addLayout(right, 1)
        self.mat_list.currentRowChanged.connect(self._mat_selected)
        self.mat_tab_index = self._scroll(w, "Materials")

    def _build_bc_tab(self):
        """Boundary conditions tab."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "bc", "Fixed, symmetry, imposed velocity / displacement, rigid couplings"))
        lay.addWidget(QtWidgets.QLabel("Encastre, pinned, symmetries, prescribed velocities."))
        self.bc_table = no_edit_table(["Name", "Type", "Nodes", "Directions", "Value (m/s)", "Selection"])
        lay.addWidget(self.bc_table)
        self._buttons(lay, [("Add…", self._bc_add), ("From mouse selection…", self._bc_from_sel)])
        self._buttons(lay, [("Edit…", self._bc_edit), ("Delete", self._bc_del)])
        self.bc_table.doubleClicked.connect(lambda *_: self._bc_edit())
        self.bc_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        self.bc_tab_index = self._scroll(w, "Boundary conditions")

    def _build_velocity_tab(self):
        """Initial conditions tab (velocities, temperatures)."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "initial", "Initial velocities and temperatures"))
        lay.addWidget(QtWidgets.QLabel("Initial velocities (applied in order, the last one wins)."))
        self.iv_table = no_edit_table(["Name", "Nodes", "Vx", "Vy", "Vz", "Selection"])
        lay.addWidget(self.iv_table)
        self._buttons(lay, [("Add…", self._iv_add), ("From mouse selection…", self._iv_from_sel)])
        self._buttons(lay, [("Edit…", self._iv_edit), ("Delete", self._iv_del)])
        self.iv_table.doubleClicked.connect(lambda *_: self._iv_edit())
        self.iv_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        lay.addWidget(hline())
        lay.addWidget(QtWidgets.QLabel("Initial temperatures (K); if not defined: material T0."))
        self.temp_table = no_edit_table(["Name", "Nodes", "T (K)", "Selection"])
        lay.addWidget(self.temp_table)
        self._buttons(lay, [("Add…", lambda: self._temp_edit(None)),
                            ("From mouse selection…", self._temp_from_sel)])
        self._buttons(lay, [("Edit…", lambda: self._temp_edit(self.temp_table.currentRow())),
                            ("Delete", self._temp_del)])
        self.temp_table.doubleClicked.connect(lambda *_: self._temp_edit(self.temp_table.currentRow()))
        self.temp_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        self.iv_tab_index = self._scroll(w, "Initial conditions")

    def _build_loads_tab(self):
        """Loads and amplitudes tab."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "loads", "Pressures, forces, spatial and time amplitudes"))
        lay.addWidget(QtWidgets.QLabel("Loads: concentrated forces, moments, pressures, surface tractions, gravity;\n"
                                       "value × amplitude a(t) (constant 1 if no amplitude)."))
        self.load_table = no_edit_table(["Name", "Type", "Value", "Amplitude", "Support"])
        lay.addWidget(self.load_table)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Load type"))
        self.load_kind = QtWidgets.QComboBox()
        for k, lab in LOAD_TYPES:
            self.load_kind.addItem(lab, k)
        self.load_kind.setCurrentIndex(max(self.load_kind.findData("pressure"), 0))
        row.addWidget(self.load_kind, 1)
        lay.addLayout(row)
        self._buttons(lay, [("Create…", self._load_add),
                            ("Create on mouse selection…", lambda: self._load_from_sel(self.load_kind.currentData()))])
        self.load_pick_btn = QtWidgets.QPushButton("Surface: click on it in the 3D view…")
        self.load_pick_btn.clicked.connect(lambda *_: self._load_pick_surface())
        lay.addWidget(self.load_pick_btn)
        self.load_kind.currentIndexChanged.connect(
            lambda *_: self.load_pick_btn.setEnabled(self.load_kind.currentData() in ("pressure", "traction")))
        self._buttons(lay, [("Edit…", self._load_edit), ("Delete", self._load_del)])
        self.load_table.doubleClicked.connect(lambda *_: self._load_edit())
        self.load_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        lay.addWidget(QtWidgets.QLabel(
            "<i>Pressure / traction by click: click a node of the surface; neighbouring faces are added as long as "
            "the angle between adjacent faces stays below the chosen angle (sharp edges = boundaries).</i>"))
        lay.addWidget(hline())
        lay.addWidget(QtWidgets.QLabel("Time amplitudes"))
        self.amp_table = no_edit_table(["Name", "Definition"])
        lay.addWidget(self.amp_table)
        self._buttons(lay, [("Add…", lambda: self._amp_edit(None)),
                            ("Edit…", lambda: self._amp_edit(self.amp_table.currentRow())),
                            ("Delete", self._amp_del)])
        self.amp_table.doubleClicked.connect(lambda *_: self._amp_edit(self.amp_table.currentRow()))
        lay.addStretch()
        self.loads_tab_index = self._scroll(w, "Loads")

    def _build_sets_tab(self):
        """Sets tab."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "sets", "Node / element sets for histories and outputs"))
        lay.addWidget(QtWidgets.QLabel("Node and element sets: time histories and CSV / TXT export\n"
                                       "in the Results tab ('Set histories…'). A set can have its own output\n"
                                       "interval (finer than the field frames). Sets can also be created\n"
                                       "from the results (Results tab, 'Create set from results…')."))
        self.set_table = no_edit_table(["Name", "Type", "Entities", "History output", "Definition"])
        lay.addWidget(self.set_table)
        self._buttons(lay, [("Node set from mouse selection…", lambda: self._set_from_sel("node")),
                            ("Element set from mouse selection…", lambda: self._set_from_sel("element"))])
        self._buttons(lay, [("Add…", lambda: self._set_edit(None)),
                            ("Edit…", lambda: self._set_edit(self.set_table.currentRow())),
                            ("Delete", self._set_del)])
        self.set_table.doubleClicked.connect(lambda *_: self._set_edit(self.set_table.currentRow()))
        self.set_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        lay.addStretch()
        self.sets_tab_index = self._scroll(w, "Sets")

    def _build_interactions_tab(self):
        """Interactions tab (interactions and interaction properties)."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "interactions", "Contact, tie and cohesive interfaces between parts"))
        lay.addWidget(QtWidgets.QLabel(
            "Interactions between parts: Tie constraint (bonding) or contact (hard or penalty normal,\n"
            "Coulomb friction). Surfaces = exterior faces of the parts."))
        self.int_table = no_edit_table(["Name", "Type", "Master", "Slave", "Parameters"], multi=True)
        lay.addWidget(self.int_table)
        self._buttons(lay, [("Add Tie constraint…", lambda: self._int_add("tie")),
                            ("Add contact…", lambda: self._int_add("contact"))])
        self._buttons(lay, [("Add cohesive interface (delamination)…", lambda: self._int_add("cohesive")),
                            ("Add general contact…", lambda: self._int_add("general"))])
        self._buttons(lay, [("Edit…", self._int_edit), ("Delete selection", self._int_del)])
        lay.addWidget(QtWidgets.QLabel("<small>Multiple selection: Ctrl / Shift + click, Ctrl + A to select all. Untick to disable."
                                       "<br>Edit with several interactions selected: the behaviour (law, property) of "
                                       "the edited one is applied to all of the same kind.</small>"))
        self.int_table.doubleClicked.connect(lambda *_: self._int_edit())
        self.int_table.itemSelectionChanged.connect(lambda *_: self.refresh_view())
        lay.addWidget(QtWidgets.QLabel(
            "<i>Hard contact: penetration is removed at every step (predictor-corrector).<br>"
            "Avoid initial overlaps between parts in contact.<br>"
            "Tie: slave nodes within the tolerance of the master surface.</i>"))
        lay.addWidget(hline())
        lay.addWidget(QtWidgets.QLabel(
            "<b>Interaction properties</b> (like *Surface Interaction): named sets of contact or cohesive\n"
            "parameters shared by several interactions; editing a property updates all its interactions."))
        self.prop_table = no_edit_table(["Name", "Kind", "Parameters", "Used by"], multi=True)
        self.prop_table.setMaximumHeight(200)
        lay.addWidget(self.prop_table)
        self._buttons(lay, [("New contact property…", lambda: self._prop_add("contact")),
                            ("New cohesive property…", lambda: self._prop_add("cohesive"))])
        self._buttons(lay, [("Edit…", self._prop_edit), ("Delete", self._prop_del),
                            ("Property from the selected interaction…", self._prop_from_int)])
        self._buttons(lay, [("Assign to the selected interactions…", self._prop_assign),
                            ("Detach the selected interactions", self._prop_detach)])
        self.prop_table.doubleClicked.connect(lambda *_: self._prop_edit())
        lay.addStretch()
        self.int_tab_index = self._scroll(w, "Interactions")

    def _build_run_tab(self):
        """Run tab: control of the computation, outputs, launch and log."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "job", "Time integration, outputs and run control"))
        f = QtWidgets.QFormLayout()
        self.ctrl_fields = {
            "t_end": FloatEdit(80e-6, "end time"),
            "n_frames": QtWidgets.QSpinBox(),
            "dt_scale": FloatEdit(0.9, "time step factor"),
            "hourglass": FloatEdit(0.1, "viscous hourglass coefficient"),
            "hourglass_stiffness": FloatEdit(0.05, "stiffness hourglass coefficient"),
            "bv1": FloatEdit(0.06, "linear viscosity"),
            "bv2": FloatEdit(1.2, "quadratic viscosity"),
            "threads": QtWidgets.QSpinBox(),
        }
        self.ctrl_fields["n_frames"].setRange(1, 10000)
        self.ctrl_fields["threads"].setRange(0, 512)
        self.ctrl_fields["threads"].setSpecialValueText("all cores")
        labels = {"t_end": "End time (s)", "n_frames": "Number of outputs", "dt_scale": "Critical time step factor",
                  "hourglass": "    viscous coefficient qv", "hourglass_stiffness": "    stiffness coefficient qs",
                  "bv1": "Linear bulk viscosity (elements)",
                  "bv2": "Quadratic bulk viscosity (elements)", "threads": "OpenMP threads"}
        _bv = ("Bulk viscosity of the finite elements (C3D8R, C3D4) of all the parts: pressure\n"
               "q = −b1 ρ c l tr(D) + ρ (b2 l min(tr(D), 0))² added to the pressure (linear term: always,\n"
               "damps ringing; quadratic term: compression only, spreads shocks over a few elements;\n"
               "usual defaults b1 = 0.06, b2 = 1.2). SPH particles do not use it:\n"
               "they have their own artificial viscosity α / β (Part window).")
        self.ctrl_fields["bv1"].setToolTip(_bv)
        self.ctrl_fields["bv2"].setToolTip(_bv)
        self.hg_type = QtWidgets.QComboBox()
        for k, (_, lab) in HOURGLASS_TYPES.items():
            self.hg_type.addItem(lab, k)
        self.hg_type.setToolTip(
            "Hourglass control of C3D8R elements (default setting, can be changed per part):\n"
            "• viscous: dissipative, recommended for fast impacts (qv ≈ 0.05 – 0.15);\n"
            "• stiffness: elastic, limits mode drift over long durations or at low speed\n"
            "  (qs ≈ 0.03 – 0.1; slightly stiffens large plastic deformations);\n"
            "• combined: both;\n"
            "• enhanced: assumed strain: exact bending with a single\n"
            "  element through the thickness (plies, thin plates), no coefficient; elastic stiffness (E, nu):\n"
            "  prefer viscous for parts with very large plastic flow (projectile);\n• none: no hourglass forces (risk of spurious hourglass modes\n  on C3D8R, for tests or C3D4 meshes only).\nWatch the hourglass energy: < 5 to 10 % of the internal energy.")
        self.out_mode = QtWidgets.QComboBox()
        self.out_mode.addItem("Number of outputs", "count")
        self.out_mode.addItem("Time interval between outputs", "interval")
        self.out_dt = FloatEdit(2e-6, "output interval")
        self.hg_tan = QtWidgets.QCheckBox("Scale hourglass stiffness with the tangent stiffness (G_t / G)")
        self.hg_tan.setToolTip("Default for the parts without their own hourglass setting; applies to the\n"
                               "stiffness, combined and enhanced controls: the hourglass stiffness follows the\n"
                               "tangent shear modulus of the material (plasticity, damage), min. ratio 0.05.")
        self.coh_dt_cb = QtWidgets.QCheckBox("Combine the cohesive spring step with the element step")
        self.coh_dt_cb.setToolTip(
            "Models with cohesive interactions only. Off (default): the time step is the smaller of the element\n"
            "step and of the cohesive spring step. On: both are combined, 1/dt² = 1/dt_elements² + 1/dt_springs²\n"
            "(a node carries the stiffness of its elements and of its springs): rigorous stability bound, the\n"
            "step is reduced by up to 29 % when both steps are close, and hardly at all when the springs are much\n"
            "softer than the elements. Use it if the energy balance drifts on the interfaces while the 'spring\n"
            "critical step' printed at the start of the log is close to (or below) the element step.")
        for k, e in self.ctrl_fields.items():
            if k == "hourglass":
                f.addRow("", self.coh_dt_cb)
                f.addRow("Hourglass control (C3D8R)", self.hg_type)
                f.addRow("", self.hg_tan)
            if k == "n_frames":
                f.addRow("Field outputs", self.out_mode)
                f.addRow(labels[k], e)
                f.addRow("Output interval (s)", self.out_dt)
                continue
            f.addRow(labels[k], e)
        self.out_mode.currentIndexChanged.connect(lambda *_: self._out_mode_changed())
        self._out_mode_changed()
        from ..model import OUTPUT_FIELDS, OUTPUT_REQUIRED, OUTPUT_GROUPS
        box = QtWidgets.QGroupBox("Field output variables")
        box.setToolTip("Fields written at each output, component by component. Fewer fields = smaller results\n"
                       "file and faster output steps (U and STATUS are always written: deformed shape, eroded\n"
                       "elements). Stress invariants (Mises, pressure, triaxiality, Lode) are recomputed from the six\n"
                       "components when these are all written; otherwise the ticked invariants are written.")
        g = QtWidgets.QGridLayout(box)
        self.out_checks, self.out_groups = {}, {}
        grouped = {k for _, ks in OUTPUT_GROUPS.values() for k in ks}

        def make(k, lab):
            """Check box of an output field."""
            cb = QtWidgets.QCheckBox(lab)
            cb.setChecked(True)
            if k in OUTPUT_REQUIRED:
                cb.setEnabled(False)
            self.out_checks[k] = cb
            return cb

        row = 0
        g.addWidget(make("U", OUTPUT_FIELDS["U"][1]), row, 0, 1, 2)
        row += 1
        tips = {"TRIAX": "Stress triaxiality η = σm / σeq (σm = −p)",
                "LODE": "Lode parameter μ = (2σ2 − σ1 − σ3)/(σ1 − σ3), σ1 ≥ σ2 ≥ σ3:\n"
                        "−1 uniaxial tension, 0 shear, +1 uniaxial compression",
                "LODET": "Normalised Lode angle θ̄ = 1 − 6θ/π, cos 3θ = 27 J3 / (2 σeq³) (Bai-Wierzbicki):\n"
                         "+1 uniaxial tension, 0 shear, −1 uniaxial compression"}
        for gk, (glab, keys) in OUTPUT_GROUPS.items():
            gcb = QtWidgets.QCheckBox(glab)
            gcb.setChecked(True)
            self.out_groups[gk] = gcb
            g.addWidget(gcb, row, 0)
            sub = QtWidgets.QHBoxLayout()
            for k in keys:
                cb = make(k, OUTPUT_FIELDS[k][1].split(" (")[0])
                if k in tips:
                    cb.setToolTip(tips[k])
                cb.toggled.connect(lambda *_, gg=gk: self._out_group_sync(gg))
                sub.addWidget(cb)
            sub.addStretch()
            g.addLayout(sub, row, 1)
            gcb.clicked.connect(lambda on, gg=gk: [self.out_checks[k].setChecked(on) for k in OUTPUT_GROUPS[gg][1]])
            row += 1
        rest = [k for k in OUTPUT_FIELDS if k not in grouped and k != "U"]
        for i, k in enumerate(rest):
            g.addWidget(make(k, OUTPUT_FIELDS[k][1]), row + i // 2, i % 2)
        row += (len(rest) + 1) // 2
        rowb = QtWidgets.QHBoxLayout()
        for txt, val in (("All", True), ("Minimal (U, STATUS)", False)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda *_, v=val: [cb.setChecked(v or k in OUTPUT_REQUIRED)
                                                 for k, cb in self.out_checks.items()])
            rowb.addWidget(b)
        rowb.addStretch()
        g.addLayout(rowb, row, 0, 1, 2)
        f.addRow(box)
        row = QtWidgets.QHBoxLayout()
        self.restart_cb = QtWidgets.QCheckBox("Write restart files (to continue the job later)")
        self.restart_cb.setChecked(True)
        self.restart_cb.setToolTip(
            "The solver saves the complete state of the job (restart_1.bin / restart_2.bin in the job folder)\n"
            "at the end of the job and when it is stopped with the Stop button: 'Continue simulation…' then\n"
            "resumes it up to a later end time. Size ~ that of a few result frames with all SDVs.")
        self.restart_dt = FloatEdit(0.0, "restart interval")
        self.restart_dt.setToolTip("Also write a restart file every … s of simulated time (0: only at the end or\n"
                                   "at a Stop request). Useful for long jobs that might be killed.")
        row.addWidget(self.restart_cb); row.addWidget(QtWidgets.QLabel("  every (s, 0 = end only)"))
        row.addWidget(self.restart_dt)
        f.addRow("Restart", row)
        row = QtWidgets.QHBoxLayout()
        self.workdir = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton("…"); b.setFixedWidth(30); b.clicked.connect(lambda *_: self._browse_workdir())
        row.addWidget(self.workdir); row.addWidget(b)
        f.addRow("Job folder", row)
        lay.addLayout(f)
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶  Run the simulation")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.run_btn.clicked.connect(lambda *_: self.run_simulation())
        self.stop_btn = QtWidgets.QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setToolTip("First click: clean stop (last frame and restart file written, the job can be\n"
                                 "continued). Second click: immediate kill.")
        self.stop_btn.clicked.connect(lambda *_: self.stop_simulation())
        self.cont_btn = QtWidgets.QPushButton("⏩  Continue simulation…")
        self.cont_btn.setToolTip("Resume a finished or stopped job from its restart file, up to a new end time\n"
                                 "(same model: the job folder's input.bin; new frames appended to its results)")
        self.cont_btn.clicked.connect(lambda *_: self.continue_simulation())
        row.addWidget(self.run_btn); row.addWidget(self.stop_btn); row.addWidget(self.cont_btn)
        lay.addLayout(row)
        lay.addWidget(self._build_queue_box())
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        lay.addWidget(self.progress)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.log, 1)
        self.tabs.addTab(w, "Job")
        self.run_tab_index = self.tabs.count() - 1

    def _build_results_tab(self):
        """Results tab: frames, fields, animation, histories and exports."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(helpdoc.header_row(self.show_help, "results", "Contours, probe, histories, X/Y curves, energy, export"))
        f = QtWidgets.QFormLayout()
        self.field_combo = QtWidgets.QComboBox()
        for k, (lab, _, unit) in FIELDS.items():
            self.field_combo.addItem(f"{lab} [{unit}]", k)
        self.field_combo.setCurrentIndex(list(FIELDS).index("MISES"))
        f.addRow("Field", self.field_combo)
        row = QtWidgets.QHBoxLayout()
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.frame_slider.setTracking(False)
        self.frame_label = QtWidgets.QLabel("—")
        self.frame_label.setMinimumWidth(110)
        row.addWidget(self.frame_slider); row.addWidget(self.frame_label)
        f.addRow("Frame", row)
        row = QtWidgets.QHBoxLayout()                       # direct access: frame number or time
        self.frame_spin = QtWidgets.QSpinBox(); self.frame_spin.setRange(0, 0)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.setToolTip("Frame number (Enter to display it)")
        self.frame_spin.valueChanged.connect(lambda v: self.frame_slider.setValue(v))
        self.frame_time = QtWidgets.QLineEdit(); self.frame_time.setPlaceholderText("time (µs)")
        self.frame_time.setToolTip("Time in µs (Enter): the nearest frame is displayed")
        self.frame_time.returnPressed.connect(self._goto_time)
        row.addWidget(QtWidgets.QLabel("number")); row.addWidget(self.frame_spin)
        row.addWidget(QtWidgets.QLabel("  time (µs)")); row.addWidget(self.frame_time)
        f.addRow("Go to frame", row)
        row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶ Animate")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self._toggle_anim)
        b1 = QtWidgets.QPushButton("⏮"); b1.clicked.connect(lambda *_: self.frame_slider.setValue(0))
        b2 = QtWidgets.QPushButton("⏭")
        b2.clicked.connect(lambda *_: self.frame_slider.setValue(self.frame_slider.maximum()))
        b3 = QtWidgets.QPushButton("🎬 MP4…")
        b3.setToolTip("Save the animation of the displayed contour (MP4, or animated GIF)")
        b3.clicked.connect(lambda *_: self.export_movie())
        row.addWidget(b1); row.addWidget(self.play_btn); row.addWidget(b2); row.addWidget(b3)
        f.addRow("", row)
        self.part_filter = CheckListButton("parts")
        self.part_filter.setToolTip("Parts displayed in the results view (tick / untick; All / None / Invert)")
        self.part_filter.on_change.append(lambda: self.refresh_view())
        self.part_filter.on_change.append(lambda: self._sync_isolate_combo())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.part_filter, 1)
        self.part_isolate = QtWidgets.QComboBox()
        self.part_isolate.setToolTip("Isolate a part: only the chosen part is displayed ('All parts' shows them all\n"
                                     "again). In the drop-down list: double-click a part to show only it, right-click\n"
                                     "for show only / hide / restore.")
        self.part_isolate.addItem("Isolate a part…", None)
        self.part_isolate.addItem("All parts", "")
        self.part_isolate.activated.connect(lambda *_: self._isolate_part())
        row.addWidget(self.part_isolate)
        f.addRow("Displayed parts", row)
        row = QtWidgets.QHBoxLayout()
        self.vfilt_mode = QtWidgets.QComboBox()
        for lab, k in (("all elements", ""), ("value > a", "gt"), ("value < a", "lt"),
                       ("a ≤ value ≤ b", "between"), ("value < a or > b", "outside")):
            self.vfilt_mode.addItem(lab, k)
        self.vfilt_mode.setToolTip("Display only the elements whose value of the displayed field satisfies the\n"
                                   "condition (nodal fields: mean of the element nodes; element without value,\n"
                                   "e.g. SDV outside the VUMAT parts: hidden). Applies to the current frame.")
        self.vfilt_a = FloatEdit(0.0, "lower threshold a")
        self.vfilt_b = FloatEdit(1.0, "upper threshold b")
        self.vfilt_a.setMaximumWidth(110); self.vfilt_b.setMaximumWidth(110)
        row.addWidget(self.vfilt_mode); row.addWidget(QtWidgets.QLabel("a")); row.addWidget(self.vfilt_a)
        self.vfilt_b_lbl = QtWidgets.QLabel("b")
        row.addWidget(self.vfilt_b_lbl); row.addWidget(self.vfilt_b)
        f.addRow("Value filter", row)
        self.vfilt_ghost = QtWidgets.QCheckBox("Show the filtered-out elements as a transparent ghost")
        self.vfilt_ghost.setChecked(True)
        f.addRow("", self.vfilt_ghost)
        self.vfilt_mode.currentIndexChanged.connect(lambda *_: (self._vfilt_enable(), self.refresh_view()))
        self.vfilt_ghost.toggled.connect(lambda *_: self.refresh_view())
        for wdg in (self.vfilt_a, self.vfilt_b):
            wdg.editingFinished.connect(lambda *_: self.refresh_view())
        self._vfilt_enable()
        self.coh_filter = QtWidgets.QComboBox()
        self.coh_filter.addItem("All", -1)
        self.coh_filter.setToolTip("CSDMG field: surfaces of the displayed cohesive interfaces (slave faces),\n"
                                   "the rest of the model transparent")
        self.coh_filter.currentIndexChanged.connect(lambda *_: self.refresh_view())
        self.coh_only = QtWidgets.QCheckBox("CSDMG: show interface surfaces only")
        self.coh_only.setChecked(True)
        self.coh_only.toggled.connect(lambda *_: self.refresh_view())
        f.addRow("Cohesive interfaces", self.coh_filter)
        f.addRow("", self.coh_only)
        self.def_scale = FloatEdit(1.0, "deformation scale factor")
        f.addRow("Deformation scale", self.def_scale)
        self.n_bands = QtWidgets.QSpinBox()
        self.n_bands.setRange(0, 256); self.n_bands.setValue(12)
        self.n_bands.setSpecialValueText("continuous")
        self.n_bands.setToolTip("Number of colour bands of the contour (2 to 256); 0 or 'Continuous' ticked:\n"
                                "continuous colour map (256 colours, interpolated between the nodes).")
        self.cont_cb = QtWidgets.QCheckBox("Continuous")
        self.cont_cb.setToolTip("Continuous colour map instead of bands (with 'Average element fields at nodes':\n"
                                "colours interpolated inside the elements).")
        self.cont_cb.toggled.connect(lambda on: (self.n_bands.setEnabled(not on), self.refresh_view()))
        rowb = QtWidgets.QHBoxLayout(); rowb.addWidget(self.n_bands, 1); rowb.addWidget(self.cont_cb)
        f.addRow("Number of contour levels", rowb)
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(["jet", "turbo", "viridis", "coolwarm", "plasma", "rainbow"])
        f.addRow("Colour map", self.cmap_combo)
        self.smooth_cb = QtWidgets.QCheckBox("Average element fields at nodes")
        self.smooth_cb.setChecked(True)
        f.addRow("", self.smooth_cb)
        self.res_edges_cb = QtWidgets.QCheckBox("Show mesh edges")
        f.addRow("", self.res_edges_cb)
        row = QtWidgets.QHBoxLayout()
        self.sph_size = QtWidgets.QSpinBox()
        self.sph_size.setRange(1, 60)
        self.sph_size.setSuffix(" px")
        self.sph_size.setValue(int(th.prefs.get("sph_size", 7) or 7))
        self.sph_size.setToolTip("Apparent size of the SPH particles on the screen, in pixels: the same whatever the\n"
                                 "zoom, the deformation scale or the particle volume (remembered between sessions)")
        self.sph_style = QtWidgets.QComboBox()
        self.sph_style.addItem("shaded spheres", False)
        self.sph_style.addItem("flat points", True)
        self.sph_style.setCurrentIndex(1 if th.prefs.get("sph_flat") else 0)
        self.sph_style.setToolTip("Shaded spheres: 3D look, but a particle lying on a face (cut plane, element face)\n"
                                  "is partly hidden by it, so its visible size varies. Flat points: plain squares at\n"
                                  "the particle position, always shown at the full size when they are visible.")
        row.addWidget(self.sph_size); row.addWidget(self.sph_style); row.addStretch()
        f.addRow("SPH particles", row)
        self.undeformed_cb = QtWidgets.QCheckBox("Overlay the undeformed geometry (wireframe)")
        f.addRow("", self.undeformed_cb)
        self.clim_auto = QtWidgets.QCheckBox("Automatic limits (current frame)")
        self.clim_auto.setChecked(True)
        f.addRow("", self.clim_auto)
        row = QtWidgets.QHBoxLayout()
        self.clim_min = FloatEdit(0.0, "min limit"); self.clim_max = FloatEdit(1.0, "max limit")
        row.addWidget(self.clim_min); row.addWidget(QtWidgets.QLabel("→")); row.addWidget(self.clim_max)
        f.addRow("Manual limits", row)
        lay.addLayout(f)
        self.res_info = QtWidgets.QLabel("No results loaded.")
        self.res_info.setWordWrap(True)
        lay.addWidget(self.res_info)
        self._buttons(lay, [("Load results…", self.open_results_dialog),
                            ("⟳ Update results", self.update_results),
                            ("Export to ParaView", self.export_vtk)])
        self._buttons(lay, [("Energy balance…", self.show_energy), ("Set histories…", self.show_set_history),
                            ("X/Y curves…", self.show_xy_curves), ("Crack speed…", self.show_crack_speed)])
        self.res_sel_btn = QtWidgets.QPushButton("Selection on the results (= 'Selection' of the view toolbar)")
        self.res_sel_btn.setCheckable(True)
        self.res_sel_btn.setToolTip("Select on the displayed (deformed) results with the left button: nodes in a\n"
                                    "rectangle / circle, a node or an element by click (like the probe), or elements\n"
                                    "in an area. Effect (replace / add / remove; Shift / Ctrl) and visible / all from the\n"
                                    "view toolbar. Used by 'Create set from results…' (then 'Set histories…').")
        self.res_sel_btn.toggled.connect(self._toggle_res_select)
        # selection on the results: "Selection" button and target menu of the view toolbar (these two widgets
        # stay internal: synchronised with the toolbar, not shown in the tab)
        self.res_sel_btn.setVisible(False)
        row = QtWidgets.QHBoxLayout()
        self.res_target = QtWidgets.QComboBox()
        for i in range(self.sel_target.count()):
            self.res_target.addItem(self.sel_target.itemText(i), self.sel_target.itemData(i))
        self.res_target.setToolTip(self.sel_target.toolTip())
        self.res_target.currentIndexChanged.connect(lambda i: self.sel_target.setCurrentIndex(i))
        self.sel_target.currentIndexChanged.connect(lambda i: self.res_target.setCurrentIndex(i))
        self.res_target.setVisible(False)
        self.res_sel_label = QtWidgets.QLabel("  no node selected on the results")
        lay.addWidget(self.res_sel_label)
        self._buttons(lay, [("Create set from results…", self.create_result_set),
                            ("Delete result sets…", self.delete_result_sets),
                            ("Clear selection", self._clear_res_selection)])
        lay.addWidget(hline())
        lay.addWidget(QtWidgets.QLabel("Probe: 'Probe' button of the view toolbar, then click on the model."))
        self.probe_log = QtWidgets.QPlainTextEdit()
        self.probe_log.setReadOnly(True)
        self.probe_log.setMaximumHeight(170)
        self.probe_log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.probe_log)
        self._buttons(lay, [("Time history at the probed point…", self.probe_history),
                            ("Clear probe", self._probe_clear)])
        lay.addStretch()
        for wdg in (self.field_combo, self.cmap_combo):
            wdg.currentIndexChanged.connect(lambda *_: self.refresh_view())
        for wdg in (self.smooth_cb, self.res_edges_cb, self.undeformed_cb, self.clim_auto):
            wdg.toggled.connect(lambda *_: self.refresh_view())
        self.n_bands.valueChanged.connect(lambda *_: self.refresh_view())
        self.sph_size.valueChanged.connect(lambda *_: self._sph_display_changed())
        self.sph_style.currentIndexChanged.connect(lambda *_: self._sph_display_changed())
        for wdg in (self.def_scale, self.clim_min, self.clim_max):
            wdg.editingFinished.connect(lambda *_: self.refresh_view())
        self.frame_slider.valueChanged.connect(self._frame_changed)
        self.results_tab_index = self._scroll(w, "Results")

    # ======================================================================
    # Case <-> widgets
    # ======================================================================
    def apply_case(self, case: dict):
        """Show a case in the widgets (deep copy) and rebuild the mesh."""
        self.case = copy.deepcopy(case)
        self.case["model_type"] = model_type(self.case)       # not specified: 3D
        set_model_dim(self.case["model_type"])
        self._model_type_changed()
        self.current_material = None
        self._fill_material_list()
        ctrl = self.case["control"]
        for k, e in self.ctrl_fields.items():
            if isinstance(e, QtWidgets.QSpinBox):
                e.setValue(int(ctrl.get(k, 0)))
            else:
                e.setValue(ctrl[k])
        self.hg_type.setCurrentIndex(max(self.hg_type.findData(ctrl.get("hourglass_type", "viscous")), 0))
        self.hg_tan.setChecked(bool(ctrl.get("hourglass_tangent", False)))
        self.coh_dt_cb.setChecked(bool(ctrl.get("cohesive_dt_combined", False)))
        from ..model import expand_outputs
        outs = ctrl.get("outputs")
        outs = None if outs is None else set(expand_outputs(outs))
        for k, cb in self.out_checks.items():
            cb.setChecked(outs is None or k in outs or not cb.isEnabled())
        self.out_mode.setCurrentIndex(max(self.out_mode.findData(ctrl.get("output_mode", "count")), 0))
        self.out_dt.setValue(float(ctrl.get("output_dt", 2e-6)))
        self.restart_cb.setChecked(bool(ctrl.get("restart", True)))
        self.restart_dt.setValue(float(ctrl.get("restart_dt", 0.0) or 0.0))
        self._out_mode_changed()
        self.workdir.setText(self.case.get("workdir", "runs/gui_case"))
        self._fill_tables()

    def collect_case(self) -> dict:
        """Validate the current inputs and return a copy of the case; raises ValueError if invalid."""
        self._commit_material()
        ctrl = {k: e.value() for k, e in self.ctrl_fields.items()}
        ctrl["hourglass_type"] = self.hg_type.currentData()
        ctrl["hourglass_tangent"] = self.hg_tan.isChecked()
        ctrl["cohesive_dt_combined"] = self.coh_dt_cb.isChecked()
        sel = [k for k, cb in self.out_checks.items() if cb.isChecked()]
        ctrl["outputs"] = None if len(sel) == len(self.out_checks) else sel
        ctrl["output_mode"] = self.out_mode.currentData() or "count"
        ctrl["output_dt"] = self.out_dt.value()
        ctrl["restart"] = self.restart_cb.isChecked()
        ctrl["restart_dt"] = max(self.restart_dt.value(), 0.0)
        if ctrl["output_mode"] == "interval" and not 0 < ctrl["output_dt"] <= ctrl["t_end"]:
            raise ValueError("output interval expected in ]0, end time]")
        if ctrl["hourglass"] < 0 or ctrl["hourglass_stiffness"] < 0:
            raise ValueError("negative hourglass coefficients")
        self.case["control"] = ctrl
        self.case["workdir"] = self.workdir.text() or "runs/gui_case"
        return copy.deepcopy(self.case)

    # ======================================================================
    # Parts
    # ======================================================================
    def _base_dir(self):
        """Directory of the case file (current directory if unsaved)."""
        return self.project_path.parent if self.project_path else Path.cwd()

    def _prune_interactions(self):
        """Remove the interactions whose part no longer exists (part deleted or replaced)."""
        names = {p["name"] for p in self.case["parts"]}
        old = self.case.get("interactions", [])
        keep = []
        for it in old:
            if it.get("type") == "general":               # general contact: missing parts removed from the list
                lst = [p for p in it.get("parts") or [] if p in names]
                if it.get("parts") and len(lst) < (1 if it.get("self_contact") else 2):
                    continue
                if it.get("parts") and len(lst) != len(it["parts"]):
                    it["parts"] = lst
                keep.append(it)
            elif it.get("master") in names and it.get("slave") in names:
                keep.append(it)
        if len(keep) < len(old):
            self.case["interactions"] = keep
            self.statusBar().showMessage(f"{len(old) - len(keep)} interaction(s) deleted: parts no longer exist", 10000)
            if hasattr(self, "int_table"):
                self._fill_tables()

    def _progress_bar(self):
        """Progress bar (bottom left of the window), created at first use."""
        bar = getattr(self, "_pbar", None)
        if bar is None:
            box = QtWidgets.QWidget()
            lay = QtWidgets.QHBoxLayout(box)
            lay.setContentsMargins(4, 0, 4, 0)
            self._plabel = QtWidgets.QLabel("")
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 100)
            bar.setFixedWidth(220)
            bar.setFormat("%p %")
            lay.addWidget(self._plabel)
            lay.addWidget(bar)
            self.statusBar().addWidget(box)              # left part of the status bar
            self._pbar, self._pbox = bar, box
            box.setVisible(False)
        return bar

    def _run_with_progress(self, title, func):
        """Run func() (meshing) in a worker thread while showing its progress (bar in %, bottom left); the interface
        keeps being redrawn during the computation. Returns the result or raises the exception.
        """
        import threading
        import time as _time
        from .. import progress
        bar = self._progress_bar()
        st = {"f": 0.0, "label": ""}
        box = {}

        def cb(f, label):
            """Progress callback of the worker."""
            st["f"], st["label"] = f, label

        def work():
            """Worker thread running func."""
            try:
                with progress.task(cb):
                    box["res"] = func()
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc
        self._meshing = True
        th = threading.Thread(target=work, daemon=True)
        t0 = _time.time()
        th.start()
        shown = False
        try:
            while th.is_alive():
                th.join(0.05)
                if not shown and _time.time() - t0 > 0.3:   # short computations: no bar
                    bar.setRange(0, 100)
                    self._pbox.setVisible(True)
                    shown = True
                if shown:
                    self.statusBar().clearMessage()          # temporary message: does not cover the bar
                    bar.setValue(int(round(100 * st["f"])))
                    self._plabel.setText(f"{title} {st['label']}…" if st["label"] else f"{title}…")
                QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        finally:
            self._meshing = False
            self._pbox.setVisible(False)
        if "exc" in box:
            raise box["exc"]
        return box.get("res")

    def _display_grid(self, mesh):
        """Displayed mesh: all the elements, or ("performance" mode) only the outer faces of the solid elements - far
        fewer cells to draw for large models; each face keeps the number of its element (selections), particles and
        unmeshed geometries unchanged.
        """
        perf = getattr(self, "perf_cb", None) is not None and self.perf_cb.isChecked()
        offs = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in mesh.blocks])])
        pos = {n: i for i, n in enumerate(mesh.part_names)}
        pidx = [pos[p] for p in mesh.block_parts]
        if not perf:
            grid = make_grid(mesh.nodes, mesh.blocks)
            grid.cell_data["part_id"] = np.concatenate([np.full(c.shape[0], k) for (_, c), k in zip(mesh.blocks, pidx)])
            grid.cell_data["elem_id"] = np.arange(mesh.nelem)
            grid.cell_data["geom"] = np.concatenate([np.full(c.shape[0], et == "SURF", dtype=np.uint8)
                                                     for et, c in mesh.blocks])
        else:
            from ..loads import exterior_faces
            vol = [i for i, (et, _) in enumerate(mesh.blocks) if et not in ("SURF", "SPH")]
            other = [i for i in range(len(mesh.blocks)) if i not in vol]
            blocks, part, eid, geom = [], [], [], []
            if vol:
                F, own = exterior_faces(mesh.blocks, vol)
                tri = F[:, 3] < 0
                for m_, et in ((~tri, "S4"), (tri, "S3")):
                    if m_.any():
                        blocks.append((et, F[m_][:, :4] if et == "S4" else F[m_][:, :3]))
                        part.append(np.asarray(pidx)[own[m_, 0]])
                        eid.append(offs[own[m_, 0]] + own[m_, 1])
                        geom.append(np.zeros(int(m_.sum()), np.uint8))
            for i in other:
                et, c = mesh.blocks[i]
                blocks.append((et, c)); part.append(np.full(c.shape[0], pidx[i]))
                eid.append(offs[i] + np.arange(c.shape[0])); geom.append(np.full(c.shape[0], et == "SURF", np.uint8))
            grid = make_grid(mesh.nodes, blocks)
            grid.cell_data["part_id"] = np.concatenate(part) if part else np.zeros(0, int)
            grid.cell_data["elem_id"] = np.concatenate(eid) if eid else np.zeros(0, int)
            grid.cell_data["geom"] = np.concatenate(geom) if geom else np.zeros(0, np.uint8)
        grid.point_data["vtkOriginalPointIds"] = np.arange(mesh.nnode)
        return grid

    def _perf_toggled(self):
        """Performance mode toggled: displayed mesh rebuilt (without remeshing)."""
        if self.mesh is None:
            return
        self._outline_cache = None
        mesh = self.mesh
        self.grid = self._display_grid(mesh)
        baxes_ = getattr(mesh, "block_axes", None) or [None] * len(mesh.blocks)
        dorm_el = np.concatenate([np.full(c.shape[0], bool(getattr(ax_, "dormant", False)))
                                  for (_, c), ax_ in zip(mesh.blocks, baxes_)])
        dorm = dorm_el[np.asarray(self.grid.cell_data["elem_id"])]
        self._grid_view = self.grid if not dorm.any() else self.grid.extract_cells(np.nonzero(~dorm)[0])
        self.surf = self._grid_view.extract_surface(pass_pointid=True)
        self.refresh_view()

    def regenerate_mesh(self, reset_camera=False):
        """Rebuild the mesh of the case (in the background) and refresh the tables and the view; returns success."""
        self._outline_cache = None
        self._prune_interactions()
        if not self.case["parts"]:                      # empty case: nothing to mesh
            self.mesh = self.grid = self.surf = None
            self._mesh_parts = _parts_key(self.case["parts"])
            self.manual_sel = np.zeros(0, dtype=np.int64)
            self._update_sel_label()
            self.mesh_info.setText("No part: 'Add geometry…' or 'Import files…' in the Parts tab.")
            self._asm_parts_fill()
            self._fill_tables()
            self.refresh_view(reset_camera=reset_camera)
            return True
        if getattr(self, "_meshing", False):              # mesh already in progress (nested refresh)
            return False
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                mesh = self._run_with_progress("Meshing", lambda: build_mesh(self.case, self._base_dir(),
                                                                             display=True))
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            self.error("Mesh", exc)
            return False
        try:                                              # CAD meshed with a fallback strategy: say which
            from .. import cad as _cad
            if _cad.last_note:
                self.statusBar().showMessage(_cad.last_note[0], 30000)
                if "bounding box" in _cad.last_note[0]:
                    QtWidgets.QMessageBox.information(self, "CAD geometry", _cad.last_note[0])
            _cad.last_note.clear()
        except Exception:  # noqa: BLE001
            pass
        old_n = self.mesh.nnode if self.mesh is not None else -1
        self.mesh = mesh
        self._mesh_parts = _parts_key(self.case["parts"])
        self.grid = self._display_grid(mesh)
        self._elem_centroids = None
        from ..model import body_volumes
        from ..case import model_type as _mt
        _dim = _mt(self.case)
        _th = {p_["name"]: float(p_.get("thickness", 1.0) or 1.0) for p_ in self.case.get("parts", [])}
        self._part_volumes = {}
        baxes_ = getattr(mesh, "block_axes", None) or [None] * len(mesh.blocks)
        for (et, c), bp, ax_ in zip(mesh.blocks, mesh.block_parts, baxes_):
            try:
                if et == "SURF":                      # part not meshed: volume of the geometry
                    self._part_volumes[bp] = self._part_volumes.get(bp, 0.0) + float(getattr(ax_, "volume", 0.0))
                    continue
                if et == "SPH":                       # particles: sum of the volumes of the particles
                    if getattr(ax_, "dormant", False):  # reserve (erosion -> SPH): volume already counted
                        continue
                    vsum = float(ax_.volume.sum()) if hasattr(ax_, "volume") else 0.0
                    self._part_volumes[bp] = self._part_volumes.get(bp, 0.0) + vsum
                    continue
                self._part_volumes[bp] = self._part_volumes.get(bp, 0.0) + float(np.abs(
                    body_volumes(mesh.nodes, et, c, _dim, _th.get(bp, 1.0))).sum())
            except Exception:  # noqa: BLE001
                pass
        # particles in reserve (eroded elements -> SPH): not shown in the model view
        dorm_el = np.concatenate([np.full(c.shape[0], bool(getattr(ax_, "dormant", False)))
                                  for (_, c), ax_ in zip(mesh.blocks, baxes_)])
        dorm = dorm_el[np.asarray(self.grid.cell_data["elem_id"])]
        self._grid_view = self.grid if not dorm.any() else self.grid.extract_cells(np.nonzero(~dorm)[0])
        self.surf = self._grid_view.extract_surface(pass_pointid=True)
        if mesh.nnode != old_n or mesh.nelem != getattr(self, "_old_nelem", -1):
            self.manual_sel = np.zeros(0, dtype=np.int64)
            self.manual_elems = np.zeros(0, dtype=np.int64)
            self._update_sel_label()
        self._old_nelem = mesh.nelem
        if getattr(self, "_metric_view", None) is not None and len(self._metric_view["values"]) != mesh.nelem:
            self._metric_view = None                   # mesh changed: colouring of the analysis removed
        lo, hi = mesh.bounds()
        ng = [p["name"] for p in self.case["parts"] if not is_meshed(p)]
        nn_, ne_ = self._mesh_counts(mesh)
        info = (f"<b>{nn_}</b> nodes, <b>{ne_}</b> elements, {len(mesh.part_names)} part(s)"
                + (f" — <b>not meshed</b> (geometry only): {', '.join(ng)}" if ng else "") + "<br>"
                f"Bounding box: [{lo[0]:.4g}, {hi[0]:.4g}] × [{lo[1]:.4g}, {hi[1]:.4g}] × [{lo[2]:.4g}, {hi[2]:.4g}] m")
        from ..case import is_mesh_info
        for wmsg in mesh.warnings:
            info += (f"<br><span style='color:#1a5a9a'>ℹ {wmsg}</span>" if is_mesh_info(wmsg)
                     else f"<br><span style='color:#b05000'>⚠ {wmsg}</span>")
        self.mesh_info.setText(info)
        self._asm_parts_fill()
        self._fill_tables()
        self.refresh_view(reset_camera=reset_camera)
        return True

    def _selected_part_rows(self):
        """Selected rows of the parts table."""
        return sorted({i.row() for i in self.parts_table.selectedIndexes()})

    @staticmethod
    def _mesh_counts(mesh):
        """(nodes, elements) of the mesh, surfaces of the unmeshed parts excluded."""
        ne = sum(c.shape[0] for et, c in mesh.blocks if et != "SURF")
        geo = {p for (et, _), p in zip(mesh.blocks, mesh.block_parts) if et == "SURF"}
        nn = mesh.nnode - sum(b - a for p, (a, b) in mesh.part_ranges.items() if p in geo)
        return nn, ne

    def _selected_mesh_rows(self):
        """Selected rows of the mesh table."""
        return sorted({i.row() for i in self.mesh_table.selectedIndexes()})

    def _materials(self):
        """Names of the materials of the case."""
        return list(self.case["materials"])

    def _part_thickness(self, name, axis):
        """Thickness of the part name along axis."""
        from ..case import build_part_mesh
        from ..composite import measure_thickness
        part = next(p for p in self.case["parts"] if p["name"] == name)
        nodes, blocks = build_part_mesh(part, self._base_dir())[:2]
        return measure_thickness(nodes, blocks, axis)

    def _part_composite(self):
        """Laminate: the chosen part (ply) is replicated in adjacent layers, ply orientations."""
        from .widgets import CompositeDialog
        names = [p["name"] for p in self.case["parts"]]
        if not names:
            self.error("Laminate", "first create the part that will be used as the elementary ply")
            return
        rows = self._selected_part_rows()
        d = CompositeDialog(names, self._part_thickness, self)
        if rows:
            d.base.setCurrentIndex(rows[0])
        if not d.exec():
            return
        r = d.result()
        base = copy.deepcopy(next(p for p in self.case["parts"] if p["name"] == r["base"]))
        base_src = {k: base[k] for k in ("sources", "translate", "transforms", "merge_tol") if k in base}
        common = {"material": base.get("material", ""), "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9}
        for k in ("integration", "point_deletion", "partial_hourglass", "hourglass", "distortion", "erosion"):
            if k in base:
                common[k] = base[k]
        src = {"source": "composite", "base": base_src, "axis": r["axis"], "zero": r["zero"], "angles": r["angles"],
               "frame": r["frame"], "pitch": r["pitch"]}
        if r.get("aligned"):
            src["aligned"] = True
        taken = set(names) - ({r["base"]} if r["replace"] else set())
        if r["mode"] == "merge":
            new = [{"name": r["name"], **copy.deepcopy(common), "sources": [{**src, "ply": None}]}]
        else:
            new = [{"name": f"{r['name']}-P{k + 1}", **copy.deepcopy(common), "sources": [{**src, "ply": k}]}
                   for k in range(len(r["angles"]))]
        clash = [p["name"] for p in new if p["name"] in taken]
        if clash:
            self.error("Laminate", f"a part is already called '{clash[0]}'")
            return
        if r["replace"]:
            i = names.index(r["base"])
            self.case["parts"][i:i + 1] = new
            if r["mode"] == "merge":
                self._rename_part_refs(r["base"], r["name"])
        else:
            self.case["parts"] += new
        if r["mode"] != "merge":                         # ties between neighbouring plies
            for k in range(len(new) - 1):
                a, b = new[k]["name"], new[k + 1]["name"]
                if r["mode"] == "cohesive":
                    self.case["interactions"].append({"name": f"Cohesive {a}/{b}", "type": "cohesive", "master": a,
                                                      "slave": b, **INTERACTION_DEFAULTS["cohesive"],
                                                      "tol": (r["gap"] + 0.5 * min(r["gap"], r["thickness"] or r["gap"]))
                                                      if r["gap"] > 0 else 0.0, **r["cohesive"]})
                elif r["mode"] == "tie":
                    tie = {**INTERACTION_DEFAULTS["tie"]}
                    if r["gap"] > 0:                     # spaced plies: tie tolerance covering the gap
                        tie["tol"] = r["gap"] + 0.5 * min(r["gap"], r["thickness"] or r["gap"])
                    self.case["interactions"].append({"name": f"Tie {a}/{b}", "type": "tie", "master": a,
                                                      "slave": b, **tie})
                else:
                    self.case["interactions"].append({"name": f"Contact {a}/{b}", "type": "contact", "master": a,
                                                      "slave": b, **{**INTERACTION_DEFAULTS["contact"],
                                                                     "mu": r["mu"]}})
        self.show_axes_cb.setChecked(True)
        if self.regenerate_mesh(reset_camera=True):
            self._fill_tables()
            self.statusBar().showMessage(f"Laminate of {len(r['angles'])} plies created", 8000)

    def _batch_mesh(self):
        """Batch meshing of fragments (STL, PLY, VTK, VTU): the fragments become parts."""
        from .batch_dlg import BatchMeshDialog
        d = BatchMeshDialog(self._materials(), self._base_dir(), [p["name"] for p in self.case["parts"]], self)
        if d.exec() and d.result_parts:
            self.case["parts"] += d.result_parts
            perf = getattr(self, "perf_cb", None)
            auto = perf is not None and not perf.isChecked() and len(self.case["parts"]) > BATCH_PERF_PARTS
            if auto:                                  # thousands of fragments: outer faces only
                perf.blockSignals(True); perf.setChecked(True); perf.blockSignals(False)
            self.regenerate_mesh(reset_camera=True)
            self.statusBar().showMessage(f"Batch meshing: {len(d.result_parts)} part(s) added"
                                         + (" — 'Performance' display mode switched on" if auto else ""), 10000)

    def _analyze_mesh(self):
        """Detailed analysis of the mesh of the selected parts (all the active meshed parts if none)."""
        from .meshcheck_dlg import MeshAnalysisDialog
        if self.mesh is None:
            self.error("Mesh analysis", "no mesh: mesh the parts first")
            return
        rows = self._selected_mesh_rows()
        parts = self.case["parts"]
        names = [parts[r]["name"] for r in rows if r < len(parts)] if rows else \
            [p["name"] for p in parts if is_enabled(p) and is_meshed(p)]
        names = [n for n in names if n in self.mesh.part_ranges]
        if not names:
            self.error("Mesh analysis", "no meshed part in the selection")
            return
        d = getattr(self, "_mesh_ana_dlg", None)
        if d is not None:
            d.close()
        d = MeshAnalysisDialog(self, names)
        self._mesh_ana_dlg = d
        if d.run():
            d.show()

    def set_metric_view(self, mv):
        """Colouring of the elements of the view by a metric of the mesh analysis (None: colours of the parts)."""
        self._metric_view = mv
        self.refresh_view()

    def _gen_orientation(self):
        """Material orientation of the selected parts (Mesh tab) by their skeleton line."""
        from ..case import generate_skeleton_orientation
        rows = self._selected_mesh_rows()
        if not rows:
            self.error("Material orientation", "select one or more parts in the table")
            return
        parts = [self.case["parts"][r] for r in rows]
        bad = [p["name"] for p in parts if any(s_.get("source") == "composite" for s_ in p.get("sources", []))]
        if bad:
            self.error("Material orientation", f"part '{bad[0]}' is a laminate: its plies already have their own "
                                               "material axes")
            return
        base = self._base_dir()

        def work():
            """Skeleton orientations of the parts (worker)."""
            return [generate_skeleton_orientation(p, base) for p in parts]

        def done(res):
            """Store the orientations in the parts and refresh."""
            for p, o in zip(parts, res):
                p["orientation"] = o
                p.pop("meshed", None)                       # orientation carried by the elements: part meshed
            if self.regenerate_mesh():
                self.statusBar().showMessage(f"Material orientation generated for {len(parts)} part(s) "
                                             "(skeleton line in cyan)", 8000)
        self._background("skeleton line and material orientation", work, done)

    def _del_orientation(self):
        """Remove the material orientation of the selected parts."""
        rows = self._selected_mesh_rows()
        n = 0
        for r in rows:
            n += self.case["parts"][r].pop("orientation", None) is not None
        if n:
            self.regenerate_mesh()
            self.statusBar().showMessage(f"Material orientation removed from {n} part(s)", 6000)

    def _draw_overlaps(self):
        """Elements overlapping between parts (Mesh tab, box checked), computed in the background."""
        cb = getattr(self, "show_overlap_cb", None)
        if cb is None or not cb.isChecked() or self.mesh is None or \
                self.tabs.currentIndex() != getattr(self, "mesh_tab_index", -1):
            if cb is not None and not cb.isChecked():
                self.overlap_info.setText("")
            return
        key = (id(self.mesh), self.mesh.nelem)
        if getattr(self, "_overlap_key", None) != key:
            self._overlap_key = key
            self._overlaps = None
            self.overlap_info.setText("Overlaps: computing…")
            mesh = self.mesh

            def work():
                """Overlap detection (worker)."""
                from ..batchmesh import mesh_overlaps
                return mesh_overlaps(mesh.nodes, mesh.blocks, mesh.block_parts)
            self._bg_view_job("_overlaps", "_overlap_key", key, work)
        res = getattr(self, "_overlaps", None)
        if res is None:
            return
        mask, bad_nodes, pairs = res
        if not mask.any():
            self.overlap_info.setText("Overlaps: none (no node of a part inside another part)")
            return
        txt = ", ".join(f"{a} in {b}: {n}" for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:8])
        self.overlap_info.setText(f"<span style='color:#c00'>Overlaps: {int(mask.sum())} element(s), "
                                  f"{len(bad_nodes)} node(s)</span> — {txt}" + (" …" if len(pairs) > 8 else ""))
        try:
            ge = np.asarray(self.grid.cell_data["elem_id"])
            cells = np.nonzero(mask[ge])[0]
            if cells.size:
                self.plotter.add_mesh(self.grid.extract_cells(cells), color="#ff2020", opacity=0.85, show_edges=True,
                                      edge_color="#800000", reset_camera=False, pickable=False)
            if len(bad_nodes):
                self.plotter.add_points(self.mesh.nodes[bad_nodes], color="#ffdd00", point_size=6,
                                        render_points_as_spheres=True, reset_camera=False, pickable=False)
        except Exception:  # noqa: BLE001
            pass

    def _draw_skeletons(self):
        """Skeleton lines of the oriented parts (Mesh tab), in cyan."""
        cb = getattr(self, "show_skel_cb", None)
        if cb is None or not cb.isChecked() or self.tabs.currentIndex() != getattr(self, "mesh_tab_index", -1):
            return
        from ..case import part_to_global
        off = self._hidden_parts()
        for p in self.case["parts"]:
            o = p.get("orientation") or {}
            if not is_enabled(p) or p["name"] in off or not o.get("line"):
                continue
            try:
                L = part_to_global(np.asarray(o["line"], float), p)
                self.plotter.add_lines(np.repeat(L, 2, axis=0)[1:-1], color="#00c8d8", width=5)
                self.plotter.add_points(L, color="#00c8d8", point_size=9, render_points_as_spheres=True,
                                        reset_camera=False, pickable=False)
            except Exception:  # noqa: BLE001
                continue

    def _draw_material_axes(self):
        """Arrows of the material frame (axes 1, 2, 3) at each node of the blocks with per-element orientation."""
        skel = getattr(self, "show_skel_cb", None)
        in_mesh = skel is not None and skel.isChecked() and \
            self.tabs.currentIndex() == getattr(self, "mesh_tab_index", -1) and \
            any((p.get("orientation") or {}).get("line") for p in self.case["parts"])
        if (not self.show_axes_cb.isChecked() and not in_mesh) or self.mesh is None:
            return
        baxes = getattr(self.mesh, "block_axes", None) or []
        off = self._hidden_parts()
        items = [(c, a) for (_, c), a, bp in zip(self.mesh.blocks, baxes, self.mesh.block_parts)
                 if isinstance(a, np.ndarray) and bp not in off]
        if not items:
            return
        total = sum(np.unique(c).size for c, _ in items)
        stride = max(1, int(np.ceil(total / 20000)))
        pts, dirs = [], [[], [], []]
        for conn, ax in items:
            nodes = np.unique(conn)
            per = np.zeros((self.mesh.nnode, 3, 3))
            per[conn.ravel()] = np.repeat(ax, conn.shape[1], axis=0)
            nodes = nodes[::stride]
            pts.append(self.mesh.nodes[nodes])
            for k in range(3):
                dirs[k].append(per[nodes, :, k])
        pts = np.vstack(pts)
        e = self.mesh.blocks[0][1]
        h = float(np.median(np.linalg.norm(self.mesh.nodes[e[:, 1]] - self.mesh.nodes[e[:, 0]], axis=1)))
        for k, col in enumerate(("#d62728", "#2ca02c", "#1f5fd6")):
            self.plotter.add_arrows(pts, np.vstack(dirs[k]), mag=0.45 * h, color=col)
        if stride > 1:
            self.statusBar().showMessage(f"Material axes: one node out of {stride} shown", 6000)

    def _part_add_geometry(self):
        """New part: 2D sketch extruded or revolved (sketch editor)."""
        from .sketcher import GeometryDialog
        names = {p["name"] for p in self.case["parts"]}
        k = len(self.case["parts"]) + 1
        while f"Part-{k}" in names:
            k += 1
        d = GeometryDialog(None, self._materials(), name=f"Part-{k}",
                           material=next(iter(self.case["materials"]), ""), parent=self)
        if d.exec():
            name, mat, src = d.result_geometry()
            self._set_part(None, {"name": name, "material": mat, "sources": [src],
                                  "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9, "meshed": False})

    def _part_add_generator(self):
        """New part from a generator (box, quarter cylinder...)."""
        names = {p["name"] for p in self.case["parts"]}
        k = len(self.case["parts"]) + 1
        while f"Part-{k}" in names:
            k += 1
        part = {"name": f"Part-{k}", "material": next(iter(self.case["materials"]), ""),
                "sources": [{"source": "generator", "generator": "box" if model_type(self.case) == "3D" else "rectangle",
                             "params": dict(MESH_GENERATORS["box" if model_type(self.case) == "3D"
                                                            else "rectangle"]["params"]),
                             "element": default_element(model_type(self.case))}],
                "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-9, "meshed": False}
        d = PartDialog(part, self._materials(), self)
        if d.exec():
            self._set_part(None, d.result_part())

    def _set_part(self, index, part):
        """Replace the part index (or append it if index is None) after checking its name."""
        names = [p["name"] for i, p in enumerate(self.case["parts"]) if i != index]
        if part["name"] in names:
            self.error("Part", f"a part is already called '{part['name']}'")
            return
        if index is None:
            self.case["parts"].append(part)
        else:
            old = self.case["parts"][index]["name"]
            _keep_enabled(self.case["parts"][index], part)
            self.case["parts"][index] = part
            if old != part["name"]:
                self._rename_part_refs(old, part["name"])
        self.regenerate_mesh()

    def _rename_part_refs(self, old, new):
        """Rename the references to a part (interactions, selections, sets, loads)."""
        for it in self.case["interactions"]:
            for role in ("master", "slave"):
                if it.get(role) == old:
                    it[role] = new
        for it in self.case["bcs"] + self.case["initial_velocities"] + self.case["initial_temperatures"]:
            s = it["selection"]
            if s.get("part") == old:
                s["part"] = new
            if s.get("type") == "part" and s.get("name") == old:
                s["name"] = new
            if s.get("type") == "nset" and s.get("name", "").startswith(old + "."):
                s["name"] = new + s["name"][len(old):]

    def _part_edit(self):
        """Edit the selected part (Parts tab dialog); several parts selected: common material."""
        rows = self._selected_part_rows()
        if len(rows) > 1:
            self._part_material()
            return
        if len(rows) != 1:
            return
        r = rows[0]
        d = PartDialog(self.case["parts"][r], self._materials(), self)
        if d.exec():
            self._set_part(r, d.result_part())

    def _part_material(self):
        """Give the same material to all the selected parts."""
        rows = self._selected_part_rows()
        if not rows:
            self.error("Material", "select the parts in the table (Ctrl / Shift + click, Ctrl + A)")
            return
        mats = self._materials()
        if not mats:
            self.error("Material", "no material in the case: create one in the Materials tab first")
            return
        parts = [self.case["parts"][r] for r in rows]
        cur = {p.get("material") for p in parts}
        first = next(iter(cur)) if len(cur) == 1 and next(iter(cur)) in mats else mats[0]
        mat, ok = QtWidgets.QInputDialog.getItem(self, "Material of the selected parts",
                                                 f"Material for the {len(rows)} selected part(s):", mats,
                                                 mats.index(first), False)
        if not ok:
            return
        n = assign_material(self.case, [p["name"] for p in parts], mat)
        if n:
            self.regenerate_mesh()
        self.statusBar().showMessage(f"'{mat}' assigned to {n} part(s)", 8000)

    # ------------------------------------------------------------------ features: pockets, construction planes
    def _feat_part(self, quiet=False):
        """(index, part) of the selected sketched part, or None."""
        rows = self._selected_part_rows()
        if len(rows) != 1:
            if not quiet:
                self.error("Features", "select one part in the table")
            return None
        p = self.case["parts"][rows[0]]
        srcs = p.get("sources", [])
        if len(srcs) != 1 or srcs[0].get("source") != "sketch":
            if not quiet:
                self.error("Features", "pockets and datum planes apply to a part made from a sketch (extrusion or "
                                       "revolution: 'Add geometry…')")
            return None
        return rows[0], p

    def _feat_fill(self):
        """Fill the list of the features (planes, pockets) of the selected sketched part."""
        from .. import features as ft
        lst = getattr(self, "feat_list", None)
        if lst is None:
            return
        lst.clear()
        self._feat_items = []
        sel = self._feat_part(quiet=True)
        if sel is None:
            return
        src = sel[1]["sources"][0]
        unit = {"mm": 1e-3, "m": 1.0}.get(src.get("sketch", {}).get("unit", "mm"), 1e-3)
        uname = "m" if unit == 1.0 else "mm"
        for i, d in enumerate(ft.datums(src)):
            lst.addItem(f"▱ {d['name']}: {ft.describe_datum(d, unit, uname)}")
            self._feat_items.append(("datum", i))
        for i, c in enumerate(src.get("cuts") or []):
            lst.addItem(f"{'○' if c.get('suppressed') else '●'} {c.get('name', '?')}: {ft.describe_cut(c, unit, uname)}")
            self._feat_items.append(("cut", i))

    def _feat_apply(self, name, src, msg=""):
        """New source of the part (pockets, planes); meshed part whose mesh becomes impossible: brought back to the
        geometry only.
        """
        r = next((i for i, p in enumerate(self.case["parts"]) if p["name"] == name), None)
        if r is None:
            self.error("Features", f"part '{name}' no longer exists")
            return
        part = self.case["parts"][r]
        old = copy.deepcopy(part["sources"])
        part["sources"] = [src]
        if is_meshed(part):
            from ..case import build_part_mesh
            try:
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    build_part_mesh(part, self._base_dir())
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            except Exception as exc:  # noqa: BLE001
                part["meshed"] = False
                msg = (f"part '{name}' back to geometry only: its mesh is no longer possible with these settings "
                       f"({exc}) — set it in the Mesh tab")
        if not self.regenerate_mesh():
            part["sources"] = old
            self.regenerate_mesh()
            return
        if msg:
            self.statusBar().showMessage(msg, 12000)
        self._select_part_row(r)
        self._feat_fill()

    def _select_part_row(self, r):
        """Select a row of the parts table."""
        try:
            self.parts_table.selectRow(r)
        except Exception:  # noqa: BLE001
            pass

    def _feat_open(self, dlg):
        """Show a non-modal feature dialog."""
        dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        self._feat_dlg = dlg
        dlg.show()

    def _feat_busy(self):
        """Is a feature dialog already open (message if so)?"""
        d = getattr(self, "_feat_dlg", None)
        if d is not None and d.isVisible():
            d.raise_(); d.activateWindow()
            return True
        return False

    def _feat_new_cut(self, index=None):
        """New pocket (or edit the pocket index) of the selected part."""
        from .features_dlg import PocketDialog
        sel = self._feat_part()
        if sel is None or self._feat_busy():
            return
        r, p = sel
        name = p["name"]
        self._feat_open(PocketDialog(self, name, p["sources"][0], index,
                                     on_done=lambda src: self._feat_apply(name, src), parent=self))

    def _feat_new_datum(self, index=None):
        """New construction plane (or edit the plane index) of the selected part."""
        from .features_dlg import DatumPlaneDialog
        sel = self._feat_part()
        if sel is None or self._feat_busy():
            return
        r, p = sel
        name = p["name"]

        def done(d, old_name, name=name):
            """Plane validated: stored in the source of the part (references renamed)."""
            from .. import features as ft
            part = next((q for q in self.case["parts"] if q["name"] == name), None)
            if part is None:
                return
            src = copy.deepcopy(part["sources"][0])
            ds = src.setdefault("datums", [])
            if old_name is None:
                ds.append(d)
            else:
                i = next(k for k, x in enumerate(ds) if x.get("name") == old_name)
                ds[i] = d
                if d["name"] != old_name:
                    ft.rename_plane(src, old_name, d["name"])
            self._feat_apply(name, src)
        self._feat_open(DatumPlaneDialog(self, name, p["sources"][0], index, on_done=done, parent=self))

    def _feat_current(self):
        """(kind, index) of the feature selected in the list, or None."""
        sel = self._feat_part()
        if sel is None:
            return None
        i = self.feat_list.currentRow()
        if not 0 <= i < len(self._feat_items):
            self.error("Features", "select a feature in the list")
            return None
        return sel, self._feat_items[i]

    def _feat_edit(self):
        """Edit the selected feature."""
        cur = self._feat_current()
        if cur is None:
            return
        _, (kind, i) = cur
        (self._feat_new_datum if kind == "datum" else self._feat_new_cut)(i)

    def _feat_toggle(self):
        """Suppress / restore the selected pocket."""
        cur = self._feat_current()
        if cur is None:
            return
        (r, p), (kind, i) = cur
        if kind != "cut":
            self.error("Features", "only pockets can be suppressed")
            return
        src = copy.deepcopy(p["sources"][0])
        c = src["cuts"][i]
        if c.get("suppressed"):
            c.pop("suppressed")
        else:
            c["suppressed"] = True
        self._feat_apply(p["name"], src)

    def _feat_delete(self):
        """Delete the selected feature (planes still used are refused)."""
        from .. import features as ft
        cur = self._feat_current()
        if cur is None:
            return
        (r, p), (kind, i) = cur
        src = copy.deepcopy(p["sources"][0])
        if kind == "datum":
            nm = src["datums"][i]["name"]
            users = ft.plane_users(src, nm)
            if users:
                self.error("Features", f"plane '{nm}' is used by: {', '.join(users)}")
                return
            src["datums"].pop(i)
        else:
            src["cuts"].pop(i)
        for k in ("datums", "cuts"):
            if k in src and not src[k]:
                src.pop(k)
        self._feat_apply(p["name"], src)

    # ------------------------------------------------------------------ picking a face with the mouse
    def start_face_pick(self, part_name, src, callback):
        """"Face" mode: a click on the part (3D view) calls callback({"point", "normal", "cyl"}) in coordinates of
        the part (outward normal of the seen face), or callback(None).
        """
        if self.mesh is None:
            self.error("Select face", "no geometry displayed")
            return
        self._face_pick = (part_name, copy.deepcopy(src), callback)
        self._pick_target = "face"
        self._pick_prev = self.select_action.isChecked()
        if self.tabs.currentIndex() != self.parts_tab_index:
            self.tabs.setCurrentIndex(self.parts_tab_index)
        self.picker.set_active(True)
        self.statusBar().showMessage(f"Select face: click a face of part '{part_name}' in the 3D view")

    def start_line_pick(self, part_name, callback):
        """Pick a straight line of the part in the 3D view: callback(end points (2, 3) in coordinates of the source,
        or None).
        """
        from ..case import part_edges
        part = next((p for p in self.case["parts"] if p["name"] == part_name), None)
        if part is None or self.mesh is None:
            self.error("Select line", "no geometry displayed")
            return
        loc_part = {**part, "translate": [0.0, 0.0, 0.0], "transforms": [],
                    "sources": [{k: v for k, v in s_.items() if k != "transforms"} for s_ in part["sources"]]}
        glob, loc = part_edges(part), part_edges(loc_part)
        keep = []
        for i, e in enumerate(loc):
            P = np.asarray(e["pts"], float)
            d = P[-1] - P[0]
            L = float(np.linalg.norm(d))
            if L <= 0:
                continue
            dev = np.linalg.norm(np.cross(P - P[0], d / L), axis=1).max() if len(P) > 2 else 0.0
            if dev <= 1e-6 * L:
                keep.append(i)
        if not keep:
            self.error("Select line", "no straight line on this part")
            return
        cand = [dict(glob[i], _i=i) for i in keep]

        def done(e):
            """Line picked: its end points passed to the callback."""
            callback(None if e is None else np.asarray(loc[e["_i"]]["pts"], float)[[0, -1]])
        self.start_edge_pick(cand, done)

    def _face_pick_cancel(self):
        """Cancel a face pick in progress."""
        if getattr(self, "_face_pick", None) is not None:
            self._face_pick = None
            if self._pick_target == "face":
                self._pick_target = None
                if not self._pick_prev:
                    self.picker.set_active(False)

    def _finish_face_pick(self, rect):
        """Face pick finished: face under the cursor in coordinates of the part."""
        from .. import features as ft
        from ..case import _place
        name, src, cb = self._face_pick
        self._face_pick = None
        if not self._pick_prev:
            self.picker.set_active(False)
        part = next((p for p in self.case["parts"] if p["name"] == name), None)
        res = None
        try:
            if part is None:
                raise ValueError(f"part '{name}' no longer exists")
            nodes, tri, _ = ft.solid_surface(src)
            P = _place(nodes, src, part)
            W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
            cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
            M = picking.camera_matrix(self.plotter.renderer)
            res = ft.pick_face(nodes, tri, P, M, W, H, cx, cy,
                            np.asarray(self.plotter.camera_position[0], float),
                            lambda X: _place(X, src, part), ft.cylinders(src))
        except Exception as exc:  # noqa: BLE001
            self.error("Select face", exc)
        self.statusBar().showMessage("Face: " + (("cylindrical face " + res["cyl"]["label"]) if res and res.get("cyl")
                                                 else "flat face") if res else "Select face: no face under the cursor",
                                     6000)
        cb(res)

    def _seeds_changed(self):
        """Seeds modified in the (non-modal) Mesh dialog: preview in the 3D view."""
        self._seed_key = None
        self.refresh_view()

    def _draw_seeds(self):
        """Seeds of the lines (Mesh tab): planned division points, in red on the lines with an imposed seed, in yellow
        elsewhere (element size / divisions).
        """
        from ..case import seed_points
        cb = getattr(self, "show_seeds_cb", None)
        if cb is None or not cb.isChecked() or self.tabs.currentIndex() != getattr(self, "mesh_tab_index", -1):
            return
        live = {}
        d = getattr(self, "_mesh_dlg", None)
        if d is not None and d.isVisible():                   # current settings of the Mesh dialog
            try:
                pr = d.result_part()
                live[pr["name"]] = pr
            except Exception:  # noqa: BLE001
                pass
        off = self._hidden_parts()
        key = (_parts_key(self.case["parts"]), json.dumps(live, sort_keys=True, default=str), tuple(sorted(off)))
        if getattr(self, "_seed_key", None) != key:
            from ..case import needs_mesh_seeds
            parts = [live.get(p["name"], p) for p in self.case["parts"] if is_enabled(p) and p["name"] not in off]

            def collect(use_mesh):
                """Seed points (imposed, default) of the shown parts."""
                pts_s, pts_d = [], []
                for q in parts:
                    try:
                        for e in seed_points(q, use_mesh=use_mesh):
                            (pts_s if e["seeded"] else pts_d).append(e["pts"])
                    except Exception:  # noqa: BLE001
                        continue
                return (np.vstack(pts_s) if pts_s else None, np.vstack(pts_d) if pts_d else None)
            self._seed_pts = collect(False)                 # immediate preview (planned positions)
            self._seed_key = key
            try:
                slow = any(needs_mesh_seeds(q) for q in parts)
            except Exception:  # noqa: BLE001
                slow = False
            if slow:                                         # actual positions: mesh in the background
                self._seed_job(key, lambda: collect(True))
        seeded, other = getattr(self, "_seed_pts", (None, None))
        for P, col, sz in ((other, "#e0b000", 6), (seeded, "#ff2d55", 8)):
            if P is None:
                continue
            try:
                self.plotter.add_points(P, color=col, point_size=sz, render_points_as_spheres=True, reset_camera=False,
                                        pickable=False)
            except Exception:  # noqa: BLE001
                pass

    def _seed_job(self, key, func):
        """Background computation of the seed points."""
        self._bg_view_job("_seed_pts", "_seed_key", key, func)

    def _bg_view_job(self, attr, key_attr, key, func):
        """Slow computation of an element of the view (seeds, partitions of the parts with a side pocket, read on the
        mesh) in a separate thread: the view is refreshed when it is ready, if the settings have not changed in the
        meantime (attr: result, key_attr: key of the settings).
        """
        import threading
        box = {}
        jobs = self.__dict__.setdefault("_bg_jobs", {})
        jobs[attr] = key

        def work():
            """Worker thread running func."""
            try:
                box["res"] = func()
            except BaseException:  # noqa: BLE001
                pass
        th = threading.Thread(target=work, daemon=True)
        th.start()

        def poll():
            """Timer: refresh the view when the result is ready."""
            if th.is_alive():
                QtCore.QTimer.singleShot(150, poll)
                return
            if "res" in box and getattr(self, key_attr, None) == key and jobs.get(attr) == key:
                setattr(self, attr, box["res"])
                self.refresh_view()
        QtCore.QTimer.singleShot(150, poll)

    def _draw_datums(self):
        """Construction planes of the sketched parts (Parts tab), translucent squares."""
        from .. import features as ft
        from ..case import _place
        cb = getattr(self, "show_datums_cb", None)
        if cb is None or not cb.isChecked() or self.tabs.currentIndex() != self.parts_tab_index:
            return
        off = self._hidden_parts()
        for p in self.case["parts"]:
            srcs = p.get("sources", [])
            if not is_enabled(p) or p["name"] in off or len(srcs) != 1 or srcs[0].get("source") != "sketch":
                continue
            src = srcs[0]
            if not ft.datums(src):
                continue
            try:
                lo, hi = ft._Base(src).bbox()
            except Exception:  # noqa: BLE001
                continue
            c0 = 0.5 * (lo + hi)
            size = 0.75 * float(np.linalg.norm(hi - lo)) or 1e-2
            for d in ft.datums(src):
                try:
                    fr = ft.compute_datum(src, d)
                    c = c0 - float((c0 - fr.O) @ fr.N) * fr.N
                    Q = _place(np.array([c - 0.5 * size * (fr.U + fr.V), c + 0.5 * size * (fr.U - fr.V),
                                         c + 0.5 * size * (fr.U + fr.V), c - 0.5 * size * (fr.U - fr.V),
                                         c, c + 0.25 * size * fr.N]), src, p)
                    sq = pv.PolyData(Q[:4], faces=np.array([4, 0, 1, 2, 3]))
                    self.plotter.add_mesh(sq, color="#e0a030", opacity=0.18, reset_camera=False, pickable=False)
                    self.plotter.add_lines(np.vstack([Q[0], Q[1], Q[1], Q[2], Q[2], Q[3], Q[3], Q[0], Q[4], Q[5]]),
                                           color="#c07800", width=1.5)
                    self.plotter.add_point_labels(Q[2:3], [d["name"]], font_size=10, text_color="#a06000",
                                                  shape_opacity=0.0, show_points=False, always_visible=True)
                except Exception:  # noqa: BLE001
                    continue

    def _mesh_set(self, on: bool, every: bool = False, rows=None):
        """Mesh (on) or bring back to the geometry only the chosen parts (rows of the Mesh table)."""
        rows = list(range(len(self.case["parts"]))) if every else (rows if rows is not None else self._selected_mesh_rows())
        if not rows:
            self.error("Mesh", "select one or more parts in the table (Ctrl + click)")
            return False
        for r in rows:
            p = self.case["parts"][r]
            if on:
                p.pop("meshed", None)
            else:
                p["meshed"] = False
        ok = self.regenerate_mesh()
        if ok:
            self.statusBar().showMessage(f"{len(rows)} part(s) " + ("meshed" if on else "back to geometry only"), 6000)
        return ok

    def _mesh_edit(self):
        """Mesh tab: mesh and element settings of the selected part (non-modal dialog: the 3D view stays accessible,
        to pick lines with the mouse).
        """
        from .widgets import MeshDialog
        rows = self._selected_mesh_rows()
        if len(rows) != 1:
            self.error("Mesh", "select one part in the table")
            return
        r = rows[0]
        if getattr(self, "_mesh_dlg", None) is not None and self._mesh_dlg.isVisible():
            self._mesh_dlg.raise_(); self._mesh_dlg.activateWindow()
            return
        name = self.case["parts"][r]["name"]
        old_src = copy.deepcopy(self.case["parts"][r].get("sources", []))
        d = MeshDialog(self.case["parts"][r], self._materials(), self)
        d.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        d.accepted.connect(lambda: self._mesh_edit_done(name, old_src, d))
        d.finished.connect(lambda *_: (self._edge_pick_cancel(), setattr(self, "_mesh_dlg", None),
                                       self._seeds_changed()))
        self._mesh_dlg = d
        d.show()

    def _mesh_edit_done(self, name, old_src, d):
        """Mesh dialog validated: settings stored in the part (all the plies of a laminate) and mesh rebuilt."""
        r = next((i for i, p in enumerate(self.case["parts"]) if p["name"] == name), None)
        if r is None:
            self.error("Mesh", f"part '{name}' no longer exists")
            return
        part = d.result_part()
        part.pop("meshed", None)                       # settings validated: the part is meshed
        # laminate with one part per ply: same base ply for all the parts of the laminate
        if len(old_src) == 1 and old_src[0].get("source") == "composite" and part["sources"][0].get("base") \
                != old_src[0].get("base"):
            key = lambda s_: {k: v for k, v in s_.items() if k != "ply"}            # noqa: E731
            n = 0
            for i, q in enumerate(self.case["parts"]):
                qs = q.get("sources", [])
                if i != r and len(qs) == 1 and qs[0].get("source") == "composite" and key(qs[0]) == key(old_src[0]):
                    qs[0]["base"] = copy.deepcopy(part["sources"][0]["base"])
                    q.pop("meshed", None)
                    n += 1
            if n:
                self.statusBar().showMessage(f"Elementary ply mesh applied to the {n + 1} plies of the laminate", 8000)
        self._set_part(r, part)

    # ------------------------------------------------------------------ picking a line with the mouse
    def start_edge_pick(self, edges, callback):
        """"Line" mode: the lines of the part are highlighted in the 3D view; a click picks the nearest one (on the
        screen) and calls callback(line); click in empty space: callback(None).
        """
        self._edge_pick = (edges, callback)
        self._pick_target = "edge"
        self._pick_prev = self.select_action.isChecked()
        if self.tabs.currentIndex() == self.results_tab_index:
            self.tabs.setCurrentIndex(self.mesh_tab_index)
        self.picker.set_active(True)
        self.statusBar().showMessage("Select line: click a highlighted line of the part in the 3D view "
                                     "(click elsewhere to cancel)")
        self.refresh_view()

    def _edge_pick_cancel(self):
        """Cancel a line pick in progress."""
        if getattr(self, "_edge_pick", None) is not None:
            self._edge_pick = None
            if self._pick_target == "edge":
                self._pick_target = None
                if not self._pick_prev:
                    self.picker.set_active(False)
            self.refresh_view()

    def _live_parts(self):
        """Parts of the model with the current settings of the (non-modal) Mesh dialog, and cache key."""
        live = {}
        d = getattr(self, "_mesh_dlg", None)
        if d is not None and d.isVisible():
            try:
                pr = d.result_part()
                live[pr["name"]] = pr
            except Exception:  # noqa: BLE001
                pass
        off = self._hidden_parts()
        parts = [live.get(p["name"], p) for p in self.case["parts"] if is_enabled(p) and p["name"] not in off]
        key = (_parts_key(self.case["parts"]), json.dumps(live, sort_keys=True, default=str), tuple(sorted(off)))
        return parts, key

    def _draw_partitions(self):
        """Partition lines (drawn, Smart partition, sweep cuts) of the sketched parts, in purple, before meshing -
        current settings of the Mesh dialog included; parts with a side pocket: partitions of the meshing regions,
        computed in the background.
        """
        from ..case import partition_lines, needs_mesh_seeds
        parts, key = self._live_parts()
        if getattr(self, "_part_lines_key", None) != key:

            def collect(use_mesh):
                """Partition polylines of the shown parts."""
                segs = []
                for q in parts:
                    try:
                        for P in partition_lines(q, use_mesh=use_mesh):
                            segs.append(np.repeat(np.asarray(P, float), 2, axis=0)[1:-1])
                    except Exception:  # noqa: BLE001
                        continue
                return np.vstack(segs) if segs else None
            self._part_lines = collect(False)
            self._part_lines_key = key
            try:
                slow = any(needs_mesh_seeds(q) for q in parts)
            except Exception:  # noqa: BLE001
                slow = False
            if slow:
                self._bg_view_job("_part_lines", "_part_lines_key", key, lambda: collect(True))
        if self._part_lines is not None:
            try:
                self.plotter.add_lines(self._part_lines, color="#9a3cc8", width=2)
            except Exception:  # noqa: BLE001
                pass

    def _draw_edge_pick(self):
        """Highlight the candidate lines of a line pick."""
        ep = getattr(self, "_edge_pick", None)
        if not ep:
            return
        for e in ep[0]:
            try:
                self.plotter.add_lines(np.repeat(e["pts"], 2, axis=0)[1:-1], color="#ff8c00", width=4)
            except Exception:  # noqa: BLE001
                pass

    def _finish_edge_pick(self, rect):
        """Line pick finished: nearest line on the screen (15 pixels) passed to the callback."""
        edges, cb = self._edge_pick
        self._edge_pick = None
        if not self._pick_prev:
            self.picker.set_active(False)
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        best, bd = None, 15.0                          # tolerance: 15 pixels
        try:
            M = picking.camera_matrix(self.plotter.renderer)
            for e in edges:
                xq, yq, _ = picking.project_to_widget(np.asarray(e["pts"], float), M, W, H)
                A = np.column_stack([xq[:-1], yq[:-1]]); B = np.column_stack([xq[1:], yq[1:]])
                d = B - A
                L2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-12)
                t = np.clip(((cx - A[:, 0]) * d[:, 0] + (cy - A[:, 1]) * d[:, 1]) / L2, 0.0, 1.0)
                dist = np.hypot(A[:, 0] + t * d[:, 0] - cx, A[:, 1] + t * d[:, 1] - cy).min()
                if dist < bd:
                    best, bd = e, float(dist)
        except Exception as exc:  # noqa: BLE001
            self.error("Select line", exc)
        self.statusBar().showMessage(f"Line: {best['label']}" if best else "Select line: no line under the cursor",
                                     5000)
        self.refresh_view()
        cb(best)

    def _part_controls(self):
        """Hourglass, distortion and geometric erosion applied to all the selected parts."""
        from .widgets import ElementControlsDialog, apply_element_controls
        rows = self._selected_mesh_rows()
        if not rows:
            self.error("Element controls", "select one or more parts in the Mesh table (Ctrl + click)")
            return
        parts = [self.case["parts"][r] for r in rows]
        d = ElementControlsDialog(parts, self)
        if not d.exec():
            return
        apply_element_controls(parts, d.result_settings())
        self._fill_tables()

    def _part_delete(self):
        """Delete the selected parts (after confirmation)."""
        rows = self._selected_part_rows()
        if not rows:
            return
        for r in reversed(rows):
            del self.case["parts"][r]
        self.regenerate_mesh()

    def _part_merge(self):
        """Merge the selected parts into one part (sources gathered)."""
        rows = self._selected_part_rows()
        if len(rows) < 2:
            self.error("Merge", "select at least two parts in the table (Ctrl + click)")
            return
        parts = [self.case["parts"][r] for r in rows]
        sources = []
        for p in parts:                     # the position (assembly) of each part follows its sources
            for src in p["sources"]:
                src = copy.deepcopy(src)
                src["transforms"] = list(src.get("transforms", []))
                if any(v != 0 for v in p.get("translate", [0, 0, 0])):
                    src["transforms"].append({"type": "translate", "vector": list(p["translate"])})
                src["transforms"] += copy.deepcopy(p.get("transforms", []))
                sources.append(src)
        merged = {"name": parts[0]["name"], "material": parts[0].get("material", ""), "sources": sources,
                  "translate": [0.0, 0.0, 0.0], "transforms": [],
                  "merge_tol": max(p.get("merge_tol", 1e-9) for p in parts)}
        for r in reversed(rows[1:]):
            del self.case["parts"][r]
        self.case["parts"][rows[0]] = merged
        self.regenerate_mesh()

    def import_files(self):
        """Import mesh / CAD / .inp files as parts (with interactions, conditions and materials of the .inp)."""
        cad = " ".join(f"*{e}" for e in CAD_EXTENSIONS)
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Import meshes or geometries", str(self._base_dir()),
            f"Meshes and CAD (*.inp *.npz {cad});;.inp files (*.inp);;numpy (*.npz);;CAD STEP / IGES / BREP ({cad})")
        if not paths:
            return
        if any(Path(p).suffix.lower() in CAD_EXTENSIONS for p in paths) and not gmsh_available():
            self.error("CAD import", "meshing CAD files requires Gmsh.\n"
                                     "Install it with:  pip install gmsh   then restart the interface.")
            return
        d = ImportDialog(paths, self)
        if not d.exec():
            return
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                new = parts_from_files(paths, merge=d.merge.isChecked(), scale=d.scale.value(),
                                       existing_names=[p["name"] for p in self.case["parts"]],
                                       mesh_size=d.mesh_size.value(), element=d.cad_elem.currentData())
                for p_ in new:                           # CAD: geometry only, mesh in the Mesh tab
                    if any(s_.get("source") == "cad" for s_ in p_.get("sources", [])):
                        p_["meshed"] = False
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            self.error("Import", exc)
            return
        new_mats, mat_msgs = {}, []
        if d.with_mat.isChecked():
            for path in paths:
                if Path(path).suffix.lower() != ".inp":
                    continue
                try:
                    mats, msgs = materials_from_inp(path, scale=d.scale.value())
                except Exception as exc:  # noqa: BLE001
                    mat_msgs.append(f"{Path(path).name}: materials not imported ({exc})")
                    continue
                have = {k.lower() for k in self.case["materials"]} | {k.lower() for k in new_mats}
                kept = [k for k in mats if k.lower() in have]
                for k, v in mats.items():
                    if k.lower() not in have:
                        new_mats[k] = v
                mat_msgs += [f"{Path(path).name}: {m}" for m in msgs]
                if kept:
                    mat_msgs.append(f"{Path(path).name}: existing materials kept: {', '.join(kept)}")
        if new_mats:
            try:
                self._commit_material()
            except ValueError:
                pass
            self.case["materials"].update(new_mats)
            self._fill_material_list(select=self.current_material)
        mat = next(iter(self.case["materials"]), "")
        lower = {k.lower(): k for k in self.case["materials"]}
        for p in new:                       # material of the section of the .inp if it exists in the case (same name)
            p["material"] = lower.get(str(p.pop("inp_material", "")).lower(), mat)
        new_its, int_msgs = [], []
        if not d.merge.isChecked() and d.with_int.isChecked():
            taken = [i["name"] for i in self.case.get("interactions", [])]
            for path in paths:
                if Path(path).suffix.lower() != ".inp":
                    continue
                try:
                    its, msgs = interactions_from_inp(path, new, scale=d.scale.value(), existing_names=taken)
                except Exception as exc:  # noqa: BLE001
                    int_msgs.append(f"{Path(path).name}: interactions not imported ({exc})")
                    continue
                taken += [i["name"] for i in its]
                new_its += its
                int_msgs += [f"{Path(path).name}: {m}" for m in msgs]
        new_cond = []
        if not d.merge.isChecked() and d.with_bc.isChecked():
            for path in paths:
                if Path(path).suffix.lower() != ".inp":
                    continue
                try:
                    data, msgs = conditions_from_inp(path, new, scale=d.scale.value())
                except Exception as exc:  # noqa: BLE001
                    int_msgs.append(f"{Path(path).name}: conditions not imported ({exc})")
                    continue
                new_cond.append(data)
                int_msgs += [f"{Path(path).name}: {m}" for m in msgs]
        replace = False
        if self._is_default_generator_case():
            r = QtWidgets.QMessageBox.question(self, "Import",
                                               "Replace the example bar with the imported meshes?")
            replace = r == QtWidgets.QMessageBox.StandardButton.Yes
        if replace:
            self.case["parts"] = new
            self.case["bcs"] = []
            self.case["initial_velocities"] = []
            self.case["initial_temperatures"] = []
            self.case["interactions"] = []
            self.case["interaction_properties"] = []
        else:
            self.case["parts"] += new
        self.case.setdefault("interactions", []).extend(new_its)
        new_props = properties_from_import(self.case, new_its)
        if new_props:
            int_msgs.append(f"{len(new_props)} interaction propert{'ies' if len(new_props) > 1 else 'y'} created from "
                            "the *Surface Interaction blocks and assigned to the imported interactions ("
                            + ", ".join(new_props[:6]) + (", …" if len(new_props) > 6 else "")
                            + "): edit them once in Interactions > Interaction properties")
        for data in new_cond:
            merge_imported(self.case, data)
        if self.regenerate_mesh(reset_camera=True):
            self.statusBar().showMessage(f"{len(new)} part(s) imported"
                                         + (f", {len(new_its)} interaction(s)" if new_its else ""), 8000)
        int_msgs = mat_msgs + int_msgs
        if int_msgs:
            QtWidgets.QMessageBox.information(self, "Import .inp", "\n".join(f"• {m}" for m in int_msgs)
                                              + "\n\nCheck them in the Materials, Interactions, Boundary conditions, "
                                                "Initial conditions and Loads tabs.")

    def _is_default_generator_case(self):
        """Is the case still the default single generated bar?"""
        p = self.case["parts"]
        return len(p) == 1 and p[0]["name"] == "Bar" and p[0]["sources"][0].get("source") == "generator"

    # ======================================================================
    # Materials
    # ======================================================================
    def _fill_material_list(self, select=None):
        """Refill the list of materials (select: name to select)."""
        self.mat_list.blockSignals(True)
        self.mat_list.clear()
        names = list(self.case["materials"])
        for n in names:
            spec = self.case["materials"][n]
            it = QtWidgets.QListWidgetItem(n)
            it.setToolTip(f"{matlib.family_label(spec)} — {matlib.describe(spec)}")
            self.mat_list.addItem(it)
        self.mat_list.blockSignals(False)
        if names:
            i = names.index(select) if select in names else 0
            self.current_material = None
            self.mat_list.setCurrentRow(i)
            self._mat_selected(i)

    def _commit_material(self):
        """Store the material being edited into the case."""
        name = self.current_material
        if name is None or name not in self.case["materials"]:
            return
        try:
            spec = self.mat_editor.get_spec()
        except (ValueError, KeyError) as exc:
            raise ValueError(f"material '{name}': {exc}") from None
        self.case["materials"][name] = spec

    def _mat_selected(self, row, *_):
        """Material selected in the list: shown in the editor (the previous one stored)."""
        names = list(self.case["materials"])
        if self.current_material is not None and self.current_material in self.case["materials"]:
            try:
                self._commit_material()
            except ValueError as exc:
                self.error("Material", exc)
                self.mat_list.blockSignals(True)
                self.mat_list.setCurrentRow(names.index(self.current_material))
                self.mat_list.blockSignals(False)
                return
        if row < 0 or row >= len(names):
            self.current_material = None
            return
        self.current_material = names[row]
        self.mat_editor.current_name = names[row]
        self.mat_editor.set_spec(self.case["materials"][names[row]])
        used = [p["name"] for p in self.case["parts"] if p.get("material") == names[row]]
        self.mat_used.setText("Used by: " + (", ".join(used) if used else "no part"))

    def _unique_mat_name(self, base):
        """Unique material name from base."""
        n, k = base, 2
        while n in self.case["materials"]:
            n = f"{base}-{k}"; k += 1
        return n

    def _mat_new(self):
        """New material (default metal)."""
        try:
            self._commit_material()
        except ValueError as exc:
            self.error("Material", exc); return
        name = self._unique_mat_name("Material")
        self.case["materials"][name] = matlib.default_material()
        self._fill_material_list(select=name)

    def _mat_dup(self):
        """Duplicate the current material."""
        if self.current_material is None:
            return
        try:
            self._commit_material()
        except ValueError as exc:
            self.error("Material", exc); return
        name = self._unique_mat_name(self.current_material)
        self.case["materials"][name] = copy.deepcopy(self.case["materials"][self.current_material])
        self._fill_material_list(select=name)

    def _mat_rename(self):
        """Rename the current material (references in the parts updated)."""
        old = self.current_material
        if old is None:
            return
        new, ok = QtWidgets.QInputDialog.getText(self, "Rename", "New name:", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        if new in self.case["materials"]:
            self.error("Material", f"'{new}' already exists"); return
        try:
            self._commit_material()
        except ValueError as exc:
            self.error("Material", exc); return
        self.case["materials"] = {(new if k == old else k): v for k, v in self.case["materials"].items()}
        for p in self.case["parts"]:
            if p.get("material") == old:
                p["material"] = new
        self.current_material = None
        self._fill_material_list(select=new)
        self._fill_tables()

    def _mat_from_library(self):
        """Add materials from the library."""
        try:
            self._commit_material()
        except ValueError as exc:
            self.error("Material", exc); return
        d = MaterialLibraryDialog(self)
        if d.exec() != QtWidgets.QDialog.DialogCode.Accepted or not d.chosen:
            return
        last = None
        for name, spec in d.chosen:
            last = self._unique_mat_name(name)
            self.case["materials"][last] = matlib.normalize(spec)
        self._fill_material_list(select=last)
        self._fill_tables()

    def _mat_to_library(self):
        """Save the current material into the personal library."""
        from .. import matdb
        name = self.current_material
        if name is None:
            return
        try:
            self._commit_material()
        except ValueError as exc:
            self.error("Material", exc); return
        default = self.case["materials"][name].get("preset") or name
        if default in matlib.PRESETS:
            default = default + " (modified)"
        new, ok = QtWidgets.QInputDialog.getText(self, "Save to library",
                                                 "Name in the library:", text=default)
        new = new.strip()
        if not ok or not new:
            return
        spec = copy.deepcopy(self.case["materials"][name])
        try:
            matdb.save_material(new, spec)
        except FileExistsError:
            r = QtWidgets.QMessageBox.question(self, "Library", f"'{new}' already exists. Replace it?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            matdb.save_material(new, spec, overwrite=True)
        except (ValueError, OSError) as exc:
            self.error("Library", exc); return
        self.statusBar().showMessage(f"'{new}' saved in {matdb.db_path()}", 8000)

    def _mat_del(self):
        """Delete the current material (refused while used by a part)."""
        name = self.current_material
        if name is None:
            return
        used = [p["name"] for p in self.case["parts"] if p.get("material") == name]
        if used:
            self.error("Material", f"'{name}' is used by: {', '.join(used)}")
            return
        del self.case["materials"][name]
        self.current_material = None
        self._fill_material_list()

    # ======================================================================
    # Loads and amplitudes
    # ======================================================================
    def _fill_load_tables(self):
        """Refill the tables of loads and amplitudes."""
        t = self.load_table
        t.setRowCount(0)
        for i, ld in enumerate(self.case.get("loads", [])):
            t.insertRow(i)
            if ld["kind"] in ("pressure", "traction"):
                kind, val = LOAD_LABELS[ld["kind"]], f"{float(ld['value']):.4g} Pa"
                if ld["kind"] == "traction":
                    dd = ld.get("direction", [0, 0, -1])
                    val += f" along ({dd[0]:.3g}, {dd[1]:.3g}, {dd[2]:.3g})"
                sp = ld.get("spatial") or {}
                if sp.get("mapping", "none") != "none":
                    val += f" × f = {sp.get('expr', '')} ({sp['mapping']})"
                sup = ldlib.describe_surface(ld["surface"])
                if ld["surface"].get("type") == "nodes":
                    sup += " : " + describe_selection(ld["surface"]["selection"])
                if self.mesh is not None:
                    try:
                        nf = ldlib.surface_faces(self.mesh, ld["surface"], select_nodes)[0].shape[0]
                        sup += f" — {nf} face(s)"
                    except Exception:  # noqa: BLE001
                        sup += " — ⚠ invalid surface"
            else:
                v = ld["vector"]
                kind = LOAD_LABELS.get(ld["kind"], ld["kind"])
                vtxt = f"({v[0]:.4g}, {v[1]:.4g}, {v[2]:.4g})"
                if ld["kind"] == "moment":
                    val = vtxt + " N·m"
                elif ld["kind"] == "gravity":
                    val = vtxt + " m/s²"
                else:
                    val = vtxt + " N " + ("in total" if ld.get("distribution", "total") == "total" else "per node")
                sup = describe_selection(ld.get("selection", {"type": "all"}))
                if self.mesh is not None:
                    try:
                        sup += f" — {select_nodes(self.mesh, ld.get('selection', {'type': 'all'})).size} node(s)"
                    except Exception:  # noqa: BLE001
                        sup += " — ⚠ invalid selection"
            t.setItem(i, 0, table_item(ld["name"]))
            t.setItem(i, 1, table_item(kind))
            t.setItem(i, 2, table_item(val))
            t.setItem(i, 3, table_item(ld.get("amplitude") or "constant"))
            t.setItem(i, 4, table_item(sup))
        t.resizeColumnsToContents()
        t = self.amp_table
        t.setRowCount(0)
        for i, a in enumerate(self.case.get("amplitudes", [])):
            t.insertRow(i)
            t.setItem(i, 0, table_item(a["name"]))
            t.setItem(i, 1, table_item(ldlib.describe_amplitude(a)))
        t.resizeColumnsToContents()

    # --- sets ----------------------------------------------------------------
    def _fill_set_table(self):
        """Refill the table of sets."""
        t = self.set_table
        t.setRowCount(0)
        for i, st in enumerate(self.case.get("sets", [])):
            t.insertRow(i)
            n = "?"
            if self.mesh is not None:
                try:
                    from ..sets import evaluate_set
                    n = str(evaluate_set(self.mesh, st, select_nodes).size)
                except Exception:  # noqa: BLE001
                    n = "⚠"
            kind = "nodes" if st.get("kind", "node") == "node" else (
                "elements (" + ("all nodes" if st.get("rule", "all") == "all" else "one node") + ")")
            t.setItem(i, 0, table_item(st["name"]))
            t.setItem(i, 1, table_item(kind))
            t.setItem(i, 2, table_item(n))
            odt = float(st.get("output_dt", 0.0) or 0.0)
            t.setItem(i, 3, table_item(f"every {odt * 1e6:.4g} µs" if odt > 0 else "field frames"))
            t.setItem(i, 4, table_item(describe_selection(st["selection"])))
        t.resizeColumnsToContents()

    def _set_edit(self, r):
        """Edit the set r (or a new one if r is None)."""
        sets = self.case.setdefault("sets", [])
        if r is not None and not 0 <= r < len(sets):
            return
        item = sets[r] if r is not None else {"name": f"Set-{len(sets) + 1}", "kind": "node",
                                               "selection": {"type": "all"}}
        d = SetDialog(item, self._ctx(), self)
        if not d.exec():
            return
        new = d.item()
        if new["name"] in [x["name"] for i, x in enumerate(sets) if i != r]:
            self.error("Set", f"'{new['name']}' already exists"); return
        if r is None:
            sets.append(new)
        else:
            _keep_enabled(sets[r], new)
            sets[r] = new
        self._fill_tables()
        self.set_table.selectRow(len(sets) - 1 if r is None else r)
        self.refresh_view()

    def _set_from_sel(self, kind):
        """New set from the current manual selection (kind: node or element)."""
        el = getattr(self, "manual_elems", np.zeros(0, np.int64))
        if self.manual_sel.size == 0 and el.size == 0:
            self.error("Selection", "nothing selected: turn on 'Selection' in the 3D view (target: nodes, "
                                    "node or element by click, elements by area)")
            return
        sets = self.case.setdefault("sets", [])
        if el.size and (kind == "element" or self.manual_sel.size == 0):
            sel = {"type": "elements", "ids": el.tolist(), "nelem": self.mesh.nelem}
        else:
            sel = self._sel_item()
        item = {"name": f"Set-{len(sets) + 1}", "kind": kind, "selection": sel, "rule": "all"}
        d = SetDialog(item, self._ctx(), self)
        if d.exec():
            new = d.item()
            if new["name"] in [x["name"] for x in sets]:
                self.error("Set", f"'{new['name']}' already exists"); return
            sets.append(new)
            self._fill_tables()
            self.set_table.selectRow(len(sets) - 1)
            self.refresh_view()

    def _set_del(self):
        """Delete the selected set."""
        r = self.set_table.currentRow()
        sets = self.case.get("sets", [])
        if 0 <= r < len(sets):
            del sets[r]
            self._fill_tables(); self.refresh_view()

    def _draw_sets(self):
        """Highlight the selected set in the 3D view (Sets tab)."""
        if self.tabs.currentIndex() != self.sets_tab_index:
            return
        r = self.set_table.currentRow()
        sets = self.case.get("sets", [])
        if not 0 <= r < len(sets) or not is_enabled(sets[r]):
            return
        from ..sets import evaluate_set
        try:
            ids = evaluate_set(self.mesh, sets[r], select_nodes)
            if sets[r].get("kind", "node") == "node":
                ids = self._pickable(ids)
        except Exception:  # noqa: BLE001
            return
        if ids.size == 0:
            return
        if sets[r].get("kind", "node") == "node":
            self.plotter.add_points(self.mesh.nodes[ids], color="#ff7f00", point_size=9,
                                    render_points_as_spheres=True, reset_camera=False, pickable=False)
        else:
            grid = make_grid(self.mesh.nodes, self.mesh.blocks)
            self.plotter.add_mesh(grid.extract_cells(ids), color="#ff7f00", opacity=0.75, show_edges=True,
                                  reset_camera=False, pickable=False)

    def _amp_names(self):
        """Names of the amplitudes of the case."""
        return [a["name"] for a in self.case.get("amplitudes", [])]

    def _edit_load(self, index, item):
        """Edit a load in its dialog (index None: new load)."""
        d = LoadDialog(item, self._ctx(), self._amp_names(), self)
        if d.exec():
            loads = self.case.setdefault("loads", [])
            if index is None:
                loads.append(d.item())
            else:
                loads[index] = _keep_enabled(loads[index], d.item())
            self._fill_tables()
            self.load_table.selectRow(len(loads) - 1 if index is None else index)
            self.refresh_view()

    def _load_add(self):
        """New load of the chosen kind."""
        n = len(self.case.get("loads", [])) + 1
        kind = self.load_kind.currentData() if hasattr(self, "load_kind") else "force"
        self._edit_load(None, default_load(kind, n))

    def _load_from_sel(self, kind):
        """New load on the current node selection."""
        if self.manual_sel.size == 0:
            self.error("Selection", "no node selected: turn on 'Selection' in the 3D view")
            return
        n = len(self.case.get("loads", [])) + 1
        self._edit_load(None, default_load(kind or "force", n, selection=self._sel_item()))

    def _load_pick_surface(self):
        """Pick a surface in the 3D view for a pressure / traction."""
        if self.mesh is None:
            return
        self._pick_target = "surface"
        self._pick_prev = self.select_action.isChecked()
        self.picker.set_active(True)
        self.statusBar().showMessage("Click on a node of the surface to load in the 3D view")

    def _finish_surface_pick(self, rect):
        """Surface pick finished: geometric surface around the clicked node used for a new load."""
        if not self._pick_prev:
            self.picker.set_active(False)
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        r = 10
        try:
            M = picking.camera_matrix(self.plotter.renderer)
            cand = self._visible_nodes((cx - r, cy - r, cx + r, cy + r), W, H)
            ids = picking.nodes_in_rect(self.mesh.nodes, cand, M, W, H, (cx - r, cy - r, cx + r, cy + r))
            if ids.size == 0:
                self.statusBar().showMessage("No node under the cursor", 5000)
                return
            xq, yq, _ = picking.project_to_widget(self.mesh.nodes[ids], M, W, H)
            nd = int(ids[np.argmin((xq - cx) ** 2 + (yq - cy) ** 2)])
            point = self._surface_point(nd, cx, cy, M, W, H)
        except Exception as exc:  # noqa: BLE001
            self.error("Surface", exc)
            return
        part = next((p for p, (a, b) in self.mesh.part_ranges.items() if a <= nd < b), "")
        n = len(self.case.get("loads", [])) + 1
        surf = {"type": "seed", "point": [float(c) for c in point], "angle": 30.0}
        if part:
            surf["part"] = part
        kind = self.load_kind.currentData() if hasattr(self, "load_kind") else "pressure"
        self._edit_load(None, default_load(kind if kind in ("pressure", "traction") else "pressure", n,
                                           surface=surf))

    def _surface_point(self, nd, cx, cy, M, W, H):
        """Anchor point of the clicked surface: centre of the outer face containing the node whose projection is
        closest to the cursor (removes the ambiguity on a sharp edge).
        """
        faces, _ = ldlib.exterior_faces(self.mesh.blocks)
        fs = faces[np.any(faces == nd, axis=1)]
        if fs.shape[0] == 0:
            return self.mesh.nodes[nd]
        q = np.where(fs < 0, fs[:, [0]], fs)
        cen = self.mesh.nodes[q].mean(axis=1)
        nrm, _ = ldlib.face_normals(self.mesh.nodes, fs)
        cam = np.asarray(self.plotter.camera_position[0], dtype=float)
        facing = np.einsum("ij,ij->i", nrm, cam - cen) > 0          # faces turned towards the camera
        xq, yq, _ = picking.project_to_widget(cen, M, W, H)
        d = (xq - cx) ** 2 + (yq - cy) ** 2
        d = np.where(facing, d, d + 1e30)
        return cen[int(np.argmin(d))]

    def _load_edit(self):
        """Edit the selected load."""
        r = self.load_table.currentRow()
        if r >= 0:
            self._edit_load(r, self.case["loads"][r])

    def _load_del(self):
        """Delete the selected load."""
        r = self.load_table.currentRow()
        if r >= 0:
            del self.case["loads"][r]; self._fill_tables(); self.refresh_view()

    def _amp_edit(self, r):
        """Edit the amplitude r (or a new one if r is None)."""
        amps = self.case.setdefault("amplitudes", [])
        if r is not None and not 0 <= r < len(amps):
            return
        item = amps[r] if r is not None else {"name": f"Amplitude {len(amps) + 1}", "type": "table"}
        try:
            t_end = self.ctrl_fields["t_end"].value()
        except ValueError:
            t_end = float(self.case["control"]["t_end"])
        d = AmplitudeDialog(item, t_end, self)
        if not d.exec():
            return
        new = d.item()
        others = [a["name"] for i, a in enumerate(amps) if i != r]
        if new["name"] in others:
            self.error("Amplitude", f"'{new['name']}' already exists"); return
        if r is None:
            amps.append(new)
        else:
            old = amps[r]["name"]
            amps[r] = new
            for ld in self.case.get("loads", []) + self.case.get("bcs", []):  # renaming propagated to the users
                if ld.get("amplitude") == old:
                    ld["amplitude"] = new["name"]
        self._fill_tables()

    def _amp_del(self):
        """Delete the selected amplitude (refused while used)."""
        r = self.amp_table.currentRow()
        amps = self.case.get("amplitudes", [])
        if not 0 <= r < len(amps):
            return
        used = [ld["name"] for ld in self.case.get("loads", []) + self.case.get("bcs", [])
                if ld.get("amplitude") == amps[r]["name"]]
        if used:
            self.error("Amplitude", f"'{amps[r]['name']}' is used by: {', '.join(used)}")
            return
        del amps[r]
        self._fill_tables()

    def _draw_loads(self):
        """Loads tab: pressure faces (red, chosen load more opaque) and force arrows."""
        if self.tabs.currentIndex() != self.loads_tab_index:
            return
        p = self.plotter
        diag = float(np.linalg.norm(np.ptp(self.mesh.nodes, axis=0))) or 1.0
        cur = self.load_table.currentRow()
        for i, ld in enumerate(self.case.get("loads", [])):
            if not is_enabled(ld):
                continue
            try:
                if ld["kind"] in ("pressure", "traction"):
                    faces, own = ldlib.surface_faces(self.mesh, ld["surface"], select_nodes)
                    off = self._hidden_parts()
                    if off and faces.shape[0]:             # faces of the disabled parts: not shown
                        keep = np.array([self.mesh.block_parts[int(b)] not in off for b in own[:, 0]])
                        faces = faces[keep]
                    if faces.shape[0] == 0:
                        continue
                    tri = faces[:, 3] < 0
                    quads, tris = faces[~tri], faces[tri][:, :3]
                    cells = np.concatenate([np.column_stack([np.full(len(quads), 4), quads]).ravel(),
                                            np.column_stack([np.full(len(tris), 3), tris]).ravel()])
                    ctypes = np.concatenate([np.full(len(quads), 9), np.full(len(tris), 5)]).astype(np.uint8)
                    grid = pv.UnstructuredGrid(cells, ctypes, self.mesh.nodes)
                    p.add_mesh(grid, color="#e63946", opacity=0.85 if i == cur else 0.4, show_edges=i == cur,
                               reset_camera=False, pickable=False)
                    if i == cur:                              # arrows: direction of the applied pressure
                        nrm, _ = ldlib.face_normals(self.mesh.nodes, faces)
                        q = np.where(faces < 0, faces[:, [0]], faces)
                        cen = self.mesh.nodes[q].mean(axis=1)
                        step = max(1, len(faces) // 120)
                        if ld["kind"] == "traction":
                            dd = np.asarray(ld.get("direction", [0, 0, -1]), dtype=float)
                            dd = dd / (np.linalg.norm(dd) or 1.0) * (1 if float(ld.get("value", 0.0)) >= 0 else -1)
                            d = np.tile(dd, (len(nrm[::step]), 1))
                        else:
                            d = -nrm[::step] if float(ld.get("value", 0.0)) >= 0 else nrm[::step]
                        p.add_arrows(cen[::step] - 0.06 * diag * d, d, mag=0.06 * diag,
                                     color="#9d0208", reset_camera=False, pickable=False)
                elif ld["kind"] == "moment":
                    idx = self._pickable(select_nodes(self.mesh, ld["selection"]))
                    if idx.size == 0:
                        continue
                    fv, _ = ldlib.moment_forces(self.mesh.nodes[idx], ld["vector"])
                    nf = np.linalg.norm(fv, axis=1)
                    step = max(1, idx.size // 150)
                    sel_ = np.arange(0, idx.size, step)
                    sel_ = sel_[nf[sel_] > 1e-12 * (nf.max() or 1.0)]
                    col = "#7b2cbf" if i != cur else "#3c096c"
                    if sel_.size:
                        dirs = fv[sel_] / nf[sel_, None]
                        p.add_arrows(self.mesh.nodes[idx[sel_]], dirs, mag=0.05 * diag, color=col,
                                     reset_camera=False, pickable=False)
                    vec = np.asarray(ld["vector"], dtype=float)       # axis of the moment (double arrow)
                    nv = np.linalg.norm(vec) or 1.0
                    c0 = self.mesh.nodes[idx].mean(axis=0)
                    p.add_arrows(c0[None, :], (vec / nv)[None, :], mag=0.15 * diag, color=col,
                                 reset_camera=False, pickable=False)
                    p.add_arrows((c0 + 0.03 * diag * vec / nv)[None, :], (vec / nv)[None, :], mag=0.12 * diag,
                                 color=col, reset_camera=False, pickable=False)
                elif ld["kind"] == "gravity":
                    idx = self._pickable(select_nodes(self.mesh, ld.get("selection", {"type": "all"})))
                    if idx.size == 0:
                        continue
                    vec = np.asarray(ld["vector"], dtype=float)
                    nv = np.linalg.norm(vec) or 1.0
                    c0 = self.mesh.nodes[idx].mean(axis=0)
                    p.add_arrows((c0 - 0.2 * diag * vec / nv)[None, :], (vec / nv)[None, :], mag=0.2 * diag,
                                 color="#b5838d" if i != cur else "#6d2e46", reset_camera=False, pickable=False)
                else:
                    idx = self._pickable(select_nodes(self.mesh, ld["selection"]))
                    if idx.size == 0:
                        continue
                    vec = np.asarray(ld["vector"], dtype=float)
                    nv = np.linalg.norm(vec) or 1.0
                    step = max(1, idx.size // 150)
                    pts = self.mesh.nodes[idx[::step]]
                    p.add_arrows(pts - 0.1 * diag * vec / nv, np.tile(vec / nv, (len(pts), 1)), mag=0.1 * diag,
                                 color="#2a9d8f" if i != cur else "#006d5b", reset_camera=False, pickable=False)
            except Exception:  # noqa: BLE001
                continue

    # ======================================================================
    # Manual selection
    # ======================================================================
    def _on_rect(self, rect, mods):
        """Area drawn in the view: line / face pick, results selection or manual selection of the model."""
        if self._pick_target == "edge" and getattr(self, "_edge_pick", None):   # picking a line (Mesh tab)
            self._pick_target = None
            self._finish_edge_pick(rect)
            return
        if self._pick_target == "face" and getattr(self, "_face_pick", None):   # picking a face (pockets, planes)
            self._pick_target = None
            self._finish_face_pick(rect)
            return
        if getattr(self, "measure_action", None) is not None and self.measure_action.isChecked():
            self._measure_click(rect)
            return
        if self.tabs.currentIndex() == self.results_tab_index:
            if self.results is None:
                self.statusBar().showMessage("Results view: load or compute results first", 6000)
                return
            rb = getattr(self, "res_sel_btn", None)
            selecting = (rb is not None and rb.isChecked()) or self.select_action.isChecked()
            if selecting and not self.probe_action.isChecked():   # the selection takes precedence (state resynchronised)
                if rb is not None and not rb.isChecked():
                    rb.blockSignals(True); rb.setChecked(True); rb.blockSignals(False)
                if getattr(self, "_shown", None) is None or self.frame is None:
                    self.statusBar().showMessage("Selection: display a result field first", 6000)
                    return
                self._res_select(rect, mods)
            elif self.probe_action.isChecked():
                self._probe_at(rect)
            return
        if self.mesh is None:
            return
        if self._pick_target is not None:
            self._finish_pick(rect)
            return
        if self.sel_target.currentData() != "nodes":
            self._model_pick(rect, mods)
            return
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        if x1 - x0 < 6 and y1 - y0 < 6:             # single click: small window around the cursor
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0, x1, y0, y1 = cx - 6, cx + 6, cy - 6, cy + 6
        try:
            M = picking.camera_matrix(self.plotter.renderer)
            if self.through_combo.currentData():
                cand = self._pickable(np.arange(self.mesh.nnode))
            else:
                cand = self._visible_nodes((x0, y0, x1, y1), W, H)
            circ = getattr(self.picker, "last_circle", None)
            if circ is not None:
                picked = picking.nodes_in_circle(self.mesh.nodes, cand, M, W, H, circ)
            else:
                picked = picking.nodes_in_rect(self.mesh.nodes, cand, M, W, H, (x0, y0, x1, y1))
        except Exception as exc:  # noqa: BLE001
            self.error("Selection", exc)
            return
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        mode = "add" if shift else "remove" if ctrl else (self.sel_mode.currentData() or "replace")
        self.set_manual_selection(picking.combine(self.manual_sel, picked, mode))

    def _visible_nodes(self, rect, W, H):
        """Nodes of the faces visible in the rectangle (VTK hardware selector); otherwise nodes of the outer surface.
        """
        surf_ids = np.asarray(self.surf.point_data["vtkOriginalPointIds"], dtype=np.int64)
        try:
            ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
            x0, y0, x1, y1 = rect
            area = (x0 * ratio, (H - y1) * ratio, x1 * ratio, (H - y0) * ratio)
            cells = picking.visible_cells(self.plotter.renderer, self.surf_actor, area)
            if cells.size == 0:
                return np.zeros(0, dtype=np.int64)
            src = getattr(self, "_shown_mesh", None)               # mesh actually displayed
            src = self.surf if src is None else src
            sub = src.extract_cells(cells)
            return self._pickable(np.unique(np.asarray(sub.point_data["vtkOriginalPointIds"], dtype=np.int64)))
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Visible-node selection unavailable ({exc}): "
                                         "surface nodes used", 8000)
            return self._pickable(surf_ids)

    def _hidden_parts(self):
        """Disabled parts: neither shown nor selectable."""
        return {p["name"] for p in self.case.get("parts", []) if not is_enabled(p)}

    def _pickable(self, ids):
        """Selectable nodes: those of the active parts."""
        off = self._hidden_parts()
        if not off or self.mesh is None:
            return ids
        keep = np.ones(self.mesh.nnode, bool)
        for p in off:
            if p in self.mesh.part_ranges:
                a, b = self.mesh.part_ranges[p]
                keep[a:b] = False
        ids = np.asarray(ids, dtype=np.int64)
        return ids[keep[ids]]

    def set_manual_selection(self, ids):
        """Set the manual node selection."""
        self.manual_sel = np.asarray(ids, dtype=np.int64)
        self._update_sel_label()
        self._draw_manual_selection()
        self.plotter.render()

    def _update_sel_label(self):
        """Label of the selection counts (model or results)."""
        if self.tabs.currentIndex() == self.results_tab_index and self.results is not None:
            n = getattr(self, "res_manual_sel", np.zeros(0)).size
            ne = getattr(self, "res_manual_elems", np.zeros(0)).size
        else:
            n, ne = self.manual_sel.size, getattr(self, "manual_elems", np.zeros(0)).size
        txt = f"  {n} node{'s' if n > 1 else ''}"
        if ne:
            txt += f", {ne} element{'s' if ne > 1 else ''}"
        self.sel_label.setText(txt + " selected")

    def _draw_manual_selection(self):
        """Draw the manual selection of the model."""
        if self.tabs.currentIndex() == self.results_tab_index or self.mesh is None:
            return
        if self.manual_sel.size:
            self.plotter.add_points(self.mesh.nodes[self.manual_sel], color=SEL_COLOR, point_size=11,
                                    render_points_as_spheres=True, name="manual_selection",
                                    reset_camera=False, pickable=False)
        else:
            self.plotter.remove_actor("manual_selection", render=False)
        el = getattr(self, "manual_elems", np.zeros(0, np.int64))
        if el.size and self.grid is not None:
            try:
                ge = np.asarray(self.grid.cell_data["elem_id"])
                cells = el if (len(ge) == self.mesh.nelem and el.max() < len(ge)) else np.nonzero(np.isin(ge, el))[0]
                sub = self.grid.extract_cells(cells)
                self.plotter.add_mesh(sub, color=SEL_COLOR, opacity=0.35, show_edges=True, edge_color=SEL_COLOR,
                                      line_width=3, name="manual_elems", reset_camera=False, pickable=False)
            except Exception:  # noqa: BLE001
                pass
        else:
            self.plotter.remove_actor("manual_elems", render=False)

    def _ctx(self):
        """Selection context (parts, sets, manual selection) for the dialogs."""
        el = getattr(self, "manual_elems", np.zeros(0, np.int64))
        if self.mesh is None:
            return SelectionContext(nnode=0, manual_ids=self.manual_sel)
        ctx = SelectionContext(self.mesh.part_names, sorted(self.mesh.nsets), self.manual_sel, self.mesh.nnode,
                               manual_elems=el, nelem=self.mesh.nelem)
        ctx.spatial_preview = self._spatial_preview
        return ctx

    def _spatial_preview(self, load: dict):
        """Spatial amplitude of a surface load: (number of faces, min factor, max factor); faces coloured by the factor
        in the model view.
        """
        faces, _ = ldlib.surface_faces(self.mesh, load["surface"], select_nodes)
        if faces.shape[0] == 0:
            raise ValueError("no exterior face selected")
        fac = ldlib.spatial_factors(load.get("spatial"), ldlib.face_centers(self.mesh.nodes, faces))
        if fac is None:
            fac = np.ones(faces.shape[0])
        tri = faces[:, 3] < 0
        cells = np.concatenate([np.c_[np.full(int(tri.sum()), 3), faces[tri, :3]].ravel(),
                                np.c_[np.full(int((~tri).sum()), 4), faces[~tri]].ravel()]).astype(np.int64)
        order = np.r_[np.nonzero(tri)[0], np.nonzero(~tri)[0]]
        poly = pv.PolyData(self.mesh.nodes, cells)
        poly.cell_data["f"] = fac[order]
        try:
            self.plotter.add_mesh(poly, scalars="f", cmap="jet", name="spatial_preview", show_edges=False,
                                  scalar_bar_args={"title": f"f ({load.get('name', '')})", "vertical": True,
                                                   "position_x": 0.86, "position_y": 0.1, "height": 0.8,
                                                   "width": 0.07, "color": th.color("text")},
                                  reset_camera=False)
            self.plotter.render()
            self.statusBar().showMessage("Spatial amplitude shown on the model (redrawn with the next view update)",
                                         8000)
        except Exception:  # noqa: BLE001 (optional display)
            pass
        return faces.shape[0], float(fac.min()), float(fac.max())

    # ------------------------------------------------------------------ click selection (node / element)
    def _target_changed(self):
        """Selection target changed (nodes, elements, parts)."""
        t = self.sel_target.currentData()
        self.sel_shape.setEnabled(t in ("nodes", "elems"))
        self.through_combo.setEnabled(t in ("nodes", "elems"))
        if hasattr(self, "sel_angle_action"):
            self.sel_angle_action.setVisible(t == "surface")

    def _clear_selection(self):
        """Clear the current selection (model or results)."""
        if self.tabs.currentIndex() == self.results_tab_index and self.results is not None:
            self.res_manual_elems = np.zeros(0, np.int64)
            self._set_res_selection(np.zeros(0, np.int64))
        else:
            self.manual_elems = np.zeros(0, np.int64)
            self.set_manual_selection(np.zeros(0, dtype=np.int64))

    def _clear_res_selection(self):
        """Clear the selection on the results."""
        self.res_manual_elems = np.zeros(0, np.int64)
        self._set_res_selection(np.zeros(0, np.int64))

    def _set_from_view(self):
        """Make a set from the current selection (model or results)."""
        if self.tabs.currentIndex() == self.results_tab_index:
            self.create_result_set()
            return
        kind = "element" if self.manual_elems.size and not self.manual_sel.size else "node"
        self._set_from_sel(kind)

    def _sel_mode(self, mods):
        """Selection mode of the modifiers: Shift adds, Ctrl removes, otherwise replace."""
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        return "add" if shift else "remove" if ctrl else (self.sel_mode.currentData() or "replace")

    def _pick_cell(self, actor, rect):
        """(cell index of the actor, 3D position) under the centre of rect; (-1, None) otherwise."""
        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
        except ImportError:                                  # older VTK versions
            from vtk import vtkCellPicker
        if actor is None:
            return -1, None
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(actor)
        picker.Pick(cx * ratio, (H - cy) * ratio, 0, self.plotter.renderer)
        cid = int(picker.GetCellId())
        try:
            self._last_pick_normal = np.array(picker.GetPickNormal(), dtype=float)
        except Exception:  # noqa: BLE001
            self._last_pick_normal = None
        return cid, (np.array(picker.GetPickPosition(), dtype=float) if cid >= 0 else None)

    @staticmethod
    def _elem_conn(blocks, g):
        """Connectivity of the element of global index g."""
        off = 0
        for _, c in blocks:
            if g < off + c.shape[0]:
                return c[g - off]
            off += c.shape[0]
        raise IndexError(g)

    @staticmethod
    def _centroids(points, blocks, elems):
        """Centres of the elements elems (global indices) for the coordinates points."""
        elems = np.asarray(elems, dtype=np.int64)
        out = np.zeros((elems.size, 3))
        off = 0
        for _, c in blocks:
            m = (elems >= off) & (elems < off + c.shape[0])
            if m.any():
                out[m] = points[c[elems[m] - off]].mean(axis=1)
            off += c.shape[0]
        return out

    def _area_elements(self, rect, actor, cell_elem, all_elems, points, blocks):
        """Elements designated by an area: visible faces (or centres through the thickness)."""
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        if x1 - x0 < 6 and y1 - y0 < 6:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0, x1, y0, y1 = cx - 6, cx + 6, cy - 6, cy + 6
        circ = getattr(self.picker, "last_circle", None)
        if self.through_combo.currentData():
            M = picking.camera_matrix(self.plotter.renderer)
            cen = self._centroids(points, blocks, all_elems)
            k = np.arange(all_elems.size)
            hit = (picking.nodes_in_circle(cen, k, M, W, H, circ) if circ is not None
                   else picking.nodes_in_rect(cen, k, M, W, H, (x0, y0, x1, y1)))
            return np.unique(all_elems[hit])
        ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
        cells = picking.visible_cells(self.plotter.renderer, actor, (x0 * ratio, (H - y1) * ratio,
                                                                     x1 * ratio, (H - y0) * ratio))
        cells = cells[cells < cell_elem.size]
        el = np.unique(cell_elem[cells])
        if circ is not None and el.size:              # circle: centre of the element in the circle
            M = picking.camera_matrix(self.plotter.renderer)
            cen = self._centroids(points, blocks, el)
            el = el[picking.nodes_in_circle(cen, np.arange(el.size), M, W, H, circ)]
        return el

    def _model_pick(self, rect, mods):
        """Click / area selection on the model: nodes, elements, parts or plane faces."""
        t = self.sel_target.currentData()
        shown = getattr(self, "_shown_mesh", None)
        if shown is None or self.surf_actor is None or "elem_id" not in shown.cell_data:
            return
        cell_elem = np.asarray(shown.cell_data["elem_id"], dtype=np.int64)
        mode = self._sel_mode(mods)
        try:
            if t == "elems":
                hidden = self._hidden_parts()
                keep = np.concatenate([np.full(c.shape[0], bp not in hidden) for (_, c), bp
                                       in zip(self.mesh.blocks, self.mesh.block_parts)]) if hidden else None
                all_el = np.arange(self.mesh.nelem) if keep is None else np.nonzero(keep)[0]
                el = self._area_elements(rect, self.surf_actor, cell_elem, all_el, self.mesh.nodes, self.mesh.blocks)
                self.manual_elems = picking.combine(self.manual_elems, el, mode)
            else:
                cid, pos = self._pick_cell(self.surf_actor, rect)
                if cid < 0 or cid >= cell_elem.size:
                    self.statusBar().showMessage("Selection: no element under the cursor", 5000)
                    return
                g = int(cell_elem[cid])
                if t == "elem":
                    self.manual_elems = picking.combine(self.manual_elems, np.array([g]), mode)
                else:
                    conn = self._elem_conn(self.mesh.blocks, g)
                    nd = int(conn[np.argmin(np.linalg.norm(self.mesh.nodes[conn] - pos, axis=1))])
                    if t == "surface":
                        part = next(p for p, (a_, b_) in self.mesh.part_ranges.items() if a_ <= nd < b_)
                        bids = [i for i, bp in enumerate(self.mesh.block_parts) if bp == part]
                        hint = getattr(self, "_last_pick_normal", None)
                        ids, faces = picking.surface_faces(self.mesh.nodes, self.mesh.blocks, bids, nd, pos, hint,
                                                           float(self.sel_angle.value()))
                        self.manual_sel = picking.combine(self.manual_sel, self._pickable(ids), mode)
                        self.statusBar().showMessage(f"surface of part '{part}' through node {nd + 1}: "
                                                     f"{faces.shape[0]} faces, {ids.size} nodes "
                                                     f"(edge angle {self.sel_angle.value():.0f}°)", 10000)
                    elif t == "plane":
                        n = self._plane_normal(conn, pos)
                        part = next(p for p, (a_, b_) in self.mesh.part_ranges.items() if a_ <= nd < b_)
                        cand = self.mesh.part_nodes(part)
                        blk = [c for (_, c), bp in zip(self.mesh.blocks, self.mesh.block_parts) if bp == part]
                        tol = picking.plane_tolerance(self.mesh.nodes, blk)
                        ids = picking.plane_nodes(self.mesh.nodes, cand, self.mesh.nodes[nd], n, tol)
                        self.manual_sel = picking.combine(self.manual_sel, self._pickable(ids), mode)
                        ax = {0: "x", 1: "y", 2: "z"}
                        k = int(np.argmax(np.abs(n)))
                        lab = (f"{ax[k]} = {self.mesh.nodes[nd][k]:.6g} m" if abs(abs(n[k]) - 1) < 1e-12
                               else f"normal ({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f})")
                        self.statusBar().showMessage(f"plane {lab} of part '{part}': {ids.size} nodes", 10000)
                    else:
                        self.manual_sel = picking.combine(self.manual_sel, self._pickable(np.array([nd])), mode)
                        self.statusBar().showMessage(f"node {nd + 1}  ({self.mesh.nodes[nd][0]:.5g}, "
                                                     f"{self.mesh.nodes[nd][1]:.5g}, {self.mesh.nodes[nd][2]:.5g}) m",
                                                     8000)
                if t == "elem":
                    b, loc = self._block_of(self.mesh.blocks, g)
                    self.statusBar().showMessage(f"element {g + 1} (part '{self.mesh.block_parts[b]}', "
                                                 f"no. {loc + 1} of block {b + 1})", 8000)
        except Exception as exc:  # noqa: BLE001
            self.error("Selection", exc)
            return
        self._update_sel_label()
        self._draw_manual_selection()
        self.plotter.render()

    def _plane_normal(self, conn, pos):
        """Normal of the clicked face (VTK picker), otherwise that of the face of the element closest to the point."""
        n = getattr(self, "_last_pick_normal", None)
        if n is None or not np.all(np.isfinite(n)) or np.linalg.norm(n) < 1e-12:
            n = picking.face_normal_near(self.mesh.nodes[conn], pos)
        return picking.snap_axis(n)

    @staticmethod
    def _block_of(blocks, g):
        """(block index, local index) of the element of global index g."""
        off = 0
        for b, (_, c) in enumerate(blocks):
            if g < off + c.shape[0]:
                return b, g - off
            off += c.shape[0]
        raise IndexError(g)

    # ======================================================================
    # Boundary conditions / initial velocities
    # ======================================================================
    def _count(self, sel):
        """Number of nodes of a selection (text)."""
        if self.mesh is None:
            return "?"
        try:
            return str(select_nodes(self.mesh, sel).size)
        except Exception:  # noqa: BLE001
            return "error"

    def _setup_enable_tables(self):
        """Check box of the 1st column: item enabled / disabled (kept but ignored in the computation); context menu
        (right click) to enable / disable the whole selection.
        """
        for attr, key in ENABLE_TABLES:
            t = getattr(self, attr)
            t.itemChanged.connect(lambda item, k=key: self._on_enable_item(k, item))
            t.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.ActionsContextMenu)
            for txt, on in (("Disable selection", False), ("Enable selection", True)):
                a = QtGui.QAction(txt, t)
                a.triggered.connect(lambda *_, tt=t, k=key, v=on: self._set_enabled_rows(k, tt, v))
                t.addAction(a)
            a = QtGui.QAction("Enable all", t)
            a.triggered.connect(lambda *_, k=key: self._set_enabled_all(k, True))
            t.addAction(a)
            t.setToolTip("Untick an item to disable it: it is kept in the model but ignored by the "
                         "analysis.\nRight-click: enable / disable the selected rows.")

    def _apply_enabled(self):
        """Grey the disabled rows of all the tables."""
        dis = th.qcolor("disabled")
        for attr, key in ENABLE_TABLES:
            t = getattr(self, attr)
            items = self.case.get(key, [])
            was = t.blockSignals(True)
            for i in range(min(t.rowCount(), len(items))):
                on = is_enabled(items[i])
                it0 = t.item(i, 0)
                if it0 is None:
                    continue
                it0.setFlags(it0.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                it0.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)
                if not on:
                    for j in range(t.columnCount()):
                        it = t.item(i, j)
                        if it is None:
                            continue
                        f = it.font(); f.setItalic(True); it.setFont(f)
                        it.setForeground(dis)
                        if j == 0:
                            it.setBackground(QtGui.QBrush())
            t.blockSignals(bool(was))

    def _on_enable_item(self, key, item):
        """Box checked / unchecked by the user (only the check boxes already initialised)."""
        if getattr(self, "_filling", False) or item is None or item.column() != 0:
            return
        if not item.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable:
            return
        items = self.case.get(key, [])
        r = item.row()
        if not 0 <= r < len(items):
            return
        on = item.checkState() == QtCore.Qt.CheckState.Checked
        if on == is_enabled(items[r]):
            return
        self._set_enabled(items[r], on)
        self._after_enable_change(key)

    def _set_enabled_rows(self, key, table, on):
        """Enable / disable the selected rows of a table."""
        items = self.case.get(key, [])
        rows = sorted({ix.row() for ix in table.selectedIndexes()}) or (
            [table.currentRow()] if table.currentRow() >= 0 else [])
        for r in rows:
            if 0 <= r < len(items):
                self._set_enabled(items[r], on)
        self._after_enable_change(key)

    def _set_enabled_all(self, key, on):
        """Enable / disable all the items of a list."""
        for it in self.case.get(key, []):
            self._set_enabled(it, on)
        self._after_enable_change(key)

    def enable_all_items(self):
        """Edit menu: enable all the items of the model again."""
        for _, key in ENABLE_TABLES:
            for it in self.case.get(key, []):
                self._set_enabled(it, True)
        self._after_enable_change(None)

    @staticmethod
    def _set_enabled(item, on):
        """Set the enabled state of an item (the key is removed when enabled)."""
        if on:
            item.pop("enabled", None)
        else:
            item["enabled"] = False

    def _after_enable_change(self, key):
        """After a change of the enabled states: tables and view refreshed, status message."""
        QtCore.QTimer.singleShot(0, lambda: (self._fill_tables(), self.refresh_view()))
        n = sum(1 for k in ("parts", "interactions", "bcs", "initial_velocities", "initial_temperatures",
                            "loads", "sets") for it in self.case.get(k, []) if not is_enabled(it))
        self.statusBar().showMessage(f"{n} disabled item(s) in the model (kept, ignored by the analysis)"
                                     if n else "All model items are enabled", 5000)

    def _fill_tables(self):
        """Refill all the tables (signals blocked during the filling)."""
        # QTableWidget.setItem() emits itemChanged: signals blocked during the filling, otherwise each new box
        # (without check state) would be read as "unchecked" and the item disabled
        tabs = [getattr(self, a) for a, _ in ENABLE_TABLES]
        old = [t.blockSignals(True) for t in tabs]
        self._filling = True
        try:
            self._fill_tables_()
            self._apply_enabled()
        finally:
            self._filling = False
            for t, o in zip(tabs, old):
                t.blockSignals(bool(o))

    def _fill_mesh_table(self):
        """Mesh tab: one row per part (mesh, formulation, element controls, phase-field)."""
        from ..case import MESH_TYPES as GEN_TYPES
        from ..sketch import MESH_TYPES as SK_TYPES
        t = self.mesh_table
        _table_begin(t, len(self.case["parts"]))
        dis = th.qcolor("disabled")
        counts = self._block_counts()
        for i, p in enumerate(self.case["parts"]):
            col = PART_COLORS[i % len(PART_COLORS)]
            ne, nn = "?", "?"
            if self.mesh is not None and p["name"] in self.mesh.part_ranges:
                a, b = self.mesh.part_ranges[p["name"]]
                nn = str(b - a)
                cnt = counts.get(p["name"], {})
                full = p.get("integration") == "full" and not p.get("rigid") and p.get("formulation") != "sph"
                ne = " + ".join(f"{v} {'C3D8' if k == 'C3D8R' and full else k}" for k, v in cnt.items()) or "0"
            if not is_meshed(p):
                ne, nn = "not meshed", "—"
            srcs = p.get("sources", [])
            s0 = srcs[0] if len(srcs) == 1 else {}
            kind = s0.get("source")
            if kind in ("generator", "sketch"):
                types = GEN_TYPES if kind == "generator" else SK_TYPES
                div = (f"size {s0.get('element_size', 0):.4g} m" if s0.get("sizing") == "size"
                       else ("×".join(str(v) for v in s0.get("params", {}).values() if isinstance(v, int)
                                      and not isinstance(v, bool)) if kind == "generator"
                             else f"{s0.get('n_plan', 10)}×{s0.get('n_path', 10)}"))
                msh = f"{types.get(s0.get('mesh_type', 'structured'), '').split(' (')[0].split(':')[0]}, {s0.get('element', 'C3D8R')}, {div}"
            elif kind == "composite":
                msh = "laminate (mesh of the base ply)"
            else:
                cad = [s_ for s_ in srcs if s_.get("source") == "cad"]
                msh = (f"CAD {'swept ' + cad[0].get('profile_mesh', 'structured') if cad[0].get('cad_mesh') == 'sweep' else 'free'}, "
                       f"{cad[0].get('element', 'C3D4')}, size {cad[0].get('mesh_size', 0):.4g} m" if cad
                       else "imported mesh")
            rmsh = next((s_.get("remesh") for s_ in srcs if s_.get("remesh")), None)
            if rmsh:
                msh = f"imported mesh remeshed: {rmsh.get('method')}, {rmsh.get('element', 'C3D4')}" + \
                    (f", size {float(rmsh['size']):.4g} m" if rmsh.get("size") else "")
            if (p.get("orientation") or {}).get("line"):
                msh += "; material orientation: skeleton line"
            if p.get("rigid"):
                form = "rigid body"
            elif p.get("formulation") == "sph":
                form = f"SPH ({(p.get('sph') or {}).get('per_edge', 1)}³ per element)"
            else:
                form = "finite elements" + (" (eroded → SPH)" if p.get("erosion_to_sph") else "")
            hg = p.get("hourglass")
            ctl = f"{HOURGLASS_TYPES[hg['type']][1].split(' (')[0]} (part)" if hg else "job hourglass"
            if p.get("integration") == "full":
                ctl = "C3D8 full integration (no hourglass)"
                if p.get("point_deletion") == "all":
                    ctl += ", deleted when all points failed"
                    if p.get("partial_hourglass"):
                        ctl += " (hourglass control of partly failed elements)"
            if p.get("distortion"):
                ctl += " + distortion"
            if p.get("erosion"):
                ctl += " + erosion"
            pf = p.get("phase_field") or {}
            if pf.get("enabled"):
                pft = f"{pf.get('model', 'AT2')}, {pf.get('fracture', 'erosion')}"
                if pf.get("fracture") == "remesh" and pf.get("cut_criterion") == "stress":
                    pft += " (stress)"
            else:
                pft = "—"
            if not is_meshed(p):
                msh = "geometry only — settings: " + msh
            for j, txt in enumerate((p["name"], ne, nn, msh, form, ctl, pft)):
                it = table_item(txt, col if j == 0 else None)
                if not is_enabled(p):
                    fnt = it.font(); fnt.setItalic(True); it.setFont(fnt); it.setForeground(dis)
                t.setItem(i, j, it)
        _table_end(t)

    def _block_counts(self):
        """{part: {element type: count}} of the current mesh, in one pass over the blocks (models with thousands of
        parts: no loop over the blocks for each row of the tables).
        """
        out = {}
        if self.mesh is None:
            return out
        for (et, c), bp in zip(self.mesh.blocks, self.mesh.block_parts):
            d = out.setdefault(bp, {})
            d[et] = d.get(et, 0) + c.shape[0]
        return out

    def _fill_tables_(self):
        """Fill the tables of parts, BCs, initial conditions, interactions and loads."""
        self._fill_load_tables()
        self._fill_set_table()
        t = self.parts_table
        _table_begin(t, len(self.case["parts"]))
        counts = self._block_counts()
        for i, p in enumerate(self.case["parts"]):
            col = PART_COLORS[i % len(PART_COLORS)]
            ne, nn = "?", "?"
            if self.mesh is not None and p["name"] in self.mesh.part_ranges:
                a, b = self.mesh.part_ranges[p["name"]]
                nn = str(b - a)
                ne = str(sum(counts.get(p["name"], {}).values()))
            src = ", ".join(_source_label(s) for s in p["sources"])
            t.setItem(i, 0, table_item(p["name"], col))
            t.setItem(i, 1, table_item(p.get("material") or "⚠ none"))
            if p.get("erosion_to_sph") and self.mesh is not None and p["name"] in self.mesh.part_ranges:
                ne = str(sum(v for et_, v in counts.get(p["name"], {}).items() if et_ != "SPH"))
            if not is_meshed(p):
                ne, nn = "not meshed", "—"
            t.setItem(i, 2, table_item(ne + (" SPH particles" if p.get("formulation") == "sph" and is_meshed(p) else "")))
            t.setItem(i, 3, table_item(nn))
            vol = self._part_volumes.get(p["name"]) if self.mesh is not None else None
            mat = self.case["materials"].get(p.get("material") or "")
            rho = float(mat.get("rho", 0.0) or 0.0) if isinstance(mat, dict) else 0.0
            t.setItem(i, 4, table_item("?" if vol is None else f"{vol:.6g}"))
            t.setItem(i, 5, table_item("—" if vol is None or rho <= 0 else f"{vol * rho:.6g}"))
            nt = len(p.get("transforms", []))
            t.setItem(i, 6, table_item(f"{nt} transformation(s)" if nt else "original"))
            t.setItem(i, 7, table_item(src))
        _table_end(t)
        self._fill_mesh_table()
        tv = tm = 0.0
        miss = 0
        for p in self.case["parts"]:
            if not is_enabled(p) or p["name"] not in self._part_volumes:
                continue
            mat = self.case["materials"].get(p.get("material") or "")
            rho = float(mat.get("rho", 0.0) or 0.0) if isinstance(mat, dict) else 0.0
            tv += self._part_volumes[p["name"]]
            tm += self._part_volumes[p["name"]] * rho
            miss += rho <= 0
        self.mass_info.setText(f"Enabled parts: volume {tv:.6g} m³, mass {tm:.6g} kg"
                               + (f" ({miss} part(s) without material)" if miss else "") if self.mesh is not None else "")

        t = self.bc_table
        t.setRowCount(0)
        for i, bc in enumerate(self.case["bcs"]):
            t.insertRow(i)
            kind = bc.get("kind", "velocity")
            dofs = BC_KINDS[kind][1] or bc.get("dofs", "")
            val = 0.0 if BC_KINDS[kind][1] else bc.get("value", 0.0)
            t.setItem(i, 0, table_item(bc["name"], BC_COLORS[i % len(BC_COLORS)]))
            t.setItem(i, 1, table_item(BC_KINDS[kind][0].split(" (")[0]))
            t.setItem(i, 2, table_item(self._count(bc["selection"])))
            if kind == "displacement":
                dofs = "U " + (dofs or "-") + ("  UR " + bc["rdofs"] + " (rigid coupling)" if bc.get("rdofs") else "")
            t.setItem(i, 3, table_item(dofs))
            amp = bc.get("amplitude", "") if not BC_KINDS[kind][1] and kind != "displacement" else ""
            t.setItem(i, 4, table_item(f"{val:g}" + (f" × {amp}(t)" if amp else "")))
            t.setItem(i, 5, table_item(describe_selection(bc["selection"])))
        t.resizeColumnsToContents()
        t = self.iv_table
        t.setRowCount(0)
        for i, iv in enumerate(self.case["initial_velocities"]):
            t.insertRow(i)
            t.setItem(i, 0, table_item(iv["name"]))
            t.setItem(i, 1, table_item(self._count(iv["selection"])))
            for j in range(3):
                t.setItem(i, 2 + j, table_item(f"{iv['velocity'][j]:g}"))
            t.setItem(i, 5, table_item(describe_selection(iv["selection"])))
        t.resizeColumnsToContents()
        t = self.temp_table
        t.setRowCount(0)
        for i, it in enumerate(self.case.get("initial_temperatures", [])):
            t.insertRow(i)
            t.setItem(i, 0, table_item(it["name"]))
            t.setItem(i, 1, table_item(self._count(it["selection"])))
            t.setItem(i, 2, table_item(f"{it['T']:g}"))
            t.setItem(i, 3, table_item(describe_selection(it["selection"])))
        t.resizeColumnsToContents()
        t = self.int_table
        t.setRowCount(0)
        for i, it in enumerate(self.case.get("interactions", [])):
            t.insertRow(i)
            if it["type"] == "tie":
                kind = "Tie"
                par = f"tolerance {it.get('tol', 0) or 'auto'}"
            elif it["type"] == "cohesive":
                from ..cohesive import describe as cdesc
                kind = "Cohesive (delamination)"
                par = cdesc({**INTERACTION_DEFAULTS["cohesive"], **it}) + (", hard contact" if it.get("contact_after", True) else "")
            elif it["type"] == "general":
                kind = "General contact " + ("hard" if it.get("normal", "hard") == "hard" else "penalty")
                allp = [p["name"] for p in self.case["parts"]]
                npair = len(general_pairs(it, allp, self.case["interactions"]))
                par = (f"μ = {it.get('mu', 0):g}, {npair} pair(s)" + (", self-contact" if it.get("self_contact") else "")
                       + (", bonded pairs excluded" if it.get("skip_bonded", True) else ""))
            else:
                kind = "Contact " + ("hard" if it.get("normal", "hard") == "hard" else "penalty")
                par = f"μ = {it.get('mu', 0):g}" + (", symmetric" if it.get("symmetric", True) else "")
            t.setItem(i, 0, table_item(it["name"]))
            t.setItem(i, 1, table_item(kind))
            if it["type"] == "general":
                lst = it.get("parts") or []
                t.setItem(i, 2, table_item("all parts" if not lst else
                                           (", ".join(lst) if len(lst) <= 3 else f"{len(lst)} parts")))
                t.setItem(i, 3, table_item("(symmetric)"))
            else:
                t.setItem(i, 2, table_item(it.get("master", "")))
                t.setItem(i, 3, table_item(it.get("slave", "")))
            if it.get("property"):
                par = f"[{it['property']}] " + par
            t.setItem(i, 4, table_item(par))
        t.resizeColumnsToContents()
        self._fill_prop_table()

    def _fill_prop_table(self):
        """Fill the table of interaction properties."""
        t = getattr(self, "prop_table", None)
        if t is None:
            return
        from ..cohesive import describe as cdesc
        t.setRowCount(0)
        for i, pr in enumerate(self.case.get("interaction_properties", [])):
            t.insertRow(i)
            if pr.get("kind") == "cohesive":
                par = cdesc({**INTERACTION_DEFAULTS["cohesive"], **pr}) + (
                    f", hard contact after failure (μ = {pr.get('mu', 0):g})" if pr.get("contact_after", True) else "")
            else:
                par = (("hard" if pr.get("normal", "hard") == "hard" else f"penalty k = {pr.get('kfac', 0.1):g}")
                       + f", μ = {pr.get('mu', 0):g}")
            users = [it["name"] for it in property_users(self.case, pr["name"])]
            t.setItem(i, 0, table_item(pr["name"]))
            t.setItem(i, 1, table_item("Cohesive" if pr.get("kind") == "cohesive" else "Contact"))
            t.setItem(i, 2, table_item(par))
            t.setItem(i, 3, table_item(f"{len(users)}: " + ", ".join(users[:4]) + (", …" if len(users) > 4 else "")
                                       if users else "—"))
        t.resizeColumnsToContents()

    def _sel_item(self):
        """Manual node selection as a selection dict."""
        return {"type": "nodes", "ids": self.manual_sel.tolist(), "nnode": self.mesh.nnode if self.mesh else 0}

    def _edit_item(self, kind, index, item):
        """Edit a BC / initial condition item in its dialog (index None: new item)."""
        dlg_cls = {"bcs": BCDialog, "initial_velocities": VelocityDialog,
                   "initial_temperatures": TemperatureDialog}[kind]
        d = (BCDialog(item, self._ctx(), self, amplitudes=self._amp_names()) if kind == "bcs"
             else dlg_cls(item, self._ctx(), self))
        if d.exec():
            if index is None:
                self.case[kind].append(d.item())
            else:
                self.case[kind][index] = _keep_enabled(self.case[kind][index], d.item())
            self._fill_tables()
            self.refresh_view()

    def _bc_add(self):
        """New boundary condition (default: plane at the bottom of the model)."""
        z0 = float(self.mesh.bounds()[0][2]) if self.mesh else 0.0
        self._edit_item("bcs", None, {"name": f"BC {len(self.case['bcs']) + 1}",
                                      "selection": {"type": "plane", "axis": "z", "value": z0, "tol": 1e-9},
                                      "dofs": "z", "value": 0.0})

    def _bc_from_sel(self):
        """New boundary condition on the current node selection."""
        if self.manual_sel.size == 0:
            self.error("Selection", "no node selected: turn on 'Selection' in the 3D view")
            return
        self._edit_item("bcs", None, {"name": f"BC {len(self.case['bcs']) + 1}", "selection": self._sel_item(),
                                      "dofs": "xyz", "value": 0.0})

    def _bc_edit(self):
        """Edit the selected boundary condition."""
        r = self.bc_table.currentRow()
        if r >= 0:
            self._edit_item("bcs", r, self.case["bcs"][r])

    def _bc_del(self):
        """Delete the selected boundary condition."""
        r = self.bc_table.currentRow()
        if r >= 0:
            del self.case["bcs"][r]; self._fill_tables(); self.refresh_view()

    def _iv_add(self):
        """New initial velocity."""
        self._edit_item("initial_velocities", None, {"name": f"Velocity {len(self.case['initial_velocities']) + 1}",
                                                     "selection": {"type": "all"}, "velocity": [0.0, 0.0, 0.0]})

    def _iv_from_sel(self):
        """New initial velocity on the current node selection."""
        if self.manual_sel.size == 0:
            self.error("Selection", "no node selected: turn on 'Selection' in the 3D view")
            return
        self._edit_item("initial_velocities", None, {"name": f"Velocity {len(self.case['initial_velocities']) + 1}",
                                                     "selection": self._sel_item(), "velocity": [0.0, 0.0, 0.0]})

    def _iv_edit(self):
        """Edit the selected initial velocity."""
        r = self.iv_table.currentRow()
        if r >= 0:
            self._edit_item("initial_velocities", r, self.case["initial_velocities"][r])

    def _temp_edit(self, r):
        """Edit the initial temperature r (or a new one if r is None)."""
        items = self.case.setdefault("initial_temperatures", [])
        if r is None:
            self._edit_item("initial_temperatures", None, {"name": f"Temperature {len(items) + 1}",
                                                           "selection": {"type": "all"}, "T": 293.0})
        elif r >= 0:
            self._edit_item("initial_temperatures", r, items[r])

    def _temp_from_sel(self):
        """New initial temperature on the current node selection."""
        if self.manual_sel.size == 0:
            self.error("Selection", "no node selected: turn on 'Selection' in the 3D view")
            return
        items = self.case.setdefault("initial_temperatures", [])
        self._edit_item("initial_temperatures", None, {"name": f"Temperature {len(items) + 1}",
                                                       "selection": self._sel_item(), "T": 293.0})

    def _temp_del(self):
        """Delete the selected initial temperature."""
        r = self.temp_table.currentRow()
        if r >= 0:
            del self.case["initial_temperatures"][r]; self._fill_tables(); self.refresh_view()

    def _int_add(self, kind):
        """New interaction of the given kind (Tie, contact, cohesive, general contact)."""
        parts = [p["name"] for p in self.case["parts"]]
        if len(parts) < (1 if kind == "general" else 2):
            self.error("Interactions", "at least two parts are required")
            return
        n = len(self.case["interactions"]) + 1
        prefix = {"tie": "Tie", "cohesive": "Cohesive", "general": "General contact"}.get(kind, "Contact")
        d = InteractionDialog({"name": f"{prefix}-{n}", "type": kind}, parts, self,
                              props=self.case.get("interaction_properties", []))
        if d.exec():
            self.case["interactions"].append(d.item()); self._fill_tables(); self.refresh_view()

    def _int_edit(self):
        """Edit the selected interaction. Several interactions selected: the first one is edited and its behaviour
        (contact / cohesive law or interaction property, Tie tolerance) is copied to the others of the same kind,
        whose parts and names are kept."""
        rows = self._selected_int_rows()
        r = self.int_table.currentRow()
        if r not in rows:
            r = rows[0] if rows else -1
        if r < 0:
            return
        d = InteractionDialog(self.case["interactions"][r], [p["name"] for p in self.case["parts"]], self,
                              props=self.case.get("interaction_properties", []))
        if len(rows) > 1:
            d.setWindowTitle(d.windowTitle() + f" — {len(rows)} interactions selected: behaviour applied to all")
        if not d.exec():
            return
        it = _keep_enabled(self.case["interactions"][r], d.item())
        self.case["interactions"][r] = it
        if len(rows) > 1:
            n, skipped = copy_interaction_params(self.case, rows, it)
            apply_properties(self.case)
            self.statusBar().showMessage(
                f"behaviour of '{it.get('name', '')}' applied to {n} other interaction(s)"
                + (f"; {skipped} of another kind left unchanged" if skipped else ""), 8000)
        self._fill_tables(); self.refresh_view()

    def _selected_int_rows(self):
        """Selected rows of the interactions table."""
        try:
            rows = sorted({i.row() for i in self.int_table.selectedIndexes()})
        except TypeError:                                   # dummy interface (tests)
            rows = []
        if not rows and self.int_table.currentRow() >= 0:
            rows = [self.int_table.currentRow()]
        return [r for r in rows if 0 <= r < len(self.case["interactions"])]

    def _int_del(self):
        """Delete the selected interactions."""
        rows = self._selected_int_rows()
        if not rows:
            return
        if len(rows) > 1:
            r = QtWidgets.QMessageBox.question(self, "Interactions", f"Delete the {len(rows)} selected "
                                               "interactions?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        for r in reversed(rows):
            del self.case["interactions"][r]
        self._fill_tables(); self.refresh_view()

    # ------------------------------------------------------------------ interaction properties
    def _selected_prop_rows(self):
        """Selected rows of the properties table."""
        try:
            rows = sorted({i.row() for i in self.prop_table.selectedIndexes()})
        except TypeError:                                   # dummy interface (tests)
            rows = []
        if not rows and self.prop_table.currentRow() >= 0:
            rows = [self.prop_table.currentRow()]
        return [r for r in rows if 0 <= r < len(self.case.get("interaction_properties", []))]

    def _prop_names(self, exclude=None):
        """Names of the interaction properties (except exclude)."""
        return [p["name"] for p in self.case.get("interaction_properties", []) if p["name"] != exclude]

    def _prop_dialog(self, item, old_name=None):
        """Property dialog; returns the validated property or None."""
        from .widgets import InteractionPropertyDialog
        d = InteractionPropertyDialog(item, self._prop_names(exclude=old_name), self)
        return d.item() if d.exec() else None

    def _prop_add(self, kind, values=None):
        """New interaction property of the given kind (values: initial parameters)."""
        props = self.case.setdefault("interaction_properties", [])
        base = "IntProp-" if kind == "contact" else "CohProp-"
        n = 1
        while f"{base}{n}" in self._prop_names():
            n += 1
        new = self._prop_dialog({"name": f"{base}{n}", "kind": kind, **(values or {})})
        if new is not None:
            props.append(new)
            self._fill_tables()
        return new

    def _prop_edit(self):
        """Edit the selected property (renaming followed by the interactions)."""
        r = self.prop_table.currentRow()
        props = self.case.get("interaction_properties", [])
        if not 0 <= r < len(props):
            return
        old = props[r]
        new = self._prop_dialog(old, old_name=old["name"])
        if new is None:
            return
        if new["name"] != old["name"]:                       # renaming: references followed
            for it in property_users(self.case, old["name"]):
                it["property"] = new["name"]
        props[r] = new
        apply_properties(self.case)
        n = len(property_users(self.case, new["name"]))
        self._fill_tables(); self.refresh_view()
        self.statusBar().showMessage(f"Interaction property '{new['name']}': {n} interaction(s) updated", 8000)

    def _prop_del(self):
        """Delete the selected properties (references removed from the interactions)."""
        rows = self._selected_prop_rows()
        props = self.case.get("interaction_properties", [])
        if not rows:
            return
        names = [props[r]["name"] for r in rows]
        users = sum(len(property_users(self.case, nm)) for nm in names)
        if users:
            q = QtWidgets.QMessageBox.question(
                self, "Interaction properties",
                f"Delete {', '.join(names)}? {users} interaction(s) use them: they keep the current values "
                "as their own parameters.")
            if q != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        for nm in names:
            for it in property_users(self.case, nm):
                it.pop("property", None)
        for r in reversed(rows):
            del props[r]
        self._fill_tables()

    def _prop_from_int(self):
        """New property from the parameters of the selected interaction."""
        rows = self._selected_int_rows()
        if not rows:
            self.error("Interaction properties", "select an interaction (contact, general contact or cohesive)")
            return
        it = self.case["interactions"][rows[0]]
        kind = property_kind(it.get("type", ""))
        if kind is None:
            self.error("Interaction properties", "a Tie constraint has no interaction property")
            return
        from ..case import PROPERTY_KEYS
        new = self._prop_add(kind, {k: it[k] for k in PROPERTY_KEYS[kind] if k in it})
        if new is None:
            return
        same = [self.case["interactions"][r] for r in rows
                if property_kind(self.case["interactions"][r].get("type", "")) == kind]
        for o in same:
            o["property"] = new["name"]
        apply_properties(self.case)
        self._fill_tables(); self.refresh_view()
        self.statusBar().showMessage(f"Interaction property '{new['name']}' assigned to {len(same)} interaction(s)",
                                     8000)

    def _prop_assign(self):
        """Assign a property to the selected interactions."""
        rows = self._selected_int_rows()
        if not rows:
            self.error("Interaction properties", "select the interactions in the table above "
                       "(Ctrl / Shift + click, Ctrl + A)")
            return
        kinds = {property_kind(self.case["interactions"][r].get("type", "")) for r in rows} - {None}
        props = [p for p in self.case.get("interaction_properties", []) if p.get("kind") in kinds]
        if not props:
            self.error("Interaction properties", "no property of a suitable kind: create one first "
                       "(contact property for contacts, cohesive property for cohesive interfaces)")
            return
        pr_rows = self._selected_prop_rows()
        default = self.case["interaction_properties"][pr_rows[0]]["name"] if pr_rows else props[0]["name"]
        labels = [f"{p['name']}  ({p['kind']})" for p in props]
        names = [p["name"] for p in props]
        lab, ok = QtWidgets.QInputDialog.getItem(self, "Assign an interaction property",
                                                 f"Property for the {len(rows)} selected interaction(s):", labels,
                                                 names.index(default) if default in names else 0, False)
        if not ok:
            return
        pr = props[labels.index(lab)]
        n = skipped = 0
        for r in rows:
            it = self.case["interactions"][r]
            if property_kind(it.get("type", "")) == pr["kind"]:
                it["property"] = pr["name"]; n += 1
            else:
                skipped += 1
        apply_properties(self.case)
        self._fill_tables(); self.refresh_view()
        self.statusBar().showMessage(f"'{pr['name']}' assigned to {n} interaction(s)"
                                     + (f"; {skipped} of another kind left unchanged" if skipped else ""), 8000)

    def _prop_detach(self):
        """Detach the selected interactions from their property (parameters kept)."""
        rows = self._selected_int_rows()
        n = 0
        for r in rows:
            if self.case["interactions"][r].pop("property", None):
                n += 1
        self._fill_tables()
        self.statusBar().showMessage(f"{n} interaction(s) detached (they keep the values as own parameters)", 8000)

    def _iv_del(self):
        """Delete the selected initial velocity."""
        r = self.iv_table.currentRow()
        if r >= 0:
            del self.case["initial_velocities"][r]; self._fill_tables(); self.refresh_view()

    # ======================================================================
    # Display
    # ======================================================================
    def _tab_changed(self, idx, *_):
        """Tab changed: material committed, selection mode adapted, view refreshed."""
        prev = getattr(self, "_prev_tab", None)
        self._prev_tab = idx
        if prev == self.mat_tab_index and idx != prev:
            try:
                self._commit_material()            # validate the changes of the current material
            except ValueError as exc:
                self.error("Material", exc)
        rb = getattr(self, "res_sel_btn", None)
        if idx == self.results_tab_index and self.select_action.isChecked():
            if self.results is not None and rb is not None:   # the selection continues on the results
                self.select_action.blockSignals(True); self.select_action.setChecked(False)
                self.select_action.blockSignals(False)
                self.picker.set_active(False)
                rb.setChecked(True)
            else:
                self.select_action.setChecked(False)
        if idx != self.results_tab_index and self.probe_action.isChecked():
            self.probe_action.setChecked(False)
        if idx != self.results_tab_index and rb is not None and rb.isChecked():
            rb.setChecked(False)                          # (also unchecks "Selection")
            self.select_action.setChecked(True)           # selection continued on the model
        if idx in (self.parts_tab_index, self.mesh_tab_index):
            self._fill_tables()
        self._update_sel_label()
        self.refresh_view()

    def _set_background(self):
        """Background of the 3D view from the theme / preferences."""
        bg, top = th.background()
        if top:
            self.plotter.set_background(bg, top=top)
        else:
            self.plotter.set_background(bg)

    def display_settings(self):
        """View > Display settings...: background, colour and sizes of the texts of the 3D view."""
        from .widgets import DisplaySettingsDialog
        d = DisplaySettingsDialog(self)
        d.exec()

    def _on_theme_changed(self):
        """Theme changed: background and texts of the 3D view redrawn, button synchronised."""
        if self.dark_action.isChecked() != th.is_dark():
            self.dark_action.blockSignals(True); self.dark_action.setChecked(th.is_dark())
            self.dark_action.blockSignals(False)
        self._set_background()
        self._outline_cache = None
        try:
            self.refresh_view()
        except Exception:  # noqa: BLE001
            self.plotter.render()

    def refresh_view(self, reset_camera=False):
        """Redraw the view (model or results)."""
        if self.tabs.currentIndex() == self.results_tab_index and self.results is not None:
            self.draw_results()
        else:
            self.draw_model(reset_camera=reset_camera)

    def draw_model(self, reset_camera=False):
        """Draw the model (parts, outlines, overlays of the current tab)."""
        p = self.plotter
        p.clear()
        self.surf_actor = None
        if self.mesh is None:
            p.render()
            return
        names = self.mesh.part_names
        colors = [PART_COLORS[i % len(PART_COLORS)] for i in range(len(names))]
        off = self._hidden_parts()
        shown, plane = self._apply_cut(getattr(self, "_grid_view", None) or self.grid)
        if plane is None:
            shown = self.surf
        if off and shown.n_cells:                  # disabled parts: not shown
            off_id = [names.index(n) for n in off if n in names]
            pid = np.asarray(shown.cell_data["part_id"])
            shown = shown.extract_cells(np.nonzero(~np.isin(pid, off_id))[0])
        self._shown_mesh = shown
        op = self.view_opacity()
        geom_any = bool(shown.n_cells) and "geom" in shown.cell_data.keys() and bool(np.asarray(shown.cell_data["geom"]).any())
        if shown.n_cells == 0:
            p.add_text("Cut: no element on this side of the plane", position="upper_left", font_size=th.font("info"),
                       color=th.color("warn"))
        elif getattr(self, "_metric_view", None) is not None and "elem_id" in shown.cell_data.keys() and \
                len(self._metric_view["values"]) == self.mesh.nelem:
            mv = self._metric_view                     # mesh analysis: elements coloured by the metric
            shown.cell_data["mesh_metric"] = mv["values"][np.asarray(shown.cell_data["elem_id"])]
            self.surf_actor = p.add_mesh(shown, scalars="mesh_metric", cmap="jet_r" if mv.get("reverse") else "jet",
                                         clim=mv.get("clim"), nan_color="#b0b0b0", show_scalar_bar=True,
                                         scalar_bar_args={"title": mv["label"]},
                                         show_edges=self.show_edges_cb.isChecked() and not geom_any,
                                         edge_color=th.color("edge"), line_width=0.5, reset_camera=reset_camera,
                                         opacity=op)
        elif len(names) > len(PART_COLORS):
            # many parts: colour = part number modulo the palette (same colours, table of 8 hues instead of a
            # table with as many colours as parts)
            shown.cell_data["part_color"] = np.asarray(shown.cell_data["part_id"]) % len(PART_COLORS)
            self.surf_actor = p.add_mesh(shown, scalars="part_color", cmap=PART_COLORS, categories=True,
                                         clim=[0, len(PART_COLORS) - 1], n_colors=len(PART_COLORS),
                                         show_scalar_bar=False,
                                         show_edges=self.show_edges_cb.isChecked() and not geom_any, edge_color=th.color("edge"),
                                         line_width=0.5, reset_camera=reset_camera, opacity=op,
                                         point_size=7, render_points_as_spheres=True)
        elif len(names) > 1:
            self.surf_actor = p.add_mesh(shown, scalars="part_id", cmap=colors, categories=True,
                                         clim=[0, len(names) - 1], n_colors=len(names), show_scalar_bar=False,
                                         show_edges=self.show_edges_cb.isChecked() and not geom_any, edge_color=th.color("edge"),
                                         line_width=0.5, reset_camera=reset_camera, opacity=op,
                                         point_size=7, render_points_as_spheres=True)     # SPH particles
        else:
            self.surf_actor = p.add_mesh(shown, color=colors[0], show_edges=self.show_edges_cb.isChecked() and not geom_any,
                                         edge_color=th.color("edge"), line_width=0.5, reset_camera=reset_camera, opacity=op,
                                         point_size=7, render_points_as_spheres=True)
        if geom_any and self.show_edges_cb.isChecked() and shown.n_cells:   # edges of the meshed parts only
            meshed_cells = np.nonzero(np.asarray(shown.cell_data["geom"]) == 0)[0]
            if meshed_cells.size:
                p.add_mesh(shown.extract_cells(meshed_cells).extract_all_edges(), color=th.color("edge"),
                           line_width=0.5, reset_camera=False, pickable=False)
        if shown.n_cells:
            self._draw_outlines(shown, cache_key=(id(self.grid), plane is None and "surf" or str(plane),
                                                  tuple(sorted(off))))
        self._draw_cut_plane(plane, self.grid.points)
        self._draw_interaction_highlight()
        self._draw_assembly_markers()
        self._draw_loads()
        self._draw_sets()
        self._draw_material_axes()
        self._draw_edge_pick()
        self._draw_partitions()
        self._draw_skeletons()
        self._draw_overlaps()
        self._draw_datums()
        self._draw_seeds()
        self._draw_axi_axis()
        diag = float(np.linalg.norm(np.ptp(self.mesh.nodes, axis=0))) or 1.0
        sel_bc = self.bc_table.currentRow()
        for i, bc in enumerate(self.case["bcs"]):
            if not is_enabled(bc):
                continue
            try:
                idx = self._pickable(select_nodes(self.mesh, bc["selection"]))
            except Exception:  # noqa: BLE001
                continue
            if idx.size:
                p.add_points(self.mesh.nodes[idx], color=BC_COLORS[i % len(BC_COLORS)],
                             point_size=12 if i == sel_bc else 7, render_points_as_spheres=True,
                             reset_camera=False, pickable=False)
        v0 = np.zeros_like(self.mesh.nodes)
        for iv in self.case["initial_velocities"]:
            if not is_enabled(iv):
                continue
            try:
                v0[self._pickable(select_nodes(self.mesh, iv["selection"]))] = iv["velocity"]
            except Exception:  # noqa: BLE001
                pass
        moving = np.nonzero(np.linalg.norm(v0, axis=1) > 0)[0]
        if moving.size:
            step = max(1, moving.size // 150)
            idx = moving[::step]
            vmax = np.linalg.norm(v0[idx], axis=1).max()
            p.add_arrows(self.mesh.nodes[idx], v0[idx], mag=0.12 * diag / vmax, color=th.color("accent"),
                         reset_camera=False, pickable=False)
            p.add_text(f"Max initial velocity: {vmax:g} m/s", position="lower_left", font_size=th.font("info"), color=th.color("accent"))
        nn_, ne_ = self._mesh_counts(self.mesh)
        ng = sum(1 for pp in self.case["parts"] if not is_meshed(pp))
        p.add_text(f"{nn_} nodes  |  {ne_} elements" + (f"  |  {ng} part(s) not meshed (geometry)" if ng else ""),
                   position="upper_left", font_size=th.font("info"), color=th.color("text"))
        self._draw_manual_selection()
        self._draw_measure()
        if reset_camera:
            if model_type(self.case) != "3D":          # 2D models: plane XY seen from +z
                p.view_xy()
            else:
                p.view_isometric()
        p.render()

    def _draw_interaction_highlight(self):
        """Selected interaction: master surface in orange, slave nodes in purple."""
        if self.tabs.currentIndex() != self.int_tab_index:
            return
        r = self.int_table.currentRow()
        if r < 0 or r >= len(self.case["interactions"]):
            return
        it = self.case["interactions"][r]
        if not is_enabled(it):
            return
        names = self.mesh.part_names
        off = self._hidden_parts()
        pid = np.asarray(self.surf.cell_data["part_id"])
        if it.get("type") == "general":                    # general contact: parts concerned in orange
            ids = [names.index(p) for p in interaction_parts(it, names) if p in names and p not in off]
            if ids:
                ms = self.surf.extract_cells(np.nonzero(np.isin(pid, ids))[0])
                self.plotter.add_mesh(ms, color="#ff9900", opacity=0.45, reset_camera=False, pickable=False)
            return
        if it.get("master") not in names or it.get("slave") not in names or {it["master"], it["slave"]} & off:
            return
        ms = self.surf.extract_cells(np.nonzero(pid == names.index(it["master"]))[0])
        self.plotter.add_mesh(ms, color="#ff9900", opacity=0.55, reset_camera=False, pickable=False)
        ss = self.surf.extract_cells(np.nonzero(pid == names.index(it["slave"]))[0])
        ids = np.asarray(ss.point_data["vtkOriginalPointIds"])
        if ids.size:
            self.plotter.add_points(self.mesh.nodes[ids], color="#7b2fbe", point_size=6,
                                    render_points_as_spheres=True, reset_camera=False, pickable=False)

    def _cohesive_faces(self):
        """Slave (outer) faces of each cohesive interface: (nodes (nf, 4), global owning element)."""
        if self._coh_faces is None:
            from ..interactions import side_faces
            res = self.results
            fn, own = side_faces(res.blocks, list(range(len(res.blocks))))
            off = np.concatenate([[0], np.cumsum([c.shape[0] for _, c in res.blocks])]).astype(np.int64)
            ext = own[:, 2] < 0
            fe, oe = fn[ext], off[own[ext, 0]] + own[ext, 1]
            self._coh_faces = []
            for cz in res.cohesive:
                inset = np.zeros(res.nnode, bool); inset[cz["slave"]] = True
                ok = np.where(fe >= 0, inset[np.maximum(fe, 0)], True).all(axis=1)
                self._coh_faces.append((fe[ok], oe[ok]))
        return self._coh_faces

    @staticmethod
    def _vtk_faces(f):
        """Faces (nf, 4) (-1 in the 4th column for a triangle) -> VTK cell array."""
        if f.shape[0] == 0:
            return np.zeros(0, np.int64)
        tri = f[:, 3] < 0
        parts = []
        if tri.any():
            parts.append(np.column_stack([np.full(int(tri.sum()), 3), f[tri, :3]]).ravel())
        if (~tri).any():
            parts.append(np.column_stack([np.full(int((~tri).sum()), 4), f[~tri]]).ravel())
        return np.concatenate(parts).astype(np.int64)

    def _draw_cohesive(self, p, scale, name, clim, nb):
        """CSDMG: interface surfaces coloured by the damage, model in transparency."""
        res = self.results
        k = self.coh_filter.currentData()
        k = -1 if k is None else int(k)
        d = res.cohesive_damage(self.frame_slider.value(), None if k < 0 else k)
        pts = res.nodes + scale * self.frame.u.astype(float)
        faces = self._cohesive_faces()
        sel = range(len(faces)) if k < 0 else [k]
        alive = np.asarray(self.frame.status) > 0.5                  # faces of the eroded elements hidden
        cells = [self._vtk_faces(faces[i][0][alive[faces[i][1]]]) for i in sel]
        cells = np.concatenate(cells) if cells else np.zeros(0, np.int64)
        if cells.size == 0:
            return None
        poly = pv.PolyData(pts, cells)
        poly.point_data[name] = np.asarray(d, float)
        poly, plane = self._apply_cut(poly, self.res_grid.points)      # same plane as the model
        if plane is not None and poly.n_cells == 0:
            return None
        sliced = plane is not None and self.cut_mode.currentData() == "slice"
        return p.add_mesh(poly, scalars=name, cmap=self.cmap_combo.currentText(), n_colors=nb if nb > 0 else 256,
                          nan_color="#bdbdbd", clim=clim, show_edges=self.res_edges_cb.isChecked() and not sliced,
                          edge_color="#303030", line_width=3.0 if sliced else 0.3, opacity=self.view_opacity(),
                          scalar_bar_args={"title": name, "fmt": "%.3e", "vertical": True, "position_x": 0.86,
                                           "position_y": 0.1, "height": 0.8, "width": 0.07, "color": th.color("text"),
                                           "title_font_size": th.font("bar_title"), "label_font_size": th.font("bar_label"),
                                           "n_labels": th.prefs.get("bar_labels") or (min(nb + 1, 13) if 0 < nb <= 12 else 11)},
                          reset_camera=False)

    def draw_results(self):
        """Draw the current frame of the results (field, deformation, filters, cuts, overlays)."""
        if self.results is None or self.frame is None:
            return
        p = self.plotter
        try:
            key = self.field_combo.currentData()
            label, loc, unit = field_info(key)
            scale = self.def_scale.value()
            data = self.evaluator.evaluate(key, self.frame).astype(float)
        except Exception as exc:  # noqa: BLE001
            self.error("Results", exc)
            return
        g = self.res_grid
        g.points = self.results.nodes + scale * self.frame.u.astype(float)
        g.clear_data()
        name = f"{label} [{unit}]"
        part = None if self.part_filter.all_checked() else self.part_filter.checked()
        if loc == "point":
            g.point_data[name] = data
        else:
            g.cell_data[name] = data
        g.cell_data["part_id"] = self._res_part_ids
        g.cell_data["_eid"] = np.arange(self._res_part_ids.size)          # original elements (probe, cuts)
        mesh = g
        keep = np.asarray(self.frame.status) > 0.5                  # eroded elements hidden
        keep &= self._res_parts_mask()
        ghost = None
        vmode = self.vfilt_mode.currentData() or ""
        if vmode and keep.any():                                   # filter on the value of the displayed field
            try:
                vm = self._value_mask(data, loc, vmode)
            except ValueError as exc:
                self.error("Value filter", exc)
                vm = np.ones_like(keep)
            if self.vfilt_ghost.isChecked():
                ghost = keep & ~vm
            keep = keep & vm
        if not keep.any():                      # nothing to display (part fully eroded): VTK would crash
            p.clear()
            ne = _n_eroded(self.frame)
            if vmode:
                msg = "No element satisfies the value filter at this frame (Value filter of the Results tab)."
            elif part is not None and not part:
                msg = "No part selected (Displayed parts of the Results tab)."
            else:
                msg = (f"No active element to display: {'part(s) ' + ', '.join(part) if part else 'the model'} "
                       f"fully eroded at t = {self.frame.time:.4g} s ({ne} elements deleted).\n"
                       "See the job log (VUMAT / erosion messages).")
            p.add_text(msg, position="upper_left", font_size=th.font("info"), color=th.color("warn"))
            if ghost is not None and ghost.any():
                p.add_mesh(g.extract_cells(np.nonzero(ghost)[0]), color="#b0b0b0", opacity=0.12,
                           reset_camera=False, pickable=False)
            p.render()
            return
        if not keep.all():
            mesh = g.extract_cells(np.nonzero(keep)[0])
        if loc == "cell" and self.smooth_cb.isChecked():
            mesh = mesh.cell_data_to_point_data(pass_cell_data=True)
        full_vals = mesh.point_data[name] if name in mesh.point_data else mesh.cell_data[name]
        mesh, plane = self._apply_cut(mesh)
        if plane is not None and mesh.n_cells == 0:
            p.clear()
            p.add_text("Cut: no element on this side of the plane", position="upper_left", font_size=th.font("info"), color=th.color("warn"))
            p.render()
            return
        vals = full_vals if plane is None else (mesh.point_data[name] if name in mesh.point_data
                                                 else mesh.cell_data[name])
        clim = None
        if not self.clim_auto.isChecked():
            try:
                clim = [self.clim_min.value(), self.clim_max.value()]
            except ValueError as exc:
                self.error("Limits", exc)
        elif np.size(full_vals) and np.isfinite(full_vals).any():
            fin = np.asarray(full_vals)[np.isfinite(full_vals)]     # SDV: NaN outside the VUMAT parts
            lo, hi = float(fin.min()), float(fin.max())
            if hi <= lo:
                hi = lo + max(abs(lo), 1.0) * 1e-6
            clim = [lo, hi]
            self.clim_min.setValue(lo); self.clim_max.setValue(hi)
        p.clear()
        nb = 0 if self.cont_cb.isChecked() else self.n_bands.value()
        self._shown_cells = np.nonzero(keep)[0] if not keep.all() else np.arange(keep.size)
        if plane is not None and "_eid" in mesh.cell_data:
            self._shown_cells = np.asarray(mesh.cell_data["_eid"]).astype(np.int64)
        self._shown = (key, label, loc, unit, data, scale)
        if key == "CSDMG" and getattr(self.results, "cohesive", None):
            if self.clim_auto.isChecked() and clim is not None:
                clim = [0.0, max(clim[1], 1e-6)]
            actor = self._draw_cohesive(p, scale, name, clim, nb)
            if actor is None and plane is not None:
                p.add_text("Cut: no interface face on this side of the plane", position="upper_left",
                           font_size=th.font("info"), color=th.color("warn"))
                self._draw_cut_plane(plane, g.points)
                p.render()
                return
            if actor is not None:
                self._res_actor = actor
                self._draw_cut_plane(plane, g.points)
                self._draw_outlines(mesh)
                if not self.coh_only.isChecked():
                    p.add_mesh(mesh, color="#c8c8c8", opacity=0.12 * self.view_opacity(), show_edges=False,
                               reset_camera=False, pickable=False)
                else:
                    try:                                     # outlines of the model (sharp edges) for orientation
                        edges = mesh.extract_surface().extract_feature_edges(45.0)
                        p.add_mesh(edges, color="#707070", opacity=0.5, reset_camera=False, pickable=False)
                    except Exception:  # noqa: BLE001
                        pass
                ner = _n_eroded(self.frame)
                p.add_text(f"t = {self.frame.time * 1e6:.3f} µs    deformation ×{scale:g}    interfaces: "
                           f"{self.coh_filter.currentText()}" + (f"    {ner} eroded element(s)" if ner else "")
                           + f"\nCSDMG max {np.nanmax(vals):.4g}", position="upper_left", font_size=th.font("info"),
                           color=th.color("text"))
                p.render()
                return
        self._draw_cut_plane(plane, g.points)
        self._draw_outlines(mesh)
        self._res_actor = p.add_mesh(mesh, scalars=name, cmap=self.cmap_combo.currentText(), n_colors=nb if nb > 0 else 256,
                   nan_color="#bdbdbd", opacity=self.view_opacity(),
                   clim=clim, show_edges=self.res_edges_cb.isChecked(), edge_color="#303030", line_width=0.3,
                   scalar_bar_args={"title": name, "fmt": "%.3e", "vertical": True, "position_x": 0.86,
                                    "position_y": 0.1, "height": 0.8, "width": 0.07, "color": th.color("text"),
                                    "title_font_size": th.font("bar_title"), "label_font_size": th.font("bar_label"),
                                    "n_labels": th.prefs.get("bar_labels") or (min(nb + 1, 13) if 0 < nb <= 12 else 11)},
                   reset_camera=False, point_size=self.sph_size.value(),
                   render_points_as_spheres=not self.sph_style.currentData())
        if ghost is not None and ghost.any():         # elements discarded by the value filter
            try:
                gm, _ = self._apply_cut(g.extract_cells(np.nonzero(ghost)[0]), g.points)
                if gm.n_cells:
                    p.add_mesh(gm, color="#b0b0b0", opacity=0.12, show_edges=False, reset_camera=False,
                               pickable=False)
            except Exception:  # noqa: BLE001
                pass
        if self.undeformed_cb.isChecked():
            p.add_mesh(self.grid_initial, style="wireframe", color="#808080", opacity=0.35, reset_camera=False)
        ner = _n_eroded(self.frame)
        p.add_text(f"t = {self.frame.time * 1e6:.3f} µs    deformation ×{scale:g}"
                   + (f"    {ner} eroded element(s)" if ner else "") + "\n"
                   f"min {np.nanmin(vals):.4g}   max {np.nanmax(vals):.4g} {unit}",
                   position="upper_left", font_size=th.font("info"), color=th.color("text"))
        if getattr(self, "_probe", None) is not None:
            self._show_probe(log=False)
        self._draw_measure()
        self._draw_res_selection()
        self._draw_axi_axis(results=True)
        p.render()

    def _draw_axi_axis(self, results=False):
        """Axisymmetric model: axis of revolution (x = 0) drawn as a dash-dot line along the model, extended by
        5 % beyond it, with the label 'axis'."""
        if model_type(self.case) != "AXI" or self.mesh is None or self.mesh.nnode == 0:
            return
        try:
            X = self.mesh.nodes
            y0, y1 = float(X[:, 1].min()), float(X[:, 1].max())
            L = max(y1 - y0, float(np.ptp(X[:, 0])), 1e-12)
            y0, y1 = y0 - 0.05 * L, y1 + 0.05 * L
            n = 40
            ys = np.linspace(y0, y1, 2 * n + 1)
            pts = []
            for k in range(n):                       # dash-dot: long dash, gap, dot, gap
                a, b = ys[2 * k], ys[2 * k + 1]
                pts += [[0, a, 0], [0, a + 0.6 * (b - a), 0]]
                c = a + 0.8 * (b - a)
                pts += [[0, c, 0], [0, c + 0.05 * (b - a), 0]]
            self.plotter.add_lines(np.asarray(pts, float), color="#ff9f1a", width=2, name="axi_axis")
            self.plotter.add_point_labels(np.array([[0.0, y1, 0.0]]), ["axis"], font_size=11,
                                          text_color="#ff9f1a", shape_opacity=0.0, show_points=False,
                                          always_visible=True, name="axi_axis_label", reset_camera=False)
        except Exception:  # noqa: BLE001  (display only)
            pass

    # ======================================================================
    # Probe
    # ======================================================================
    def _sph_display_changed(self):
        """Size / style of the SPH particles: remembered, applied to the shown actor without redrawing the frame."""
        th.prefs["sph_size"] = self.sph_size.value()
        th.prefs["sph_flat"] = bool(self.sph_style.currentData())
        th.save_prefs()
        actor = getattr(self, "_res_actor", None)
        try:
            prop = actor.GetProperty()
            prop.SetPointSize(float(self.sph_size.value()))
            prop.SetRenderPointsAsSpheres(not self.sph_style.currentData())
            self.plotter.render()
        except Exception:  # noqa: BLE001
            self.refresh_view()

    def _isolate_part(self):
        """'Isolate' list: only the chosen part displayed (or all of them)."""
        nm = self.part_isolate.currentData()
        if nm:
            self.part_filter.isolate([nm])
        elif nm == "":
            self.part_filter.set_all(True)
        else:
            self._sync_isolate_combo()

    def _sync_isolate_combo(self):
        """'Isolate' list follows the check boxes (one part checked: its name; otherwise 'all parts')."""
        on, pf = self.part_filter.checked(), self.part_filter
        if pf.all_checked():
            k = 1
        elif len(on) == 1:
            k = self.part_isolate.findData(on[0])
        else:
            k = 0
        self.part_isolate.blockSignals(True)
        self.part_isolate.setCurrentIndex(max(k, 0))
        self.part_isolate.blockSignals(False)

    def _res_parts_mask(self):
        """Elements of the checked parts ("Displayed parts")."""
        pf = getattr(self, "part_filter", None)
        n = self._res_part_ids.size
        if pf is None or pf.all_checked():
            return np.ones(n, bool)
        on = [i for i, nm in enumerate(self.results_parts) if nm in set(pf.checked())]
        return np.isin(self._res_part_ids, on)

    def _vfilt_enable(self):
        """Enable the bounds of the value filter."""
        k = self.vfilt_mode.currentData() or ""
        self.vfilt_a.setEnabled(bool(k))
        self.vfilt_b.setEnabled(k in ("between", "outside"))
        self.vfilt_b_lbl.setEnabled(k in ("between", "outside"))
        self.vfilt_ghost.setEnabled(bool(k))

    def _elem_values(self, data, loc):
        """Value per element of the displayed field (nodal field: mean of the nodes of the element)."""
        data = np.asarray(data, float)
        if loc != "point":
            return data
        out = []
        for _, conn in self.results.blocks:
            out.append(np.nanmean(data[conn], axis=1) if conn.shape[1] > 1 else data[conn[:, 0]])
        return np.concatenate(out) if out else np.zeros(0)

    def _value_mask(self, data, loc, mode):
        """Elements whose value satisfies the filter (NaN: discarded)."""
        v = self._elem_values(data, loc)
        a = self.vfilt_a.value()
        b = self.vfilt_b.value() if mode in ("between", "outside") else a
        a, b = min(a, b), max(a, b)                       # bounds in order (input in progress)
        with np.errstate(invalid="ignore"):
            if mode == "gt":
                m = v > a
            elif mode == "lt":
                m = v < a
            elif mode == "between":
                m = (v >= a) & (v <= b)
            else:
                m = (v < a) | (v > b)
        return m & np.isfinite(v)

    def _elem_location(self, g):
        """(block, local index, type, part) of an element of global index g (order of the results)."""
        off = 0
        for b, ((etype, conn), part) in enumerate(zip(self.results.blocks, self.results.block_parts)):
            if g < off + conn.shape[0]:
                return b, g - off, etype, part
            off += conn.shape[0]
        raise IndexError(g)

    def _probe_at(self, rect):
        """Probe click: element and node under the cursor, values shown."""
        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
        except ImportError:                                  # older VTK versions
            from vtk import vtkCellPicker
        if getattr(self, "_res_actor", None) is None:
            return
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        cx, cy = (rect.left() + rect.right()) / 2, (rect.top() + rect.bottom()) / 2
        ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(self._res_actor)
        picker.Pick(cx * ratio, (H - cy) * ratio, 0, self.plotter.renderer)
        cid = picker.GetCellId()
        if cid < 0 or cid >= self._shown_cells.size:
            self.statusBar().showMessage("Probe: no element under the cursor", 5000)
            return
        g = int(self._shown_cells[cid])
        pos = np.array(picker.GetPickPosition(), dtype=float)
        b, loc_e, _, _ = self._elem_location(g)
        conn = self.results.blocks[b][1][loc_e]
        x = self.results.nodes[conn] + self._shown[5] * self.frame.u[conn].astype(float)
        nd = int(conn[np.argmin(np.linalg.norm(x - pos, axis=1))])
        self._probe = (g, nd)
        self._show_probe(log=True)
        self.plotter.render()

    def _probe_values(self, frame, g, nd, key):
        """(value at the element, value at the node) of the field key for a frame."""
        _, loc, _ = field_info(key)
        data = self.evaluator.evaluate(key, frame).astype(float)
        b, loc_e, _, _ = self._elem_location(g)
        conn = self.results.blocks[b][1][loc_e]
        if loc == "point":
            return float(np.mean(data[conn])), float(data[nd])
        # element field: nodal value = mean of the active elements around the node
        vals, off = [], 0
        for _, c in self.results.blocks:
            idx = np.nonzero(np.any(c == nd, axis=1))[0] + off
            vals.extend(data[i] for i in idx if frame.status[i] > 0.5 and np.isfinite(data[i]))
            off += c.shape[0]
        return float(data[g]), (float(np.mean(vals)) if vals else float("nan"))

    def _show_probe(self, log=True):
        """Show the probed values (and log them)."""
        g, nd = self._probe
        key, label, loc, unit, _, scale = self._shown
        try:
            ve, vn = self._probe_values(self.frame, g, nd, key)
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Probe: {exc}", 6000)
            return
        b, loc_e, etype, part = self._elem_location(g)
        xn = self.results.nodes[nd] + scale * self.frame.u[nd].astype(float)
        un = self.frame.u[nd].astype(float)
        rem = getattr(self.frame, "removed", None)
        st = "active" if self.frame.status[g] > 0.5 else ("REMESHED (replaced by tetrahedra)"
                                                           if rem is not None and rem[g] else "ERODED")
        nod_lab = "nodal value" if loc == "point" else "mean of the neighbouring elements"
        el_lab = "at the element" if loc == "cell" else "mean of its nodes"
        txt = (f"{label}  —  t = {self.frame.time * 1e6:.4g} µs\n"
               f"Element {g + 1} ({etype}, part '{part}', no. {loc_e + 1} of block {b + 1}, {st})\n"
               f"   {el_lab}: {ve:.6g} {unit}\n"
               f"Node {nd + 1}  ({xn[0]:.5g}, {xn[1]:.5g}, {xn[2]:.5g}) m\n"
               f"   {nod_lab}: {vn:.6g} {unit}\n"
               f"   U = ({un[0]:.4g}, {un[1]:.4g}, {un[2]:.4g}) m")
        p = self.plotter
        p.add_text(txt, position="upper_right", font_size=th.font("probe"), color=th.color("probe"), name="probe_text")
        p.add_points(xn[None, :], color="#d000ff", point_size=14, render_points_as_spheres=True,
                     name="probe_node", reset_camera=False, pickable=False)
        try:
            cell = self.res_grid.extract_cells([g])
            p.add_mesh(cell, style="wireframe", color="#d000ff", line_width=3, name="probe_elem",
                       reset_camera=False, pickable=False)
        except Exception:  # noqa: BLE001
            pass
        if log:
            self.probe_log.appendPlainText(
                f"t={self.frame.time * 1e6:.4g} µs  {key}  element {g + 1}: {ve:.6g}   node {nd + 1}: {vn:.6g} {unit}")

    def _toggle_res_select(self, on):
        """Toggle the selection on the results."""
        if on:
            for a in (self.probe_action, self.measure_action):
                if a is not None and a.isChecked():
                    a.setChecked(False)
            if self.tabs.currentIndex() != self.results_tab_index:
                self.tabs.setCurrentIndex(self.results_tab_index)
        if self.select_action.isChecked() != bool(on):    # "Selection" button of the view toolbar
            self.select_action.blockSignals(True)
            self.select_action.setChecked(bool(on))
            self.select_action.blockSignals(False)
        self.picker.set_active(on)
        self.statusBar().showMessage(
            "Results selection: drag with the left button (Shift = add, Ctrl = remove). "
            "Turn it off to rotate the view." if on else "Ready")

    def _res_points(self):
        """Displayed coordinates (deformed, scale of the view) of the nodes of the results."""
        scale = self._shown[5] if getattr(self, "_shown", None) else 1.0
        return np.asarray(self.results.nodes, float) + scale * np.asarray(self.frame.u, float)

    def _res_select(self, rect, mods):
        """Area selection of nodes on the results."""
        if self.frame is None or getattr(self, "_shown", None) is None:
            return
        if self.sel_target.currentData() != "nodes":
            self._res_pick(rect, mods)
            return
        W, H = self.plotter.interactor.width(), self.plotter.interactor.height()
        x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        if x1 - x0 < 6 and y1 - y0 < 6:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0, x1, y0, y1 = cx - 6, cx + 6, cy - 6, cy + 6
        try:
            M = picking.camera_matrix(self.plotter.renderer)
            shown = getattr(self, "_shown_cells", np.zeros(0, np.int64))
            if self.through_combo.currentData():          # all the nodes of the displayed elements
                cells = np.arange(shown.size)
            else:                                         # visible faces in the area
                try:
                    ratio = self.plotter.ren_win.GetSize()[0] / max(W, 1)
                    area = (x0 * ratio, (H - y1) * ratio, x1 * ratio, (H - y0) * ratio)
                    if getattr(self, "_res_actor", None) is None:
                        raise RuntimeError("no displayed results")
                    cells = picking.visible_cells(self.plotter.renderer, self._res_actor, area)
                    cells = cells[cells < shown.size]
                except Exception as exc:  # noqa: BLE001
                    self.statusBar().showMessage(f"Visible-node selection unavailable ({exc}): "
                                                 "all displayed nodes used", 8000)
                    cells = np.arange(shown.size)
            cand = self._nodes_of_elements(shown[cells])
            pts = self._res_points()
            circ = getattr(self.picker, "last_circle", None)
            if circ is not None:
                picked = picking.nodes_in_circle(pts, cand, M, W, H, circ)
            else:
                picked = picking.nodes_in_rect(pts, cand, M, W, H, (x0, y0, x1, y1))
        except Exception as exc:  # noqa: BLE001
            self.error("Selection", exc)
            return
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & QtCore.Qt.KeyboardModifier.ControlModifier)
        mode = "add" if shift else "remove" if ctrl else (self.sel_mode.currentData() or "replace")
        self._set_res_selection(picking.combine(getattr(self, "res_manual_sel", np.zeros(0, np.int64)), picked, mode))

    def _res_pick(self, rect, mods):
        """Click / area selection on the results: nodes, elements or parts."""
        t = self.sel_target.currentData()
        shown = getattr(self, "_shown_cells", np.zeros(0, np.int64))
        mode = self._sel_mode(mods)
        cur = getattr(self, "res_manual_elems", np.zeros(0, np.int64))
        try:
            pts = self._res_points()
            if t == "elems":
                el = self._area_elements(rect, getattr(self, "_res_actor", None), shown, shown, pts,
                                         self.results.blocks)
                self.res_manual_elems = picking.combine(cur, el, mode)
            else:
                cid, pos = self._pick_cell(getattr(self, "_res_actor", None), rect)
                if cid < 0 or cid >= shown.size:
                    self.statusBar().showMessage("Selection: no element under the cursor", 5000)
                    return
                g = int(shown[cid])
                if t in ("plane", "surface"):              # on the displayed deformed configuration
                    b, _, _, part = self._elem_location(g)
                    conn = self._elem_conn(self.results.blocks, g)
                    nd = int(conn[np.argmin(np.linalg.norm(pts[conn] - pos, axis=1))])
                    bids = [i for i, bp in enumerate(self.results.block_parts) if bp == part]
                    if t == "surface":
                        hint = getattr(self, "_last_pick_normal", None)
                        ids, faces = picking.surface_faces(pts, self.results.blocks, bids, nd, pos, hint,
                                                           float(self.sel_angle.value()))
                        msg = (f"surface of part '{part}' through node {nd + 1}: {faces.shape[0]} faces, "
                               f"{ids.size} nodes (edge angle {self.sel_angle.value():.0f}°)")
                    else:
                        n = getattr(self, "_last_pick_normal", None)
                        if n is None or not np.all(np.isfinite(n)) or np.linalg.norm(n) < 1e-12:
                            n = picking.face_normal_near(pts[conn], pos)
                        n = picking.snap_axis(n)
                        blk = [self.results.blocks[i][1] for i in bids]
                        cand = np.unique(np.concatenate([c.ravel() for c in blk]))
                        ids = picking.plane_nodes(pts, cand, pts[nd], n, picking.plane_tolerance(pts, blk))
                        msg = f"plane of part '{part}' through node {nd + 1}: {ids.size} nodes"
                    self._set_res_selection(picking.combine(getattr(self, "res_manual_sel", np.zeros(0, np.int64)),
                                                            np.asarray(ids, np.int64), mode))
                    self.statusBar().showMessage(msg, 10000)
                    return
                if t == "elem":
                    self.res_manual_elems = picking.combine(cur, np.array([g]), mode)
                    b, loc, et, part = self._elem_location(g)
                    self.statusBar().showMessage(f"element {g + 1} ({et}, part '{part}', no. {loc + 1} of block "
                                                 f"{b + 1})", 8000)
                else:
                    conn = self._elem_conn(self.results.blocks, g)
                    nd = int(conn[np.argmin(np.linalg.norm(pts[conn] - pos, axis=1))])
                    self._set_res_selection(picking.combine(getattr(self, "res_manual_sel", np.zeros(0, np.int64)),
                                                            np.array([nd]), mode))
                    self.statusBar().showMessage(f"node {nd + 1}", 8000)
                    return
        except Exception as exc:  # noqa: BLE001
            self.error("Selection", exc)
            return
        self._set_res_selection(getattr(self, "res_manual_sel", np.zeros(0, np.int64)))

    def _nodes_of_elements(self, elems):
        """Nodes of the elements elems (results mesh)."""
        elems = np.asarray(elems, dtype=np.int64)
        if elems.size == 0:
            return elems
        out, off = [], 0
        for _, conn in self.results.blocks:
            m = (elems >= off) & (elems < off + conn.shape[0])
            if m.any():
                out.append(conn[elems[m] - off].ravel())
            off += conn.shape[0]
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)

    def _set_res_selection(self, ids):
        """Set the selection on the results."""
        self.res_manual_sel = np.asarray(ids, dtype=np.int64)
        n = self.res_manual_sel.size
        ne = getattr(self, "res_manual_elems", np.zeros(0)).size
        if hasattr(self, "res_sel_label"):
            parts = ([f"{n} node{'s' if n > 1 else ''}"] if n else []) + \
                    ([f"{ne} element{'s' if ne > 1 else ''}"] if ne else [])
            self.res_sel_label.setText("  " + " and ".join(parts) + " selected on the results" if parts
                                       else "  nothing selected on the results")
        self._update_sel_label()
        self._draw_res_selection()
        self.plotter.render()

    def _draw_res_selection(self):
        """Draw the selection on the results."""
        sel = getattr(self, "res_manual_sel", None)
        el = getattr(self, "res_manual_elems", None)
        if self.results is None or self.frame is None or self.tabs.currentIndex() != self.results_tab_index:
            self.plotter.remove_actor("res_selection", render=False)
            self.plotter.remove_actor("res_sel_elems", render=False)
            return
        if sel is None or sel.size == 0:
            self.plotter.remove_actor("res_selection", render=False)
        else:
            self.plotter.add_points(self._res_points()[sel], color=SEL_COLOR, point_size=11,
                                    render_points_as_spheres=True, name="res_selection",
                                    reset_camera=False, pickable=False)
        grid = getattr(self, "res_grid", None)
        if el is None or el.size == 0 or grid is None or el.max() >= grid.n_cells:
            self.plotter.remove_actor("res_sel_elems", render=False)
        else:
            try:
                self.plotter.add_mesh(grid.extract_cells(el), style="wireframe", color=SEL_COLOR, line_width=3,
                                      name="res_sel_elems", reset_camera=False, pickable=False)
            except Exception:  # noqa: BLE001
                pass

    def create_result_set(self):
        """Create a set from the results (criterion or selection)."""
        if self.results is None:
            self.error("Sets", "no results loaded"); return
        d = ResultSetDialog(self)
        if not d.exec() or d.created is None:
            return
        name, kind, ids = d.created
        self.res_sets[name] = (kind, ids)
        self._save_result_sets()
        self.statusBar().showMessage(f"set '{name}': {ids.size} {'nodes' if kind == 'node' else 'elements'} "
                                     f"(Set histories… to plot / export)", 8000)
        if d.open_hist.isChecked():
            h = SetHistoryDialog(self)
            h.set_combo.setCurrentIndex(max(h.set_combo.findData(name), 0))
            h.exec()

    def _result_set_names(self):
        """Names of the sets saved with the results."""
        from ..sets import load_sets
        return list(load_sets(Path(self.results.workdir) / "sets_results.npz"))

    def _save_result_sets(self):
        """Save the sets created from the results."""
        from ..sets import load_sets, save_sets
        wd = Path(self.results.workdir)
        pre = set(load_sets(wd / "sets.npz"))
        own = {k: v for k, v in self.res_sets.items() if k not in pre}
        save_sets(wd / "sets_results.npz", own)

    def delete_result_sets(self):
        """Delete sets created from the results."""
        if self.results is None:
            self.error("Sets", "no results loaded"); return
        names = self._result_set_names()
        if not names:
            self.error("Sets", "no set created from these results"); return
        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("Delete result sets")
        lay = QtWidgets.QVBoxLayout(dlg)
        lst = QtWidgets.QListWidget()
        for n in names:
            it = QtWidgets.QListWidgetItem(n)
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Unchecked)
            lst.addItem(it)
        lay.addWidget(lst)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if not dlg.exec():
            return
        for i, n in enumerate(names):
            if lst.item(i).checkState() == QtCore.Qt.CheckState.Checked:
                self.res_sets.pop(n, None)
        self._save_result_sets()

    def show_set_history(self):
        """Open the set history window."""
        if self.results is None:
            self.error("Sets", "no results loaded"); return
        if not getattr(self, "res_sets", None):
            self.error("Sets", "no set for these results: create sets (Sets tab) then run the "
                               "job again, or reload results of the current mesh"); return
        SetHistoryDialog(self).exec()

    def show_xy_curves(self):
        """Open the X/Y curves window (any quantity against any other)."""
        if self.results is None:
            self.error("X/Y curves", "no results loaded"); return
        XYPlotDialog(self).exec()

    def show_crack_speed(self):
        """Open the crack speed window."""
        if self.results is None:
            self.error("Crack speed", "no results loaded"); return
        CrackSpeedDialog(self).exec()

    def _probe_clear(self):
        """Remove the probe markers."""
        self._probe = None
        for n in ("probe_text", "probe_node", "probe_elem"):
            self.plotter.remove_actor(n, render=False)
        self.probe_log.clear()
        self.plotter.render()

    def probe_history(self):
        """Time history of the probed point."""
        if getattr(self, "_probe", None) is None or self.results is None:
            self.error("Probe", "no probed point: turn on 'Probe' and click on the model")
            return
        g, nd = self._probe
        key, label, loc, unit, _, _ = self._shown
        t, ve, vn = [], [], []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for i in range(self.results.nframes):
                fr = self.results.frame(i)
                a, b_ = self._probe_values(fr, g, nd, key)
                t.append(fr.time * 1e6); ve.append(a); vn.append(b_)
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            self.error("Probe", exc)
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.probe_log.appendPlainText(f"# {label} [{unit}] — element {g + 1} / node {nd + 1}\n# t (µs)\telement\tnode")
        for a, b_, c in zip(t, ve, vn):
            self.probe_log.appendPlainText(f"{a:.6g}\t{b_:.6g}\t{c:.6g}")
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"{label} — element {g + 1}, node {nd + 1}")
        dlg.resize(800, 500)
        lay = QtWidgets.QVBoxLayout(dlg)
        plots = CurvePlots(dlg)
        ta = np.array(t)
        if np.isfinite(ve).any():
            plots.line(0, ta, np.array(ve, float), color="b", label=f"element {g + 1}", width=2)
        if np.isfinite(vn).any():
            plots.line(0, ta, np.array(vn, float), color="r", label=f"node {nd + 1}", width=2)
        plots.labels(0, xlabel="time (µs)", ylabel=f"{label} ({unit})")
        plots.draw()
        lay.addWidget(chart_with_legend(dlg, [(f"element {g + 1}", "b"), (f"node {nd + 1}", "r")], plots.widget()))
        dlg.finished.connect(lambda *_: plots.close())
        dlg.show()

    # ======================================================================
    # Results
    # ======================================================================
    def load_results(self, workdir, keep_view=False):
        """Load the results of a computation directory (fields, sets, histories) and show them."""
        try:
            res = Results(workdir)
        except Exception as exc:  # noqa: BLE001
            self.error("Results", exc)
            return
        if res.nframes == 0:
            self.error("Results", "no frame in the results file")
            return
        self.results = res
        self._probe = None
        self.res_manual_sel = np.zeros(0, np.int64)
        self.res_manual_elems = np.zeros(0, np.int64)
        from ..sets import load_sets
        self.res_sets = load_sets(Path(workdir) / "sets.npz")
        if not self.res_sets and self.mesh is not None and self.mesh.nnode == res.nnode \
                and self.mesh.nelem == res.nelem:
            try:
                from ..case import evaluate_sets
                self.res_sets = evaluate_sets(self.case, self.mesh)   # sets of the current case (same mesh)
            except Exception:  # noqa: BLE001
                self.res_sets = {}
        self.res_sets.update(load_sets(Path(workdir) / "sets_results.npz"))   # sets created from the results
        try:
            from ..results import load_set_histories
            self.set_hist = load_set_histories(workdir, res)        # sets with their own (finer) output
        except Exception as exc:  # noqa: BLE001
            self.set_hist = {}
            self.log.appendPlainText(f"set histories (sethist.bin) not read: {exc}") if hasattr(self, "log") else None
        if hasattr(self, "probe_log"):
            self.probe_log.clear()
        self.evaluator = FieldEvaluator(res.nodes, res.blocks)
        cur = self.field_combo.currentData()                  # list of the fields: + SDVs of the VUMATs
        self.field_combo.blockSignals(True)
        self.field_combo.clear()
        keys = available_fields(getattr(res, "nsdv", 0), getattr(res, "cohesive_nodes", None) is not None,
                                getattr(res, "has_kinematics", False), getattr(res, "fields", None))
        for k in keys:
            lab, _, unit = field_info(k)
            self.field_combo.addItem(f"{lab} [{unit}]", k)
        self.field_combo.setCurrentIndex(keys.index(cur) if cur in keys else keys.index("MISES"))
        self.field_combo.blockSignals(False)
        self.res_grid = make_grid(res.nodes, res.blocks)
        self.grid_initial = make_grid(res.nodes, res.blocks)
        names = []
        for bp in res.block_parts:
            if bp not in names:
                names.append(bp)
        self.results_parts = names
        self._res_part_ids = np.concatenate([np.full(c.shape[0], names.index(bp))
                                             for (_, c), bp in zip(res.blocks, res.block_parts)])
        self.coh_filter.blockSignals(True)
        self.coh_filter.clear()
        self.coh_filter.addItem("All", -1)
        for k, cz in enumerate(getattr(res, "cohesive", []) or []):
            self.coh_filter.addItem(cz.get("name", f"Interface {k + 1}"), k)
        self.coh_filter.blockSignals(False)
        self._coh_faces = None
        self.part_filter.set_items(names)                   # check boxes kept for the parts of the same name
        self.part_isolate.blockSignals(True)
        self.part_isolate.clear()
        self.part_isolate.addItem("Isolate a part…", None)
        self.part_isolate.addItem("All parts", "")
        for nm in names:
            self.part_isolate.addItem(f"Only {nm}", nm)
        self.part_isolate.blockSignals(False)
        self._sync_isolate_combo()
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, res.nframes - 1)
        self.frame_slider.setValue(res.nframes - 1)
        self.frame_slider.blockSignals(False)
        self.frame = res.frame(res.nframes - 1)
        self._update_frame_label()
        self.res_info.setText(f"{workdir}<br>{res.nnode} nodes, {res.nelem} elements, {res.nframes} frames, "
                              f"end time = {res.times[-1] * 1e6:.3f} µs")
        self.tabs.setCurrentIndex(self.results_tab_index)
        self.draw_results()
        if not keep_view:
            self.plotter.reset_camera()

    def update_results(self):
        """Read the displayed results directory again (computation running or continued): new frames, histories; the
        displayed frame, the view and the selection on the results are kept (the last frame stays displayed if it
        was).
        """
        old = self.results
        wd = Path(old.workdir) if old is not None else self._resolve_workdir()
        if not (wd / "results.bin").exists():
            self.error("Update results", f"no results.bin in {wd}")
            return
        idx = self.frame_slider.value() if old is not None else -1
        at_end = old is None or idx >= old.nframes - 1
        sel = getattr(self, "res_manual_sel", np.zeros(0, np.int64)).copy()
        el = getattr(self, "res_manual_elems", np.zeros(0, np.int64)).copy()
        rsets = dict(getattr(self, "res_sets", {}) or {})
        self.load_results(wd, keep_view=old is not None)
        res = self.results
        if res is None or res is old:
            return
        if old is not None and res.nnode == old.nnode and res.nelem == old.nelem:
            self.res_manual_sel, self.res_manual_elems = sel, el
            for k, v in rsets.items():
                self.res_sets.setdefault(k, v)
            if not at_end:
                self.frame_slider.setValue(min(idx, res.nframes - 1))
            self._set_res_selection(self.res_manual_sel)
        n_new = res.nframes - (old.nframes if old is not None else 0)
        self.statusBar().showMessage(f"Results updated: {res.nframes} frames ({n_new:+d}), end time "
                                     f"{res.times[-1] * 1e6:.3f} µs", 8000)

    def _update_frame_label(self):
        """Label of the current frame (index / count, time)."""
        i = self.frame_slider.value()
        self.frame_label.setText(f"{i}/{self.results.nframes - 1}  ({self.results.times[i] * 1e6:.2f} µs)")
        if hasattr(self, "frame_spin"):                     # direct access fields synchronised
            self.frame_spin.blockSignals(True)
            self.frame_spin.setRange(0, self.results.nframes - 1); self.frame_spin.setValue(i)
            self.frame_spin.blockSignals(False)
            if not self.frame_time.hasFocus():
                self.frame_time.setText(f"{self.results.times[i] * 1e6:g}")

    def _goto_time(self):
        """Frame closest to the entered time (us; units s, ms, us, ns accepted)."""
        if self.results is None:
            return
        try:
            t = parse_time_us(self.frame_time.text())
        except ValueError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        self.frame_slider.setValue(frame_from_time(self.results.times, t))
        self.frame_time.clearFocus()

    def _frame_changed(self, i, *_):
        """Frame slider moved: frame loaded and drawn."""
        if self.results is None:
            return
        self.frame = self.results.frame(i)
        self._update_frame_label()
        if self.tabs.currentIndex() == self.results_tab_index:
            self.draw_results()

    def _toggle_anim(self, on, *_):
        """Start / pause the animation."""
        if on and self.results is not None:
            self.play_btn.setText("❚❚ Pause")
            if self.frame_slider.value() >= self.frame_slider.maximum():
                self.frame_slider.setValue(0)
            self.anim_timer.start(150)
        else:
            self.play_btn.setText("▶ Animate")
            self.anim_timer.stop()

    def _anim_step(self, *_):
        """Next frame of the animation (stops at the end)."""
        i = self.frame_slider.value()
        if i >= self.frame_slider.maximum():
            self.play_btn.setChecked(False)
            return
        self.frame_slider.setValue(i + 1)

    def export_movie(self, path=None, fps=None):
        """Save the animation of the displayed field over all the frames (MP4 or GIF). The bounds of the colour scale
        are fixed over all the frames (unless manual bounds).
        """
        if self.results is None:
            self.error("Animation", "no results loaded")
            return
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save animation", "animation.mp4",
                                                            "MP4 video (*.mp4);;Animated GIF (*.gif)")
            if not path:
                return
        if fps is None:
            fps, ok = QtWidgets.QInputDialog.getInt(self, "Animation", "Frames per second:", 10, 1, 120)
            if not ok:
                return
        self.play_btn.setChecked(False)
        key = self.field_combo.currentData()
        pmask = self._res_parts_mask()
        auto = self.clim_auto.isChecked()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        cur = self.frame_slider.value()
        try:
            if auto:                                   # bounds common to all the frames
                lo, hi = np.inf, -np.inf
                for i in range(self.results.nframes):
                    fr = self.results.frame(i)
                    v = np.asarray(self.evaluator.evaluate(key, fr), dtype=float)
                    _, loc, _ = field_info(key)
                    if loc == "cell":
                        keep = (np.asarray(fr.status) > 0.5) & pmask
                        v = v[keep]
                    v = v[np.isfinite(v)]
                    if v.size:
                        lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
                if np.isfinite(lo):
                    self.clim_auto.setChecked(False)
                    self.clim_min.setValue(lo); self.clim_max.setValue(hi if hi > lo else lo + 1e-12)
            writer = movie_writer(str(path), fps)
            try:
                for i in range(self.results.nframes):
                    self.frame_slider.blockSignals(True)
                    self.frame_slider.setValue(i)
                    self.frame_slider.blockSignals(False)
                    self.frame = self.results.frame(i)
                    self._update_frame_label()
                    self.draw_results()
                    img = self.plotter.screenshot(None, return_img=True)
                    writer.append(np.asarray(img))
            finally:
                writer.close()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            self.error("Animation", exc)
            return
        finally:
            if auto:
                self.clim_auto.setChecked(True)
        QtWidgets.QApplication.restoreOverrideCursor()
        self.frame_slider.setValue(cur)
        self._frame_changed(cur)
        self.statusBar().showMessage(f"Animation saved: {path} ({self.results.nframes} frames)", 10000)

    def open_results_dialog(self):
        """Open a results directory."""
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Job folder (containing results.bin)",
                                                       str(self._resolve_workdir().parent))
        if d:
            self.load_results(d)
            self._jcmd("load_results", str(Path(d).resolve()), label="File > Load results")

    def export_vtk(self):
        """Export the results to ParaView (.vtu / .pvd)."""
        if self.results is None:
            self.error("Export", "no results loaded")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            pvd = self.results.to_vtk()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._jcmd("load_results", str(Path(self.results.workdir).resolve()), label="results exported")
        self._jcmd("export_vtk", label="File > Export to ParaView")
        QtWidgets.QMessageBox.information(self, "Export ParaView", f"File written:\n{pvd}")

    def show_energy(self):
        """Plot the energy history of the computation."""
        if self.results is None or self.results.history is None:
            self.error("Energy", "no history available")
            return
        h = self.results.history
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Energy balance")
        dlg.resize(1000, 520)
        lay = QtWidgets.QVBoxLayout(dlg)
        plots = CurvePlots(dlg)
        t = h["time"] * 1e6
        entries = []
        for key, lab, col in [("kinetic", "kinetic", "b"), ("internal", "internal", "r"),
                              ("hourglass", "hourglass", "g"), ("bulk_viscosity", "bulk viscosity", "m"),
                              ("contact", "contact", "c"), ("external_work", "external work", "y"),
                              ("cohesive", "cohesive interfaces (elastic + dissipated)", "#8c564b"),
                              ("total", "total (− external work)", "k")]:
            if key in (h.dtype.names or ()):
                plots.line(0, t, h[key], color=col, label=lab, width=2)
                entries.append((lab, col))
        plots.labels(0, xlabel="time (µs)", ylabel="energy (J)")
        plots.draw()
        lay.addWidget(chart_with_legend(dlg, entries, plots.widget()))   # legend beside the plot
        dlg.finished.connect(lambda *_: plots.close())
        dlg.show()

    def screenshot(self):
        """Save a screenshot of the 3D view."""
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Screenshot", "capture.png", "PNG (*.png)")
        if p:
            self.plotter.screenshot(p)
            self._jcmd("screenshot", str(Path(p).resolve()), label="File > Screenshot")

    # ======================================================================
    # Simulation
    # ======================================================================
    def _browse_workdir(self):
        """Choose the computation directory."""
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Job folder", str(self._base_dir()))
        if d:
            self.workdir.setText(d)

    def _resolve_workdir(self) -> Path:
        """Absolute computation directory."""
        p = Path(self.workdir.text() or "runs/gui_case")
        return p if p.is_absolute() else self._base_dir() / p

    def _background(self, label, func, done):
        """Run func() in a worker thread (responsive interface, elapsed time shown), then done(result) in the thread of
        the interface; an exception is shown ("Run").
        """
        import threading
        import time as _time
        box = {}

        def work():
            """Worker thread running func."""
            try:
                box["res"] = func()
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc
        th = threading.Thread(target=work, daemon=True)
        t0 = _time.time()
        self.run_btn.setEnabled(False)
        self._prep_busy = True
        th.start()

        bar = self._progress_bar()

        def poll():
            """Timer: elapsed time shown, done called at the end."""
            th.join(0.15)
            if th.is_alive():                            # same area as the meshing progress bar (no overlap)
                self.statusBar().clearMessage()
                self._plabel.setText(f"Preprocessing: {label}… {_time.time() - t0:.0f} s")
                bar.setRange(0, 0)                       # unknown duration: animated bar
                self._pbox.setVisible(True)
                QtCore.QTimer.singleShot(100, poll)
                return
            if not getattr(self, "_meshing", False):
                self._pbox.setVisible(False)
            bar.setRange(0, 100)
            self._prep_busy = False
            self.run_btn.setEnabled(self.process is None)
            dt = _time.time() - t0
            self._prep_log.append(f"Preprocessing: {label} ({dt:.1f} s)")
            if "exc" in box:
                self.statusBar().clearMessage()
                self.error("Run", box["exc"])
                return
            done(box.get("res"))
        poll()

    def run_simulation(self, queue=False):
        """Run the computation: case checked, model built in the background, solver started. queue: the job is
        prepared in its own folder and added to the job queue instead of being started."""
        if self._prep_busy or (self.process is not None and not queue):
            return
        try:
            self._prune_interactions()
            case = self.collect_case()
            if self.mesh is None or _parts_key(case["parts"]) != self._mesh_parts:
                if not self.regenerate_mesh():
                    return
            if self.mesh is None:
                raise ValueError("no part: create a geometry (Parts tab) before running the job")
        except Exception as exc:  # noqa: BLE001
            self.error("Run", exc)
            return
        self._prep_log = []
        self._prep_queue = bool(queue)                  # kind of the preparation in progress (queue runner)
        todo = [i for i, p in enumerate(self.case["parts"]) if is_enabled(p) and not is_meshed(p)]
        if todo:
            names = ", ".join(self.case["parts"][i]["name"] for i in todo)
            r = QtWidgets.QMessageBox.StandardButton.Yes if self._replaying else QtWidgets.QMessageBox.question(
                self, "Run", f"Part(s) not meshed (geometry only): {names}.\n\nMesh them with their current "
                "settings (Mesh tab) and run?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes or not self._mesh_set(True, rows=todo):
                self.statusBar().clearMessage()
                return
            case = self.collect_case()                    # meshed parts ("meshed" state removed)
        try:
            case, mesh, notes = active_case(case, self.mesh)     # disabled items removed
            if mesh is None or mesh.nnode == 0:
                raise ValueError("all parts are disabled: enable at least one part before running")
        except Exception as exc:  # noqa: BLE001
            self.error("Run", exc)
            return
        self._prep_log += notes
        self._background("case check", lambda: check_case(case, mesh),
                         lambda warnings: self._run_after_check(case, mesh, warnings, queue))

    def _run_after_check(self, case, mesh, warnings, queue=False):
        """After the checks: warnings confirmed, then model written and solver started (queue: folder of the
        queued job chosen, files written, job added to the queue)."""
        if warnings and self._replaying:              # replay of a journal: the job was run when recorded
            self._prep_log += ["Case check (journal replay, run anyway):"] + [f"  • {w}" for w in warnings]
        elif warnings:
            r = QtWidgets.QMessageBox.question(
                self, "Case check", "Points to check:\n\n• " + "\n• ".join(warnings)
                + "\n\nRun anyway?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                self.statusBar().clearMessage()
                return
        try:
            if queue:
                wd = self._queue_folder()
                if wd is None:
                    self.statusBar().clearMessage()
                    return
            else:
                wd = self._resolve_workdir()
                from ..jobqueue import PENDING, RUNNING
                if any(e.folder == str(wd.resolve()) and e.status in (PENDING, RUNNING)
                       for e in self._jobq.entries):
                    raise ValueError(f"the job folder {wd} belongs to a pending or running queued job (its input "
                                     "files would be overwritten): choose another job folder, or remove that job "
                                     "from the queue")
            wd.mkdir(parents=True, exist_ok=True)
            from ..model import clean_results
            clean_results(wd)                        # no file of a previous computation (cohesive.bin...)
        except Exception as exc:  # noqa: BLE001
            self.error("Run", exc)
            return
        if not queue:
            self._jcmd("run_job", label="Job > Run")
        user = any(spec.get("family") == "user" for spec in case["materials"].values())

        def prep():
            """Preparation (worker): model, VUMAT build, writing of the input files."""
            import time as _time
            steps = []
            t = _time.time()
            model = build_model(case, mesh)
            steps.append(f"  model (materials, ties, interfaces, contacts, loads): {_time.time() - t:.1f} s")
            t = _time.time()
            ctrl = make_control(case["control"])
            model.write(wd / "input.bin", ctrl)
            model.save_mesh(wd / "mesh.npz")
            save_case_file(case, wd / "case.cobra.json")
            from ..case import evaluate_sets
            from ..sets import save_sets
            save_sets(wd / "sets.npz", evaluate_sets(case, mesh))
            steps.append(f"  writing the input files: {_time.time() - t:.1f} s")
            build_log = []
            t = _time.time()
            if user:
                exe = model.executable(log=build_log)
                (wd / "vumat_build.log").write_text("\n".join(build_log), encoding="utf-8")
                steps.append(f"  compiling / checking the VUMAT(s): {_time.time() - t:.1f} s")
            else:
                exe = model.executable()
            (wd / "exe.txt").write_text(str(Path(exe).resolve()), encoding="utf-8")
            return model, ctrl, wd, exe, steps
        if queue:
            def queued(res):
                """Files of the queued job written: added to the queue (started when its turn comes)."""
                model, ctrl, wd_, exe, steps = res
                msgs = self._prep_log + steps + list(getattr(model, "messages", []))
                try:
                    (wd_ / "queue_prep.log").write_text("\n".join(msgs) + "\n", encoding="utf-8")
                    self._jobq.add(wd_, t_end=ctrl.t_end)
                except Exception as exc:  # noqa: BLE001
                    self.error("Job queue", exc)
                    return
                self._queue_refresh()
                self.statusBar().showMessage(f"Job added to the queue: {wd_}", 8000)
                if self._queue_active and self.process is None:
                    self._queue_next()
            self._background("building the model" + (" and compiling the VUMAT" if user else "")
                             + " (queued job)", prep, queued)
            return
        def start(res):
            """Files written: solver started (a queued job started meanwhile: this job goes next in the queue)."""
            if self.process is None:
                self._start_solver(case, *res)
                return
            model, ctrl, wd_, exe, steps = res
            try:
                msgs = self._prep_log + steps + list(getattr(model, "messages", []))
                (wd_ / "queue_prep.log").write_text("\n".join(msgs) + "\n", encoding="utf-8")
                e = self._jobq.add(wd_, t_end=ctrl.t_end)
                cur = self._jobq.running()
                if cur is not None:                       # right after the running job
                    i, j = self._jobq.entries.index(e), self._jobq.entries.index(cur) + 1
                    self._jobq.move(i, j - i)
            except Exception as exc:  # noqa: BLE001
                self.error("Run", exc)
                return
            self._queue_refresh()
            self.statusBar().showMessage("A queued job started meanwhile: this job is next in the queue", 15000)
        self._background("building the model" + (" and compiling the VUMAT" if user else ""), prep, start)

    def _start_solver(self, case, model, ctrl, wd, exe, steps, extra_env=None, append_log=False, prep_log=None,
                      switch_tab=True):
        """Start the solver process (environment, log, timers); prep_log: preprocessing lines shown (default: those
        of the last preparation); switch_tab: Job tab shown."""
        if not append_log:
            self.log.clear()
        for msg in (self._prep_log if prep_log is None else prep_log) + steps + getattr(model, "messages", []):
            self.log.appendPlainText(msg)
        self.log.appendPlainText(f"> {exe} {wd / 'input.bin'} {wd}\n")
        self.progress.setValue(0)
        self._t_end = ctrl.t_end
        self._stop_requested = False
        self.process = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        if not env.contains("OMP_STACKSIZE"):
            env.insert("OMP_STACKSIZE", "64M")        # stack of the OpenMP threads (VUMAT, large models)
        nth = int(case["control"].get("threads", 0))
        if nth > 0:
            env.insert("OMP_NUM_THREADS", str(nth))
        from ..model import vumat_debug
        if vumat_debug(case["materials"]):
            env.insert("COBRA_VUMAT_FPE", "1")        # invalid operations of the VUMATs trapped (source line)
        for k in ("COBRA_RESTART_FROM", "COBRA_T_END", "COBRA_RESTART", "COBRA_RESTART_DT"):
            env.remove(k)
        cc = case.get("control", {})
        env.insert("COBRA_RESTART", "1" if cc.get("restart", True) else "0")
        if cc.get("restart", True) and float(cc.get("restart_dt", 0.0) or 0.0) > 0:
            env.insert("COBRA_RESTART_DT", repr(float(cc["restart_dt"])))
        for k, v in (extra_env or {}).items():
            env.insert(k, v)
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(wd))        # files opened by a VUMAT: computation directory
        self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._proc_error)
        self._log_file = open(wd / "solver.log", "a" if append_log else "w", encoding="utf-8")
        self._run_dir = wd
        self.run_btn.setEnabled(False)
        self.cont_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.stop_btn.setText("■  Stop")
        if switch_tab:
            self.tabs.setCurrentIndex(self.run_tab_index)
        self.statusBar().showMessage("Job running…")
        self.process.start(str(exe), [str(wd / "input.bin"), str(wd)])

    def _read_output(self, *_):
        """Solver output: appended to the log, progress and live results updated."""
        txt = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._log_file.write(txt)
        self.log.moveCursor(QtGui.QTextCursor.MoveOperation.End)
        self.log.insertPlainText(txt)
        self.log.moveCursor(QtGui.QTextCursor.MoveOperation.End)
        for m in re.finditer(r"(?<![A-Za-z])t=\s*([0-9.Ee+-]+)", txt):   # simulated time (not Wext=...)
            try:
                frac = float(m.group(1)) / self._t_end
                if frac == frac:                                        # NaN discarded
                    self.progress.setValue(int(1000 * min(max(frac, 0.0), 1.0)))
            except (ValueError, OverflowError, ZeroDivisionError):
                pass
        last = None
        for m in re.finditer(r"t=\s*([0-9.Ee+-]+) \(\s*([0-9.]+) %\)\s+dt=\s*([0-9.Ee+-]+).*?\((\S+), (?:reste|left) ~(\S+)\)", txt):
            last = m
        if last is not None:                          # live follow-up (lines every 60 s / 10 %)
            self.statusBar().showMessage(f"Job running… {float(last.group(2)):.1f} %  t = {last.group(1)} s  "
                                         f"dt = {last.group(3)} s  elapsed {last.group(4)}, left ~{last.group(5)}")

    def _proc_error(self, err, *_):
        """The solver process could not be started."""
        if err == QtCore.QProcess.ProcessError.FailedToStart:
            self.log.appendPlainText("\nThe solver could not be started (missing executable or DLL?)")
            self._finished(-1, None)

    def _finished(self, code, status, *_):
        """Solver finished: queued job bookkeeping (no dialog box, next queued job started) or exit code reported
        and results loaded."""
        if self.process is None:
            return
        qe, self._queue_current = self._queue_current, None
        if qe is not None:
            self._queue_job_ended(qe, code, status)
        else:
            self._finished_single(code, status)
        if self._queue_active:
            QtCore.QTimer.singleShot(1500, self._queue_next)   # next queued job (after a manual one too)
        self._queue_refresh()

    def _end_process(self):
        """Common end of a solver process: output read, log closed, buttons reset, STOP file removed."""
        self._read_output()
        self._log_file.close()
        self.process = None
        self.run_btn.setEnabled(not self._prep_busy)
        self.cont_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("■  Stop")
        try:
            (self._run_dir / "STOP").unlink()
        except OSError:
            pass

    def _finished_single(self, code, status):
        """End of a job run with 'Run' / 'Continue': exit code reported, results loaded (dialog boxes)."""
        self._end_process()
        ok = code == 0 and status == QtCore.QProcess.ExitStatus.NormalExit
        if ok:
            stopped = "STOP requested" in self.log.toPlainText()[-20000:]
            if not stopped:
                self.progress.setValue(1000)
            self.statusBar().showMessage("Job stopped (restart file written: 'Continue simulation…' resumes it)"
                                         if stopped else "Job completed", 10000)
            try:
                self.load_results(self._run_dir)
            except Exception as exc:  # noqa: BLE001
                txt = traceback.format_exc()
                try:
                    with open(CRASH_LOG, "a", encoding="utf-8") as fh:
                        fh.write(txt)
                except OSError:
                    pass
                QtWidgets.QMessageBox.critical(self, "Reading results",
                                               f"{exc}\n\n{txt[-1500:]}\n(details in {CRASH_LOG})")
                return
            warn = [ln.strip() for ln in self.log.toPlainText().splitlines() if ln.startswith(("WARNING", "ATTENTION"))]
            if warn:
                QtWidgets.QMessageBox.warning(self, "Job completed with warnings",
                                              "\n\n".join(warn[:5]) + "\n\n(details in the log of the Job tab)")
        else:
            self.statusBar().showMessage("Job aborted or failed", 10000)
            why = exit_code_text(code, status)
            self.log.appendPlainText("\n>>> solver process ended: " + why)
            try:
                if self._log_file is not None and not self._log_file.closed:
                    self._log_file.write("\n>>> solver process ended: " + why + "\n"); self._log_file.flush()
                else:
                    with open(self._run_dir / "solver.log", "a", encoding="utf-8") as fh:
                        fh.write("\n>>> solver process ended: " + why + "\n")
            except (OSError, AttributeError, TypeError):
                pass
            log = self.log.toPlainText()
            if "Unsupported input file version" in log or "Version de fichier d'entree non supportee" in log:
                QtWidgets.QMessageBox.critical(
                    self, "Solver must be recompiled",
                    "The cobra.exe executable comes from a previous version: the input format has changed.\n\n"
                    "Recompile it in the 'Intel oneAPI command prompt', from the Cobra folder:\n"
                    "    cmake --build build")
                return
            from ..vumat import vumat_fault
            fault = vumat_fault(log)
            if fault:
                self.log.appendPlainText("\n>>> VUMAT stopped: " + fault)
            if (self._run_dir / "results.bin").exists():
                r = QtWidgets.QMessageBox.question(self, "Job aborted",
                                                   ("VUMAT stopped: " + fault + "\n\n" if fault else "")
                                                   + "The job did not end normally (" + why + ").\n"
                                                   "Show the frames already written?")
                if r == QtWidgets.QMessageBox.StandardButton.Yes:
                    self.load_results(self._run_dir)

    # ======================================================================
    # Job queue
    # ======================================================================
    def _build_queue_box(self):
        """'Job queue' box of the Job tab: queued jobs (own folders), run one after the other."""
        box = QtWidgets.QGroupBox("Job queue")
        box.setCheckable(True)
        box.setChecked(bool(self._jobq.entries))
        box.setToolTip("Jobs prepared in their own folders and run one after the other: when a job ends (completed,\n"
                       "stopped or failed), the next pending one starts automatically. The queue is kept between\n"
                       "sessions (~/.cobra_queue.json).")
        outer = QtWidgets.QVBoxLayout(box)
        inner = QtWidgets.QWidget()
        outer.addWidget(inner)
        box.toggled.connect(inner.setVisible)
        inner.setVisible(box.isChecked())
        v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 0, 0)
        self.queue_table = QtWidgets.QTableWidget(0, 5)
        self.queue_table.setHorizontalHeaderLabels(["Job", "Status", "End time (s)", "Duration", "Folder"])
        self.queue_table.horizontalHeader().setStretchLastSection(True)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_table.setMaximumHeight(170)
        self.queue_table.doubleClicked.connect(lambda *_: self._queue_load_selected())
        v.addWidget(self.queue_table)
        row = QtWidgets.QHBoxLayout()

        def btn(txt, tip, fn):
            """Button of the queue box."""
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda *_: fn())
            row.addWidget(b)
            return b
        btn("＋ Add current case…", "Check the current case, write its input files in a new folder (asked; a\n"
            "previous job is never overwritten) and append it to the queue. The case can then be modified and\n"
            "added again: each queued job keeps the model it had when it was added.",
            lambda: self.run_simulation(queue=True))
        self.queue_start_btn = btn("▶ Start queue", "Run the pending jobs one after the other (also after a job "
                                   "that fails)", self._queue_start)
        self.queue_pause_btn = btn("⏸ Pause queue", "No new job started: the running job continues (use Stop to "
                                   "stop it too)", self._queue_pause)
        btn("▲", "Move the selected job up", lambda: self._queue_edit("up"))
        btn("▼", "Move the selected job down", lambda: self._queue_edit("down"))
        btn("↺ Rerun", "Set the selected finished job back to pending (its results are overwritten when it runs)",
            lambda: self._queue_edit("reset"))
        btn("✕ Remove", "Remove the selected job from the queue (its folder is kept)", lambda: self._queue_edit("rm"))
        btn("Clear finished", "Remove the completed / stopped / failed jobs from the list (folders kept)",
            lambda: self._queue_edit("clear"))
        btn("Results", "Load the results of the selected job (also: double-click)", self._queue_load_selected)
        row.addStretch()
        v.addLayout(row)
        self.queue_status = QtWidgets.QLabel()
        v.addWidget(self.queue_status)
        self._queue_timer = QtCore.QTimer(self)
        self._queue_timer.timeout.connect(lambda: self._jobq.running() is not None and self._queue_refresh())
        self._queue_timer.start(5000)
        self._queue_refresh()
        return box

    def _queue_refresh(self):
        """Table and status line of the queue."""
        from ..jobqueue import fmt_duration, RUNNING, FAILED, DONE
        tab = getattr(self, "queue_table", None)
        if tab is None:
            return
        sel = tab.currentRow()
        q = self._jobq
        tab.setRowCount(len(q.entries))
        colors = {RUNNING: "#2a7ae2", FAILED: "#c0392b", DONE: "#2e8b57"}
        for i, e in enumerate(q.entries):
            st = e.status + (f" ({e.message})" if e.message else "")
            for j, txt in enumerate((e.name, st, f"{e.t_end:.4g}" if e.t_end else "", fmt_duration(e.duration()),
                                     e.folder)):
                it = QtWidgets.QTableWidgetItem(txt)
                if j == 1 and e.status in colors:
                    it.setForeground(QtGui.QColor(colors[e.status]))
                if j in (1, 4):
                    it.setToolTip(txt)
                tab.setItem(i, j, it)
        tab.resizeColumnsToContents()
        if 0 <= sel < len(q.entries):
            tab.selectRow(sel)
        n = q.n_pending()
        cur = q.running()
        if self._queue_active:
            txt = (f"Queue running: {cur.name}, " if cur else "Queue running: ") + f"{n} pending"
        else:
            txt = f"Queue paused: {n} pending" + (f" ({cur.name} still running)" if cur else "")
        self.queue_status.setText(txt)
        self.queue_start_btn.setEnabled(not self._queue_active)
        self.queue_pause_btn.setEnabled(self._queue_active)

    def _queue_folder(self):
        """Folder of a new queued job: proposed from the Job folder field (first free name: _2, _3...), confirmed
        by the user; None if cancelled."""
        from ..jobqueue import unique_folder
        taken = set(self._jobq.folders())
        if self.process is not None:
            taken.add(str(Path(self._run_dir).resolve()))
        prop = unique_folder(self._resolve_workdir(), taken)
        if self._replaying:
            return prop
        txt, ok = QtWidgets.QInputDialog.getText(
            self, "Add to the job queue", "Folder of the queued job (relative: to the case file folder):",
            QtWidgets.QLineEdit.EchoMode.Normal, str(prop))
        if not ok or not txt.strip():
            return None
        p = Path(txt.strip())
        p = p if p.is_absolute() else self._base_dir() / p
        if str(p.resolve()) in taken:
            raise ValueError(f"folder already used by a queued or running job: {p}")
        if (p / "input.bin").exists():
            r = QtWidgets.QMessageBox.question(self, "Add to the job queue",
                                               f"{p} already contains a job: overwrite its files?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return None
        return p

    def _queue_start(self):
        """Start the queue (the next pending job starts now, or when the running job ends)."""
        if self._jobq.n_pending() == 0:
            self.statusBar().showMessage("Job queue: no pending job (add one with '＋ Add current case…')", 8000)
            return
        self._queue_active = True
        self._queue_refresh()
        if self.process is None:
            self._queue_next()

    def _queue_pause(self):
        """Pause the queue: no new job started."""
        self._queue_active = False
        self._queue_refresh()
        self.statusBar().showMessage("Job queue paused (the running job continues)", 8000)

    def _queue_next(self):
        """Start the next pending queued job (if the queue is active and no job runs)."""
        if not self._queue_active or self.process is not None:
            return
        if self._prep_busy and not self._prep_queue:     # a job started with Run is being prepared: it goes first
            QtCore.QTimer.singleShot(2000, self._queue_next)
            return
        q = self._jobq
        while True:
            e = q.next_pending()
            if e is None:
                self._queue_active = False
                self._queue_refresh()
                self.statusBar().showMessage("Job queue finished", 15000)
                self.log.appendPlainText("\n>>> Job queue finished: " + ", ".join(
                    f"{x.name} {x.status}" for x in q.entries))
                return
            try:
                self._queue_launch(e)
                return
            except Exception as exc:  # noqa: BLE001
                q.mark_finished(e, False, message=f"not started: {exc}")
                self.log.appendPlainText(f"\n>>> Queued job {e.name} not started: {exc}")

    def _queue_launch(self, e):
        """Start the solver on a queued job (input files written when it was added)."""
        from types import SimpleNamespace
        wd = Path(e.folder)
        if not e.ready():
            raise ValueError(f"input files missing in {wd}")
        case = load_case_file(wd / "case.cobra.json")
        ctrl = make_control(case["control"])
        exe = Path((wd / "exe.txt").read_text(encoding="utf-8").strip())
        if not exe.exists():
            raise ValueError(f"solver executable not found: {exe}")
        from ..model import clean_results
        keep = {}                                    # written at the preparation, removed with the results
        for nm in ("exe.txt", "vumat_build.log"):
            try:
                keep[nm] = (wd / nm).read_bytes()
            except OSError:
                pass
        clean_results(wd)                            # rerun: results of the previous run removed
        for nm, data in keep.items():
            (wd / nm).write_bytes(data)
        try:
            prep = (wd / "queue_prep.log").read_text(encoding="utf-8").splitlines()
        except OSError:
            prep = []
        k = self._jobq.entries.index(e) + 1
        head = [f"=== Job queue: job {k} / {len(self._jobq.entries)}: {e.name} ({wd}), "
                f"{self._jobq.n_pending() - 1} pending after it ==="]
        self._jobq.mark_started(e)
        self._queue_current = e
        try:
            self._start_solver(case, SimpleNamespace(messages=[]), ctrl, wd, exe, prep, prep_log=head,
                               switch_tab=False)
        except Exception:
            self._queue_current = None
            raise
        self._queue_refresh()

    def _queue_job_ended(self, e, code, status):
        """A queued job ended: status recorded, no dialog box (the queue goes on)."""
        self._end_process()
        ok = code == 0 and status == QtCore.QProcess.ExitStatus.NormalExit
        log = self.log.toPlainText()
        stopped = ok and "STOP requested" in log[-20000:]
        msg = ""
        if not ok:
            msg = exit_code_text(code, status)
            from ..vumat import vumat_fault
            fault = vumat_fault(log)
            if fault:
                msg = "VUMAT stopped: " + fault
            self.log.appendPlainText("\n>>> solver process ended: " + exit_code_text(code, status))
            try:
                with open(Path(e.folder) / "solver.log", "a", encoding="utf-8") as fh:
                    fh.write("\n>>> solver process ended: " + exit_code_text(code, status) + "\n")
            except OSError:
                pass
            if "Unsupported input file version" in log or "Version de fichier d'entree non supportee" in log:
                msg = "solver must be recompiled (input format changed)"
                self._queue_active = False              # every queued job would fail the same way
        elif not stopped:
            self.progress.setValue(1000)
        self._jobq.mark_finished(e, ok, stopped=stopped, message=msg)
        self.log.appendPlainText(f"\n>>> Queued job {e.name}: {e.status}" + (f" ({msg})" if msg else ""))
        self.statusBar().showMessage(f"Queued job {e.name}: {e.status}", 10000)
        if not self._queue_active or self._jobq.n_pending() == 0:
            try:                                       # last job of the queue: its results shown
                if (Path(e.folder) / "results.bin").exists():
                    self.load_results(Path(e.folder))
            except Exception as exc:  # noqa: BLE001
                self.log.appendPlainText(f">>> results of {e.name} not loaded: {exc}")

    def _queue_edit(self, what):
        """Queue buttons: up / down / reset (rerun) / rm / clear."""
        q, i = self._jobq, self.queue_table.currentRow()
        try:
            if what == "clear":
                q.clear_finished()
            elif 0 <= i < len(q.entries):
                if what == "up":
                    i = q.move(i, -1)
                elif what == "down":
                    i = q.move(i, 1)
                elif what == "reset":
                    q.reset(i)
                elif what == "rm":
                    q.remove(i)
        except ValueError as exc:
            self.error("Job queue", exc)
        self._queue_refresh()
        if 0 <= i < len(q.entries):
            self.queue_table.selectRow(i)

    def _queue_load_selected(self):
        """Load the results of the selected queued job."""
        i = self.queue_table.currentRow()
        if not 0 <= i < len(self._jobq.entries):
            return
        wd = Path(self._jobq.entries[i].folder)
        if not (wd / "results.bin").exists():
            self.error("Job queue", f"no results yet in {wd}")
            return
        self.load_results(wd)

    def stop_simulation(self):
        """1st click: clean stop (STOP file read by the solver: last frame and restart file written); 2nd click:
        immediate stop.
        """
        if self.process is None:
            return
        if not getattr(self, "_stop_requested", False):
            try:
                (self._run_dir / "STOP").write_text("stop requested from the interface\n", encoding="utf-8")
                self._stop_requested = True
                self.stop_btn.setText("■  Kill now")
                self.log.appendPlainText("\n>>> Stop requested: the solver stops at its next check (a few steps), "
                                         "writes the last frame and a restart file. Click again to kill it now.")
                self.statusBar().showMessage("Stop requested (clean stop, restart file written)…")
                return
            except OSError:
                pass
        self.process.kill()

    def continue_simulation(self):
        """Continue a finished or stopped computation from its restart file, up to a new end time."""
        if self.process is not None or self._prep_busy:
            return
        from .. import restart as rst
        start = str(Path(self.results.workdir)) if self.results is not None else str(self._resolve_workdir())
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Job folder to continue (output folder)", start)
        if not d:
            return
        wd = Path(d)
        info = rst.find_restart(wd)
        if info is None:
            self.error("Continue simulation", f"{wd}: no complete restart file (restart_1.bin / restart_2.bin).\n"
                       "The job must have ended normally or been stopped with the Stop button, with 'Write "
                       "restart files' ticked (Job tab).")
            return
        try:
            from ..case import load_case as _lc
            case = _lc(wd / "case.cobra.json")
        except Exception:  # noqa: BLE001
            case = self.collect_case()
        t_old = float(case.get("control", {}).get("t_end", info["time"]))
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Continue simulation")
        f = QtWidgets.QFormLayout(dlg)
        f.addRow(QtWidgets.QLabel(f"<b>{wd}</b><br>restart file {info['path'].name}: t = {info['time'] * 1e6:.4f} µs "
                                  f"({info['size'] / 1e6:.0f} MB)<br>end time of the job: {t_old * 1e6:.4f} µs"))
        t_new = FloatEdit(max(t_old, info["time"]) * 1.5 if t_old <= info["time"] * (1 + 1e-9) else t_old,
                          "new end time")
        f.addRow("New end time (s)", t_new)
        rdt = FloatEdit(float(case.get("control", {}).get("restart_dt", 0.0) or 0.0), "restart interval")
        f.addRow("Restart files every (s, 0 = end only)", rdt)
        f.addRow(QtWidgets.QLabel("<small>Same model (input.bin of the folder), same output interval; frames and "
                                  "histories after the restart time are replaced. The case is not rebuilt: "
                                  "changes made since in the interface are ignored.</small>"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if not dlg.exec():
            return
        try:
            t_end, rdt_v = t_new.value(), rdt.value()
        except ValueError as exc:
            self.error("Continue simulation", exc)
            return
        self._continue_job(wd, t_end, rdt_v, case)

    def _continue_job(self, wd, t_end, rdt_v, case=None):
        """Continue the job of folder wd from its restart file up to t_end (restart files every rdt_v s)."""
        from .. import restart as rst
        if self.process is not None or self._prep_busy:
            return
        wd = Path(wd)
        if case is None:
            try:
                from ..case import load_case as _lc
                case = _lc(wd / "case.cobra.json")
            except Exception:  # noqa: BLE001
                case = self.collect_case()
        try:
            info = rst.check_continue(wd, t_end)
            exe = rst.saved_executable(wd)
            if exe is None:
                from ..case import build_mesh as _bm
                exe = build_model(case, _bm(case, self._base_dir())).executable()
            kept = rst.truncate_outputs(wd, info["time"])
        except Exception as exc:  # noqa: BLE001
            self.error("Continue simulation", exc)
            return
        self._jcmd("continue_job", str(wd.resolve()), float(t_end), float(rdt_v), label="Job > Continue simulation")
        case.setdefault("control", {})["t_end"] = t_end
        case["control"]["restart"] = True
        case["control"]["restart_dt"] = max(rdt_v, 0.0)
        try:
            save_case_file(case, wd / "case.cobra.json")      # end time updated
        except OSError:
            pass
        ctrl = make_control(case["control"])
        self._prep_log = [f"===== Continue from t = {info['time']:g} s to {t_end:g} s "
                          f"({kept.get('frames', 0)} frames kept) ====="]
        if self.results is not None and Path(self.results.workdir).resolve() == wd.resolve():
            self.results = None                            # truncated files: read again at the end
        self._start_solver(case, None, ctrl, wd, exe, [], extra_env=rst.continue_env(info, t_end, rdt_v),
                           append_log=True)

    # ======================================================================
    # Case files
    # ======================================================================
    def new_case(self):
        """New empty case (model type asked: 3D, 2D planar, 2D axisymmetric)."""
        dim = ask_model_type(self, model_type(self.case), "New case — model type")
        if dim is None:
            return
        self._journal_check()
        self.project_path = None
        c = empty_case()
        c["model_type"] = dim
        self.apply_case(c)
        self.regenerate_mesh(reset_camera=True)
        self._jcmd("new_case", dim, label="File > New case", reset=True)

    def open_case(self):
        """Open a case file."""
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open case", "", "Cobra case (*.cobra.json *.exfem.json *.json)")
        if not p:
            return
        try:
            case = load_case_file(p)
        except Exception as exc:  # noqa: BLE001
            self.error("Open", exc)
            return
        self._journal_check()
        loaded = copy.deepcopy(case)
        case, nfix = self.fix_missing_files(case, Path(p).resolve().parent)
        self.project_path = Path(p)
        self.apply_case(case)
        self.regenerate_mesh(reset_camera=True)
        self.setWindowTitle(f"Cobra — {self.project_path.name}" + (" *" if nfix else ""))
        self._jcmd("open_case", str(self.project_path.resolve()), label="File > Open case", reset=True,
                   baseline=loaded)
        if nfix:
            self._journal_check("files relocated")
            self.statusBar().showMessage(f"{nfix} file path(s) updated: save the case (File > Save case) to keep "
                                         "them.", 15000)

    def _model_type_changed(self):
        """Model type of the case shown (window title, status bar) and 3D-only commands disabled in 2D."""
        dim = model_type(self.case)
        lab = getattr(self, "_dim_label", None)
        if lab is None and hasattr(self, "statusBar"):
            lab = self._dim_label = QtWidgets.QLabel()
            self.statusBar().addPermanentWidget(lab)
        if lab is not None:
            lab.setText(f"  Model: {MODEL_TYPES[dim]}  ")
        for a in getattr(self, "_3d_only", []):
            a.setEnabled(dim == "3D")
        if getattr(self, "_axi_action", None) is not None:
            self._axi_action.setEnabled(dim == "3D")

    def change_model_type(self):
        """Change the model type of the open case (the parts must have elements of the new type)."""
        dim = ask_model_type(self, model_type(self.case), "Model type of the case")
        if dim is None or dim == model_type(self.case):
            return
        if self.case.get("parts"):
            r = QtWidgets.QMessageBox.question(
                self, "Model type",
                f"Change the model type to '{MODEL_TYPES[dim]}'?\nThe existing parts keep their geometry and "
                "elements: parts with elements of the other type must be re-meshed (Mesh tab) or replaced.")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.case["model_type"] = dim
        set_model_dim(dim)
        self._model_type_changed()
        self.regenerate_mesh(reset_camera=True)
        self._jcmd("set_model_type", dim, label="Model > Model type")

    def export_inp(self):
        """Export the assembled, meshed model (parts, materials, sections, orientations, interactions, conditions,
        loads, explicit step) to an .inp keyword file, in SI or mm-t-s-MPa units."""
        from ..inp_writer import export_inp
        if not self.case.get("parts"):
            self.error("Export .inp", "no part")
            return
        units, ok = QtWidgets.QInputDialog.getItem(
            self, "Export .inp", "Units of the file:", ["SI (m, kg, s, Pa)", "mm-t-s-MPa"], 0, False)
        if not ok:
            return
        start = str(Path(self.project_path).with_suffix(".inp")) if self.project_path else "model.inp"
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export the meshed model", start, "Input file (*.inp)")
        if not fn:
            return
        if self.mesh is None or self._mesh_parts != _parts_key(self.case["parts"]):
            if not self.regenerate_mesh():
                return
        try:
            act, amesh, notes = active_case(self.case, self.mesh)
            warns = export_inp(act, amesh if amesh is not None else self.mesh, fn,
                               "mm" if units.startswith("mm") else "SI")
        except Exception as exc:  # noqa: BLE001
            self.error("Export .inp", exc)
            return
        warns = list(notes or []) + warns
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Information if not warns else QtWidgets.QMessageBox.Icon.Warning)
        box.setWindowTitle("Export .inp")
        box.setText(f"Model written to {fn}" + (f" ({len(warns)} remark(s), see the details)" if warns else ""))
        if warns:
            box.setDetailedText("\n".join(warns))
        box.exec()

    def convert_to_axi(self):
        """Convert the 3D case into a 2D axisymmetric case about a chosen axis (section of the parts by a meridian
        half-plane; extensive data of a sector model x 2 pi / angle). The result is a new, unsaved case."""
        from ..axisym import convert_case
        from .widgets import AxiConvertDialog
        if model_type(self.case) != "3D":
            self.error("Axisymmetric conversion", "the case is not a 3D model")
            return
        if not self.case.get("parts"):
            self.error("Axisymmetric conversion", "no part to convert")
            return
        d = AxiConvertDialog(self)
        if not d.exec():
            return
        axis, origin, h = d.values()
        if self.mesh is None or self._mesh_parts != _parts_key(self.case["parts"]):
            if not self.regenerate_mesh():
                return
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                act, amesh, notes = active_case(self.case, self.mesh)   # disabled items left out
                new, msgs, fac = convert_case(act, amesh if amesh is not None else self.mesh, axis, origin, h,
                                              remove_overlaps=d.remove_overlaps())
                msgs = msgs + list(notes or [])
                try:                                          # the profiles must mesh: problems listed
                    build_mesh(new, self._base_dir())
                except Exception as exc:  # noqa: BLE001
                    msgs.insert(1, f"MESH CHECK FAILED — {exc} (the case can still be opened and the part fixed)")
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            self.error("Axisymmetric conversion", exc)
            return
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle("Axisymmetric conversion")
        box.setText(f"2D axisymmetric case ready ({len(new['parts'])} part(s)). Open it as a new, unsaved case? "
                    "(the 3D case stays in its file: save it first if needed)")
        box.setDetailedText("\n".join(msgs))
        box.setInformativeText("\n".join(m for m in msgs[:2] if m))
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Open | QtWidgets.QMessageBox.StandardButton.Cancel)
        if box.exec() != QtWidgets.QMessageBox.StandardButton.Open:
            return
        self._journal_check()
        self.project_path = None
        self.apply_case(new)
        self.regenerate_mesh(reset_camera=True)
        self.setWindowTitle("Cobra — axisymmetric conversion (not saved)")
        self.statusBar().showMessage("2D axisymmetric case: check the conditions and loads (details of the "
                                     "conversion in the dialog), then File > Save case as…", 20000)

    def fix_missing_files(self, case, base_dir):
        """Files of the case (meshes .inp / .npz, CAD, surfaces, VUMAT sources...) that do not exist any more: the user
        points to their new location (a single file, or a folder searched by name); the other missing files found in
        the same folder are relocated automatically. Returns (case, number of paths updated)."""
        from ..case import missing_files, relocate_file, search_missing, resolve_file
        nfix = 0
        skipped = set()
        while True:
            miss = {k: v for k, v in missing_files(case, base_dir).items() if k not in skipped}
            if not miss:
                break
            old, users = next(iter(miss.items()))
            name = Path(old.replace("\\", "/")).name
            more = len(miss) - 1
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            box.setWindowTitle("Missing file")
            box.setText(f"File not found:\n{resolve_file(old, base_dir)}\n\nUsed by: {', '.join(users)}"
                        + (f"\n\n{more} other missing file(s)." if more else ""))
            box.setInformativeText("Locate the file (the other missing files found in the same folder are "
                                   "relocated too), or search a folder (and its sub-folders) for all the missing "
                                   "files by name.")
            b_loc = box.addButton("Locate…", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            b_dir = box.addButton("Search a folder…", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            b_skip = box.addButton("Skip", QtWidgets.QMessageBox.ButtonRole.RejectRole)
            b_all = box.addButton("Skip all", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
            box.setDefaultButton(b_loc)
            box.exec()
            clicked = box.clickedButton()
            if clicked is b_all:
                break
            if clicked is b_loc:
                ext = Path(name).suffix
                flt = (f"{ext[1:].upper()} file (*{ext});;" if ext else "") + "All files (*)"
                start = str(base_dir / name) if base_dir else name
                newp, _ = QtWidgets.QFileDialog.getOpenFileName(self, f"Locate {name}", start, flt)
                if not newp:
                    continue
                nfix += relocate_file(case, old, str(Path(newp).resolve()))
                found = search_missing(case, [Path(newp).parent], base_dir, recursive=False)
                nfix += len(found)
            elif clicked is b_dir:
                d = QtWidgets.QFileDialog.getExistingDirectory(self, f"Folder containing {name}",
                                                               str(base_dir) if base_dir else "")
                if not d:
                    continue
                found = search_missing(case, [d], base_dir, recursive=True)
                nfix += len(found)
                if old not in found:
                    QtWidgets.QMessageBox.information(self, "Missing file", f"{name} was not found in {d}"
                                                      + (f" ({len(found)} other file(s) found)" if found else "."))
            else:
                skipped.add(old)
        if skipped:
            self.statusBar().showMessage(f"{len(skipped)} file(s) still missing: the parts that use them cannot "
                                         "be meshed.", 15000)
        return case, nfix

    def save_case(self, files_dir=None):
        """Save the case (to its file, or ask for one). Self-contained case: the external files are stored in it
        (files_dir: folder of their relative paths, default that of the case file)."""
        if self.project_path is None:
            return self.save_case_as()
        case = self.collect_case()
        embed = bool(case.get("self_contained"))
        try:
            if embed:
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    sizes = save_case_file(case, self.project_path, embed=True,
                                           base_dir=files_dir or Path(self.project_path).resolve().parent)
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
                tot = sum(sizes.values())
                self.statusBar().showMessage(f"Self-contained case saved: {self.project_path} ({len(sizes)} file(s) "
                                             f"stored, {tot / 2**20:.1f} MB before compression)", 10000)
                from ..case import missing_files
                miss = missing_files(case, files_dir or Path(self.project_path).resolve().parent)
                if not case.get("embed_user_code"):
                    from ..case import referenced_files, is_user_code
                    ext = sorted({t for loc, _, t, _ in referenced_files(case) if is_user_code(loc)})
                    if ext:
                        self.statusBar().showMessage(
                            f"Self-contained case saved: {self.project_path} ({len(sizes)} file(s) stored); user "
                            f"subroutines NOT stored, still needed: {', '.join(Path(t).name for t in ext)}", 15000)
                if miss:
                    QtWidgets.QMessageBox.warning(self, "Save", "Files not found, not stored in the case:\n"
                                                  + "\n".join(miss))
            else:
                save_case_file(case, self.project_path)
                self.statusBar().showMessage(f"Case saved: {self.project_path}", 5000)
        except Exception as exc:  # noqa: BLE001
            self.error("Save", exc)
            return
        self._jcmd("save_case", str(Path(self.project_path).resolve()), label="File > Save case")

    # ======================================================================
    # Journal of the operations (.rpy)
    # ======================================================================
    def start_journal(self):
        """Start the journal (cobra.rpy of the current directory, see cobra/journal.py): initial case recorded, then
        every change of the case and every file / job operation."""
        from ..journal import Recorder
        snap = self._journal_snapshot()
        self.journal = Recorder.open_default(snap if snap is not None else self.case)
        if self.journal is None:
            return
        if self.project_path is not None:
            try:                                     # reference: the case as stored in the file
                base = load_case_file(self.project_path)
            except Exception:  # noqa: BLE001
                base = snap
            self.journal.command("open_case", str(Path(self.project_path).resolve()), label="case opened at start",
                                 baseline=base)
            if snap is not None:
                self.journal.check(snap, "files relocated")
        else:
            self.journal.command("new_case", model_type(self.case), label="new case at start",
                                 baseline={**empty_case(), "model_type": model_type(self.case)})
            if snap is not None:
                self.journal.check(snap, "initial case")
        QtWidgets.QApplication.instance().installEventFilter(_JournalFilter(self))

    def _journal_snapshot(self):
        """Current case (inputs of the widgets included) or None if it cannot be read now (invalid input, mesh being
        built...)."""
        if self._replaying or getattr(self, "_meshing", False) or self._prep_busy:
            return None
        try:
            return self.collect_case()
        except Exception:  # noqa: BLE001
            return None

    def _journal_schedule(self):
        """Journal check shortly after a user action (several events grouped)."""
        if self.journal is None or self._jpending or self._replaying:
            return
        self._jpending = True
        QtCore.QTimer.singleShot(250, self._journal_check)

    def _journal_check(self, label=None):
        """Record the changes of the case since the last record (label: comment, default the current tab)."""
        self._jpending = False
        if self.journal is None or self._replaying:
            return
        snap = self._journal_snapshot()
        if snap is None:
            return
        if label is None:
            label = self.tabs.tabText(self.tabs.currentIndex()).replace("&", "") + " tab"
            dlg = QtWidgets.QApplication.activeModalWidget()
            if dlg is not None and dlg.windowTitle():
                label += f" ({dlg.windowTitle()})"
        try:
            self.journal.check(snap, label)
        except Exception:  # noqa: BLE001  (the journal must never break the interface)
            pass

    def _jcmd(self, name, *args, label="", reset=False, baseline=None):
        """Record a file / job command (pending changes of the case written first); reset: the case after it is the
        new reference (opened / new case), or baseline when given (case as read from the file)."""
        if self.journal is None or self._replaying:
            return
        try:
            if not reset:
                self._journal_check()
            if reset and baseline is None:
                baseline = self._journal_snapshot() or self.case
            self.journal.command(name, *args, label=label, baseline=baseline if reset else None)
        except Exception:  # noqa: BLE001
            pass

    def _journaled(self, fn, label):
        """Run a menu action, then record the resulting changes of the case under label."""
        self._journal_check()
        fn()
        self._journal_check(label)

    def replay_journal(self, path=None):
        """File > Replay journal: commands of a .rpy file applied to the current session (case shown and meshed,
        jobs run and waited for)."""
        if self.process is not None or self._prep_busy:
            self.error("Replay journal", "a job is running")
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Replay journal", "", "Cobra journal (*.rpy *.py)")
            if not path:
                return
        if self.journal is not None and Path(path).resolve() == self.journal.path:
            self.error("Replay journal", "this is the journal of the current session: replay a copy of it (or the "
                       "journal of the previous session, cobra_previous.rpy)")
            return
        from ..journal import Session
        self._journal_check()
        sess = Session(window=self)
        self._replaying = True
        self.statusBar().showMessage(f"Replaying {Path(path).name}…")
        try:
            sess.replay(path)
        except Exception as exc:  # noqa: BLE001
            self._replaying = False
            self.error("Replay journal", f"{Path(path).name}: {exc}\n\n" + traceback.format_exc()[-1500:])
        finally:
            self._replaying = False
        self.statusBar().showMessage(f"Journal replayed: {Path(path).name}", 8000)
        self._jcmd("replay", str(Path(path).resolve()), label="File > Replay journal", reset=True)

    def show_journal(self):
        """File > Show journal file: path of the journal of the session."""
        if self.journal is None:
            QtWidgets.QMessageBox.information(self, "Journal", "No journal for this session (COBRA_JOURNAL=0 or the "
                                              "current directory is not writable).")
            return
        self._journal_check()
        QtWidgets.QMessageBox.information(
            self, "Journal", f"Operations of this session recorded in:\n{self.journal.path}\n\n"
            "Replay: File > Replay journal… (copy the file first: it is rewritten at each session; the previous "
            "session is kept as cobra_previous.rpy), or without interface:\n    python -m cobra.journal file.rpy")

    def save_case_as(self):
        """Save the case to a new file; option: self-contained case (the external files it uses stored in it)."""
        dlg = QtWidgets.QFileDialog(self, "Save case", str(self.project_path or "cas.cobra.json"),
                                    "Cobra case (*.cobra.json)")
        dlg.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dlg.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog, True)   # (to show the option below)
        dlg.setDefaultSuffix("cobra.json")
        emb = QtWidgets.QCheckBox("Self-contained case: store the external files in the case file (meshes .inp / "
                                  ".npz, CAD, surfaces): no dependency on other files")
        emb.setChecked(bool(self.case.get("self_contained")))
        emb.setToolTip("The files used by the case are stored in the .cobra.json, compressed: the case can be moved\n"
                       "or sent alone. When it is opened, they are extracted to a cache folder (cobra_embedded in\n"
                       "the temporary folder; COBRA_EMBED_DIR: other folder). The case stays self-contained for the\n"
                       "next saves (File > Save case) until it is saved again without this option.\n"
                       "Large meshes give a large case file. User subroutines: see the option below.")
        ucode = QtWidgets.QCheckBox("    also store the user subroutines (VUMAT / vudegrade sources of the materials)")
        ucode.setChecked(bool(self.case.get("embed_user_code")))
        ucode.setToolTip("Unticked (default): the Fortran sources of the user subroutines are NOT stored in the case\n"
                         "file (confidential code): the case keeps their paths and needs them to run VUMAT materials.\n"
                         "Ticked: they are stored too (case fully independent; anyone with the case file can read\n"
                         "them).")
        ucode.setEnabled(emb.isChecked())
        emb.toggled.connect(ucode.setEnabled)
        lay = dlg.layout()
        for w in (emb, ucode):
            if isinstance(lay, QtWidgets.QGridLayout):
                lay.addWidget(w, lay.rowCount(), 0, 1, lay.columnCount())
            else:
                lay.addWidget(w)
        if not dlg.exec() or not dlg.selectedFiles():
            return
        p = dlg.selectedFiles()[0]
        old_dir = self.project_path.resolve().parent if self.project_path else Path.cwd()
        if emb.isChecked():
            self.case["self_contained"] = True
            if ucode.isChecked():
                self.case["embed_user_code"] = True
            else:
                self.case.pop("embed_user_code", None)
        else:
            self.case.pop("self_contained", None)
            self.case.pop("embed_user_code", None)
        self.project_path = Path(p)
        self.setWindowTitle(f"Cobra — {self.project_path.name}")
        self.save_case(files_dir=old_dir)

    # ======================================================================
    def error(self, title, exc):
        """Show an error message (with the traceback for unexpected exceptions)."""
        msg = str(exc)
        if isinstance(exc, Exception) and not isinstance(exc, (ValueError, KeyError, FileNotFoundError)):
            msg += "\n\n" + "".join(traceback.format_exception_only(type(exc), exc))
        QtWidgets.QMessageBox.critical(self, title, msg)

    def closeEvent(self, ev):  # noqa: N802
        """Closing the window: asks before stopping a running computation."""
        if self.process is not None:
            nq = self._jobq.n_pending() if self._queue_active else 0
            r = QtWidgets.QMessageBox.question(self, "Job running", "A job is running"
                                               + (f" ({nq} more queued job(s) pending: they stay in the queue)"
                                                  if nq else "") + ". Stop it and quit?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
            self._queue_active = False
            qe, self._queue_current = self._queue_current, None
            self.process.kill()
            self.process.waitForFinished(2000)
            if qe is not None:
                self._jobq.mark_finished(qe, False, message="killed (interface closed)")
        self.anim_timer.stop()
        self.picker.set_active(False)
        if self.journal is not None:
            self._journal_check()
            self.journal.close()
            self.journal = None
        self.plotter.close()
        super().closeEvent(ev)


CRASH_LOG = Path.home() / "cobra_erreurs.log"


def _install_crash_logging():
    """Error log: uncaught Python exceptions (with the traceback, and a dialog box instead of a silent close) and
    low-level crashes (VTK, Qt: Python stack at the moment of the crash, via faulthandler) in
    ~/cobra_erreurs.log.
    """
    import datetime
    import faulthandler
    try:
        fh = open(CRASH_LOG, "a", encoding="utf-8")
        fh.write(f"\n===== Cobra {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====\n"); fh.flush()
        faulthandler.enable(file=fh, all_threads=True)
    except OSError:
        fh = None

    def hook(etype, value, tb):
        """Uncaught exception: written to the log and shown."""
        txt = "".join(traceback.format_exception(etype, value, tb))
        sys.__stderr__.write(txt)
        if fh is not None:
            fh.write(txt); fh.flush()
        try:
            QtWidgets.QMessageBox.critical(None, "Cobra error", f"{value}\n\n(details in {CRASH_LOG})\n\n"
                                           + txt[-1500:])
        except Exception:  # noqa: BLE001
            pass
    sys.excepthook = hook


def main(argv=None):
    """Start the interface (optional case file in argv)."""
    argv = sys.argv if argv is None else argv
    _install_crash_logging()
    if sys.platform == "win32":                 # own icon in the taskbar (otherwise the Python one)
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Cobra.SolveurExplicite")
        except Exception:  # noqa: BLE001
            pass
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName("Cobra")
    app.setOrganizationName("Cobra")
    th.load_prefs()                          # remembered display settings
    th.apply(th.saved_theme(), save=False)   # remembered day / night mode
    icon = Path(__file__).with_name("cobra.ico" if sys.platform == "win32" else "cobra.png")
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))
    args = list(argv[1:])
    rpy = None
    if "--replay" in args:                   # --replay journal.rpy: journal replayed once the window is shown
        i = args.index("--replay")
        rpy = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    case = None
    path = args[0] if args and Path(args[0]).is_file() else None
    if path:
        case = load_case_file(path)             # model type of the project (not specified: 3D)
    elif not rpy:                               # start without a project: model type asked, or a case opened
        while True:
            ch = ask_start(None, "Cobra — model type")
            if ch and ch[0] == "open":
                try:
                    case = load_case_file(ch[1]); path = ch[1]
                    break
                except Exception as exc:  # noqa: BLE001
                    QtWidgets.QMessageBox.critical(None, "Open case", f"{ch[1]}:\n{exc}")
                    continue                    # back to the choice
            case = empty_case()
            case["model_type"] = ch[1] if ch else "3D"
            break
    win = MainWindow(case)
    if path:
        win.project_path = Path(path).resolve()
        fixed, nfix = win.fix_missing_files(copy.deepcopy(win.case), win.project_path.parent)
        if nfix:                                 # files moved since the case was saved: new paths
            win.apply_case(fixed)
            win.setWindowTitle(f"Cobra — {win.project_path.name} *")
    win.start_journal()                      # cobra.rpy: operations of the session
    win.showMaximized()                      # full screen (windowed); F11: true full screen
    if rpy:
        QtCore.QTimer.singleShot(500, lambda: win.replay_journal(rpy))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

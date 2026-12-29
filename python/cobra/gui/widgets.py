"""Reusable widgets of the interface: numeric fields, selections, dialogs (boundary conditions, initial
conditions, interactions, element controls, part and mesh settings, laminates, import, loads, amplitudes, sets,
display settings), material editor and material library.
"""
from __future__ import annotations

import copy
import re
from html import escape as html_escape

import numpy as np

from . import theme as th
from PySide6 import QtCore, QtGui, QtWidgets

from .. import materials as matlib
from ..case import (MESH_GENERATORS, BC_KINDS, INTERACTION_DEFAULTS, PROPERTY_KEYS, property_kind,
                    property_defaults, generators_for, element_choices, MODEL_TYPES, PLANE_FORMULATIONS)

# Model type of the open case ("3D", "2D" planar, "AXI" axisymmetric): set by the main window (set_model_dim),
# read by the dialogs to offer the right elements, generators and options.
_MODEL_DIM = {"dim": "3D"}


def model_dim() -> str:
    """Model type of the open case."""
    return _MODEL_DIM["dim"]


def set_model_dim(dim: str) -> None:
    """Model type of the open case (main window, when a case is applied)."""
    _MODEL_DIM["dim"] = dim if dim in MODEL_TYPES else "3D"


ELEMENT_LABELS_2D = {"4R": "4-node quadrilaterals, reduced integration (1 point + hourglass control)",
                     "4": "4-node quadrilaterals, full integration (2 × 2 points, B-bar)",
                     "3": "3-node triangles (constant strain)"}


def fill_2d_elements(combo, current: str) -> None:
    """Element combo of a 2D model: quadrilaterals (reduced / full integration) and triangles of the model type
    (CPE: plane, the strain / stress formulation is a part setting; CAX: axisymmetric)."""
    combo.clear()
    for e in element_choices(model_dim()):
        combo.addItem(f"{e} ({ELEMENT_LABELS_2D[e[3:]]})", e)
    cur = str(current or "")
    suf = cur[3:] if cur[:3] in ("CPE", "CPS", "CAX") else "4R"
    combo.setCurrentIndex(max(combo.findData(element_choices(model_dim())[0][:3] + suf), 0))


def parse_float(text: str) -> float:
    """Parse a number with a decimal comma or point and scientific notation (124e9, 1,5e-3)."""
    return float(text.strip().replace(",", ".").replace(" ", ""))


class CheckListButton(QtWidgets.QToolButton):
    """Button with a drop-down checkable list (the menu stays open while checking): "All" / "None" / "Invert" at
    the top. The text of the button summarises the selection; the functions of on_change are called at each
    change.
    """

    def __init__(self, what="parts", parent=None):
        """Empty list of items; what: noun used in the summary text ("parts"...)."""
        super().__init__(parent)
        self.what = what
        self.names: list[str] = []
        self._on: list[bool] = []
        self.on_change = []
        self.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(self)
        box = QtWidgets.QWidget(menu)
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(4, 4, 4, 4)
        row = QtWidgets.QHBoxLayout()
        for txt, fn, tip in (("All", lambda: self.set_all(True), "Check all the items"),
                             ("None", lambda: self.set_all(False), "Uncheck all the items"),
                             ("Invert", self.invert, "Invert the check states"),
                             ("Isolate", self.isolate_current,
                              "Show only the highlighted item(s) (double-click an item: show only it)")):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda *_, f=fn: f())
            row.addWidget(b)
        lay.addLayout(row)
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumWidth(300)
        self.list.setMinimumHeight(220)
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setToolTip("Tick / untick the items. Double-click: show only this item. Right-click: isolate, "
                             "hide, show all")
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemDoubleClicked.connect(lambda it: self.isolate([it.text()]))
        self.list.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._context_menu)
        lay.addWidget(self.list)
        self._before_isolate = None                    # check states before the last isolation (restore)
        act = QtWidgets.QWidgetAction(menu)
        act.setDefaultWidget(box)
        menu.addAction(act)
        self.setMenu(menu)
        self._update_text()

    def set_items(self, names, checked=None):
        """Set the items (names), keeping the check state of the names already present (checked: initial state)."""
        keep = dict(zip(self.names, self._on))
        self.names = list(names)
        if checked is None:
            self._on = [keep.get(n, True) for n in self.names]
        else:
            self._on = [n in set(checked) for n in self.names]
        self._fill()

    def _fill(self):
        """Refill the list widget from the names and states."""
        ck = QtCore.Qt.CheckState
        self.list.blockSignals(True)
        same = self.list.count() == len(self.names) and all(
            self.list.item(i).text() == n for i, n in enumerate(self.names))
        if same:                                      # same items: states updated in place (selection and scroll
            for i, on in enumerate(self._on):         # position kept; no item deleted while one of its signals runs)
                self.list.item(i).setCheckState(ck.Checked if on else ck.Unchecked)
        else:
            self.list.clear()
            for n, on in zip(self.names, self._on):
                it = QtWidgets.QListWidgetItem(n)
                it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(ck.Checked if on else ck.Unchecked)
                self.list.addItem(it)
        self.list.blockSignals(False)
        self._update_text()

    def _item_changed(self, *_):
        """Item toggled in the list: states updated."""
        for i in range(min(self.list.count(), len(self._on))):
            self._on[i] = self.list.item(i).checkState() == QtCore.Qt.CheckState.Checked
        self._changed()

    def _changed(self):
        """Update the text and call the on_change functions."""
        self._update_text()
        for f in self.on_change:
            f()

    def set_all(self, on):
        """Check (on=True) or uncheck all the items."""
        self._on = [bool(on)] * len(self.names)
        self._fill(); self._changed()

    def invert(self):
        """Invert the check state of all the items."""
        self._on = [not o for o in self._on]
        self._fill(); self._changed()

    def set_checked(self, names):
        """Check exactly the given names."""
        sel = set(names)
        self._on = [n in sel for n in self.names]
        self._fill(); self._changed()

    def isolate(self, names):
        """Show only the given names (the previous check states are kept for 'Restore')."""
        sel = [n for n in names if n in self.names]
        if not sel:
            return
        if self._before_isolate is None or set(self.checked()) != set(self._isolated or ()):
            self._before_isolate = dict(zip(self.names, self._on))
        self._isolated = list(sel)
        self.set_checked(sel)

    _isolated = None

    def isolate_current(self):
        """Show only the highlighted items (or the current item)."""
        names = [it.text() for it in self.list.selectedItems()]
        if not names and self.list.currentItem() is not None:
            names = [self.list.currentItem().text()]
        self.isolate(names)

    def restore(self):
        """Check states as before the last isolation."""
        if self._before_isolate is None:
            return
        keep = self._before_isolate
        self._before_isolate = self._isolated = None
        self._on = [keep.get(n, True) for n in self.names]
        self._fill(); self._changed()

    def _context_menu(self, pos):
        """Right-click on the list: show only / hide this item, show all, restore."""
        it = self.list.itemAt(pos)
        sel = [i.text() for i in self.list.selectedItems()]
        if it is not None and it.text() not in sel:
            sel = [it.text()]
        m = QtWidgets.QMenu(self.list)
        if sel:
            lab = sel[0] if len(sel) == 1 else f"{len(sel)} selected {self.what}"
            m.addAction(f"Show only {lab}", lambda: self.isolate(sel))
            m.addAction(f"Hide {lab}", lambda: self.set_checked([n for n in self.checked() if n not in sel]))
            m.addAction(f"Show {lab} too", lambda: self.set_checked(self.checked() + sel))
            m.addSeparator()
        m.addAction(f"Show all {self.what}", lambda: self.set_all(True))
        a = m.addAction("Restore the selection before isolating", self.restore)
        a.setEnabled(self._before_isolate is not None)
        m.exec(self.list.mapToGlobal(pos))

    def checked(self) -> list:
        """Names of the checked items."""
        return [n for n, o in zip(self.names, self._on) if o]

    def all_checked(self) -> bool:
        """Are all the items checked?"""
        return all(self._on)

    def _update_text(self):
        """Summary text of the button (all / none / k of n / names)."""
        n, k = len(self.names), sum(self._on)
        if n == 0 or k == n:
            txt = f"All {self.what}"
        elif k == 0:
            txt = f"No {self.what[:-1] if self.what.endswith('s') else self.what}"
        elif k <= 2:
            txt = ", ".join(self.checked())
        else:
            txt = f"{k} / {n} {self.what}"
        self.setText(txt + "  ▾")
        self.setToolTip("Displayed: " + (", ".join(self.checked()) if 0 < k < n else txt))


class FloatEdit(QtWidgets.QLineEdit):
    """Tolerant numeric field (comma or point), checked when read."""

    def __init__(self, value: float = 0.0, label: str = "", parent=None):
        """Field with an initial value; label: name used in error messages."""
        super().__init__(parent)
        self.label = label
        self.setValue(value)
        self.textChanged.connect(self._check)

    def setValue(self, v: float) -> None:
        """Set the value (6 significant digits)."""
        self.setText(f"{float(v):.6g}")

    def value(self) -> float:
        """Value of the field (ValueError with the label if invalid)."""
        try:
            return parse_float(self.text())
        except ValueError:
            raise ValueError(f"invalid numeric value for '{self.label}': {self.text()!r}") from None

    def _check(self, *_) -> None:
        """Colour the field red while its text is not a valid number."""
        try:
            parse_float(self.text())
            self.setStyleSheet("")
        except ValueError:
            self.setStyleSheet(f"background-color: {th.color('error_bg')};")


class ChoiceEdit(QtWidgets.QComboBox):
    """Parameter with discrete values (coded as float in the input file): same interface as FloatEdit."""

    def __init__(self, choices: dict, value: float = 0.0, label: str = "", parent=None):
        """Combo of the choices {value: label}, initial value and label."""
        super().__init__(parent)
        self.label = label
        for v, text in choices.items():
            self.addItem(text, float(v))
        self.setValue(value)

    def setValue(self, v: float) -> None:
        """Select the choice of value v (first one if unknown)."""
        i = self.findData(float(v))
        self.setCurrentIndex(i if i >= 0 else 0)

    def value(self) -> float:
        """Value of the selected choice."""
        d = self.currentData()
        return float(d if d is not None else 0.0)

    # same text interface as FloatEdit (entered values kept when the family changes)
    def text(self) -> str:
        """Value as text (FloatEdit interface)."""
        return f"{self.value():.6g}"

    def setText(self, txt: str) -> None:
        """Select from a text value (ignored if invalid)."""
        try:
            self.setValue(parse_float(txt))
        except ValueError:
            pass


class _TableCurve(QtWidgets.QWidget):
    """Small preview of a tabulated curve: data points (solid) and continuation of the model beyond the last
    point (dashed); x and y may be negative (compression)."""

    def __init__(self, parent=None):
        """Empty preview."""
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.data = None
        self.xlabel = "x"

    def set_data(self, d, xlabel="x"):
        """Preview dict of materials.table_preview (None: nothing drawn)."""
        self.data, self.xlabel = d, xlabel
        self.update()

    def paintEvent(self, _ev):
        """Draw the curve (y in MPa) with the axes through the origin."""
        if self.data is None:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        fg = self.palette().color(QtGui.QPalette.ColorRole.WindowText)
        x, y = np.asarray(self.data["x"], float), np.asarray(self.data["y"], float)
        xe, ye = np.asarray(self.data["xe"], float), np.asarray(self.data["ye"], float)
        xa, ya = np.r_[x, xe, 0.0], np.r_[y, ye, 0.0]
        x0, x1 = float(xa.min()), float(xa.max())
        y0, y1 = float(ya.min()), float(ya.max())
        dx, dy = (x1 - x0) or 1.0, (y1 - y0) or 1.0
        x0, x1, y0, y1 = x0 - 0.03 * dx, x1 + 0.03 * dx, y0 - 0.05 * dy, y1 + 0.05 * dy
        L, R, T, B = 58, 10, 8, 22
        w, h = self.width() - L - R, self.height() - T - B
        X = lambda v: L + w * (v - x0) / (x1 - x0)  # noqa: E731
        Y = lambda v: T + h * (1 - (v - y0) / (y1 - y0))  # noqa: E731
        p.setPen(QtGui.QPen(fg, 1))
        p.drawLine(QtCore.QPointF(X(0.0), T), QtCore.QPointF(X(0.0), T + h))
        p.drawLine(QtCore.QPointF(L, Y(0.0)), QtCore.QPointF(L + w, Y(0.0)))
        p.drawText(2, T + 10, f"{y1 / 1e6:.4g} MPa")
        p.drawText(2, T + h, f"{y0 / 1e6:.4g}")
        p.drawText(int(L + w - 90), T + h + 16, f"{self.xlabel} {x1:.3g}")
        pen = QtGui.QPen(QtGui.QColor(th.color("accent")), 2)
        p.setPen(pen)
        pts = [QtCore.QPointF(X(a), Y(c)) for a, c in zip(x, y)]
        p.drawPolyline(pts)
        for q in pts:
            p.drawEllipse(q, 2.5, 2.5)
        pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawPolyline([QtCore.QPointF(X(a), Y(c)) for a, c in zip(xe, ye)])


class TableEdit(QtWidgets.QWidget):
    """Table parameter (piecewise-linear hardening, tabulated hyperelasticity): two columns pasted from a
    spreadsheet or imported from a CSV, stress shown in MPa or Pa (stored in Pa), with a preview of the points and
    of the model beyond the last one. Same interface as FloatEdit (value, text / setText, textChanged).
    context: callable returning the other parameters of the module (measures of the hyperelastic table)."""

    textChanged = QtCore.Signal(str)

    def __init__(self, value=None, label: str = "", category: str = "hardening", model: str = "tabular",
                 context=None, parent=None):
        """Editor of the table value [[x, stress (Pa)], ...]; label: name used in error messages."""
        super().__init__(parent)
        self.label, self.category, self.model = label, category, model
        self.context = context or (lambda: {})
        self.cols = matlib.TABLE_COLUMNS.get((category, model), ("x", "stress"))
        v = QtWidgets.QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(f"Columns: {self.cols[0]}, {self.cols[1]} in"))
        self.unit = QtWidgets.QComboBox()
        self.unit.addItem("MPa", 1e6); self.unit.addItem("Pa", 1.0)
        row.addWidget(self.unit)
        row.addStretch(1)
        b = QtWidgets.QPushButton("Import CSV…")
        b.clicked.connect(lambda *_: self._import())
        row.addWidget(b)
        v.addLayout(row)
        self.edit = QtWidgets.QPlainTextEdit()
        self.edit.setMinimumHeight(120)
        self.edit.setToolTip("One point per line (tab, ; , or space separated; Ctrl+V from a spreadsheet; decimal "
                             "comma accepted), first column strictly increasing. Beyond the last point the curve "
                             "follows a power-law trend fitted in log-log on the data.")
        v.addWidget(self.edit)
        self.info = QtWidgets.QLabel(); self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.plot = _TableCurve()
        v.addWidget(self.plot)
        self._scale = 1e6
        self.setValue(value if value is not None else matlib.default_module(category, model)["params"]["table"])
        self.edit.textChanged.connect(self._changed)
        self.unit.currentIndexChanged.connect(self._unit_changed)

    def _rows(self):
        """Table read from the text (stress in Pa); ValueError when unreadable."""
        from ..loads import parse_table
        try:
            d = parse_table(self.edit.toPlainText())
        except ValueError as exc:
            raise ValueError(f"'{self.label}': {exc}") from None
        d[:, 1] *= self._scale
        return d

    def setValue(self, table) -> None:
        """Show the table [[x, stress (Pa)], ...]."""
        x, y = matlib.table_arrays(table)
        k = self._scale
        self.edit.setPlainText("\n".join(f"{a:.9g}\t{c / k:.9g}" for a, c in zip(x, y)))
        self.refresh()

    def value(self) -> list:
        """Table [[x, stress (Pa)], ...] (ValueError if unreadable)."""
        return self._rows().tolist()

    def text(self) -> str:
        """Table as JSON text (FloatEdit interface; raw text kept when unreadable)."""
        import json
        try:
            return json.dumps(self.value())
        except ValueError:
            return self.edit.toPlainText()

    def setText(self, txt: str) -> None:
        """Restore from text(): JSON table (ignored if invalid)."""
        import json
        try:
            self.setValue(json.loads(txt))
        except (ValueError, TypeError):
            pass

    def _unit_changed(self, *_):
        """Display unit changed: values converted (stored stress unchanged)."""
        try:
            d = self._rows()
        except ValueError:
            self._scale = float(self.unit.currentData()); return
        self._scale = float(self.unit.currentData())
        self.edit.blockSignals(True)
        self.setValue(d.tolist())
        self.edit.blockSignals(False)

    def _changed(self, *_):
        """Text edited: preview refreshed and change signalled."""
        self.refresh()
        self.textChanged.emit(self.edit.toPlainText())

    def refresh(self, *_):
        """Description and curve preview (error in red); also called when a measure of the table changes."""
        try:
            prm = {}
            try:
                prm = dict(self.context())
            except Exception:                    # noqa: BLE001 (other fields being edited)
                pass
            prm["table"] = self._rows().tolist()
            d = matlib.table_preview(self.category, self.model, prm)
        except ValueError as exc:
            self.info.setText(f"<span style='color:#b00'>{html_escape(str(exc))}</span>")
            self.plot.set_data(None)
            return
        self.info.setText(d["info"])
        self.plot.set_data(d, self.cols[0].split()[-1])

    def _import(self):
        """Import the table from a CSV / text file (stress in the displayed unit)."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Table", "",
                                                        "Tables (*.csv *.txt *.dat *.tsv);;All (*)")
        if not path:
            return
        from pathlib import Path
        try:
            self.edit.setPlainText(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Import", str(exc))


class SelectionContext:
    """What the selection editors need to know about the current model."""

    def __init__(self, parts=(), nsets=(), manual_ids=(), nnode=0, manual_elems=(), nelem=0):
        """Parts, NSET names, current manual node / element selections and model sizes."""
        self.parts = list(parts)
        self.nsets = list(nsets)
        self.manual_ids = [int(i) for i in manual_ids]
        self.nnode = nnode
        self.manual_elems = [int(i) for i in manual_elems]
        self.nelem = nelem


class SelectionEditor(QtWidgets.QWidget):
    """Editing of a node selection."""

    TYPES = [("nodes", "Mouse selection"), ("all", "All nodes"), ("part", "Whole part"),
             ("plane", "Plane"), ("box", "Box"), ("cylinder", "Cylinder (radius around an axis)"),
             ("nset", "Node set (NSET .inp)"), ("elements", "Mouse selection: elements (clicked / picked)")]

    def __init__(self, ctx: SelectionContext, parent=None):
        """Selection editor with one page per selection type (see TYPES)."""
        super().__init__(parent)
        self.ctx = ctx
        self._ids = list(ctx.manual_ids)
        self._eids = list(getattr(ctx, "manual_elems", []))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.type_combo = QtWidgets.QComboBox()
        for key, lab in self.TYPES:
            self.type_combo.addItem(lab, key)
        lay.addWidget(self.type_combo)
        self.stack = QtWidgets.QStackedWidget()
        lay.addWidget(self.stack)

        # 0: manual selection
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.nodes_label = QtWidgets.QLabel()
        self.nodes_label.setWordWrap(True)
        self.use_current = QtWidgets.QPushButton("Replace with the current selection of the 3D view")
        self.use_current.clicked.connect(self._take_current)
        v.addWidget(self.nodes_label); v.addWidget(self.use_current)
        self.stack.addWidget(w)
        self._update_nodes_label()

        # 1: all
        self.stack.addWidget(QtWidgets.QLabel("All nodes (optionally restricted to a part)."))

        # 2: part
        w = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(w)
        self.part_combo = QtWidgets.QComboBox(); self.part_combo.addItems(ctx.parts)
        f.addRow("Part", self.part_combo)
        self.stack.addWidget(w)

        # 3: plane
        w = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(w)
        self.plane_axis = QtWidgets.QComboBox(); self.plane_axis.addItems(["x", "y", "z"])
        self.plane_value = FloatEdit(0.0, "plane position")
        self.plane_tol = FloatEdit(1e-9, "tolerance")
        f.addRow("Normal axis", self.plane_axis)
        f.addRow("Position (m)", self.plane_value)
        f.addRow("Tolerance (m)", self.plane_tol)
        self.stack.addWidget(w)

        # 4: box
        w = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(w)
        self.box_min = [FloatEdit(-1.0, f"min {c}") for c in "xyz"]
        self.box_max = [FloatEdit(1.0, f"max {c}") for c in "xyz"]
        for i, c in enumerate("xyz"):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.box_min[i]); row.addWidget(QtWidgets.QLabel("→")); row.addWidget(self.box_max[i])
            f.addRow(f"{c} min → max (m)", row)
        self.stack.addWidget(w)

        # 5: cylinder
        w = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(w)
        self.cyl_axis = QtWidgets.QComboBox(); self.cyl_axis.addItems(["x", "y", "z"]); self.cyl_axis.setCurrentText("z")
        self.cyl_rmin = FloatEdit(0.0, "min radius")
        self.cyl_rmax = FloatEdit(1.0, "max radius")
        f.addRow("Axis", self.cyl_axis)
        f.addRow("Min radius (m)", self.cyl_rmin)
        f.addRow("Max radius (m)", self.cyl_rmax)
        self.stack.addWidget(w)

        # 6: NSET
        w = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(w)
        self.nset_combo = QtWidgets.QComboBox(); self.nset_combo.setEditable(True)
        self.nset_combo.addItems(sorted(ctx.nsets))
        f.addRow("NSET", self.nset_combo)
        self.stack.addWidget(w)

        # 7: elements picked with the mouse
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.elems_label = QtWidgets.QLabel()
        self.elems_label.setWordWrap(True)
        b = QtWidgets.QPushButton("Replace with the current element selection of the 3D view")
        b.clicked.connect(self._take_current_elems)
        v.addWidget(self.elems_label); v.addWidget(b)
        self.stack.addWidget(w)
        self._update_elems_label()

        # Restriction to a part (for all / plane / box / cylinder)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Restrict to part"))
        self.restrict = QtWidgets.QComboBox()
        self.restrict.addItem("(all parts)", "")
        for p in ctx.parts:
            self.restrict.addItem(p, p)
        row.addWidget(self.restrict, 1)
        self.restrict_host = QtWidgets.QWidget(); self.restrict_host.setLayout(row)
        lay.addWidget(self.restrict_host)

        self.type_combo.currentIndexChanged.connect(self._type_changed)
        self._type_changed()

    def _type_changed(self, *_):
        """Selection type changed: page shown, part restriction shown when relevant."""
        self.stack.setCurrentIndex(self.type_combo.currentIndex())
        self.restrict_host.setVisible(self.type_combo.currentData() in ("all", "plane", "box", "cylinder"))

    def _take_current(self, *_):
        """Take the current manual node selection of the 3D view."""
        self._ids = list(self.ctx.manual_ids)
        self._update_nodes_label()

    def _take_current_elems(self, *_):
        """Take the current manual element selection of the 3D view."""
        self._eids = list(getattr(self.ctx, "manual_elems", []))
        self._update_elems_label()

    def _update_elems_label(self):
        """Label of the element selection (stored / current counts)."""
        cur = len(getattr(self.ctx, "manual_elems", []))
        self.elems_label.setText(
            f"<b>{len(self._eids)}</b> element(s) in this selection (their nodes for a node selection).<br>"
            f"Current element selection of the 3D view: {cur}.<br><i>In the 3D view: 'Selection', target "
            "'Element (click)' or 'Elements (area)', then click / drag.</i>")

    def _update_nodes_label(self):
        """Label of the node selection (stored / current counts)."""
        n = len(self._ids)
        cur = len(self.ctx.manual_ids)
        self.nodes_label.setText(
            f"<b>{n}</b> node(s) in this selection.<br>Current selection of the 3D view: {cur} node(s).<br>"
            "<i>In the 3D view: 'Selection' button, then drag (Shift = add, Ctrl = remove).</i>")

    def set_selection(self, sel: dict) -> None:
        """Show the selection dict sel in the widgets."""
        t = sel.get("type", "all")
        keys = [k for k, _ in self.TYPES]
        self.type_combo.setCurrentIndex(keys.index(t) if t in keys else 1)
        if sel.get("part"):
            i = self.restrict.findData(sel["part"])
            self.restrict.setCurrentIndex(max(i, 0))
        if t == "nodes":
            self._ids = list(sel.get("ids", []))
            self._update_nodes_label()
        elif t == "elements":
            self._eids = list(sel.get("ids", []))
            self._update_elems_label()
        elif t == "part":
            self.part_combo.setCurrentText(sel["name"])
        elif t == "plane":
            self.plane_axis.setCurrentText(sel["axis"])
            self.plane_value.setValue(sel["value"])
            self.plane_tol.setValue(sel.get("tol", 1e-9))
        elif t == "box":
            for i in range(3):
                self.box_min[i].setValue(sel["min"][i])
                self.box_max[i].setValue(sel["max"][i])
        elif t == "cylinder":
            self.cyl_axis.setCurrentText(sel.get("axis", "z"))
            self.cyl_rmin.setValue(sel.get("radius_min", 0.0))
            self.cyl_rmax.setValue(sel["radius_max"])
        elif t == "nset":
            self.nset_combo.setCurrentText(sel["name"])

    def selection(self) -> dict:
        """Selection dict from the widgets (ValueError on invalid values)."""
        t = self.type_combo.currentData()
        if t == "nodes":
            if not self._ids:
                raise ValueError("empty mouse selection: select nodes in the 3D view")
            return {"type": "nodes", "ids": [int(i) for i in self._ids], "nnode": self.ctx.nnode}
        if t == "elements":
            if not self._eids:
                raise ValueError("empty element selection: pick elements in the 3D view")
            return {"type": "elements", "ids": [int(i) for i in self._eids],
                    "nelem": int(getattr(self.ctx, "nelem", 0))}
        if t == "part":
            return {"type": "part", "name": self.part_combo.currentText()}
        if t == "nset":
            return {"type": "nset", "name": self.nset_combo.currentText()}
        if t == "plane":
            sel = {"type": "plane", "axis": self.plane_axis.currentText(),
                   "value": self.plane_value.value(), "tol": self.plane_tol.value()}
        elif t == "box":
            sel = {"type": "box", "min": [e.value() for e in self.box_min], "max": [e.value() for e in self.box_max]}
        elif t == "cylinder":
            sel = {"type": "cylinder", "axis": self.cyl_axis.currentText(),
                   "radius_min": self.cyl_rmin.value(), "radius_max": self.cyl_rmax.value()}
        else:
            sel = {"type": "all"}
        if self.restrict.currentData():
            sel["part"] = self.restrict.currentData()
        return sel


def show_rows(form, widgets, visible: bool) -> None:
    """Show / hide rows of a QFormLayout (field and its label): the options depending on a master check box only
    appear when it is checked (more compact windows).
    """
    for w in widgets:
        w.setVisible(bool(visible))
        try:
            lab = form.labelForField(w)
        except (AttributeError, TypeError):
            lab = None
        if lab is not None and lab is not w:
            lab.setVisible(bool(visible))


def shrink(dialog) -> None:
    """Adjust the size of a window after hiding / showing rows, then repaint it entirely (otherwise, under
    Windows, the old content can stay visible under the buttons when the window changes height). Deferred: the
    layout is recomputed first.
    """
    def run():
        """Deferred resize and repaint of the dialog."""
        try:
            lay = dialog.layout()
            if lay is not None:
                lay.invalidate(); lay.activate()
            dialog.adjustSize()
            dialog.update()
            dialog.repaint()
        except (AttributeError, RuntimeError):
            pass
    try:
        run()
        QtCore.QTimer.singleShot(0, run)
    except (AttributeError, RuntimeError):
        pass


class _ItemDialog(QtWidgets.QDialog):
    """Base of the BC / initial velocity dialogs."""

    def __init__(self, title, item, ctx, parent=None):
        """Dialog with a name field, a form and a selection editor for the item."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        self.form = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(item.get("name", ""))
        self.form.addRow("Name", self.name)
        self.sel = SelectionEditor(ctx)
        self.sel.set_selection(item.get("selection", {"type": "all"}))
        self.form.addRow("Nodes", self.sel)

    def _finish(self):
        """Add the OK / Cancel buttons."""
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        self.form.addRow(bb)

    def _accept(self, *_):
        """Validate the item (error message on invalid input)."""
        try:
            self.item()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


class BCDialog(_ItemDialog):
    """Boundary condition: clamped, pinned, symmetry or prescribed velocity."""

    def __init__(self, item, ctx, parent=None, amplitudes=()):
        """Dialog for the boundary condition item; amplitudes: names of the amplitudes of the case."""
        super().__init__("Boundary condition", item, ctx, parent)
        self.kind = QtWidgets.QComboBox()
        for k, (lab, _) in BC_KINDS.items():
            self.kind.addItem(lab, k)
        self.kind.setCurrentIndex(max(self.kind.findData(item.get("kind", "velocity")), 0))
        self.form.addRow("Type", self.kind)
        row = QtWidgets.QHBoxLayout()
        self.dofs = {}
        for d in "xyz":
            cb = QtWidgets.QCheckBox(d)
            cb.setChecked(d in item.get("dofs", ""))
            self.dofs[d] = cb
            row.addWidget(cb)
        row.addStretch()
        self.dof_host = QtWidgets.QWidget(); self.dof_host.setLayout(row)
        self.dof_label = QtWidgets.QLabel("Driven directions")
        self.form.addRow(self.dof_label, self.dof_host)
        rrow = QtWidgets.QHBoxLayout()
        self.rdofs = {}
        for d, lab in zip("xyz", ("UR1 (about x)", "UR2 (about y)", "UR3 (about z)")):
            cb = QtWidgets.QCheckBox(lab)
            cb.setChecked(d in item.get("rdofs", ""))
            cb.toggled.connect(lambda *_: self._kind_changed())
            self.rdofs[d] = cb
            rrow.addWidget(cb)
        rrow.addStretch()
        self.rdof_host = QtWidgets.QWidget(); self.rdof_host.setLayout(rrow)
        self.rdof_label = QtWidgets.QLabel("Blocked rotations")
        self.form.addRow(self.rdof_label, self.rdof_host)
        self.value = FloatEdit(item.get("value", 0.0), "prescribed velocity")
        self.value_label = QtWidgets.QLabel("Prescribed velocity (m/s)")
        self.form.addRow(self.value_label, self.value)
        self.amp = QtWidgets.QComboBox()
        self.amp.addItem("(none: constant velocity)", "")
        for a in amplitudes:
            self.amp.addItem(a, a)
        cur = item.get("amplitude", "") or ""
        if cur and self.amp.findData(cur) < 0:
            self.amp.addItem(f"{cur} (missing)", cur)
        self.amp.setCurrentIndex(max(self.amp.findData(cur), 0))
        self.amp.setToolTip("Time amplitude a(t): prescribed velocity v(t) = value × a(t) (amplitudes defined in the\n"
                            "Loads tab; a(t) at mid-step). Ramp from 0 to avoid a shock at t = 0.")
        self.form.addRow("Amplitude a(t)", self.amp)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.form.addRow(self.note)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._kind_changed()
        self._finish()

    NOTE_SOLID = ("Solid elements: no rotational degree of freedom, encastre and pinned both fix U1, U2, "
                  "U3. To block rotations, use 'Displacement / rotation'.")
    NOTE_DISP = ("Ticked = blocked (zero), unticked = free. Translations only: each selected node is held "
                 "along the ticked axes. With a blocked rotation, the selection is tied to its centre of mass "
                 "(rigid coupling, kinematic coupling to a reference point): it moves as a rigid body, its "
                 "translations and rotations are free or blocked along each axis.")

    def _kind_changed(self, *_):
        """Kind changed: free directions and value shown only when relevant."""
        k = self.kind.currentData()
        free = BC_KINDS[k][1] is None
        disp = k == "displacement"
        show_rows(self.form, (self.dof_host,), free)
        show_rows(self.form, (self.value,), free and not disp)
        show_rows(self.form, (self.amp,), free and not disp)
        show_rows(self.form, (self.rdof_host,), disp)
        for d in "xyz":
            self.dofs[d].setText(f"U{'xyz'.index(d) + 1} ({d})" if disp else d)
        self.dof_label.setText("Blocked translations" if disp else "Driven directions")
        rot = disp and any(cb.isChecked() for cb in self.rdofs.values())
        self.note.setText(self.NOTE_DISP + ("\n-> rigid coupling of the selection." if rot else "")
                          if disp else self.NOTE_SOLID)
        shrink(self)

    def item(self) -> dict:
        """Boundary condition dict from the widgets."""
        kind = self.kind.currentData()
        fixed = BC_KINDS[kind][1]
        out = {"name": self.name.text() or "CL", "kind": kind, "selection": self.sel.selection()}
        if kind == "displacement":
            dofs = "".join(d for d in "xyz" if self.dofs[d].isChecked())
            rdofs = "".join(d for d in "xyz" if self.rdofs[d].isChecked())
            if not dofs and not rdofs:
                raise ValueError("tick at least one translation or rotation to block")
            return {**out, "dofs": dofs, "rdofs": rdofs, "value": 0.0}
        if fixed is None:
            dofs = "".join(d for d in "xyz" if self.dofs[d].isChecked())
            if not dofs:
                raise ValueError("tick at least one direction")
            value = self.value.value()
            return {**out, "dofs": dofs, "value": value, "amplitude": self.amp.currentData() or ""}
        else:
            dofs, value = fixed, 0.0
        return {**out, "dofs": dofs, "value": value}


class VelocityDialog(_ItemDialog):
    """Initial velocity of a set of nodes."""

    def __init__(self, item, ctx, parent=None):
        """Dialog for the initial velocity item."""
        super().__init__("Initial velocity", item, ctx, parent)
        v = item.get("velocity", [0.0, 0.0, 0.0])
        self.v = [FloatEdit(v[i], f"V{c}") for i, c in enumerate("xyz")]
        row = QtWidgets.QHBoxLayout()
        for c, e in zip("xyz", self.v):
            row.addWidget(QtWidgets.QLabel(f"V{c}")); row.addWidget(e)
        self.form.addRow("Velocity (m/s)", row)
        self.form.addRow(QtWidgets.QLabel("Rows are applied in order: the last one wins."))
        self._finish()

    def item(self) -> dict:
        """Initial velocity dict from the widgets."""
        return {"name": self.name.text() or "Velocity", "selection": self.sel.selection(),
                "velocity": [e.value() for e in self.v]}


class TemperatureDialog(_ItemDialog):
    """Initial temperature of a set of nodes (averaged over the elements)."""

    def __init__(self, item, ctx, parent=None):
        """Dialog for the initial temperature item."""
        super().__init__("Initial temperature", item, ctx, parent)
        self.T = FloatEdit(item.get("T", 293.0), "temperature")
        self.form.addRow("Temperature (K)", self.T)
        self.form.addRow(QtWidgets.QLabel("Element temperature = mean of its defined nodes;\n"
                                          "otherwise, initial temperature T0 of its material."))
        self._finish()

    def item(self) -> dict:
        """Initial temperature dict from the widgets (T > 0 K)."""
        T = self.T.value()
        if T <= 0:
            raise ValueError("temperature in kelvins expected (> 0)")
        return {"name": self.name.text() or "Temperature", "selection": self.sel.selection(), "T": T}


class CohesiveWidget(QtWidgets.QWidget):
    """Traction-separation law of a cohesive interface (as *Cohesive Behavior / *Damage Initiation / *Damage
    Evolution of .inp files), entered in SI or in mm-t-s-MPa, or pasted from an .inp.
    """

    # field -> (label, kind of quantity)
    FIELDS = [("kn", "Normal stiffness Knn", "k"), ("ks", "Shear stiffness Kss", "k"),
              ("kt", "Shear stiffness Ktt", "k"), ("tn0", "Normal initiation stress tn0", "s"),
              ("ts0", "Shear initiation stress ts0", "s"),
              ("tt0", "Shear initiation stress tt0", "s"),
              ("mu_p", "Pressure sensitivity of shear initiation μp", "-"),
              ("gn", "Fracture energy GnC (mode I)", "g"), ("gs", "Fracture energy GsC (mode II)", "g"),
              ("gt", "Fracture energy GtC (mode III)", "g"), ("eta", "BK exponent η", "-"),
              ("dfail", "Effective displacement at failure δf", "l")]
    UNIT_NAMES = {"si": {"k": "Pa/m", "s": "Pa", "g": "J/m²", "l": "m", "-": "-"},
                  "mm": {"k": "N/mm³", "s": "MPa", "g": "N/mm", "l": "mm", "-": "-"}}

    def __init__(self, params: dict, parent=None):
        """Fields of the law, initialised from params (SI)."""
        super().__init__(parent)
        from .. import cohesive as cz
        self.cz = cz
        f = QtWidgets.QFormLayout(self)
        self._form = f
        f.setContentsMargins(0, 0, 0, 0)
        self.units = QtWidgets.QComboBox()
        for k, v in cz.UNITS.items():
            self.units.addItem(v[0], k)
        f.addRow("Input units", self.units)
        self.crit = QtWidgets.QComboBox()
        for k, v in cz.CRITERIA.items():
            self.crit.addItem(v, k)
        f.addRow("Damage initiation", self.crit)
        self.evol = QtWidgets.QComboBox()
        for k, v in cz.EVOLUTIONS.items():
            self.evol.addItem(v, k)
        f.addRow("Evolution (linear softening)", self.evol)
        self.edits, self.labels = {}, {}
        for k, lab, _ in self.FIELDS:
            self.edits[k] = FloatEdit(0.0, lab)
            self.labels[k] = QtWidgets.QLabel(lab)
            f.addRow(self.labels[k], self.edits[k])
            if k == "mu_p":
                self.mupg = QtWidgets.QCheckBox("μp also raises the shear fracture energy (× strength ratio²)")
                self.mupg.setToolTip(
                    "Off (default): μp raises the shear initiation strengths only; under a strong compression the\n"
                    "failure separation can fall below the initiation separation and the interface then fails at\n"
                    "once, without softening.\n"
                    "On: the shear fracture energy is multiplied by (ts0'/ts0)², which keeps the ratio of the failure\n"
                    "to the initiation separation (same softening slope as without compression). Independent energy:\n"
                    "applied on the shear fraction of the mode mix; failure displacement: × strength ratio.")
                f.addRow("", self.mupg)
        self.edits["mu_p"].setToolTip(
            "Shear initiation strengths raised by the normal compression (internal friction, Mohr-Coulomb type):\n"
            "ts0' = ts0 + μp <-tn>, tt0' = tt0 + μp <-tn>  (tn < 0: compression).\n"
            "Avoids interfaces failing in shear while they are strongly compressed (impact: compressive wave\n"
            "through the thickness). 0 = usual criteria; typical 0.2 - 0.5 for polymer-matrix laminates.")
        from ..model import COHESIVE_COMPRESSION
        self.comp = QtWidgets.QComboBox()
        for k, lab in COHESIVE_COMPRESSION.items():
            self.comp.addItem(lab, k)
        self.comp.setToolTip("Normal compression of the interface before failure:\n"
                             "• cohesive stiffness (default): Knn also in compression; each interface adds p/Knn of\n"
                             "  closure under the pressure p (gave the measured rear-face velocity on the ceramic /\n"
                             "  Dyneema impact case);\n"
                             "• hard: no interpenetration (stiffness raised to the stable penalty 0.5 m/dt²), like a\n"
                             "  pressure-overclosure=HARD contact; stiffer laminate through the thickness.")
        f.addRow("Compression (before failure)", self.comp)
        self.contact = QtWidgets.QCheckBox("Hard contact between the parts (pressure-overclosure=HARD: after failure)")
        f.addRow(self.contact)
        self.mu = FloatEdit(0.0, "friction")
        f.addRow("  contact friction μ", self.mu)
        self._build_advanced(f)
        self._unit = "si"
        self.set_values(params)
        self.units.currentIndexChanged.connect(lambda *_: self._units_changed())
        self.crit.currentIndexChanged.connect(lambda *_: self._enable())
        self.evol.currentIndexChanged.connect(lambda *_: self._enable())
        self.contact.toggled.connect(lambda *_: self._enable())
        for w in (self.adv_show, self.kel, self.rdep):
            w.toggled.connect(lambda *_: self._enable())
        self._enable()

    def _build_advanced(self, f):
        """Optional advanced settings (hidden by default): stiffness from the adjacent elements, rate-dependent
        strengths and fracture energies."""
        self.adv_show = QtWidgets.QCheckBox("Advanced settings (optional)")
        f.addRow(self.adv_show)
        self.adv = QtWidgets.QGroupBox()
        g = QtWidgets.QFormLayout(self.adv)
        self._adv_form = g
        self.kel = QtWidgets.QCheckBox("Stiffness from the adjacent elements (replaces Knn, Kss, Ktt)")
        self.kel.setToolTip(
            "Stiffnesses recomputed during the computation from the current moduli of the two elements on each side\n"
            "of every spring (in series), divided by the thickness of the interface:\n"
            "  Knn = En / t_i,  Kss = Gs / t_i,  Ktt = Gt / t_i\n"
            "En: modulus normal to the interface, Gs, Gt: shear moduli in the tangent directions.\n"
            "Built-in laws: from the state of the element (isotropic E(T), orthotropic in the material axes,\n"
            "rate-dependent Richeton modulus, initial modulus of the hyperelastic laws): nothing to enter.\n"
            "VUMAT materials: moduli read in SDVs written by the VUMAT (stress units of the VUMAT); before the\n"
            "first call, the reference stiffness of the material is used.\n"
            "The stiffness only increases (maximum reached), by 5 % per step at most, with a continuous traction;\n"
            "the fracture energies are kept. Typical use: strain-rate sensitive plies (composites, polymers).")
        g.addRow(self.kel)
        self.kthick = FloatEdit(1e-5, "interface thickness")
        self.kthick.setToolTip("Thickness t_i of the interface (resin-rich layer between the plies), typically\n"
                               "1-5 % of the ply thickness.")
        g.addRow("  Interface thickness t_i", self.kthick)
        sw = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(sw); sl.setContentsMargins(0, 0, 0, 0)
        self.ksdv = []
        for lab in ("En", "Gs", "Gt"):
            sb = QtWidgets.QSpinBox(); sb.setRange(0, 10000); sb.setPrefix(f"{lab}: ")
            self.ksdv.append(sb); sl.addWidget(sb)
        self.ksdv[2].setSpecialValueText("Gt: = Gs")
        sw.setToolTip("VUMAT materials only: numbers (1-based) of the SDVs holding the current moduli En, Gs, Gt\n"
                      "(Gt = 0: same SDV as Gs). Not used by the built-in laws of the program.")
        self.ksdv_w = sw
        g.addRow("  SDVs (VUMAT only)", sw)
        self.rdep = QtWidgets.QCheckBox("Rate-dependent strengths and fracture energies")
        self.rdep.setToolTip(
            "Initiation stresses and fracture energies scaled with the rate of separation r of each spring:\n"
            "  t0 × [1 + Ct ln(r / r0)],  G × [1 + CG ln(r / r0)]   (r < r0: no change)\n"
            "r: rate of the effective separation, filtered with the time constant τ (0 = none); factors capped at\n"
            "r_cap (0 = no cap). The failure displacement of the displacement law scales with G / t0.")
        g.addRow(self.rdep)
        self.rct = FloatEdit(0.0, "Ct"); g.addRow("  Strength coefficient Ct", self.rct)
        self.rcg = FloatEdit(0.0, "CG"); g.addRow("  Energy coefficient CG", self.rcg)
        self.rref = FloatEdit(1e-3, "r0"); g.addRow("  Reference rate of separation r0 (m/s)", self.rref)
        self.rtau = FloatEdit(0.0, "tau"); g.addRow("  Filter time constant τ (s)", self.rtau)
        self.rcap = FloatEdit(0.0, "cap"); g.addRow("  Maximum factor (0 = none)", self.rcap)
        f.addRow(self.adv)

    def _factor(self, kind, unit=None):
        """Conversion factor of a kind of quantity from the given unit system to SI."""
        u = self.cz.UNITS[unit or self._unit]
        return {"k": u[1], "s": u[2], "g": u[3], "l": u[4], "-": 1.0}[kind]

    def _relabel(self):
        """Labels of the fields with the units of the current system."""
        names = self.UNIT_NAMES[self._unit]
        for k, lab, kind in self.FIELDS:
            self.labels[k].setText(f"{lab} ({names[kind]})" if kind != "-" else lab)
        lab = self._adv_form.labelForField(self.kthick)
        if lab is not None:
            lab.setText(f"  Interface thickness t_i ({names['l']})")

    def set_values(self, p: dict):
        """Show the parameters p (SI, completed with the defaults)."""
        from ..model import COHESIVE_DEFAULTS
        p = {**COHESIVE_DEFAULTS, "contact_after": True, "mu": 0.0, **p}
        for k, _, kind in self.FIELDS:
            self.edits[k].setValue(float(p[k]) / self._factor(kind))
        self.crit.setCurrentIndex(max(self.crit.findData(p["criterion"]), 0))
        self.evol.setCurrentIndex(max(self.evol.findData(p["evolution"]), 0))
        self.contact.setChecked(bool(p.get("contact_after", True)))
        self.mupg.setChecked(bool(p.get("mu_p_energy", False)))
        self.mu.setValue(float(p.get("mu", 0.0)))
        self.comp.setCurrentIndex(max(self.comp.findData(p.get("compression", "cohesive")), 0))
        self.kel.setChecked(bool(p.get("k_elements", False)))
        self.kthick.setValue(float(p.get("k_thickness", 0.0) or 1e-5) / self._factor("l"))
        for sb, v in zip(self.ksdv, (list(p.get("k_sdv") or []) + [0, 0, 0])[:3]):
            sb.setValue(int(v))
        self.rdep.setChecked(bool(p.get("rate_dep", False)))
        self.rct.setValue(float(p.get("rate_ct", 0.0))); self.rcg.setValue(float(p.get("rate_cg", 0.0)))
        self.rref.setValue(float(p.get("rate_ref", 1e-3))); self.rtau.setValue(float(p.get("rate_tau", 0.0)))
        self.rcap.setValue(float(p.get("rate_cap", 0.0)))
        if self.kel.isChecked() or self.rdep.isChecked():
            self.adv_show.setChecked(True)
        self._relabel()

    def _units_changed(self):
        """Unit system changed: values converted."""
        vals = self.values(check=False)
        self._unit = self.units.currentData()
        self.set_values(vals)

    def _enable(self):
        """Enable the fields relevant to the criterion and the evolution law."""
        dmg = self.crit.currentData() != "none"
        ev = self.evol.currentData()
        f = self._form
        show_rows(f, [self.edits[k] for k in ("tn0", "ts0", "tt0", "mu_p")] + [self.evol, self.mupg], dmg)
        show_rows(f, [self.edits["gn"]], dmg and ev != "displacement")
        show_rows(f, [self.edits[k] for k in ("gs", "gt", "eta")], dmg and ev == "bk")
        show_rows(f, [self.edits["dfail"]], dmg and ev == "displacement")
        show_rows(f, [self.mu], self.contact.isChecked())
        adv, kel = self.adv_show.isChecked(), self.kel.isChecked()
        self.adv.setVisible(adv)
        show_rows(f, [self.edits[k] for k in ("kn", "ks", "kt")], not (adv and kel))
        g = self._adv_form
        show_rows(g, [self.kthick, self.ksdv_w], kel)
        show_rows(g, [self.rct, self.rcg, self.rref, self.rtau, self.rcap], self.rdep.isChecked() and dmg)
        self.rdep.setVisible(dmg)
        shrink(self.window())

    def values(self, check=True) -> dict:
        """Parameters of the law in SI (checked if check)."""
        out = {k: self.edits[k].value() * self._factor(kind) for k, _, kind in self.FIELDS}
        out.update(criterion=self.crit.currentData(), evolution=self.evol.currentData(),
                   contact_after=self.contact.isChecked(), mu=self.mu.value(),
                   compression=self.comp.currentData() or "cohesive", mu_p_energy=self.mupg.isChecked())
        adv = self.adv_show.isChecked()
        kel = adv and self.kel.isChecked()
        rdep = adv and self.rdep.isChecked() and out["criterion"] != "none"
        out.update(k_elements=kel, k_thickness=self.kthick.value() * self._factor("l"),
                   k_sdv=[sb.value() for sb in self.ksdv], rate_dep=rdep, rate_ct=self.rct.value(),
                   rate_cg=self.rcg.value(), rate_ref=self.rref.value(), rate_tau=self.rtau.value(),
                   rate_cap=self.rcap.value())
        if check:
            if kel and out["k_thickness"] <= 0:
                raise ValueError("cohesive interface: thickness of the interface > 0 expected")
            if rdep and out["rate_ref"] <= 0:
                raise ValueError("cohesive interface: reference rate of separation > 0 expected")
            if rdep and min(out["rate_tau"], out["rate_cap"]) < 0:
                raise ValueError("cohesive interface: negative filter time or maximum factor")
            if not kel and min(out["kn"], out["ks"], out["kt"]) <= 0:
                raise ValueError("cohesive interface: zero or negative stiffnesses")
            if out["criterion"] != "none":
                if min(out["tn0"], out["ts0"], out["tt0"]) <= 0:
                    raise ValueError("cohesive interface: zero or negative initiation stresses")
                if out["evolution"] == "displacement" and out["dfail"] <= 0:
                    raise ValueError("cohesive interface: zero displacement at failure")
                if out["evolution"] != "displacement" and out["gn"] <= 0:
                    raise ValueError("cohesive interface: zero fracture energy")
                if out["evolution"] == "bk" and (min(out["gs"], out["gt"]) <= 0 or out["eta"] <= 0):
                    raise ValueError("cohesive interface: zero shear energies or BK exponent")
            if out["mu_p"] < 0:
                raise ValueError("cohesive interface: negative pressure sensitivity μp")
            if out["mu"] < 0:
                raise ValueError("negative friction")
        return out

    def _paste(self):
        """Dialog to paste a *Surface Interaction block of an .inp."""
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("*Surface Interaction block (.inp)")
        lay = QtWidgets.QVBoxLayout(d)
        lay.addWidget(QtWidgets.QLabel("Paste the *Surface Interaction … *Damage Evolution lines of the .inp file:"))
        txt = QtWidgets.QPlainTextEdit()
        txt.setPlaceholderText("*Surface Interaction, name=IntProp-2\n*Surface Behavior, pressure-overclosure=HARD\n"
                               "*Cohesive Behavior\n 26100, 8770, 8770\n*Damage Initiation, criterion=MAXS\n"
                               " 5e+01, 3e+01, 3e+01\n*Damage Evolution, type=ENERGY, mixed mode behavior=BK, power=1.\n"
                               " 9.8,0.372,0.372")
        lay.addWidget(txt)
        u = QtWidgets.QComboBox()
        for k, v in self.cz.UNITS.items():
            u.addItem(f".inp units: {v[0]}", k)
        u.setCurrentIndex(max(u.findData("mm"), 0))
        lay.addWidget(u)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(d.accept); bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        if not d.exec():
            return
        self.apply_inp(txt.toPlainText(), u.currentData())

    def apply_inp(self, text, units):
        """Fill the law from an .inp block text in the given units (error message if not readable)."""
        try:
            p = self.cz.parse_inp(text, units)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Reading the .inp block", str(exc))
            return None
        self._unit = units
        self.units.blockSignals(True)
        self.units.setCurrentIndex(max(self.units.findData(units), 0))
        self.units.blockSignals(False)
        self.set_values(p)
        self._enable()
        return p


class InteractionDialog(QtWidgets.QDialog):
    """Tie constraint or contact between two parts, or self-contact of a part (master = slave)."""

    def __init__(self, item, parts, parent=None, props=None):
        """Dialog for an interaction item of the given type; parts: names; props: interaction properties."""
        super().__init__(parent)
        self.kind = item["type"]
        self.setWindowTitle({"tie": "Tie constraint", "cohesive": "Cohesive interface (delamination)",
                             "general": "General contact"}.get(self.kind, "Contact"))
        self.setMinimumWidth(460)
        f = QtWidgets.QFormLayout(self); self._form = f
        self.name = QtWidgets.QLineEdit(item.get("name", ""))
        f.addRow("Name", self.name)
        self.pkind = property_kind(self.kind)
        self.props = {p["name"]: p for p in (props or []) if p.get("kind") == self.pkind} if self.pkind else {}
        self.prop = QtWidgets.QComboBox()
        self.prop.addItem("(none: own parameters below)", "")
        for nm in self.props:
            self.prop.addItem(nm, nm)
        self.prop.setToolTip("Interaction property (named, shared set of contact parameters): the parameters come from\n"
                             "the named property and follow its changes (Interactions tab > Interaction properties).\n"
                             "The geometry (parts, position tolerance, symmetry) stays specific to this interaction.")
        if self.pkind:
            f.addRow("Interaction property", self.prop)
        self.master = QtWidgets.QComboBox(); self.master.addItems(parts)
        self.slave = QtWidgets.QComboBox(); self.slave.addItems(parts)
        if item.get("master") in parts:
            self.master.setCurrentText(item["master"])
        if item.get("slave") in parts:
            self.slave.setCurrentText(item["slave"])
        elif len(parts) > 1:
            self.slave.setCurrentIndex(1)
        p = dict(INTERACTION_DEFAULTS[self.kind]); p.update(item)
        if self.kind == "general":
            self.all_parts = QtWidgets.QCheckBox("All parts of the model (including those added later)")
            self.all_parts.setChecked(not p.get("parts"))
            f.addRow(self.all_parts)
            self.plist = QtWidgets.QListWidget()
            self.plist.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
            self.plist.setMaximumHeight(160)
            sel = set(p.get("parts") or [])
            for name in parts:
                li = QtWidgets.QListWidgetItem(name)
                self.plist.addItem(li)
                li.setSelected(name in sel)
            f.addRow("Parts involved (Ctrl / Shift + click)", self.plist)
            self.all_parts.toggled.connect(lambda on: self.plist.setEnabled(not on))
            self.plist.setEnabled(not self.all_parts.isChecked())
            self.self_c = QtWidgets.QCheckBox("Include self-contact of each part (fragments, failed plies; more expensive)")
            self.self_c.setChecked(bool(p.get("self_contact", False)))
            f.addRow(self.self_c)
            self.skip_b = QtWidgets.QCheckBox("Exclude pairs already bonded (Tie, cohesive interface with contact after failure)")
            self.skip_b.setChecked(bool(p.get("skip_bonded", True)))
            f.addRow(self.skip_b)
        else:
            f.addRow("Master surface (part)", self.master)
            f.addRow("Slave nodes (part)", self.slave)
        if self.kind == "cohesive":
            self.tol = FloatEdit(p["tol"], "position tolerance")
            f.addRow("Position tolerance (m, 0 = auto)", self.tol)
            self.coh = CohesiveWidget(p)
            f.addRow(self.coh)
            f.addRow(QtWidgets.QLabel(
                "<small>Slave nodes lying on the master surface (within the tolerance) are attached to it by\n"
                "traction-separation springs (tributary area of each node); D = 1: node released. CSDMG field\n"
                "in the results. For a laminate: one part per ply.</small>"))
        elif self.kind == "tie":
            self.tol = FloatEdit(p["tol"], "position tolerance")
            f.addRow("Position tolerance (m)", self.tol)
            f.addRow(QtWidgets.QLabel("0 = automatic (10 % of the mean edge length of the master surface).\n"
                                      "Slave nodes further away are not tied.\n"
                                      "Tip: master surface = coarser mesh."))
        else:
            self.normal = QtWidgets.QComboBox()
            self.normal.addItem("Hard (kinematic, no penetration)", "hard")
            self.normal.addItem("Penalty", "penalty")
            self.normal.setCurrentIndex(max(self.normal.findData(p["normal"]), 0))
            f.addRow("Normal behaviour", self.normal)
            self.kfac = FloatEdit(p["kfac"], "penalty stiffness")
            self.xi = FloatEdit(p["xi"], "damping")
            f.addRow("Normal stiffness (× m/dt², 0.05–0.2)", self.kfac)
            f.addRow("Normal damping (fraction of critical)", self.xi)
            self.mu = FloatEdit(p["mu"], "friction coefficient")
            f.addRow("Friction coefficient μ", self.mu)
            self.ktfac = FloatEdit(p["ktfac"], "tangential stiffness")
            f.addRow("Tangential penalty stiffness (× m/dt²)", self.ktfac)
            self.sym = QtWidgets.QCheckBox("Symmetric (two passes master ↔ slave)")
            self.sym.setChecked(bool(p.get("symmetric", True)))
            if self.kind != "general":
                f.addRow(self.sym)
            self.adjust = QtWidgets.QCheckBox("Adjust initial overlaps (strain-free)")
            self.adjust.setChecked(bool(p.get("adjust", True)))
            f.addRow(self.adjust)
            if self.kind == "general":
                f.addRow(QtWidgets.QLabel(
                    "General contact: one symmetric pair for each couple of parts involved (like\n"
                    "*Contact, ALL EXTERIOR in .inp files). Cost: a pair whose parts are far apart is skipped\n"
                    "at each step by a simple bounding-box test; only nearby pairs cost time."))
            else:
                f.addRow(QtWidgets.QLabel("Volumetric contact: a node is in contact as soon as it enters an element\n"
                                          "of the other part; faces uncovered by erosion take part in the contact.\n"
                                          "Same part as master and slave = SELF-CONTACT (fragments or crack lips\n"
                                          "of a failed part, folding); the immediate neighbourhood of the node is ignored."))
            self.self_lbl = QtWidgets.QLabel()
            f.addRow(self.self_lbl)
            self.normal.currentIndexChanged.connect(self._normal_changed)
            self._normal_changed()
            if self.kind != "general":
                self.master.currentIndexChanged.connect(lambda *_: self._self_changed())
                self.slave.currentIndexChanged.connect(lambda *_: self._self_changed())
                self._self_changed()
        if self.pkind:
            if item.get("property") in self.props:
                self.prop.setCurrentIndex(max(self.prop.findData(item["property"]), 0))
            self.prop.currentIndexChanged.connect(lambda *_: self._prop_changed())
            self._prop_changed()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _param_widgets(self):
        """Widgets of the parameters carried by an interaction property."""
        if self.kind == "cohesive":
            return [self.coh]
        return [self.normal, self.kfac, self.xi, self.mu, self.ktfac, self.adjust]

    def _prop_changed(self):
        """Property chosen: its parameters shown (read-only) or the own parameters editable."""
        name = self.prop.currentData() or ""
        pr = self.props.get(name)
        if pr is not None:
            vals = {**property_defaults(self.pkind), **pr}
            if self.kind == "cohesive":
                self.coh.set_values(vals); self.coh._enable()
            else:
                self.normal.setCurrentIndex(max(self.normal.findData(vals["normal"]), 0))
                self.kfac.setValue(vals["kfac"]); self.xi.setValue(vals["xi"]); self.mu.setValue(vals["mu"])
                self.ktfac.setValue(vals["ktfac"]); self.adjust.setChecked(bool(vals["adjust"]))
                self._normal_changed()
        for wdg in self._param_widgets():
            wdg.setEnabled(pr is None)
        if self.kind == "contact" and pr is None:
            self._self_changed()

    def _with_prop(self, it):
        """Interaction dict with its property reference (and the property values copied)."""
        name = self.prop.currentData() if self.pkind else ""
        if name:
            it["property"] = name
        return it

    def _self_changed(self):
        """Master = slave: self-contact (symmetry option disabled)."""
        same = self.master.currentText() == self.slave.currentText()
        self.sym.setEnabled(not same)
        self.adjust.setEnabled(not same)
        self.self_lbl.setText("→ self-contact of part '%s'" % self.master.currentText() if same else "")

    def _normal_changed(self, *_):
        """Normal behaviour changed: penalty parameters shown."""
        pen = self.normal.currentData() == "penalty"
        show_rows(self._form, [self.kfac, self.xi], pen)
        shrink(self)

    def item(self) -> dict:
        """Interaction dict from the widgets (ValueError on invalid values)."""
        if self.kind == "general":
            it = {"name": self.name.text() or "General contact", "type": "general"}
            parts = [] if self.all_parts.isChecked() else [li.text() for li in self.plist.selectedItems()]
            if not self.all_parts.isChecked() and len(parts) < 2 and not (parts and self.self_c.isChecked()):
                raise ValueError("select at least two parts (or tick 'All parts of the model')")
            it.update(parts=parts, self_contact=self.self_c.isChecked(), skip_bonded=self.skip_b.isChecked(),
                      normal=self.normal.currentData(), mu=self.mu.value(), kfac=self.kfac.value(),
                      xi=self.xi.value(), ktfac=self.ktfac.value(), adjust=self.adjust.isChecked())
            if it["mu"] < 0:
                raise ValueError("negative friction coefficient")
            if it["normal"] == "penalty" and not 0 < it["kfac"] <= 1.0:
                raise ValueError("penalty stiffness expected in ]0, 1] (0.5 recommended)")
            return self._with_prop(it)
        it = {"name": self.name.text() or {"tie": "Tie", "cohesive": "Cohesive"}.get(self.kind, "Contact"),
              "type": self.kind,
              "master": self.master.currentText(), "slave": self.slave.currentText()}
        if it["master"] == it["slave"] and self.kind in ("tie", "cohesive"):
            raise ValueError("master and slave parts must be different")
        if self.kind == "cohesive":
            it["tol"] = max(self.tol.value(), 0.0)
            it.update(self.coh.values())
        elif self.kind == "tie":
            it["tol"] = max(self.tol.value(), 0.0)
        else:
            same = it["master"] == it["slave"]
            it.update(normal=self.normal.currentData(), mu=self.mu.value(), kfac=self.kfac.value(),
                      xi=self.xi.value(), ktfac=self.ktfac.value(), symmetric=self.sym.isChecked() and not same,
                      adjust=self.adjust.isChecked() and not same)
            if it["mu"] < 0:
                raise ValueError("negative friction coefficient")
            if it["normal"] == "penalty" and not 0 < it["kfac"] <= 1.0:
                raise ValueError("penalty stiffness expected in ]0, 1] (0.5 recommended)")
        return self._with_prop(it)

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.item()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


class InteractionPropertyDialog(QtWidgets.QDialog):
    """Named interaction property (as *Surface Interaction): contact parameters (normal, friction) or cohesive law,
    shared by all the interactions that reference it.
    """

    def __init__(self, item, taken=(), parent=None):
        """Dialog for a property item; taken: names already used."""
        super().__init__(parent)
        self.kind = item.get("kind", "contact")
        self.taken = set(taken)
        self.setWindowTitle("Interaction property — " + ("contact" if self.kind == "contact" else "cohesive"))
        self.setMinimumWidth(460)
        f = QtWidgets.QFormLayout(self); self._form = f
        self.name = QtWidgets.QLineEdit(item.get("name", ""))
        f.addRow("Name", self.name)
        p = {**property_defaults(self.kind), **item}
        if self.kind == "cohesive":
            self.coh = CohesiveWidget(p)
            f.addRow(self.coh)
            f.addRow(QtWidgets.QLabel("<small>Used by cohesive interfaces (delamination).</small>"))
        else:
            self.normal = QtWidgets.QComboBox()
            self.normal.addItem("Hard (kinematic, no penetration)", "hard")
            self.normal.addItem("Penalty", "penalty")
            self.normal.setCurrentIndex(max(self.normal.findData(p["normal"]), 0))
            f.addRow("Normal behaviour", self.normal)
            self.kfac = FloatEdit(p["kfac"], "penalty stiffness")
            self.xi = FloatEdit(p["xi"], "damping")
            f.addRow("Normal stiffness (× m/dt², 0.05–0.2)", self.kfac)
            f.addRow("Normal damping (fraction of critical)", self.xi)
            self.mu = FloatEdit(p["mu"], "friction coefficient")
            f.addRow("Friction coefficient μ", self.mu)
            self.ktfac = FloatEdit(p["ktfac"], "tangential stiffness")
            f.addRow("Tangential penalty stiffness (× m/dt²)", self.ktfac)
            self.adjust = QtWidgets.QCheckBox("Adjust initial overlaps (strain-free)")
            self.adjust.setChecked(bool(p.get("adjust", True)))
            f.addRow(self.adjust)
            f.addRow(QtWidgets.QLabel("<small>Used by contacts and general contacts. The tangential stiffness is\n"
                                      "relative to the nodal mass / dt² (automatic penalty).</small>"))
            self.normal.currentIndexChanged.connect(lambda *_: self._normal_changed())
            self._normal_changed()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _normal_changed(self):
        """Normal behaviour changed: penalty parameters shown."""
        show_rows(self._form, [self.kfac, self.xi], self.normal.currentData() == "penalty")
        shrink(self)

    def item(self) -> dict:
        """Property dict from the widgets (unique name, checked values)."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("empty name")
        if name in self.taken:
            raise ValueError(f"an interaction property named '{name}' already exists")
        it = {"name": name, "kind": self.kind}
        if self.kind == "cohesive":
            v = self.coh.values()
            it.update({k: v[k] for k in PROPERTY_KEYS["cohesive"]})
        else:
            it.update(normal=self.normal.currentData(), mu=self.mu.value(), kfac=self.kfac.value(),
                      xi=self.xi.value(), ktfac=self.ktfac.value(), adjust=self.adjust.isChecked())
            if it["mu"] < 0:
                raise ValueError("negative friction coefficient")
            if it["normal"] == "penalty" and not 0 < it["kfac"] <= 1.0:
                raise ValueError("penalty stiffness expected in ]0, 1] (0.5 recommended)")
        return it

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.item()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


GEN_LABELS = {
    "R": "Radius R (m)", "L": "Length L (m)", "n_core": "Elements of the central square (per side)",
    "n_ring": "Radial elements of the ring", "n_z": "Elements along z",
    "lx": "Length x (m)", "ly": "Length y (m)", "lz": "Length z (m)",
    "nx": "Elements along x", "ny": "Elements along y", "nz": "Elements along z",
}


class ErosionRows:
    """Fields of the geometric erosion of a part (added to a QFormLayout)."""

    TIP = ("Element deletion independent of the constitutive law (like ERODE / TSMIN and\n"
           "*MAT_ADD_EROSION in LS-DYNA): useful when a failed element keeps being crushed\n"
           "(damaged ceramic in compression) or when a law diverges. Each criterion is\n"
           "disabled by a zero value; deleted elements are counted per criterion in the log.")

    def __init__(self, form, ero: dict | None):
        """Add the erosion rows to form, initialised from ero."""
        ero = ero or {}
        self.form = form
        self.on = QtWidgets.QCheckBox("Geometric erosion")
        self.on.setToolTip(self.TIP)
        self.on.setChecked(bool(ero))
        self.dtr = FloatEdit(ero.get("dt_ratio", 0.1), "critical time step ratio")
        self.dtr.setToolTip("Element deleted when its critical time step drops below this ratio × its initial\n"
                            "critical time step (crushed or highly distorted element). 0.1 recommended; 0 = off.")
        self.jmin = FloatEdit(ero.get("jmin", 0.0), "minimum V/V0")
        self.jmin.setToolTip("Element deleted when V/V0 drops below this value (e.g. 0.1 to 0.3); 0 = off.")
        self.jmax = FloatEdit(ero.get("jmax", 0.0), "maximum V/V0")
        self.jmax.setToolTip("Element deleted when V/V0 exceeds this value (> 1, e.g. 3); 0 = off.")
        self.smax = FloatEdit(ero.get("smax", 0.0), "maximum stress")
        self.smax.setToolTip("Safeguard against a diverging law: element deleted when the Mises stress\n"
                             "or |pressure| exceeds this value (Pa, e.g. 10 to 100 × the strength); 0 = off.")
        self.jc = FloatEdit(ero.get("jcorner", 0.0), "minimum corner Jacobian")
        self.jc.setToolTip("C3D8R: element deleted when its most distorted corner has a Jacobian below this\n"
                           "fraction of its initial value (shear or hourglass distortion at constant volume,\n"
                           "which V/V0 and the critical step do not see). 0.1 to 0.3 typical; 0 = off.")
        form.addRow(self.on)
        form.addRow("    critical step < r × initial step, r =", self.dtr)
        form.addRow("    minimum V/V0", self.jmin)
        form.addRow("    maximum V/V0", self.jmax)
        form.addRow("    max. stress (Pa)", self.smax)
        form.addRow("    min. corner Jacobian (shape)", self.jc)
        self.on.toggled.connect(self._enable)
        self._enable()

    def _enable(self, *_):
        """Show the criteria only when erosion is enabled."""
        show_rows(self.form, (self.dtr, self.jmin, self.jmax, self.smax, self.jc), self.on.isChecked())
        try:
            shrink(self.on.window())
        except (AttributeError, RuntimeError):
            pass

    def value(self) -> dict | None:
        """Setting (checked) or None if inactive."""
        from ..model import erosion_record
        if not self.on.isChecked():
            return None
        ero = {"dt_ratio": self.dtr.value(), "jmin": self.jmin.value(), "jmax": self.jmax.value(),
               "smax": self.smax.value()}
        if self.jc.value():
            ero["jcorner"] = self.jc.value()
        erosion_record(ero)
        if not any(ero.values()):
            raise ValueError("geometric erosion: no active criterion (all values are zero)")
        return ero

    def apply(self, part: dict) -> None:
        """Store the erosion setting in the part dict (removed if inactive)."""
        ero = self.value()
        if ero:
            part["erosion"] = ero
        else:
            part.pop("erosion", None)


POINT_DELETION_TIP = (
    "Fully integrated hexahedra (C3D8) whose material can fail (failure model or VUMAT deletion flag):\n"
    "• first point: the element is deleted as soon as the material of one of its 8 points has failed\n"
    "  (same rule as the C3D8R, whose single point decides);\n"
    "• all points: a failed point no longer carries stress and its state is frozen; the element is deleted\n"
    "  when its 8 points have failed. This is the usual rule of other explicit codes for user materials; a partly\n"
    "  failed element has zero-stiffness points and no hourglass control: watch the energy balance;\n"
    "• node splitting (also fully integrated quadrilaterals CPE4 / CPS4 / CAX4): no deletion; the node nearest to\n"
    "  a failed point is duplicated and the elements on the side of the plane normal to the max principal stress\n"
    "  of that point take the copy. A free crack surface opens along the element faces (contact between the\n"
    "  lips chosen below); each point splits its node once, the other points can open other faces later.")


PARTIAL_HG_TIP = (
    "With deletion \"all points\": viscous hourglass control (Flanagan-Belytschko, as for the C3D8R) of the\n"
    "elements of which some points have failed. Their failed points carry no stress, so the 2x2x2 integration\n"
    "no longer restrains the hourglass modes (spurious oscillations, energy drift). The coefficient is the\n"
    "viscous hourglass coefficient of the part (default 0.1) times the failed fraction of the points; the work\n"
    "is counted in the hourglass energy. Leave unchecked for a strict comparison with another code.")


HEX_INTEGRATION_TIP = (
    "Integration of the hexahedra of the part (tetrahedra C3D4 are not affected):\n"
    "• reduced (C3D8R): 1 point, cheapest; zero-energy (hourglass) modes controlled by the hourglass\n"
    "  setting below;\n"
    "• full (C3D8): 2×2×2 integration points, each with its own material state; the volumetric part is\n"
    "  integrated with the element mean (selective B-bar), so no volumetric locking in plasticity or with\n"
    "  nearly incompressible materials, and no hourglass mode (no hourglass control, zero hourglass\n"
    "  energy). Several times the cost of the C3D8R per element (8 material updates instead of 1).\n"
    "  Like any fully integrated linear element it is too stiff in bending (shear locking): use at least\n"
    "  4 elements through the thickness of bent parts. Outputs (stresses, SDVs…) are the volume averages\n"
    "  of the 8 points; a point failure erodes the element.")


def hg_dict(typ, qv, qs, tangent=False, tmin=0.05) -> dict:
    """Hourglass setting of a part; tangent stiffness only for the stiffness-based controls."""
    d = {"type": typ, "qv": qv, "qs": qs}
    if tangent and typ in ("stiffness", "combined", "enhanced"):
        if not 0 < tmin <= 1:
            raise ValueError("hourglass: minimum ratio G_t / G expected in ]0, 1]")
        d["tangent"] = True
        d["tangent_min"] = tmin
    return d


class ElementControlsDialog(QtWidgets.QDialog):
    """Element controls (hexahedra integration, hourglass, distortion, geometric erosion) applied to several parts."""

    def __init__(self, parts, parent=None):
        """Dialog for the parts (initial values: those of the first part)."""
        from ..model import HOURGLASS_TYPES, HEX_INTEGRATIONS
        super().__init__(parent)
        self.setWindowTitle("Element controls")
        self.setMinimumWidth(460)
        p0 = parts[0]
        f = QtWidgets.QFormLayout(self)
        names = ", ".join(p["name"] for p in parts[:6]) + (" …" if len(parts) > 6 else "")
        lab = QtWidgets.QLabel(f"{len(parts)} part(s): {names}<br>Only the groups ticked 'change' are "
                               "applied; the values shown are those of the first part.")
        lab.setWordWrap(True)
        f.addRow(lab)
        self.set_int = QtWidgets.QCheckBox("change hexahedra integration")
        self.hex_int = QtWidgets.QComboBox()
        for k, lb in HEX_INTEGRATIONS.items():
            self.hex_int.addItem(lb, k)
        self.hex_int.setCurrentIndex(max(self.hex_int.findData(p0.get("integration", "reduced")), 0))
        self.hex_int.setToolTip(HEX_INTEGRATION_TIP)
        from ..model import POINT_DELETION
        self.pt_del = QtWidgets.QComboBox()
        for k, lb in POINT_DELETION.items():
            self.pt_del.addItem(lb, k)
        self.pt_del.setCurrentIndex(max(self.pt_del.findData(p0.get("point_deletion", "first")), 0))
        self.pt_del.setToolTip(POINT_DELETION_TIP)
        self.pt_hg = QtWidgets.QCheckBox("hourglass control of partly failed elements")
        self.pt_hg.setChecked(bool(p0.get("partial_hourglass")))
        self.pt_hg.setToolTip(PARTIAL_HG_TIP)
        f.addRow(self.set_int)
        f.addRow("Hexahedra integration", self.hex_int)
        f.addRow("    deletion (C3D8)", self.pt_del)
        f.addRow("", self.pt_hg)
        hg = p0.get("hourglass") or {}
        self.set_hg = QtWidgets.QCheckBox("change hourglass")
        self.hg_type = QtWidgets.QComboBox()
        self.hg_type.addItem("Job setting", "")
        for k, (_, lb) in HOURGLASS_TYPES.items():
            self.hg_type.addItem(lb, k)
        self.hg_type.setCurrentIndex(max(self.hg_type.findData(hg.get("type", "")), 0))
        self.hg_qv = FloatEdit(hg.get("qv", 0.1), "viscous coefficient")
        self.hg_qs = FloatEdit(hg.get("qs", 0.05), "stiffness coefficient")
        self.hg_tan = QtWidgets.QCheckBox("Scale with the tangent stiffness (G_t / G)")
        self.hg_tan.setChecked(bool(hg.get("tangent", False)))
        self.hg_tan.setToolTip("Multiplies the hourglass stiffness (stiffness, combined, enhanced) by G_t / G: the tangent shear\n"
                              "modulus estimated each step from the deviatoric stress and strain increments,\n"
                              "divided by the elastic one (smoothed, bounded below by the minimum ratio).\n"
                              "Plastic flow or damage: the hourglass resistance follows the real stiffness\n"
                              "of the material instead of over-stiffening it (projectiles, crushed ceramics).")
        self.hg_tmin = FloatEdit(hg.get("tangent_min", 0.05), "minimum ratio")
        f.addRow(self.set_hg)
        f.addRow("Hourglass (C3D8R)", self.hg_type)
        f.addRow("    viscous coefficient qv", self.hg_qv)
        f.addRow("    stiffness coefficient qs", self.hg_qs)
        f.addRow(self.hg_tan)
        f.addRow("    minimum ratio G_t / G", self.hg_tmin)
        self.set_dc = QtWidgets.QCheckBox("change distortion control")
        dc = float(p0.get("distortion", 0.0) or 0.0)
        self.dc_on = QtWidgets.QCheckBox("Distortion control")
        self.dc_on.setChecked(dc > 0)
        self.dc_ratio = FloatEdit(dc if dc > 0 else 0.1, "limit ratio")
        f.addRow(self.set_dc)
        f.addRow(self.dc_on)
        f.addRow("    limit ratio r", self.dc_ratio)
        self.set_ero = QtWidgets.QCheckBox("change geometric erosion")
        f.addRow(self.set_ero)
        self.ero = ErosionRows(f, p0.get("erosion") or None)      # state of the first part
        self._f = f
        for w in (self.set_int, self.set_hg, self.set_dc, self.set_ero, self.dc_on, self.hg_tan, self.ero.on):
            w.toggled.connect(lambda *_: self._vis())
        self.hg_type.currentIndexChanged.connect(lambda *_: self._vis())
        self.hex_int.currentIndexChanged.connect(lambda *_: self._vis())
        self.pt_del.currentIndexChanged.connect(lambda *_: self._vis())
        self._vis()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _vis(self):
        """Rows shown according to the "change" boxes and the checked options."""
        f, hg = self._f, self.set_hg.isChecked()
        t = self.hg_type.currentData()
        show_rows(f, [self.hex_int], self.set_int.isChecked())
        show_rows(f, [self.pt_del], self.set_int.isChecked() and self.hex_int.currentData() == "full")
        show_rows(f, [self.pt_hg], self.set_int.isChecked() and self.hex_int.currentData() == "full"
                  and self.pt_del.currentData() == "all")
        show_rows(f, [self.hg_type], hg)
        show_rows(f, [self.hg_qv], hg and t in ("viscous", "combined"))
        show_rows(f, [self.hg_qs], hg and t in ("stiffness", "combined"))
        show_rows(f, [self.hg_tan], hg and t in ("stiffness", "combined", "enhanced"))
        show_rows(f, [self.hg_tmin], hg and t in ("stiffness", "combined", "enhanced") and self.hg_tan.isChecked())
        dc = self.set_dc.isChecked()
        show_rows(f, [self.dc_on], dc)
        show_rows(f, [self.dc_ratio], dc and self.dc_on.isChecked())
        ero = self.set_ero.isChecked()
        show_rows(f, [self.ero.on], ero)
        show_rows(f, (self.ero.dtr, self.ero.jmin, self.ero.jmax, self.ero.smax, self.ero.jc),
                  ero and self.ero.on.isChecked())
        shrink(self)

    def _accept(self):
        """Validate (error message on invalid input)."""
        try:
            self.result_settings()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Element controls", str(exc))
            return
        self.accept()

    def result_settings(self) -> dict:
        """{key: value or None (remove)} of the groups to modify."""
        out = {}
        if self.set_int.isChecked():
            full = self.hex_int.currentData() == "full"
            out["integration"] = "full" if full else None
            pd = self.pt_del.currentData()
            out["point_deletion"] = pd if full and pd in ("all", "split") else None
            out["partial_hourglass"] = (True if out["point_deletion"] == "all" and self.pt_hg.isChecked()
                                        else None)
        if self.set_hg.isChecked():
            if self.hg_type.currentData():
                qv, qs = self.hg_qv.value(), self.hg_qs.value()
                if qv < 0 or qs < 0:
                    raise ValueError("negative hourglass coefficients")
                out["hourglass"] = hg_dict(self.hg_type.currentData(), qv, qs, self.hg_tan.isChecked(),
                                           self.hg_tmin.value())
            else:
                out["hourglass"] = None
        if self.set_dc.isChecked():
            if self.dc_on.isChecked():
                r = self.dc_ratio.value()
                if not 0 < r < 1:
                    raise ValueError("distortion control: ratio expected in ]0, 1[")
                out["distortion"] = r
            else:
                out["distortion"] = None
        if self.set_ero.isChecked():
            out["erosion"] = self.ero.value()
        return out


def apply_element_controls(parts, settings: dict) -> None:
    """Apply the settings of ElementControlsDialog to the parts (None removes the key)."""
    for p in parts:
        for k, v in settings.items():
            if v is None:
                p.pop(k, None)
            else:
                p[k] = copy.deepcopy(v)


# meshing keys of a source (generator / sketch): removed before being rewritten by the Mesh tab
_SRC_MESH_KEYS = ("element", "hybrid_threshold", "mesh_type", "perturbation", "seed", "mesh_size", "sizing",
                  "element_size", "radial_factor", "radial_bias", "radial_outline", "radial_axis", "radial_rounding",
                  "n_u", "n_v", "h_u", "h_v", "h_w", "h_x", "h_y", "h_z", "h_r", "edge_seeds", "path_seed",
                  "path_cuts", "path_seeds", "mesh_auto", "rs_seeds", "edge_bias", "path_bias", "smoothing",
                  "smooth_iters", "refine", "fibre_angle", "voxel_trim", "rs_partition", "rs_mode", "partition_smoothing", "transition_rows")


def _is_div(v) -> bool:
    """Generator parameter as an integer = number of divisions (mesh); float = dimension (geometry)."""
    return isinstance(v, int) and not isinstance(v, bool)


class RefineDialog(QtWidgets.QDialog):
    """Local refinement zones of the profile mesh (sketch coordinates u, v, in m): rectangle, circle, band around
    a line of the sketch; level n = n splittings into 3 x 3 (conforming transitions).
    """

    KINDS = [("box", "rectangle (u1, v1) – (u2, v2)"), ("circle", "circle centre (u, v), radius r"),
             ("line", "band around a line of the sketch (distance d)")]

    def __init__(self, zones, entities, parent=None):
        """Dialog editing a copy of zones; entities: sketch entities (for the bands)."""
        super().__init__(parent)
        self.setWindowTitle("Local refinement zones")
        self.setMinimumWidth(620)
        self.entities = list(entities or [])
        self.zones = copy.deepcopy(list(zones or []))
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "<small>Elements of the profile whose centre lies in a zone are split 3 × 3 (level 2: 9 × 9…); the "
            "neighbouring row becomes a conforming transition (all quadrilaterals, hence hexahedra after the "
            "sweep). Coordinates in the sketch plane (m).</small>"))
        self.list = QtWidgets.QListWidget()
        v.addWidget(self.list)
        f = QtWidgets.QFormLayout(); v.addLayout(f)
        self.kind = QtWidgets.QComboBox()
        for k, lab in self.KINDS:
            self.kind.addItem(lab, k)
        f.addRow("Zone", self.kind)
        self.a = [FloatEdit(0.0, "coordinate") for _ in range(4)]
        row = QtWidgets.QHBoxLayout()
        for w in self.a:
            row.addWidget(w)
        f.addRow("  values (u1 v1 u2 v2 | u v r | d)", row)
        self.ent = QtWidgets.QComboBox()
        for i, e in enumerate(self.entities):
            if not e.get("construction"):
                self.ent.addItem(f"{e['type']} {i + 1}", i)
        f.addRow("  line of the sketch", self.ent)
        self.level = QtWidgets.QSpinBox(); self.level.setRange(1, 4); self.level.setValue(1)
        f.addRow("  level", self.level)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Add zone"); b.clicked.connect(lambda *_: self._add()); row.addWidget(b)
        b = QtWidgets.QPushButton("Remove selected"); b.clicked.connect(lambda *_: self._remove()); row.addWidget(b)
        v.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._fill()

    @staticmethod
    def text(z):
        """Description of a zone."""
        t = z.get("type", "box")
        if t == "box":
            d = f"rectangle ({z['p1'][0]:.4g}, {z['p1'][1]:.4g}) – ({z['p2'][0]:.4g}, {z['p2'][1]:.4g})"
        elif t == "circle":
            d = f"circle ({z['c'][0]:.4g}, {z['c'][1]:.4g}) r {float(z['r']):.4g}"
        else:
            d = f"within {float(z['dist']):.4g} of line {int(z['ent']) + 1}"
        return f"{d}, level {int(z.get('level', 1))}"

    def _fill(self):
        """Refill the list of zones."""
        self.list.clear()
        for z in self.zones:
            self.list.addItem(self.text(z))

    def zone(self):
        """Zone dict from the widgets."""
        k = self.kind.currentData()
        a = [w.value() for w in self.a]
        lv = int(self.level.value())
        if k == "box":
            if a[0] == a[2] or a[1] == a[3]:
                raise ValueError("empty rectangle")
            return {"type": "box", "p1": [a[0], a[1]], "p2": [a[2], a[3]], "level": lv}
        if k == "circle":
            if a[2] <= 0:
                raise ValueError("radius must be > 0")
            return {"type": "circle", "c": [a[0], a[1]], "r": a[2], "level": lv}
        if self.ent.count() == 0:
            raise ValueError("no line in the sketch")
        if a[0] <= 0:
            raise ValueError("distance must be > 0 (first value)")
        return {"type": "line", "ent": int(self.ent.currentData()), "dist": a[0], "level": lv}

    def _add(self):
        """Add the zone of the widgets."""
        try:
            self.zones.append(self.zone())
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Refinement zone", str(exc))
            return
        self._fill()

    def _remove(self):
        """Remove the selected zone."""
        i = self.list.currentRow()
        if 0 <= i < len(self.zones):
            del self.zones[i]
            self._fill()


class SeedDialog(QtWidgets.QDialog):
    """Seed of a line: number of elements and single or double progression (bias)."""

    def __init__(self, edge, n, bias=None, parent=None):
        """Dialog for the line edge with n elements and an optional bias."""
        super().__init__(parent)
        self.setWindowTitle("Line seed")
        f = QtWidgets.QFormLayout(self)
        f.addRow(QtWidgets.QLabel(f"{edge['label']} (length {edge['length']:.4g} m)"))
        self.n = QtWidgets.QSpinBox(); self.n.setRange(1, 100000); self.n.setValue(int(n))
        f.addRow("Number of elements", self.n)
        self.mode = QtWidgets.QComboBox()
        for k, lab in (("none", "uniform"), ("single", "single bias (graded from one end to the other)"),
                       ("double", "double bias (symmetric: centre / ends)")):
            self.mode.addItem(lab, k)
        b = bias or {}
        self.mode.setCurrentIndex(max(self.mode.findData(b.get("mode", "none") if b else "none"), 0))
        f.addRow("Bias", self.mode)
        self.ratio = FloatEdit(float(b.get("ratio", 4.0)), "bias ratio")
        self.ratio.setToolTip("Single: size of the last element / size of the first (> 1: elements grow along the\n"
                              "line, < 1: they shrink). Double: size at the centre / size at the ends (> 1: fine at the\n"
                              "ends, < 1: fine at the centre).")
        f.addRow("Bias ratio (last / first, centre / ends)", self.ratio)
        self.flip = QtWidgets.QCheckBox("Reverse the direction (single bias)")
        self.flip.setChecked(bool(b.get("flip")))
        f.addRow(self.flip)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self, *_):
        """Validate the ratio and close."""
        try:
            r = self.ratio.value()
            if self.mode.currentData() != "none" and r <= 0:
                raise ValueError("bias ratio must be > 0")
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Line seed", str(exc))
            return
        self.accept()

    def result(self):
        """(number of elements, bias dict or None)."""
        n = int(self.n.value())
        m = self.mode.currentData()
        if m == "none":
            return n, None
        b = {"mode": m, "ratio": float(self.ratio.value())}
        if self.flip.isChecked() and m == "single":
            b["flip"] = True
        return n, b


class PartDialog(QtWidgets.QDialog):
    """Part (Parts tab, "part" section): name, material, rigid body, geometry (generator and dimensions, sketch,
    files and scale). Mesh (Mesh tab, "mesh" section, see MeshDialog): elements, type and divisions of the mesh,
    CAD size, merging tolerance, formulation (finite elements / SPH), hourglass, distortion control, geometric
    erosion, phase-field damage.
    """

    def __init__(self, part: dict, materials, parent=None, section: str = "part"):
        """Dialog of the part dict (edited in place on validation); section: "part" or "mesh"."""
        super().__init__(parent)
        self.section = section
        self.setWindowTitle("Part" if section == "part" else f"Mesh — {part.get('name', '')}")
        self.setMinimumWidth(480)
        self.part = copy.deepcopy(part)
        f = QtWidgets.QFormLayout(self)
        self._form = f
        self._materials = list(materials)
        srcs = part.get("sources", [])
        self.gen = None
        self.gen_key = None
        self.sketch_src = None
        self.sk_mesh = False
        self.composite_src = None
        self.mesh_size = None
        self.cad_elem = None
        self.scale = None
        self.rigid = None
        kind = ("composite" if len(srcs) == 1 and srcs[0].get("source") == "composite" else
                "sketch" if len(srcs) == 1 and srcs[0].get("source") == "sketch" else
                "generator" if len(srcs) == 1 and srcs[0].get("source") == "generator" else "files")
        self.kind = kind
        if section == "part":
            self._build_part(f, part, materials, srcs, kind)
        else:
            self._build_mesh(f, part, srcs, kind)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    # ------------------------------------------------------------------ "part" section (Parts tab)
    def _build_part(self, f, part, materials, srcs, kind):
        """Build the rows of the "part" section."""
        self.name = QtWidgets.QLineEdit(part.get("name", ""))
        f.addRow("Name", self.name)
        self.material = QtWidgets.QComboBox()
        self.material.addItem("(none)", "")
        for m in materials:
            self.material.addItem(m, m)
        i = self.material.findData(part.get("material", ""))
        self.material.setCurrentIndex(max(i, 0))
        f.addRow("Material", self.material)
        self.rigid = QtWidgets.QCheckBox("Rigid body (moves as a solid, no deformation)")
        self.rigid.setChecked(bool(part.get("rigid")))
        self.rigid.setToolTip(
            "The part moves as a rigid body: translation of its centre of mass and rotation, from the forces,\n"
            "contacts and initial velocities applied to its nodes (momentum and angular momentum conserved).\n"
            "No stress and no deformation: a load is transmitted through it instantly (infinite wave speed).\n"
            "The material must be purely elastic (isotropic, transversely isotropic or orthotropic): it only\n"
            "sets the time step and the contact stiffness. A boundary condition on any of its nodes imposes\n"
            "that degree of freedom on the whole body and locks its rotation (e.g. a fixed rigid wall).")
        f.addRow(self.rigid)
        f.addRow(QtWidgets.QLabel("Part position: Assembly tab.  Mesh, formulation (SPH), hourglass, erosion,\n"
                                  "phase-field: Mesh tab."))
        if kind == "composite":
            from ..composite import describe as cdesc
            lab = QtWidgets.QLabel(cdesc(srcs[0]) + " — base ply: " + ", ".join(
                s_.get("source", "") for s_ in srcs[0]["base"]["sources"]))
            lab.setWordWrap(True)
            f.addRow("Geometry", lab)
            self.composite_src = copy.deepcopy(srcs[0])
        elif kind == "sketch":
            from ..sketch import describe
            self.sketch_src = copy.deepcopy(srcs[0])
            self.sketch_info = QtWidgets.QLabel(describe(self.sketch_src) + self._mesh_text())
            self.sketch_info.setWordWrap(True)
            f.addRow("Geometry", self.sketch_info)
            b = QtWidgets.QPushButton("Edit geometry (sketch)…")
            b.clicked.connect(lambda *_: self._edit_sketch())
            f.addRow(b)
        elif kind == "generator":
            src = srcs[0]
            self.gen_src = copy.deepcopy(src)
            self.gen = QtWidgets.QComboBox()
            gens = generators_for(model_dim())
            if src["generator"] not in gens:             # generator of another model type: kept (error at meshing)
                gens = {**gens, src["generator"]: MESH_GENERATORS.get(src["generator"], {"label": src["generator"]})}
            for k, v in gens.items():
                self.gen.addItem(v["label"], k)
            self.gen.setCurrentIndex(max(self.gen.findData(src["generator"]), 0))
            f.addRow("Geometry", self.gen)
            self.gen_host = QtWidgets.QWidget()
            self.gen_form = QtWidgets.QFormLayout(self.gen_host)
            self.gen_form.setContentsMargins(0, 0, 0, 0)
            f.addRow(self.gen_host)
            self.gen_fields = {}
            self._fill_gen(src["params"])
            self.gen.currentIndexChanged.connect(lambda *_: self._fill_gen(None))
        else:
            lst = QtWidgets.QPlainTextEdit()
            lst.setReadOnly(True)
            lst.setMaximumHeight(90)
            lines = []
            for s in srcs:
                if s.get("source") == "generator":
                    lines.append(f"generator {s['generator']}")
                elif s.get("source") == "sketch":
                    from ..sketch import describe
                    lines.append(describe(s))
                else:
                    inst = f"  [instance {s['instance']}]" if s.get("instance") else ""
                    lines.append(f"{s['path']}{inst}  (scale {s.get('scale', 1.0):g})")
            lst.setPlainText("\n".join(lines))
            f.addRow("Sources", lst)
            self.scale = FloatEdit(srcs[0].get("scale", 1.0) if srcs else 1.0, "scale")
            f.addRow("Scale factor of the files", self.scale)
        self.plane = self.thick = None
        if model_dim() == "2D":                       # planar 2D: formulation and thickness of the part
            self.plane = QtWidgets.QComboBox()
            for k, lab in PLANE_FORMULATIONS.items():
                self.plane.addItem(lab, k)
            self.plane.setCurrentIndex(max(self.plane.findData(part.get("plane", "strain")), 0))
            self.plane.setToolTip("Plane strain (CPE elements): out-of-plane strain zero (thick parts, long\n"
                                  "structures).\nPlane stress (CPS elements): out-of-plane stress zero (thin plates loaded in\n"
                                  "their plane); the thickness follows the out-of-plane strain.")
            f.addRow("2D formulation", self.plane)
            self.thick = FloatEdit(float(part.get("thickness", 1.0) or 1.0), "thickness")
            self.thick.setToolTip("Out-of-plane thickness of the part (m): masses, forces, energies and reactions\n"
                                  "are those of a slice of this thickness.")
            f.addRow("Thickness (m)", self.thick)
        elif model_dim() == "AXI":
            f.addRow(QtWidgets.QLabel("Axisymmetric model: x = radius (≥ 0), y = axis of revolution; results for\n"
                                      "the full 360° body (CAX elements)."))

    # ------------------------------------------------------------------ "mesh" section (Mesh tab)
    def _build_mesh(self, f, part, srcs, kind):
        """Build the rows of the "mesh" section."""
        head = QtWidgets.QLabel(f"<b>{html_escape(part.get('name', ''))}</b>"
                                + (" — rigid body: deformation settings not used" if part.get("rigid") else ""))
        f.addRow(head)
        f.addRow(QtWidgets.QLabel("<b>Mesh</b>"))
        self._in_laminate = False
        if kind == "composite":
            self.composite_src = copy.deepcopy(srcs[0])
            base = (self.composite_src.get("base") or {}).get("sources", [])
            bk = base[0].get("source") if len(base) == 1 else None
            nply = len(self.composite_src.get("angles", []))
            if bk in ("sketch", "generator"):            # mesh of the base ply editable
                lab = QtWidgets.QLabel(f"Laminate ({nply} plies): mesh of the elementary ply — applied to "
                                       "every ply of this laminate (conforming plies).")
                srcs, kind = base, bk
                self._in_laminate = True
            else:
                lab = QtWidgets.QLabel("Laminate: mesh of the base ply, replicated in plies (base ply from "
                                       "files: mesh not editable here).")
            lab.setWordWrap(True)
            f.addRow(lab)
        if kind == "composite":
            pass
        elif kind == "sketch":
            self.sketch_src = copy.deepcopy(srcs[0])
            self._build_sketch_mesh(f, self.sketch_src)
        elif kind == "generator":
            src = srcs[0]
            self.gen_src = copy.deepcopy(src)
            self.gen_key = src["generator"]
            f.addRow("Geometry", QtWidgets.QLabel(MESH_GENERATORS.get(self.gen_key, {}).get("label", self.gen_key)
                                                  + " (dimensions: Parts tab)"))
            self.elem = QtWidgets.QComboBox()
            if model_dim() != "3D":
                fill_2d_elements(self.elem, src.get("element", ""))
            else:
                self.elem.addItem("C3D8R (hexahedra)", "C3D8R")
                self.elem.addItem("C3D4 (tetrahedra, 24 per hexahedron)", "C3D4")
                self.elem.addItem("C3D8R + C3D4 hybrid (auto: C3D4 instead of poor-quality hexahedra)", "hybrid")
                self.elem.setCurrentIndex(max(self.elem.findData(src.get("element", "C3D8R")), 0))
            f.addRow("Elements", self.elem)
            self.hyb_q = FloatEdit(float(src.get("hybrid_threshold", 0.2)), "quality threshold")
            f.addRow("  hexahedron quality threshold (hybrid, 0 – 1)", self.hyb_q)
            self.mtype = QtWidgets.QComboBox()
            from ..case import MESH_TYPES
            for k, lab in MESH_TYPES.items():
                if model_dim() != "3D" and k not in ("structured", "perturbed", "free"):
                    continue                          # 2D rectangle: mapped, perturbed or free (triangles / quads)
                self.mtype.addItem(lab, k)
            self.mtype.setCurrentIndex(max(self.mtype.findData(src.get("mesh_type", "structured")), 0))
            f.addRow("Mesh", self.mtype)
            self.pert = FloatEdit(src.get("perturbation", 0.3), "perturbation amplitude")
            self.seed = QtWidgets.QSpinBox(); self.seed.setRange(0, 10 ** 6); self.seed.setValue(int(src.get("seed", 0)))
            self.free_h = FloatEdit(src.get("mesh_size", 0.0), "free mesh size")
            f.addRow("  amplitude (fraction of the edge, ≤ 0.45)", self.pert)
            f.addRow("  random seed", self.seed)
            f.addRow("  free / random mesh size (m, 0 = from the divisions)", self.free_h)
            self.free_h.setToolTip("Target element edge length of the free (Gmsh) or random mesh.\n"
                                   "Random mesh: points spread at random, Delaunay tetrahedra (smoothed), each\n"
                                   "split into 4 hexahedra whose axes follow the tetrahedron edges (random\n"
                                   "orientation). Edge lengths about 0.75 – 1.3 × the target; about 4 – 5 times\n"
                                   "more elements than a structured mesh of the same size.")
            self.rfac = FloatEdit(float(src.get("radial_factor", 0.5)), "radial scale factor")
            self.rbias = FloatEdit(float(src.get("radial_bias", 1.0)), "radial layer ratio")
            self.rout = QtWidgets.QComboBox()
            self.rout.addItem("element size on the inner shape (edge of the face coarser)", "inner")
            self.rout.addItem("element size on the edge of the face (inner shape finer)", "outer")
            self.rout.setCurrentIndex(max(self.rout.findData(src.get("radial_outline", "inner")), 0))
            self.rround = FloatEdit(float(src.get("radial_rounding", 0.0)), "rounding of the inner shape")
            self.raxis = QtWidgets.QComboBox()
            for k in "zxy":
                self.raxis.addItem(f"face normal to {k} (extruded along {k})", k)
            self.raxis.setCurrentIndex(max(self.raxis.findData(src.get("radial_axis", "z")), 0))
            for w in (self.rfac, self.rbias, self.rout, self.raxis, self.rround):
                w.setToolTip("Radial mesh: the face is copied at its centre, scaled by the factor (0 – 1); this inner\n"
                             "shape is meshed normally and the ring outside it with lines normal to its outline,\n"
                             "up to the edge of the face; the face mesh is then extruded through the thickness.")
            f.addRow("  radial: face", self.raxis)
            f.addRow("  radial: scale factor of the inner shape (0 – 1)", self.rfac)
            f.addRow("  radial: rounding of the inner shape (0 = as drawn, 1 = circle)", self.rround)
            f.addRow("  radial: outer / inner layer size ratio", self.rbias)
            f.addRow("  radial: divisions around", self.rout)
            self.mtype.currentIndexChanged.connect(lambda *_: self._mtype_changed())
            self._mtype_changed()
            self.sizing = QtWidgets.QComboBox()
            self.sizing.addItem("by number of elements (in each direction)", "count")
            self.sizing.addItem("by element size", "size")
            self.sizing.addItem("by element size in each direction", "size3")
            self.sizing.setCurrentIndex(max(self.sizing.findData(src.get("sizing", "count")), 0))
            f.addRow("Divisions", self.sizing)
            self.esize = FloatEdit(src.get("element_size", 1e-3), "element size")
            f.addRow("  target element size (m)", self.esize)
            h0 = float(src.get("element_size", 1e-3))
            if self.gen_key == "rectangle":
                self.hdir = {k: FloatEdit(float(src.get(k, h0)), lab) for k, lab in
                             (("h_x", "size along X"), ("h_y", "size along Y"))}
                labs = {"h_x": "  element size along X (m)", "h_y": "  element size along Y (m)"}
            elif self.gen_key == "box":
                self.hdir = {k: FloatEdit(float(src.get(k, h0)), lab) for k, lab in
                             (("h_x", "size along X"), ("h_y", "size along Y"), ("h_z", "size along Z"))}
                labs = {"h_x": "  element size along X (m)", "h_y": "  element size along Y (m)", "h_z": "  element size along Z (m)"}
            else:
                self.hdir = {k: FloatEdit(float(src.get(k, h0)), lab) for k, lab in
                             (("h_r", "size in the section"), ("h_z", "size along the axis"))}
                labs = {"h_r": "  element size in the section (m)", "h_z": "  element size along the axis Z (m)"}
            for k, e in self.hdir.items():
                f.addRow(labs[k], e)
                e.textChanged.connect(lambda *_: self._sizing_changed())
            self.size_info = QtWidgets.QLabel("")
            f.addRow("", self.size_info)
            self.gen_host = QtWidgets.QWidget()
            self.gen_form = QtWidgets.QFormLayout(self.gen_host)
            self.gen_form.setContentsMargins(0, 0, 0, 0)
            f.addRow(self.gen_host)
            self.gen_fields = {}
            self._fill_gen(src["params"])
            self.sizing.currentIndexChanged.connect(lambda *_: self._sizing_changed())
            self.esize.textChanged.connect(lambda *_: self._sizing_changed())
            self._seeds, self._path_seed = {}, None
            self._seed_rows(f, "Line seeds")
            self._seed_text()
            self._sizing_changed()
        else:
            cad = [s_ for s_ in srcs if s_.get("source") == "cad"]
            if cad:
                self.mesh_size = FloatEdit(cad[0]["mesh_size"], "mesh size")
                f.addRow("CAD mesh size (m)", self.mesh_size)
                self.cad_elem = QtWidgets.QComboBox()
                self.cad_elem.addItem("C3D4 (free tetrahedra)", "C3D4")
                self.cad_elem.addItem("C3D8R (free hexahedra: 4 per tetrahedron)", "C3D8R")
                self.cad_elem.addItem("C3D8R + C3D4 hybrid (auto)", "hybrid")
                self.cad_elem.setCurrentIndex(max(self.cad_elem.findData(cad[0].get("element", "C3D4")), 0))
                f.addRow("CAD elements", self.cad_elem)
                self.cad_method = QtWidgets.QComboBox()
                self.cad_method.addItem("Free (Gmsh: tetrahedra, or 4 hexahedra per tetrahedron)", "free")
                self.cad_method.addItem("Swept hexahedra, mapped profile (extruded / revolved volumes)", "sweep:structured")
                self.cad_method.addItem("Swept hexahedra, free profile (extruded / revolved volumes)", "sweep:free")
                self.cad_method.addItem("Cartesian grid (voxels: hexahedra along X, Y, Z, boundary trimmed)", "voxel")
                cur = "voxel" if cad[0].get("cad_mesh") == "voxel" else \
                    "free" if cad[0].get("cad_mesh") != "sweep" else f"sweep:{cad[0].get('profile_mesh', 'structured')}"
                self.cad_method.setCurrentIndex(max(self.cad_method.findData(cur), 0))
                self.cad_method.setToolTip(
                    "Swept mesh: the volume is recognised as an extrusion (two opposite\n"
                    "planar faces, side faces parallel to the direction: cylinders, tubes, plates with holes, bars)\n"
                    "or a solid of revolution (coaxial circular edges, Pappus check: projectiles, rings, sectors).\n"
                    "Its section is meshed like a sketch (mapped: O-rings around circular holes, central grid +\n"
                    "outer ring for curved outlines; or free quadrangles) and swept in layers of the mesh size.\n"
                    "Solid of revolution touching the axis: hybrid (tetrahedra on the axis). Other volumes:\n"
                    "free mesh. One volume per part (import without merging).")
                f.addRow("CAD mesh", self.cad_method)
                self.cad_method.currentIndexChanged.connect(lambda *_: self._cad_method_changed())
                self._cad_method_changed()
            else:
                self._remesh_rows(f, srcs)
        if kind in ("sketch", "generator") or getattr(self, "rm_method", None) is not None:
            b = QtWidgets.QPushButton("Mesh preview")
            b.setToolTip("Builds the mesh of the part with the settings above: numbers of nodes and elements, warnings")
            b.clicked.connect(lambda *_: self._preview())
            f.addRow(b)
            self.preview_info = QtWidgets.QLabel("")
            self.preview_info.setWordWrap(True)
            f.addRow(self.preview_info)
        self.tol = FloatEdit(part.get("merge_tol", 1e-9), "merge tolerance")
        f.addRow("Node merge tolerance (m)", self.tol)
        f.addRow(QtWidgets.QLabel("Merging applies when the part gathers several meshes."))
        f.addRow(QtWidgets.QLabel("<b>Element formulation and controls</b>"))
        # formulation: finite elements or SPH particles (converted from the mesh of the part)
        from ..sph import SPH_DEFAULTS
        sph = {**SPH_DEFAULTS, **(part.get("sph") or {})}
        self.form_type = QtWidgets.QComboBox()
        self.form_type.addItem("Finite elements (mesh)", "fem")
        if model_dim() == "3D":                        # SPH: 3D models only
            self.form_type.addItem("SPH particles (converted from the mesh)", "sph")
        self.form_type.setCurrentIndex(1 if part.get("formulation") == "sph" and model_dim() == "3D" else 0)
        self.form_type.setToolTip(
            "SPH: each element of the part's mesh is replaced by particles (mass, volume, smoothing length);\n"
            "the material law (built-in or VUMAT) is evaluated at the particles. A failed particle loses its\n"
            "stresses but keeps its mass and velocity, and still takes part in the contacts: fragments do\n"
            "not disappear. Interactions with other parts: contact only (particles on the slave side of finite\n"
            "element surfaces; particle-particle contact with the other SPH parts and eroded-element particles).\n"
            "No Tie / cohesive interface; boundary conditions by part, box or mouse selection (the particles\n"
            "are at the element centres, not on the faces).")
        f.addRow("Formulation", self.form_type)
        self.sph_k = QtWidgets.QSpinBox(); self.sph_k.setRange(1, 4); self.sph_k.setValue(int(sph["per_edge"]))
        self.sph_h = FloatEdit(sph["hfac"], "smoothing length factor")
        self.sph_a = FloatEdit(sph["alpha"], "artificial viscosity alpha")
        self.sph_b = FloatEdit(sph["beta"], "artificial viscosity beta")
        self.sph_k.setToolTip("k × k × k particles per hexahedron (1 per tetrahedron, 5 if k > 1)")
        self.sph_h.setToolTip("h = factor × particle spacing (1.2 – 1.5); support radius 2h")
        _av = ("Monaghan artificial viscosity of the SPH particles only (particle – particle interaction\n"
               "Π_ij = (−α c̄ μ_ij + β μ_ij²) / ρ̄, active when two particles approach). It does NOT act on the\n"
               "finite elements, which use the bulk viscosity of the Job tab (linear / quadratic) instead.\n"
               "With the finite element formulation, it applies to the particles created from eroded elements.")
        self.sph_a.setToolTip(_av + "\nα: linear term (shock smoothing, 0.5 – 1)")
        self.sph_b.setToolTip(_av + "\nβ: quadratic term (prevents interpenetration at high speed, 1 – 2)")
        f.addRow("    particles per element edge", self.sph_k)
        f.addRow("    smoothing length h / spacing", self.sph_h)
        f.addRow("    SPH artificial viscosity α (linear)", self.sph_a)
        f.addRow("    SPH artificial viscosity β (quadratic)", self.sph_b)
        from ..sph import FAILED_DEFAULTS
        fd = {**FAILED_DEFAULTS, **((part.get("sph") or {}).get("failed") or {})}
        self.sph_fp = QtWidgets.QCheckBox("Failed particles keep a compaction pressure (no tension)")
        self.sph_fp.setChecked(fd["mode"] in ("pressure", "granular"))
        self.sph_fp.setToolTip(
            "Without this option a failed particle (material failure, VUMAT deletion SDV, erosion) keeps its mass,\n"
            "velocity and contacts but carries no stress. With it, the failed particle behaves as compactable\n"
            "debris: p = K max(J_ref/J − 1, 0), continuous at failure, J_ref = largest volume reached since\n"
            "failure (opened voids close before pressure builds up again); no tension, no shear. The solver\n"
            "applies this law itself (the VUMAT is no longer called for a deleted point).")
        f.addRow(self.sph_fp)
        self.sph_fg = QtWidgets.QCheckBox("    + granular shear strength (comminuted material, JH-2 'fractured')")
        self.sph_fg.setChecked(fd["mode"] == "granular")
        self.sph_fg.setToolTip("Deviatoric stress (elastic, shear modulus G) limited by a pressure-dependent strength\n"
                               "without cohesion: q ≤ B σ_HEL (p / P_HEL)^M, capped at q_max (0 = no cap).\n"
                               "JH-2 fractured strength: B, M, σ_HEL, P_HEL of the material model.")
        f.addRow(self.sph_fg)
        self.sph_fK = FloatEdit(fd["K"], "failed particles K"); self.sph_fG = FloatEdit(fd["G"], "failed particles G")
        self.sph_fB = FloatEdit(fd["B"], "B"); self.sph_fM = FloatEdit(fd["M"], "M")
        self.sph_fS = FloatEdit(fd["shel"], "sigma_HEL"); self.sph_fP = FloatEdit(fd["phel"], "P_HEL")
        self.sph_fQ = FloatEdit(fd["qmax"], "q_max")
        f.addRow("        bulk modulus K (Pa, 0 = material)", self.sph_fK)
        f.addRow("        shear modulus G (Pa, 0 = material)", self.sph_fG)
        f.addRow("        B (fractured strength coefficient)", self.sph_fB)
        f.addRow("        M (fractured strength exponent)", self.sph_fM)
        f.addRow("        σ_HEL (Pa)", self.sph_fS)
        f.addRow("        P_HEL (Pa)", self.sph_fP)
        f.addRow("        q_max (Pa, 0 = no cap)", self.sph_fQ)
        self.sph_fp.toggled.connect(lambda *_: self._form_enable())
        self.sph_fg.toggled.connect(lambda *_: self._form_enable())
        self.ero_sph = QtWidgets.QCheckBox("Convert eroded elements to SPH particles")
        self.ero_sph.setChecked(bool(part.get("erosion_to_sph")))
        self.ero_sph.setToolTip(
            "Finite elements: an element deleted by erosion (material failure, VUMAT deletion SDV, geometric\n"
            "erosion) is replaced by an SPH particle with its mass, velocity and material state (smoothing\n"
            "length and artificial viscosity below). The eroded matter stays in the computation (momentum,\n"
            "contact with the other parts and with the remaining elements if self-contact is on) at the cost\n"
            "of the finite elements until it erodes.")
        f.addRow(self.ero_sph)
        self.form_type.currentIndexChanged.connect(lambda *_: self._form_enable())
        self.ero_sph.toggled.connect(lambda *_: self._form_enable())
        self._form_enable()
        from ..model import HOURGLASS_TYPES, HEX_INTEGRATIONS
        self.hex_int = QtWidgets.QComboBox()
        for k, lab in HEX_INTEGRATIONS.items():
            self.hex_int.addItem(lab, k)
        self.hex_int.setCurrentIndex(max(self.hex_int.findData(part.get("integration", "reduced")), 0))
        self.hex_int.setToolTip(HEX_INTEGRATION_TIP)
        from ..model import POINT_DELETION
        self.pt_del = QtWidgets.QComboBox()
        for k, lab in POINT_DELETION.items():
            self.pt_del.addItem(lab, k)
        self.pt_del.setCurrentIndex(max(self.pt_del.findData(part.get("point_deletion", "first")), 0))
        self.pt_del.setToolTip(POINT_DELETION_TIP)
        self.pt_hg = QtWidgets.QCheckBox("hourglass control of partly failed elements")
        self.pt_hg.setChecked(bool(part.get("partial_hourglass")))
        self.pt_hg.setToolTip(PARTIAL_HG_TIP)
        from ..model import SPLIT_DEFAULTS
        so = {**SPLIT_DEFAULTS, **(part.get("split") or {})}
        self.sp_res = FloatEdit(so["reserve"], "node splitting reserve")
        self.sp_res.setToolTip("Reserve of new nodes, as a fraction of the nodes of the part (at least 64):\n"
                               "each split uses one node; splitting stops (warning) when the reserve is used.")
        self.sp_cont = QtWidgets.QComboBox()
        for k, lab in (("hard", "Hard contact (no interpenetration)"), ("penalty", "Penalty contact"),
                       ("none", "No contact (lips may interpenetrate)")):
            self.sp_cont.addItem(lab, k)
        self.sp_cont.setCurrentIndex(max(self.sp_cont.findData(so["contact"]), 0))
        self.sp_cont.setToolTip("Contact between the lips created by the splitting: self-contact of the part\n"
                                "(an existing self-contact of the part is used as it is).")
        self.sp_mu = FloatEdit(so["mu"], "friction coefficient of the lips")
        self.sp_gf = FloatEdit(so["Gf"], "release energy Gf")
        self.sp_gf.setToolTip("0: the lips are free at once (sudden release). > 0: cohesive release of the new lips\n"
                              "(linear softening, energy Gf in J/m² from the stress of the failed point).")
        hg = part.get("hourglass") or {}
        self.hg_type = QtWidgets.QComboBox()
        self.hg_type.addItem("Job setting", "")
        for k, (_, lab) in HOURGLASS_TYPES.items():
            self.hg_type.addItem(lab, k)
        self.hg_type.setCurrentIndex(max(self.hg_type.findData(hg.get("type", "")), 0))
        self.hg_qv = FloatEdit(hg.get("qv", 0.1), "viscous coefficient")
        self.hg_qs = FloatEdit(hg.get("qs", 0.05), "stiffness coefficient")
        self.hg_tan = QtWidgets.QCheckBox("Scale with the tangent stiffness (G_t / G)")
        self.hg_tan.setChecked(bool(hg.get("tangent", False)))
        self.hg_tan.setToolTip("Multiplies the hourglass stiffness (stiffness, combined, enhanced) by G_t / G: the tangent shear\n"
                              "modulus estimated each step from the deviatoric stress and strain increments,\n"
                              "divided by the elastic one (smoothed, bounded below by the minimum ratio).\n"
                              "Plastic flow or damage: the hourglass resistance follows the real stiffness\n"
                              "of the material instead of over-stiffening it (projectiles, crushed ceramics).")
        self.hg_tmin = FloatEdit(hg.get("tangent_min", 0.05), "minimum ratio")
        f.addRow("Hexahedra integration", self.hex_int)
        f.addRow("    deletion (C3D8)", self.pt_del)
        f.addRow("", self.pt_hg)
        f.addRow("    reserve (fraction of nodes)", self.sp_res)
        f.addRow("    contact between the lips", self.sp_cont)
        f.addRow("    friction μ of the lips", self.sp_mu)
        f.addRow("    release energy Gf (J/m²)", self.sp_gf)
        f.addRow("Hourglass (C3D8R)", self.hg_type)
        f.addRow("    viscous coefficient qv", self.hg_qv)
        f.addRow("    stiffness coefficient qs", self.hg_qs)
        f.addRow(self.hg_tan)
        f.addRow("    minimum ratio G_t / G", self.hg_tmin)
        self.hg_tan.toggled.connect(lambda *_: self._hg_enable())
        self.hex_int.currentIndexChanged.connect(lambda *_: self._hg_enable())
        self.pt_del.currentIndexChanged.connect(lambda *_: self._hg_enable())
        self.sp_cont.currentIndexChanged.connect(lambda *_: self._hg_enable())
        self.dc_on = QtWidgets.QCheckBox("Distortion control")
        self.dc_on.setToolTip("Prevents element crushing and inversion: compression penalty\n"
                              "when V/V0 < r and, for C3D8R, additional hourglass stiffness when a relative\n"
                              "corner Jacobian drops below r (r = 0.1 by default).")
        dc = float(part.get("distortion", 0.0) or 0.0)
        self.dc_on.setChecked(dc > 0)
        self.dc_ratio = FloatEdit(dc if dc > 0 else 0.1, "limit ratio")
        f.addRow(self.dc_on)
        f.addRow("    limit ratio r", self.dc_ratio)
        self.dc_on.toggled.connect(lambda *_: self._hg_enable())
        self.ero = ErosionRows(f, part.get("erosion"))
        # phase-field damage (non-local nodal field solved implicitly at each step)
        from ..model import PHASE_FIELD_DEFAULTS
        pf = {**PHASE_FIELD_DEFAULTS, **(part.get("phase_field") or {})}
        self.pf_on = QtWidgets.QCheckBox("Phase-field damage (non-local, implicit)")
        self.pf_on.setChecked(bool((part.get("phase_field") or {}).get("enabled")))
        self.pf_on.setToolTip(
            "Staggered scheme, each explicit step: (1) displacements and stresses (explicit, local: built-in law\n"
            "or VUMAT, undamaged 'effective' stress); (2) nodal damage d solved implicitly (conjugate gradient,\n"
            "parallel) from the tensile elastic energy history H (from the stress, K, G);\n"
            "(3) stress degraded by g(d) (AT: (1-d)^2 (1-k) + k).  AT2: damage from the start of loading;\n"
            "AT1: elastic threshold; CZM: strength ft and softening law independent of l.\n"
            "The mesh must resolve l (element size <= l/2). With a VUMAT: the VUMAT must not degrade its stiffness\n"
            "itself (no own damage), or the damage is counted twice.\n"
            "Fracture: element erosion, or local remeshing along the ridge of d with node splitting (discrete crack).")
        f.addRow(self.pf_on)
        from ..model import PF_MODELS, PF_SPLITS, PF_SOFTENING, PF_CZM_DRIVING
        self.pf_model = QtWidgets.QComboBox()
        for k, lab in PF_MODELS.items():
            self.pf_model.addItem(lab, k)
        self.pf_model.setCurrentIndex(max(self.pf_model.findData(pf["model"]), 0))
        self.pf_model.setToolTip(
            "AT2: damage from the start of loading, strength depends on l;\n"
            "AT1: elastic threshold, strength depends on l;\n"
            "CZM (Wu 2017): g(d) rational, crack function 2d − d²: tensile strength ft, fracture energy Gf (= Gc)\n"
            "and softening law imposed, independent of the length l (l only regularises: element ≤ l/5\n"
            "recommended, l well below the material length E0 Gf / ft²).")
        self.pf_gc = FloatEdit(pf["Gc"], "fracture toughness Gc")
        self.pf_l = FloatEdit(pf["l"], "internal length l")
        self.pf_split = QtWidgets.QComboBox()
        for k, lab in PF_SPLITS.items():
            self.pf_split.addItem(lab, k)
        self.pf_split.setCurrentIndex(max(self.pf_split.findData(pf["split"]), 0))
        self.pf_split.setToolTip(
            "Decomposition of the elastic energy into a 'tensile' part (drives and is degraded by the damage)\n"
            "and a 'compressive' part (intact):\n"
            " - volumetric / deviatoric (Amor): deviatoric energy + tensile volumetric energy;\n"
            " - spectral (Miehe): positive principal strains, ψ+ = λ/2 <tr ε>+² + μ Σ <εi>+² (elastic strains\n"
            "   from the effective stress, K and G); closes cracks loaded in compression;\n"
            " - star-convex (Vicentini, Zolesi, Carrara, Maurini, De Lorenzis): ψ+ = μ |dev ε|² + K/2 (<tr ε>+² − γ* <tr ε>−²),\n"
            "   ψ− = (1 + γ*) K/2 <tr ε>−²: γ* = 0 gives Amor; γ* > 0 lowers the driving force under compression\n"
            "   (higher compressive / tensile strength ratio, no crack under hydrostatic compression);\n"
            " - none: total energy (also degrades the compressive stiffness).")
        self.pf_gst = FloatEdit(pf.get("sc_gamma", 1.0), "star-convex gamma*")
        self.pf_gst.setToolTip("Star-convex split parameter γ* (≥ −1; 0 = Amor). Larger γ*: higher strength in\n"
                               "compression and compression-shear relative to tension.")
        from ..model import PF_IRREVERSIBILITY
        self.pf_irr = QtWidgets.QComboBox()
        for k, lab in PF_IRREVERSIBILITY.items():
            self.pf_irr.addItem(lab, k)
        self.pf_irr.setCurrentIndex(max(self.pf_irr.findData(pf.get("irreversibility", "history")), 0))
        self.pf_irr.setToolTip(
            "Irreversibility of the damage:\n"
            " - history variable (Miehe): the driving energy is H = max over time of ψ+ (or of the CZM driving\n"
            "   force); one linear solve per step (AT1 / AT2), d projected on [d_n, 1];\n"
            " - variational: current driving energy, the damage minimises the total energy under the bound\n"
            "   constraints d_n ≤ d ≤ 1 (obstacle problem, active-set conjugate gradient): exact variational\n"
            "   AT1 / AT2 (no overestimated damage after unloading); 2 to 5 times more costly.")
        self.pf_k = FloatEdit(pf["k"], "residual stiffness")
        self.pf_ero = FloatEdit(pf["erode"], "erosion damage")
        self.pf_ft = FloatEdit(pf.get("ft", 3e6), "tensile strength ft")
        from ..model import PF_WEIBULL_MODES
        self.pf_wb = QtWidgets.QCheckBox("Weibull Defect Distribution of ft: ft = mean strength over V_eff")
        self.pf_wb.setChecked(bool(pf.get("ft_weibull", False)))
        self.pf_wb.setToolTip("Tensile strength described by a Weibull Defect Distribution:\n"
                              "ft above = mean strength σw measured on the effective volume V_eff, m = Weibull modulus.\n"
                              "Element of volume V: mean strength σw (V_eff / V)^(1/m) (size effect), then a random\n"
                              "draw of a Weibull law of modulus m around this mean (or the mean only).")
        self.pf_wm = FloatEdit(pf.get("weibull_m", 10.0), "Weibull modulus")
        self.pf_wv = FloatEdit(pf.get("weibull_veff", 1e-9), "effective volume")
        self.pf_wv.setToolTip("Effective volume V_eff (m³) of the test giving the mean strength (1 mm³ = 1e-9 m³).")
        self.pf_wmode = QtWidgets.QComboBox()
        for k, lab in PF_WEIBULL_MODES.items():
            self.pf_wmode.addItem(lab, k)
        self.pf_wmode.setCurrentIndex(max(self.pf_wmode.findData(pf.get("weibull_mode", "random")), 0))
        self.pf_wseed = QtWidgets.QSpinBox(); self.pf_wseed.setRange(0, 2**31 - 1)
        self.pf_wseed.setValue(int(pf.get("weibull_seed", 0)))
        self.pf_wseed.setToolTip("Seed of the random draw (same seed = same strengths, change it for another realisation).")
        self.pf_wb.toggled.connect(lambda *_: self._pf_enable())
        self.pf_wmode.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_soft = QtWidgets.QComboBox()
        for k, lab in PF_SOFTENING.items():
            self.pf_soft.addItem(lab, k)
        self.pf_soft.setCurrentIndex(max(self.pf_soft.findData(pf.get("softening", "linear")), 0))
        self.pf_cdrv = QtWidgets.QComboBox()
        for k, lab in PF_CZM_DRIVING.items():
            self.pf_cdrv.addItem(lab, k)
        self.pf_cdrv.setCurrentIndex(max(self.pf_cdrv.findData(pf.get("czm_driving", "rankine")), 0))
        self.pf_cdrv.setToolTip("Crack driving force of the CZM (history H = max(H0, max Y), H0 = ft² / (2 E0)):\n"
                                " - Rankine: Y = <σ1>² / (2 E0), maximum principal effective stress (Wu);\n"
                                " - energy: positive elastic energy of the split above.")
        f.addRow("    model", self.pf_model)
        f.addRow("    toughness Gc (J/m²)", self.pf_gc)
        f.addRow("    internal length l (m)", self.pf_l)
        self.pf_ft_label = QtWidgets.QLabel("    tensile strength ft (Pa)")
        f.addRow(self.pf_ft_label, self.pf_ft)
        f.addRow("   ", self.pf_wb)
        f.addRow("        Weibull modulus m", self.pf_wm)
        f.addRow("        effective volume V_eff (m³)", self.pf_wv)
        f.addRow("        strengths", self.pf_wmode)
        f.addRow("        random seed", self.pf_wseed)
        f.addRow("    softening law", self.pf_soft)
        f.addRow("    crack driving force", self.pf_cdrv)
        f.addRow("    irreversibility", self.pf_irr)
        f.addRow("    energy split", self.pf_split)
        f.addRow("        star-convex γ*", self.pf_gst)
        f.addRow("    residual stiffness k", self.pf_k)
        from ..model import PF_FRACTURE, PF_AFTER_CUT, PF_CUT_CRITERIA, PHASE_FIELD_DEFAULTS as _PFD
        pfd = {**_PFD, **pf}
        self.pf_frac = QtWidgets.QComboBox()
        for k, lab in PF_FRACTURE.items():
            self.pf_frac.addItem(lab, k)
        self.pf_frac.setCurrentIndex(max(self.pf_frac.findData(pfd["fracture"]), 0))
        self.pf_frac.setToolTip(
            "Fracture of the damaged band:\n"
            " - erosion: elements deleted when d ≥ the erosion damage (mass lost, crack width = element size);\n"
            " - local remeshing: every N steps, the elements where d ≥ the cut threshold and crossed by the ridge of\n"
            "   d (mid-surface of the band: zero of ∇d·n, n normal of the band) are re-meshed into tetrahedra (2D:\n"
            "   triangles) conforming to that surface, and the nodes are split along it: discrete crack, no mass lost,\n"
            "   stresses / state variables / damage transferred, lips in contact. New elements of small critical\n"
            "   step receive added mass (minimum step ratio). The new elements come from a reserve allocated at the\n"
            "   start (fraction of the elements of the part that may be cut).")
        self.pf_crit = QtWidgets.QComboBox()
        for k, lab in PF_CUT_CRITERIA.items():
            self.pf_crit.addItem(lab, k)
        self.pf_crit.setCurrentIndex(max(self.pf_crit.findData(pfd.get("cut_criterion", "damage")), 0))
        self.pf_crit.setToolTip(
            "Crack insertion criterion of the local remeshing:\n"
            " - damage ridge: the phase-field d is solved and the crack follows the ridge of d (d ≥ cut threshold).\n"
            "   Requires l small enough compared to the material length E0·Gf/ft² (the solver log warns otherwise:\n"
            "   with l too large, d grows in the whole part);\n"
            " - nonlocal stress + cohesive lips (CZM model only): d is not solved; an element is cut when its\n"
            "   maximum principal stress averaged over a ball of radius l reaches ft (per-element Weibull strength\n"
            "   included), along the plane normal to that principal direction (prolonging the existing crack from\n"
            "   its front). The split nodes are held by an extrinsic cohesive law with linear softening: traction ft\n"
            "   at zero opening, zero at the critical opening 2·Gf/ft (fracture energy Gf = Gc dissipated per unit\n"
            "   area, normal compression handled by the lip contact). Suited to very brittle materials (ceramics)\n"
            "   whose material length is smaller than the mesh. Check every 1 step for fast cracks; the averaging\n"
            "   length l ~ E0·Gf/(π·ft²) (theory of critical distances) when the mesh allows it, otherwise ≥ 2 h.")
        self.pf_crit.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_cut = FloatEdit(pfd["cut_d"], "cut threshold")
        self.pf_after = QtWidgets.QComboBox()
        for k, lab in PF_AFTER_CUT.items():
            self.pf_after.addItem(lab, k)
        self.pf_after.setCurrentIndex(max(self.pf_after.findData(pfd["after_cut"]), 0))
        self.pf_after.setToolTip(
            "After the insertion of the crack:\n"
            " - keep d: the elements keep their damage (discrete crack + smeared damaged band around it);\n"
            " - restore the stiffness: elements closer than (restore distance) × l to the crack and more than\n"
            "   1.5 l behind its front\n"
            "   (elements ahead of the tip, in the process zone, are never locked)\n"
            "   are healed: their effective stress is replaced by the stress they transmit (no jump), their damage\n"
            "   and history restart from zero with their own d field (the old band does not diffuse into them, the\n"
            "   crack-tip profile is intact); reloaded beyond the strength they damage again like sound material\n"
            "   and may be cut again near the crack (branching, cracks from the flanks); the discontinuity carries\n"
            "   the opening.")
        self.pf_rr = FloatEdit(pfd.get("restore_dist", 2.0), "restore distance")
        self.pf_rr.setToolTip("Stiffness restored in the elements closer than this distance (× l) to the crack\n"
                              "(2 by default). Increase it if damage traces remain on the sides of the crack\n"
                              "(wide damage band, branching); elements ahead of the tip are never locked.")
        self.pf_after.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_lip = QtWidgets.QCheckBox("Contact between the crack lips (hard, frictionless)")
        self.pf_lip.setChecked(bool(pfd["lip_contact"]))
        self.pf_res = FloatEdit(pfd["reserve"], "reserve fraction")
        self.pf_res.setToolTip("Fraction of the elements of the part that may be cut (reserve of 32 tetrahedra and\n"
                               "10 nodes per element, allocated at the start and written in the results).")
        self.pf_every = QtWidgets.QSpinBox(); self.pf_every.setRange(1, 100000)
        self.pf_every.setValue(int(pfd["remesh_every"]))
        self.pf_dtr = FloatEdit(pfd["remesh_dtr"], "minimum step ratio")
        self.pf_dtr.setToolTip("Minimum critical step of the new tetrahedra, as a fraction of the initial critical step:\n"
                               "smaller ones receive added mass (0 = no added mass, the step may drop strongly).")
        f.addRow("    fracture", self.pf_frac)
        f.addRow("    erode element when d ≥ (0 = never)", self.pf_ero)
        f.addRow("        insertion criterion", self.pf_crit)
        f.addRow("        cut when d ≥", self.pf_cut)
        f.addRow("        after the cut", self.pf_after)
        f.addRow("            restore distance (× l)", self.pf_rr)
        f.addRow("       ", self.pf_lip)
        f.addRow("        reserve (fraction of the elements)", self.pf_res)
        f.addRow("        check every (steps)", self.pf_every)
        f.addRow("        minimum step of new elements (x initial)", self.pf_dtr)
        from ..model import PF_DRIVING, PF_DEGRADATION
        self.pf_drv = QtWidgets.QComboBox()
        for k, lab in PF_DRIVING.items():
            self.pf_drv.addItem(lab, k)
        self.pf_drv.setCurrentIndex(max(self.pf_drv.findData(pf.get("driving", "solver")), 0))
        self.pf_drv.setToolTip("Driving energy density of the damage (history H = max ψ+):\n"
                               " - solver: ψ+ computed from the effective stress, K, G and the energy split;\n"
                               " - VUMAT: the VUMAT computes its own energy decomposition and stores ψ+ in an SDV\n"
                               "   (stress units of the VUMAT, e.g. MPa = MJ/m³ in mm-t-s; converted to J/m³).")
        self.pf_sdv = QtWidgets.QSpinBox(); self.pf_sdv.setRange(1, 100000)
        self.pf_sdv.setValue(max(int(pf.get("driving_sdv", 0) or 0), 1))
        self.pf_deg = QtWidgets.QComboBox()
        for k, lab in PF_DEGRADATION.items():
            self.pf_deg.addItem(lab, k)
        self.pf_deg.setCurrentIndex(max(self.pf_deg.findData(pf.get("degradation", "solver")), 0))
        self.pf_deg.setToolTip("Degradation of the stress by the damage d solved by the non-local solver:\n"
                               " - solver: σ = g(d) σ+ + σ-, g = (1−d)²(1−k) + k (energy split above);\n"
                               " - user: subroutine vudegrade (in the VUMAT file or in the 'phase-field\n"
                               "   degradation file' of the material) returns the degraded stress and the\n"
                               "   hourglass factor. VUMAT material required.")
        f.addRow("    driving energy", self.pf_drv)
        f.addRow("        SDV number of ψ+", self.pf_sdv)
        f.addRow("    degradation", self.pf_deg)
        self.pf_drv.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_model.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_deg.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_frac.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_split.currentIndexChanged.connect(lambda *_: self._pf_enable())
        self.pf_on.toggled.connect(lambda *_: self._pf_enable())
        self._pf_enable()
        self._rigid_vis()
        self.hg_type.currentIndexChanged.connect(lambda *_: self._hg_enable())
        self._hg_enable()

    def _build_sketch_mesh(self, f, src):
        """Mesh of a sketched part (same settings as the Mesh section of the sketch editor)."""
        from .. import sketch as sk
        from .sketcher import HYBRID_TIP
        if not getattr(self, "_in_laminate", False):      # laminate: geometry of the ply fixed (thickness)
            b = QtWidgets.QPushButton("Edit geometry in the sketch editor…")
            b.clicked.connect(lambda *_: self._edit_sketch())
            f.addRow(b)
        self.sk_mesh = True
        self.elem = QtWidgets.QComboBox()
        if model_dim() != "3D":
            fill_2d_elements(self.elem, src.get("element", ""))
        else:
            self.elem.addItem("C3D8R (hexahedra)", "C3D8R")
            self.elem.addItem("C3D4 (tetrahedra)", "C3D4")
            self.elem.addItem("C3D8R + C3D4 hybrid (auto: C3D4 instead of poor-quality hexahedra)", "hybrid")
            self.elem.setToolTip(HYBRID_TIP)
        f.addRow("Elements", self.elem)
        self.hyb_q = FloatEdit(0.2, "quality threshold")
        self.hyb_q.setToolTip(HYBRID_TIP)
        f.addRow("  hexahedron quality threshold (0 – 1)", self.hyb_q)
        self.mtype = QtWidgets.QComboBox()
        for k, lab in sk.MESH_TYPES.items():
            if model_dim() != "3D" and k not in ("structured", "perturbed", "free", "medial", "radial", "fibre"):
                continue                              # 2D model: profile meshes only (no sweep, no 3D mesher)
            self.mtype.addItem(lab, k)
        self.mtype.setToolTip(
            "• Structured: mapped hexahedra — profiles with 3, 4 or more sides, disc, ring; profiles with circular\n"
            "  holes (O-ring around each hole, up to a square) and / or rectangular holes; curved outlines (slot,\n"
            "  D-shape, fillets, disc with holes): central rectangle grid + outer ring. Holes too close to the edge\n"
            "  or to each other: use the free mesh\n"
            "• Random: structured then perturbed nodes (same topology)\n"
            "• Free: profile meshed with triangles (C3D8R: 3 quadrangles per triangle), swept in layers\n"
            "• Random 3D: random points, smoothed Delaunay tetrahedra (C3D8R: 4 hexahedra per tetrahedron)\n"
            "• Free 3D: volume meshed by Gmsh (pip install gmsh)\n"
            "• Radial: scaled copy of the profile meshed inside, ring of lines normal to the outline outside")
        f.addRow("Mesh", self.mtype)
        self.pert = FloatEdit(0.3, "perturbation amplitude")
        self.seed = QtWidgets.QSpinBox(); self.seed.setRange(0, 10 ** 6)
        f.addRow("  amplitude (fraction of the edge, ≤ 0.45)", self.pert)
        f.addRow("  random seed", self.seed)
        self.rfac = FloatEdit(0.5, "radial scale factor")
        self.rround = FloatEdit(0.0, "rounding of the inner shape")
        self.rbias = FloatEdit(1.0, "radial layer ratio")
        self.rout = QtWidgets.QComboBox()
        self.rout.addItem("element size on the inner shape (edge of the face coarser)", "inner")
        self.rout.addItem("element size on the edge of the face (inner shape finer)", "outer")
        f.addRow("  radial: scale factor of the inner shape (0 – 1)", self.rfac)
        f.addRow("  radial: rounding of the inner shape (0 = as drawn, 1 = circle)", self.rround)
        f.addRow("  radial: outer / inner layer size ratio", self.rbias)
        f.addRow("  radial: divisions around", self.rout)
        self.fib_ang = FloatEdit(0.0, "fibre angle")
        self.fib_ang.setToolTip("Direction of the grid lines, in degrees from the horizontal axis (u) of the sketch")
        f.addRow("  fibre-aligned: angle of the lines (°, from the u axis of the sketch)", self.fib_ang)
        self.vox_trim = QtWidgets.QCheckBox("trim the boundary nodes onto the surface (unchecked: stepped cubes)")
        self.vox_trim.setChecked(True)
        f.addRow("  voxels", self.vox_trim)
        self.smooth = QtWidgets.QComboBox()
        self.smooth.addItem("standard (orthogonal boundary rows)", "")
        self.smooth.addItem("Winslow (elliptic smoothing of the mapped faces)", "winslow")
        self.smooth.setToolTip("Mapped faces: Winslow smoothing spreads the elements evenly and straightens the\n"
                               "grid lines (curved or skewed faces); the boundary rows are kept orthogonal.")
        f.addRow("Smoothing", self.smooth)
        self.smooth_it = QtWidgets.QSpinBox(); self.smooth_it.setRange(1, 10000); self.smooth_it.setValue(200)
        f.addRow("  Winslow iterations", self.smooth_it)
        self.psmooth = QtWidgets.QCheckBox("smooth the size transitions across the partition lines")
        self.psmooth.setToolTip("Partitioned mapped mesh: the element sizes change abruptly at a partition line when\n"
                                "the faces on each side have different divisions. With this option the nodes near\n"
                                "the partition lines are smoothed (the nodes of the lines slide along them, those of\n"
                                "the outline along the outline, corners and junctions fixed): gradual transition\n"
                                "over the given number of element rows on each side.")
        self.prows = QtWidgets.QSpinBox(); self.prows.setRange(1, 50); self.prows.setValue(5)
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.psmooth); row.addWidget(QtWidgets.QLabel("rows:")); row.addWidget(self.prows)
        f.addRow("  partitions", box)
        self._psmooth_row = box
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Refinement zones…")
        b.setToolTip("Local refinement of the profile mesh (3 × 3 split with conforming transitions)")
        b.clicked.connect(lambda *_: self._edit_refine())
        row.addWidget(b)
        self.refine_lbl = QtWidgets.QLabel()
        row.addWidget(self.refine_lbl, 1)
        f.addRow("Local refinement", row)
        self._refine_btn = b
        self.sizing = QtWidgets.QComboBox()
        self.sizing.addItem("by number of elements", "count")
        self.sizing.addItem("by number of elements in each direction", "count3")
        self.sizing.addItem("by element size", "size")
        self.sizing.addItem("by element size in each direction", "size3")
        f.addRow("Divisions", self.sizing)
        feat = src.get("feature") or {}
        rev = feat.get("type") == "revolve"
        try:
            iu, iv, iw = sk.PLANES[sk.feature_plane(feat)]
            du, dv, dw = "XYZ"[iu], "XYZ"[iv], "XYZ"[iw]
        except (KeyError, sk.SketchError):
            du, dv, dw = "u", "v", "w"
        path_txt = "around the axis (revolution)" if rev else \
            ("along the sweep path" if feat.get("type") == "path" else f"along {dw} (thickness)")
        self.n_plan = QtWidgets.QSpinBox(); self.n_plan.setRange(1, 100000)
        f.addRow("  elements on the largest dimension of the profile", self.n_plan)
        self.n_u = QtWidgets.QSpinBox(); self.n_u.setRange(1, 100000)
        self.n_v = QtWidgets.QSpinBox(); self.n_v.setRange(1, 100000)
        f.addRow(f"  elements along {du} (profile extent)", self.n_u)
        f.addRow(f"  elements along {dv} (profile extent)", self.n_v)
        self.n_path = QtWidgets.QSpinBox(); self.n_path.setRange(1, 100000)
        f.addRow(f"  elements {path_txt}", self.n_path)
        self.esize = FloatEdit(1e-3, "element size")
        f.addRow("  target element size (m)", self.esize)
        self.h_u = FloatEdit(1e-3, f"size along {du}")
        self.h_v = FloatEdit(1e-3, f"size along {dv}")
        self.h_w = FloatEdit(1e-3, "size along the sweep")
        f.addRow(f"  element size along {du} (m)", self.h_u)
        f.addRow(f"  element size along {dv} (m)", self.h_v)
        f.addRow(f"  element size {path_txt} (m)", self.h_w)
        self._seed_rows(f, "Line seeds")
        self._partition_rows(f)
        self.rs_mode = QtWidgets.QComboBox()
        self.rs_mode.addItem("cut beside the pockets where the part widens, tied (recommended)", "split")
        self.rs_mode.addItem("single sweep along the pockets (elements stretched where the part widens)", "morph")
        self.rs_mode.addItem("free mesh of the part (no stretching, unstructured)", "free")
        self.rs_mode.setToolTip(
            "Pocket on a side face: the part is swept along the pocket axis. Where the part widens beside the\n"
            "pocket (chamfer, draft), a single sweep stretches the elements; the part can instead be cut beside\n"
            "the pockets (the rest is extruded normally, tied to the pocket slice), or meshed freely.")
        f.addRow("Side pocket", self.rs_mode)
        self.rs_mode.currentIndexChanged.connect(lambda *_: self._rs_mode_changed())
        self._sk_load(src)
        self.elem.currentIndexChanged.connect(lambda *_: self._sk_enable())
        self.mtype.currentIndexChanged.connect(lambda *_: self._sk_enable())
        self.sizing.currentIndexChanged.connect(lambda *_: self._sk_enable())
        self.smooth.currentIndexChanged.connect(lambda *_: self._sk_enable())
        self._sk_enable()
        for w in (self.n_plan, self.n_u, self.n_v, self.n_path):     # preview of the seeds in the 3D view
            w.valueChanged.connect(lambda *_: self._notify_seeds())
        for w in (self.esize, self.h_u, self.h_v, self.h_w):
            w.editingFinished.connect(lambda *_: self._notify_seeds())
        self.sizing.currentIndexChanged.connect(lambda *_: self._notify_seeds())

    # ------------------------------------------------------------------ line seeds (mouse)
    def _seed_rows(self, f, title):
        """Row of the line seed buttons (select a line, clear) and their summary."""
        row = QtWidgets.QHBoxLayout()
        self.seed_btn = QtWidgets.QPushButton("Select line…")
        self.seed_btn.setToolTip("Click a line of the part in the 3D view, then give its number of elements\n"
                                 "(or element size). Mapped mesh: the opposite lines follow the same count.")
        self.seed_btn.clicked.connect(lambda *_: self._select_line())
        row.addWidget(self.seed_btn)
        self.seed_clear = QtWidgets.QPushButton("Clear line seeds")
        self.seed_clear.clicked.connect(lambda *_: self._clear_seeds())
        row.addWidget(self.seed_clear)
        f.addRow(title, row)
        self.seed_info = QtWidgets.QLabel("")
        self.seed_info.setWordWrap(True)
        f.addRow("", self.seed_info)

    def _seed_text(self):
        """Summary of the line seeds set on the part."""
        if not hasattr(self, "seed_info"):
            return
        bt = lambda b: (f" (bias {b.get('mode', 'single')} ×{float(b.get('ratio', 1)):g}"     # noqa: E731
                        f"{', reversed' if b.get('flip') else ''})") if b else ""
        bb = getattr(self, "_bias", None) or {}
        parts = [f"line {int(k) + 1}: {v} elements{bt(bb.get(k))}"
                 for k, v in sorted(self._seeds.items(), key=lambda kv: int(kv[0]))]
        if self._path_seed and not getattr(self, "_cuts", None):
            parts.append(f"sweep: {self._path_seed} elements{bt(getattr(self, '_path_bias', None))}")
        for k, v in sorted((getattr(self, "_path_seeds", None) or {}).items(), key=lambda kv: int(kv[0])):
            parts.append(f"sweep segment {int(k) + 1}: {v} elements")
        for reg, d in sorted((getattr(self, "_rs_seeds", None) or {}).items()):
            name = {"A": "pocket slice", "B": "rest"}.get(reg, reg)
            for k, v in sorted((d.get("edge_seeds") or {}).items(), key=lambda kv: int(kv[0])):
                parts.append(f"{name}, line {int(k) + 1}: {v} elements")
            if d.get("path_seed"):
                parts.append(f"{name}, sweep: {d['path_seed']} elements")
            for k, v in sorted((d.get("path_seeds") or {}).items(), key=lambda kv: int(kv[0])):
                parts.append(f"{name}, sweep segment {int(k) + 1}: {v} elements")
        self.seed_info.setText("; ".join(parts) if parts else "<i>no line seed</i>")
        self.seed_clear.setEnabled(bool(parts))
        self._notify_seeds()

    def _notify_seeds(self):
        """Preview of the seeds in the 3D view (main window)."""
        cb = getattr(self.parent(), "_seeds_changed", None) if hasattr(self, "parent") else None
        if callable(cb) and getattr(self, "section", "") == "mesh":
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass

    def _clear_seeds(self):
        """Remove all the line and sweep seeds."""
        self._seeds, self._path_seed = {}, None
        self._path_seeds = {}
        self._rs_seeds = {}
        self._bias, self._path_bias = {}, None
        self._seed_text()
        if self.sketch_src is not None:
            self._sk_enable()

    def _select_line(self):
        """Start picking a line of the part in the 3D view."""
        host = self.parent()
        if host is None or not hasattr(host, "start_edge_pick"):
            return
        from ..case import part_edges
        edges = part_edges(self.part)
        if not edges:
            QtWidgets.QMessageBox.information(self, "Select line", "No selectable line for this part "
                                              "(line seeds: sketches and generators).")
            return
        self.seed_btn.setEnabled(False)
        host.start_edge_pick(edges, self._on_edge)

    def _edge_bias_of(self, edge):
        """Bias currently set on the picked line, or None."""
        key = edge["key"]
        if key["kind"] == "rs":
            d = (getattr(self, "_rs_seeds", None) or {}).get(key["reg"], {})
            sub = key["sub"]
            return (d.get("edge_bias") or {}).get(str(sub["ent"])) if sub["kind"] == "entity" else d.get("path_bias")
        if key["kind"] == "entity":
            return (getattr(self, "_bias", None) or {}).get(str(key["ent"]))
        if key["kind"] == "path":
            return getattr(self, "_path_bias", None)
        return None

    def _set_edge_bias(self, edge, bias):
        """Store the bias of the picked line."""
        key = edge["key"]
        if not hasattr(self, "_bias"):
            self._bias, self._path_bias = {}, None
        if key["kind"] == "rs":
            d = self._rs_seeds.setdefault(key["reg"], {})
            sub = key["sub"]
            if sub["kind"] == "entity":
                eb = d.setdefault("edge_bias", {})
                if bias:
                    eb[str(sub["ent"])] = bias
                else:
                    eb.pop(str(sub["ent"]), None)
            else:
                if bias:
                    d["path_bias"] = bias
                else:
                    d.pop("path_bias", None)
        elif key["kind"] == "entity":
            if bias:
                self._bias[str(key["ent"])] = bias
            else:
                self._bias.pop(str(key["ent"]), None)
        elif key["kind"] == "path":
            self._path_bias = bias or None

    def _edge_default(self, edge):
        """Current (estimated) number of elements along the picked line."""
        key = edge["key"]
        if key["kind"] == "rs":
            d = (getattr(self, "_rs_seeds", None) or {}).get(key["reg"], {})
            sub = key["sub"]
            if sub["kind"] == "entity" and str(sub["ent"]) in (d.get("edge_seeds") or {}):
                return d["edge_seeds"][str(sub["ent"])]
            if sub["kind"] == "path" and (d.get("path_seed") or str(sub.get("seg", 0)) in (d.get("path_seeds") or {})):
                return d.get("path_seed") or d["path_seeds"][str(sub.get("seg", 0))]
            try:
                h = self.esize.value() if self.sizing.currentData() == "size" else None
            except ValueError:
                h = None
            return max(1, int(round(edge["length"] / h))) if h else 10
        try:
            if self.sketch_src is not None:
                from .. import sketch as skm
                srcm = self._sk_mesh_src(self.sketch_src)
                a = skm.analyze(srcm["sketch"]["entities"])
                h, n_path, hdir, hw = skm.sizes3(srcm, a)
                if key["kind"] == "entity":
                    if str(key["ent"]) in self._seeds:
                        return self._seeds[str(key["ent"])]
                    return max(1, int(round(edge["length"] / (h if hdir is None else min(hdir)))))
                if self._cuts and str(key.get("seg", 0)) in self._path_seeds:
                    return self._path_seeds[str(key.get("seg", 0))]
                return max(1, int(round(edge["length"] / (hw or h)))) if not n_path or self._cuts else n_path
            p = self._gen_params()
            if key["kind"] == "axis":
                return int(p["n" + key["axis"]])
            return {"arc": 2 * int(p["n_core"]), "radial": int(p["n_core"]) + int(p["n_ring"]),
                    "z": int(p["n_z"])}[key["what"]]
        except Exception:  # noqa: BLE001
            return 10

    def _on_edge(self, edge):
        """Line picked in the 3D view (None: cancelled): number of elements asked then applied."""
        self.seed_btn.setEnabled(True)
        self.raise_(); self.activateWindow()
        if edge is None:
            return
        bias0 = self._edge_bias_of(edge)
        d = SeedDialog(edge, int(self._edge_default(edge)), bias0, self)
        if not d.exec():
            return
        n, bias = d.result()
        self._set_edge_bias(edge, bias)
        key = edge["key"]
        if key["kind"] == "rs":                         # side pocket: seed of the meshing region
            d = self._rs_seeds.setdefault(key["reg"], {})
            sub = key["sub"]
            if sub["kind"] == "entity":
                d.setdefault("edge_seeds", {})[str(sub["ent"])] = int(n)
            elif edge.get("rs_cuts"):
                d.setdefault("path_seeds", {})[str(sub.get("seg", 0))] = int(n)
            else:
                d["path_seed"] = int(n)
        elif key["kind"] == "entity":
            self._seeds[str(key["ent"])] = int(n)
        elif key["kind"] == "path":
            if getattr(self, "_cuts", None):
                self._path_seeds[str(key.get("seg", 0))] = int(n)
            else:
                self._path_seed = int(n)
        else:                                           # generator: corresponding divisions
            if self.sizing.currentData() != "count":
                self.sizing.setCurrentIndex(self.sizing.findData("count"))
            g = self.gen_fields
            if key["kind"] == "axis":
                g["n" + key["axis"]].setValue(int(n))
            elif key["what"] == "arc":
                g["n_core"].setValue(max(1, int(round(n / 2))))
            elif key["what"] == "radial":
                g["n_ring"].setValue(max(1, int(n) - int(g["n_core"].value())))
            else:
                g["n_z"].setValue(int(n))
        self._seed_text()
        if self.sketch_src is not None:
            self._sk_enable()

    # ------------------------------------------------------------------ partitions (mapped mesh)
    def _partition_rows(self, f):
        """Row of the partition buttons (draw on a face, Smart partition, sweep cuts, clear) and their summary."""
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Partition face…")
        b.setToolTip("Draw partition lines (lines, arcs, circles) on the profile face in the sketch editor:\n"
                     "each face is meshed separately (4-sided faces: mapped), conforming along the lines;\n"
                     "the partition lines can then receive line seeds (Select line…)")
        b.clicked.connect(lambda *_: self._partition_face())
        row.addWidget(b)
        b = QtWidgets.QPushButton("Smart partition")
        b.setToolTip("Automatic partition from the topology of the profile: O-ring around each circular hole\n"
                     "(square + diagonals, sides extended to the edges or to the corners), separating lines\n"
                     "between holes, extension of the edges at re-entrant corners (L, T, notches), O-grid of a\n"
                     "disc. Replaces the previous automatic partitions; drawn partitions are kept.")
        b.clicked.connect(lambda *_: self._smart_partition())
        row.addWidget(b)
        b = QtWidgets.QPushButton("Clear")
        b.setToolTip("Remove all the partition lines of the face")
        b.clicked.connect(lambda *_: self._clear_partitions())
        row.addWidget(b)
        f.addRow("Partitions", row)
        row2 = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Partition sweep…")
        b.setToolTip("Lines across the side faces: the extrusion (or revolution) is cut at the given positions\n"
                     "into segments, each with its own number of layers (Select line… on a segment edge)")
        b.clicked.connect(lambda *_: self._partition_sweep())
        row2.addWidget(b)
        row2.addStretch(1)
        f.addRow("", row2)
        self.part_info = QtWidgets.QLabel("")
        self.part_info.setWordWrap(True)
        f.addRow("", self.part_info)

    def _part_text(self):
        """Summary of the partitions of the sketch."""
        if not hasattr(self, "part_info"):
            return
        ents = self.sketch_src["sketch"]["entities"]
        npart = sum(1 for e in ents if e.get("partition"))
        nauto = sum(1 for e in ents if e.get("partition") and e.get("auto"))
        txt = f"{npart} partition line(s)" + (f" ({nauto} automatic)" if nauto else "") if npart else "<i>no partition</i>"
        if getattr(self, "_rs_partition", False):
            txt += "; Smart partition of the side-pocket sweep enabled"
        if self._cuts:
            feat = self.sketch_src.get("feature") or {}
            if feat.get("type") == "revolve":
                tot = float(feat.get("angle", 360.0))
                txt += "; sweep cut at " + ", ".join(f"{t * tot:.4g}°" for t in sorted(self._cuts))
            else:
                tot = abs(float(feat.get("depth", 0.0)))
                txt += "; sweep cut at " + ", ".join(f"{t * tot:.4g} m" for t in sorted(self._cuts))
        self.part_info.setText(txt)

    def _set_entities(self, new_ents, constraints=None):
        """New entities of the sketch; line seeds kept (entities found again)."""
        old = self.sketch_src["sketch"]["entities"]
        strip = lambda e: {k: v for k, v in e.items() if k not in ("partition", "auto")}     # noqa: E731
        remap = {}
        used = set()
        for i, e in enumerate(old):
            for j, g in enumerate(new_ents):
                if j not in used and strip(g) == strip(e):
                    remap[str(i)] = str(j); used.add(j)
                    break
        self._seeds = {remap[k]: v for k, v in self._seeds.items() if k in remap}
        self.sketch_src["sketch"]["entities"] = new_ents
        if constraints is not None:
            self.sketch_src["sketch"]["constraints"] = constraints
        self._seed_text(); self._part_text()

    def _side_pocket(self):
        """Part with a pocket on a side face (sweep along the axis of the pocket)?"""
        from .. import features as ft
        try:
            return bool(ft.active_cuts(self.sketch_src) and ft.prepare(self.sketch_src)["general"]
                        and ft.resweep(self.sketch_src) is not None)
        except Exception:  # noqa: BLE001
            return False

    def _rs_mode_changed(self):
        """Side pocket mode changed (free: free mesh type selected)."""
        if self.rs_mode.currentData() == "free":
            self.mtype.setCurrentIndex(self.mtype.findData("free"))
        elif self.mtype.currentData() == "free":
            self.mtype.setCurrentIndex(self.mtype.findData("structured"))
        self._sk_enable()

    def _smart_partition(self):
        """Automatic partitions of the profile (pockets included)."""
        from .. import features as ft
        side = self._side_pocket()
        if side:
            self._rs_partition = True
            QtWidgets.QMessageBox.information(
                self, "Smart partition", "The pockets of this part are on a side face: the block is meshed by a sweep "
                "along their axis; Smart partition is now enabled for it (partitions computed at meshing, mapped "
                "mesh). 'Clear partitions' disables it. Use Mesh preview to check; the partition lines appear "
                "in the 3D view (purple) once computed.")
            self._part_text()
            self._notify_seeds()
            if self.mtype.currentData() not in ("structured", "perturbed"):
                self.mtype.setCurrentIndex(self.mtype.findData("structured"))
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if ft.active_cuts(self.sketch_src):             # outlines of the pockets taken into account
                new, nbad = ft.smart_partition_cuts(self.sketch_src)
                nbad = max(nbad, 0) if nbad >= 0 else 1
            else:
                from ..partition import auto_partition
                new, how = auto_partition(self.sketch_src["sketch"]["entities"])
                nbad = 0 if how else 1
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, "Smart partition", str(exc))
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        if nbad:
            QtWidgets.QMessageBox.information(
                self, "Smart partition", "No valid partition was found for this profile (very thin regions?): "
                "not applied. You can draw the partitions yourself (Partition face…) or use the free mesh.")
            return
        self._set_entities(new)
        if self.mtype.currentData() not in ("structured", "perturbed"):
            self.mtype.setCurrentIndex(self.mtype.findData("structured"))
        if hasattr(self, "preview_info"):
            self._preview()

    def _clear_partitions(self):
        """Remove all the partition lines."""
        self._rs_partition = False
        ents = [e for e in self.sketch_src["sketch"]["entities"] if not e.get("partition")]
        self._set_entities(ents)

    def _partition_face(self):
        """Draw partition lines on the sketch in the editor."""
        from .sketcher import GeometryDialog
        try:
            src = self._sk_mesh_src(self.sketch_src)
        except ValueError:
            src = self.sketch_src
        from ..features import imprint_reference
        d = GeometryDialog(src, self._materials, parent=self, part_fields=False, partition_mode=True,
                           reference=imprint_reference(src))
        if d.exec():
            new = d.result_geometry()[2]
            self._set_entities(new["sketch"]["entities"], new["sketch"].get("constraints"))
            if hasattr(self, "preview_info"):
                self._preview()

    def _partition_sweep(self):
        """Cuts of the sweep (positions along the path / extrusion)."""
        feat = self.sketch_src.get("feature") or {}
        if feat.get("type") == "path":
            QtWidgets.QMessageBox.information(self, "Partition sweep",
                                              "Sweep cuts are not available for a part swept along a path.")
            return
        rev = feat.get("type") == "revolve"
        tot = float(feat.get("angle", 360.0)) if rev else abs(float(feat.get("depth", 0.0)))
        unit = "°" if rev else "m"
        cur = ", ".join(f"{t * tot:.6g}" for t in sorted(self._cuts))
        txt, ok = QtWidgets.QInputDialog.getText(
            self, "Partition sweep", f"Cut positions along the {'revolution (0 – ' + format(tot, 'g') + '°)' if rev else 'extrusion (0 – ' + format(tot, '.6g') + ' m)'}"
            f", separated by commas ({unit}; empty = no cut):", text=cur)
        if not ok:
            return
        try:
            vals = [float(v) for v in txt.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Partition sweep", "numbers separated by commas expected")
            return
        cuts = sorted({v / tot for v in vals if 0 < v < tot}) if tot > 0 else []
        if len(cuts) != len(vals):
            QtWidgets.QMessageBox.warning(self, "Partition sweep", f"positions must lie strictly between 0 and {tot:g} {unit}")
        self._cuts = cuts
        self._path_seeds = {}
        self._seed_text(); self._part_text(); self._sk_enable()

    def _sk_load(self, src):
        """Fill the mesh widgets from a sketch source."""
        if model_dim() != "3D":
            fill_2d_elements(self.elem, src.get("element", ""))
        else:
            self.elem.setCurrentIndex(max(self.elem.findData(src.get("element", "C3D8R")), 0))
        self.hyb_q.setValue(float(src.get("hybrid_threshold", 0.2)))
        self.mtype.setCurrentIndex(max(self.mtype.findData(src.get("mesh_type", "structured")), 0))
        self.pert.setValue(float(src.get("perturbation", 0.3)))
        self.seed.setValue(int(src.get("seed", 0)))
        self.rfac.setValue(float(src.get("radial_factor", 0.5)))
        self.rround.setValue(float(src.get("radial_rounding", 0.0)))
        self.rbias.setValue(float(src.get("radial_bias", 1.0)))
        self.rout.setCurrentIndex(max(self.rout.findData(src.get("radial_outline", "inner")), 0))
        self.sizing.setCurrentIndex(max(self.sizing.findData(src.get("sizing", "count")), 0))
        self.n_plan.setValue(int(src.get("n_plan", 10)))
        self.n_path.setValue(int(src.get("n_path", 10)))
        self.n_u.setValue(int(src.get("n_u", src.get("n_plan", 10))))
        self.n_v.setValue(int(src.get("n_v", src.get("n_plan", 10))))
        self.esize.setValue(float(src.get("element_size", 1e-3)))
        for w_, k in ((self.h_u, "h_u"), (self.h_v, "h_v"), (self.h_w, "h_w")):
            w_.setValue(float(src.get(k, src.get("element_size", 1e-3))))
        self._seeds = {str(k): int(v) for k, v in (src.get("edge_seeds") or {}).items()}
        self._path_seed = int(src["path_seed"]) if src.get("path_seed") else None
        self._cuts = [float(t) for t in (src.get("path_cuts") or [])]
        self._path_seeds = {str(k): int(v) for k, v in (src.get("path_seeds") or {}).items()}
        self._rs_seeds = copy.deepcopy(src.get("rs_seeds") or {})
        self._rs_partition = bool(src.get("rs_partition"))
        self.rs_mode.blockSignals(True)
        self.rs_mode.setCurrentIndex(max(self.rs_mode.findData(
            "free" if src.get("mesh_type") == "free" and src.get("rs_mode") == "free" else src.get("rs_mode", "split")), 0))
        self.rs_mode.blockSignals(False)
        self._bias = {str(k): dict(v) for k, v in (src.get("edge_bias") or {}).items()}
        self._path_bias = dict(src["path_bias"]) if src.get("path_bias") else None
        self.fib_ang.setValue(float(src.get("fibre_angle", 0.0)))
        self.vox_trim.setChecked(bool(src.get("voxel_trim", True)))
        self.smooth.setCurrentIndex(max(self.smooth.findData(src.get("smoothing") or ""), 0))
        self.smooth_it.setValue(int(src.get("smooth_iters", 200)))
        self.psmooth.setChecked(bool(src.get("partition_smoothing")))
        self.prows.setValue(int(src.get("transition_rows", 5)))
        self._refine = copy.deepcopy(src.get("refine") or [])
        self._refine_text()
        self._seed_text()
        self._part_text()

    def _refine_text(self):
        """Summary of the refinement zones."""
        z = getattr(self, "_refine", None) or []
        self.refine_lbl.setText("; ".join(RefineDialog.text(x) for x in z) if z else "<i>none</i>")

    def _edit_refine(self):
        """Edit the refinement zones."""
        ents = (getattr(self, "sketch_src", None) or {}).get("sketch", {}).get("entities", [])
        d = RefineDialog(getattr(self, "_refine", None), ents, self)
        if d.exec():
            self._refine = d.zones
            self._refine_text()

    def _sk_enable(self):
        """Enable the mesh options relevant to the mesh type."""
        t = self.mtype.currentData()
        self.hyb_q.setEnabled(self.elem.currentData() == "hybrid")
        self.pert.setEnabled(t == "perturbed"); self.seed.setEnabled(t in ("perturbed", "random"))
        for w in (self.rfac, self.rbias, self.rout, self.rround):
            w.setEnabled(t == "radial")
        f = self._form
        show_rows(f, [self.rs_mode], self._side_pocket())
        show_rows(f, [self.fib_ang], t == "fibre")
        show_rows(f, [self.vox_trim], t == "voxel")
        show_rows(f, [self.smooth, self._refine_btn, self._psmooth_row], t not in ("voxel", "free3d", "random"))
        show_rows(f, [self.smooth_it], t not in ("voxel", "free3d", "random")
                  and self.smooth.currentData() == "winslow")
        m = self.sizing.currentData()
        show_rows(f, [self.n_plan], m == "count")
        show_rows(f, [self.n_u, self.n_v], m == "count3")
        flat = model_dim() != "3D"                       # 2D model: no sweep (layers)
        show_rows(f, [self.n_path], m in ("count", "count3") and not flat)
        show_rows(f, [self.esize], m == "size")
        show_rows(f, [self.h_u, self.h_v], m == "size3")
        show_rows(f, [self.h_w], m == "size3" and not flat)
        self.n_path.setEnabled(t not in ("free3d", "random") and not self._path_seed)
        shrink(self)

    def _sk_mesh_src(self, src: dict) -> dict:
        """Meshing settings of the sketch (same controls as GeometryDialog.source())."""
        src = copy.deepcopy(src)
        for k in _SRC_MESH_KEYS:
            src.pop(k, None)
        src.update(element=self.elem.currentData(), mesh_type=self.mtype.currentData(),
                   sizing=self.sizing.currentData(), n_plan=int(self.n_plan.value()), n_path=int(self.n_path.value()))
        if src["sizing"] == "size":
            h = self.esize.value()
            if h <= 0:
                raise ValueError("zero or negative element size")
            src["element_size"] = h
        elif src["sizing"] == "count3":
            src.update(n_u=int(self.n_u.value()), n_v=int(self.n_v.value()))
        elif src["sizing"] == "size3":
            hs = (self.h_u.value(), self.h_v.value(), self.h_w.value())
            if min(hs) <= 0:
                raise ValueError("zero or negative element size")
            src.update(h_u=hs[0], h_v=hs[1], h_w=hs[2])
        if self._seeds:
            src["edge_seeds"] = dict(self._seeds)
        if getattr(self, "_rs_seeds", None):
            src["rs_seeds"] = copy.deepcopy(self._rs_seeds)
        if getattr(self, "_rs_partition", False):
            src["rs_partition"] = True
        if self._side_pocket() and self.rs_mode.currentData() != "split":
            src["rs_mode"] = self.rs_mode.currentData()
        if getattr(self, "_bias", None):
            src["edge_bias"] = copy.deepcopy(self._bias)
        if getattr(self, "_path_bias", None):
            src["path_bias"] = dict(self._path_bias)
        if self._path_seed and not self._cuts:
            src["path_seed"] = int(self._path_seed)
        if self._cuts:
            src["path_cuts"] = sorted(self._cuts)
            if self._path_seeds:
                src["path_seeds"] = dict(self._path_seeds)
        if src["element"] == "hybrid":
            q = self.hyb_q.value()
            if not 0 < q < 1:
                raise ValueError("hybrid quality threshold expected in ]0, 1[")
            src["hybrid_threshold"] = q
        t = src["mesh_type"]
        if t == "perturbed":
            a = self.pert.value()
            if not 0 < a <= 0.45:
                raise ValueError("perturbation amplitude expected in ]0, 0.45]")
            src.update(perturbation=a, seed=int(self.seed.value()))
        if t == "random":
            src["seed"] = int(self.seed.value())
        if t == "radial":
            fac, bias, rnd = self.rfac.value(), self.rbias.value(), self.rround.value()
            if not 0 < fac < 1:
                raise ValueError("radial scale factor expected in ]0, 1[")
            if bias <= 0:
                raise ValueError("radial layer size ratio must be > 0")
            if not 0 <= rnd <= 1:
                raise ValueError("radial rounding expected in [0, 1]")
            src.update(radial_factor=fac, radial_bias=bias, radial_outline=self.rout.currentData() or "inner",
                       radial_rounding=rnd)
        if t == "free3d":
            from ..cad import gmsh_available
            if not gmsh_available():
                raise ValueError("free 3D meshing requires Gmsh: pip install gmsh")
        if t == "fibre":
            src["fibre_angle"] = self.fib_ang.value()
        if t == "voxel":
            src["voxel_trim"] = self.vox_trim.isChecked()
        if t not in ("voxel", "free3d", "random"):
            if self.smooth.currentData() == "winslow":
                src.update(smoothing="winslow", smooth_iters=int(self.smooth_it.value()))
            if self.psmooth.isChecked():
                src.update(partition_smoothing=True, transition_rows=int(self.prows.value()))
            if getattr(self, "_refine", None):
                src["refine"] = copy.deepcopy(self._refine)
        return src

    def _cad_method_changed(self):
        """Swept mesh: C3D8R / C3D4 / hybrid elements; free: same (hybrid = hexahedra then tetrahedra)."""
        sweep = (self.cad_method.currentData() or "").startswith("sweep")
        self.mesh_size.setToolTip("Element size of the swept profile and of the layers (m)" if sweep
                                  else "Gmsh target element size (m)")

    def _preview_text(self):
        """Mesh of the part with the entered settings (HTML text); ValueError if the input is invalid."""
        from ..case import build_part_mesh, is_mesh_info
        saved = copy.deepcopy(self.part)
        try:
            p = self._result_mesh()
        finally:
            self.part = saved
        p = {"name": p.get("name", ""), "sources": p["sources"], "merge_tol": p.get("merge_tol", 1e-9)}
        run = getattr(self.parent(), "_run_with_progress", None) if hasattr(self, "parent") else None
        if callable(run) and not getattr(self.parent(), "_meshing", False):   # progress bar (window)
            nodes, blocks, _, warns = run("Mesh preview", lambda: build_part_mesh(p))[:4]
        else:
            nodes, blocks, _, warns = build_part_mesh(p)[:4]
        ne = sum(c.shape[0] for _, c in blocks)
        txt = (f"<b>{nodes.shape[0]}</b> nodes, <b>{ne}</b> elements ("
               + " + ".join(f"{c.shape[0]} {t}" for t, c in blocks) + ")")
        for w in warns:
            txt += (f"<br><span style='color:#1a5a9a'>ℹ {html_escape(w)}</span>" if is_mesh_info(w)
                    else f"<br><span style='color:#b05000'>⚠ {html_escape(w)}</span>")
        return txt

    def _preview(self):
        """Show the mesh preview (or the error) in the dialog."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            txt = self._preview_text()
        except Exception as exc:  # noqa: BLE001 (meshing errors: message in the dialog)
            txt = f"<span style='color:#b00'>⚠ {html_escape(str(exc))}</span>"
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.preview_info.setText(txt)
        shrink(self)

    def _mesh_text(self):
        """Description of the mesh settings of the sketch."""
        from ..sketch import MESH_TYPES as SK_TYPES
        s = self.sketch_src
        div = (f"size {s.get('element_size', 0):.4g} m" if s.get("sizing") == "size"
               else f"{s.get('n_plan', 10)} × {s.get('n_path', 10)} divisions")
        return f"<br>mesh (Mesh tab): {SK_TYPES.get(s.get('mesh_type', 'structured'), '')}, {s.get('element', 'C3D8R')}, {div}"

    def _edit_sketch(self):
        """Edit the sketch of the part (geometry only in the Parts tab, mesh settings in the Mesh tab)."""
        from .sketcher import GeometryDialog
        from ..sketch import describe
        src = self.sketch_src
        if self.section == "mesh":                   # current settings of the Mesh tab passed to the editor
            try:
                src = self._sk_mesh_src(src)
            except ValueError:
                pass
        d = GeometryDialog(src, self._materials, parent=self, part_fields=False)
        if d.exec():
            new = d.result_geometry()[2]
            if self.section == "part":               # Parts tab: geometry only, mesh kept
                keep = {k: self.sketch_src[k] for k in _SRC_MESH_KEYS + ("n_plan", "n_path") if k in self.sketch_src}
                for k in _SRC_MESH_KEYS + ("n_plan", "n_path"):
                    new.pop(k, None)
                new.update(keep)
                self.sketch_src = new
                self.sketch_info.setText(describe(self.sketch_src) + self._mesh_text())
            else:                                    # Mesh tab: mesh taken from the editor
                self.sketch_src = new
                self._sk_load(new)
                self._sk_enable()

    def _gen_params(self):
        """Full parameters of the generator: dimensions (Parts) + divisions (Mesh)."""
        base = dict(self.gen_src.get("params", {})) if getattr(self, "gen_src", None) else {}
        if self.section == "part" and self.gen is not None and self.gen.currentData() != self.gen_src.get("generator"):
            base = dict(MESH_GENERATORS[self.gen.currentData()]["params"])
        base.update({k: (e.value() if isinstance(e, FloatEdit) else int(e.value())) for k, e in self.gen_fields.items()})
        return base

    def _sizing_changed(self):
        """"Size" mode: numbers of divisions computed (integer fields greyed and updated)."""
        from ..case import counts_from_size, counts_from_size3
        mode = self.sizing.currentData()
        by_size = mode in ("size", "size3")
        show_rows(self._form, [self.esize], mode != "size3")
        self.esize.setEnabled(mode == "size")
        if getattr(self, "hdir", None):
            show_rows(self._form, list(self.hdir.values()), mode == "size3")
        for e in self.gen_fields.values():
            if not isinstance(e, FloatEdit):
                e.setEnabled(not by_size)
        shrink(self)
        if not by_size:
            self.size_info.setText("")
            return
        try:
            if mode == "size3":
                q = counts_from_size3(self.gen_key, self._gen_params(), {k: e.value() for k, e in self.hdir.items()})
            else:
                q = counts_from_size(self.gen_key, self._gen_params(), self.esize.value())
        except (ValueError, KeyError) as exc:
            self.size_info.setText(f"<span style='color:#b00'>{exc}</span>")
            return
        for k, e in self.gen_fields.items():
            if not isinstance(e, FloatEdit):
                e.blockSignals(True); e.setValue(int(q[k])); e.blockSignals(False)
        ints = {k: v for k, v in q.items() if isinstance(v, int)}
        self.size_info.setText("→ " + ", ".join(f"{k} = {v}" for k, v in ints.items()))

    def _mtype_changed(self):
        """Mesh type changed: perturbation and related options shown."""
        t = self.mtype.currentData()
        show_rows(self._form, [self.pert], t == "perturbed")
        show_rows(self._form, [self.seed], t in ("perturbed", "random"))
        show_rows(self._form, [self.free_h], t in ("free", "random"))
        if hasattr(self, "rfac"):
            show_rows(self._form, [self.rfac, self.rbias, self.rout, self.raxis, self.rround], t == "radial")
        shrink(self)

    def _form_enable(self):
        """SPH options shown only for an SPH part or with conversion of the eroded elements."""
        f = self._form
        on = self.form_type.currentData() == "sph"
        show_rows(f, [self.ero_sph], not on and model_dim() == "3D")
        if model_dim() != "3D":
            self.ero_sph.setChecked(False)
        conv = (not on) and self.ero_sph.isChecked()
        show_rows(f, [self.sph_k], on)
        show_rows(f, (self.sph_h, self.sph_a, self.sph_b), on or conv)
        pre = "    " if on else "    eroded → SPH particles: "        # labels: what these settings apply to
        for w, txt in ((self.sph_h, "smoothing length h / spacing"), (self.sph_a, "SPH artificial viscosity α (linear)"),
                       (self.sph_b, "SPH artificial viscosity β (quadratic)")):
            try:
                lab = f.labelForField(w)
                if lab is not None and hasattr(lab, "setText"):
                    lab.setText(pre + txt)
            except (AttributeError, TypeError):
                pass
        if hasattr(self, "sph_fp"):
            show_rows(f, [self.sph_fp], on or conv)
            fp = (on or conv) and self.sph_fp.isChecked()
            show_rows(f, (self.sph_fg, self.sph_fK, self.sph_fG), fp)
            show_rows(f, (self.sph_fB, self.sph_fM, self.sph_fS, self.sph_fP, self.sph_fQ),
                      fp and self.sph_fg.isChecked())
        shrink(self)

    def _sph_failed(self, sph: dict) -> None:
        """Residual behaviour of failed particles (checkable options) -> sph["failed"]."""
        from ..sph import failed_record
        if not self.sph_fp.isChecked():
            return
        sph["failed"] = {"mode": "granular" if self.sph_fg.isChecked() else "pressure",
                         "K": self.sph_fK.value(), "G": self.sph_fG.value(), "B": self.sph_fB.value(),
                         "M": self.sph_fM.value(), "shel": self.sph_fS.value(), "phel": self.sph_fP.value(),
                         "qmax": self.sph_fQ.value()}
        failed_record(sph["failed"])                  # validation (error message of the dialog)

    def _rigid_vis(self):
        """Rigid body: deformation settings (hourglass, distortion, erosion, SPH, phase-field) hidden."""
        self._hg_enable(); self.ero._enable(); self._pf_enable()
        try:
            self._form_enable()
        except AttributeError:
            pass
        if not self.part.get("rigid"):
            show_rows(self._form, [self.hex_int, self.hg_type, self.dc_on, self.ero.on, self.pf_on, self.ero_sph], True)
            self._hg_enable(); self.ero._enable(); self._pf_enable()
            try:
                self._form_enable()
            except AttributeError:
                pass
            return
        ws = [self.hex_int, self.pt_del, self.pt_hg, self.sp_res, self.sp_cont, self.sp_mu, self.sp_gf, self.hg_type, self.hg_qv, self.hg_qs, self.hg_tan, self.hg_tmin, self.dc_on, self.dc_ratio,
              self.ero.on, self.ero.dtr, self.ero.jmin, self.ero.jmax, self.ero.smax, self.ero.jc, self.ero_sph,
              self.pf_on, self.pf_model, self.pf_gc, self.pf_l, self.pf_split, self.pf_k, self.pf_ero,
              self.pf_drv, self.pf_sdv, self.pf_deg, self.pf_ft, self.pf_soft, self.pf_cdrv, self.pf_wb, self.pf_wm, self.pf_wv, self.pf_wmode, self.pf_wseed, self.pf_frac,
              self.pf_cut, self.pf_after, self.pf_lip, self.pf_res, self.pf_every, self.pf_dtr, self.pf_gst, self.pf_irr,
              self.pf_rr, self.pf_crit]
        show_rows(self._form, ws, False)
        shrink(self)

    def _pf_enable(self):
        """Phase-field options shown according to the model, fracture treatment and choices."""
        f, on = self._form, self.pf_on.isChecked()
        show_rows(f, [self.pf_model, self.pf_gc, self.pf_l, self.pf_drv, self.pf_deg, self.pf_frac, self.pf_irr], on)
        rem = self.pf_frac.currentData() == "remesh"
        show_rows(f, [self.pf_ero], on and not rem)
        czm = self.pf_model.currentData() == "CZM"
        scut = rem and czm and self.pf_crit.currentData() == "stress"
        show_rows(f, [self.pf_crit], on and rem and czm)
        show_rows(f, [self.pf_lip, self.pf_res, self.pf_every, self.pf_dtr], on and rem)
        show_rows(f, [self.pf_cut, self.pf_after], on and rem and not scut)
        show_rows(f, [self.pf_rr], on and rem and not scut and self.pf_after.currentData() == "restore")
        show_rows(f, [self.pf_ft, self.pf_soft, self.pf_cdrv, self.pf_wb], on and czm)
        wb = on and czm and self.pf_wb.isChecked()
        show_rows(f, [self.pf_wm, self.pf_wv, self.pf_wmode], wb)
        show_rows(f, [self.pf_wseed], wb and self.pf_wmode.currentData() == "random")
        self.pf_ft_label.setText("    mean strength σw over V_eff (Pa)" if wb else "    tensile strength ft (Pa)")
        sdv = self.pf_drv.currentData() == "sdv"
        user = self.pf_deg.currentData() == "user"
        show_rows(f, [self.pf_sdv], on and sdv)
        show_rows(f, [self.pf_split], on and not (sdv and user))   # split: energy and/or degradation of the solver
        show_rows(f, [self.pf_gst], on and not (sdv and user) and self.pf_split.currentData() == "starconvex")
        show_rows(f, [self.pf_k], on and not user)
        shrink(self)

    def _hg_enable(self):
        """Hourglass coefficients shown according to the type (no hourglass control for fully integrated C3D8)."""
        f, t = self._form, self.hg_type.currentData()
        red = self.hex_int.currentData() != "full"
        if not self.part.get("rigid"):
            show_rows(f, [self.hg_type], red)
            show_rows(f, [self.pt_del], not red)
            show_rows(f, [self.pt_hg], not red and self.pt_del.currentData() == "all")
            spl = not red and self.pt_del.currentData() == "split"
            show_rows(f, [self.sp_res, self.sp_cont, self.sp_gf], spl)
            show_rows(f, [self.sp_mu], spl and self.sp_cont.currentData() != "none")
        t = t if red else None
        show_rows(f, [self.hg_qv], t in ("viscous", "combined"))
        show_rows(f, [self.hg_qs], t in ("stiffness", "combined"))
        show_rows(f, [self.hg_tan], t in ("stiffness", "combined", "enhanced"))
        show_rows(f, [self.hg_tmin], t in ("stiffness", "combined", "enhanced") and self.hg_tan.isChecked())
        show_rows(f, [self.dc_ratio], self.dc_on.isChecked())
        shrink(self)

    def _fill_gen(self, params):
        """Fields of the generator: dimensions (part section) or numbers of divisions (mesh section)."""
        while self.gen_form.rowCount():
            self.gen_form.removeRow(0)
        if params is None:                           # another generator chosen: its default parameters
            key = self.gen.currentData()
            params = (self.gen_src["params"] if key == self.gen_src.get("generator")
                      else MESH_GENERATORS[key]["params"])
        self.gen_fields = {}
        for k, v in params.items():
            if _is_div(v) != (self.section == "mesh"):
                continue
            if _is_div(v):
                e = QtWidgets.QSpinBox(); e.setRange(1, 100000); e.setValue(int(v))
            else:
                e = FloatEdit(v, GEN_LABELS.get(k, k))
            self.gen_fields[k] = e
            self.gen_form.addRow(GEN_LABELS.get(k, k), e)
        if self.section == "part":
            shrink(self)

    def result_part(self) -> dict:
        """Part dict updated from the widgets of the section."""
        return self._result_part() if self.section == "part" else self._result_mesh()

    def _result_part(self) -> dict:
        """Part dict updated from the "part" section."""
        p = self.part
        p["name"] = self.name.text().strip()
        if not p["name"]:
            raise ValueError("empty part name")
        if "." in p["name"]:
            raise ValueError("the part name must not contain a dot")
        p["material"] = self.material.currentData() or ""
        if self.plane is not None:
            p["plane"] = self.plane.currentData()
            th_ = self.thick.value()
            if not th_ > 0:
                raise ValueError("the thickness must be > 0")
            p["thickness"] = th_
        if self.rigid.isChecked():
            if p.get("formulation") == "sph":
                raise ValueError("rigid body: not available for SPH particles (formulation: Mesh tab)")
            p["rigid"] = True
        else:
            p.pop("rigid", None)
        if self.composite_src is not None:
            p["sources"] = [copy.deepcopy(self.composite_src)]
        elif self.sketch_src is not None:
            p["sources"] = [copy.deepcopy(self.sketch_src)]
        elif self.gen is not None:
            src = copy.deepcopy(self.gen_src)
            key = self.gen.currentData()
            if key != src.get("generator"):          # another generator: default divisions, mesh kept
                src["generator"] = key
                if src.get("mesh_type") == "radial" and key != "box":
                    src["mesh_type"] = "structured"
            src["params"] = self._gen_params()
            p["sources"] = [src]
        else:
            sc = self.scale.value()
            for s in p["sources"]:
                if s.get("source") not in ("generator", "sketch"):
                    s["scale"] = sc
        return p

    def _remesh_rows(self, f, srcs):
        """Imported mesh ("orphan mesh"): used as it is, or remeshed (outer surface kept, interior meshed with the
        chosen method).
        """
        from ..case import IMPORTED_KINDS
        from ..remesh import METHODS
        self.rm_method = None
        imp = [s_ for s_ in srcs if s_.get("source") in IMPORTED_KINDS]
        if not imp:
            f.addRow(QtWidgets.QLabel("Imported mesh: used as read."))
            return
        rm = imp[0].get("remesh") or {}
        self.rm_method = QtWidgets.QComboBox()
        self.rm_method.addItem("used as read (no remeshing)", "")
        for k, lab in METHODS.items():
            self.rm_method.addItem("remesh: " + lab, k)
        self.rm_method.setCurrentIndex(max(self.rm_method.findData(rm.get("method", "")), 0))
        self.rm_method.setToolTip("Remeshing of an imported mesh: the outer surface of its volume is extracted\n"
                                  "and the inside meshed again with the chosen method (node sets of the file\n"
                                  "are lost).")
        f.addRow("Imported mesh", self.rm_method)
        self.rm_elem = QtWidgets.QComboBox()
        self.rm_elem.addItem("C3D4 (tetrahedra)", "C3D4")
        self.rm_elem.addItem("C3D8R (hexahedra)", "C3D8R")
        self.rm_elem.setCurrentIndex(max(self.rm_elem.findData(rm.get("element", "C3D4")), 0))
        f.addRow("  elements", self.rm_elem)
        self.rm_size = FloatEdit(float(rm.get("size", 0.0)), "element size")
        self.rm_size.setToolTip("Target element size (m); 0 = mean edge length of the surface of the imported mesh")
        f.addRow("  element size (m, 0 = surface mean edge)", self.rm_size)
        self.rm_keep = QtWidgets.QCheckBox("keep the surface triangles (same boundary nodes as the imported mesh)")
        self.rm_keep.setChecked(bool(rm.get("keep_surface", True)))
        f.addRow("  free", self.rm_keep)
        self.rm_trim = QtWidgets.QCheckBox("trim the boundary nodes onto the surface (unchecked: stepped cubes)")
        self.rm_trim.setChecked(bool(rm.get("trim", True)))
        f.addRow("  voxels", self.rm_trim)
        self.rm_seed = QtWidgets.QSpinBox(); self.rm_seed.setRange(0, 10 ** 6); self.rm_seed.setValue(int(rm.get("seed", 0)))
        f.addRow("  random seed", self.rm_seed)
        self.rm_method.currentIndexChanged.connect(lambda *_: self._remesh_enable())
        self._remesh_enable()

    def _remesh_enable(self):
        """Remeshing options shown when a method is chosen."""
        m = self.rm_method.currentData()
        show_rows(self._form, [self.rm_elem, self.rm_size], bool(m))
        show_rows(self._form, [self.rm_keep], m == "free")
        show_rows(self._form, [self.rm_trim], m == "voxel")
        show_rows(self._form, [self.rm_seed], m == "random")
        shrink(self)

    def _remesh_result(self, p):
        """Store the remeshing settings in the sources of the part p."""
        from ..case import IMPORTED_KINDS
        m = self.rm_method.currentData()
        for s_ in p["sources"]:
            if s_.get("source") not in IMPORTED_KINDS:
                continue
            if not m:
                s_.pop("remesh", None)
                continue
            h = self.rm_size.value()
            if h < 0:
                raise ValueError("negative element size")
            if m == "free":
                from ..cad import gmsh_available
                if not gmsh_available():
                    raise ValueError("free remeshing requires Gmsh (pip install gmsh): use the voxel or random "
                                     "remeshing")
            s_["remesh"] = {"method": m, "element": self.rm_elem.currentData(), "size": h,
                            "keep_surface": self.rm_keep.isChecked(), "trim": self.rm_trim.isChecked(),
                            "seed": int(self.rm_seed.value())}

    def _result_mesh(self) -> dict:
        """Part dict updated from the "mesh" section."""
        p = self.part
        p["merge_tol"] = self.tol.value()
        if self.form_type.currentData() == "sph" and p.get("rigid"):
            raise ValueError("rigid body: not available for SPH particles")
        if self.form_type.currentData() == "sph":
            hf, a, b = self.sph_h.value(), self.sph_a.value(), self.sph_b.value()
            if not 1.0 <= hf <= 3.0:
                raise ValueError("SPH: smoothing length factor expected in [1, 3]")
            if a < 0 or b < 0:
                raise ValueError("SPH: artificial viscosity coefficients must be >= 0")
            p["formulation"] = "sph"
            p["sph"] = {"per_edge": int(self.sph_k.value()), "hfac": hf, "alpha": a, "beta": b}
            self._sph_failed(p["sph"])
            p.pop("erosion_to_sph", None)
        else:
            p.pop("formulation", None); p.pop("sph", None); p.pop("erosion_to_sph", None)
            if self.ero_sph.isChecked():
                hf, a, b = self.sph_h.value(), self.sph_a.value(), self.sph_b.value()
                if not 1.0 <= hf <= 3.0:
                    raise ValueError("SPH: smoothing length factor expected in [1, 3]")
                if a < 0 or b < 0:
                    raise ValueError("SPH: artificial viscosity coefficients must be >= 0")
                p["erosion_to_sph"] = True
                p["sph"] = {"hfac": hf, "alpha": a, "beta": b}
                self._sph_failed(p["sph"])
        if self.hg_type.currentData():
            qv, qs = self.hg_qv.value(), self.hg_qs.value()
            if qv < 0 or qs < 0:
                raise ValueError("negative hourglass coefficients")
            p["hourglass"] = hg_dict(self.hg_type.currentData(), qv, qs, self.hg_tan.isChecked(), self.hg_tmin.value())
        else:
            p.pop("hourglass", None)
        if self.hex_int.currentData() == "full":
            p["integration"] = "full"
        else:
            p.pop("integration", None)
        p.pop("split", None)
        if self.hex_int.currentData() == "full" and self.pt_del.currentData() == "all":
            p["point_deletion"] = "all"
            if self.pt_hg.isChecked():
                p["partial_hourglass"] = True
            else:
                p.pop("partial_hourglass", None)
        elif self.hex_int.currentData() == "full" and self.pt_del.currentData() == "split":
            res, mu, gf = self.sp_res.value(), self.sp_mu.value(), self.sp_gf.value()
            if res <= 0 or mu < 0 or gf < 0:
                raise ValueError("node splitting: reserve > 0, friction and Gf >= 0 expected")
            p["point_deletion"] = "split"; p.pop("partial_hourglass", None)
            p["split"] = {"reserve": res, "contact": self.sp_cont.currentData(), "mu": mu, "Gf": gf}
        else:
            p.pop("point_deletion", None); p.pop("partial_hourglass", None)
        if self.dc_on.isChecked():
            r = self.dc_ratio.value()
            if not 0 < r < 1:
                raise ValueError("distortion control: ratio expected in ]0, 1[")
            p["distortion"] = r
        else:
            p.pop("distortion", None)
        self.ero.apply(p)
        if self.pf_on.isChecked():
            if self.form_type.currentData() == "sph":
                raise ValueError("phase-field damage: not available for an SPH part")
            from ..model import phase_field_record
            pf = {"model": self.pf_model.currentData(), "Gc": self.pf_gc.value(), "l": self.pf_l.value(),
                  "split": self.pf_split.currentData(), "k": self.pf_k.value(), "erode": self.pf_ero.value(),
                  "driving": self.pf_drv.currentData(), "driving_sdv": self.pf_sdv.value(),
                  "degradation": self.pf_deg.currentData(), "ft": self.pf_ft.value(),
                  "softening": self.pf_soft.currentData(), "czm_driving": self.pf_cdrv.currentData(),
                  "fracture": self.pf_frac.currentData(), "cut_d": self.pf_cut.value(),
                  "after_cut": self.pf_after.currentData(), "lip_contact": self.pf_lip.isChecked(),
                  "reserve": self.pf_res.value(), "remesh_every": self.pf_every.value(),
                  "remesh_dtr": self.pf_dtr.value(), "restore_dist": self.pf_rr.value(), "sc_gamma": self.pf_gst.value(),
                  "irreversibility": self.pf_irr.currentData(), "ft_weibull": self.pf_wb.isChecked(),
                  "weibull_m": self.pf_wm.value(), "weibull_veff": self.pf_wv.value(),
                  "weibull_mode": self.pf_wmode.currentData(), "weibull_seed": self.pf_wseed.value(),
                  "cut_criterion": self.pf_crit.currentData() if self.pf_model.currentData() == "CZM" else "damage"}
            phase_field_record(pf)
            p["phase_field"] = {"enabled": True, **pf}
        elif p.get("phase_field"):
            p["phase_field"]["enabled"] = False
        if self.composite_src is not None and not self._in_laminate:
            p["sources"] = [copy.deepcopy(self.composite_src)]
        elif self.sketch_src is not None:
            p["sources"] = [self._sk_mesh_src(self.sketch_src)]
        elif self.gen_key is not None:
            src = {k: copy.deepcopy(v) for k, v in self.gen_src.items() if k not in _SRC_MESH_KEYS}
            src["params"] = self._gen_params()
            src.update(element=self.elem.currentData(), mesh_type=self.mtype.currentData(),
                       sizing=self.sizing.currentData())
            if src["element"] == "hybrid":
                q = self.hyb_q.value()
                if not 0 < q < 1:
                    raise ValueError("hybrid quality threshold expected in ]0, 1[")
                src["hybrid_threshold"] = q
            if src["sizing"] == "size":
                h = self.esize.value()
                if h <= 0:
                    raise ValueError("zero or negative element size")
                src["element_size"] = h
            elif src["sizing"] == "size3":
                hs = {k: e.value() for k, e in self.hdir.items()}
                if min(hs.values()) <= 0:
                    raise ValueError("zero or negative element size")
                src.update(hs)
            if src["mesh_type"] == "perturbed":
                a = self.pert.value()
                if not 0 < a <= 0.45:
                    raise ValueError("perturbation amplitude expected in ]0, 0.45]")
                src.update(perturbation=a, seed=self.seed.value())
            elif src["mesh_type"] == "random":
                if self.free_h.value() < 0:
                    raise ValueError("negative mesh size")
                src.update(mesh_size=self.free_h.value(), seed=self.seed.value())
            elif src["mesh_type"] == "radial":
                fac, bias = self.rfac.value(), self.rbias.value()
                if not 0 < fac < 1:
                    raise ValueError("radial scale factor expected in ]0, 1[")
                if bias <= 0:
                    raise ValueError("radial layer size ratio must be > 0")
                if src["generator"] != "box":
                    raise ValueError("radial mesh: available for the box (the quarter cylinder is already an O-grid)")
                rnd = self.rround.value()
                if not 0 <= rnd <= 1:
                    raise ValueError("radial rounding expected in [0, 1]")
                src.update(radial_factor=fac, radial_bias=bias, radial_outline=self.rout.currentData() or "inner",
                           radial_axis=self.raxis.currentData() or "z", radial_rounding=rnd)
            elif src["mesh_type"] == "free":
                from ..cad import gmsh_available
                if not gmsh_available():
                    raise ValueError("free meshing requires Gmsh: pip install gmsh")
                if self.free_h.value() < 0:
                    raise ValueError("negative mesh size")
                src["mesh_size"] = self.free_h.value()
            p["sources"] = [src]
        elif self.mesh_size is not None:
            h = self.mesh_size.value()
            if h <= 0:
                raise ValueError("zero or negative mesh size")
            meth = self.cad_method.currentData() if getattr(self, "cad_method", None) is not None else "free"
            for s in p["sources"]:
                if s.get("source") == "cad":
                    s["mesh_size"] = h
                    if self.cad_elem is not None:
                        s["element"] = self.cad_elem.currentData()
                    if meth.startswith("sweep"):
                        s["cad_mesh"], s["profile_mesh"] = "sweep", meth.split(":")[1]
                    elif meth == "voxel":
                        s["cad_mesh"] = "voxel"; s.pop("profile_mesh", None)
                    else:
                        s.pop("cad_mesh", None); s.pop("profile_mesh", None)
        if getattr(self, "rm_method", None) is not None:          # imported mesh remeshed
            self._remesh_result(p)
        if self.composite_src is not None and self._in_laminate:   # base ply remeshed -> laminate
            comp = copy.deepcopy(self.composite_src)
            comp["base"]["sources"] = [copy.deepcopy(p["sources"][0])]
            p["sources"] = [comp]
        return p

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.result_part()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


def MeshDialog(part: dict, materials=(), parent=None) -> PartDialog:
    """Dialog of the Mesh tab: mesh and element controls of a part."""
    return PartDialog(part, materials, parent, section="mesh")


class CompositeDialog(QtWidgets.QDialog):
    """Laminate: one part (base ply) replicated in adjacent layers along the stacking axis, with a sequence of ply
    orientations.
    """

    MODES = [("merge", "One part, shared nodes at the interfaces (perfectly bonded plies)"),
             ("tie", "One part per ply + Tie constraints between adjacent plies"),
             ("contact", "One part per ply + contact between adjacent plies (friction μ)"),
             ("cohesive", "One part per ply + cohesive interfaces (delamination)")]

    def __init__(self, parts, thickness_of, parent=None):
        """Dialog for the parts (base ply candidates); thickness_of(name): thickness of a part along an axis."""
        super().__init__(parent)
        from .. import composite as cp
        self.cp = cp
        self.setWindowTitle("Composite laminate")
        self.setMinimumWidth(560)
        self.thickness_of = thickness_of
        f = QtWidgets.QFormLayout(self); self._form = f
        self.base = QtWidgets.QComboBox()
        for p in parts:
            self.base.addItem(p, p)
        f.addRow("Base part (elementary ply)", self.base)
        self.name = QtWidgets.QLineEdit((parts[0] if parts else "Ply") + "-laminate")
        f.addRow("Laminate name", self.name)
        self.axis = QtWidgets.QComboBox()
        for a in "xyz":
            self.axis.addItem(f"{a.upper()} (composite axis 3)", a)
        self.axis.setCurrentIndex(2)
        f.addRow("Stacking axis", self.axis)
        self.zero = QtWidgets.QComboBox()
        f.addRow("0° direction (composite axis 1)", self.zero)
        self.layup = QtWidgets.QComboBox()
        for k, (lab, _) in cp.LAYUPS.items():
            self.layup.addItem(lab, k)
        self.layup.addItem("Custom (enter below)", "")
        f.addRow("Lay-up sequence", self.layup)
        self.seq = QtWidgets.QLineEdit(cp.LAYUPS["[0/90]"][0].split(" ")[-1])
        self.seq.setToolTip("Angles in degrees around the stacking axis, from the 0° direction:\n"
                            "'0, 45, 90, -45', '[0/±45/90]s', '[0/90]2s' (repeated twice then mirrored),\n"
                            "'[0_2/90]' (0° twice)")
        f.addRow("  sequence", self.seq)
        self.n = QtWidgets.QSpinBox(); self.n.setRange(1, 10000); self.n.setValue(2)
        f.addRow("Number of plies (repeated sequence)", self.n)
        self.pitch_mode = QtWidgets.QComboBox()
        self.pitch_mode.addItem("ply thickness (measured along the stacking axis: contiguous plies)", "auto")
        self.pitch_mode.addItem("given distance between successive plies", "given")
        f.addRow("Stacking pitch", self.pitch_mode)
        self.pitch = FloatEdit(1e-3, "stacking distance")
        f.addRow("  distance (m, ≥ ply thickness)", self.pitch)
        self.frame = QtWidgets.QComboBox()
        for k, lab in cp.FRAMES.items():
            self.frame.addItem(lab, k)
        self.frame.setToolTip(
            "Global: same composite axes everywhere.\n"
            "Local: axis 3 = local normal to the ply faces, axis 1 = 0° direction projected on the tangent\n"
            "plane (follows the curvature; orthonormal, no extra cost).\n"
            "Local non-orthonormal: axes 1 and 2 tangent to the plies, axis 3 = stacking axis; the solver\n"
            "then works with conjugate stresses (frame inversion at every step: more expensive).")
        f.addRow("Ply axes", self.frame)
        self.mode = QtWidgets.QComboBox()
        for k, lab in self.MODES:
            self.mode.addItem(lab, k)
        f.addRow("Interfaces", self.mode)
        self.aligned = QtWidgets.QCheckBox("Mesh of each ply aligned on its fibres (separate plies only)")
        self.aligned.setToolTip("Each ply is remeshed with a quadrilateral grid following its fibre angle\n"
                                "(fibre-aligned mesh): the base ply must be a sketched part extruded along\n"
                                "the stacking axis. The ply meshes then differ: plies linked by Tie,\n"
                                "contact or cohesive interfaces.")
        f.addRow(self.aligned)
        self.mu = FloatEdit(0.3, "friction")
        f.addRow("  friction μ (contact)", self.mu)
        self.coh = CohesiveWidget({})
        self.coh_box = QtWidgets.QGroupBox("Law of the cohesive interfaces between plies")
        QtWidgets.QVBoxLayout(self.coh_box).addWidget(self.coh)
        f.addRow(self.coh_box)
        self.replace = QtWidgets.QCheckBox("Replace the base part with the laminate")
        self.replace.setChecked(True)
        f.addRow(self.replace)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        f.addRow(self.info)
        f.addRow(QtWidgets.QLabel(
            "<small>Composite axes: axis 3 = stacking, axis 1 = 0° direction, axis 2 = 3 × 1. Ply at angle θ: "
            "fibres (material axis 1) at θ from axis 1 around axis 3. The moduli E1, E2, E3, G12… of the "
            "orthotropic material of the part are taken in these axes (the material's own axes are ignored).</small>"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept); bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.axis.currentIndexChanged.connect(lambda *_: self._axis_changed())
        self.layup.currentIndexChanged.connect(lambda *_: self._layup_changed())
        for w in (self.seq.textChanged, self.n.valueChanged, self.base.currentIndexChanged,
                  self.zero.currentIndexChanged, self.mode.currentIndexChanged, self.pitch_mode.currentIndexChanged,
                  self.pitch.textChanged):
            w.connect(lambda *_: self._update())
        self.base.currentIndexChanged.connect(lambda *_: self.name.setText(f"{self.base.currentData()}-laminate"))
        self._axis_changed()
        self.layup.setCurrentIndex(max(self.layup.findData("[0/90]"), 0))
        self._layup_changed()

    def _axis_changed(self):
        """Stacking axis changed: reference direction of the 0 degree ply updated."""
        a = self.axis.currentData()
        self.zero.blockSignals(True)
        self.zero.clear()
        for b in "xyz":
            if b != a:
                self.zero.addItem(b.upper(), b)
        self.zero.setCurrentIndex(0)
        self.zero.blockSignals(False)
        self._update()

    def _layup_changed(self):
        """Predefined layup chosen: sequence filled."""
        k = self.layup.currentData()
        if k:
            self.seq.setText("/".join(f"{a:g}" for a in self.cp.LAYUPS[k][1]))
            self.n.setValue(len(self.cp.LAYUPS[k][1]))
        self._update()

    def angles(self):
        """Ply angles of the entered sequence and number of plies."""
        return self.cp.ply_angles(self.cp.parse_layup(self.seq.text()), int(self.n.value()))

    def _update(self):
        """Show the options relevant to the bonding mode and refresh the summary."""
        show_rows(self._form, [self.mu], self.mode.currentData() == "contact")
        self.aligned.setEnabled(self.mode.currentData() != "merge")
        if self.mode.currentData() == "merge":
            self.aligned.setChecked(False)
        self.coh_box.setVisible(self.mode.currentData() == "cohesive")
        show_rows(self._form, [self.pitch], self.pitch_mode.currentData() == "given")
        shrink(self)
        try:
            ang = self.angles()
            t = self.thickness_of(self.base.currentData(), self.axis.currentData()) if self.base.count() else 0.0
        except (ValueError, KeyError, StopIteration) as exc:
            self.info.setText(f"<span style='color:#b00'>⚠ {exc}</span>")
            return
        self._t = t
        pitch = t
        msg = ""
        if self.pitch_mode.currentData() == "given":
            try:
                pitch = self.pitch.value()
            except ValueError:
                pitch = t
            if pitch < t * (1 - 1e-6):
                msg = "<br><span style='color:#b00'>⚠ distance smaller than the ply thickness</span>"
            elif pitch > t * (1 + 1e-6):
                msg = (f"<br>gap between plies {(pitch - t) * 1e3:.4g} mm"
                       + (" — <span style='color:#b00'>⚠ with a single part, the plies would not be bonded: "
                          "choose Tie or contact</span>" if self.mode.currentData() == "merge" else ""))
        self.info.setText(f"{len(ang)} plies: [{' / '.join(f'{a:g}' for a in ang)}]<br>"
                          f"ply thickness {t * 1e3:.4g} mm, pitch {pitch * 1e3:.4g} mm, laminate "
                          f"{((len(ang) - 1) * pitch + t) * 1e3:.4g} mm along {self.axis.currentData().upper()}" + msg)

    def result(self) -> dict:
        """Laminate settings dict (ValueError on invalid input)."""
        if not self.base.count():
            raise ValueError("no part to stack")
        name = self.name.text().strip()
        if not name or "." in name:
            raise ValueError("laminate name empty or containing a dot")
        mu = self.mu.value()
        if mu < 0:
            raise ValueError("negative friction")
        pitch = None
        t = getattr(self, "_t", 0.0) or 0.0
        if self.pitch_mode.currentData() == "given":
            pitch = self.pitch.value()
            if pitch <= 0 or (t and pitch < t * (1 - 1e-6)):
                raise ValueError("stacking distance smaller than the ply thickness (interpenetrating plies)")
            if self.mode.currentData() == "merge" and t and pitch > t * (1 + 1e-6):
                raise ValueError("spaced plies: choose separate parts linked by Tie or by contact")
        coh = self.coh.values() if self.mode.currentData() == "cohesive" else None
        return {"cohesive": coh, "base": self.base.currentData(), "name": name, "axis": self.axis.currentData(),
                "zero": self.zero.currentData(), "angles": self.angles(), "mode": self.mode.currentData(),
                "mu": mu, "replace": self.replace.isChecked(), "pitch": pitch, "frame": self.frame.currentData(),
                "gap": max(0.0, (pitch or t) - t), "thickness": t,
                "aligned": self.aligned.isChecked() and self.mode.currentData() != "merge"}

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.result()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


class AxiConvertDialog(QtWidgets.QDialog):
    """Options of the conversion of a 3D case into a 2D axisymmetric case."""

    def __init__(self, parent=None):
        """Axis (X, Y, Z or a vector), point of the axis, element size of the sections."""
        super().__init__(parent)
        self.setWindowTitle("Convert to 2D axisymmetric")
        f = QtWidgets.QFormLayout(self)
        f.addRow(QtWidgets.QLabel(
            "Each part becomes the profile of its section by a meridian half-plane (a sketch revolved about this\n"
            "axis: its own profile). x = radius, y = coordinate along the axis. A model covering a sector of angle D\n"
            "(symmetry planes containing the axis) gives a full 360° body: concentrated forces × 2π / D; the\n"
            "energies, forces and reactions of the result are those of the full body."))
        self.axis = QtWidgets.QComboBox()
        for k in ("X", "Y", "Z", "Vector…"):
            self.axis.addItem(k, k.lower() if len(k) == 1 else "vec")
        self.axis.setCurrentIndex(2)
        f.addRow("Axis of revolution", self.axis)
        self.vec = [FloatEdit(v, n) for v, n in ((0.0, "ax"), (0.0, "ay"), (1.0, "az"))]
        self.org = [FloatEdit(0.0, n) for n in ("x0", "y0", "z0")]
        for lab, eds in (("Direction (vector)", self.vec), ("Point of the axis (m)", self.org)):
            w = QtWidgets.QWidget(); h = QtWidgets.QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0)
            for e in eds:
                h.addWidget(e)
            f.addRow(lab, w)
            if eds is self.vec:
                self._vec_w = w
        self.auto = QtWidgets.QCheckBox("Locate the axis from the geometry")
        self.auto.setChecked(True)
        self.auto.setToolTip("Point of the axis = centre of the model in the plane normal to the axis (model all\n"
                             "around the axis), or vertex of the sector (sector model). Untick to give the point.")
        f.insertRow(f.rowCount() - 1, "", self.auto)
        self.noov = QtWidgets.QCheckBox("Remove the overlaps between the sections of the parts")
        self.noov.setChecked(True)
        self.noov.setToolTip("Sections of neighbouring parts overlapping (faceting of the 3D surfaces, interference\n"
                             "in the geometry): the larger part keeps its boundary, the smaller loses the common\n"
                             "region, so that both touch along a common boundary.")
        f.insertRow(f.rowCount() - 1, "", self.noov)
        self.size = FloatEdit(0.0, "element size")
        self.size.setToolTip("Element size of the free meshes of the sections (0: median edge of each 3D part).\n"
                             "Parts made of a sketch revolved about the axis keep their own mesh settings.")
        f.addRow("Element size (m, 0 = auto)", self.size)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self._form = f
        self.axis.currentIndexChanged.connect(lambda *_: self._vec_w.setEnabled(self.axis.currentData() == "vec"))
        self._vec_w.setEnabled(False)
        for e in self.org:
            e.setEnabled(False)
        self.auto.toggled.connect(lambda on: [e.setEnabled(not on) for e in self.org])

    def values(self):
        """(axis "x" | "y" | "z" or vector, point of the axis, element size)."""
        ax = self.axis.currentData()
        if ax == "vec":
            ax = [e.value() for e in self.vec]
        return ax, (None if self.auto.isChecked() else [e.value() for e in self.org]), self.size.value()

    def remove_overlaps(self):
        """Overlaps between the sections to be removed."""
        return self.noov.isChecked()


class ImportDialog(QtWidgets.QDialog):
    """Import options of mesh files."""

    def __init__(self, paths, parent=None):
        """Dialog for the files paths (merge, scale, CAD mesh size, imported data)."""
        super().__init__(parent)
        self.setWindowTitle("Import meshes")
        f = QtWidgets.QFormLayout(self)
        lst = QtWidgets.QPlainTextEdit("\n".join(str(p) for p in paths))
        lst.setReadOnly(True); lst.setMaximumHeight(100)
        f.addRow("Files", lst)
        self.separate = QtWidgets.QRadioButton("One part per file, per .inp instance and per CAD volume")
        self.merge = QtWidgets.QRadioButton("Merge all meshes into a single part")
        self.separate.setChecked(True)
        f.addRow(self.separate)
        f.addRow(self.merge)
        self.with_int = QtWidgets.QCheckBox("Import the .inp interactions (*Tie, *Contact Pair, general contact, "
                                            "cohesive interfaces)")
        self.with_int.setChecked(True)
        self.with_int.setToolTip("Surfaces mapped to the parts carrying them; properties converted to SI\n"
                                 "(factor 0.001: mm-t-s-MPa units assumed). No effect in 'merge' mode.")
        f.addRow(self.with_int)
        self.with_bc = QtWidgets.QCheckBox("Import boundary conditions (*Boundary), initial conditions "
                                           "(velocity, temperature) and loads (*Cload, *Dsload, *Dload)")
        self.with_bc.setChecked(True)
        self.with_bc.setToolTip("ENCASTRE, PINNED, X/Y/ZSYMM, X/Y/ZASYMM, fixed DOFs, prescribed velocities;\n"
                                "nodal forces and pressures with their amplitudes (TABULAR).\n"
                                "No effect in 'merge' mode.")
        f.addRow(self.with_bc)
        self.with_mat = QtWidgets.QCheckBox("Import compatible materials (*Material; *User Material -> VUMAT "
                                            "to be completed)")
        self.with_mat.setChecked(True)
        self.with_mat.setToolTip("Isotropic / orthotropic / hyperelastic elasticity, tabular or Johnson-Cook plasticity,\n"
                                 "rate, softening, Us-Up EOS, Johnson-Cook / ductile / Hashin / MAXPS failure.\n"
                                 "A material with the same name already in the case is kept.")
        f.addRow(self.with_mat)
        self.scale = FloatEdit(1.0, "scale factor")
        f.addRow("Scale factor → m", self.scale)
        f.addRow(QtWidgets.QLabel("E.g.: 0.001 if .inp / .npz meshes are in mm.\n"
                                  "CAD files are converted to metres automatically."))
        self.mesh_size = FloatEdit(1e-3, "mesh size")
        f.addRow("CAD mesh size (m)", self.mesh_size)
        self.cad_elem = QtWidgets.QComboBox()
        self.cad_elem.addItem("C3D4 (free tetrahedra)", "C3D4")
        self.cad_elem.addItem("C3D8R (free hexahedra: 4 per tetrahedron)", "C3D8R")
        self.cad_elem.addItem("C3D8R + C3D4 hybrid (auto)", "hybrid")
        f.addRow("CAD elements", self.cad_elem)
        f.addRow(QtWidgets.QLabel("CAD (STEP / IGES / BREP): free meshing with Gmsh (shape healing and other\n"
                                  "algorithms tried if it fails); 'merge' produces a conforming mesh between volumes."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)


_MAT_HELP = {"elasticity": "elasticity", "hardening": "plasticity", "rate": "rate_temp", "softening": "rate_temp",
             "network": "network",
             "heating": "rate_temp", "eos": "eos", "failure": "failure", "damage": "failure"}


def _help_btn(widget, anchor, tip="Help on this module"):
    """Round "?" button opening the help of the main window at the section anchor."""
    from .helpdoc import help_button

    def open_(a):
        main = None
        for w in QtWidgets.QApplication.topLevelWidgets():
            if hasattr(w, "show_help"):
                main = w
                break
        if main is not None:
            main.show_help(a, widget.window())
    return help_button(open_, anchor, tip)


class MaterialEditor(QtWidgets.QWidget):
    """Editor of a modular law: family (metal, polymer...), rho, T0 and one model per category.
    The models offered depend on the family (materials.FAMILIES); the forms are generated automatically from the
    registry materials.CATEGORIES.
    """

    def __init__(self, parent=None):
        """Editor initialised with the default material."""
        super().__init__(parent)
        self.spec = matlib.default_material()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        f = QtWidgets.QFormLayout()
        self.family = QtWidgets.QComboBox()
        for key, (label, _) in matlib.FAMILIES.items():
            self.family.addItem(label, key)
        self.rho = FloatEdit(7800.0, "density")
        self.T0 = FloatEdit(293.0, "initial temperature")
        self.description = QtWidgets.QLineEdit()
        self.description.setPlaceholderText("source, grade, notes… (optional)")
        f.addRow("Family", self.family)
        f.addRow("Density ρ (kg/m³)", self.rho)
        f.addRow("Initial temperature T0 (K)", self.T0)
        f.addRow("Description", self.description)
        lay.addLayout(f)
        self.test_btn = QtWidgets.QPushButton("Test on 1 element (tension / compression / shear…) vs theory")
        self.test_btn.setToolTip(
            "Single-element tests of the selected models (one C3D8R run by the solver) at several strain rates /\n"
            "temperatures over a strain range representative of the family, compared with the theoretical\n"
            "curves: validation of the implemented models and of the parameters.")
        self.test_btn.clicked.connect(lambda *_: self._model_test())
        lay.addWidget(self.test_btn)
        self.cat_widgets = {}
        for cat, (_, label, models) in matlib.CATEGORIES.items():
            box = QtWidgets.QGroupBox(label)
            bl = QtWidgets.QVBoxLayout(box)
            combo = QtWidgets.QComboBox()
            crow = QtWidgets.QHBoxLayout()
            crow.addWidget(combo, 1)
            crow.addWidget(_help_btn(self, _MAT_HELP.get(cat, "materials")))
            bl.addLayout(crow)
            host = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(host)
            form.setContentsMargins(0, 0, 0, 0)
            bl.addWidget(host)
            lay.addWidget(box)
            self.cat_widgets[cat] = {"combo": combo, "form": form, "fields": {}, "box": box}
            combo.currentIndexChanged.connect(lambda *_, c=cat: self._model_changed(c))
            if cat == "softening":                  # box: full expression of sigma_y (user validation)
                self.flow_formula = QtWidgets.QLabel()
                self.flow_formula.setTextFormat(QtCore.Qt.RichText)
                self.flow_formula.setWordWrap(True)
                self.flow_formula.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                lay.addWidget(self.flow_formula)
        self._build_vumat_box(lay)
        lay.addStretch()
        self.family.currentIndexChanged.connect(self._family_changed)
        self.set_spec(self.spec)

    # --- user material (VUMAT) -------------------------------------------------
    def _build_vumat_box(self, lay):
        """Build the box of the user material (VUMAT file, PROPS, SDVs, options)."""
        box = QtWidgets.QGroupBox("User material — VUMAT")
        f = QtWidgets.QFormLayout(box)
        f.addRow(_help_btn(self, "vumat"))
        row = QtWidgets.QHBoxLayout()
        self.vu_file = QtWidgets.QLineEdit()
        self.vu_file.setPlaceholderText(".for / .f / .f90 file containing 'subroutine vumat'")
        b = QtWidgets.QPushButton("…"); b.setFixedWidth(30); b.clicked.connect(lambda *_: self._vu_browse())
        b2 = QtWidgets.QPushButton("Scan"); b2.clicked.connect(lambda *_: self._vu_scan())
        row.addWidget(self.vu_file, 1); row.addWidget(b); row.addWidget(b2)
        f.addRow("VUMAT file", row)
        row = QtWidgets.QHBoxLayout()
        self.vu_deg = QtWidgets.QLineEdit()
        self.vu_deg.setPlaceholderText("optional: file containing 'subroutine vudegrade' (if not in the VUMAT file)")
        self.vu_deg.setToolTip(
            "Phase-field damage with 'user' degradation (Part window): the solver solves the non-local damage d\n"
            "and calls\n"
            "    subroutine vudegrade(nblock, ndir, nshr, nstatev, nprops, cmname, props, dmg,\n"
            "                         stressEff, stateNew, stressNew, gHg)\n"
            "dmg(nblock) = d, stressEff(nblock, 6) = effective stress returned by the VUMAT, stateNew = SDVs\n"
            "of the step (read only); return the degraded stress in stressNew and the hourglass degradation\n"
            "factor in gHg (leave < 0 for (1-d)²). Same frame and units as the VUMAT. It may be written in\n"
            "the VUMAT file itself or in this separate file. d is also passed to the VUMAT as fieldNew(:, 1).")
        b = QtWidgets.QPushButton("…"); b.setFixedWidth(30); b.clicked.connect(lambda *_: self._vu_deg_browse())
        row.addWidget(self.vu_deg, 1); row.addWidget(b)
        f.addRow("Phase-field degradation file", row)
        self.vu_units = QtWidgets.QComboBox()
        for k, (_, lab) in matlib.VUMAT_UNITS.items():
            self.vu_units.addItem(lab, k)
        self.vu_units.setToolTip("Units in which the VUMAT and its PROPS are written. The Cobra model stays in SI:\n"
                                 "coordinates, charLength, stresses, density and energies are converted on entry\n"
                                 "and on exit of the VUMAT (strains, time and temperatures unchanged).")
        f.addRow("Units of the VUMAT and PROPS", self.vu_units)
        self.vu_E = FloatEdit(210e9, "Young's modulus"); self.vu_nu = FloatEdit(0.3, "Poisson's ratio")
        f.addRow("E for the time step / hourglass (Pa, always SI)", self.vu_E)
        f.addRow("ν for the time step / hourglass", self.vu_nu)
        self._build_ortho_ref(f)
        self.vu_nsdv = QtWidgets.QSpinBox(); self.vu_nsdv.setRange(0, 10000)
        self.vu_del = QtWidgets.QSpinBox(); self.vu_del.setRange(0, 10000)
        self.vu_peeq = QtWidgets.QSpinBox(); self.vu_peeq.setRange(0, 10000)
        self.vu_dmg = QtWidgets.QSpinBox(); self.vu_dmg.setRange(0, 10000)
        f.addRow("Number of state variables NSTATEV (SDV)", self.vu_nsdv)
        f.addRow("SDV driving erosion (0 = none; element deleted when it equals 0)", self.vu_del)
        f.addRow("SDV shown as PEEQ (0 = none)", self.vu_peeq)
        f.addRow("SDV shown as damage (0 = none)", self.vu_dmg)
        self.vu_save = QtWidgets.QCheckBox("Local variables persist between calls (implicit SAVE, initialised to 0)")
        self.vu_save.setToolTip(
            "Tick if the VUMAT reuses LOCAL variables from one increment to the next (arrays of\n"
            "averages, sums…) without SAVE, COMMON or SDV: without this option they are recreated at each\n"
            "call with undefined content (possible NaN). VUMAT calls are then made\n"
            "serially (slower). Storing these quantities in SDVs is still the best option.")
        f.addRow(self.vu_save)
        self.vu_debug = QtWidgets.QCheckBox("Debug build: report the source line of the faulty operation (slower)")
        self.vu_debug.setToolTip(
            "Compiles the VUMAT without optimisation, with line information and array bounds checking, and traps\n"
            "invalid operations (NaN: sqrt/log of a negative number, 0/0...) and divisions by zero inside the VUMAT\n"
            "(not during the initialisation call). The job then stops at the first faulty operation and the log\n"
            "gives the file and line number, or the SDV index written out of bounds (stateNew(k, n) with\n"
            "n > NSTATEV). For debugging only: the VUMAT runs several times slower.")
        f.addRow(self.vu_debug)
        self.vu_init = QtWidgets.QComboBox()
        for k, (_, lab) in matlib.VUMAT_INIT_CALL.items():
            self.vu_init.addItem(lab, k)
        self.vu_init.setToolTip(
            "Before the first increment, Cobra calls the VUMAT once at t = 0 with a small fictitious\n"
            "strain (F = U = I + strainInc) and an estimated dt; its stresses are always ignored.\n"
            "• keep: the SDVs written during this call are kept (non-finite ones reset to 0);\n"
            "• discard: they are thrown away, the first real increment receives the initial SDVs (0 or the\n"
            "  initial values) — use it when the stepTime = 0 branch fills SDVs that must not survive\n"
            "  (eigenvectors / strain history of the fictitious strain, rates computed with dt...);\n"
            "• skip: no initialisation call at all.")
        f.addRow("Initialisation call (t = 0)", self.vu_init)
        row = QtWidgets.QHBoxLayout()
        self.vu_trace = QtWidgets.QSpinBox(); self.vu_trace.setRange(0, 2_000_000_000)
        self.vu_trace.setToolTip("Element number (as in the mesh / .inp) whose VUMAT inputs and outputs are written in\n"
                                 "full in the job log at the first calls (strainInc, stresses, F, U, SDVs…); 0 = none.\n"
                                 "Use it to compare with a reference solver on the element where the VUMAT complains.")
        self.vu_tcalls = QtWidgets.QSpinBox(); self.vu_tcalls.setRange(1, 100000); self.vu_tcalls.setValue(6)
        row.addWidget(self.vu_trace, 1); row.addWidget(QtWidgets.QLabel("calls")); row.addWidget(self.vu_tcalls)
        f.addRow("Trace element in the job log (0 = off)", row)
        self.vu_props = QtWidgets.QPlainTextEdit()
        self.vu_props.setMinimumHeight(180)
        self.vu_props.setPlaceholderText("PROPS in order: one value per line (or pasted from a spreadsheet);"
                                         " text after '!' ignored")
        f.addRow("PROPS (props(1), props(2), …)", self.vu_props)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Check PROPS"); b.clicked.connect(lambda *_: self._vu_check())
        row.addWidget(b)
        b = QtWidgets.QPushButton("Test on one element (tension)"); b.clicked.connect(lambda *_: self._vu_test())
        row.addWidget(b); row.addStretch()
        f.addRow(row)
        self.vu_info = QtWidgets.QLabel()
        self.vu_info.setWordWrap(True)
        f.addRow(self.vu_info)
        f.addRow(QtWidgets.QLabel("The VUMAT is compiled with the solver when the job starts (same compiler "
                                  "as build/,\nresult in build_vumat/). cmname = material name in upper case "
                                  "without accents."))
        self.vumat_box = box
        lay.addWidget(box)

    def _build_ortho_ref(self, f):
        """Optional orthotropic reference stiffness of the VUMAT: replaces E, nu for the critical time step, the
        enhanced hourglass (formulated in the material axes) and the tangent stiffness per direction.
        """
        self.vu_or_on = QtWidgets.QCheckBox("Orthotropic reference stiffness (material axes) — replaces E, ν above")
        self.vu_or_on.setToolTip(
            "For an anisotropic VUMAT (composite ply, transversely isotropic material...). The solver then uses\n"
            "the true stiffness instead of the isotropic E, ν:\n"
            " - critical time step from the largest wave modulus over all directions (Christoffel);\n"
            " - enhanced hourglass written in the material axes (bending with E1/E2/E3, warping with\n"
            "   G12/G13/G23) — an isotropic E, ν over-stiffens or under-stiffens the hourglass modes of plies;\n"
            " - 'tangent' hourglass option: tangent ratio measured per material direction.\n"
            "Moduli in Pa (SI) whatever the units of the VUMAT. Material axes = *Orientation / ply axes\n"
            "(global axes if none).")
        f.addRow(self.vu_or_on)
        w = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(w); g.setContentsMargins(0, 0, 0, 0)
        self.vu_or = {}
        defaults = {"E1": 140e9, "E2": 10e9, "E3": 10e9, "nu12": 0.3, "nu13": 0.3, "nu23": 0.45,
                    "G12": 5e9, "G13": 5e9, "G23": 3.5e9}
        for i, (k, lab) in enumerate(zip(matlib.ORTHO_REF_KEYS, matlib.ORTHO_REF_LABELS)):
            e = FloatEdit(defaults[k], lab)
            self.vu_or[k] = e
            g.addWidget(QtWidgets.QLabel(lab), i // 3, 2 * (i % 3))
            g.addWidget(e, i // 3, 2 * (i % 3) + 1)
        row = QtWidgets.QHBoxLayout()
        self.vu_or_idx = QtWidgets.QLineEdit("1, 2, 3, 4, 5, 6, 7, 8, 9")
        self.vu_or_idx.setToolTip("Indices (from 1) of E1, E2, E3, ν12, ν13, ν23, G12, G13, G23 in the PROPS list;\n"
                                  "moduli converted to Pa according to the units of the VUMAT")
        b = QtWidgets.QPushButton("Fill from PROPS"); b.clicked.connect(lambda *_: self._vu_or_fill())
        row.addWidget(QtWidgets.QLabel("PROPS indices")); row.addWidget(self.vu_or_idx, 1); row.addWidget(b)
        g.addLayout(row, 3, 0, 1, 6)
        self.vu_or_w = w
        f.addRow(w)
        self.vu_or_on.toggled.connect(lambda on: (self.vu_or_w.setVisible(bool(on)), shrink(self)))
        self.vu_or_w.setVisible(False)

    def _vu_or_fill(self):
        """Fill the orthotropic constants from the PROPS indices entered."""
        try:
            idx = [int(x) for x in self.vu_or_idx.text().replace(";", ",").replace(" ", ",").split(",") if x.strip()]
            o = matlib.ortho_from_props(self._vu_values(), idx, self.vu_units.currentData() or "SI")
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Orthotropic reference stiffness", str(exc))
            return
        for k, e in self.vu_or.items():
            e.setValue(o[k])
        self.vu_or_on.setChecked(True)

    def _vu_or_spec(self):
        """Orthotropic reference stiffness dict, or None if unchecked."""
        if not self.vu_or_on.isChecked():
            return None
        return {k: e.value() for k, e in self.vu_or.items()}

    def _vu_browse(self):
        """Choose the VUMAT source file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "VUMAT file", "",
                                                        "Fortran (*.for *.f *.f90 *.f77 *.FOR *.F);;All (*)")
        if path:
            self.vu_file.setText(path)
            self._vu_scan()

    def _vu_deg_browse(self):
        """Choose the separate vudegrade file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "vudegrade file", "",
                                                        "Fortran (*.for *.f *.f90 *.f77 *.FOR *.F);;All (*)")
        if path:
            self.vu_deg.setText(path)

    def _vu_scan(self):
        """Scan the VUMAT source: NPROPS / NSTATEV, names of the PROPS, commented template of the values."""
        from .. import vumat as vu
        path = self.vu_file.text().strip()
        try:
            info = vu.scan(path, self._vu_values(strict=False))
        except OSError as exc:
            self.vu_info.setText(f"<span style='color:#b00'>{exc}</span>"); return
        if not info["has_vumat"]:
            self.vu_info.setText("<span style='color:#b00'>no 'subroutine vumat' in this file</span>")
            return
        if self.vu_nsdv.value() < info["nstatev"]:
            self.vu_nsdv.setValue(info["nstatev"])
        vals = self._vu_values(strict=False)
        lines = [ln for ln in self.vu_props.toPlainText().splitlines() if ln.strip()]
        # comments "! props(i) name" of the template updated (the names of computed indices depend on the
        # values: ev(2), pp(2)... once the number of points is entered)
        n = 0
        for k, ln in enumerate(lines):
            body = ln.split("!")[0]
            nv = len(self._parse_values(body))
            if nv == 1 and re.search(r"!\s*props\(\d+\)", ln):
                lines[k] = (f"{body.rstrip():<6s} ! props({n + 1}) {info['names'].get(n + 1, '')}").rstrip()
            n += nv
        for i in range(len(vals) + 1, info["nprops"] + 1):     # commented template of the missing PROPS
            lines.append(f"0.0    ! props({i}) {info['names'].get(i, '')}".rstrip())
        self.vu_props.setPlainText("\n".join(lines))
        msg = (f"File scanned: props(1..{info['nprops']}) used, SDV up to "
               f"{info['nstatev']}; {len(info['names'])} named properties.")
        dyn = [d for d in info.get("dynamic", []) if not d.get("all")]
        if dyn:
            msg += "<br>Computed indices (evaluated with the values entered):<br>&nbsp;• " + "<br>&nbsp;• ".join(
                html_escape(x) for x in vu.describe_dynamic({"dynamic": dyn}))
            dep = sorted({k for d in dyn for k in d["depends"]})
            if dep:
                msg += ("<br><i>The number of PROPS depends on " + ", ".join(f"props({k})" for k in dep)
                        + ": enter these values, then Scan again.</i>")
        for o in info.get("overflow", []):
            msg += f"<br><span style='color:#b00'>⚠ {html_escape(o)}</span>"
        self.vu_info.setText(msg)

    def _vu_values(self, strict=True):
        """PROPS values: cells separated by line feeds, tabs or semicolons (copy-paste from a spreadsheet); inside a
        cell, spaces (non-breaking ones included) are thousands separators if they leave a valid number
        ("2 100 000"), otherwise value separators ("200e9 0.3").
        """
        vals = []
        for line in self.vu_props.toPlainText().splitlines():
            vals += self._parse_values(line.split("!")[0], strict)
        return vals

    @staticmethod
    def _parse_values(line: str, strict: bool = False) -> list:
        """Numbers of one line of PROPS (see _vu_values); strict: ValueError on an invalid cell."""
        vals = []
        for cell in line.replace(";", "\t").split("\t"):
            cell = cell.strip()
            if not cell:
                continue
            compact = "".join(cell.split()).replace("\u202f", "")
            try:
                vals.append(parse_float(compact)); continue
            except ValueError:
                pass
            for tok in cell.split():
                try:
                    vals.append(parse_float(tok))
                except ValueError:
                    if strict:
                        raise ValueError(f"PROPS: unreadable value '{tok}'") from None
        return vals

    def _report(self, title, text):
        """Show a text report in a resizable dialog."""
        d = QtWidgets.QDialog(self)
        d.setWindowTitle(title)
        d.resize(760, 560)
        lay = QtWidgets.QVBoxLayout(d)
        t = QtWidgets.QPlainTextEdit(); t.setReadOnly(True)
        t.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        t.setPlainText(text)
        lay.addWidget(t)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(d.reject); bb.accepted.connect(d.accept)
        lay.addWidget(bb)
        self.last_report = text
        d.exec()

    def _vu_check(self):
        """Check the VUMAT settings against its source (indices, dynamic accesses, overflows)."""
        from .. import vumat as vu
        try:
            vals = self._vu_values()
            info = vu.scan(self.vu_file.text().strip(), vals)
        except (ValueError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "PROPS", str(exc)); return
        n = max(info["nprops"], len(vals))
        lines = [f"{len(vals)} value(s) read; the VUMAT reads props(1..{info['nprops']}).", ""]
        for i in range(1, n + 1):
            v = vals[i - 1] if i <= len(vals) else None
            flag = "   ← MISSING (equals 0)" if v is None else ("   ← zero" if v == 0 else "")
            if i > info["nprops"]:
                flag = "   (not read by the VUMAT)"
            name = info["names"].get(i, "")
            lines.append(f"props({i:3d})  {name:<10s} = {'' if v is None else f'{v:.8g}'}{flag}")
        dyn = vu.describe_dynamic(info)
        if dyn:
            lines += ["", "Computed indices (evaluated with these values):"] + [f"  • {x}" for x in dyn]
        for o in info.get("overflow", []):
            lines.append(f"  ⚠ {o}")
        self._report("PROPS check", "\n".join(lines))

    def _vu_test(self):
        """Run the single-element test of the VUMAT material and show the report."""
        from .. import vumat as vu
        try:
            spec = self.get_spec()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Test", str(exc)); return
        name = getattr(self, "current_name", None) or "VUMAT"
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            txt = vu.single_element_test(spec, name)
        except Exception as exc:  # noqa: BLE001
            txt = f"Test failed: {exc}"
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._report(f"Single-element test — {name}", txt)

    def current_family(self) -> str:
        """Current material family."""
        return self.family.currentData() or "metal"

    def _fill_combo(self, cat, selected):
        """Models allowed for the current family; returns the model actually chosen."""
        w = self.cat_widgets[cat]
        models = matlib.CATEGORIES[cat][2]
        allowed = matlib.allowed_models(self.current_family(), cat)
        w["combo"].blockSignals(True)
        w["combo"].clear()
        for key in allowed:
            w["combo"].addItem(models[key][1], key)
        if selected not in allowed:
            dflt = matlib.FAMILY_DEFAULTS.get(self.current_family(), {}).get(cat, matlib.DEFAULT_MODELS[cat])
            selected = dflt if dflt in allowed else allowed[0]
        w["combo"].setCurrentIndex(w["combo"].findData(selected))
        w["combo"].blockSignals(False)
        # category without any choice (only "none"): hidden
        w["box"].setVisible(not (len(allowed) == 1 and models[allowed[0]][0] == 0))
        return selected

    def _fill(self, cat, params):
        """Rebuild the parameter form of a category (values params, defaults otherwise)."""
        w = self.cat_widgets[cat]
        while w["form"].rowCount():
            w["form"].removeRow(0)
        w["fields"] = {}
        model = w["combo"].currentData()
        for key, lab, unit, default in matlib.model_params(cat, model):
            if unit == "choice":
                e = ChoiceEdit(matlib.CHOICES[key], params.get(key, default), lab)
                w["form"].addRow(lab, e)
                e.currentIndexChanged.connect(lambda *_: self._update_formula())
            elif unit == "table":
                flds = w["fields"]
                e = TableEdit(params.get(key, default), lab, cat, model,
                              context=lambda flds=flds, key=key: {k: f.value() for k, f in flds.items() if k != key})
                w["form"].addRow(QtWidgets.QLabel(lab))
                w["form"].addRow(e)
                e.textChanged.connect(lambda *_: self._update_formula())
            else:
                e = FloatEdit(params.get(key, default), lab)
                w["form"].addRow(f"{lab} ({unit})", e)
                if cat in ("hardening", "rate", "softening"):
                    e.textChanged.connect(lambda *_: self._update_formula())
            w["fields"][key] = e
        tables = [f for f in w["fields"].values() if isinstance(f, TableEdit)]
        for f in w["fields"].values():                   # measures of a table changed: its preview refreshed
            if isinstance(f, ChoiceEdit):
                for t in tables:
                    f.currentIndexChanged.connect(t.refresh)
        for t in tables:
            t.refresh()
        if cat in ("hardening", "rate", "softening"):
            self._update_formula()

    def _model_changed(self, cat):
        """Model of a category changed: form rebuilt."""
        self._fill(cat, {})
        self._sync_damage()

    def _update_formula(self):
        """sigma_y box: current models and values (hardening x rate x temperature, scope of R and Theta)."""
        lab = getattr(self, "flow_formula", None)
        if lab is None:
            return
        html = ""
        if self.current_family() != "user" and all(c in self.cat_widgets for c in matlib.CATEGORIES):
            try:
                html = matlib.flow_formula_html(self._collect())
            except Exception:                    # noqa: BLE001 (input in progress: invalid value)
                html = lab.text()
        lab.setText(html)
        lab.setVisible(bool(html))

    def _sync_damage(self):
        """Damage evolution: offered only with a failure criterion (which then becomes an initiation criterion, title
        of the "failure" box adapted).
        """
        w, fw = self.cat_widgets.get("damage"), self.cat_widgets.get("failure")
        if w is None or fw is None:
            return
        user = self.current_family() == "user"
        crit = fw["combo"].currentData() not in (None, "none", "max_strain")
        w["box"].setVisible(not user and crit)
        evo = crit and w["combo"].currentData() not in (None, "none")
        fw["box"].setTitle("Failure — damage INITIATION criterion (evolution law below, erosion at D = 1)"
                           if evo else matlib.CATEGORIES["failure"][1])

    def _model_test(self):
        """Open the single-element test window of the material."""
        try:
            spec = self.get_spec()
            matlib.validate(spec)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Test", str(exc)); return
        from .material_test import MaterialTestDialog
        MaterialTestDialog(spec, getattr(self, "current_name", None) or "material", self).exec()

    def _show_user(self):
        """Show the VUMAT box or the model boxes according to the family."""
        user = self.current_family() == "user"
        self.test_btn.setVisible(not user)
        self.vumat_box.setVisible(user)
        if user:
            for w in self.cat_widgets.values():
                w["box"].setVisible(False)
        self._sync_damage()
        self._update_formula()

    def _family_changed(self, *_):
        """Family changed: models filtered, boxes shown."""
        self._family_changed_cats()
        self._show_user()

    def _family_changed_cats(self, *_):
        """Models of each category filtered by the new family (entered values kept when the model stays)."""
        for cat, w in self.cat_widgets.items():
            old = w["combo"].currentData()
            params = {k: e.text() for k, e in w["fields"].items()}
            fd = matlib.FAMILY_DEFAULTS.get(self.current_family(), {}).get(cat)
            new = self._fill_combo(cat, fd if fd and old in ("isotropic", None) else old)
            if new == old:                   # model kept: entered values kept
                self._fill(cat, {})
                for k, txt in params.items():
                    if k in w["fields"]:
                        w["fields"][k].setText(txt)
            else:
                self._fill(cat, {})

    def set_spec(self, spec: dict):
        """Show the material spec in the editor."""
        self.spec = matlib.normalize(spec)
        self.family.blockSignals(True)
        self.family.setCurrentIndex(max(self.family.findData(self.spec.get("family", "metal")), 0))
        self.family.blockSignals(False)
        self.rho.setValue(self.spec["rho"])
        self.T0.setValue(self.spec["T0"])
        self.description.setText(self.spec.get("description", ""))
        for cat in self.cat_widgets:
            used = self._fill_combo(cat, self.spec[cat]["model"])
            self._fill(cat, self.spec[cat]["params"] if used == self.spec[cat]["model"] else {})
        v = self.spec.get("vumat", matlib.VUMAT_DEFAULTS)
        self.vu_units.setCurrentIndex(max(self.vu_units.findData(v.get("units", "SI")), 0))
        self.vu_file.setText(v["file"]); self.vu_E.setValue(v["E"]); self.vu_nu.setValue(v["nu"])
        self.vu_deg.setText(v.get("degrade_file", "") or "")
        self.vu_nsdv.setValue(int(v["nstatev"])); self.vu_del.setValue(int(v["delete_sdv"]))
        self.vu_peeq.setValue(int(v["peeq_sdv"])); self.vu_dmg.setValue(int(v["damage_sdv"]))
        self.vu_save.setChecked(bool(v.get("static_locals", False)))
        self.vu_debug.setChecked(bool(v.get("debug", False)))
        self.vu_init.setCurrentIndex(max(self.vu_init.findData(v.get("init_call", "keep")), 0))
        self.vu_trace.setValue(int(v.get("trace_elem", 0) or 0)); self.vu_tcalls.setValue(int(v.get("trace_calls", 6) or 6))
        self.vu_props.setPlainText("\n".join(f"{x:.10g}" for x in v["props"]))
        orf = v.get("ortho_ref")
        self.vu_or_on.setChecked(bool(orf))
        for k, e in self.vu_or.items():
            if orf and k in orf:
                e.setValue(orf[k])
        self.vu_info.setText("")
        self._show_user()

    def get_spec(self) -> dict:
        """Material spec from the editor (validated)."""
        spec = self._collect()
        matlib.validate(spec)
        return spec

    def _collect(self) -> dict:
        """Material spec from the widgets (not validated)."""
        spec = {"family": self.current_family(), "rho": self.rho.value(), "T0": self.T0.value()}
        if spec["family"] == "user":
            spec["vumat"] = {"file": self.vu_file.text().strip(), "units": self.vu_units.currentData() or "SI",
                             "E": self.vu_E.value(), "nu": self.vu_nu.value(),
                             "nstatev": self.vu_nsdv.value(), "delete_sdv": self.vu_del.value(),
                             "peeq_sdv": self.vu_peeq.value(), "damage_sdv": self.vu_dmg.value(),
                             "eps_max": 0.0, "props": self._vu_values(),
                             "static_locals": self.vu_save.isChecked(), "debug": self.vu_debug.isChecked(),
                             "init_call": self.vu_init.currentData() or "keep",
                             "trace_elem": self.vu_trace.value(), "trace_calls": self.vu_tcalls.value(),
                             "ortho_ref": self._vu_or_spec(), "degrade_file": self.vu_deg.text().strip()}
        for cat, w in self.cat_widgets.items():
            spec[cat] = {"model": w["combo"].currentData(),
                         "params": {k: e.value() for k, e in w["fields"].items()}}
        if spec.get("failure", {}).get("model") in ("none", "max_strain") and "damage" in spec:
            spec["damage"] = {"model": "none", "params": {}}       # no initiation criterion
        if self.description.text().strip():
            spec["description"] = self.description.text().strip()
        if self.spec.get("preset"):
            spec["preset"] = self.spec["preset"]
        return spec


class MaterialLibraryDialog(QtWidgets.QDialog):
    """Material library: presets (read-only) and persistent personal database, sorted by family. "Add to case"
    copies the chosen materials into the current case.
    """

    def __init__(self, parent=None):
        """Dialog of the library (tree of presets and personal materials, filter, actions)."""
        super().__init__(parent)
        from .. import matdb
        self.matdb = matdb
        self.setWindowTitle("Material library")
        self.resize(820, 560)
        lay = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(f"Personal library: {matdb.db_path()}")
        info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        info.setWordWrap(True)
        lay.addWidget(info)
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter by name…")
        self.filter.textChanged.connect(lambda *_: self.refresh())
        lay.addWidget(self.filter)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Material", "Origin", "Models"])
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setColumnWidth(0, 300)
        self.tree.setColumnWidth(1, 90)
        self.tree.itemDoubleClicked.connect(lambda *_: self.accept_selection())
        lay.addWidget(self.tree, 1)
        row = QtWidgets.QHBoxLayout()
        for txt, fn in [("Delete from library", self.delete_selected), ("Import a file…", self.import_db),
                        ("Export library…", self.export_db)]:
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda *_, f=fn: f()); row.addWidget(b)
        row.addStretch()
        self.add_btn = QtWidgets.QPushButton("Add to case")
        self.add_btn.setDefault(True)
        self.add_btn.clicked.connect(lambda *_: self.accept_selection())
        close = QtWidgets.QPushButton("Close"); close.clicked.connect(self.reject)
        row.addWidget(self.add_btn); row.addWidget(close)
        lay.addLayout(row)
        self.chosen = []                     # [(name, spec)] returned to the case
        self.refresh()

    def refresh(self):
        """Refill the tree (filter applied)."""
        self.tree.clear()
        flt = self.filter.text().strip().lower()
        groups = {}
        for key, (label, _) in matlib.FAMILIES.items():
            it = QtWidgets.QTreeWidgetItem([label, "", ""])
            f = it.font(0); f.setBold(True); it.setFont(0, f)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable)
            groups[key] = it
        for name, spec, builtin in self.matdb.all_materials():
            if flt and flt not in name.lower():
                continue
            fam = spec.get("family", "metal")
            child = QtWidgets.QTreeWidgetItem([name, "built-in" if builtin else "user",
                                               matlib.describe(spec)])
            child.setData(0, QtCore.Qt.ItemDataRole.UserRole, (name, builtin))
            tip = spec.get("description", "")
            if spec.get("source"):
                tip = (tip + "\n\n" if tip else "") + "Source: " + spec["source"]
            if tip:
                child.setToolTip(0, tip)
            groups.get(fam, groups["other"]).addChild(child)
        for it in groups.values():
            if it.childCount():
                self.tree.addTopLevelItem(it)
                it.setExpanded(True)

    def _selected(self):
        """[(name, built-in)] of the selected materials."""
        out = []
        for it in self.tree.selectedItems():
            d = it.data(0, QtCore.Qt.ItemDataRole.UserRole)
            if d:
                out.append(tuple(d))
        return out

    def accept_selection(self):
        """Return the selected materials to the case and close."""
        sel = self._selected()
        if not sel:
            return
        self.chosen = [(name, self.matdb.get(name)) for name, _ in sel]
        self.accept()

    def delete_selected(self):
        """Delete the selected personal materials (after confirmation)."""
        sel = [n for n, builtin in self._selected() if not builtin]
        if not sel:
            QtWidgets.QMessageBox.information(self, "Library",
                                              "Only user materials can be deleted.")
            return
        r = QtWidgets.QMessageBox.question(self, "Library",
                                           "Permanently delete from the library:\n" + "\n".join(sel))
        if r != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        for n in sel:
            self.matdb.delete_material(n)
        self.refresh()

    def import_db(self):
        """Import materials from a JSON file into the personal database."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import materials", "",
                                                        "Cobra materials (*.json)")
        if not path:
            return
        try:
            n, skipped = self.matdb.import_file(path)
        except (OSError, ValueError, KeyError) as exc:
            QtWidgets.QMessageBox.critical(self, "Import", str(exc)); return
        msg = f"{n} material(s) imported."
        if skipped:
            msg += "\nSkipped (name already used): " + ", ".join(skipped)
        QtWidgets.QMessageBox.information(self, "Import", msg)
        self.refresh()

    def export_db(self):
        """Export the personal database to a JSON file."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export library", "materiaux_cobra.json",
                                                        "Cobra materials (*.json)")
        if not path:
            return
        sel = [n for n, builtin in self._selected() if not builtin]
        n = self.matdb.export_file(path, names=sel or None)
        QtWidgets.QMessageBox.information(self, "Export", f"{n} material(s) exported to {path}")


def hline():
    """Horizontal separator line."""
    f = QtWidgets.QFrame()
    f.setFrameShape(QtWidgets.QFrame.Shape.HLine)
    f.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
    return f


def no_edit_table(headers, multi=False):
    """Read-only table with the given headers (multi: extended selection)."""
    t = QtWidgets.QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection if multi
                       else QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setVisible(False)
    return t


def table_item(text, color=None):
    """Table item with an optional background colour (readable text colour)."""
    it = QtWidgets.QTableWidgetItem(str(text))
    if color is not None:
        it.setBackground(QtGui.QColor(color))
        it.setForeground(QtGui.QColor("black"))     # readable on a coloured background, in day as in night mode
    it.setFlags(it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
    return it


# --------------------------------------------------------------------------
# Loads and amplitudes
# --------------------------------------------------------------------------
class AmplitudeDialog(QtWidgets.QDialog):
    """Time amplitude: time / amplitude table (pasted from a spreadsheet or imported from a CSV) or analytic
    function of t.
    """

    def __init__(self, item, t_end, parent=None):
        """Dialog for the amplitude item; t_end: end time (preview)."""
        super().__init__(parent)
        from .. import loads as ldlib
        self.ldlib = ldlib
        self.t_end = float(t_end)
        self.setWindowTitle("Amplitude")
        self.setMinimumWidth(520)
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(item.get("name", ""))
        f.addRow("Name", self.name)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Time / amplitude table (spreadsheet, CSV)", "table")
        self.kind.addItem("Function of t", "expression")
        self.kind.setCurrentIndex(max(self.kind.findData(item.get("type", "table")), 0))
        f.addRow("Definition", self.kind)
        self.stack = QtWidgets.QStackedWidget()
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(QtWidgets.QLabel("Two columns: time (s) and amplitude. Copy-paste from Excel / "
                                     "LibreOffice (Ctrl+V)\nor import a CSV; separators tab, ; , "
                                     "or space; decimal comma accepted."))
        self.table = QtWidgets.QPlainTextEdit()
        self.table.setMinimumHeight(160)
        data = item.get("data") or [[0.0, 0.0], [self.t_end * 0.1, 1.0], [self.t_end, 1.0]]
        self.table.setPlainText("\n".join(f"{t:.6g}\t{a:.6g}" for t, a in data))
        v.addWidget(self.table)
        b = QtWidgets.QPushButton("Import a CSV / text file…")
        b.clicked.connect(lambda *_: self._import())
        v.addWidget(b)
        self.stack.addWidget(w)
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(0, 0, 0, 0)
        self.expr = QtWidgets.QLineEdit(item.get("expr", "smooth(t, 0, 1e-5)"))
        v.addWidget(self.expr)
        help_ = QtWidgets.QLabel(
            "Variable <b>t</b> (s). Functions: sin, cos, tan, exp, log, sqrt, abs, tanh, minimum, maximum, "
            "where, pi.<br>Shortcuts: <b>step</b>(t, t0) step, <b>ramp</b>(t, t0, t1) ramp, "
            "<b>smooth</b>(t, t0, t1) smooth ramp, <b>tri</b>(t, t0, t1, t2) triangle.<br>"
            "E.g.: <code>smooth(t, 0, 5e-6)*sin(2*pi*2e5*t)</code> — sampled on 2001 points "
            "from 0 to the end time.")
        help_.setWordWrap(True)
        v.addWidget(help_)
        self.stack.addWidget(w)
        f.addRow(self.stack)
        self.preview = QtWidgets.QLabel()
        self.preview.setWordWrap(True)
        b = QtWidgets.QPushButton("Check")
        b.clicked.connect(lambda *_: self._check())
        row = QtWidgets.QHBoxLayout(); row.addWidget(b); row.addWidget(self.preview, 1)
        f.addRow(row)
        self.kind.currentIndexChanged.connect(lambda *_: self.stack.setCurrentIndex(self.kind.currentIndex()))
        self.stack.setCurrentIndex(self.kind.currentIndex())
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _import(self):
        """Import a table from a CSV / text file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Amplitude table", "",
                                                        "Tables (*.csv *.txt *.dat *.tsv);;All (*)")
        if not path:
            return
        try:
            from pathlib import Path
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            d = self.ldlib.parse_table(text)
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Import", str(exc)); return
        self.table.setPlainText("\n".join(f"{t:.9g}\t{a:.9g}" for t, a in d))
        self._check()

    def item(self) -> dict:
        """Amplitude dict from the widgets (ValueError on invalid input)."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("empty amplitude name")
        if self.kind.currentData() == "table":
            d = self.ldlib.parse_table(self.table.toPlainText())
            it = {"name": name, "type": "table", "data": d.tolist()}
        else:
            it = {"name": name, "type": "expression", "expr": self.expr.text().strip()}
        self.ldlib.amplitude_table(it, self.t_end)       # validation
        return it

    def _check(self):
        """Check the amplitude and show its preview / error."""
        try:
            it = self.item()
            t, a = self.ldlib.amplitude_table(it, self.t_end)
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError) as exc:
            self.preview.setText(f"<span style='color:#b00'>{exc}</span>")
            return
        at_end = float(np.interp(self.t_end, t, a))
        self.preview.setText(f"{t.size} points from {t[0]:.3g} to {t[-1]:.3g} s; min {a.min():.4g}, "
                             f"max {a.max():.4g}, a(end time) = {at_end:.4g}")

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.item()
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


LOAD_TYPES = [("force", "Concentrated force"), ("moment", "Moment"), ("pressure", "Pressure"),
              ("traction", "Surface traction"), ("gravity", "Gravity")]
LOAD_LABELS = dict(LOAD_TYPES)


def default_load(kind, n, selection=None, surface=None):
    """Default load of the given kind (n: number for the name)."""
    sel = selection or {"type": "all"}
    srf = surface or {"type": "nodes", "selection": sel}
    name = f"{LOAD_LABELS.get(kind, 'Load')} {n}"
    if kind == "pressure":
        return {"name": name, "kind": "pressure", "value": 1e6, "surface": srf, "amplitude": ""}
    if kind == "traction":
        return {"name": name, "kind": "traction", "value": 1e6, "direction": [0.0, 0.0, -1.0], "surface": srf,
                "amplitude": ""}
    if kind == "moment":
        return {"name": name, "kind": "moment", "vector": [0.0, 0.0, 100.0], "selection": sel, "amplitude": ""}
    if kind == "gravity":
        return {"name": name, "kind": "gravity", "vector": [0.0, 0.0, -9.81], "selection": sel, "amplitude": ""}
    return {"name": name, "kind": "force", "vector": [0.0, 0.0, -1000.0], "distribution": "total",
            "selection": sel, "amplitude": ""}


class LoadDialog(QtWidgets.QDialog):
    """Load: concentrated force, moment, pressure, surface traction or gravity, with amplitude."""

    def __init__(self, item, ctx, amplitudes, parent=None):
        """Dialog for the load item; ctx: selection context; amplitudes: names offered."""
        super().__init__(parent)
        self.setWindowTitle("Load")
        self.setMinimumWidth(520)
        self.item0 = copy.deepcopy(item)
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(item.get("name", ""))
        f.addRow("Name", self.name)
        self.kind = QtWidgets.QComboBox()
        for k, lab in LOAD_TYPES:
            self.kind.addItem(lab, k)
        self.kind.setCurrentIndex(max(self.kind.findData(item.get("kind", "pressure")), 0))
        f.addRow("Type", self.kind)
        # surface (pressure, traction)
        self.p_host = QtWidgets.QWidget(); pf = QtWidgets.QFormLayout(self.p_host); pf.setContentsMargins(0, 0, 0, 0)
        self.p = FloatEdit(item.get("value", 1e6), "pressure")
        self.p_label = QtWidgets.QLabel("Pressure (Pa, > 0 = compression)")
        pf.addRow(self.p_label, self.p)
        d = item.get("direction", [0.0, 0.0, -1.0])
        self.tdir = [FloatEdit(d[i], f"d{c}") for i, c in enumerate("xyz")]
        row = QtWidgets.QHBoxLayout()
        for c, e in zip("xyz", self.tdir):
            row.addWidget(QtWidgets.QLabel(c)); row.addWidget(e)
        self.tdir_w = QtWidgets.QWidget(); self.tdir_w.setLayout(row); row.setContentsMargins(0, 0, 0, 0)
        self.tdir_label = QtWidgets.QLabel("Direction (vector, normalised)")
        pf.addRow(self.tdir_label, self.tdir_w)
        surf = item.get("surface", {"type": "nodes", "selection": item.get("selection", {"type": "all"})})
        self.surf_type = QtWidgets.QComboBox()
        if surf.get("type") == "seed" or "seed" in item:
            self.surf_type.addItem("Surface picked by click (angle propagation)", "seed")
        self.surf_type.addItem("Faces whose nodes are all in the selection", "nodes")
        self.surf_type.setCurrentIndex(max(self.surf_type.findData(surf.get("type", "nodes")), 0))
        self.seed = surf if surf.get("type") == "seed" else item.get("seed")
        self.angle = FloatEdit((self.seed or {}).get("angle", 30.0), "angle")
        pf.addRow("Surface", self.surf_type)
        pf.addRow("Propagation angle (°)", self.angle)
        # spatial amplitude: f(s, r) at the centre of each face (initial configuration)
        from ..loads import SPATIAL_MAPPINGS
        sp = item.get("spatial") or {}
        self.sp_map = QtWidgets.QComboBox()
        for k_, lab_ in SPATIAL_MAPPINGS.items():
            self.sp_map.addItem(lab_, k_)
        self.sp_map.setCurrentIndex(max(self.sp_map.findData(sp.get("mapping", "none")), 0))
        self.sp_map.setToolTip("Spatial amplitude: the load value is multiplied by f evaluated at the centre of each\n"
                               "face (initial configuration), in addition to the time amplitude a(t).")
        pf.addRow("Spatial amplitude", self.sp_map)
        o = sp.get("origin", [0.0, 0.0, 0.0]); dd = sp.get("direction", [1.0, 0.0, 0.0])
        self.sp_o = [FloatEdit(o[i], f"O{c}") for i, c in enumerate("xyz")]
        self.sp_d = [FloatEdit(dd[i], f"d{c}") for i, c in enumerate("xyz")]
        self.sp_rows = []
        for lab_, eds in (("Origin O (m)", self.sp_o), ("Direction d", self.sp_d)):
            row = QtWidgets.QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
            for c, e in zip("xyz", eds):
                row.addWidget(QtWidgets.QLabel(c)); row.addWidget(e)
            w_ = QtWidgets.QWidget(); w_.setLayout(row)
            pf.addRow(lab_, w_); self.sp_rows.append(w_)
        self.sp_expr = QtWidgets.QLineEdit(sp.get("expr", "exp(-r/5e-3)"))
        self.sp_expr.setToolTip("Formula of s, r (m) and x, y, z (m): exp, sin, cos, sqrt, abs, tanh, minimum,\n"
                                "maximum, where, step, ramp, smooth, tri, pi... Examples:\n"
                                "  exp(-r/5e-3)               exponential radial attenuation\n"
                                "  maximum(1 - s/0.02, 0)     linear decrease to 0 at 20 mm\n"
                                "  where(r < 3e-3, 1, 0)      disc of radius 3 mm\n"
                                "  exp(-(r/2e-3)**2)          Gaussian")
        pf.addRow("f(s, r, x, y, z) =", self.sp_expr)
        self.sp_rows.append(self.sp_expr)
        row = QtWidgets.QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
        self.sp_info = QtWidgets.QLabel("")
        self.sp_info.setWordWrap(True)
        if getattr(ctx, "spatial_preview", None):
            b_ = QtWidgets.QPushButton("Check / show on the model")
            b_.setToolTip("Evaluates f on the selected faces (range of the factor) and colours them in the view.")
            b_.clicked.connect(lambda *_: self._sp_preview(ctx))
            row.addWidget(b_)
        row.addWidget(self.sp_info, 1)
        w_ = QtWidgets.QWidget(); w_.setLayout(row)
        pf.addRow(w_); self.sp_rows.append(w_)
        self.sp_map.currentIndexChanged.connect(lambda *_: self._update())
        f.addRow(self.p_host)
        # vector (force, moment, gravity)
        self.f_host = QtWidgets.QWidget(); ff = QtWidgets.QFormLayout(self.f_host); ff.setContentsMargins(0, 0, 0, 0)
        v = item.get("vector", [0.0, 0.0, -1000.0])
        self.fv = [FloatEdit(v[i], f"F{c}") for i, c in enumerate("xyz")]
        row = QtWidgets.QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0)
        self.fv_labels = []
        for c, e in zip("xyz", self.fv):
            lb = QtWidgets.QLabel(f"F{c}"); self.fv_labels.append(lb)
            row.addWidget(lb); row.addWidget(e)
        self.vec_label = QtWidgets.QLabel("Force (N)")
        ff.addRow(self.vec_label, row)
        self.dist = QtWidgets.QComboBox()
        self.dist.addItem("Total force, shared equally between the nodes", "total")
        self.dist.addItem("Force applied to each node", "per_node")
        self.dist.setCurrentIndex(max(self.dist.findData(item.get("distribution", "total")), 0))
        self.dist_label = QtWidgets.QLabel("Distribution")
        ff.addRow(self.dist_label, self.dist)
        f.addRow(self.f_host)
        # nodes (force, moment, gravity, or surface by selection)
        self.sel = SelectionEditor(ctx)
        sel = item.get("selection") or surf.get("selection") or {"type": "all"}
        self.sel.set_selection(sel)
        self.sel_label = QtWidgets.QLabel("Nodes")
        f.addRow(self.sel_label, self.sel)
        # amplitude
        self.amp = QtWidgets.QComboBox()
        self.amp.addItem("(none: constant value)", "")
        for a in amplitudes:
            self.amp.addItem(a, a)
        self.amp.setCurrentIndex(max(self.amp.findData(item.get("amplitude", "")), 0))
        f.addRow("Amplitude a(t)", self.amp)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        f.addRow(self.note)
        self._last_kind = self.kind.currentData()
        self.kind.currentIndexChanged.connect(lambda *_: self._kind_changed())
        self.surf_type.currentIndexChanged.connect(lambda *_: self._update())
        self._update()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    NOTES = {
        "force": "Applied value = value × a(t). Fixed direction.",
        "moment": "Moment about the centre of the selected nodes, applied as a couple of nodal forces "
                  "(f = ω × r, zero resultant); fixed direction. The nodes must not be aligned "
                  "(solid elements have no rotational degree of freedom).",
        "pressure": "Applied value = value × a(t). Follower pressure (current normal); a face of an eroded "
                    "element is no longer loaded.",
        "traction": "Force per unit area along the given direction (fixed in space), × current face area "
                    "× a(t); a face of an eroded element is no longer loaded.",
        "gravity": "Body force: nodal mass × g × a(t) on the selected nodes (usually the whole model).",
    }

    def _kind_changed(self):
        """Kind changed: default vector and name adapted."""
        k = self.kind.currentData()
        defaults = {"force": [0.0, 0.0, -1000.0], "moment": [0.0, 0.0, 100.0], "gravity": [0.0, 0.0, -9.81]}
        old = self._last_kind
        if k in defaults and old in defaults and k != old:     # default values suited to the type
            cur = [e.value() for e in self.fv]
            if cur == defaults[old] or not any(cur):
                for e, x in zip(self.fv, defaults[k]):
                    e.setValue(x)
        nm = self.name.text().strip()
        if old in LOAD_LABELS and nm.startswith(LOAD_LABELS[old]):    # default name: follows the type
            self.name.setText(LOAD_LABELS[k] + nm[len(LOAD_LABELS[old]):])
        self._last_kind = k
        self._update()

    def _update(self):
        """Show the rows relevant to the kind of load."""
        k = self.kind.currentData()
        srf = k in ("pressure", "traction")
        self.p_host.setVisible(srf)
        self.f_host.setVisible(not srf)
        self.tdir_label.setVisible(k == "traction"); self.tdir_w.setVisible(k == "traction")
        self.p_label.setText("Pressure (Pa, > 0 = compression)" if k == "pressure" else "Traction magnitude (Pa)")
        self.vec_label.setText({"force": "Force (N)", "moment": "Moment (N·m)",
                                "gravity": "Acceleration g (m/s²)"}.get(k, ""))
        pre = {"force": "F", "moment": "M", "gravity": "g"}.get(k, "F")
        for c, lb in zip("xyz", self.fv_labels):
            lb.setText(pre + c)
        self.dist.setVisible(k == "force"); self.dist_label.setVisible(k == "force")
        seed = srf and self.surf_type.currentData() == "seed"
        self.angle.setEnabled(seed)
        self.sel.setVisible(not seed)
        self.sel_label.setVisible(not seed)
        self.sel_label.setText("Surface nodes" if srf else "Loaded nodes")
        mp = self.sp_map.currentData()
        for w_ in self.sp_rows:
            w_.setVisible(srf and mp != "none")
        pform = self.p_host.layout()
        for w_, on in ((self.sp_rows[0], mp != "none"), (self.sp_rows[1], mp in ("linear", "cylindrical"))):
            w_.setVisible(srf and on)
            lb_ = pform.labelForField(w_)
            if lb_ is not None:
                lb_.setVisible(srf and on)
        lb_ = pform.labelForField(self.sp_expr)
        if lb_ is not None:
            lb_.setVisible(srf and mp != "none")
        self.note.setText(self.NOTES.get(k, "") + (" Spatial amplitude: value × f(s, r) at the centre of each face."
                                                   if srf and mp != "none" else ""))

    def item(self) -> dict:
        """Load dict from the widgets (ValueError on invalid input)."""
        name = self.name.text().strip() or "Load"
        amp = self.amp.currentData() or ""
        k = self.kind.currentData()
        if k in ("pressure", "traction"):
            if self.surf_type.currentData() == "seed":
                ang = self.angle.value()
                if not 0 < ang <= 180:
                    raise ValueError("propagation angle expected in ]0, 180]")
                surf = dict(self.seed); surf["type"] = "seed"; surf["angle"] = ang
            else:
                surf = {"type": "nodes", "selection": self.sel.selection()}
            it = {"name": name, "kind": k, "value": self.p.value(), "surface": surf, "amplitude": amp}
            sp = self._spatial()
            if sp is not None:
                it["spatial"] = sp
            if k == "traction":
                d = [e.value() for e in self.tdir]
                if not any(d):
                    raise ValueError("zero traction direction")
                it["direction"] = d
            return it
        vec = [e.value() for e in self.fv]
        if not any(vec):
            raise ValueError(f"zero {LOAD_LABELS[k].lower()} vector")
        it = {"name": name, "kind": k, "vector": vec, "selection": self.sel.selection(), "amplitude": amp}
        if k == "force":
            it["distribution"] = self.dist.currentData()
        return it

    def _spatial(self):
        """Entered spatial amplitude (None: uniform); formula checked on a few points."""
        from ..loads import spatial_factors
        mp = self.sp_map.currentData()
        if mp == "none":
            return None
        sp = {"mapping": mp, "origin": [e.value() for e in self.sp_o], "expr": self.sp_expr.text().strip()}
        if mp in ("linear", "cylindrical"):
            sp["direction"] = [e.value() for e in self.sp_d]
        spatial_factors(sp, np.array([sp["origin"], np.add(sp["origin"], 1e-3)]))   # formula errors
        return sp

    def _sp_preview(self, ctx):
        """Preview of the spatial amplitude on the selected faces."""
        try:
            it = self.item()
            n, lo, hi = ctx.spatial_preview(it)
        except ValueError as exc:
            self.sp_info.setText(f"<span style='color:#d62728'>{exc}</span>")
            return
        self.sp_info.setText(f"{n} faces, factor f from {lo:.4g} to {hi:.4g}")

    def _accept(self, *_):
        """Validate (error message on invalid input)."""
        try:
            self.item()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


class SetDialog(_ItemDialog):
    """Set of nodes or elements defined by a node selection."""

    def __init__(self, item, ctx, parent=None):
        """Dialog for the set item (kind, element rule, selection)."""
        super().__init__("Set", item, ctx, parent)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("Node set", "node")
        self.kind.addItem("Element set", "element")
        self.kind.setCurrentIndex(max(self.kind.findData(item.get("kind", "node")), 0))
        self.form.insertRow(1, "Type", self.kind)
        self.rule = QtWidgets.QComboBox()
        self.rule.addItem("elements whose nodes are ALL selected", "all")
        self.rule.addItem("elements with AT LEAST ONE selected node", "any")
        self.rule.setCurrentIndex(max(self.rule.findData(item.get("rule", "all")), 0))
        self.form.addRow("Elements kept", self.rule)
        self.kind.currentIndexChanged.connect(lambda *_: self._rule_vis())
        self.sel.type_combo.currentIndexChanged.connect(lambda *_: self._rule_vis())
        self._rule_vis()
        self.out_dt = FloatEdit(float(item.get("output_dt", 0.0) or 0.0), "history output interval")
        self.out_dt.setToolTip("> 0: the solver writes the values of this set every Δt seconds (sethist.bin),\n"
                               "independently of the field output frames (e.g. frames every 1 µs, set every 100 ns).\n"
                               "Written at the first time step reaching each multiple of Δt (exactly at the frame times).\n"
                               "Fields: those chosen below (+ the neighbouring elements / nodes needed for derived\n"
                               "quantities). 0: the set histories use the field output frames.")
        self.form.addRow("History output every (s, 0 = field frames)", self.out_dt)
        from ..model import OUTPUT_FIELDS, OUTPUT_REQUIRED
        outs = item.get("outputs")
        self.out_job = QtWidgets.QCheckBox("Same output fields as the job (Job tab)")
        self.out_job.setChecked(outs is None)
        self.out_job.setToolTip("Unticked: only the fields chosen here are written for this set (smaller sethist.bin,\n"
                                "faster output of large sets), whatever the fields of the job. U (displacement) and\n"
                                "STATUS are always written. Stress invariants (Mises, pressure, triaxiality, Lode) are\n"
                                "recomputed from the six components when these are written.")
        self._out_lab = {OUTPUT_FIELDS[k][1]: k for k in OUTPUT_FIELDS if k not in OUTPUT_REQUIRED}
        self.out_list = CheckListButton("fields")
        self.out_list.set_items(list(self._out_lab), checked=[lab for lab, k in self._out_lab.items()
                                                               if outs is None or k in set(outs)])
        self.form.addRow(self.out_job)
        self.form.addRow("    Fields of the set", self.out_list)
        self.out_job.toggled.connect(lambda *_: self._out_vis())
        self.out_dt.textChanged.connect(lambda *_: self._out_vis())
        self._out_vis()
        self._finish()

    def _out_vis(self):
        """Output fields shown for a set with its own history output."""
        try:
            own = self.out_dt.value() > 0
        except ValueError:
            own = True
        show_rows(self.form, [self.out_job], own)
        show_rows(self.form, [self.out_list], own and not self.out_job.isChecked())
        shrink(self)

    def _rule_vis(self):
        """Element rule shown for element sets defined by nodes."""
        show_rows(self.form, [self.rule], self.kind.currentData() == "element"
                  and self.sel.type_combo.currentData() != "elements")
        shrink(self)

    def item(self) -> dict:
        """Set dict from the widgets (ValueError on invalid input)."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("empty set name")
        it = {"name": name, "kind": self.kind.currentData(), "selection": self.sel.selection()}
        if it["kind"] == "element":
            it["rule"] = self.rule.currentData()
        dt = self.out_dt.value()
        if dt < 0:
            raise ValueError("history output interval must be >= 0")
        if dt > 0:
            it["output_dt"] = dt
            if not self.out_job.isChecked():
                keys = [self._out_lab[lab] for lab in self.out_list.checked()]
                if not keys:
                    raise ValueError("tick at least one output field for the set (U and STATUS are always written)")
                it["outputs"] = keys
        return it


# --------------------------------------------------------------------------
# Display settings of the 3D view
# --------------------------------------------------------------------------
class _ColorButton(QtWidgets.QPushButton):
    """Button showing a colour; click: colour picker."""

    def __init__(self, color, parent=None):
        """Button of the initial colour."""
        super().__init__(parent)
        self.changed = None
        self.setFixedWidth(90)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, color):
        """Set the colour (button text and background)."""
        self._color = QtGui.QColor(color).name()
        self.setText(self._color)
        self.setStyleSheet(f"background-color: {self._color}; color: "
                           f"{'black' if QtGui.QColor(self._color).lightness() > 128 else 'white'};")

    def color(self):
        """Current colour (#rrggbb)."""
        return self._color

    def _pick(self):
        """Open the colour picker."""
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._color), self, "Colour")
        if c.isValid():
            self.set_color(c.name())
            if self.changed:
                self.changed()


class DisplaySettingsDialog(QtWidgets.QDialog):
    """Background (plain or gradient), text colour, font sizes of the information and of the scale bar. The
    changes are applied immediately and remembered.
    """

    def __init__(self, parent=None):
        """Dialog initialised from the current preferences."""
        super().__init__(parent)
        self.setWindowTitle("Display settings")
        P = th.prefs
        lay = QtWidgets.QVBoxLayout(self)
        g = QtWidgets.QGroupBox("Background of the 3D view")
        f = QtWidgets.QFormLayout(g)
        self.bg_custom = QtWidgets.QCheckBox("Custom colours (otherwise: light / dark theme colours)")
        self.bg_custom.setChecked(bool(P["bg_custom"]))
        f.addRow(self.bg_custom)
        bg, top = th.background()
        self.bg = _ColorButton(P["bg"] if P["bg_custom"] else bg)
        self.gradient = QtWidgets.QCheckBox("Gradient towards the top")
        self.gradient.setChecked(bool(P["gradient"]))
        self.top = _ColorButton(P["bg_top"] if P["bg_custom"] else (top or bg))
        f.addRow("Bottom colour", self.bg)
        f.addRow(self.gradient)
        f.addRow("Top colour", self.top)
        lay.addWidget(g)
        g = QtWidgets.QGroupBox("Texts")
        f = QtWidgets.QFormLayout(g)
        self.text_custom = QtWidgets.QCheckBox("Custom text colour")
        self.text_custom.setChecked(bool(P["text_custom"]))
        self.text = _ColorButton(P["text"] if P["text_custom"] else th.color("text"))
        f.addRow(self.text_custom)
        f.addRow("Text colour", self.text)
        self.sizes = {}
        for key, lab in (("font_info", "Information text size"), ("font_bar_title", "Scale bar: title size"),
                         ("font_bar_label", "Scale bar: label size"), ("font_probe", "Probe text size")):
            sp = QtWidgets.QSpinBox(); sp.setRange(5, 48); sp.setValue(int(P[key]))
            self.sizes[key] = sp
            f.addRow(lab, sp)
        self.bar_labels = QtWidgets.QSpinBox(); self.bar_labels.setRange(0, 30)
        self.bar_labels.setSpecialValueText("automatic"); self.bar_labels.setValue(int(P["bar_labels"]))
        f.addRow("Scale bar: number of labels", self.bar_labels)
        lay.addWidget(g)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Reset defaults"); b.clicked.connect(self._reset)
        row.addWidget(b); row.addStretch()
        b = QtWidgets.QPushButton("Close"); b.clicked.connect(self.accept)
        row.addWidget(b)
        lay.addLayout(row)
        for w in (self.bg_custom, self.gradient, self.text_custom):
            w.toggled.connect(lambda *_: self._apply())
        for w in (self.bg, self.top, self.text):
            w.changed = self._apply
        for w in list(self.sizes.values()) + [self.bar_labels]:
            w.valueChanged.connect(lambda *_: self._apply())
        self._sync()

    def _sync(self):
        """Enable the colour buttons according to the options."""
        self.bg.setEnabled(self.bg_custom.isChecked())
        self.gradient.setEnabled(self.bg_custom.isChecked())
        self.top.setEnabled(self.bg_custom.isChecked() and self.gradient.isChecked())
        self.text.setEnabled(self.text_custom.isChecked())

    def _apply(self):
        """Apply the widgets to the preferences, save and notify the views."""
        self._sync()
        P = th.prefs
        P.update(bg_custom=self.bg_custom.isChecked(), bg=self.bg.color(), bg_top=self.top.color(),
                 gradient=self.gradient.isChecked(), text_custom=self.text_custom.isChecked(),
                 text=self.text.color(), bar_labels=self.bar_labels.value())
        for k, sp in self.sizes.items():
            P[k] = sp.value()
        th.save_prefs()
        th.notify()

    def _reset(self):
        """Restore the default display preferences."""
        th.prefs.clear(); th.prefs.update(th.DEFAULT_PREFS)
        th.save_prefs()
        bg, top = th.background()
        for w, v in ((self.bg_custom, False), (self.gradient, True), (self.text_custom, False)):
            w.blockSignals(True); w.setChecked(v); w.blockSignals(False)
        self.bg.set_color(bg); self.top.set_color(top or bg); self.text.set_color(th.color("text"))
        for k, sp in self.sizes.items():
            sp.blockSignals(True); sp.setValue(int(th.DEFAULT_PREFS[k])); sp.blockSignals(False)
        self.bar_labels.blockSignals(True); self.bar_labels.setValue(0); self.bar_labels.blockSignals(False)
        self._sync()
        th.notify()


class ModelTypeDialog(QtWidgets.QDialog):
    """Choice of the model type of a new case: 3D, 2D planar (plane strain / plane stress per part) or 2D
    axisymmetric (x = radius, y = axis)."""

    _TEXT = {"3D": "Solid elements C3D8R / C3D8 / C3D4, SPH particles, CAD geometries.",
             "2D": "Planar model in the XY plane: CPE (plane strain) or CPS (plane stress) elements,\n"
                   "3- and 4-node; out-of-plane thickness per part.",
             "AXI": "Axisymmetric model: x = radius (≥ 0), y = axis of revolution; CAX elements, 3- and\n"
                    "4-node; results for the full 360° body (forces, masses and energies included)."}

    def __init__(self, current="3D", parent=None, title="Model type", allow_open=False):
        """Radio buttons of the model types (current one checked). allow_open: button to open an existing case
        file instead (start of the program); the chosen file is then in open_path."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.open_path = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("<b>Type of simulation</b>"))
        self._buttons = {}
        for k, lab in MODEL_TYPES.items():
            b = QtWidgets.QRadioButton(lab)
            b.setChecked(k == current)
            self._buttons[k] = b
            lay.addWidget(b)
            t = QtWidgets.QLabel(self._TEXT[k])
            t.setContentsMargins(24, 0, 0, 8)
            t.setStyleSheet("color: gray")
            lay.addWidget(t)
        lay.addWidget(QtWidgets.QLabel("<small>Projects saved without a model type open as 3D models.</small>"))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        if allow_open:
            bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("New case")
            ob = bb.addButton("Open a case…", QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
            ob.setToolTip("Open an existing simulation model (.cobra.json): its model type is that of the file.")
            ob.clicked.connect(self._open)
        lay.addWidget(bb)

    def _open(self):
        """Choice of an existing case file: the dialog is closed with it (open_path)."""
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open case", "",
                                                     "Cobra case (*.cobra.json *.exfem.json *.json)")
        if p:
            self.open_path = p
            self.accept()

    def value(self) -> str:
        """Chosen model type."""
        return next((k for k, b in self._buttons.items() if b.isChecked()), "3D")


def ask_model_type(parent=None, current="3D", title="Model type"):
    """Model type chosen by the user ("3D", "2D", "AXI"), or None if cancelled."""
    d = ModelTypeDialog(current, parent, title)
    return d.value() if d.exec() else None


def ask_start(parent=None, title="Cobra — model type"):
    """Start of the program: ("new", model type) for a new case, ("open", path) to open an existing case file, or
    None if cancelled."""
    d = ModelTypeDialog("3D", parent, title, allow_open=True)
    if not d.exec():
        return None
    return ("open", d.open_path) if d.open_path else ("new", d.value())

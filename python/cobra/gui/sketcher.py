"""Geometry editor: 2D sketch (lines, rectangles, circles, arcs, fillets, construction line, constraints and
dimensions), then extrusion along X, Y or Z, revolution about an axis or sweep along a path. The mesh of the
part is set up in the Mesh tab; the editor also edits the sketches of pockets and partition lines.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import theme as th
from PySide6 import QtCore, QtGui, QtWidgets

from .. import sketch as sk
from ..sketch_editor import SketchModel, TOOLS, parse_point
from .. import sketch_constraints as sk_constraints
from .widgets import FloatEdit

UNITS = {"mm": 1e-3, "m": 1.0}
SHORT = {"select": "Select", "line": "Line", "rect": "Rectangle", "circle": "Circle", "arc_c": "Arc (centre)",
         "arc3": "Arc (3 points)", "arc_t": "Tangent arc", "fillet": "Fillet", "construction": "Construction (axis)",
         "fix": "Fix", "dim": "Dimension", "horizontal": "Horizontal", "vertical": "Vertical"}
CONSTRAINT_TOOLS = ("fix", "horizontal", "vertical", "dim")
HYBRID_TIP = ("Automatic hybrid: hexahedral mesh, then each hexahedron whose quality (smallest corner\n"
              "Jacobian over the mean Jacobian: 1 = cube, 0 = degenerate) is below the threshold is\n"
              "replaced by tetrahedra, if they are valid and of sufficient quality. Nodes shared with the\n"
              "neighbouring hexahedra (same face split on both sides). Useful in particular for the\n"
              "degenerate prisms on the axis of a revolution and highly distorted zones.")


def _pen(color, width=1.0, style=None):
    """QPen of the given colour, width and optional dash style."""
    pen = QtGui.QPen(color)
    pen.setWidthF(float(width))
    if style is not None:
        pen.setStyle(style)
    return pen


def _pos(ev):
    """(x, y) position of a mouse event (Qt 5 / 6)."""
    p = ev.position() if hasattr(ev, "position") else ev.pos()
    return float(p.x()), float(p.y())


class SketchCanvas(QtWidgets.QWidget):
    """Drawing area: v upwards, wheel = zoom, right / middle drag = pan the view."""

    SNAP_PX = 9

    def __init__(self, model: SketchModel, parent=None):
        """Canvas drawing the SketchModel model; the callbacks are set by the owner dialog."""
        super().__init__(parent)
        self.model = model
        self.scale = 2.0e4                      # pixels per metre
        self.center = np.zeros(2)               # point (u, v) at the centre of the widget
        self.cursor = None                      # world position of the cursor (snapped)
        self.cursor_snapped = False
        self.unit = 1e-3
        self.labels = ("X", "Y")
        self.axis_line = None                   # revolution axis to display ((u, v), (u, v))
        self.bad_points = []
        self.mesh2d = None                      # preview of the profile mesh (nodes, cells)
        self.on_change = None                   # callback: sketch modified
        self.on_status = None                   # callback: cursor / prompt
        self.on_edit = None                     # callback: double-click on an entity (index)
        self.on_error = None
        self.on_dim = None                      # callback: Dimension tool (world point)
        self.on_dim_edit = None                 # callback: double-click on a dimension (index)
        self._press = None
        self._pan = None
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(500, 400)

    # ------------------------------------------------------------------ coordinate systems
    def to_screen(self, p):
        """World point (u, v) -> widget pixels."""
        w, h = self.width(), self.height()
        return (0.5 * w + (p[0] - self.center[0]) * self.scale, 0.5 * h - (p[1] - self.center[1]) * self.scale)

    def to_world(self, x, y):
        """Widget pixels -> world point (u, v)."""
        w, h = self.width(), self.height()
        return [self.center[0] + (x - 0.5 * w) / self.scale, self.center[1] - (y - 0.5 * h) / self.scale]

    def tol(self):
        """Snapping tolerance in world units."""
        return self.SNAP_PX / self.scale

    def fit(self):
        """Fit the view on the entities (and the reference geometry)."""
        ref = [e for e in (getattr(self.model, "reference", None) or [])]
        try:
            lo, hi = sk.sketch_bounds(list(self.model.entities) + ref)
        except Exception:  # noqa: BLE001
            lo, hi = self.model.bounds()
        if not (self.model.entities or ref) or np.allclose(lo, hi):
            lo, hi = np.array([-10.0, -10.0]) * self.unit, np.array([10.0, 10.0]) * self.unit
        span = np.maximum(hi - lo, 1e-9)
        self.center = 0.5 * (lo + hi)
        self.scale = 0.8 * min(max(self.width(), 100) / span[0], max(self.height(), 100) / span[1])
        self.update()

    def _changed(self):
        """Notify that the sketch changed."""
        if self.on_change:
            self.on_change()
        self.update()

    def _status(self):
        """Notify a cursor / prompt change."""
        if self.on_status:
            self.on_status()

    def _error(self, exc):
        """Report a sketch error (message and points to highlight)."""
        if self.on_error:
            self.on_error(str(exc), getattr(exc, "points", []))

    # ------------------------------------------------------------------ mouse / keyboard
    def mousePressEvent(self, ev):  # noqa: N802
        """Left click: action of the current tool (or start of a vertex drag); right / middle: pan or finish."""
        x, y = _pos(ev)
        b = ev.button()
        self.setFocus()
        if b in (QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.MiddleButton):
            self._pan = (x, y, self.center.copy(), False)
            return
        if b != QtCore.Qt.MouseButton.LeftButton:
            return
        raw = self.to_world(x, y)
        shift = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        m = self.model
        if m.tool == "dim":
            if self.on_dim:
                self.on_dim(raw, self.tol())
            self.update(); self._status()
            return
        if m.tool == "select":
            if self.label_at(x, y) is not None:
                return
            if m.begin_drag(raw, self.tol()):
                return
            m.click(raw, shift=shift, tol=self.tol())
            self.update(); self._status()
            return
        p = raw if m.tool in ("horizontal", "vertical") else m.snap(raw, self.tol())[0]
        try:
            if m.click(p, shift=shift, tol=self.tol()):
                self._changed()
        except sk.SketchError as exc:
            m.cancel()
            self._error(exc)
        self.update(); self._status()

    def mouseMoveEvent(self, ev):  # noqa: N802
        """Mouse move: pan, vertex drag, snapping and rubber band."""
        x, y = _pos(ev)
        if self._pan is not None:
            x0, y0, c0, _ = self._pan
            if abs(x - x0) + abs(y - y0) > 3:
                self._pan = (x0, y0, c0, True)
            self.center = c0 - np.array([(x - x0), -(y - y0)]) / self.scale
            self.update()
            return
        raw = self.to_world(x, y)
        m = self.model
        if m.dragging:
            p, _ = m.snap(raw, 0.0) if m.snap_grid else (raw, False)
            try:
                m.drag_to(p)
            except sk.SketchError as exc:
                m.end_drag(); m._revert()
                self._error(exc)
                self.update()
                return
            self.cursor = p
            self._changed(); self._status()
            return
        if m.tool == "select":
            self.cursor, self.cursor_snapped = raw, False
        else:
            self.cursor, self.cursor_snapped = m.snap(raw, self.tol())
        self.update(); self._status()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        """Mouse release: end of a pan or drag; right click without moving finishes the current tool."""
        if self._pan is not None:
            moved = self._pan[3]
            self._pan = None
            if not moved and ev.button() == QtCore.Qt.MouseButton.RightButton:
                self.model.finish()                 # right click: end of the polyline / cancel
                self.update(); self._status()
            return
        if self.model.dragging:
            self.model.end_drag()
            self._changed()

    def label_at(self, x, y):
        """Index of the dimension whose label is under the pointer (pixels)."""
        for k, pos, _ in self.model.labels():
            sx, sy = self.to_screen(pos)
            if abs(sx - x) <= 28 and abs(sy - y) <= 10:
                return k
        return None

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        """Double-click: edit a dimension value or the coordinates of an entity."""
        x, y = _pos(ev)
        k = self.label_at(x, y)
        if k is not None and self.on_dim_edit is not None:
            self.on_dim_edit(k)
            return
        if self.model.tool != "select" or self.on_edit is None:
            return
        i = self.model.pick(self.to_world(*_pos(ev)), self.tol())
        if i is not None:
            self.on_edit(i)

    def wheelEvent(self, ev):  # noqa: N802
        """Wheel: zoom around the cursor."""
        x, y = _pos(ev)
        before = np.array(self.to_world(x, y))
        f = 1.2 ** (ev.angleDelta().y() / 120.0)
        self.scale = float(np.clip(self.scale * f, 1e-2, 1e12))
        after = np.array(self.to_world(x, y))
        self.center += before - after
        self.update()

    def keyPressEvent(self, ev):  # noqa: N802
        """Keyboard shortcuts: Esc (finish / cancel), Delete / Backspace, Ctrl+Z / Ctrl+Y (undo / redo)."""
        k = ev.key()
        ctrl = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
        m = self.model
        if k == QtCore.Qt.Key.Key_Escape:
            m.cancel(); m.selected.clear()
        elif k in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            if m.delete_selected():
                self._changed()
        elif ctrl and k == QtCore.Qt.Key.Key_Z:
            m.undo(); self._changed()
        elif ctrl and k == QtCore.Qt.Key.Key_Y:
            m.redo(); self._changed()
        else:
            super().keyPressEvent(ev)
            return
        self.update(); self._status()

    # ------------------------------------------------------------------ drawing
    def _grid_step(self):
        """Displayed grid step: 1-2-5 multiple of the unit, at least 12 pixels."""
        step = self.model.grid if self.model.grid > 0 else self.unit
        k = 0
        while step * self.scale < 12 and k < 60:
            step *= (2.0, 2.5, 2.0)[k % 3]
            k += 1
        return step

    def paintEvent(self, ev):  # noqa: N802
        """Paint the grid, axes, mesh preview, reference geometry, entities, dimensions and cursor."""
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, th.qcolor("sk_bg"))
        lo = self.to_world(0, h); hi = self.to_world(w, 0)
        step = self._grid_step()
        pen = _pen(th.qcolor("sk_grid"), 1)
        p.setPen(pen)
        i0, i1 = math.floor(lo[0] / step), math.ceil(hi[0] / step)
        if i1 - i0 < 400:
            for i in range(i0, i1 + 1):
                x, _ = self.to_screen((i * step, 0)); p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h))
        j0, j1 = math.floor(lo[1] / step), math.ceil(hi[1] / step)
        if j1 - j0 < 400:
            for j in range(j0, j1 + 1):
                _, y = self.to_screen((0, j * step)); p.drawLine(QtCore.QPointF(0, y), QtCore.QPointF(w, y))
        ox, oy = self.to_screen((0, 0))
        p.setPen(_pen(QtGui.QColor(200, 60, 60), 1.2))
        p.drawLine(QtCore.QPointF(0, oy), QtCore.QPointF(w, oy))
        p.setPen(_pen(QtGui.QColor(40, 150, 60), 1.2))
        p.drawLine(QtCore.QPointF(ox, 0), QtCore.QPointF(ox, h))
        p.setPen(th.qcolor("sk_xlab")); p.drawText(QtCore.QPointF(w - 20, oy - 6), self.labels[0])
        p.setPen(th.qcolor("sk_ylab")); p.drawText(QtCore.QPointF(ox + 6, 14), self.labels[1])
        # preview of the profile mesh
        if self.mesh2d is not None:
            nodes, cells = self.mesh2d
            p.setPen(_pen(th.qcolor("sk_minor"), 0.8))
            S = np.column_stack(self.to_screen((nodes[:, 0], nodes[:, 1])))
            k = cells.shape[1]
            if cells.shape[0] < 20000:
                for c in cells:
                    poly = QtGui.QPolygonF([QtCore.QPointF(*S[c[i]]) for i in range(k)])
                    p.drawPolygon(poly)
        # revolution axis
        if self.axis_line is not None:
            a, b = (np.asarray(q, float) for q in self.axis_line)
            d = b - a
            if np.linalg.norm(d) > 0:
                d = d / np.linalg.norm(d) * 1e3 * (abs(hi[0] - lo[0]) + abs(hi[1] - lo[1]) + 1e-9)
                pen = _pen(QtGui.QColor(230, 120, 0), 1.5); pen.setStyle(QtCore.Qt.PenStyle.DashDotLine)
                p.setPen(pen)
                p.drawLine(QtCore.QPointF(*self.to_screen(a - d)), QtCore.QPointF(*self.to_screen(a + d)))
        # reference geometry (outlines of the part in the plane of the pocket, outlines of the pockets)
        m = self.model
        ref = getattr(m, "reference", None) or []
        if ref:
            pen = _pen(QtGui.QColor(110, 130, 160), 1.4)
            pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            p.setPen(pen)
            for e in ref:
                self._draw_entity(p, e)
        # entities
        for i, e in enumerate(m.entities):
            sel = i in m.selected
            if e.get("construction"):
                pen = _pen(QtGui.QColor(230, 120, 0) if not sel else QtGui.QColor(255, 60, 0), 1.3)
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            elif e.get("partition"):                       # partition line (meshing)
                pen = _pen(QtGui.QColor(150, 60, 200) if not sel else QtGui.QColor(255, 60, 200), 1.6)
                pen.setStyle(QtCore.Qt.PenStyle.DashDotLine)
            else:
                pen = _pen(QtGui.QColor(255, 120, 0) if sel else th.qcolor("sk_line"), 2.2 if sel else 1.8)
            p.setPen(pen)
            self._draw_entity(p, e)
        # rubber band of the current tool
        if self.cursor is not None and m.pending:
            pen = _pen(QtGui.QColor(30, 120, 255), 1.4); pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            p.setPen(pen)
            for e in m.preview(self.cursor):
                self._draw_entity(p, e)
        # vertices
        p.setPen(_pen(th.qcolor("sk_line"), 1))
        p.setBrush(th.qcolor("sk_node_fill"))
        for v in m.vertices():
            x, y = self.to_screen(v)
            p.drawRect(QtCore.QRectF(x - 2.5, y - 2.5, 5, 5))
        for q in m.pending:
            x, y = self.to_screen(q)
            p.setBrush(QtGui.QColor(30, 120, 255)); p.drawEllipse(QtCore.QPointF(x, y), 3.5, 3.5)
        # fixed points (triangle) and dimensions
        p.setPen(_pen(QtGui.QColor(150, 0, 0), 1.2))
        p.setBrush(QtGui.QColor(200, 30, 30))
        for q in m.fixed_points():
            x, y = self.to_screen(q)
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y), QtCore.QPointF(x - 6, y + 10),
                                           QtCore.QPointF(x + 6, y + 10)]))
        for k, pos, val in m.labels():
            c = m.constraints[k]
            try:
                segs = sk_constraints.helper_segments(m.entities, c)
            except (sk.SketchError, IndexError, KeyError):
                segs = []
            p.setPen(_pen(th.qcolor("sk_dim"), 1, QtCore.Qt.PenStyle.DotLine))
            for a, b in segs:
                p.drawLine(QtCore.QPointF(*self.to_screen(a)), QtCore.QPointF(*self.to_screen(b)))
            x, y = self.to_screen(pos)
            t = c["type"]
            if val is None:
                txt = "H" if t == "horizontal" else "V"
            elif t == "angle":
                txt = f"{val:.4g}°"
            else:
                txt = {"length": "", "radius": "R ", "distance": "d ", "hdist": "dx ", "vdist": "dy ",
                       "pl_dist": "d ", "ll_dist": "d "}.get(t, "") + f"{val / self.unit:.4g}"
            w_ = 18 if val is None else 56
            rect = QtCore.QRectF(x - w_ / 2, y - 9, w_, 18)
            p.setPen(_pen(th.qcolor("sk_dim"), 1))
            p.setBrush(th.qcolor("sk_dim_fill") if val is not None else th.qcolor("sk_dim_free"))
            p.drawRect(rect)
            p.drawText(rect, int(QtCore.Qt.AlignmentFlag.AlignCenter), txt)
        # free ends / errors
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.setPen(_pen(QtGui.QColor(220, 0, 0), 2))
        for q in self.bad_points:
            x, y = self.to_screen(q)
            p.drawEllipse(QtCore.QPointF(x, y), 7, 7)
        # cursor
        if self.cursor is not None and m.tool != "select":
            x, y = self.to_screen(self.cursor)
            p.setPen(_pen(QtGui.QColor(0, 160, 0) if self.cursor_snapped else th.qcolor("sk_cursor"), 1))
            p.drawLine(QtCore.QPointF(x - 8, y), QtCore.QPointF(x + 8, y))
            p.drawLine(QtCore.QPointF(x, y - 8), QtCore.QPointF(x, y + 8))
            if self.cursor_snapped:
                p.drawRect(QtCore.QRectF(x - 5, y - 5, 10, 10))
        p.end()

    def _draw_entity(self, p, e):
        """Draw one entity (line, arc, circle) with the current pen."""
        t = e["type"]
        if t == "line":
            p.drawLine(QtCore.QPointF(*self.to_screen(e["p1"])), QtCore.QPointF(*self.to_screen(e["p2"])))
            return
        if t == "circle":
            x, y = self.to_screen(e["c"])
            r = float(e["r"]) * self.scale
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawEllipse(QtCore.QPointF(x, y), r, r)
            return
        try:
            c = sk.Curve.from_entity(e)
        except sk.SketchError:
            return
        n = max(8, int(abs(c.sweep) / (math.pi / 90)))
        pts = c.points(np.linspace(0.0, 1.0, n + 1))
        S = [QtCore.QPointF(*self.to_screen(q)) for q in pts]
        p.drawPolyline(QtGui.QPolygonF(S))


class EntityDialog(QtWidgets.QDialog):
    """Editing of the coordinates of an entity (display unit)."""

    KEYS = {"line": [("p1", "Point 1"), ("p2", "Point 2")], "arc": [("p1", "Start"), ("p2", "End"),
                                                                     ("pm", "Through point")],
            "circle": [("c", "Centre")]}

    def __init__(self, e, unit, uname, parent=None):
        """Fields of the entity e in display units (unit factor, unit name)."""
        super().__init__(parent)
        self.setWindowTitle("Entity")
        self.e, self.unit = copy.deepcopy(e), unit
        f = QtWidgets.QFormLayout(self)
        self.fields = {}
        for k, lab in self.KEYS[e["type"]]:
            fu, fv = FloatEdit(e[k][0] / unit, f"{lab} u"), FloatEdit(e[k][1] / unit, f"{lab} v")
            row = QtWidgets.QHBoxLayout(); row.addWidget(fu); row.addWidget(fv)
            f.addRow(f"{lab} (u, v) [{uname}]", row)
            self.fields[k] = (fu, fv)
        self.r = None
        if e["type"] == "circle":
            self.r = FloatEdit(float(e["r"]) / unit, "radius")
            f.addRow(f"Radius [{uname}]", self.r)
        self.constr = None
        if e["type"] == "line":
            self.constr = QtWidgets.QCheckBox("Construction line (not meshed, revolution axis)")
            self.constr.setChecked(bool(e.get("construction")))
            f.addRow(self.constr)
        self.part_cb = QtWidgets.QCheckBox("Partition line (splits the face for the mapped mesh, not a boundary)")
        self.part_cb.setChecked(bool(e.get("partition")))
        f.addRow(self.part_cb)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok); bb.rejected.connect(self.reject)
        f.addRow(bb)

    def entity(self):
        """Entity with the edited coordinates (ValueError on invalid input)."""
        e = self.e
        for k, (fu, fv) in self.fields.items():
            e[k] = [fu.value() * self.unit, fv.value() * self.unit]
        if self.r is not None:
            if self.r.value() <= 0:
                raise ValueError("zero or negative radius")
            e["r"] = self.r.value() * self.unit
        if self.constr is not None:
            if self.constr.isChecked():
                e["construction"] = True
            else:
                e.pop("construction", None)
        if self.part_cb.isChecked() and not e.get("construction"):
            e["partition"] = True
        else:
            e.pop("partition", None); e.pop("auto", None)
        if e["type"] == "arc":
            sk.arc_geometry(e)
        return e

    def _ok(self, *_):
        """Validate the input and close."""
        try:
            self.entity()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid input", str(exc))
            return
        self.accept()


# meshing keys of a sketch source (set in the Mesh tab) and values for a new part
MESH_KEYS = ("element", "hybrid_threshold", "mesh_type", "perturbation", "seed", "mesh_size", "sizing", "element_size",
             "radial_factor", "radial_bias", "radial_outline", "radial_axis", "radial_rounding", "n_plan", "n_path",
             "n_u", "n_v", "h_u", "h_v", "h_w", "edge_seeds", "path_seed", "path_cuts", "path_seeds", "mesh_auto", "rs_partition", "rs_mode", "partition_smoothing", "transition_rows", "rs_seeds",
             "edge_bias", "path_bias", "smoothing", "smooth_iters", "refine", "fibre_angle", "voxel_trim")
MESH_DEFAULTS = {"element": "C3D8R", "mesh_type": "structured", "sizing": "count", "n_plan": 10, "n_path": 10}


class GeometryDialog(QtWidgets.QDialog):
    """"Add a geometry": sketch + shape (extrusion / revolution / path); the mesh is set up in the Mesh tab
    (checked on validation with the settings of the part).
    """

    def __init__(self, source: dict | None, materials=(), name="Part-1", material="", parent=None,
                 part_fields=True, partition_mode=False, cut_mode=False, reference=None, labels=None,
                 axis_line=None, title=None, path_mode=False):
        """Build the editor for an existing source (None: new part); cut_mode: sketch of a pocket only;
        partition_mode: drawing of partition lines.
        """
        super().__init__(parent)
        self.setWindowTitle(title or "Geometry — sketch, extrusion / revolution")
        self.resize(1450, 880)
        src = copy.deepcopy(source) if source else {}
        from ..features import FEATURE_KEYS
        self._features = {k: copy.deepcopy(src[k]) for k in FEATURE_KEYS if k in src}   # pockets, planes kept
        self.path_mode = bool(path_mode)                 # sweep path: open or closed chain of curves
        cut_mode = cut_mode or path_mode
        self.cut_mode = bool(cut_mode)                   # sketch of a pocket: no shape nor mesh
        self._labels = tuple(labels) if labels else ("U", "V")
        self._cut_axis_line = axis_line
        if cut_mode:
            part_fields = False
        sketch = src.get("sketch", {})
        feat = src.get("feature", {"type": "extrude", "direction": "z", "depth": 10e-3})
        self.model = SketchModel(sketch.get("entities", []), sketch.get("constraints", []))
        self.model.reference = list(reference or [])
        self.uname = sketch.get("unit", "mm")
        self.unit = UNITS.get(self.uname, 1e-3)
        self.model.grid = float(sketch.get("grid", 1.0)) * self.unit

        outer = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        outer.addLayout(left, 1)
        # toolbar
        tb = QtWidgets.QHBoxLayout()
        tb2 = QtWidgets.QHBoxLayout()
        self.tool_buttons = {}
        tb2.addWidget(QtWidgets.QLabel("Constraints:"))
        for key, (lab, _) in TOOLS.items():
            b = QtWidgets.QPushButton(SHORT.get(key, lab))
            b.setToolTip(lab)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            (tb2 if key in CONSTRAINT_TOOLS else tb).addWidget(b)
            self.tool_buttons[key] = b
        tb.addStretch(1)
        left.addLayout(tb)
        tb2.addWidget(QtWidgets.QLabel("  "))
        for lab, fn, tip in [("Delete", self._delete, "Delete the selected entities (Del)"),
                             ("Undo", self._undo, "Ctrl+Z"), ("Redo", self._redo, "Ctrl+Y"),
                             ("Clear all", self._clear, ""), ("Fit view", self._fit, "")]:
            b = QtWidgets.QPushButton(lab); b.setToolTip(tip); b.clicked.connect(lambda _=False, f=fn: f())
            tb2.addWidget(b)
        self.part_mode = QtWidgets.QCheckBox("Partition lines")
        self.part_mode.setToolTip("Draw partition lines (lines, arcs, circles) that split the profile into faces\n"
                                  "for the mapped mesh (each face meshed separately, conforming along the lines);\n"
                                  "they are not part of the outline of the part. Shown dash-dotted in purple.")
        self.part_mode.toggled.connect(lambda on: setattr(self.model, "partition_mode", bool(on)))
        tb2.addWidget(self.part_mode)
        tb2.addWidget(QtWidgets.QLabel("  Fillet radius:"))
        self.fillet_r = FloatEdit(1.0, "fillet radius")
        self.fillet_r.setMaximumWidth(80)
        tb2.addWidget(self.fillet_r)
        self.fillet_unit = QtWidgets.QLabel(self.uname)
        tb2.addWidget(self.fillet_unit)
        tb2.addStretch(1)
        left.addLayout(tb2)
        self.canvas = SketchCanvas(self.model)
        self.canvas.unit = self.unit
        self.canvas.on_change = self._sketch_changed
        self.canvas.on_status = self._update_status
        self.canvas.on_edit = self._edit_entity
        self.canvas.on_error = self._canvas_error
        self.canvas.on_dim = self._dim_tool
        self.canvas.on_dim_edit = self._edit_constraint
        left.addWidget(self.canvas, 1)
        self.prompt = QtWidgets.QLabel("")
        self.prompt.setStyleSheet(f"font-weight: bold; color: {th.color('prompt')};")
        left.addWidget(self.prompt)
        row = QtWidgets.QHBoxLayout()
        self.coord_label = QtWidgets.QLabel(f"Point (u, v) [{self.uname}]:")
        row.addWidget(self.coord_label)
        self.coord = QtWidgets.QLineEdit()
        self.coord.setPlaceholderText("e.g. 10, 5   or   @0, 2 (relative to the last point) then Enter")
        self.coord.returnPressed.connect(self._typed_point)
        row.addWidget(self.coord, 1)
        self.cursor_label = QtWidgets.QLabel("")
        self.cursor_label.setMinimumWidth(220)
        row.addWidget(self.cursor_label)
        left.addLayout(row)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        left.addWidget(self.status)

        # right panel
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(400)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(420)
        outer.addWidget(scroll)
        f = QtWidgets.QFormLayout(panel)
        self.name = self.material = None
        if part_fields:
            self.name = QtWidgets.QLineEdit(name)
            f.addRow("Part name", self.name)
            self.material = QtWidgets.QComboBox()
            self.material.addItem("(none)", "")
            for m in materials:
                self.material.addItem(m, m)
            self.material.setCurrentIndex(max(self.material.findData(material), 0))
            f.addRow("Material", self.material)
        self.template = QtWidgets.QComboBox()
        self.template.addItem("—", "")
        for k, (lab, _) in sk.TEMPLATES.items():
            self.template.addItem(lab, k)
        self.template.currentIndexChanged.connect(lambda *_: self._load_template())
        f.addRow("Sketch template", self.template)
        self.unit_combo = QtWidgets.QComboBox()
        for u in UNITS:
            self.unit_combo.addItem(u, u)
        self.unit_combo.setCurrentIndex(max(self.unit_combo.findData(self.uname), 0))
        self.unit_combo.currentIndexChanged.connect(lambda *_: self._unit_changed())
        f.addRow("Sketch unit", self.unit_combo)
        self.snap = QtWidgets.QCheckBox("Snap to grid")
        self.snap.setChecked(bool(sketch.get("snap", True)))
        self.snap.toggled.connect(lambda on: setattr(self.model, "snap_grid", bool(on)))
        self.model.snap_grid = self.snap.isChecked()
        f.addRow(self.snap)
        self.grid = FloatEdit(self.model.grid / self.unit, "grid spacing")
        self.grid.textChanged.connect(lambda *_: self._grid_changed())
        f.addRow("  grid spacing", self.grid)

        f.addRow(QtWidgets.QLabel("<b>Constraints and dimensions</b>"))
        self.cons_list = QtWidgets.QListWidget()
        self.cons_list.setMaximumHeight(130)
        self.cons_list.doubleClicked.connect(lambda *_: self._edit_constraint(self.cons_list.currentRow()))
        f.addRow(self.cons_list)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Edit value…")
        b.clicked.connect(lambda *_: self._edit_constraint(self.cons_list.currentRow()))
        row.addWidget(b)
        b = QtWidgets.QPushButton("Delete")
        b.clicked.connect(lambda *_: self._delete_constraint())
        row.addWidget(b)
        b = QtWidgets.QPushButton("Fix all points")
        b.setToolTip("Fixes all vertices and centres at their current coordinates")
        b.clicked.connect(lambda *_: self._fix_all())
        row.addWidget(b)
        f.addRow(row)
        self.implicit = QtWidgets.QCheckBox("Keep horizontals, verticals and tangencies")
        self.implicit.setToolTip("When a dimension changes or a vertex is moved, horizontal or vertical lines\n"
                                 "stay so and arcs stay tangent to the neighbouring curves")
        self.implicit.setChecked(True)
        self.implicit.toggled.connect(lambda on: setattr(self.model, "implicit", bool(on)))
        f.addRow(self.implicit)

        self._shape_head = QtWidgets.QLabel("<b>Shape</b>")
        f.addRow(self._shape_head)
        self.ftype = QtWidgets.QComboBox()
        self.ftype.addItem("Extrusion", "extrude")
        self.ftype.addItem("Revolution", "revolve")
        self.ftype.addItem("Sweep along a path", "path")
        from .widgets import model_dim
        self._planar = model_dim() != "3D" and not self.cut_mode
        self._axi = model_dim() == "AXI"
        if self._planar:                                  # 2D model: the profile itself (XY plane)
            self.ftype.clear()
            self.ftype.addItem("2D profile (XY plane" + (": x = radius, y = axis)" if model_dim() == "AXI" else ")"),
                               "planar")
        self.ftype.setCurrentIndex(max(self.ftype.findData(feat.get("type", "extrude")), 0))
        f.addRow("Type", self.ftype)
        self.direction = QtWidgets.QComboBox()
        for d, pl in sk.EXTRUDE_PLANE.items():
            self.direction.addItem(f"{d.upper()} (sketch in the {pl} plane)", d)
        self.direction.setCurrentIndex(max(self.direction.findData(feat.get("direction", "z")), 0))
        f.addRow("  extrusion direction", self.direction)
        self.depth = FloatEdit(float(feat.get("depth", 10e-3)) / self.unit, "depth")
        self.depth_label = QtWidgets.QLabel()
        f.addRow(self.depth_label, self.depth)
        self.plane = QtWidgets.QComboBox()
        for pl in sk.PLANES:
            self.plane.addItem(pl, pl)
        self.plane.setCurrentIndex(max(self.plane.findData(feat.get("plane", "XY")), 0))
        f.addRow("  sketch plane", self.plane)
        self.axis = QtWidgets.QComboBox()
        self.axis.addItem("vertical axis of the sketch (u = 0)", "v")
        self.axis.addItem("horizontal axis of the sketch (v = 0)", "u")
        self.axis.addItem("construction line of the sketch", "line")
        ax = feat.get("axis") or {"p1": [0.0, 0.0], "p2": [0.0, 1.0]}
        akind = "v" if np.allclose(ax["p1"], [0, 0]) and np.allclose(ax["p2"], [0, 1]) else \
            "u" if np.allclose(ax["p1"], [0, 0]) and np.allclose(ax["p2"], [1, 0]) else "line"
        self.axis.setCurrentIndex(max(self.axis.findData(akind), 0))
        f.addRow("  revolution axis", self.axis)
        self.angle = FloatEdit(float(feat.get("angle", 360.0)), "revolution angle")
        f.addRow("  angle (°): 90 = quarter, 360 = full", self.angle)
        # sweep along a path (planar sketch of tangent lines / arcs, or helix)
        self._path = copy.deepcopy(feat.get("path")) if feat.get("type") == "path" else \
            {"kind": "sketch", "plane": "XY", "entities": []}
        self.path_kind = QtWidgets.QComboBox()
        self.path_kind.addItem("sketched path (lines and tangent arcs)", "sketch")
        self.path_kind.addItem("helix (spring)", "helix")
        self.path_kind.setCurrentIndex(max(self.path_kind.findData(self._path.get("kind", "sketch")), 0))
        f.addRow("  path", self.path_kind)
        self.path_plane = QtWidgets.QComboBox()
        for pl in sk.PLANES:
            self.path_plane.addItem(pl, pl)
        self.path_plane.setCurrentIndex(max(self.path_plane.findData(self._path.get("plane", "XY")), 0))
        f.addRow("  path plane", self.path_plane)
        self.path_btn = QtWidgets.QPushButton("Edit path…")
        self.path_btn.clicked.connect(lambda *_: self._edit_path())
        self.path_lbl = QtWidgets.QLabel()
        row_ = QtWidgets.QHBoxLayout(); row_.addWidget(self.path_btn); row_.addWidget(self.path_lbl, 1)
        f.addRow("  path sketch", row_)
        self.hx_axis = QtWidgets.QComboBox()
        for a_ in "xyz":
            self.hx_axis.addItem(a_.upper(), a_)
        self.hx_axis.setCurrentIndex(max(self.hx_axis.findData(self._path.get("axis", "z")), 0))
        f.addRow("  helix axis", self.hx_axis)
        self.hx_r = FloatEdit(float(self._path.get("radius", 10e-3)) / self.unit, "helix radius")
        f.addRow(f"  helix radius ({self.uname})", self.hx_r)
        self.hx_p = FloatEdit(float(self._path.get("pitch", 5e-3)) / self.unit, "helix pitch")
        f.addRow(f"  helix pitch ({self.uname} per turn)", self.hx_p)
        self.hx_n = FloatEdit(float(self._path.get("turns", 3.0)), "number of turns")
        f.addRow("  number of turns", self.hx_n)
        self._path_rows = [self.path_kind, self.path_plane, self.path_btn, self.hx_axis, self.hx_r, self.hx_p,
                           self.hx_n]
        self.path_kind.currentIndexChanged.connect(lambda *_: self._feature_changed())
        self._path_label()
        self.ftype.currentIndexChanged.connect(lambda *_: self._feature_changed())
        self.direction.currentIndexChanged.connect(lambda *_: self._feature_changed())
        self.plane.currentIndexChanged.connect(lambda *_: self._feature_changed())
        self.axis.currentIndexChanged.connect(lambda *_: self._feature_changed())

        # mesh: Mesh tab (settings of the source kept as they are, defaults for a new part)
        self._mesh = {k: copy.deepcopy(v) for k, v in src.items() if k in MESH_KEYS}
        if not source:                                   # new part: default settings, free fallback
            self._mesh["mesh_auto"] = True
        for k, v in MESH_DEFAULTS.items():
            self._mesh.setdefault(k, v)
        from .widgets import model_dim as _md
        from ..case import default_element
        if _md() != "3D" and str(self._mesh.get("element", ""))[:3] not in ("CPE", "CPS", "CAX"):
            self._mesh["element"] = default_element(_md())       # 2D model: 2D elements
        self._mesh_head = QtWidgets.QLabel("<b>Mesh</b>")
        f.addRow(self._mesh_head)
        self.mesh_note = QtWidgets.QLabel("")
        self.mesh_note.setWordWrap(True)
        f.addRow(self.mesh_note)
        self.mesh_info = QtWidgets.QLabel("")
        self.mesh_info.setWordWrap(True)
        f.addRow(self.mesh_info)
        self._mesh_note()
        help_ = QtWidgets.QLabel(
            "<small>Left click: point (snapped to vertices in green, otherwise to the grid); right click or Esc: "
            "end of the polyline; wheel: zoom; right / middle drag: pan; Select tool: "
            "drag a vertex, double-click to edit, Del to erase; Dimension tool: an arc or a circle "
            "(radius), or a first object then a second one — point + point: distance, point + line: distance to the "
            "line, line + line: distance (parallel) or angle, line + click in empty space: length; "
            "double-click a dimension to edit it; Horizontal / Vertical: click a line; Fix tool: locks a point at its current coordinates; Tangent arc: start from "
            "the end of a line or an arc. Closed loops form the profile, inner loops "
            "are holes.</small>")
        help_.setWordWrap(True)
        f.addRow(help_)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

        if self.cut_mode:                                    # pocket sketch: shape and mesh hidden
            from .widgets import show_rows
            show_rows(f, [self._shape_head, self.ftype, self.direction, self.depth, self.plane, self.axis, self.angle,
                          self._mesh_head, self.mesh_note, self.mesh_info] + self._path_rows, False)
            self.depth_label.setVisible(False)
            if self.path_mode:
                help2 = QtWidgets.QLabel("<small>Draw the sweep path: lines and arcs end to end, tangent at the "
                                         "junctions (use 'Tangent arc' for the bends; a circle gives a closed "
                                         "ring). The profile starts at the first point of the path, "
                                         "perpendicular to it.</small>")
                help2.setWordWrap(True)
                f.addRow(help2)
            elif self.model.reference:
                help2 = QtWidgets.QLabel("<small>Grey dashed lines: outline of the part in the sketch plane "
                                         "(reference, not part of the pocket sketch; their vertices and centres "
                                         "are snap points). Draw one or more closed profiles: the material "
                                         "inside is removed.</small>")
                help2.setWordWrap(True)
                f.addRow(help2)
        self.set_tool("line" if not self.model.entities else "select")
        if partition_mode:                                   # Mesh tab: drawing of partitions
            self.part_mode.setChecked(True)
            self.set_tool("line")
            self.setWindowTitle("Partition the face — draw partition lines on the profile")
        if self._planar:
            from .widgets import show_rows
            show_rows(f, [self.direction, self.depth, self.plane, self.axis, self.angle] + self._path_rows, False)
            self.depth_label.setVisible(False)
        self._unit_labels()
        self._feature_changed()
        self._sketch_changed()
        QtCore.QTimer.singleShot(0, self.canvas.fit)

    # ------------------------------------------------------------------ sketch
    def set_tool(self, key):
        """Select a drawing tool (button state updated)."""
        self.model.set_tool(key)
        for k, b in self.tool_buttons.items():
            b.setChecked(k == key)
        self._update_status()
        self.canvas.update()

    def _delete(self):
        """Delete the selected entities."""
        if self.model.delete_selected():
            self._sketch_changed()

    def _undo(self):
        """Undo."""
        self.model.undo(); self._sketch_changed()

    def _redo(self):
        """Redo."""
        self.model.redo(); self._sketch_changed()

    def _clear(self):
        """Clear the sketch."""
        self.model.clear(); self._sketch_changed()

    def _fit(self):
        """Fit the view."""
        self.canvas.fit()

    def _load_template(self):
        """Load the chosen sketch template."""
        k = self.template.currentData()
        if not k:
            return
        self.model.load_template(k)
        self.template.blockSignals(True); self.template.setCurrentIndex(0); self.template.blockSignals(False)
        self._sketch_changed()
        self.canvas.fit()

    def _grid_changed(self):
        """Grid step / snapping changed."""
        try:
            g = self.grid.value()
        except ValueError:
            return
        if g > 0:
            self.model.grid = g * self.unit
            self.canvas.update()

    def _unit_labels(self):
        """Labels showing the display unit."""
        u = self.uname
        self.coord_label.setText(f"Point (u, v) [{u}]:")
        self.fillet_unit.setText(u)
        self.depth_label.setText(f"  depth ({u}, < 0: opposite direction)")

    def _unit_changed(self):
        """Display unit changed: fields converted."""
        new = self.unit_combo.currentData()
        fac = UNITS[new]
        vals = {}
        for fld in (self.depth, self.grid, self.fillet_r):
            try:
                vals[fld] = fld.value() * self.unit
            except ValueError:
                vals[fld] = None
        self.uname, self.unit = new, fac
        for fld, v in vals.items():
            if v is not None:
                fld.setValue(v / fac)
        self.canvas.unit = fac
        self._unit_labels()
        self._fill_constraints()
        self._update_status()

    def _typed_point(self):
        """Add the point typed in the coordinate field (absolute or @relative)."""
        last = self.model.pending[-1] if self.model.pending else None
        try:
            p = parse_point(self.coord.text(), last, self.unit)
            if self.model.tool == "select":
                raise ValueError("choose a drawing tool first")
            self._sync_fillet()
            if self.model.click(p, tol=1e-9 * max(self.unit, abs(p[0]) + abs(p[1]))):
                self._sketch_changed()
        except (ValueError, sk.SketchError) as exc:
            self._canvas_error(str(exc), getattr(exc, "points", []))
            return
        self.coord.clear()
        self.canvas.update()
        self._update_status()

    def _sync_fillet(self):
        """Copy the fillet radius field into the model."""
        try:
            self.model.fillet_radius = self.fillet_r.value() * self.unit
        except ValueError:
            pass

    def _edit_entity(self, i):
        """Edit the coordinates of entity i in a dialog."""
        d = EntityDialog(self.model.entities[i], self.unit, self.uname, self)
        if d.exec():
            self.model.replace(i, d.entity())
            self._sketch_changed()

    def _canvas_error(self, msg, points=()):
        """Show a sketch error and highlight its points."""
        self.status.setText(f"<span style='color:#b00'>⚠ {msg}</span>")
        self.canvas.bad_points = list(points)
        self.canvas.update()

    def _sketch_changed(self):
        """Sketch changed: status of the profile, constraints list, preview and canvas refreshed."""
        self._sync_fillet()
        ok, msg, pts = sk.profile_status(self.model.entities)
        self.canvas.bad_points = pts
        self.canvas.mesh2d = None
        color = "#1a7a1a" if ok else "#b00"
        self.status.setText(f"<span style='color:{color}'>{'✓' if ok else '⚠'} {msg}</span>")
        self.mesh_info.setText("")
        self._fill_constraints()
        self._feature_changed()
        self.canvas.update()

    def _update_status(self):
        """Refresh the prompt of the current tool."""
        self._sync_fillet()
        self.prompt.setText(self.model.prompt() or "")
        c = self.canvas.cursor
        if c is not None:
            txt = f"u = {c[0] / self.unit:.5g}, v = {c[1] / self.unit:.5g} {self.uname}"
            if self.model.pending:
                a = self.model.pending[-1]
                L = math.hypot(c[0] - a[0], c[1] - a[1]) / self.unit
                txt += f"   (length {L:.5g})"
            self.cursor_label.setText(txt)
        if self.model.tool == "select" and len(self.model.selected) == 1:
            i = next(iter(self.model.selected))
            if i < len(self.model.entities):
                self.prompt.setText(f"Selection: {self.model.describe(i, self.unit, self.uname)}")

    # ------------------------------------------------------------------ constraints and dimensions
    def _fill_constraints(self):
        """Refill the list of constraints and dimensions."""
        cur = self.cons_list.currentRow()
        self.cons_list.clear()
        for k in range(len(self.model.constraints)):
            self.cons_list.addItem(self.model.constraint_text(k, self.unit, self.uname))
        if 0 <= cur < len(self.model.constraints):
            self.cons_list.setCurrentRow(cur)

    def _ask_value(self, title, current, angle=False):
        """Ask for a dimension value (length in display units or angle)."""
        if angle:
            v, ok = QtWidgets.QInputDialog.getDouble(self, title, "Angle (°):", current, 1e-6, 179.999999, 6)
            return v if ok else None
        v, ok = QtWidgets.QInputDialog.getDouble(self, title, f"Value ({self.uname}):", current / self.unit,
                                                 1e-9, 1e12, 6)
        return v * self.unit if ok else None

    def _choose(self, title, labels):
        """Ask the user to choose among labels; index or None."""
        item, ok = QtWidgets.QInputDialog.getItem(self, "Dimension", title, labels, 0, False)
        return labels.index(item) if ok and item in labels else None

    def _dim_tool(self, p, tol):
        """Dimension tool: a point or a line, then a second point or a second line (or a click in empty space for
        the length of a line); arc / circle: radius.
        """
        m = self.model
        K = sk_constraints.DIM_KINDS
        try:
            r = m.dim_click(p, tol)
            if r is None:
                self._update_status()
                return
            spec = None
            if r[0] in ("length", "radius"):
                spec = dict(kind=r[0], ent=r[1])
            elif r[0] == "distance":
                kinds = ["distance", "hdist", "vdist"]
                i = self._choose("Distance type:", [K[k] for k in kinds])
                if i is not None:
                    spec = dict(kind=kinds[i], refs=[r[1], r[2]])
            elif r[0] == "pl_dist":
                spec = dict(kind="pl_dist", refs=[r[1]], ent=r[2])
            elif r[0] == "ll":
                if r[3]:
                    spec = dict(kind="ll_dist", ents=[r[1], r[2]])
                else:
                    i = self._choose("Dimension between two lines:", ["Angle", "Distance (the lines become parallel)"])
                    if i is not None:
                        spec = dict(kind="angle" if i == 0 else "ll_dist", ents=[r[1], r[2]])
            if spec is None:
                return
            kind = spec.pop("kind")
            c = {"type": kind, **spec}
            cur = sk_constraints.measure(m.entities, c)
            v = self._ask_value(K[kind], cur if cur > 0 else self.unit, angle=kind == "angle")
            if v is not None:
                m.add_dimension(kind, v, **spec)
        except sk.SketchError as exc:
            m.cancel()
            self._canvas_error(str(exc), exc.points)
            return
        self._sketch_changed()

    def _edit_constraint(self, k):
        """Edit the value of the constraint k (dimensions) or toggle it."""
        m = self.model
        if not 0 <= k < len(m.constraints):
            return
        c = m.constraints[k]
        if c["type"] in ("fixed", "horizontal", "vertical"):
            self._canvas_error("constraint without a value: delete it (list) or click again with the same tool "
                               "to remove it")
            return
        v = self._ask_value(sk_constraints.DIM_KINDS[c["type"]], float(c["value"]), angle=c["type"] == "angle")
        if v is None:
            return
        try:
            m.set_value(k, v)
        except sk.SketchError as exc:
            self._canvas_error(str(exc), exc.points)
            return
        self._sketch_changed()

    def _delete_constraint(self):
        """Delete the selected constraint."""
        k = self.cons_list.currentRow()
        if 0 <= k < len(self.model.constraints):
            self.model.delete_constraint(k)
            self._sketch_changed()

    def _fix_all(self):
        """Fix all the vertices of the sketch at their current coordinates."""
        m = self.model
        done = {tuple(np.round(q, 15)) for q in m.fixed_points()}
        pts = []
        for v in m.vertices():
            key = tuple(np.round(v, 15))
            if key not in done:
                done.add(key); pts.append(v)
        for v in pts:
            m.toggle_fixed(v, 1e-12)
        self._sketch_changed()

    # ------------------------------------------------------------------ shape / mesh
    def _axis(self):
        """Revolution axis {"p1", "p2"} chosen (construction line, u or v axis)."""
        k = self.axis.currentData()
        if k == "v":
            return {"p1": [0.0, 0.0], "p2": [0.0, 1.0]}
        if k == "u":
            return {"p1": [0.0, 0.0], "p2": [1.0, 0.0]}
        return self.model.construction_axis()

    def _feature_changed(self):
        """Shape changed: options shown, revolution axis drawn, preview refreshed."""
        if self.cut_mode:
            self.canvas.labels = self._labels
            self.canvas.axis_line = self._cut_axis_line
            self.canvas.update()
            return
        if self.ftype.currentData() == "planar":
            self.canvas.labels = ("R", "Y") if getattr(self, "_axi", False) else ("X", "Y")
            self.canvas.axis_line = ([0.0, 0.0], [0.0, 1.0]) if getattr(self, "_axi", False) else None
            self.canvas.update()
            return
        rev = self.ftype.currentData() == "revolve"
        path = self.ftype.currentData() == "path"
        helix = self.path_kind.currentData() == "helix"
        for w in (self.direction, self.depth):
            w.setEnabled(not rev and not path)
        for w in (self.plane, self.axis, self.angle):
            w.setEnabled(rev)
        self.path_kind.setEnabled(path)
        for w in (self.path_plane, self.path_btn):
            w.setEnabled(path and not helix)
        for w in (self.hx_axis, self.hx_r, self.hx_p, self.hx_n):
            w.setEnabled(path and helix)
        feat = {"type": "revolve", "plane": self.plane.currentData()} if rev else \
            {"type": "extrude", "direction": self.direction.currentData()}
        if path:
            feat = {"type": "path"}
        self.canvas.labels = sk.plane_labels(feat)
        self.canvas.axis_line = None
        if rev:
            ax = self._axis()
            if ax is not None:
                self.canvas.axis_line = (ax["p1"], ax["p2"])
        self.canvas.update()

    def _mesh_note(self):
        """Note on the mesh settings of the part (automatic or set in the Mesh tab)."""
        m = self._mesh
        if m.get("mesh_auto"):
            self.mesh_note.setText("The part is created <b>without mesh</b> (geometry only): mesh settings, "
                                   "partitions and preview in the Mesh tab (Edit mesh…).")
            return
        div = (f"element size {m.get('element_size', 0) / self.unit:.4g} {self.uname}" if m.get("sizing") == "size"
               else f"{m.get('n_plan', 10)} × {m.get('n_path', 10)} elements")
        self.mesh_note.setText(f"{sk.MESH_TYPES.get(m.get('mesh_type', 'structured'), '').split(' (')[0].split(':')[0]}, "
                               f"{m.get('element', 'C3D8R')}, {div}.<br><i>Mesh settings and preview: Mesh tab "
                               "(Edit mesh…).</i>")

    def _path_label(self):
        """Label describing the sweep path."""
        n = len([e for e in self._path.get("entities") or [] if not e.get("construction")])
        self.path_lbl.setText(f"{n} entit{'y' if n == 1 else 'ies'} in the {self._path.get('plane', 'XY')} plane"
                              if n else "<i>no path drawn</i>")

    def _edit_path(self):
        """Sketch of the path (chosen plane): chained tangent lines and arcs; the profile is placed at the start of
        the path, perpendicular to the tangent.
        """
        pl = self.path_plane.currentData()
        iu, iv, _ = sk.PLANES[pl]
        d = GeometryDialog({"sketch": {"entities": [e for e in self._path.get("entities") or []],
                                       "unit": self.uname}}, parent=self, path_mode=True,
                           labels=("XYZ"[iu], "XYZ"[iv]), title=f"Sweep path — {pl} plane")
        if d.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self._path = {"kind": "sketch", "plane": pl, "entities": d.sketch_dict()["entities"]}
            self._path_label()

    def feature(self) -> dict:
        """Feature dict (extrusion, revolution or path / helix; 2D models: planar) from the widgets."""
        if self.ftype.currentData() == "planar":
            return {"type": "planar"}
        if self.ftype.currentData() == "path":
            if self.path_kind.currentData() == "helix":
                f = {"type": "path", "path": {"kind": "helix", "axis": self.hx_axis.currentData(),
                                              "radius": self.hx_r.value() * self.unit,
                                              "pitch": self.hx_p.value() * self.unit, "turns": self.hx_n.value()}}
            else:
                f = {"type": "path", "path": {**self._path, "kind": "sketch",
                                              "plane": self.path_plane.currentData()}}
            sk.check_feature(f)
            return f
        if self.ftype.currentData() == "extrude":
            f = {"type": "extrude", "direction": self.direction.currentData(), "depth": self.depth.value() * self.unit}
        else:
            ax = self._axis()
            if ax is None:
                raise ValueError("revolution: draw a construction line ('Construction (axis)' tool) "
                                 "or choose an axis of the sketch")
            f = {"type": "revolve", "plane": self.plane.currentData(), "axis": ax, "angle": self.angle.value()}
        sk.check_feature(f)
        return f

    def source(self) -> dict:
        """Sketch source of the part (sketch, feature, kept pockets / planes and mesh settings)."""
        src = {"source": "sketch",
               "sketch": {"entities": copy.deepcopy(self.model.entities), "unit": self.uname,
                          "constraints": copy.deepcopy(self.model.constraints),
                          "grid": self.model.grid / self.unit, "snap": self.model.snap_grid},
               "feature": self.feature(), **copy.deepcopy(self._mesh), **copy.deepcopy(self._features)}
        return src

    def sketch_dict(self) -> dict:
        """Sketch only (pocket): entities, unit, constraints."""
        return {"entities": copy.deepcopy(self.model.entities), "unit": self.uname,
                "constraints": copy.deepcopy(self.model.constraints), "grid": self.model.grid / self.unit,
                "snap": self.model.snap_grid}

    def preview_mesh(self):
        """Profile mesh shown on the sketch and size of the 3D mesh."""
        try:
            src = self.source()
            a = sk.analyze(src["sketch"]["entities"])
            h, _ = sk.sizes(src, a)
            if src["mesh_type"] not in ("free3d", "random"):
                quads = src["element"] != "C3D4" or src["mesh_type"] in ("structured", "perturbed", "radial")
                if src["mesh_type"] == "radial":
                    nodes2d, cells, _, _ = sk.radial_profile(src["sketch"]["entities"], h, src["radial_factor"],
                                                             src["radial_bias"], src["radial_outline"],
                                                             src["radial_rounding"])
                else:
                    nodes2d, cells, _ = sk.mesh_profile(src["sketch"]["entities"], h, src["mesh_type"], quads)
                self.canvas.mesh2d = (nodes2d, cells)
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                nodes, blocks, warns = sk.build(src)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except (ValueError, sk.SketchError, RuntimeError) as exc:
            self.mesh_info.setText(f"<span style='color:#b00'>⚠ {exc}</span>")
            self.canvas.bad_points = list(getattr(exc, "points", []))
            self.canvas.update()
            return None
        ne = sum(c.shape[0] for _, c in blocks)
        txt = f"<b>{nodes.shape[0]}</b> nodes, <b>{ne}</b> elements (" + \
            " + ".join(f"{c.shape[0]} {t}" for t, c in blocks) + ")"
        if self.canvas.mesh2d is not None:
            txt += f" ({self.canvas.mesh2d[1].shape[0]} in the profile)"
        for w in warns:
            txt += (f"<br><span style='color:#1a5a9a'>ℹ {w}</span>" if "hybrid" in w
                    else f"<br><span style='color:#b05000'>⚠ {w}</span>")
        self.mesh_info.setText(txt)
        self.canvas.update()
        return nodes, blocks

    def result_geometry(self):
        """(name, material, source); raises ValueError if the input is invalid."""
        src = self.source()
        sk.analyze(src["sketch"]["entities"])
        name = self.name.text().strip() if self.name is not None else ""
        if self.name is not None:
            if not name:
                raise ValueError("empty part name")
            if "." in name:
                raise ValueError("the part name must not contain a dot")
        mat = self.material.currentData() if self.material is not None else ""
        return name, mat or "", src

    def _accept(self, *_):
        """Validation: geometry only (closed profile, shape, buildable volume). The mesh is set up and built in the
        Mesh tab: no mesh is made here.
        """
        if self.path_mode:                                   # path: chain of tangent curves
            from ..pathsweep import _chain
            try:
                _chain(self.model.entities)
            except sk.SketchError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid path", str(exc))
                return
            self.accept()
            return
        if self.cut_mode:                                    # pocket: closed profile
            try:
                sk.analyze(self.model.entities)
            except sk.SketchError as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid sketch", str(exc))
                self.canvas.bad_points = list(exc.points); self.canvas.update()
                return
            self.accept()
            return
        try:
            src = self.result_geometry()[2]
            sk.display_surface(src)                          # volume of the shape (checks the extrusion / revolution)
        except (ValueError, sk.SketchError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid geometry", str(exc))
            self.canvas.bad_points = list(getattr(exc, "points", []))
            self.canvas.update()
            return
        self.accept()

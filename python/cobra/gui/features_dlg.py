"""Parts tab: construction planes and pockets (material removal) of sketched parts.

Both windows are non-modal: the 3D view stays accessible to pick a face of the part ("From face...", "Select
face..."). They work on a copy of the source of the part; the part is only modified on validation (callback
on_done(source)).
"""
from __future__ import annotations

import copy

import numpy as np

from PySide6 import QtCore, QtWidgets

from .. import features as ft
from .. import sketch as sk
from .widgets import FloatEdit, show_rows, shrink

UNITS = {"mm": 1e-3, "m": 1.0}


def _unit_of(src):
    """(length factor, unit name) of the display unit of a source."""
    u = (src.get("sketch") or {}).get("unit", "mm")
    return UNITS.get(u, 1e-3), u if u in UNITS else "mm"


def parse_xyz(text, unit):
    """Point "x, y, z" in display units -> metres (ValueError if not 3 numbers)."""
    parts = [p for p in str(text).replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"point expected as x, y, z: {text!r}")
    return [float(p.replace(",", ".")) * unit for p in parts]


def fmt_xyz(p, unit):
    """Point in metres -> text "x, y, z" in display units."""
    return ", ".join(f"{float(c) / unit:.6g}" for c in p)


def _fill_planes(combo, src, current=None, upto=None):
    """Fill a combo with the planes available in the source (before upto), selecting current."""
    combo.blockSignals(True)
    combo.clear()
    for n in ft.plane_names(src, upto=upto):
        lab = {"XY": "XY (principal plane)", "YZ": "YZ (principal plane)", "XZ": "XZ (principal plane)"}.get(n, n)
        combo.addItem(lab, n)
    i = combo.findData(current) if current is not None else 0
    combo.setCurrentIndex(max(i, 0))
    combo.blockSignals(False)


class DatumPlaneDialog(QtWidgets.QDialog):
    """Construction plane: offset, on a face, 3 points, angle about an axis, tangent to a cylinder, normal to a
    line, mid-plane. on_done(datum) on validation.
    """

    def __init__(self, app, part_name, src, index=None, on_done=None, parent=None):
        """Dialog for a new plane (index None) or the plane index of the source src of part_name."""
        super().__init__(parent)
        self.app, self.part_name, self.on_done = app, part_name, on_done
        self.src = copy.deepcopy(src)
        self.index = index
        self.unit, self.uname = _unit_of(src)
        d = copy.deepcopy(ft.datums(src)[index]) if index is not None else \
            {"name": ft.unique_name(src, "Plane"), "type": "offset", "ref": "XY", "offset": 0.0}
        self.old_name = d["name"] if index is not None else None
        self.setWindowTitle(f"Datum plane — part '{part_name}'")
        u = self.uname
        f = QtWidgets.QFormLayout(self)
        self._form = f
        self.name = QtWidgets.QLineEdit(d["name"])
        f.addRow("Name", self.name)
        self.dtype = QtWidgets.QComboBox()
        for k, lab in ft.DATUM_TYPES.items():
            self.dtype.addItem(lab, k)
        self.dtype.setCurrentIndex(max(self.dtype.findData(d.get("type", "offset")), 0))
        f.addRow("Type", self.dtype)
        upto = d["name"] if index is not None else None
        self.ref = QtWidgets.QComboBox(); _fill_planes(self.ref, src, d.get("ref", "XY"), upto)
        f.addRow("Reference plane", self.ref)
        self.ref2 = QtWidgets.QComboBox(); _fill_planes(self.ref2, src, d.get("ref2", "XY"), upto)
        f.addRow("Second plane", self.ref2)
        # picked face
        self._face = {k: d[k] for k in ("origin", "normal", "u") if k in d} if d.get("type") == "face" else {}
        row = QtWidgets.QHBoxLayout()
        self.face_btn = QtWidgets.QPushButton("Select face…")
        self.face_btn.setToolTip("Click a face of the part in the 3D view: plane of a flat face, or tangent\n"
                                 "plane at the clicked point of a cylindrical face")
        self.face_btn.clicked.connect(lambda *_: self._pick_face())
        row.addWidget(self.face_btn)
        self.face_lab = QtWidgets.QLabel("")
        row.addWidget(self.face_lab, 1)
        self.face_row = QtWidgets.QWidget(); self.face_row.setLayout(row)
        f.addRow("Face", self.face_row)
        # points
        self.p1 = QtWidgets.QLineEdit(fmt_xyz(d.get("p1", [0, 0, 0]), self.unit))
        self.p2 = QtWidgets.QLineEdit(fmt_xyz(d.get("p2", [1e-2, 0, 0]), self.unit))
        self.p3 = QtWidgets.QLineEdit(fmt_xyz(d.get("p3", [0, 1e-2, 0]), self.unit))
        for w, lab in ((self.p1, "Point 1"), (self.p2, "Point 2"), (self.p3, "Point 3")):
            w.setToolTip(f"x, y, z in {u} (part coordinates)")
            f.addRow(f"{lab} (x, y, z) [{u}]", w)
        self.axis = QtWidgets.QComboBox()
        for k, lab in (("X", "X axis (through the origin)"), ("Y", "Y axis (through the origin)"),
                       ("Z", "Z axis (through the origin)"), ("line", "Line point 1 → point 2")):
            self.axis.addItem(lab, k)
        self.axis.setCurrentIndex(max(self.axis.findData(d.get("axis", "X")), 0))
        f.addRow("Rotation axis", self.axis)
        self.cyl = QtWidgets.QComboBox()
        self._cyls = ft.cylinders(src)
        cur = d.get("cyl")
        if cur is not None and not any(np.allclose(c["C"], cur["C"]) and np.isclose(c["R"], cur["R"])
                                       for c in self._cyls):
            self._cyls.append({"label": f"picked cylinder (R = {float(cur['R']) / self.unit:.4g} {u})", **cur})
        for c in self._cyls:
            self.cyl.addItem(c["label"], c)
        if cur is not None:
            for i, c in enumerate(self._cyls):
                if np.allclose(c["C"], cur["C"]) and np.isclose(c["R"], cur["R"]) and np.allclose(c["A"], cur["A"]):
                    self.cyl.setCurrentIndex(i)
        f.addRow("Cylindrical face", self.cyl)
        self.angle = FloatEdit(float(d.get("angle", 0.0)), "angle")
        self.angle_label = QtWidgets.QLabel("Angle (°)")
        f.addRow(self.angle_label, self.angle)
        self.t = FloatEdit(float(d.get("t", 0.0)), "position on the line")
        f.addRow("Position on the line (0 = point 1, 1 = point 2)", self.t)
        self.offset = FloatEdit(float(d.get("offset", 0.0)) / self.unit, "offset")
        f.addRow(f"Offset along the normal [{u}]", self.offset)
        self.flip = QtWidgets.QCheckBox("Flip the normal")
        self.flip.setChecked(bool(d.get("flip")))
        f.addRow(self.flip)
        self.rot = FloatEdit(float(d.get("rotate", 0.0)), "rotation of the sketch axes")
        f.addRow("Rotation of the sketch axes U, V in the plane (°)", self.rot)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        f.addRow(self.info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        for w in (self.dtype, self.ref, self.ref2, self.axis, self.cyl):
            w.currentIndexChanged.connect(lambda *_: self._changed())
        for w in (self.p1, self.p2, self.p3, self.angle, self.t, self.offset, self.rot):
            w.textChanged.connect(lambda *_: self._update_info())
        self.flip.toggled.connect(lambda *_: self._update_info())
        self.finished.connect(lambda *_: self._cancel_pick())
        self._changed()

    def _cancel_pick(self):
        """Cancel a face pick in progress in the 3D view."""
        if self.app is not None and hasattr(self.app, "_face_pick_cancel"):
            self.app._face_pick_cancel()

    def _changed(self):
        """Show the rows relevant to the plane type and refresh the information."""
        t = self.dtype.currentData()
        f = self._form
        show_rows(f, [self.ref], t in ("offset", "angle", "mid"))
        show_rows(f, [self.ref2], t == "mid")
        show_rows(f, [self.face_row], t in ("face", "tangent"))
        show_rows(f, [self.p1, self.p2], t in ("3points", "normal") or (t == "angle" and self.axis.currentData() == "line"))
        show_rows(f, [self.p3], t == "3points")
        show_rows(f, [self.axis], t == "angle")
        show_rows(f, [self.cyl], t == "tangent")
        show_rows(f, [self.angle], t in ("angle", "tangent"))
        self.angle_label.setText("Azimuth on the cylinder (°)" if t == "tangent" else "Rotation angle (°)")
        show_rows(f, [self.t], t == "normal")
        self._update_info()
        shrink(self)

    def _pick_face(self):
        """Start picking a face in the 3D view."""
        if self.app is None or not hasattr(self.app, "start_face_pick"):
            return
        self.app.start_face_pick(self.part_name, self.src, self._face_picked)

    def _face_picked(self, pick):
        """A face was picked: fill the origin / normal (or the cylinder for a tangent plane)."""
        if pick is None:
            return
        if pick.get("cyl") is not None and self.dtype.currentData() in ("tangent", "face"):
            c = pick["cyl"]
            if not any(np.allclose(x["C"], c["C"]) and np.isclose(x["R"], c["R"]) for x in self._cyls):
                self._cyls.append(c)
                self.cyl.addItem(c["label"], c)
            for i, x in enumerate(self._cyls):
                if np.allclose(x["C"], c["C"]) and np.isclose(x["R"], c["R"]):
                    self.cyl.setCurrentIndex(i)
            self.dtype.setCurrentIndex(self.dtype.findData("tangent"))
            self.angle.setValue(round(ft.cylinder_angle(c, pick["point"]), 6))
            self.face_lab.setText(f"cylindrical face: {c['label']}")
        else:
            self._face = {"origin": list(pick["point"]), "normal": list(pick["normal"])}
            self.dtype.setCurrentIndex(self.dtype.findData("face"))
            self.face_lab.setText(f"flat face, normal ({', '.join(f'{c:.3g}' for c in pick['normal'])})")
        self._changed()
        self.raise_()

    def datum(self) -> dict:
        """Plane dict from the widgets (SketchError / ValueError on invalid values)."""
        t = self.dtype.currentData()
        name = self.name.text().strip()
        if not name:
            raise ValueError("empty plane name")
        if name in ft.PRINCIPAL:
            raise ValueError(f"'{name}' is the name of a principal plane")
        others = {x.get("name") for i, x in enumerate(ft.datums(self.src)) if i != self.index}
        others |= {c.get("name") for c in self.src.get("cuts") or []}
        if name in others:
            raise ValueError(f"a plane or a pocket is already called '{name}'")
        d = {"name": name, "type": t}
        if t in ("offset", "angle", "mid"):
            d["ref"] = self.ref.currentData()
        if t == "mid":
            d["ref2"] = self.ref2.currentData()
        if t == "face":
            if not self._face:
                raise ValueError("select a face in the 3D view (Select face…)")
            d.update(copy.deepcopy(self._face))
        if t in ("3points", "normal") or (t == "angle" and self.axis.currentData() == "line"):
            d["p1"] = parse_xyz(self.p1.text(), self.unit)
            d["p2"] = parse_xyz(self.p2.text(), self.unit)
        if t == "3points":
            d["p3"] = parse_xyz(self.p3.text(), self.unit)
        if t == "angle":
            d["axis"] = self.axis.currentData()
            d["angle"] = self.angle.value()
        if t == "tangent":
            c = self.cyl.currentData()
            if c is None:
                raise ValueError("no cylindrical face: select one in the 3D view (Select face…)")
            d["cyl"] = {"C": list(c["C"]), "A": list(c["A"]), "R": float(c["R"])}
            d["angle"] = self.angle.value()
        if t == "normal":
            d["t"] = self.t.value()
        if self.offset.value():
            d["offset"] = self.offset.value() * self.unit
        if self.flip.isChecked():
            d["flip"] = True
        if self.rot.value():
            d["rotate"] = self.rot.value()
        return d

    def _update_info(self):
        """Show the resulting frame (origin, normal) or the error."""
        try:
            fr = ft.compute_datum(self.src, self.datum())
        except (ValueError, sk.SketchError, KeyError) as exc:
            self.info.setText(f"<span style='color:#b00'>⚠ {exc}</span>")
            return None
        u = self.unit
        self.info.setText(f"Origin ({fmt_xyz(fr.O, u)}) {self.uname}<br>Normal N ({', '.join(f'{c + 0.0:.4g}' for c in fr.N)})"
                          f"<br>Sketch axes U ({', '.join(f'{c + 0.0:.3g}' for c in fr.U)}), "
                          f"V ({', '.join(f'{c + 0.0:.3g}' for c in fr.V)})")
        return fr

    def _ok(self, *_):
        """Validate: check the plane and call on_done."""
        try:
            d = self.datum()
            ft.compute_datum(self.src, d)
        except (ValueError, sk.SketchError, KeyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Datum plane", str(exc))
            return
        if self.on_done is not None:
            self.on_done(d, self.old_name)
        self.accept()


class PocketDialog(QtWidgets.QDialog):
    """Pocket: sketch on a plane (principal, construction or face of the part), extruded (blind, through, both
    sides, symmetric) or revolved, material removed. on_done(source) on validation.
    """

    def __init__(self, app, part_name, src, index=None, on_done=None, parent=None):
        """Dialog for a new pocket (index None) or the pocket index of the source src of part_name."""
        super().__init__(parent)
        self.app, self.part_name, self.on_done = app, part_name, on_done
        self.src = copy.deepcopy(src)
        self.index = index
        self.unit, self.uname = _unit_of(src)
        u = self.uname
        cut = copy.deepcopy(src["cuts"][index]) if index is not None else \
            {"name": ft.unique_name(src, "Pocket"), "op": "extrude", "plane": "XY",
             "sketch": {"entities": [], "unit": u}, "extent": "blind", "depth": 5e-3, "angle": 360.0}
        self.cut = cut
        self._reverse_set = index is not None or "reverse" in cut
        self.setWindowTitle(f"Pocket (cut) — part '{part_name}'")
        f = QtWidgets.QFormLayout(self)
        self._form = f
        self.name = QtWidgets.QLineEdit(cut["name"])
        f.addRow("Name", self.name)
        self.op = QtWidgets.QComboBox()
        self.op.addItem("Extruded cut", "extrude")
        self.op.addItem("Revolved cut", "revolve")
        self.op.setCurrentIndex(max(self.op.findData(cut.get("op", "extrude")), 0))
        f.addRow("Operation", self.op)
        self.plane = QtWidgets.QComboBox()
        _fill_planes(self.plane, self.src, cut.get("plane", "XY"))
        f.addRow("Sketch plane", self.plane)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("From face…")
        b.setToolTip("Click a face of the part in the 3D view: a datum plane is created on it (flat face: plane of\n"
                     "the face, normal pointing outwards; cylindrical face: tangent plane at the clicked point)")
        b.clicked.connect(lambda *_: self._from_face())
        row.addWidget(b)
        b = QtWidgets.QPushButton("New datum plane…")
        b.clicked.connect(lambda *_: self._new_plane())
        row.addWidget(b)
        row.addStretch(1)
        f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Sketch…")
        b.setToolTip("Draw the profile of the pocket in the sketch plane (the outline of the part in this plane is\n"
                     "shown as reference)")
        b.clicked.connect(lambda *_: self._edit_sketch())
        row.addWidget(b)
        self.sk_info = QtWidgets.QLabel("")
        self.sk_info.setWordWrap(True)
        row.addWidget(self.sk_info, 1)
        f.addRow("Profile", row)
        self.extent = QtWidgets.QComboBox()
        for k, lab in ft.EXTENTS.items():
            self.extent.addItem(lab, k)
        self.extent.setCurrentIndex(max(self.extent.findData(cut.get("extent", "blind")), 0))
        f.addRow("Extent", self.extent)
        self.depth = FloatEdit(float(cut.get("depth", 5e-3)) / self.unit, "depth")
        f.addRow(f"Depth [{u}]", self.depth)
        self.axis = QtWidgets.QComboBox()
        self._picked = None                              # axis picked with the mouse on the part (u, v of the plane)
        arow = QtWidgets.QHBoxLayout()
        arow.addWidget(self.axis, 1)
        self.axis_pick = QtWidgets.QPushButton("Select line…")
        self.axis_pick.setToolTip("Click a straight line (edge) of the part in the 3D view: it becomes the revolution\n"
                                  "axis (projected onto the sketch plane)")
        self.axis_pick.clicked.connect(lambda *_: self._pick_axis())
        arow.addWidget(self.axis_pick)
        self.axis_row = QtWidgets.QWidget(); self.axis_row.setLayout(arow)
        f.addRow("Revolution axis", self.axis_row)
        self.angle = FloatEdit(float(cut.get("angle", 360.0)), "angle")
        f.addRow("Angle (°)", self.angle)
        self.reverse = QtWidgets.QCheckBox("Reverse direction")
        self.reverse.setToolTip("Extruded cut: material removed on the +N side of the plane instead of the -N side\n"
                                "(default: towards the part). Revolved cut: opposite rotation.")
        self.reverse.setChecked(bool(cut.get("reverse")))
        self._auto_rev = False
        self.reverse.toggled.connect(lambda *_: (None if self._auto_rev else setattr(self, "_reverse_set", True),
                                                 self._update_info()))
        f.addRow(self.reverse)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        f.addRow(self.info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.op.currentIndexChanged.connect(lambda *_: self._changed())
        self.extent.currentIndexChanged.connect(lambda *_: self._changed())
        self.plane.currentIndexChanged.connect(lambda *_: self._plane_changed())
        self.axis.currentIndexChanged.connect(lambda *_: self._update_info())
        for w in (self.depth, self.angle):
            w.textChanged.connect(lambda *_: self._update_info())
        self.finished.connect(lambda *_: self._cancel_pick())
        self._plane_changed()

    # ------------------------------------------------------------------ plane
    def _cancel_pick(self):
        """Cancel a face or line pick in progress in the 3D view."""
        if self.app is not None and hasattr(self.app, "_face_pick_cancel"):
            self.app._face_pick_cancel()
        if self.app is not None and hasattr(self.app, "_edge_pick_cancel"):
            self.app._edge_pick_cancel()

    def frame(self):
        """Frame of the chosen sketch plane."""
        return ft.datum_frame(self.src, self.plane.currentData())

    def _plane_changed(self):
        """Plane changed: reference geometry and axis choices of the sketch updated."""
        try:
            fr = self.frame()
        except sk.SketchError:
            fr = None
        if fr is not None and not self._reverse_set:
            self._auto_rev = True
            self.reverse.setChecked(ft.default_reverse(self.src, fr))
            self._auto_rev = False
        cur = self.cut.get("axis")
        self.axis.blockSignals(True)
        self.axis.clear()
        pax = ft.part_axis_in_plane(self.src, fr) if fr is not None else None
        if pax is not None:
            self.axis.addItem("revolution axis of the part", "part")
        self.axis.addItem("V axis of the sketch (u = 0)", "v")
        self.axis.addItem("U axis of the sketch (v = 0)", "u")
        self.axis.addItem("construction line of the sketch", "line")
        k = "part" if pax is not None else "v"
        if cur is not None and self.index is not None and self._picked is None:
            k = "v" if np.allclose(cur["p1"], [0, 0]) and np.allclose(cur["p2"], [0, 1]) else \
                "u" if np.allclose(cur["p1"], [0, 0]) and np.allclose(cur["p2"], [1, 0]) else \
                "part" if pax is not None and self._same_line(cur, pax) else "line"
            if k == "line":                                  # not the construction line: picked line
                ents = self.cut["sketch"].get("entities", [])
                c = next((e for e in ents if e.get("construction") and e["type"] == "line"), None)
                if c is None or not self._same_line(cur, c):
                    self._picked = {"p1": list(cur["p1"]), "p2": list(cur["p2"])}
        if self._picked is not None:
            self.axis.addItem("line picked on the part", "picked")
            if k == "line" or self.axis.property("want_picked"):
                k = "picked"
        self.axis.setProperty("want_picked", False)
        self.axis.setCurrentIndex(max(self.axis.findData(k), 0))
        self.axis.blockSignals(False)
        self._changed()

    @staticmethod
    def _same_line(a, b):
        """Are two line entities the same segment (in either direction)?"""
        p, q = np.asarray(a["p1"], float), np.asarray(a["p2"], float)
        r, s = np.asarray(b["p1"], float), np.asarray(b["p2"], float)
        d = (q - p) / max(np.linalg.norm(q - p), 1e-300)
        e = (s - r) / max(np.linalg.norm(s - r), 1e-300)
        w = r - p
        return abs(d[0] * e[1] - d[1] * e[0]) < 1e-9 and abs(w[0] * d[1] - w[1] * d[0]) < 1e-9 * (1 + np.linalg.norm(w))

    def _from_face(self):
        """Create a plane from a face picked in the 3D view."""
        if self.app is None or not hasattr(self.app, "start_face_pick"):
            return
        self.app.start_face_pick(self.part_name, self.src, self._face_picked)

    def _face_picked(self, pick):
        """A face was picked: new "face" construction plane selected for the pocket."""
        if pick is None:
            return
        if pick.get("cyl") is not None:
            c = pick["cyl"]
            d = {"name": ft.unique_name(self.src, "Tangent"), "type": "tangent",
                 "cyl": {"C": list(c["C"]), "A": list(c["A"]), "R": float(c["R"])},
                 "angle": round(ft.cylinder_angle(c, pick["point"]), 6)}
        else:
            d = {"name": ft.unique_name(self.src, "Face"), "type": "face", "origin": list(pick["point"]),
                 "normal": list(pick["normal"])}
        self._add_datum(d, None)
        self.raise_()

    def _add_datum(self, d, old_name):
        """Add a construction plane to the working source and select it."""
        self.src.setdefault("datums", []).append(d)
        self._reverse_set = self._reverse_set and self.index is not None
        _fill_planes(self.plane, self.src, d["name"])
        self._plane_changed()

    def _new_plane(self):
        """Open the construction plane dialog (non-modal) for a new plane."""
        dlg = DatumPlaneDialog(self.app, self.part_name, self.src, None, on_done=self._add_datum, parent=self)
        dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        dlg.show()
        self._plane_dlg = dlg

    # ------------------------------------------------------------------ sketch
    def _pick_axis(self):
        """Start picking a line of the part as the revolution axis."""
        if self.app is None or not hasattr(self.app, "start_line_pick"):
            return
        self.app.start_line_pick(self.part_name, self._axis_picked)

    def _axis_picked(self, P):
        """A line was picked: axis of the revolved pocket in the plane coordinates."""
        self.raise_()
        if P is None:
            return
        try:
            fr = self.frame()
        except sk.SketchError as exc:
            QtWidgets.QMessageBox.warning(self, "Revolution axis", str(exc))
            return
        P = np.asarray(P, float)
        uv = fr.to2d(P)
        if np.linalg.norm(uv[1] - uv[0]) <= 1e-9 * max(np.linalg.norm(P[1] - P[0]), 1e-300):
            QtWidgets.QMessageBox.warning(self, "Revolution axis", "this line is perpendicular to the sketch plane: "
                                          "choose a line lying in (or parallel to) the plane")
            return
        off = float(np.abs(fr.dist(P)).max())
        self._picked = {"p1": uv[0].tolist(), "p2": uv[1].tolist()}
        self.axis.setProperty("want_picked", True)
        self._plane_changed()
        if off > 1e-6 * max(np.linalg.norm(P[1] - P[0]), 1e-300):
            self.info.setText(self.info.text() + f"<br><span style='color:#b05000'>⚠ the picked line is "
                              f"{off * 1e3:.3g} mm away from the sketch plane: projected onto it</span>")

    def _axis(self):
        """Revolution axis of the pocket (construction line, part axis or picked line), or None."""
        k = self.axis.currentData()
        if k == "picked":
            return dict(self._picked) if self._picked else None
        if k == "part":
            return ft.part_axis_in_plane(self.src, self.frame())
        if k == "u":
            return {"p1": [0.0, 0.0], "p2": [1.0, 0.0]}
        if k == "line":
            ents = self.cut["sketch"].get("entities", [])
            c = next((e for e in ents if e.get("construction") and e["type"] == "line"), None)
            if c is None:
                return None
            return {"p1": list(c["p1"]), "p2": list(c["p2"])}
        return {"p1": [0.0, 0.0], "p2": [0.0, 1.0]}

    def _edit_sketch(self):
        """Edit the sketch of the pocket in the sketcher (reference geometry of the part in the plane)."""
        from .sketcher import GeometryDialog
        try:
            fr = self.frame()
        except sk.SketchError as exc:
            QtWidgets.QMessageBox.warning(self, "Pocket", str(exc))
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            ref = ft.plane_reference(self.src, fr, exclude=self.cut.get("name") if self.index is not None else None)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        ax = self._axis() if self.op.currentData() == "revolve" else None
        sk_src = {"sketch": copy.deepcopy(self.cut.get("sketch") or {"entities": [], "unit": self.uname}),
                  "feature": {"type": "extrude", "direction": "z", "depth": 1e-2}}
        d = GeometryDialog(sk_src, parent=self, cut_mode=True, reference=ref, labels=("U", "V"),
                           axis_line=(ax["p1"], ax["p2"]) if ax else None,
                           title=f"Pocket sketch — plane {self.plane.currentData()} (U, V axes of the plane)")
        if d.exec():
            self.cut["sketch"] = d.sketch_dict()
            self._update_info()

    # ------------------------------------------------------------------ result
    def _changed(self):
        """Show the options relevant to the operation and extent, refresh the information."""
        rev = self.op.currentData() == "revolve"
        ext = self.extent.currentData()
        f = self._form
        show_rows(f, [self.extent], not rev)
        show_rows(f, [self.depth], not rev and ext in ("blind", "symmetric"))
        show_rows(f, [self.axis_row, self.angle], rev)
        self.reverse.setVisible(rev or ext not in ("symmetric", "through_both"))
        self._update_info()
        shrink(self)

    def result_cut(self) -> dict:
        """Pocket dict from the widgets (ValueError on invalid values)."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("empty pocket name")
        others = {c.get("name") for i, c in enumerate(self.src.get("cuts") or []) if i != self.index}
        others |= {d.get("name") for d in ft.datums(self.src)} | set(ft.PRINCIPAL)
        if name in others:
            raise ValueError(f"a pocket or a plane is already called '{name}'")
        c = {"name": name, "op": self.op.currentData(), "plane": self.plane.currentData(),
             "sketch": copy.deepcopy(self.cut.get("sketch") or {"entities": []})}
        if self.cut.get("suppressed"):
            c["suppressed"] = True
        if c["op"] == "extrude":
            c["extent"] = self.extent.currentData()
            if c["extent"] in ("blind", "symmetric"):
                dpt = self.depth.value() * self.unit
                if dpt <= 0:
                    raise ValueError("zero or negative depth")
                c["depth"] = dpt
        else:
            ax = self._axis()
            if ax is None:
                raise ValueError("revolved cut: draw a construction line in the sketch or choose another axis")
            c["axis"] = ax
            ang = self.angle.value()
            if not 0 < ang <= 360:
                raise ValueError("revolution angle expected in ]0, 360]°")
            c["angle"] = ang
        if self.reverse.isChecked():
            c["reverse"] = True
        return c

    def new_source(self) -> dict:
        """Copy of the source with the pocket added or replaced (checked by features.prepare)."""
        c = self.result_cut()
        src = copy.deepcopy(self.src)
        cuts = src.setdefault("cuts", [])
        if self.index is None:
            cuts.append(c)
        else:
            cuts[self.index] = c
        return src

    def _update_info(self):
        """Status of the pocket sketch and classification of the pocket (sweep-compatible or Gmsh)."""
        ents = [e for e in (self.cut.get("sketch") or {}).get("entities", []) if not e.get("construction")]
        ok, msg, _ = sk.profile_status(ents) if ents else (False, "no profile: draw it (Sketch…)", [])
        self.sk_info.setText(f"<span style='color:{'#1a7a1a' if ok else '#b00'}'>{'✓' if ok else '⚠'} {msg}</span>")
        try:
            src = self.new_source()
            c = src["cuts"][self.index if self.index is not None else -1]
            kind = ft.classify(src, c)
        except (ValueError, sk.SketchError, KeyError) as exc:
            self.info.setText(f"<span style='color:#b00'>⚠ {exc}</span>")
            return
        txt = {"axial": "Parallel to the extrusion: exact geometry, hexahedral swept mesh possible.",
               "coaxial": "Coaxial with the revolution: exact geometry, hexahedral swept mesh possible.",
               "axial_circles": "Axial hole of the revolution: exact geometry, hexahedral swept mesh possible.",
               "general": "General pocket (not parallel to the sweep): geometry and free 3D mesh by Gmsh "
                          "(tetrahedra)."}[kind]
        if kind == "general":
            try:
                r = ft.resweep(src)
            except sk.SketchError:
                r = None
            if r is not None:
                txt = (f"Pocket on a side face: the part is swept along {r.label} "
                       "instead — exact geometry, hexahedral swept mesh (automatic partitions).")
        try:
            fr = self.frame()
            dirv = fr.N if self.reverse.isChecked() else -fr.N
            if c["op"] == "extrude" and c.get("extent") not in ("symmetric", "through_both"):
                txt += f"<br>Material removed towards ({', '.join(f'{x + 0.0:.3g}' for x in dirv)})."
        except sk.SketchError:
            pass
        self.info.setText(txt)

    def _ok(self, *_):
        """Validate: build the new source and call on_done."""
        try:
            src = self.new_source()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                n, t, vol = sk.display_surface(src)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except (ValueError, sk.SketchError, RuntimeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Pocket", str(exc))
            return
        if self.on_done is not None:
            self.on_done(src)
        self.accept()

"""Mesh tab, "Batch meshing...": batch meshing of imported fragments (STL, PLY, VTK, VTU) and separation of
the fragments that overlap (see batchmesh.py). The computation runs in a thread, the window stays usable
(progress, log, stop); at the end, the fragments become parts of the model.
"""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .widgets import FloatEdit, show_rows, shrink

UNITS = [("mm", 1e-3), ("m", 1.0), ("cm", 1e-2), ("µm", 1e-6), ("in", 0.0254)]


class BatchMeshDialog(QtWidgets.QDialog):
    """Dialog of the batch meshing: files, meshing and separation options, outputs, progress and log."""
    def __init__(self, materials=(), base_dir=None, existing=(), parent=None):
        """Build the dialog; materials: names offered for the new parts, existing: part names already used."""
        super().__init__(parent)
        from .. import batchmesh as bm
        self.bm = bm
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.existing = set(existing)
        self.result_parts = []
        self._thread = None
        self._cancel = threading.Event()
        self._state = {"f": 0.0, "label": "", "log": [], "done": False, "res": None, "exc": None}
        self.setWindowTitle("Batch meshing of fragments")
        self.resize(820, 860)
        lay = QtWidgets.QVBoxLayout(self)
        f = QtWidgets.QFormLayout(); self._form = f
        lay.addLayout(f)
        # files
        self.files = QtWidgets.QListWidget()
        self.files.setMinimumHeight(110)
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        f.addRow(QtWidgets.QLabel("<b>Fragments</b> (surfaces STL, PLY, VTK, VTU — closed, one fragment per file)"))
        f.addRow(self.files)
        row = QtWidgets.QHBoxLayout()
        for lab, fn in (("Add files…", self._add_files), ("Add folder…", self._add_folder),
                        ("Remove selected", self._remove), ("Clear", lambda: (self.files.clear(), self._count()))):
            b = QtWidgets.QPushButton(lab); b.clicked.connect(lambda *_, g=fn: g()); row.addWidget(b)
        f.addRow(row)
        self.count = QtWidgets.QLabel("")
        f.addRow(self.count)
        self.units = QtWidgets.QComboBox()
        for u, k in UNITS:
            self.units.addItem(u, k)
        f.addRow("Units of the files", self.units)
        # meshing
        f.addRow(QtWidgets.QLabel("<b>Mesh of each fragment</b>"))
        self.method = QtWidgets.QComboBox()
        for k, lab in bm.METHODS.items():
            self.method.addItem(lab, k)
        self.method.setToolTip(
            "Voxels trimmed (default): Cartesian hexahedra of nearly constant size (explicit time step); the\n"
            "boundary nodes are laid on the original surface (sharp edges and corners kept), a node that would\n"
            "spoil an element below the quality threshold stays partly on the step: smooth surface close to the\n"
            "real geometry instead of the stairs of the plain voxelisation (less artificial friction).\n"
            "Free C3D8R / C3D4 (Gmsh): surface exactly on the fragment, sizes less uniform.")
        f.addRow("Method", self.method)
        self.qmin = FloatEdit(0.2, "quality threshold")
        self.qmin.setToolTip("Minimum element quality (smallest corner Jacobian / mean, 1 = cube) accepted when the\n"
                             "boundary is laid on the surface: lower = surface closer to the fragment, more\n"
                             "distorted elements")
        f.addRow("  trimming: min element quality (0 – 1)", self.qmin)
        self.wmax = FloatEdit(20.0, "maximum face warpage")
        self.wmax.setToolTip("Largest warpage of a face (angle between its two halves, degrees) accepted when the\n"
                             "boundary is laid on the surface and when the fragments are separated: lower = flatter\n"
                             "faces, surface a little less close to the fragment (more peeling); twice this angle is\n"
                             "allowed for the moves of the separation")
        f.addRow("  max face warpage (°)", self.wmax)
        self.lemin = FloatEdit(0.3, "minimum characteristic length")
        self.lemin.setToolTip("Smallest characteristic length of an element (volume / largest face, as the solver)\n"
                              "accepted, as a fraction of the element size of the fragment: flattened elements\n"
                              "drive the stable time step down (0.3 → time step ≥ about 0.3 × that of a cube); also\n"
                              "applied to the moves of the separation")
        f.addRow("  min characteristic length (× element size)", self.lemin)
        self.sizing = QtWidgets.QComboBox()
        self.sizing.addItem("largest dimension / divisions", "divisions")
        self.sizing.addItem("(volume / number of elements)^(1/3)", "volume")
        f.addRow("Element size of a fragment", self.sizing)
        self.div = QtWidgets.QSpinBox(); self.div.setRange(1, 10000); self.div.setValue(35)
        f.addRow("  divisions on the largest dimension", self.div)
        self.nel = QtWidgets.QSpinBox(); self.nel.setRange(1, 10 ** 8); self.nel.setValue(20000)
        f.addRow("  target number of elements", self.nel)
        self.hmin = FloatEdit(0.0, "minimum size"); self.hmax = FloatEdit(0.0, "maximum size")
        f.addRow("  minimum element size (file units, 0 = none)", self.hmin)
        f.addRow("  maximum element size (file units, 0 = none)", self.hmax)
        # separation
        f.addRow(QtWidgets.QLabel("<b>Overlaps between fragments</b>"))
        self.passes = QtWidgets.QSpinBox(); self.passes.setRange(0, 200); self.passes.setValue(12)
        self.passes.setToolTip("Separation passes (0 = none). Each pass moves the boundary nodes of the fragments\n"
                               "that overlap their neighbours or are closer than the gap, half of the defect per\n"
                               "fragment, the inner nodes following; repeated until no node is in defect.")
        f.addRow("Separation passes", self.passes)
        self.gap = FloatEdit(0.05, "gap")
        self.gap.setToolTip("Gap kept between neighbouring fragments, as a fraction of the median element size\n"
                            "(small: nearly in contact, without overlap)")
        f.addRow("  gap between fragments (× element size)", self.gap)
        self.close = FloatEdit(0.0, "closed gaps")
        self.close.setToolTip("Gaps smaller than this (× element size) are closed down to the gap above: removes the\n"
                              "artificial voids left by the meshing between fragments that were in contact\n"
                              "(0 = gaps kept as they are)")
        f.addRow("  close the gaps smaller than (× element size)", self.close)
        self.peel = QtWidgets.QCheckBox("remove the elements still inside a neighbour after the passes (peeling)")
        self.peel.setChecked(True)
        f.addRow(self.peel)
        self.final = QtWidgets.QCheckBox("final check: remove the elements beyond the error limits of the mesh analysis")
        self.final.setToolTip("Safety: at the end, every element is checked with the error limits of 'Analyze mesh'\n"
                              "(scaled Jacobian ≤ 0, face warpage > 45°, face angles, aspect ratio > 100, size ratio\n"
                              "with the neighbours > 5, flattened element (time step < 0.2 × the median of the\n"
                              "fragment), volume ≤ 0); those elements are removed, then the topology is cleaned\n"
                              "(edge-only contacts, detached pieces). The log gives the count per criterion.")
        self.final.setChecked(True)
        f.addRow(self.final)
        # outputs
        f.addRow(QtWidgets.QLabel("<b>Output</b>"))
        row = QtWidgets.QHBoxLayout()
        self.out = QtWidgets.QLineEdit(str(self.base_dir / "batch_mesh"))
        b = QtWidgets.QPushButton("…"); b.clicked.connect(lambda *_: self._out_dir())
        row.addWidget(self.out, 1); row.addWidget(b)
        f.addRow("Folder of the meshes (.npz)", row)
        self.group = QtWidgets.QComboBox()
        self.group.addItem("one part per fragment", 0)
        self.group.addItem("fragments gathered in N parts (domains)", 1)
        f.addRow("Parts", self.group)
        self.ngroup = QtWidgets.QSpinBox(); self.ngroup.setRange(1, 1000); self.ngroup.setValue(1)
        f.addRow("  number of parts N", self.ngroup)
        self.material = QtWidgets.QComboBox()
        self.material.addItem("(none)", "")
        for m in materials:
            self.material.addItem(m, m)
        f.addRow("Material of the parts", self.material)
        self.inp = QtWidgets.QCheckBox("also write an .inp file (one *Part per fragment)")
        f.addRow(self.inp)
        self.workers = QtWidgets.QSpinBox(); self.workers.setRange(0, 512); self.workers.setValue(0)
        self.workers.setToolTip("Parallel processes for the meshing (0 = number of processors − 1)")
        f.addRow("Parallel processes (0 = auto)", self.workers)
        # progress
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000); self.bar.setFormat("total %p %")
        self.sub = QtWidgets.QProgressBar(); self.sub.setRange(0, 1000); self.sub.setFormat("current step %p %")
        self.sub.setMaximumHeight(14)
        self.status = QtWidgets.QLabel("")
        lay.addWidget(self.status)
        lay.addWidget(self.bar)
        lay.addWidget(self.sub)
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(140)
        lay.addWidget(self.log, 1)
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.clicked.connect(lambda *_: self._run())
        self.stop_btn = QtWidgets.QPushButton("Stop"); self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(lambda *_: self._cancel.set())
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.clicked.connect(lambda *_: self._close())
        row.addStretch(); row.addWidget(self.run_btn); row.addWidget(self.stop_btn); row.addWidget(self.close_btn)
        lay.addLayout(row)
        for w in (self.method.currentIndexChanged, self.sizing.currentIndexChanged, self.group.currentIndexChanged):
            w.connect(lambda *_: self._enable())
        self._enable()
        self._count()

    # ------------------------------------------------------------------
    def _enable(self):
        """Show / enable the options relevant to the chosen method and settings."""
        m = self.method.currentData()
        show_rows(self._form, [self.qmin], m == "voxel")
        show_rows(self._form, [self.div], self.sizing.currentData() == "divisions")
        show_rows(self._form, [self.nel], self.sizing.currentData() == "volume")
        show_rows(self._form, [self.ngroup], bool(self.group.currentData()))

    def _count(self):
        """Update the file count label."""
        self.count.setText(f"{self.files.count()} file(s)")

    def _add(self, paths):
        """Add surface files to the list (supported extensions, no duplicates)."""
        from ..surface_io import SURFACE_EXTENSIONS
        have = {self.files.item(i).text() for i in range(self.files.count())}
        for p in sorted(paths, key=str):
            if Path(p).suffix.lower() in SURFACE_EXTENSIONS and str(p) not in have:
                self.files.addItem(str(p))
        self._count()

    def _add_files(self):
        """Choose fragment files to add."""
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Fragments", str(self.base_dir),
                                                       "Surfaces (*.stl *.ply *.vtk *.vtu);;All files (*)")
        self._add(fs)

    def _add_folder(self):
        """Add all the surface files of a folder."""
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of fragments", str(self.base_dir))
        if d:
            self._add([p for p in Path(d).iterdir() if p.is_file()])

    def _remove(self):
        """Remove the selected files from the list."""
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))
        self._count()

    def _out_dir(self):
        """Choose the output folder."""
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.out.text())
        if d:
            self.out.setText(d)

    def options(self) -> dict:
        """Options of batchmesh.batch_mesh from the widgets (checked values)."""
        q = self.qmin.value()
        if not 0 < q < 1:
            raise ValueError("quality threshold expected in ]0, 1[")
        o = {"scale": self.units.currentData(), "method": self.method.currentData(),
             "sizing": self.sizing.currentData(), "divisions": int(self.div.value()), "n_elements": int(self.nel.value()),
             "h_min": self.hmin.value() * self.units.currentData(),
             "h_max": self.hmax.value() * self.units.currentData(), "passes": int(self.passes.value()),
             "gap_rel": self.gap.value(), "close_gap_rel": self.close.value(), "peel": self.peel.isChecked(),
             "workers": int(self.workers.value()), "trim_quality": q, "max_warp": self.wmax.value(),
             "min_le_rel": self.lemin.value(), "final_check": self.final.isChecked()}
        if not 0 < o["max_warp"] <= 90 or not 0 <= o["min_le_rel"] < 1:
            raise ValueError("max face warpage expected in ]0, 90]°, min characteristic length in [0, 1[")
        if o["gap_rel"] < 0 or o["close_gap_rel"] < 0 or o["h_min"] < 0 or o["h_max"] < 0:
            raise ValueError("negative value")
        if o["h_max"] and o["h_min"] and o["h_max"] < o["h_min"]:
            raise ValueError("maximum element size smaller than the minimum size")
        if o["method"].startswith("free"):
            from ..cad import gmsh_available
            if not gmsh_available():
                raise ValueError("free meshing requires Gmsh (pip install gmsh)")
        return o

    # ------------------------------------------------------------------
    def _run(self):
        """Start the batch meshing in a worker thread."""
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        if not paths:
            QtWidgets.QMessageBox.warning(self, "Batch meshing", "add the fragment files first")
            return
        try:
            opts = self.options()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Batch meshing", str(exc))
            return
        out = Path(self.out.text().strip() or (self.base_dir / "batch_mesh"))
        groups = int(self.ngroup.value()) if self.group.currentData() else 0
        st = self._state
        st.update(f=0.0, sub=0.0, label="", log=[], done=False, res=None, exc=None, t0=__import__("time").time())
        self._cancel.clear()
        self.log.clear()
        write_inp = self.inp.isChecked()

        def cb(fr, lab, sub=None):
            """Progress callback of the worker (stored for the polling timer)."""
            st["f"], st["label"] = fr, lab
            if sub is not None:
                st["sub"] = sub

        def work():
            """Worker thread: batch meshing, saving of the fragments and optional .inp file."""
            try:
                res = self.bm.batch_mesh(paths, opts, progress=cb, cancel=self._cancel, log=st["log"].append)
                st["log"].append("writing the meshes…")
                saved = self.bm.save_fragments(res["fragments"], out, groups)
                if write_inp:
                    ip = out / "fragments.inp"
                    self.bm.write_inp(res["fragments"], ip)
                    st["log"].append(f".inp file: {ip}")
                st["res"] = (res, saved)
            except self.bm.Cancelled:
                st["exc"] = "stopped"
            except BaseException as exc:  # noqa: BLE001
                st["exc"] = exc
            st["done"] = True
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        self.run_btn.setEnabled(False); self.stop_btn.setEnabled(True)
        QtCore.QTimer.singleShot(200, self._poll)

    def _poll(self):
        """Timer: update the progress bar and the log; at the end, build the parts or report the error."""
        st = self._state
        import time
        self.bar.setValue(int(1000 * st["f"]))
        self.sub.setValue(int(1000 * st.get("sub", 0.0)))
        el = time.time() - st.get("t0", time.time())
        self.status.setText(f"{st['label']}   —   {int(el // 60)} min {int(el % 60):02d} s")
        while st["log"]:
            self.log.appendPlainText(st["log"].pop(0))
        if not st["done"]:
            QtCore.QTimer.singleShot(200, self._poll)
            return
        self.run_btn.setEnabled(True); self.stop_btn.setEnabled(False)
        if st["exc"] is not None:
            self.status.setText("stopped" if st["exc"] == "stopped" else f"error: {st['exc']}")
            if st["exc"] != "stopped":
                QtWidgets.QMessageBox.warning(self, "Batch meshing", str(st["exc"]))
            return
        res, saved = st["res"]
        self.bar.setValue(1000)
        self.result_parts = self._parts(saved)
        n_el = sum(len(f["conn"]) for f in res["fragments"] if f.get("nodes") is not None)
        self.status.setText(f"done: {len(saved)} part(s), {n_el} elements — 'Close' adds them to the model")

    def _parts(self, saved):
        """Part dicts of the case for the saved fragments (unique names)."""
        out, taken = [], set(self.existing)
        for name, path in saved:
            n, k = name, 2
            while n in taken:
                n = f"{name}-{k}"; k += 1
            taken.add(n)
            try:
                rel = str(Path(path).resolve().relative_to(self.base_dir.resolve()))
            except ValueError:
                rel = str(Path(path).resolve())
            out.append({"name": n, "material": self.material.currentData() or "",
                        "sources": [{"source": "npz", "path": rel, "scale": 1.0}],
                        "translate": [0.0, 0.0, 0.0], "merge_tol": 1e-12})
        return out

    def _close(self):
        """Close the dialog (asks before stopping a running batch)."""
        if self._thread is not None and self._thread.is_alive():
            if QtWidgets.QMessageBox.question(self, "Batch meshing", "Stop the running batch?") != \
                    QtWidgets.QMessageBox.StandardButton.Yes:
                return
            self._cancel.set()
            self._thread.join(5.0)
        if self.result_parts:
            self.accept()
        else:
            self.reject()


__all__ = ["BatchMeshDialog", "shrink"]

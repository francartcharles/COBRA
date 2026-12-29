"""Detailed analysis of the mesh of the selected parts (Mesh tab, "Analyze mesh..."), non-modal: summary
(findings, time step, parts), element quality (statistics and histogram per metric, limits), elements with the
smallest time step, topology; colouring of the view by a metric, selection of the elements beyond the limits
(to make a set of them), HTML / CSV export.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import meshcheck as MC
from .widgets import no_edit_table, table_item

LEVEL_COL = {"ok": "#2a8a2a", "info": "#3a7ac8", "warn": "#b06000", "err": "#c00000"}
LEVEL_SYM = {"ok": "✔", "info": "ℹ", "warn": "⚠", "err": "✖"}


def _f(x, unit=""):
    """Number with its unit, or a dash."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.4g}" + (f" {unit}" if unit and unit != "-" else "")


class Histogram(QtWidgets.QWidget):
    """Histogram of a metric, warning (orange) and error (red) limits."""

    def __init__(self):
        """Empty histogram widget."""
        super().__init__()
        self.setMinimumHeight(190)
        self.edges = self.counts = None
        self.lines = []
        self.log = False
        self.title = ""

    def set_data(self, edges, counts, lines, title, log=False):
        """Set the bin edges, counts, limit lines [(value, colour)] and title, and repaint."""
        self.edges, self.counts, self.lines, self.title, self.log = edges, counts, lines, title, log
        self.update()

    def paintEvent(self, ev):  # noqa: N802
        """Paint the bars, the limit lines and the axis labels."""
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        fg = pal.color(QtGui.QPalette.ColorRole.WindowText)
        W, H = self.width(), self.height()
        L, R, T, B = 52, 12, 18, 30
        p.setPen(fg)
        p.drawText(L, 13, self.title)
        if self.counts is None or not len(self.counts) or self.counts.max() == 0:
            p.drawText(L, H // 2, "no data")
            p.end()
            return
        e, c = self.edges, self.counts.astype(float)
        cy = np.log10(c + 1) if self.log else c
        top = cy.max() or 1.0
        x0, x1 = float(e[0]), float(e[-1])
        lx = (lambda v: np.log10(v)) if self._logx() else (lambda v: v)
        a, b = lx(x0), lx(x1)
        span = (b - a) or 1.0

        def X(v):
            """Pixel abscissa of the value v."""
            return L + (lx(v) - a) / span * (W - L - R)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor("#4a88c8"))
        for i in range(len(c)):
            if c[i] <= 0:
                continue
            xa, xb = X(e[i]), X(e[i + 1])
            h = cy[i] / top * (H - T - B)
            p.drawRect(QtCore.QRectF(xa, H - B - h, max(1.0, xb - xa - 1), h))
        p.setPen(fg)
        p.drawLine(L, H - B, W - R, H - B)
        p.drawLine(L, T, L, H - B)
        p.drawText(L, H - 10, _f(x0))
        s = _f(x1)
        p.drawText(W - R - p.fontMetrics().horizontalAdvance(s), H - 10, s)
        p.drawText(4, T + 10, f"{int(c.max())}")
        p.drawText(4, H - B, "1" if self.log else "0")
        if self.log:
            p.drawText(4, T + 24, "(log)")
        for v, col in self.lines:
            if v is None or not (min(x0, x1) <= v <= max(x0, x1)):
                continue
            pen = QtGui.QPen(QtGui.QColor(col), 2, QtCore.Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(X(v), T), QtCore.QPointF(X(v), H - B))
        p.end()

    def _logx(self):
        """Are the bin edges logarithmically spaced?"""
        e = self.edges
        return e is not None and e[0] > 0 and len(e) > 2 and np.allclose(e[2] / e[1], e[1] / e[0], rtol=1e-6) \
            and not np.isclose(e[2] - e[1], e[1] - e[0], rtol=1e-6)


class MeshAnalysisDialog(QtWidgets.QDialog):
    """Non-modal mesh analysis window: summary, quality, time step, topology tabs and actions on the 3D view."""
    def __init__(self, win, part_names):
        """Build the window for the parts part_names of the main window win and run the analysis."""
        super().__init__(win)
        self.win = win
        self.names = list(part_names)
        self.rep = None
        self.setWindowTitle("Mesh analysis")
        self.setModal(False)
        self.resize(980, 760)
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.parts_lab = QtWidgets.QLabel("")
        self.parts_lab.setWordWrap(True)
        top.addWidget(self.parts_lab, 1)
        self.ov_cb = QtWidgets.QCheckBox("Overlaps between these parts")
        self.ov_cb.setToolTip("Elements of a part with a node inside another analysed part (slower with many parts)")
        self.ov_cb.setChecked(1 < len(self.names) <= 200)
        top.addWidget(self.ov_cb)
        b = QtWidgets.QPushButton("Analyze again")
        b.clicked.connect(self.run)
        top.addWidget(b)
        lay.addLayout(top)
        self.tabs = QtWidgets.QTabWidget()
        lay.addWidget(self.tabs, 1)
        # summary
        self.summary = QtWidgets.QTextBrowser()
        self.tabs.addTab(self.summary, "Summary")
        # quality
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.qtable = no_edit_table(["Metric", "Limits (warning / error)", "Min", "1 %", "Mean", "Median", "99 %",
                                     "Max", "Warnings", "Errors"])
        self.qtable.currentCellChanged.connect(lambda *_: self._metric_changed())
        v.addWidget(self.qtable, 1)
        row = QtWidgets.QHBoxLayout()
        self.help_lab = QtWidgets.QLabel("")
        self.help_lab.setWordWrap(True)
        row.addWidget(self.help_lab, 1)
        self.log_cb = QtWidgets.QCheckBox("Logarithmic counts")
        self.log_cb.setChecked(True)
        self.log_cb.toggled.connect(lambda *_: self._metric_changed())
        row.addWidget(self.log_cb)
        v.addLayout(row)
        self.hist = Histogram()
        v.addWidget(self.hist)
        self.tabs.addTab(w, "Element quality")
        # time step
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.dt_lab = QtWidgets.QLabel("")
        self.dt_lab.setWordWrap(True)
        v.addWidget(self.dt_lab)
        self.dtable = no_edit_table(["#", "Element", "Part", "Type", "le (m)", "dt (s)", "Aspect ratio",
                                     "Scaled Jacobian", "Smallest angle (°)", "Centre (m)"])
        self.dtable.doubleClicked.connect(lambda *_: self._select_row(self.dtable))
        v.addWidget(self.dtable, 1)
        v.addWidget(QtWidgets.QLabel("Double-click a row: select the element in the 3D view and centre the view on it."))
        self.tabs.addTab(w, "Time step")
        # topology
        w = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(w)
        self.ttable = no_edit_table(["Part", "Elements", "Nodes", "Unused nodes", "Degenerate", "Duplicate",
                                     "Coincident nodes", "Inner free faces", "Open edges", "Non-manifold edges",
                                     "Pieces", "Surface (m²)", "Volume (m³)", "Mass (kg)",
                                     "Dilatational wave speed c_d (m/s)"])
        v.addWidget(self.ttable, 1)
        self.mass_lab = QtWidgets.QTextBrowser()
        self.mass_lab.setMaximumHeight(170)
        v.addWidget(self.mass_lab)
        self.ttable.currentCellChanged.connect(lambda *_: self._part_details())
        self.tabs.addTab(w, "Topology and mass")
        # actions
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Metric"))
        self.metric_cb = QtWidgets.QComboBox()
        self.metric_cb.currentIndexChanged.connect(lambda *_: self._combo_changed())
        row.addWidget(self.metric_cb)
        for txt, fn, tip in (("Colour the view", self._color, "Colour the elements of the 3D view by this metric "
                                                               "(grey: not analysed)"),
                             ("Clear colours", self._clear_color, ""),
                             ("Select flagged elements", self._select_flagged,
                              "Select the elements beyond the warning or error limit of this metric\n(then 'Set…' "
                              "in the toolbar makes an element set of them)"),
                             ("Select all flagged", self._select_all_flagged,
                              "Elements beyond a limit of any metric, overlaps included")):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda *_, g=fn: g())
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Export report (HTML)…", self._export_html), ("Export element values (CSV)…", self._export_csv)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda *_, g=fn: g())
            row.addWidget(b)
        row.addStretch()
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.close)
        row.addWidget(b)
        lay.addLayout(row)
        self._set_parts_label()

    # ------------------------------------------------------------------
    def _set_parts_label(self):
        """Label listing the analysed parts."""
        n = len(self.names)
        txt = ", ".join(self.names[:12]) + (f" … ({n} parts)" if n > 12 else "")
        self.parts_lab.setText(f"<b>Parts analysed</b>: {txt}")

    def run(self):
        """Run meshcheck.analyze in the background (progress dialog), then fill the tabs."""
        win = self.win
        from .. import progress
        ctrl = win.case.get("control", {})
        names = self.names
        mesh = win.mesh

        def work():
            """Analysis of the selected parts (worker)."""
            return MC.analyze(mesh, names, win.case.get("materials", {}), win.case.get("parts", []),
                              float(ctrl.get("dt_scale", 0.9)), ctrl.get("t_end"), overlaps=self.ov_cb.isChecked(),
                              progress=lambda f, lab: progress.report(f, lab))
        try:
            self.rep = win._run_with_progress("Mesh analysis", work)
        except Exception as exc:  # noqa: BLE001
            win.error("Mesh analysis", exc)
            return False
        self._fill()
        return True

    def _fill(self):
        """Fill the tabs from the report."""
        rep = self.rep
        # summary
        h = ["<h3>Findings</h3><ul>"]
        for lev, txt in MC.verdicts(rep):
            h.append(f"<li style='color:{LEVEL_COL[lev]}'>{LEVEL_SYM[lev]} {txt}</li>")
        h.append("</ul>")
        ne = len(rep["gid"])
        h.append(f"<p>{ne} volume element(s) analysed in {len(rep['parts'])} part(s).</p>")
        if rep.get("dt_min"):
            h.append(f"<p><b>Stable time step</b> (le / c<sub>d</sub>, without mass scaling): min <b>{_f(rep['dt_min'], 's')}</b>, "
                     f"median {_f(rep['dt_median'], 's')}; solver step ≈ <b>{_f(rep['dt_solver'], 's')}</b> "
                     f"(factor {rep['dt_scale']:g})"
                     + (f", ≈ <b>{rep['increments']:.3g}</b> increments up to the end time {rep['t_end']:g} s"
                        if rep.get("increments") else "") + "</p>")
        h.append(f"<p style='font-size:small'>Wave speed {MC.WAVE_SPEED_TEXT}.</p>")
        h.append(MC.parts_table_html(rep))
        self.summary.setHtml("".join(h))
        # quality
        t = self.qtable
        keys = list(rep["summary"])
        self._keys = keys
        t.setRowCount(len(keys))
        for i, k in enumerate(keys):
            s = rep["summary"][k]
            lab, unit = MC.METRICS[k][0], MC.METRICS[k][1]
            col = "#ffd0d0" if s["err"] else "#ffe8c0" if s["warn"] else None
            vals = [lab, MC.limits_text(k)] + [_f(s[x], unit) for x in ("min", "p1", "mean", "median", "p99", "max")] \
                + [str(s["warn"]), str(s["err"])]
            for j, txt in enumerate(vals):
                t.setItem(i, j, table_item(txt, col if j in (0, 8, 9) else None))
        t.resizeColumnsToContents()
        self.metric_cb.blockSignals(True)
        self.metric_cb.clear()
        for k in keys:
            self.metric_cb.addItem(MC.METRICS[k][0], k)
        self.metric_cb.blockSignals(False)
        if keys:
            t.selectRow(0)
            self._metric_changed()
        # time step
        e = rep["elem"]
        self.dt_lab.setText(
            f"Wave speed: {MC.WAVE_SPEED_TEXT}. Characteristic length le as in the solver (volume / largest "
            "face area for hexahedra, 3 × volume / largest face area for tetrahedra). "
            + (f"Smallest stable time step {_f(rep.get('dt_min'), 's')} — the elements below drive the time step."
               if rep.get("dt_min") else "No time step: assign materials with density and elasticity to the parts."))
        rows = rep.get("worst_dt", [])
        t = self.dtable
        t.setRowCount(len(rows))
        mesh = self.win.mesh
        for r, i in enumerate(rows):
            gid = int(rep["gid"][i])
            et = "C3D8R" if rep["etype"][i] == 0 else "C3D4"
            cen = self._centre(gid)
            vals = [r + 1, gid + 1, rep["parts"][rep["part"][i]]["name"], et, f"{e['le'][i]:.4g}", f"{e['dt'][i]:.4g}",
                    f"{e['edge_ratio'][i]:.3g}", f"{e['sj'][i]:.3g}", f"{e['angle_min'][i]:.3g}",
                    "" if cen is None else f"({cen[0]:.4g}, {cen[1]:.4g}, {cen[2]:.4g})"]
            for j, x in enumerate(vals):
                t.setItem(r, j, table_item(x))
            t.item(r, 0).setData(QtCore.Qt.ItemDataRole.UserRole, gid)
        t.resizeColumnsToContents()
        _ = mesh
        # topology
        t = self.ttable
        t.setRowCount(len(rep["parts"]))
        for r, p in enumerate(rep["parts"]):
            tp = p.get("topology", {})
            vals = [p["name"], " + ".join(f"{v} {k}" for k, v in p["types"].items()), p["nodes"],
                    tp.get("unused_nodes", 0), tp.get("degenerate", 0), tp.get("duplicate_elements", 0),
                    tp.get("coincident_nodes", 0), tp.get("crack_faces", 0), tp.get("open_edges", 0),
                    tp.get("nonmanifold_edges", 0), tp.get("components", "—"), _f(tp.get("surface_area")),
                    _f(p.get("volume")), _f(p.get("mass")), _f(p.get("c"))]
            bad = any(tp.get(k) for k in ("degenerate", "duplicate_elements", "crack_faces", "open_edges"))
            warn = any(tp.get(k) for k in ("unused_nodes", "coincident_nodes", "nonmanifold_edges")) or \
                tp.get("components", 1) > 1
            col = "#ffd0d0" if bad else "#ffe8c0" if warn else None
            for j, x in enumerate(vals):
                t.setItem(r, j, table_item(x, col if j == 0 else None))
        t.resizeColumnsToContents()
        if rep["parts"]:
            t.selectRow(0)
            self._part_details()

    def _centre(self, gid):
        """Centre of the element of global index gid (for zooming)."""
        mesh = self.win.mesh
        try:
            conn = self.win._elem_conn(mesh.blocks, gid)
            return mesh.nodes[conn].mean(axis=0)
        except Exception:  # noqa: BLE001
            return None

    def _part_details(self):
        """Details of the part selected in the topology table."""
        r = self.ttable.currentRow()
        if self.rep is None or not 0 <= r < len(self.rep["parts"]):
            return
        p = self.rep["parts"][r]
        h = [f"<b>{p['name']}</b> — material {p['material'] or '—'}"]
        if p.get("c"):
            h.append(f", ρ = {_f(p['rho'], 'kg/m³')}, P-wave modulus M = K + 4/3 G = {_f(p['M'], 'Pa')}, "
                     f"<b>dilatational wave speed c<sub>d</sub> = √(M / ρ) = {_f(p['c'], 'm/s')}</b> ({p['c_note']}) — "
                     "used for the stable time step")
            sp = p.get("speeds") or {}
            if sp:
                h.append(f"<br>For comparison (not used): bar speed √(E / ρ) = {_f(sp['bar'], 'm/s')}, shear wave "
                         f"speed √(G / ρ) = {_f(sp['shear'], 'm/s')}")
        else:
            h.append(f" ({p.get('c_note')})")
        if "bbox" in p:
            lo, hi = p["bbox"]
            h.append(f"<br>Bounding box [{lo[0]:.4g}, {hi[0]:.4g}] × [{lo[1]:.4g}, {hi[1]:.4g}] × "
                     f"[{lo[2]:.4g}, {hi[2]:.4g}] m (size {hi[0] - lo[0]:.4g} × {hi[1] - lo[1]:.4g} × "
                     f"{hi[2] - lo[2]:.4g})")
        if "centroid" in p:
            g = p["centroid"]
            h.append(f"<br>Centre of gravity ({g[0]:.5g}, {g[1]:.5g}, {g[2]:.5g}) m")
        if "inertia" in p:
            I = p["inertia"]
            h.append("<br>Inertia tensor at the centre of gravity (kg·m²): "
                     + "; ".join("[" + ", ".join(f"{x:.4g}" for x in row) + "]" for row in I)
                     + "<br>Principal moments: " + ", ".join(f"{x:.4g}" for x in p["principal_inertia"]))
        tp = p.get("topology", {})
        if tp.get("components", 1) > 1:
            sz = tp.get("component_sizes", [])
            h.append(f"<br>Disjoint pieces: {tp['components']} (elements per piece: "
                     + ", ".join(str(int(x)) for x in sz[:20]) + (" …" if len(sz) > 20 else "") + ")")
        if "sph" in p:
            s = p["sph"]
            h.append(f"<br>SPH: {s['count']} particles, spacing {_f(s.get('spacing_min'))} / "
                     f"{_f(s.get('spacing_mean'))} / {_f(s.get('spacing_max'))} m (min / mean / max)")
        self.mass_lab.setHtml("".join(h))

    # ------------------------------------------------------------------
    def _key(self):
        """Metric key of the selected row of the quality table."""
        r = self.qtable.currentRow()
        keys = getattr(self, "_keys", [])
        return keys[r] if 0 <= r < len(keys) else None

    def _metric_changed(self):
        """Metric selected: histogram and limits shown."""
        k = self._key()
        if k is None or self.rep is None:
            return
        i = self.metric_cb.findData(k)
        if i >= 0 and i != self.metric_cb.currentIndex():
            self.metric_cb.blockSignals(True); self.metric_cb.setCurrentIndex(i); self.metric_cb.blockSignals(False)
        lab, unit, sense, w, e, types, help_ = MC.METRICS[k]
        self.help_lab.setText(f"<b>{lab}</b> ({unit}): {help_}. Limits: {MC.limits_text(k)}.")
        logx = k in ("le", "dt", "volume", "edge_ratio", "size_ratio")
        try:
            edges, cnt = MC.histogram(self.rep, k, bins=50, log=logx)
        except Exception:  # noqa: BLE001
            edges, cnt = None, None
        lines = []
        if sense in ("low", "high"):
            if k in ("angle_min", "angle_max"):
                for et in ("C3D8R", "C3D4"):
                    ww, ee = MC.ANGLE_LIMITS[et][k]
                    lines += [(ww, "#e08000"), (ee, "#d00000")]
            else:
                lines = [(w, "#e08000"), (e, "#d00000")]
        elif sense == "dt" and self.rep.get("dt_median") and len(self.rep["parts"]) == 1:
            lines = [(w * self.rep["dt_median"], "#e08000"), (e * self.rep["dt_median"], "#d00000")]
        self.hist.set_data(edges, cnt, lines, f"{lab} — number of elements", self.log_cb.isChecked())

    def _combo_changed(self):
        """Metric chosen in the colour combo: matching row selected."""
        k = self.metric_cb.currentData()
        keys = getattr(self, "_keys", [])
        if k in keys and keys.index(k) != self.qtable.currentRow():
            self.qtable.selectRow(keys.index(k))

    # ------------------------------------------------------------------
    def _color(self):
        """Colour the 3D view by the chosen metric."""
        k = self.metric_cb.currentData()
        if self.rep is None or k is None:
            return
        win = self.win
        vals = np.full(win.mesh.nelem, np.nan)
        vals[self.rep["gid"]] = self.rep["elem"][k]
        s = self.rep["summary"].get(k)
        clim = (s["p1"], s["p99"]) if s and s["p99"] > s["p1"] else None
        sense = MC.METRICS[k][2]
        win.set_metric_view({"key": k, "label": MC.METRICS[k][0], "values": vals, "clim": clim,
                             "reverse": sense in ("low", "dt") or k == "le"})

    def _clear_color(self):
        """Remove the metric colouring of the view."""
        self.win.set_metric_view(None)

    def _select(self, gids, what):
        """Select the elements gids in the main window (for making a set) and report."""
        win = self.win
        gids = np.unique(np.asarray(gids, np.int64))
        win.manual_elems = gids
        win._update_sel_label()
        win.refresh_view()
        win.statusBar().showMessage(f"Mesh analysis: {gids.size} element(s) selected ({what}) — 'Set…' makes an "
                                    "element set of them", 10000)

    def _select_flagged(self):
        """Select the elements beyond the limits of the chosen metric."""
        k = self.metric_cb.currentData()
        if self.rep is None or k is None:
            return
        w, e = MC.flags(self.rep, k)
        self._select(self.rep["gid"][w | e], MC.METRICS[k][0])

    def _select_all_flagged(self):
        """Select all the elements beyond an error limit (all metrics)."""
        if self.rep is None:
            return
        m = np.zeros(len(self.rep["gid"]), bool)
        for k in self.rep["summary"]:
            w, e = MC.flags(self.rep, k)
            m |= w | e
        g = list(self.rep["gid"][m])
        ov = self.rep.get("overlaps")
        if ov is not None and len(ov.get("gid", [])):
            g += list(ov["gid"])
        self._select(g, "all the limits")

    def _select_row(self, table):
        """Select the element of the current row of a table and zoom on it."""
        r = table.currentRow()
        it = table.item(r, 0)
        if it is None:
            return
        gid = it.data(QtCore.Qt.ItemDataRole.UserRole)
        if gid is None:
            return
        self._select([gid], f"element {gid + 1}")
        c = self._centre(gid)
        if c is not None:
            try:
                self.win.plotter.set_focus(c)
                self.win.plotter.render()
            except Exception:  # noqa: BLE001
                pass

    def _export_html(self):
        """Export the report as an HTML file."""
        if self.rep is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Mesh analysis report", "mesh_analysis.html",
                                                        "HTML (*.html)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(MC.to_html(self.rep, "Mesh analysis: " + ", ".join(self.names[:20])
                                    + (" …" if len(self.names) > 20 else "")))
            self.win.statusBar().showMessage(f"Report written: {path}", 8000)

    def _export_csv(self):
        """Export the per-element metrics as a CSV file."""
        if self.rep is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Element values", "mesh_analysis.csv", "CSV (*.csv)")
        if path:
            MC.write_csv(self.rep, path)
            self.win.statusBar().showMessage(f"Element values written: {path}", 8000)

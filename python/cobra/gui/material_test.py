""""Test on 1 element" window of the built-in laws: single-element tests (tension, compression, shear,
confined compression, hydrostatic) at several rates and temperatures, compared with the theoretical response
(see eltest.py).
"""
from __future__ import annotations

from html import escape as html_escape

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor  # noqa: F401
from .plotwin import CurvePlots

from .. import eltest

MARKERS = ["o", "s", "d", "+", "o", "s", "d", "+", "o"]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#7f7f7f"]


def _floats(text: str) -> list[float]:
    """Numbers of a text list (separators: spaces, commas, semicolons)."""
    out = []
    for tok in text.replace(";", " ").replace(",", " ").split():
        out.append(float(tok))
    if not out:
        raise ValueError("empty list")
    return out


class MaterialTestDialog(QtWidgets.QDialog):
    """Dialog of the single-element tests of a material: test plan, run, plots and formulas."""
    def __init__(self, spec: dict, name: str, parent=None):
        """Build the dialog for the material spec named name (default plan from eltest.default_plan)."""
        super().__init__(parent)
        self.spec, self.name, self.results = spec, name, []
        self.setWindowTitle(f"Single-element tests — {name}")
        self.resize(1180, 820)
        plan = eltest.default_plan(spec)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(
            "One C3D8R cube (1 mm) loaded at imposed strain rate, compared with the theoretical response of the\n"
            "model (closed form or fine time integration of the model equations, independent of the solver).\n"
            "Rates and temperatures are real: the element inertia is adjusted (quasi-static test, ~3000 steps)."))
        top = QtWidgets.QHBoxLayout()
        box = QtWidgets.QGroupBox("Tests (strain range: log strain, γ for shear, μ for hydrostatic)")
        g = QtWidgets.QGridLayout(box)
        self.test_cb, self.test_eps = {}, {}
        for i, t in enumerate(eltest.available_tests(spec)):
            cb = QtWidgets.QCheckBox(eltest.TESTS[t]); cb.setChecked(t in plan["tests"])
            e = QtWidgets.QLineEdit(f"{plan['strain'][t]:g}"); e.setMaximumWidth(90)
            g.addWidget(cb, i, 0); g.addWidget(QtWidgets.QLabel("up to"), i, 1); g.addWidget(e, i, 2)
            self.test_cb[t], self.test_eps[t] = cb, e
        top.addWidget(box)
        f = QtWidgets.QFormLayout()
        self.rates = QtWidgets.QLineEdit(", ".join(f"{r:g}" for r in plan["rates"]))
        self.rates.setToolTip("Strain rates (1/s): all of them at the first temperature")
        self.temps = QtWidgets.QLineEdit(", ".join(f"{T:g}" for T in plan["temps"]))
        self.temps.setToolTip("Initial temperatures (K): the other temperatures at the median rate")
        f.addRow("Strain rates (1/s)", self.rates)
        f.addRow("Temperatures (K)", self.temps)
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Run"); self.run_btn.clicked.connect(self.run)
        b = QtWidgets.QPushButton("Export CSV…"); b.clicked.connect(self.export)
        row.addWidget(self.run_btn); row.addWidget(b); row.addStretch()
        f.addRow(row)
        self.status = QtWidgets.QLabel("")
        f.addRow(self.status)
        w = QtWidgets.QWidget(); w.setLayout(f)
        top.addWidget(w, 1)
        lay.addLayout(top)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Plot"))
        self.plot_combo = QtWidgets.QComboBox()
        self.plot_combo.currentIndexChanged.connect(lambda *_: self.draw())
        row.addWidget(self.plot_combo, 1)
        lay.addLayout(row)
        mid = QtWidgets.QHBoxLayout()
        self.plots = CurvePlots(self)
        mid.addWidget(self.plots.widget(), 1)
        self.legend = QtWidgets.QLabel(); self.legend.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.legend.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        sc = QtWidgets.QScrollArea(); sc.setWidget(self.legend); sc.setWidgetResizable(True)
        sc.setMinimumWidth(230); sc.setMaximumWidth(330)
        mid.addWidget(sc)
        lay.addLayout(mid, 1)
        self.text = QtWidgets.QPlainTextEdit(); self.text.setReadOnly(True)
        self.text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.theory = QtWidgets.QTextBrowser()             # formulas of the theory of the displayed plot
        self.theory.setOpenExternalLinks(False)
        self.bottom = QtWidgets.QTabWidget()
        self.bottom.addTab(self.theory, "Theory — formulas of the plotted test")
        self.bottom.addTab(self.text, "Summary (all tests)")
        self.bottom.setMinimumHeight(230)
        lay.addWidget(self.bottom)
        self._chart = None
        self.finished.connect(lambda *_: self.plots.close())

    # ------------------------------------------------------------------
    def plan(self) -> dict:
        """Test plan from the widgets (tests, rates, temperatures, strain ranges)."""
        tests = [t for t, cb in self.test_cb.items() if cb.isChecked()]
        if not tests:
            raise ValueError("no test selected")
        strain = {}
        for t in tests:
            v = float(self.test_eps[t].text())
            if not v > 0:
                raise ValueError(f"{eltest.TESTS[t]}: strain range must be > 0")
            if t in ("compression", "compression_2", "uniaxial_strain") and v > 3:
                raise ValueError(f"{eltest.TESTS[t]}: log strain ≤ 3 expected")
            strain[t] = v
        rates = _floats(self.rates.text())
        temps = _floats(self.temps.text())
        if min(rates) <= 0 or min(temps) <= 0:
            raise ValueError("rates and temperatures must be > 0")
        return {"tests": tests, "rates": rates, "temps": temps, "strain": strain}

    def run(self):
        """Run the plan with a progress dialog, then show the summary and the plots."""
        try:
            plan = self.plan()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Tests", str(exc)); return
        prog = QtWidgets.QProgressDialog("Single-element tests…", "Cancel", 0, 100, self)
        prog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)

        class _Stop(Exception):
            """Raised by the progress callback when the user cancels."""
            pass

        def cb(i, n, txt):
            """Progress callback: update the progress dialog (raises _Stop if cancelled)."""
            prog.setMaximum(max(n, 1)); prog.setValue(i); prog.setLabelText(txt)
            QtWidgets.QApplication.processEvents()
            if prog.wasCanceled():
                raise _Stop()
        self.run_btn.setEnabled(False)
        try:
            self.results = eltest.run_plan(self.spec, plan, progress=cb)
        except _Stop:
            self.status.setText("cancelled"); return
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Tests", str(exc)); return
        finally:
            prog.close(); self.run_btn.setEnabled(True)
        self.text.setPlainText(eltest.summary(self.results)
                               + "\n\nSymbols: solver (one C3D8R); lines: theory. Deviation relative to the maximum "
                                 "theoretical value; failure x: strain at element erosion.")
        errs = [r for r in self.results if r.get("error")]
        if errs:
            first = errs[0]["error"].strip().splitlines()[-1] if errs[0]["error"].strip() else "?"
            self.status.setText(f"<span style='color:#d33'>{len(self.results)} test(s) done — solver failed for "
                                f"{len(errs)} of them (no symbols on the plot): {html_escape(first[:400])}</span>")
            self.status.setWordWrap(True)
        else:
            self.status.setText(f"{len(self.results)} test(s) done")
        self._fill_plots()

    def _fill_plots(self):
        """Fill the list of available plots (main curves, p-q, temperature, damage)."""
        self.plot_combo.blockSignals(True)
        self.plot_combo.clear()
        tests = list(dict.fromkeys(r["test"] for r in self.results))
        for t in tests:
            self.plot_combo.addItem(eltest.TESTS[t], ("main", t))
        if "uniaxial_strain" in tests:
            self.plot_combo.addItem("Confined compression: path in the p – q plane", ("pq", "uniaxial_strain"))
        mp = eltest._Mat(self.spec)
        if mp.m["heating"] == "adiabatic":
            for t in tests:
                if t != "hydrostatic":
                    self.plot_combo.addItem(f"{eltest.TESTS[t]}: temperature", ("T", t))
        if mp.m["hardening"] in ("jh2", "jh1", "jhb") or mp.m["failure"] == "johnson_cook" or mp.m["damage"] != "none":
            for t in tests:
                if t != "hydrostatic":
                    self.plot_combo.addItem(f"{eltest.TESTS[t]}: damage D", ("dmg", t))
        self.plot_combo.blockSignals(False)
        self.draw()

    def draw(self):
        """Draw the selected plot (FE markers and theoretical lines) and its formulas."""
        data = self.plot_combo.currentData()
        if not data or not self.results:
            return
        kind, test = data
        self.plots.clear()
        pl = self.plots
        entries = []
        runs = [r for r in self.results if r["test"] == test]
        mp = eltest._Mat(self.spec)
        for i, r in enumerate(runs):
            col = COLORS[i % len(COLORS)]
            lab = f"ε̇ = {r['rate']:g} /s, T = {r['T']:g} K"
            for src in ("ref", "fe"):
                c = r[src]
                if c is None or c["x"].size < 2:
                    continue
                if kind == "main":
                    x, y = c["x"], c["y"] / 1e6
                elif kind == "pq":
                    if "p" not in c:
                        continue
                    x, y = c["p"] / 1e6, c["q"] / 1e6
                else:
                    if kind not in c:
                        continue
                    x, y = c["x"], c[kind]
                x, y = np.asarray(x, float), np.asarray(y, float)
                if src == "ref":                         # theory: solid line
                    pl.line(0, x, y, color=col, width=2.0, label=f"{lab} (theory)")
                else:                                    # solver: markers (about 22 per curve)
                    k = max(1, x.size // 22)
                    sel = np.unique(np.r_[np.arange(0, x.size, k), x.size - 1])
                    pl.scatter(0, x[sel], y[sel], color=col, size=9, style=MARKERS[i % len(MARKERS)],
                               label=f"{lab} (solver)")
                if src == "ref" and c.get("initiation_x") is not None and kind == "main":   # initiation
                    xi = float(c["initiation_x"])
                    o = np.argsort(c["x"])
                    yi = float(np.interp(xi, c["x"][o], c["y"][o])) / 1e6
                    pl.scatter(0, np.array([xi]), np.array([yi]), color="k", size=13, style="d", label="initiation")
                if src == "fe" and c.get("failed_x") is not None and kind == "main":
                    pl.scatter(0, np.array([c["x"][-1]], float), np.array([c["y"][-1] / 1e6], float), color="k",
                               size=16, style="x", label="failure")
            entries.append((lab, col))
        if kind == "pq" and mp.m["hardening"] in ("jh2", "jh1", "jhb", "drucker_prager"):
            pm = max((float(np.max(r["ref"]["p"])) for r in runs if "p" in r["ref"]), default=1e9)
            s = eltest.jh2_surfaces(self.spec, 1.1 * pm)
            pl.line(0, s["p"] / 1e6, s["intact"] / 1e6, color="k", width=1.5, style="--", label="intact strength")
            pl.line(0, s["p"] / 1e6, s["fractured"] / 1e6, color="#777777", width=1.5, style="--",
                    label="fractured strength")
            nm = {"jh2": "JH-2", "jh1": "JH-1", "jhb": "JHB", "drucker_prager": "Drucker-Prager"}[mp.m["hardening"]]
            entries += [(f"{nm} intact strength", "k"), (f"{nm} fractured strength", "#777777")]
        xl, yl = eltest.AXES[test]
        if kind == "pq":
            xl, yl = "pressure p (MPa)", "von Mises stress q (MPa)"
        elif kind == "T":
            yl = "temperature T (K)"
        elif kind == "dmg":
            yl = "damage D"
        pl.labels(0, xlabel=xl, ylabel=yl)
        pl.draw()
        sym = {"o": "&#9679;", "s": "&#9632;", "d": "&#9670;", "+": "+", "x": "&#215;"}
        rows = []
        for j, (lab, c) in enumerate(entries):
            mk = sym.get(MARKERS[j % len(MARKERS)], "&#9679;") if j < len(runs) else ""
            rows.append(f"<span style='color:{c}; font-size:16px'>&#9644;{mk}</span>&nbsp;{lab}")
        self.legend.setText("<b>line</b>: theory<br><b>symbols</b>: solver (C3D8R)<br><b>×</b> (black): element "
                            "erosion<br><b>&#9670;</b> (black): damage initiation (theory)<br><br>" + "<br>".join(rows))
        try:
            self.theory.setHtml(eltest.formulas(self.spec, test, kind))
        except Exception as exc:  # noqa: BLE001
            self.theory.setPlainText(f"(formulas unavailable: {exc})")

    def export(self):
        """Export the curves to a CSV file."""
        if not self.results:
            QtWidgets.QMessageBox.information(self, "Export", "run the tests first"); return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export the curves", f"{self.name}_tests.csv",
                                                     "CSV (*.csv)")
        if p:
            eltest.export_csv(self.results, p)

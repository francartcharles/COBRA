"""Curve plots of the interface (histories, X/Y curves, energies, probe, crack, material test).

Drawn with matplotlib when it is installed: navigation toolbar (home, back / forward, pan, zoom on a rectangle,
axis and curve settings — limits, labels, log scales, styles —, save as PNG / PDF / SVG), mouse coordinates in the
toolbar and a data cursor that snaps to the nearest point of the curves (curve, x, y). Without matplotlib the
plots fall back to the VTK charts of pyvista (zoom with the wheel, no toolbar).

    plots = CurvePlots(parent, nrows=2)          # one panel per row, x axes shared
    plots.line(0, t, v, color="b", label="mean")
    plots.labels(0, title="Velocity V3", xlabel="time (µs)", ylabel="V3 (m/s)")
    widget = plots.widget()                      # toolbar + canvas, to put in a layout
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

try:  # matplotlib with the Qt backend (PySide6)
    import matplotlib
    matplotlib.use("QtAgg", force=False)
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    HAVE_MPL = True
except Exception:  # noqa: BLE001
    HAVE_MPL = False

#: pyvista marker styles -> matplotlib
_MARKERS = {"o": "o", "s": "s", "d": "D", "+": "+", "x": "x", "^": "^"}


def _fmt(v: float) -> str:
    return f"{v:.6g}"


if HAVE_MPL:
    class _Toolbar(NavigationToolbar2QT):
        """Standard matplotlib toolbar + data cursor + copy of the curve data."""

        def __init__(self, canvas, parent, plots):
            super().__init__(canvas, parent)
            self._plots = plots
            self.addSeparator()
            self.cursor_act = self.addAction("Data cursor")
            self.cursor_act.setCheckable(True)
            self.cursor_act.setToolTip("Show the nearest point of the curves under the mouse (curve, x, y);\n"
                                       "click: keep the annotation, right click: remove the kept annotations")
            self.cursor_act.toggled.connect(plots._cursor_toggled)
            act = self.addAction("Copy data")
            act.setToolTip("Copy the plotted curves to the clipboard (tab-separated, one block per curve)")
            act.triggered.connect(plots.copy_data)
            act = self.addAction("Grid")
            act.setCheckable(True); act.setChecked(True)
            act.setToolTip("Show / hide the grid")
            act.toggled.connect(plots._grid)


class CurvePlots:
    """nrows stacked panels (shared x axis by default), matplotlib or pyvista backend."""

    def __init__(self, parent, nrows: int = 1, sharex: bool = True, force_vtk: bool = False):
        self.parent = parent
        self.nrows = max(1, int(nrows))
        self.mpl = HAVE_MPL and not force_vtk
        self._names: dict = {}            # artist -> curve name (data cursor)
        self._kept: list = []
        if self.mpl:
            self.fig = Figure(figsize=(8, 3 * self.nrows), layout="constrained")
            axs = self.fig.subplots(self.nrows, 1, sharex=sharex, squeeze=False)
            self.axes = [a[0] for a in axs]
            for ax in self.axes:
                ax.grid(True, alpha=0.35)
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            self.toolbar = _Toolbar(self.canvas, parent, self)
            self._hover = None
            self._cid = []
        else:
            import pyvista as pv
            from pyvistaqt import QtInteractor
            self._pv = pv
            self.sub = QtInteractor(parent, shape=(self.nrows, 1))
            self.charts = []
            for i in range(self.nrows):
                self.sub.subplot(i, 0)
                ch = pv.Chart2D()
                ch.legend_visible = False
                self.sub.add_chart(ch)
                self.charts.append(ch)

    # --- drawing -----------------------------------------------------------------------------------------------
    def line(self, i, x, y, color="b", label="", width=2.0, style="-"):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.mpl:
            (ln,) = self.axes[i].plot(x, y, color=color, lw=width, ls=style, label=label or None)
            self._names[ln] = label
            return ln
        return self.charts[i].line(x, np.nan_to_num(y), color=color, width=width, style=style, label=label)

    def scatter(self, i, x, y, color="b", size=6, style="o", label=""):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.mpl:
            (ln,) = self.axes[i].plot(x, y, ls="none", marker=_MARKERS.get(style, "o"), ms=size * 0.8,
                                      color=color, mfc="none" if style in ("o", "s", "d") else color,
                                      label=label or None)
            self._names[ln] = label
            return ln
        return self.charts[i].scatter(x, np.nan_to_num(y), color=color, size=size, style=style, label=label)

    def labels(self, i, title=None, xlabel=None, ylabel=None):
        if self.mpl:
            ax = self.axes[i]
            if title:
                ax.set_title(title, fontsize=10)
            if xlabel:
                ax.set_xlabel(xlabel)
            if ylabel:
                ax.set_ylabel(ylabel)
        else:
            ch = self.charts[i]
            if title:
                ch.title = title
            if xlabel:
                ch.x_label = xlabel
            if ylabel:
                ch.y_label = ylabel

    def clear(self):
        """Remove all the curves (panels kept)."""
        self._names.clear(); self._kept.clear(); self._hover = None
        if self.mpl:
            for ax in self.axes:
                ax.cla(); ax.grid(True, alpha=0.35)
        else:
            for ch in self.charts:
                ch.clear()

    def draw(self):
        if self.mpl:
            for ax in self.axes:
                ax.relim(); ax.autoscale_view()
            self.toolbar.update()          # new home view of the navigation stack
            self.canvas.draw_idle()
        else:
            self.sub.render()

    def widget(self) -> QtWidgets.QWidget:
        """Toolbar + canvas (matplotlib) or the VTK widget."""
        if not self.mpl:
            return self.sub.interactor
        w = QtWidgets.QWidget(self.parent)
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        v.addWidget(self.toolbar)
        v.addWidget(self.canvas, 1)
        self.canvas.draw_idle()
        return w

    def close(self):
        if not self.mpl:
            try:
                self.sub.close()
            except Exception:  # noqa: BLE001
                pass

    # --- toolbar tools -----------------------------------------------------------------------------------------
    def _grid(self, on):
        for ax in self.axes:
            ax.grid(on, alpha=0.35)
        self.canvas.draw_idle()

    def curves(self):
        """[(panel, name, x, y)] of the plotted curves."""
        out = []
        if not self.mpl:
            return out
        for i, ax in enumerate(self.axes):
            for ln in ax.get_lines():
                if ln in self._names:
                    x, y = ln.get_data()
                    out.append((i, self._names[ln] or f"curve {len(out) + 1}", np.asarray(x, float),
                                np.asarray(y, float)))
        return out

    def copy_data(self):
        """Curves to the clipboard: one block per curve (x and y columns, axis labels as header)."""
        blocks = []
        for i, name, x, y in self.curves():
            ax = self.axes[i]
            title = ax.get_title()
            head = f"# {title + ' — ' if title else ''}{name}"
            xl, yl = ax.get_xlabel() or self.axes[-1].get_xlabel() or "x", ax.get_ylabel() or "y"
            rows = "\n".join(f"{_fmt(a)}\t{_fmt(b)}" for a, b in zip(x, y))
            blocks.append(f"{head}\n{xl}\t{yl}\n{rows}")
        QtWidgets.QApplication.clipboard().setText("\n\n".join(blocks))

    def nearest(self, ax, xd, yd):
        """Nearest plotted point of axes ax to the display position (xd, yd): (name, x, y, distance in pixels)."""
        best = None
        for ln in ax.get_lines():
            if ln not in self._names or not ln.get_visible():
                continue
            x, y = (np.asarray(a, float) for a in ln.get_data())
            ok = np.isfinite(x) & np.isfinite(y)
            if not ok.any():
                continue
            x, y = x[ok], y[ok]
            pts = ax.transData.transform(np.column_stack([x, y]))
            d = np.hypot(pts[:, 0] - xd, pts[:, 1] - yd)
            k = int(np.argmin(d))
            if best is None or d[k] < best[3]:
                best = (self._names[ln], float(x[k]), float(y[k]), float(d[k]), ln.get_color())
        return best

    def _cursor_toggled(self, on):
        for c in self._cid:
            self.canvas.mpl_disconnect(c)
        self._cid = []
        if on:
            if self.toolbar.mode:        # leave pan / zoom
                (self.toolbar.pan if "pan" in str(self.toolbar.mode) else self.toolbar.zoom)()
            self._cid = [self.canvas.mpl_connect("motion_notify_event", self._on_move),
                         self.canvas.mpl_connect("button_press_event", self._on_click)]
        else:
            self._remove_hover()
            self.canvas.draw_idle()

    def _remove_hover(self):
        if self._hover is not None:
            for a in self._hover:
                a.remove()
            self._hover = None

    def _annotate(self, ax, hit):
        name, x, y, _, col = hit
        mk, = ax.plot([x], [y], "o", ms=8, mfc="none", mec=col, mew=2, zorder=10)
        txt = (f"{name}\n" if name else "") + f"x = {_fmt(x)}\ny = {_fmt(y)}"
        an = ax.annotate(txt, (x, y), xytext=(12, 12), textcoords="offset points", fontsize=8, zorder=11,
                         bbox=dict(boxstyle="round,pad=0.3", fc="#ffffe8", ec=col, alpha=0.95),
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        return [mk, an]

    def _on_move(self, ev):
        self._remove_hover()
        if ev.inaxes is not None:
            hit = self.nearest(ev.inaxes, ev.x, ev.y)
            if hit is not None and hit[3] < 60:
                self._hover = self._annotate(ev.inaxes, hit)
                self.toolbar.set_message(f"{hit[0]}: x = {_fmt(hit[1])}, y = {_fmt(hit[2])}")
        self.canvas.draw_idle()

    def _on_click(self, ev):
        if ev.inaxes is None:
            return
        if ev.button == 3:                       # right click: remove the kept annotations
            for grp in self._kept:
                for a in grp:
                    a.remove()
            self._kept.clear()
        elif ev.button == 1 and self._hover is not None:
            self._kept.append(self._hover)
            self._hover = None
        self.canvas.draw_idle()


def legend_html_color(col) -> str:
    """Colour of a legend entry as #rrggbb (matplotlib or pyvista notation)."""
    if HAVE_MPL:
        try:
            from matplotlib.colors import to_hex
            return to_hex(col)
        except Exception:  # noqa: BLE001
            pass
    try:
        import pyvista as pv
        return pv.Color(col).hex_rgb
    except Exception:  # noqa: BLE001
        return str(col)

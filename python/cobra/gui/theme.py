"""Themes of the interface: day mode / night mode (Fusion style + Qt palette, colours of the 3D view).

The choice is remembered (QSettings) and applied at start-up; toggle: menu View > Night mode (Ctrl+Shift+N)
or button of the view toolbar. Internal theme names: "jour" (day) and "nuit" (night).
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")      # pyvistaqt / qtpy: PySide6

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

# colours used outside the Qt widgets (3D view, sketches, overlay texts)
THEMES = {
    "jour": {
        "bg": "white", "bg_top": "#dfe6ee",
        "text": "black", "outline": "#101010", "accent": "#1f3b73", "warn": "#b00000", "probe": "#5a0070",
        "edge": "#4a5a6a", "res_edge": "#303030", "ghost": "#d4d4d4", "disabled": "#9a9a9a",
        "prompt": "#1a4a8a", "error_bg": "#ffd6d6",
        # sketches
        "sk_bg": (250, 251, 253), "sk_grid": (226, 230, 236), "sk_minor": (150, 170, 200),
        "sk_line": (20, 40, 90), "sk_node_fill": (255, 255, 255), "sk_dim_fill": (235, 245, 255),
        "sk_dim_free": (255, 245, 220), "sk_dim": (0, 110, 180), "sk_cursor": (90, 90, 90),
        "sk_xlab": (120, 40, 40), "sk_ylab": (30, 110, 40),
    },
    "nuit": {
        "bg": "#1b1e23", "bg_top": "#2c323b",
        "text": "#e6e6e6", "outline": "#d8dde3", "accent": "#8fb4ff", "warn": "#ff7070", "probe": "#e3a6ff",
        "edge": "#8a9aaa", "res_edge": "#202020", "ghost": "#4a4f57", "disabled": "#7d828a",
        "prompt": "#8fb4ff", "error_bg": "#6b2b2b",
        "sk_bg": (30, 33, 38), "sk_grid": (52, 58, 66), "sk_minor": (80, 100, 130),
        "sk_line": (170, 200, 255), "sk_node_fill": (40, 44, 50), "sk_dim_fill": (35, 55, 75),
        "sk_dim_free": (75, 60, 30), "sk_dim": (110, 180, 240), "sk_cursor": (170, 170, 170),
        "sk_xlab": (235, 130, 130), "sk_ylab": (130, 215, 140),
    },
}

_current = "jour"
_listeners = []


def current() -> str:
    """Name of the current theme ("jour" or "nuit")."""
    return _current


def is_dark() -> bool:
    """Is the night theme active?"""
    return _current == "nuit"


# display settings of the 3D view chosen by the user (View > Display settings...), remembered
DEFAULT_PREFS = {"bg_custom": False, "bg": "#ffffff", "bg_top": "#dfe6ee", "gradient": True,
                 "text_custom": False, "text": "#000000",
                 "font_info": 10, "font_bar_title": 12, "font_bar_label": 11, "font_probe": 9,
                 "bar_labels": 0, "sph_size": 7, "sph_flat": False}
prefs = dict(DEFAULT_PREFS)


def load_prefs():
    """Load the display preferences of the 3D view from QSettings."""
    try:
        st = _settings()
        for k, v in DEFAULT_PREFS.items():
            val = st.value(f"display/{k}", v)
            if isinstance(v, bool):
                val = val in (True, "true", "True", 1, "1")
            elif isinstance(v, int):
                val = int(val)
            prefs[k] = val
    except Exception:  # noqa: BLE001
        pass


def save_prefs():
    """Save the display preferences of the 3D view to QSettings."""
    try:
        st = _settings()
        for k in DEFAULT_PREFS:
            st.setValue(f"display/{k}", prefs[k])
    except Exception:  # noqa: BLE001
        pass


def color(key: str):
    """Colour of the current theme (string for PyVista, RGB tuple for the sketches)."""
    if key == "text" and prefs.get("text_custom"):
        return prefs["text"]
    return THEMES[_current][key]


def background():
    """(bottom colour, top colour or None) of the background of the 3D view."""
    if prefs.get("bg_custom"):
        return prefs["bg"], (prefs["bg_top"] if prefs.get("gradient") else None)
    return THEMES[_current]["bg"], THEMES[_current]["bg_top"]


def font(key: str) -> int:
    """Font size of the 3D view: 'info' (texts), 'bar_title', 'bar_label' (scale bar), 'probe'."""
    return int(prefs.get(f"font_{key}", DEFAULT_PREFS[f"font_{key}"]))


def notify():
    """Notify the views after a change of the display settings."""
    try:
        import pyvista as pv
        pv.global_theme.font.color = color("text")
    except Exception:  # noqa: BLE001
        pass
    for fn in list(_listeners):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass


def qcolor(key: str) -> QtGui.QColor:
    """QColor of a theme colour."""
    c = color(key)
    return QtGui.QColor(*c) if isinstance(c, tuple) else QtGui.QColor(c)


def on_change(fn):
    """Register a function called (without argument) after each change of theme."""
    _listeners.append(fn)


def _settings():
    """QSettings of the application."""
    return QtCore.QSettings("Cobra", "Cobra")


def saved_theme() -> str:
    """Saved theme ("jour" by default)."""
    try:
        v = _settings().value("theme", "jour")
    except Exception:  # noqa: BLE001
        v = "jour"
    return v if v in THEMES else "jour"


def _dark_palette() -> QtGui.QPalette:
    """Qt palette of the night theme."""
    P = QtGui.QPalette
    pal = P()
    win, base, alt, text = QtGui.QColor(43, 47, 54), QtGui.QColor(30, 33, 38), QtGui.QColor(38, 42, 48), \
        QtGui.QColor(225, 228, 232)
    dis = QtGui.QColor(128, 132, 138)
    hl = QtGui.QColor(58, 110, 190)
    for role, col in [(P.ColorRole.Window, win), (P.ColorRole.WindowText, text), (P.ColorRole.Base, base),
                      (P.ColorRole.AlternateBase, alt), (P.ColorRole.ToolTipBase, QtGui.QColor(50, 54, 62)),
                      (P.ColorRole.ToolTipText, text), (P.ColorRole.Text, text), (P.ColorRole.Button, win),
                      (P.ColorRole.ButtonText, text), (P.ColorRole.BrightText, QtGui.QColor(255, 90, 90)),
                      (P.ColorRole.Link, QtGui.QColor(120, 170, 255)), (P.ColorRole.Highlight, hl),
                      (P.ColorRole.HighlightedText, QtGui.QColor(255, 255, 255)),
                      (P.ColorRole.PlaceholderText, dis), (P.ColorRole.Light, QtGui.QColor(70, 75, 84)),
                      (P.ColorRole.Midlight, QtGui.QColor(58, 63, 70)), (P.ColorRole.Mid, QtGui.QColor(36, 39, 44)),
                      (P.ColorRole.Dark, QtGui.QColor(22, 24, 28)), (P.ColorRole.Shadow, QtGui.QColor(10, 10, 12))]:
        pal.setColor(role, col)
    for role in (P.ColorRole.WindowText, P.ColorRole.Text, P.ColorRole.ButtonText):
        pal.setColor(P.ColorGroup.Disabled, role, dis)
    pal.setColor(P.ColorGroup.Disabled, P.ColorRole.Base, QtGui.QColor(36, 39, 44))
    pal.setColor(P.ColorGroup.Disabled, P.ColorRole.Button, QtGui.QColor(38, 41, 46))
    return pal


def _light_palette() -> QtGui.QPalette:
    """Standard Qt palette of the day theme."""
    style = QtWidgets.QApplication.style()
    return style.standardPalette() if style is not None else QtGui.QPalette()


def apply(name: str | None = None, save: bool = True):
    """Apply the theme `name` ('jour' / 'nuit') to the application and to the registered views."""
    global _current
    name = name if name in THEMES else saved_theme()
    _current = name
    app = QtWidgets.QApplication.instance()
    if app is not None:
        fusion = QtWidgets.QStyleFactory.create("Fusion")
        if fusion is not None:
            app.setStyle(fusion)
        app.setPalette(_dark_palette() if name == "nuit" else _light_palette())
        app.setStyleSheet("QToolTip { color: #e1e4e8; background-color: #32363e; border: 1px solid #555; }"
                          if name == "nuit" else "")
    try:
        import pyvista as pv
        pv.global_theme.font.color = color("text")
    except Exception:  # noqa: BLE001
        pass
    if save:
        try:
            _settings().setValue("theme", name)
        except Exception:  # noqa: BLE001
            pass
    for fn in list(_listeners):
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass

"""Cobra graphical interface (PySide6 + PyVista).

    python -m cobra.gui [case.cobra.json]
"""


def main(argv=None):
    """Start the interface (see app.main)."""
    from .app import main as _main
    return _main(argv)

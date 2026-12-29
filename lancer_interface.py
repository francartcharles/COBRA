"""Start the Cobra graphical interface.

    python lancer_interface.py [case.cobra.json] [--replay journal.rpy]

The operations of the session are recorded in cobra.rpy (journal, Python; see python/cobra/journal.py).

Works without installing the Python package (only its dependencies are needed:
pip install numpy pyside6 pyvista pyvistaqt).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
os.chdir(ROOT)              # runs go to cobra/runs/ by default

try:
    from cobra.gui.app import main
except ImportError as exc:
    print(f"Missing dependency: {exc}\n"
          "Install them with:  pip install numpy pyside6 pyvista pyvistaqt")
    sys.exit(1)

sys.exit(main())

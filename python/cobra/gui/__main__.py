"""Entry point of python -m cobra.gui: starts the main window."""
import sys

from .app import main

if __name__ == "__main__":          # worker processes started by the interface (batch meshing): no window
    sys.exit(main())

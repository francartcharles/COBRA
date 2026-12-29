"""Run a Cobra job from a case file, in the console (without the graphical interface).

    python cobra_job.py case.cobra.json [options]        (python cobra_job.py -h: all the options)

Examples:
    python cobra_job.py impact.cobra.json -t 16
    python cobra_job.py impact.cobra.json -t 16 --t-end 2e-4 --output-dt 2e-6 --restart-dt 5e-5 -o runs/impact_long
    python cobra_job.py impact.cobra.json --continue --t-end 4e-4 -o runs/impact_long
    python cobra_job.py impact.cobra.json --check

Works without installing the Python package (only its dependencies: numpy, scipy; gmsh for CAD parts).
Ctrl+C: clean stop (last frame and restart file written); twice: solver killed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from cobra.console import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

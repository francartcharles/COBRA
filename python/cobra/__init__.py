"""Cobra: Python interface of the explicit finite element solver (Fortran).

The package builds models (nodes, element blocks, materials, loads, contacts), writes the binary input of
the solver, runs it and reads its results. The GUI lives in cobra.gui.
"""
from .model import Model, Control, Elastic, JohnsonCook, ELEMENT_TYPES, element_volumes
from .results import Results, Frame
from . import meshgen

__all__ = ["Model", "Control", "Elastic", "JohnsonCook", "Results", "Frame", "meshgen",
           "ELEMENT_TYPES", "element_volumes"]
__version__ = "0.1.0"

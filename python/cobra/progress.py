"""Progress reporting of long computations (meshing), shown by the GUI as a percentage bar.

    with progress.task(callback):          # callback(fraction 0-1, label)
        with progress.scope(0.0, 0.5, "meshing"):
            progress.report(0.3)           # -> 15 %

Calls made outside a task, or from another thread (background computations of the GUI), are ignored.
"""
from __future__ import annotations

import contextlib
import threading

_state = {"cb": None, "thread": None, "stack": [], "label": "", "last": 0.0}


def _active():
    """True when a task is active and the caller runs in the thread that opened it."""
    return _state["cb"] is not None and _state["thread"] == threading.get_ident()


@contextlib.contextmanager
def task(callback):
    """Context manager opening a progress task: every report() made inside, from this thread, is
    sent to callback(global fraction 0-1, label). The previous task state is restored on exit.
    """
    old = dict(_state)
    _state.update(cb=callback, thread=threading.get_ident(), stack=[(0.0, 1.0)], label="", last=0.0)
    try:
        yield
    finally:
        _state.update(old)


@contextlib.contextmanager
def scope(lo, hi, label=None):
    """Context manager: sub-step covering the fraction [lo, hi] of the current step (nested scopes
    multiply); label, if given, replaces the label shown while the sub-step runs.
    """
    if not _active():
        yield
        return
    a, b = _state["stack"][-1]
    _state["stack"].append((a + (b - a) * lo, a + (b - a) * hi))
    old = _state["label"]
    if label:
        _state["label"] = label
    report(0.0)
    try:
        yield
    finally:
        report(1.0)
        _state["stack"].pop()
        _state["label"] = old


def report(frac, label=None):
    """Report the progress frac (0 to 1) of the current step; label overrides the step label.

    The fraction is mapped to the global fraction of the task and never decreases.
    """
    if not _active():
        return
    a, b = _state["stack"][-1]
    f = a + (b - a) * min(max(float(frac), 0.0), 1.0)
    f = max(f, _state.get("last", 0.0))                  # the bar never moves backwards
    _state["last"] = f
    try:
        _state["cb"](f, label or _state["label"])
    except Exception:  # noqa: BLE001 (the display must never interrupt the computation)
        pass

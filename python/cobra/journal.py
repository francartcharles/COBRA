"""Journal of the operations of the interface (.rpy file written in Python) and its replay.

Recording (interface): every change of the case made in the interface (parts, meshing settings, materials,
interactions, boundary conditions, loads, sets, job settings...) and the operations of the File menu and of the
Job tab are written, as they happen, as Python commands to the file cobra.rpy of the current directory (the one
of the previous session is renamed cobra_previous.rpy). Environment variable COBRA_JOURNAL: other file, or 0 to
disable the journal.

    # --- 11:52:07  Parts
    session.set(['parts', 0, 'material'], 'Steel')
    # --- 11:52:31  File > Save case
    session.save_case(r'C:/cases/impact.cobra.json')
    session.run_job()

The changes of the case are written as differences between two successive states (set / delete / append /
insert / pop at a path of keys and indices of the case dictionary), so that every operation of the interface is
captured, whatever the dialog that produced it. What is not part of the case is not recorded (view, camera,
selection highlighting, result display). Heavy computations whose result is stored in files (batch meshing of
fragments, imported or remeshed meshes) are not redone: the replay reuses the files written at the time.

Replay:
    - interface: File > Replay journal… (the commands are applied, the case shown and meshed, the jobs run);
      also  python lancer_interface.py --replay cobra.rpy
    - without interface:  python -m cobra.journal cobra.rpy   (or  python cobra.rpy ; or replay(path) from a
      script): the case is rebuilt, saved, and the jobs are run with the solver.
The journal is a plain Python script: it can be edited (values changed, commands removed) and replayed.
"""
from __future__ import annotations

import copy
import datetime
import json
import os
import pprint
import sys
import time
from pathlib import Path

JOURNAL_NAME = "cobra.rpy"
PREVIOUS_NAME = "cobra_previous.rpy"

_ACTIVE = None          # session of the replay in progress (Session.current)


# --------------------------------------------------------------------------
# Differences between two states of the case
# --------------------------------------------------------------------------
def _default(o):
    """JSON conversion of the non-standard objects (numpy scalars and arrays, paths)."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def plain(case) -> tuple:
    """(copy of the case made only of JSON types, its JSON text)."""
    txt = json.dumps(case, default=_default, ensure_ascii=False)
    return json.loads(txt), txt


def _same(a, b) -> bool:
    """Equal values (NaN equal to itself, int / float types kept apart)."""
    if type(a) is not type(b):
        return False
    if a == b:
        return True
    return json.dumps(a, sort_keys=False) == json.dumps(b, sort_keys=False)


def case_diff(old, new, path=()):
    """Operations transforming old into new: ("set", path, value), ("delete", path), ("append", path, value),
    ("insert", path, index, value), ("pop", path, index). path: tuple of keys and indices."""
    if isinstance(old, dict) and isinstance(new, dict):
        common_old = [k for k in old if k in new]
        result = common_old + [k for k in new if k not in old]
        if result != list(new):                       # order of the keys changed (renamed item...): whole value
            return [("set", path, new)]
        ops = [("delete", path + (k,)) for k in old if k not in new]
        for k in new:
            if k not in old:
                ops.append(("set", path + (k,), new[k]))
            elif not _same(old[k], new[k]):
                ops.extend(case_diff(old[k], new[k], path + (k,)))
        return ops
    if isinstance(old, list) and isinstance(new, list):
        no, nn = len(old), len(new)
        if nn == no + 1:                              # one item inserted (or appended)
            i = next((j for j in range(no) if not _same(old[j], new[j])), no)
            if all(_same(old[j], new[j + 1]) for j in range(i, no)):
                return [("append", path, new[i])] if i == no else [("insert", path, i, new[i])]
        if nn == no - 1:                              # one item removed
            i = next((j for j in range(nn) if not _same(old[j], new[j])), nn)
            if all(_same(old[j + 1], new[j]) for j in range(i, nn)):
                return [("pop", path, i)]
        # item by item, then items appended / removed at the end; whole list if too many changes (reordered...)
        m = min(no, nn)
        changed = [i for i in range(m) if not _same(old[i], new[i])]
        if len(changed) > max(4, m // 2):
            return [("set", path, new)]
        ops = []
        for i in changed:
            ops.extend(case_diff(old[i], new[i], path + (i,)))
        ops.extend(("append", path, v) for v in new[no:])
        ops.extend(("pop", path, nn) for _ in range(no - nn))
        return ops
    if _same(old, new):
        return []
    return [("set", path, new)]


def _lit(v, indent: int = 0) -> str:
    """Python literal of a JSON value (pretty-printed when long)."""
    s = pprint.pformat(v, width=110 - indent, sort_dicts=False)
    return s.replace("\n", "\n" + " " * indent)


def _arg(v) -> str:
    """Python literal of a command argument (raw string for the paths)."""
    if isinstance(v, (str, Path)):
        s = str(v)
        if "\\" in s and not s.endswith("\\") and "'" not in s:
            return "r'" + s + "'"
        return repr(s)
    return repr(v)


def _label_of(case, path) -> str:
    """Name of the item modified (part, BC, load...) for the comment of a command."""
    try:
        if len(path) >= 2 and isinstance(path[1], int):
            item = case[path[0]][path[1]]
            if isinstance(item, dict) and item.get("name"):
                return f"  # {path[0][:-1] if path[0].endswith('s') else path[0]} '{item['name']}'"
    except (KeyError, IndexError, TypeError):
        pass
    return ""


def format_ops(ops, new_case) -> list[str]:
    """Python lines of the operations of case_diff."""
    out = []
    for op in ops:
        kind, path = op[0], list(op[1])
        lab = _label_of(new_case, path)
        if kind == "set":
            head = f"session.set({path!r}, "
            out.append(head + _lit(op[2], len(head)) + ")" + lab)
        elif kind == "delete":
            out.append(f"session.delete({path!r})" + lab)
        elif kind == "append":
            head = f"session.append({path!r}, "
            nm = op[2].get("name") if isinstance(op[2], dict) else None
            out.append(head + _lit(op[2], len(head)) + ")" + (f"  # '{nm}'" if nm else ""))
        elif kind == "insert":
            head = f"session.insert({path!r}, {op[2]}, "
            out.append(head + _lit(op[3], len(head)) + ")")
        elif kind == "pop":
            out.append(f"session.pop({path!r}, {op[2]})")
    return out


# --------------------------------------------------------------------------
# Recording (used by the interface)
# --------------------------------------------------------------------------
class Recorder:
    """Writes the journal: differences of the case and commands, flushed at once (journal kept after a crash)."""

    def __init__(self, path, case: dict):
        """Journal at path (the previous file of the same name is renamed *_previous.rpy), baseline case."""
        self.path = Path(path).resolve()
        if self.path.exists():
            try:
                prev = self.path.with_name(PREVIOUS_NAME if self.path.name == JOURNAL_NAME
                                           else self.path.stem + "_previous.rpy")
                if prev.exists():
                    prev.unlink()
                self.path.rename(prev)
            except OSError:
                pass
        self._f = open(self.path, "w", encoding="utf-8")
        self.paused = False
        pydir = Path(__file__).resolve().parents[1]
        now = datetime.datetime.now()
        self._write([
            "# -*- coding: utf-8 -*-",
            f"# Cobra journal: operations of the interface session of {now:%Y-%m-%d %H:%M:%S}.",
            "# Replay: interface menu File > Replay journal…, or without interface:",
            f"#     python -m cobra.journal {self.path.name}      (or: python {self.path.name})",
            "# Plain Python: values can be edited, commands removed.",
            "import sys",
            "from math import inf, nan",
            f"sys.path.insert(0, {_arg(str(pydir))})",
            "from cobra.journal import Session",
            "session = Session.current()",
            ""])
        self._snap, self._txt = plain(case)

    @classmethod
    def open_default(cls, case: dict):
        """Journal of the interface: COBRA_JOURNAL (0: none) or cobra.rpy of the current directory; None if it
        cannot be written."""
        env = os.environ.get("COBRA_JOURNAL", "").strip()
        if env == "0":
            return None
        try:
            return cls(env or Path.cwd() / JOURNAL_NAME, case)
        except OSError:
            return None

    def _write(self, lines) -> None:
        """Lines written and flushed."""
        try:
            self._f.write("\n".join(lines) + "\n")
            self._f.flush()
        except (OSError, ValueError):
            pass

    def comment(self, text: str) -> None:
        """Comment line with the time."""
        self._write([f"# --- {datetime.datetime.now():%H:%M:%S}  {text}"])

    def check(self, case: dict, label: str = "") -> bool:
        """Records the differences between the last recorded state and case; True if something was written."""
        if self.paused or case is None:
            return False
        snap, txt = plain(case)
        if txt == self._txt:
            return False
        lines = format_ops(case_diff(self._snap, snap), snap)
        self._snap, self._txt = snap, txt
        if lines:
            self.comment(label or "case modified")
            self._write(lines)
        return bool(lines)

    def command(self, name: str, *args, label: str = "", baseline: dict | None = None) -> None:
        """Writes session.name(*args); baseline: new reference state of the case (opened / new case...)."""
        if self.paused:
            return
        self.comment(label or name.replace("_", " "))
        self._write([f"session.{name}({', '.join(_arg(a) for a in args)})"])
        if baseline is not None:
            self._snap, self._txt = plain(baseline)

    def reset(self, case: dict) -> None:
        """New reference state without writing (after a replay...)."""
        self._snap, self._txt = plain(case)

    def close(self) -> None:
        """End of the session."""
        self.comment("end of the session")
        try:
            self._f.close()
        except OSError:
            pass


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------
def _resolve(container, path):
    """(parent container, last key) of a path of the case."""
    if not path:
        raise ValueError("empty path")
    c = container
    for k in path[:-1]:
        c = c[k]
    return c, path[-1]


class Session:
    """Target of the commands of a journal: the case being rebuilt and the file / job operations.

    Without window (script, command line), the case is kept here, the jobs are run with the solver (waiting for
    their end) and the results loaded with Results. With the window of the interface (File > Replay journal…),
    the case is shown, meshed and run in the interface.
    """

    def __init__(self, window=None, case: dict | None = None, project_path=None):
        """Session on the interface window (or headless), starting from case (default: empty case)."""
        from .case import empty_case
        self.window = window
        self.project_path = Path(project_path) if project_path else None
        if window is not None:
            self.project_path = window.project_path
            try:
                case = window.collect_case()
            except Exception:  # noqa: BLE001
                case = copy.deepcopy(window.case)
        self.case = copy.deepcopy(case) if case is not None else empty_case()
        self.results = None
        self._depth = 0
        self._case_dirty = False     # (interface) case to show in the widgets
        self._mesh_dirty = False     # (interface) mesh to rebuild

    @staticmethod
    def current() -> "Session":
        """Session of the replay in progress, otherwise a new session without interface (script run directly)."""
        global _ACTIVE
        if _ACTIVE is None:
            _ACTIVE = Session()
        return _ACTIVE

    # --- changes of the case ---------------------------------------------------------------------------------
    def _changed(self):
        """The case was modified."""
        self._case_dirty = self._mesh_dirty = True

    def set(self, path, value):
        """case[path] = value (path: list of keys and indices; [] = whole case)."""
        if not path:
            self.case = copy.deepcopy(value)
        else:
            c, k = _resolve(self.case, path)
            if isinstance(c, list) and k == len(c):
                c.append(copy.deepcopy(value))
            else:
                c[k] = copy.deepcopy(value)
        self._changed()

    def delete(self, path):
        """del case[path]."""
        c, k = _resolve(self.case, path)
        del c[k]
        self._changed()

    def append(self, path, value):
        """case[path].append(value)."""
        self._get(path).append(copy.deepcopy(value))
        self._changed()

    def insert(self, path, index, value):
        """case[path].insert(index, value)."""
        self._get(path).insert(index, copy.deepcopy(value))
        self._changed()

    def pop(self, path, index):
        """case[path].pop(index)."""
        self._get(path).pop(index)
        self._changed()

    def _get(self, path):
        """Value at path."""
        c = self.case
        for k in path:
            c = c[k]
        return c

    # --- interface synchronisation -----------------------------------------------------------------------------
    def _push(self):
        """(interface) case shown in the widgets."""
        if self.window is not None and self._case_dirty:
            self.window.apply_case(self.case)
            self._case_dirty = False

    def _mesh(self):
        """(interface) mesh rebuilt and shown."""
        self._push()
        if self.window is not None and self._mesh_dirty:
            self.window.regenerate_mesh(reset_camera=True)
            self._mesh_dirty = False

    def _pull(self):
        """(interface) case read back from the window (after a job: parts meshed...)."""
        if self.window is not None:
            try:
                self.case = copy.deepcopy(self.window.collect_case())
            except Exception:  # noqa: BLE001
                self.case = copy.deepcopy(self.window.case)

    def _wait(self):
        """(interface) waits for the end of the job, the interface staying responsive."""
        from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance()
        w = self.window
        while getattr(w, "_prep_busy", False) or w.process is not None:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

    def _base_dir(self) -> Path:
        """Directory of the case file (current directory if unsaved)."""
        return self.project_path.parent if self.project_path else Path.cwd()

    def _workdir(self) -> Path:
        """Job directory of the case (relative to the case file)."""
        p = Path(self.case.get("workdir") or "runs/gui_case")
        return p if p.is_absolute() else self._base_dir() / p

    # --- File menu ---------------------------------------------------------------------------------------------
    def new_case(self, model_type="3D"):
        """File > New case (model type: "3D", "2D" planar or "AXI" axisymmetric)."""
        from .case import empty_case
        self.case = empty_case()
        self.case["model_type"] = model_type
        self.project_path = None
        if self.window is not None:
            self.window.project_path = None
            self.window.setWindowTitle("Cobra — explicit fast dynamics")
        self._changed()

    def open_case(self, path):
        """File > Open case."""
        from .case import load_case
        self.case = load_case(path)
        self.project_path = Path(path).resolve()
        if self.window is not None:
            self.window.project_path = self.project_path
            self.window.setWindowTitle(f"Cobra — {self.project_path.name}")
        self._changed()

    def set_model_type(self, model_type):
        """Model > Model type of the open case."""
        self.case["model_type"] = model_type
        self._changed()

    def save_case(self, path=None):
        """File > Save case (as): path of the case file (default: the current one)."""
        from .case import save_case
        if path is not None:
            self.project_path = Path(path).resolve()
        if self.project_path is None:
            raise ValueError("save_case: no file name")
        if self.window is not None:
            self._push()
            self.window.project_path = self.project_path
            self.window.setWindowTitle(f"Cobra — {self.project_path.name}")
            self.window.save_case()
        else:
            self.project_path.parent.mkdir(parents=True, exist_ok=True)
            save_case(self.case, self.project_path, embed=bool(self.case.get("self_contained")))
            print(f"[journal] case saved: {self.project_path}")

    def load_results(self, workdir):
        """File > Load results."""
        if self.window is not None:
            self._mesh()
            self.window.load_results(str(workdir))
            self.results = self.window.results
        else:
            from .results import Results
            self.results = Results(workdir)

    def export_vtk(self):
        """File > Export to ParaView (results loaded)."""
        res = self.window.results if self.window is not None else self.results
        if res is None:
            print("[journal] export_vtk: no results loaded, skipped")
            return None
        pvd = res.to_vtk()
        if self.window is not None:
            self.window.statusBar().showMessage(f"ParaView export: {pvd}", 5000)
        else:
            print(f"[journal] ParaView export: {pvd}")
        return pvd

    def screenshot(self, path):
        """File > Screenshot (interface only)."""
        if self.window is None:
            print(f"[journal] screenshot {path}: no view without the interface, skipped")
            return
        self._mesh()
        self.window.plotter.screenshot(str(path))

    # --- Job tab -----------------------------------------------------------------------------------------------
    def run_job(self):
        """Job > Run: case checked, model built, solver run (waits for the end of the job)."""
        if self.window is not None:
            self._mesh()
            self.window.run_simulation()
            self._wait()
            self._pull()
            self._case_dirty = self._mesh_dirty = False
            self.results = self.window.results
            return self.results
        from .console import run_case
        from .results import Results
        code, wd = run_case(self.case, self._base_dir(), log=lambda m: print(f"[journal] {m.strip()}"))
        if code != 0:
            raise RuntimeError(f"run_job: the solver stopped with code {code}, see {wd / 'solver.log'}")
        self.results = Results(wd)
        return self.results

    def continue_job(self, workdir, t_end, restart_dt=0.0):
        """Job > Continue simulation: job of workdir continued from its restart file up to t_end."""
        if self.window is not None:
            self.window._continue_job(Path(workdir), float(t_end), float(restart_dt))
            self._wait()
            self.results = self.window.results
            return self.results
        from .console import continue_case
        from .results import Results
        code = continue_case(workdir, float(t_end), float(restart_dt), log=lambda m: print(f"[journal] {m.strip()}"))
        if code != 0:
            raise RuntimeError(f"continue_job: the solver stopped with code {code}")
        self.results = Results(workdir)
        return self.results

    # --- journals ----------------------------------------------------------------------------------------------
    def replay(self, path):
        """Execute the commands of a journal (.rpy) on this session; the interface is refreshed at the end."""
        global _ACTIVE
        path = Path(path).resolve()
        code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        prev, _ACTIVE = _ACTIVE, self
        self._depth += 1
        try:
            exec(code, {"__name__": "__cobra_journal__", "__file__": str(path)})
        finally:
            self._depth -= 1
            _ACTIVE = prev
        if self._depth == 0:
            self._mesh()
        return self


def replay(path, window=None) -> Session:
    """Replay a journal: in the interface window if given, otherwise without interface. Returns the session (case,
    project path, last results)."""
    return Session(window=window).replay(path)


def main(argv=None) -> int:
    """Command line: python -m cobra.journal file.rpy [...]: journals replayed one after the other without interface."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    s = Session()
    for p in argv:
        s.replay(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

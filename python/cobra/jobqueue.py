"""Job queue: jobs prepared in their own folders (input.bin, mesh, case, executable) and run one after the other
by the interface, the next one starting automatically when the previous one ends (completed, stopped or failed).

Pure Python (no Qt): list of entries, persistence in a JSON file, folder naming and status bookkeeping; the
interface (gui/app.py) starts the solver processes.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PENDING, RUNNING, DONE, STOPPED, FAILED = "pending", "running", "completed", "stopped", "failed"
STATUSES = (PENDING, RUNNING, DONE, STOPPED, FAILED)


@dataclass
class QueueEntry:
    """One queued job: its folder (prepared input files) and its status."""
    folder: str
    name: str = ""
    t_end: float = 0.0
    status: str = PENDING
    added: float = field(default_factory=time.time)
    started: float = 0.0
    ended: float = 0.0
    message: str = ""                       # exit reason of a failed job

    def __post_init__(self):
        """Default name: last component of the folder."""
        if not self.name:
            self.name = Path(self.folder).name

    def duration(self) -> float:
        """Wall-clock duration of the run (s; running: elapsed so far)."""
        if self.started <= 0:
            return 0.0
        return (self.ended if self.ended > 0 else time.time()) - self.started

    def ready(self) -> bool:
        """Are the prepared input files present (input.bin, exe.txt)?"""
        p = Path(self.folder)
        return (p / "input.bin").is_file() and (p / "exe.txt").is_file()


def fmt_duration(s: float) -> str:
    """Duration as h:mm:ss (empty for 0)."""
    if s <= 0:
        return ""
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class JobQueue:
    """Ordered list of queued jobs, saved in a JSON file after each change (path None: not saved)."""

    def __init__(self, path=None):
        """Empty queue, loaded from path when the file exists (jobs left 'running' by a closed interface: failed)."""
        self.path = Path(path) if path else None
        self.entries: list[QueueEntry] = []
        if self.path is not None and self.path.is_file():
            self.load()

    # ---------------------------------------------------------------- persistence
    def load(self):
        """Read the queue file (unknown keys ignored, unreadable file: empty queue)."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.entries = []
            return
        keys = set(QueueEntry.__dataclass_fields__)
        self.entries = []
        for d in data.get("jobs", []):
            if not isinstance(d, dict) or "folder" not in d:
                continue
            e = QueueEntry(**{k: v for k, v in d.items() if k in keys})
            if e.status == RUNNING:                       # the interface was closed while it ran
                e.status, e.message = FAILED, "interrupted (interface closed)"
            if e.status not in STATUSES:
                e.status = PENDING
            self.entries.append(e)

    def save(self):
        """Write the queue file (errors ignored: the queue still works in memory)."""
        if self.path is None:
            return
        try:
            self.path.write_text(json.dumps({"version": 1, "jobs": [asdict(e) for e in self.entries]}, indent=1),
                                 encoding="utf-8")
        except OSError:
            pass

    # ---------------------------------------------------------------- editing
    def folders(self) -> set:
        """Resolved folders of the entries."""
        return {str(Path(e.folder).resolve()) for e in self.entries}

    def add(self, folder, name="", t_end=0.0) -> QueueEntry:
        """Append a prepared job (a folder already in the queue is refused)."""
        f = str(Path(folder).resolve())
        if f in self.folders():
            raise ValueError(f"folder already in the queue: {f}")
        e = QueueEntry(folder=f, name=name, t_end=float(t_end))
        self.entries.append(e)
        self.save()
        return e

    def remove(self, i):
        """Remove entry i (a running job cannot be removed)."""
        if self.entries[i].status == RUNNING:
            raise ValueError("the running job cannot be removed from the queue (stop it first)")
        del self.entries[i]
        self.save()

    def move(self, i, d) -> int:
        """Move entry i by d places (clamped); returns its new index."""
        j = min(max(i + d, 0), len(self.entries) - 1)
        if j != i:
            self.entries.insert(j, self.entries.pop(i))
            self.save()
        return j

    def reset(self, i):
        """Set a finished entry back to pending (to run it again)."""
        e = self.entries[i]
        if e.status != RUNNING:
            e.status, e.started, e.ended, e.message = PENDING, 0.0, 0.0, ""
            self.save()

    def clear_finished(self):
        """Remove the completed / stopped / failed entries."""
        self.entries = [e for e in self.entries if e.status in (PENDING, RUNNING)]
        self.save()

    # ---------------------------------------------------------------- running
    def next_pending(self):
        """First pending entry (queue order), or None."""
        return next((e for e in self.entries if e.status == PENDING), None)

    def running(self):
        """Running entry, or None."""
        return next((e for e in self.entries if e.status == RUNNING), None)

    def n_pending(self) -> int:
        """Number of pending entries."""
        return sum(e.status == PENDING for e in self.entries)

    def mark_started(self, e):
        """Entry e started now."""
        e.status, e.started, e.ended, e.message = RUNNING, time.time(), 0.0, ""
        self.save()

    def mark_finished(self, e, ok, stopped=False, message=""):
        """Entry e ended: completed (ok), stopped (ok with a stop request) or failed (with the exit reason)."""
        e.status = (STOPPED if stopped else DONE) if ok else FAILED
        e.ended = time.time()
        e.message = message
        self.save()


def unique_folder(path, taken=()) -> Path:
    """path, or path_2, path_3... : first name neither in taken (resolved folders) nor an existing folder with an
    input file (a previous job is never overwritten by a queued one)."""
    path = Path(path)
    taken = {str(Path(t).resolve()) for t in taken}

    def free(p):
        """Is p usable (not queued, no previous job in it)?"""
        return str(p.resolve()) not in taken and not (p / "input.bin").exists()
    if free(path):
        return path
    k = 2
    while not free(path.with_name(f"{path.name}_{k}")):
        k += 1
    return path.with_name(f"{path.name}_{k}")

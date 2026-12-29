"""Restart of a job ("Continue simulation"): choice of the restart file of the job folder, truncation of the
outputs at the restart time, then new run of the solver on the same input.bin with a later end time
(environment variables COBRA_RESTART_FROM, COBRA_T_END).

The solver writes restart_1.bin / restart_2.bin (alternately) at the end of the run, when a stop is
requested (STOP file in the folder) and, on request, periodically (COBRA_RESTART_DT); see
src/cobra_restart.f90.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

RESTART_FILES = ("restart_1.bin", "restart_2.bin")
_MAGIC, _END = b"COBRARST", b"COBRAEND"


def restart_info(path) -> dict | None:
    """{path, time, nnode, nelem, nblock, size, version} of a complete restart file, None otherwise
    (missing, unreadable, or without the end marker of a completely written file).
    """
    p = Path(path)
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            if f.read(8) != _MAGIC:
                return None
            ver, nn, ne, nb = (int(x) for x in np.fromfile(f, np.int32, 4))
            t = float(np.fromfile(f, np.float64, 1)[0])
            f.seek(size - 8)
            if f.read(8) != _END:
                return None
    except (OSError, IndexError, ValueError):
        return None
    return {"path": p, "time": t, "nnode": nn, "nelem": ne, "nblock": nb, "size": size, "version": ver}


def find_restart(workdir) -> dict | None:
    """Most recent complete restart file (largest time) of the folder, None if there is none."""
    best = None
    for name in RESTART_FILES:
        info = restart_info(Path(workdir) / name)
        if info and (best is None or info["time"] > best["time"]):
            best = info
    return best


def _keep_time(t, t_r):
    """True if the output time t is not after the restart time t_r (relative tolerance 1e-9)."""
    return t <= t_r * (1.0 + 1e-9) + 1e-30


def truncate_outputs(workdir, t_r: float) -> dict:
    """Cut results.bin, cohesive.bin, remesh.bin, sethist.bin and history.csv after the time t_r (frames and
    lines written after the restart point by a run stopped later, end markers); returns the numbers of
    records kept.
    """
    from .results import Results, _channels
    wd = Path(workdir)
    out = {}
    res = Results(wd)
    keep = int(np.sum([_keep_time(t, t_r) for t in res.times]))
    with open(wd / "results.bin", "r+b") as f:
        f.truncate(res._hdr + keep * res._fsize)
    out["frames"] = keep
    if res.cohesive_nodes is not None and (wd / "cohesive.bin").exists():
        with open(wd / "cohesive.bin", "r+b") as f:
            f.truncate(res._czhdr + keep * res._czsize)
    from .results import remesh_end_offset
    end = remesh_end_offset(wd, t_r)                   # local remeshing: later events removed
    if end is not None:
        with open(wd / "remesh.bin", "r+b") as f:
            f.truncate(end)
    pb = wd / "sethist.bin"
    if pb.exists():
        out["set_records"] = _truncate_sethist(pb, t_r, _channels)
    ph = wd / "history.csv"
    if ph.exists():
        lines = ph.read_text(encoding="utf-8", errors="replace").splitlines()
        kept = lines[:1]
        for ln in lines[1:]:
            parts = ln.split(",")
            try:
                if _keep_time(float(parts[1]), t_r):
                    kept.append(ln)
            except (IndexError, ValueError):
                break
        ph.write_text("\n".join(kept) + "\n", encoding="utf-8")
        out["history_lines"] = len(kept) - 1
    return out


def _truncate_sethist(path, t_r, channels) -> int:
    """Truncate the set history file (sethist.bin) after the time t_r (records written after the restart point and
    end marker removed, so that the records of the restart run follow); returns the number of records kept."""
    size = path.stat().st_size
    n = 0
    with open(path, "r+b") as f:
        magic = f.read(8)
        if magic not in (b"COBRASH1", b"COBRASH2", b"COBRASH3"):
            return 0
        nhs, mask, nsdv = (int(x) for x in np.fromfile(f, np.int32, 3))
        recs = []                                      # record size of each set (bytes)
        for _ in range(nhs):
            f.read(8)
            nn, ne = (int(x) for x in np.fromfile(f, np.int32, 2))
            mk = int(np.fromfile(f, np.int32, 1)[0]) if magic == b"COBRASH3" else mask   # fields of the set
            f.seek(4 * (nn + ne), 1)
            nod, ele, written = channels(mk, magic != b"COBRASH1")
            sdv = nsdv if (nsdv and "SDV" in written) else 0
            recs.append(12 + 4 * ((3 + len(nod)) * nn + (len(ele) + sdv) * ne))
        end = f.tell()
        while end + 12 <= size:
            f.seek(end)
            tag = int(np.fromfile(f, np.int32, 1)[0])
            if tag <= 0 or tag > nhs:
                break
            t = float(np.fromfile(f, np.float64, 1)[0])
            rec = recs[tag - 1]
            if end + rec > size or not _keep_time(t, t_r):
                break
            end += rec
            n += 1
        f.truncate(end)
    return n


def continue_env(info: dict, t_end: float, restart_dt: float = 0.0) -> dict:
    """Environment variables of the restart run (restart file, new end time, optional restart period)."""
    env = {"COBRA_RESTART_FROM": str(Path(info["path"]).resolve()), "COBRA_T_END": repr(float(t_end))}
    if restart_dt > 0:
        env["COBRA_RESTART_DT"] = repr(float(restart_dt))
    return env


def check_continue(workdir, t_end: float) -> dict:
    """Check that a job can be continued; returns the information of the restart file.

    Raises ValueError when the folder is not a job folder, has no complete restart file, or when t_end is
    not after the restart time.
    """
    wd = Path(workdir)
    if not (wd / "input.bin").exists() or not (wd / "results.bin").exists() or not (wd / "mesh.npz").exists():
        raise ValueError(f"{wd}: not a Cobra job folder (input.bin, results.bin, mesh.npz expected)")
    info = find_restart(wd)
    if info is None:
        raise ValueError(f"{wd}: no complete restart file (restart_1.bin / restart_2.bin). The job must have "
                         "ended normally, been stopped with the Stop button, or written periodic restart files")
    if not t_end > info["time"]:
        raise ValueError(f"the new end time ({t_end:g} s) must be after the restart time ({info['time']:g} s)")
    return info


def continue_run(workdir, t_end: float, exe, threads: int | None = None, restart_dt: float = 0.0,
                 quiet: bool = False):
    """Continue the job of the folder up to t_end (command line / scripts); returns its Results.

    The outputs are truncated at the restart time, then the solver exe is run again with the restart
    environment; its output is appended to solver.log (and echoed unless quiet).
    """
    from .results import Results
    wd = Path(workdir).resolve()
    info = check_continue(wd, t_end)
    truncate_outputs(wd, info["time"])
    env = dict(os.environ)
    env.setdefault("OMP_STACKSIZE", "64M")
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    env.update(continue_env(info, t_end, restart_dt))
    cmd = [str(Path(exe).resolve()), str(wd / "input.bin"), str(wd)]
    with open(wd / "solver.log", "a", encoding="utf-8") as log:
        log.write(f"\n===== continue from t = {info['time']:g} s to {t_end:g} s =====\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(wd), env=env,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            log.write(line)
            if not quiet:
                sys.stdout.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"the solver failed (code {proc.returncode}), see {wd / 'solver.log'}")
    return Results(wd)


def saved_executable(workdir) -> Path | None:
    """Executable used for the job of the folder (exe.txt, written at launch), if it still exists."""
    p = Path(workdir) / "exe.txt"
    try:
        exe = Path(p.read_text(encoding="utf-8").strip())
    except OSError:
        return None
    return exe if exe.exists() else None

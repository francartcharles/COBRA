"""Console mode: run (or continue) a job from a case file (.cobra.json) without the graphical interface.

    python cobra_job.py case.cobra.json [options]          (root of the repository; cobra_job.bat on Windows)
    python -m cobra.console case.cobra.json [options]

The case is meshed, checked and turned into a solver model exactly as with the Run button of the Job tab
(input.bin, mesh.npz, case.cobra.json, sets.npz written in the job folder, VUMATs compiled when needed), then the
solver is run in the console (its output is echoed and written to solver.log). The job settings are those of the
case file, overridden by the options:

    -o, --workdir DIR        job folder (default: "workdir" of the case, relative to the case file)
    -t, --threads N          OpenMP threads (0: all the cores)
    --t-end T                end time (s)
    --frames N               number of field outputs (output mode "count")
    --output-dt DT           field output every DT s (output mode "interval")
    --dt-scale F             safety factor on the critical time step
    --restart / --no-restart write restart files (end of the job, and on a clean stop)
    --restart-dt DT          restart file every DT s of simulated time (0: only at the end)
    --set KEY=VALUE          any other job setting of the case ("control" dict: bv1, bv2, hourglass_type,
                             hourglass, hourglass_stiffness, outputs...), VALUE read as JSON (repeatable)
    --disable PART           part disabled for this job (repeatable)
    --continue               continue the job of the job folder from its restart file up to --t-end
                             (model not rebuilt; --restart-dt and --threads apply)
    --check                  mesh, model and checks only (no job)
    --strict                 stop if the case check gives warnings (default: printed, job run anyway)
    --no-overlap-check       skip the search for initial overlaps between parts (large models)
    --exe PATH               solver executable (default: build/, COBRA_EXE, or the one linked with the VUMATs)
    --vtk                    ParaView export (.pvd / .vtu) at the end of the job
    -q, --quiet              solver output only in solver.log
    --save-case FILE         also save the case with the options applied

Ctrl+C: first time a clean stop (STOP file: last frame and restart file written, like the Stop button), second
time the solver is killed. Exit code: 0 if the job ended normally, otherwise non-zero.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _job_dir(case: dict, base_dir: Path, workdir=None) -> Path:
    """Job folder: option, else "workdir" of the case (relative to the directory of the case file)."""
    p = Path(workdir if workdir else (case.get("workdir") or "runs/gui_case"))
    return (p if p.is_absolute() else base_dir / p).resolve()


def _solver_env(case: dict, materials: dict, threads=None, extra=None) -> dict:
    """Environment of the solver process (same as the interface)."""
    from .model import vumat_debug
    env = dict(os.environ)
    env.setdefault("OMP_STACKSIZE", "64M")         # stack of the OpenMP threads (VUMAT, large models)
    nth = int(case["control"].get("threads", 0) if threads is None else threads)
    if nth > 0:
        env["OMP_NUM_THREADS"] = str(nth)
    if vumat_debug(materials):
        env["COBRA_VUMAT_FPE"] = "1"
    tr = [s["vumat"] for s in materials.values()
          if s.get("family") == "user" and int(s.get("vumat", {}).get("trace_elem", 0) or 0) > 0]
    if tr and "COBRA_VUMAT_TRACE" not in os.environ:
        env["COBRA_VUMAT_TRACE"] = f"{int(tr[0]['trace_elem'])},{int(tr[0].get('trace_calls', 6) or 6)}"
    for k in ("COBRA_RESTART_FROM", "COBRA_T_END", "COBRA_RESTART", "COBRA_RESTART_DT"):
        env.pop(k, None)
    cc = case["control"]
    env["COBRA_RESTART"] = "1" if cc.get("restart", True) else "0"
    if cc.get("restart", True) and float(cc.get("restart_dt", 0.0) or 0.0) > 0:
        env["COBRA_RESTART_DT"] = repr(float(cc["restart_dt"]))
    env.update(extra or {})
    return env


def _run_solver(exe, wd: Path, env: dict, quiet: bool = False, append: bool = False, header: str = "") -> int:
    """Run the solver in its own process group (Ctrl+C handled here: clean stop, then kill); output echoed and
    written to solver.log. Returns the exit code."""
    cmd = [str(Path(exe).resolve()), str(wd / "input.bin"), str(wd)]
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP     # Ctrl+C not sent to the solver
    else:
        kw["start_new_session"] = True
    print(f"> {cmd[0]} {cmd[1]} {cmd[2]}", flush=True)
    stop = False
    with open(wd / "solver.log", "a" if append else "w", encoding="utf-8") as log:
        if header:
            log.write(header + "\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(wd), env=env,
                                text=True, encoding="utf-8", errors="replace", **kw)
        while True:
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if not quiet:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                break
            except KeyboardInterrupt:
                if not stop:
                    stop = True
                    try:
                        (wd / "STOP").write_text("stop requested from the console\n", encoding="utf-8")
                    except OSError:
                        pass
                    print("\n>>> Stop requested: the solver stops at its next check, writes the last frame and a "
                          "restart file. Ctrl+C again to kill it now.", flush=True)
                else:
                    proc.kill()
                    print("\n>>> Solver killed.", flush=True)
        proc.wait()
    return proc.returncode


def prepare_job(case: dict, base_dir, workdir=None, exe=None, overlaps: bool = True, strict: bool = False,
                log=print):
    """Mesh, checks, model and input files of a job (as the Run button of the interface).

    Returns (active case, model, job folder, executable, warnings). strict: ValueError if the case check gives
    warnings.
    """
    from .case import build_mesh, active_case, build_model, check_case, evaluate_sets, save_case, make_control
    from .model import clean_results
    from .sets import save_sets
    base_dir = Path(base_dir)
    t = time.time()
    mesh = build_mesh(case, base_dir)
    log(f"  mesh: {mesh.nnode} nodes, {mesh.nelem} elements ({time.time() - t:.1f} s)")
    acase, amesh, notes = active_case(case, mesh)
    if amesh is None or amesh.nnode == 0:
        raise ValueError("all parts are disabled: nothing to compute")
    for n in notes:
        log(f"  note: {n}")
    t = time.time()
    warnings = check_case(acase, amesh, overlaps=overlaps)
    log(f"  case check ({time.time() - t:.1f} s): " + ("no warning" if not warnings else f"{len(warnings)} warning(s)"))
    for w in warnings:
        log(f"    • {w}")
    if warnings and strict:
        raise ValueError("case check: warnings (--strict)")
    wd = _job_dir(case, base_dir, workdir)
    wd.mkdir(parents=True, exist_ok=True)
    clean_results(wd)
    t = time.time()
    model = build_model(acase, amesh)
    for msg in getattr(model, "messages", []) or []:
        log(f"  {msg}")
    ctrl = make_control(acase["control"])
    model.write(wd / "input.bin", ctrl)
    model.save_mesh(wd / "mesh.npz")
    save_case(acase, wd / "case.cobra.json")
    save_sets(wd / "sets.npz", evaluate_sets(acase, amesh))
    log(f"  model and input files: {time.time() - t:.1f} s")
    if any(s.get("family") == "user" for s in acase["materials"].values()) and not exe:
        t = time.time()
        build_log = []
        exe = model.executable(log=build_log)
        (wd / "vumat_build.log").write_text("\n".join(build_log), encoding="utf-8")
        log(f"  VUMAT executable: {exe} ({time.time() - t:.1f} s)")
    else:
        exe = model.executable(exe)
    (wd / "exe.txt").write_text(str(Path(exe).resolve()), encoding="utf-8")
    return acase, model, wd, exe, warnings


def run_case(case: dict, base_dir, workdir=None, threads=None, exe=None, quiet: bool = False,
             overlaps: bool = True, strict: bool = False, log=print):
    """Run the job of a case without the interface; returns (exit code, job folder)."""
    acase, model, wd, exe, _ = prepare_job(case, base_dir, workdir, exe, overlaps, strict, log)
    env = _solver_env(acase, acase["materials"], threads)
    log(f"  job folder: {wd}")
    return _run_solver(exe, wd, env, quiet), wd


def continue_case(workdir, t_end: float, restart_dt: float = 0.0, threads=None, exe=None, quiet: bool = False,
                  log=print):
    """Continue the job of a folder from its restart file up to t_end (as Continue simulation); returns the exit
    code."""
    from . import restart as rst
    from .case import load_case, save_case
    wd = Path(workdir).resolve()
    info = rst.check_continue(wd, t_end)
    case = load_case(wd / "case.cobra.json")
    exe = exe or rst.saved_executable(wd)
    if exe is None:
        from .case import build_mesh, build_model
        exe = build_model(case, build_mesh(case, wd)).executable()
    kept = rst.truncate_outputs(wd, info["time"])
    case.setdefault("control", {})["t_end"] = t_end
    case["control"]["restart"] = True
    case["control"]["restart_dt"] = max(float(restart_dt), 0.0)
    save_case(case, wd / "case.cobra.json")
    log(f"  continue from t = {info['time']:g} s (restart file {Path(info['path']).name}, "
        f"{kept.get('frames', 0)} frames kept) to {t_end:g} s")
    env = _solver_env(case, case.get("materials", {}), threads, rst.continue_env(info, t_end, restart_dt))
    return _run_solver(exe, wd, env, quiet, append=True,
                       header=f"\n===== continue from t = {info['time']:g} s to {t_end:g} s =====")


def _value(txt: str):
    """Value of --set: JSON (numbers, true / false, null, lists), [a,b] list of words, otherwise the raw text."""
    try:
        return json.loads(txt)
    except ValueError:
        pass
    if txt.startswith("[") and txt.endswith("]"):        # [MISES,PEEQ]: list of words (quotes removed by the shell)
        return [w.strip().strip("'\"") for w in txt[1:-1].split(",") if w.strip()]
    return txt


def apply_options(case: dict, a) -> dict:
    """Job settings of the command line applied to the case (copy)."""
    import copy
    from .case import CONTROL_DEFAULTS
    case = copy.deepcopy(case)
    cc = case.setdefault("control", dict(CONTROL_DEFAULTS))
    if a.threads is not None:
        if a.threads < 0:
            raise ValueError("--threads: 0 (all the cores) or a positive number expected")
        cc["threads"] = a.threads
    if a.t_end is not None:
        if a.t_end <= 0:
            raise ValueError("--t-end must be > 0")
        cc["t_end"] = a.t_end
    if a.frames is not None:
        if a.frames < 1:
            raise ValueError("--frames must be >= 1")
        cc["n_frames"] = a.frames
        cc["output_mode"] = "count"
    if a.output_dt is not None:
        if a.output_dt <= 0:
            raise ValueError("--output-dt must be > 0")
        cc["output_dt"] = a.output_dt
        cc["output_mode"] = "interval"
    if a.dt_scale is not None:
        if not 0 < a.dt_scale <= 1:
            raise ValueError("--dt-scale expected in ]0, 1]")
        cc["dt_scale"] = a.dt_scale
    if a.restart is not None:
        cc["restart"] = a.restart
    if a.restart_dt is not None:
        if a.restart_dt < 0:
            raise ValueError("--restart-dt must be >= 0")
        cc["restart_dt"] = a.restart_dt
    for kv in a.set or []:
        if "=" not in kv:
            raise ValueError(f"--set {kv}: KEY=VALUE expected")
        k, v = kv.split("=", 1)
        cc[k.strip()] = _value(v.strip())
    if cc.get("output_mode") == "interval" and not 0 < float(cc.get("output_dt", 0)) <= float(cc["t_end"]):
        raise ValueError("output interval expected in ]0, end time]")
    names = {p["name"] for p in case["parts"]}
    for nm in a.disable or []:
        if nm not in names:
            raise ValueError(f"--disable {nm}: unknown part (parts: {', '.join(sorted(names))})")
        next(p for p in case["parts"] if p["name"] == nm)["enabled"] = False
    if a.workdir:
        case["workdir"] = str(Path(a.workdir).resolve())
    return case


EPILOG = """examples:
  python cobra_job.py impact.cobra.json -t 16
      run the job of the case with 16 threads (other settings: those saved in the case)
  python cobra_job.py impact.cobra.json -t 16 --t-end 2e-4 --output-dt 2e-6 --restart-dt 5e-5 -o runs/long
      end time 200 us, a frame every 2 us, a restart file every 50 us, job folder runs/long
  python cobra_job.py impact.cobra.json --continue --t-end 4e-4 -o runs/long
      continue the job of runs/long from its last restart file up to 400 us
  python cobra_job.py impact.cobra.json --set hourglass_type=enhanced --set bv1=0.1 --disable Target
      other job settings, part 'Target' left out of this job
  python cobra_job.py impact.cobra.json --check
      mesh, case check and input files only (no job)

The solver output is shown in the console and written to solver.log of the job folder (-q: solver.log only).
Ctrl+C: clean stop (last frame and restart file written, like the Stop button of the interface);
Ctrl+C twice: the solver is killed. Exit code 0 when the job ended normally.
The job folder can then be opened in the interface: File > Load results.
"""


def parser() -> argparse.ArgumentParser:
    """Command line options (grouped, with their defaults)."""
    p = argparse.ArgumentParser(
        prog="cobra_job",
        description="Run a Cobra job from a case file (.cobra.json) without the graphical interface: mesh, case "
                    "check, model and input files as with the Run button of the Job tab, then the solver in the "
                    "console. The job settings are those saved in the case, replaced by the options given here.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", help="case file (.cobra.json) saved by the interface")
    g = p.add_argument_group("job folder and parallelism")
    g.add_argument("-o", "--workdir", metavar="DIR",
                   help="job folder (default: 'workdir' of the case, relative to the folder of the case file)")
    g.add_argument("-t", "--threads", type=int, metavar="N",
                   help="number of OpenMP threads; 0 = all the cores (default: setting of the case)")
    g = p.add_argument_group("time and outputs")
    g.add_argument("--t-end", type=float, metavar="T", help="end time of the job, in s (e.g. 1e-4)")
    g.add_argument("--frames", type=int, metavar="N",
                   help="number of field outputs (frames) over the job, evenly spaced")
    g.add_argument("--output-dt", type=float, metavar="DT",
                   help="field output every DT s instead of a number of frames")
    g.add_argument("--dt-scale", type=float, metavar="F",
                   help="safety factor on the critical time step, in ]0, 1] (default of the case: 0.9)")
    g = p.add_argument_group("restart files")
    x = g.add_mutually_exclusive_group()
    x.add_argument("--restart", dest="restart", action="store_true", default=None,
                   help="write restart files (at the end of the job and on a clean stop)")
    x.add_argument("--no-restart", dest="restart", action="store_false", help="no restart file")
    g.add_argument("--restart-dt", type=float, metavar="DT",
                   help="also a restart file every DT s of simulated time (0 = only at the end)")
    g.add_argument("--continue", dest="cont", action="store_true",
                   help="continue the job of the job folder from its last restart file up to --t-end "
                        "(the model is not rebuilt: changes of the case are ignored)")
    g = p.add_argument_group("other job settings")
    g.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="any other setting of the 'control' section of the case (repeatable), e.g. "
                        "bv1=0.06 / bv2=1.2 (linear / quadratic bulk viscosity), hourglass_type=viscous | "
                        "stiffness | combined | enhanced | none (default of the C3D8R parts), hourglass=0.1 "
                        "(viscous coefficient), hourglass_stiffness=0.05, outputs=[MISES,PEEQ,STATUS] "
                        "(output fields; U always written)")
    g.add_argument("--disable", action="append", metavar="PART",
                   help="leave the part PART out of this job (repeatable)")
    g = p.add_argument_group("checks")
    g.add_argument("--check", action="store_true",
                   help="mesh, case check, model and input files only: the solver is not run")
    g.add_argument("--strict", action="store_true",
                   help="stop when the case check gives warnings (default: warnings printed, job run anyway)")
    g.add_argument("--no-overlap-check", action="store_true",
                   help="skip the search for initial overlaps between parts (faster for large models)")
    g = p.add_argument_group("miscellaneous")
    g.add_argument("--exe", metavar="PATH",
                   help="solver executable (default: build/, COBRA_EXE, or the one compiled with the VUMATs)")
    g.add_argument("--vtk", action="store_true", help="ParaView export (.pvd / .vtu) at the end of the job")
    g.add_argument("-q", "--quiet", action="store_true",
                   help="solver output only in solver.log (not shown in the console)")
    g.add_argument("--save-case", metavar="FILE", help="also save the case with the options applied to FILE")
    g.add_argument("--embed", action="store_true",
                   help="with --save-case: self-contained case, the external files (meshes, CAD, surfaces) "
                        "stored in it")
    g.add_argument("--embed-user-code", action="store_true",
                   help="with --embed: also store the user subroutines (VUMAT / vudegrade sources; default: not "
                        "stored, their paths are kept)")
    g = p.add_argument_group("missing files (meshes .inp / .npz, CAD, VUMAT sources moved since the case was saved)")
    g.add_argument("--search", action="append", metavar="DIR",
                   help="look for the missing files by name in DIR and its sub-folders (repeatable)")
    g.add_argument("--no-prompt", action="store_true",
                   help="do not ask for the new location of the missing files (scripts, batch jobs): error instead")
    return p


def fix_missing(case: dict, base_dir: Path, folders=(), prompt: bool = True) -> int:
    """Missing files of the case: searched in folders, then (interactive console) asked one by one: a file, or a
    folder searched by name (the other missing files of the same folder are relocated too). Returns the number of
    paths updated; ValueError if files are still missing."""
    from .case import missing_files, relocate_file, search_missing, resolve_file
    nfix = 0
    if missing_files(case, base_dir) and folders:
        found = search_missing(case, folders, base_dir, recursive=True)
        for old, new in found.items():
            print(f"  file relocated: {old} -> {new}")
        nfix += len(found)
    if prompt and sys.stdin is not None and sys.stdin.isatty():
        while True:
            miss = missing_files(case, base_dir)
            if not miss:
                break
            old, users = next(iter(miss.items()))
            name = Path(old.replace("\\", "/")).name
            print(f"Missing file: {resolve_file(old, base_dir)} (used by {', '.join(users)})")
            ans = input(f"  new location of {name} (file or folder; Enter = stop): ").strip().strip('"')
            if not ans:
                break
            q = Path(ans).expanduser()
            if q.is_dir():
                found = search_missing(case, [q], base_dir, recursive=True)
                nfix += len(found)
                if old not in found:
                    print(f"  {name} not found in {q}")
            elif q.is_file():
                nfix += relocate_file(case, old, str(q.resolve()))
                nfix += len(search_missing(case, [q.parent], base_dir, recursive=False))
            else:
                print(f"  {q}: no such file or folder")
    miss = missing_files(case, base_dir)
    if miss:
        raise ValueError("missing file(s):\n" + "\n".join(f"    {resolve_file(k, base_dir)} (used by {', '.join(v)})"
                                                            for k, v in miss.items())
                         + "\n  give their folder with --search DIR, or fix the paths in the case")
    return nfix


def main(argv=None) -> int:
    """Console entry point; returns the exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:                            # no argument: full description of the parameters
        parser().print_help()
        return 1
    a = parser().parse_args(argv)
    from .case import load_case, save_case
    path = Path(a.case).resolve()
    t0 = time.time()
    try:
        case = apply_options(load_case(path), a)
        if not a.cont:                         # meshes / VUMAT sources moved since the case was saved
            nfix = fix_missing(case, path.parent, a.search or (), prompt=not a.no_prompt)
            if nfix:
                print(f"  {nfix} file path(s) updated (--save-case FILE to keep them in a case file)")
        if a.save_case:
            sizes = save_case(case, a.save_case, embed=a.embed, base_dir=path.parent, user_code=a.embed_user_code)
            if a.embed:
                print(f"  self-contained case: {len(sizes)} file(s) stored ({sum(sizes.values()) / 2**20:.1f} MB "
                      "before compression)")
            print(f"case saved: {Path(a.save_case).resolve()}")
        print(f"Cobra (console) — {path.name}")
        cc = case["control"]
        print(f"  end time {cc['t_end']:g} s, "
              + (f"output every {cc['output_dt']:g} s" if cc.get("output_mode") == "interval"
                 else f"{int(cc['n_frames'])} frames")
              + f", threads {int(cc.get('threads', 0)) or 'all'}, restart files "
              + (("every %g s" % cc["restart_dt"] if float(cc.get("restart_dt", 0) or 0) > 0 else "at the end")
                 if cc.get("restart", True) else "off"), flush=True)
        if a.cont:
            if a.t_end is None:
                raise ValueError("--continue: give the new end time with --t-end")
            wd = _job_dir(case, path.parent, a.workdir)
            code = continue_case(wd, a.t_end, float(cc.get("restart_dt", 0) or 0), a.threads, a.exe, a.quiet)
        elif a.check:
            prepare_job(case, path.parent, a.workdir, a.exe, not a.no_overlap_check, a.strict)
            print(f"check done ({time.time() - t0:.1f} s): input files written, job not run")
            return 0
        else:
            code, wd = run_case(case, path.parent, a.workdir, a.threads, a.exe, a.quiet, not a.no_overlap_check,
                                a.strict)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    dt = time.time() - t0
    if code != 0:
        print(f"ERROR: the solver stopped with code {code} ({dt:.0f} s), see {wd / 'solver.log'}", file=sys.stderr)
        return code or 1
    stopped = (wd / "STOP").exists()
    print(f"job {'stopped on request (clean stop)' if stopped else 'finished'} ({dt:.0f} s): {wd}")
    if a.vtk:
        try:
            from .results import Results
            print(f"ParaView: {Results(wd).to_vtk()}")
        except Exception as exc:  # noqa: BLE001
            print(f"ParaView export failed: {exc}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

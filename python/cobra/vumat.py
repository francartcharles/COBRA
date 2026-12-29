"""User materials: VUMATs compiled together with the solver.

Cobra links the VUMAT into the solver: a dedicated executable is built (CMake, same compiler as build/) in
build_vumat/<name>_<hash>/ from the .for / .f / .f90 file. The build is incremental: the executable is only
recompiled when the VUMAT (or the solver) has changed.

Several VUMAT files per computation are possible (one per material, or one file shared by several materials
distinguished by cmname, the material name in upper case without accents): the sources are copied into the
build directory, their "subroutine vumat" renamed vumat_1, vumat_2... and a dispatcher (vumat_dispatch) is
generated; the subroutines, functions, modules and COMMON blocks defined under the same name in several
files are renamed in each of them so that they stay independent. An optional phase-field degradation
subroutine (vudegrade) is dispatched the same way (vudegrade_dispatch).

The module also scans the VUMAT source (indices of PROPS / state variables used, names of the variables
assigned from PROPS, dynamic indices) to help filling in the properties in the interface, runs a
single-element test, and turns a crash inside a VUMAT into a readable message.

Under Windows with Intel ifx, when the compiler is not in the PATH, the oneAPI environment is loaded
automatically (setvars.bat, variable ONEAPI_ROOT or standard location).
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cmname(name: str) -> str:
    """Name passed to the VUMAT: upper case, without accents, 80 characters (VUMAT convention)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return s.upper()[:80]


# --------------------------------------------------------------------------
# Analysis of the source file
# --------------------------------------------------------------------------
def _logical_lines(text: str, fixed: bool) -> list[str]:
    """Code lines without comments, continuations joined (column 6 in fixed form, & in free form)."""
    out = []
    for line in text.splitlines():
        if fixed:
            if line[:1].upper() in ("C", "*", "!") or not line.strip():
                continue
            body = _strip_comment(line)
            if len(line) > 5 and line[5] not in (" ", "0", "\t") and line[:5].strip() == "" and out:
                out[-1] += " " + body[6:]
                continue
            out.append(body)
        else:
            body = _strip_comment(line).rstrip()
            if out and out[-1].endswith("&"):
                out[-1] = out[-1][:-1] + " " + body.lstrip().lstrip("&")
            else:
                out.append(body)
    return [ln for ln in out if ln.strip()]


def _strip_comment(line: str) -> str:
    """Line without its trailing "!" comment (a "!" inside a character string is kept)."""
    q = None
    for k, c in enumerate(line):                     # "!" outside a character string
        if q:
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c == "!":
            return line[:k]
    return line


_NAME = r"[A-Za-z_]\w*"
_ASSIGN = re.compile(rf"^\s*(?:\d+\s+)?({_NAME})\s*(\(([^()]*)\))?\s*=\s*(.+?)\s*$")
_DO = re.compile(rf"^\s*(?:\d+\s+)?do\s*(?:\d+\s*,?\s*)?({_NAME})\s*=\s*(.+)$", re.I)
_DECL_RE = re.compile(r"^\s*(?:double\s+precision|real(?:\s*\*\s*\d+)?|integer(?:\s*\*\s*\d+)?|dimension)\b"
                   r"(?:\s*,[^:]*)?\s*(?:::)?\s*(.+)$", re.I)
_FUNCS = {"int": int, "nint": lambda x: int(round(x)), "dble": float, "real": float, "float": float, "sngl": float,
          "abs": abs, "max": max, "min": min, "max0": max, "min0": min, "idint": int, "ifix": int, "sqrt": None}


def _split_top(expr: str) -> list[str]:
    """Arguments separated by top-level commas."""
    out, depth, cur = [], 0, ""
    for c in expr:
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += c
    out.append(cur)
    return [x.strip() for x in out]


def _py_expr(expr: str) -> str:
    """Fortran numeric literal syntax converted to Python (D exponents, leading '.')."""
    e = re.sub(r"(\d)[dD]([+-]?\d)", r"\1e\2", expr)            # 1.0D0 -> 1.0e0
    e = re.sub(r"(\d\.?)[dD]\b", r"\1", e)
    e = re.sub(r"\.(\d)", r"0.\1", e) if re.match(r"^\.\d", e) else e
    return e


class _Eval:
    """Integer / real evaluation of simple Fortran expressions: numbers, + - * / **, props(k), variables
    assigned by "v = expr" (all the candidate assignments, maximum kept), int / nint / max...
    """

    def __init__(self, assigns: dict, props_vals):
        """Evaluator over the candidate assignments assigns {name: [expressions]} and the PROPS values entered."""
        self.assigns, self.pv, self.stack = assigns, list(props_vals or []), set()
        self.used = set()                              # indices of PROPS on which the result depends

    def value(self, expr: str, env=None):
        """Value of the expression (env: values of loop variables), or None when it cannot be evaluated."""
        import ast
        try:
            tree = ast.parse(_py_expr(expr.strip()).lower(), mode="eval")
        except SyntaxError:
            return None
        try:
            return self._ev(tree.body, env or {})
        except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
            return None

    def _ev(self, n, env):
        """Recursive evaluation of an AST node (ValueError / KeyError for unsupported constructs)."""
        import ast
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = self._ev(n.operand, env)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = self._ev(n.left, env), self._ev(n.right, env)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Pow): return a ** b
            if isinstance(n.op, ast.Div):
                return a // b if isinstance(a, int) and isinstance(b, int) else a / b
            raise ValueError
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            return self.var(n.id)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            args = [self._ev(a, env) for a in n.args]
            if n.func.id == "props":
                k = int(round(args[0]))
                self.used.add(k)
                v = self.pv[k - 1] if 1 <= k <= len(self.pv) else 0.0
                return int(v) if float(v).is_integer() else v     # integer PROPS (counters)
            f = _FUNCS.get(n.func.id)
            if f is None:
                raise ValueError
            return f(*args)
        raise ValueError

    def var(self, name):
        """Value of a variable: maximum over its assignments (KeyError when unknown or recursive)."""
        if name in self.stack or name not in self.assigns:
            raise KeyError(name)
        self.stack.add(name)
        try:
            vals = [v for v in (self.value(e) for e in self.assigns[name]) if v is not None]
        finally:
            self.stack.discard(name)
        if not vals:
            raise KeyError(name)
        return max(vals)


def scan(path, props_values=None) -> dict:
    """Indices of PROPS and SDV used in the source, and names of the assigned variables ("e = props(1)"):
    help for filling in the properties in the interface.

    Computed indices ("ev(q+1) = props(23+2*q)" in "do 10 q = 1, n_max-1", "props(23+2*n_max)") are evaluated
    with the values props_values already entered (n_max = props(24) + 1...): list "dynamic", nprops raised to
    the largest index reached. Arrays filled beyond their declared size are reported ("overflow").
    Returns {nprops, nstatev, names, has_vumat, has_vudegrade, dynamic, overflow}.
    """
    text = Path(path).read_text(encoding="latin-1", errors="replace")
    fixed = Path(path).suffix.lower() in (".for", ".f", ".f77")
    lines = _logical_lines(text, fixed)
    code = "\n".join(lines)
    props = [int(m) for m in re.findall(r"props\s*\(\s*(\d+)\s*\)", code, re.I)]
    sdv = [int(m) for m in re.findall(r"state(?:new|old)\s*\(\s*[^,()]+,\s*(\d+)\s*\)", code, re.I)]
    names = {}
    for m in re.finditer(r"^\s*(?:\d+\s+)?([A-Za-z_]\w*)\s*=\s*props\s*\(\s*(\d+)\s*\)\s*$", code, re.I | re.M):
        names.setdefault(int(m.group(2)), m.group(1))
    has_vumat = re.search(r"subroutine\s+vumat\b", code, re.I) is not None
    has_deg = re.search(r"subroutine\s+vudegrade\b", code, re.I) is not None
    # --- computed indices -------------------------------------------------------------------------
    assigns, loops, dims = {}, {}, {}
    for ln in lines:
        low = ln.lower()
        m = _DO.match(low)
        if m:
            parts = _split_top(m.group(2))
            if len(parts) >= 2:
                loops.setdefault(m.group(1), []).append((parts[0], parts[1], parts[2] if len(parts) > 2 else "1"))
            continue
        m = _DECL_RE.match(low)
        if m:
            for item in _split_top(m.group(1)):
                d = re.match(rf"^({_NAME})\s*\(\s*(\d+)\s*\)$", item.strip())
                if d:
                    dims[d.group(1)] = int(d.group(2))
            continue
        m = _ASSIGN.match(low)
        if m and not re.match(r"^\s*(if|do|call|print|write|read|return)\b", low) and not m.group(2):
            assigns.setdefault(m.group(1), []).append(m.group(4))
    ev = _Eval(assigns, props_values)
    dynamic, overflow, seen = [], [], set()
    for ln in lines:
        low = ln.lower()
        if _DECL_RE.match(low) or re.match(r"^\s*(subroutine|function|common|data|equivalence)\b", low):
            continue
        for m in re.finditer(r"props\s*\(", low):
            k, depth = m.end(), 1
            while k < len(low) and depth:
                depth += {"(": 1, ")": -1}.get(low[k], 0); k += 1
            idx = low[m.end():k - 1].strip()
            if re.fullmatch(r"\d+", idx) or (idx, ln.strip()) in seen:
                continue
            seen.add((idx, ln.strip()))
            ev.used = set()
            loopvars = [v for v in loops if re.search(rf"\b{v}\b", idx)]
            if re.search(r"\bnprops\b", idx) or any(re.search(r"\bnprops\b", hi) for v in loopvars
                                                      for _lo, hi, _s in loops[v]):
                dynamic.append({"line": ln.strip(), "index": idx, "loops": [], "depends": [], "max": None,
                                "min": None, "empty": False, "all": True})
                continue
            envs = [{}]
            desc = []
            for v in loopvars:                         # bounds of the loop(s) over v
                new = []
                for lo, hi, _st in loops[v]:
                    a, b = ev.value(lo), ev.value(hi)
                    desc.append(f"{v} = {lo} … {hi}")
                    if a is None or b is None:
                        continue
                    for e in envs:
                        if b >= a:
                            new += [{**e, v: a}, {**e, v: b}]
                envs = new
            vals = [ev.value(idx, e) for e in envs]
            vals = [int(round(x)) for x in vals if x is not None]
            entry = {"line": ln.strip(), "index": idx, "loops": desc, "depends": sorted(ev.used),
                     "max": max(vals) if vals else None, "min": min(vals) if vals else None,
                     "empty": bool(loopvars) and not envs}
            dynamic.append(entry)
            if vals:
                props.append(max(vals))
            # name: "x = props(expr)" or "a(i) = props(expr)" (one label per value of the loop)
            a = _ASSIGN.match(ln)
            if a and a.group(4).lower().startswith("props") and len(loopvars) <= 1:
                lhs, lidx = a.group(1), (a.group(3).lower() if a.group(3) else None)
                for lo_hi in (loops.get(loopvars[0], []) if loopvars else [None]):
                    rng = [None]
                    if lo_hi:
                        lo, hi = ev.value(lo_hi[0]), ev.value(lo_hi[1])
                        rng = range(int(lo), int(hi) + 1) if lo is not None and hi is not None and hi - lo < 1000 else []
                    for q in rng:
                        env = {loopvars[0]: q} if loopvars else {}
                        k2 = ev.value(idx, env)
                        if k2 is None:
                            continue
                        lab = lhs
                        if lidx is not None:
                            li = ev.value(lidx, env)
                            lab = f"{lhs}({li if li is not None else lidx})"
                            if li is not None and lhs.lower() in dims and not 1 <= li <= dims[lhs.lower()]:
                                overflow.append(f"{lhs}({li}) written but {lhs} is declared with size "
                                                f"{dims[lhs.lower()]} "
                                                f"(line: {ln.strip()})")
                        names.setdefault(int(round(k2)), lab)
    return {"nprops": max(props, default=0), "nstatev": max(sdv, default=0), "names": names,
            "has_vumat": has_vumat, "has_vudegrade": has_deg, "dynamic": dynamic,
            "overflow": list(dict.fromkeys(overflow))}


def describe_dynamic(info: dict) -> list[str]:
    """Readable text of the detected props(expression) accesses."""
    out = []
    for d in info.get("dynamic", []):
        if d.get("all"):
            out.append(f"props({d['index']}): runs up to nprops (all the values given are passed)")
            continue
        loops = f" for {', '.join(d['loops'])}" if d["loops"] else ""
        dep = (" — depends on the value of " + ", ".join(f"props({k})" for k in d["depends"])) if d["depends"] else ""
        if d["empty"]:
            rng = "loop empty with the current values"
        elif d["max"] is None:
            rng = "range not evaluable"
        elif d["min"] == d["max"]:
            rng = f"→ props({d['max']})"
        else:
            rng = f"→ props({d['min']} … {d['max']})"
        out.append(f"props({d['index']}){loops}: {rng}{dep}")
    return out


#: User phase-field degradation subroutine ("user" degradation):
#:   subroutine vudegrade(nblock, ndir, nshr, nstatev, nprops, cmname, props, dmg,
#:                        stressEff, stateNew, stressNew, gHg)
#: dmg(nblock): damage d of the non-local solver; stressEff(nblock, ndir+nshr): effective
#: (undamaged) stress returned by the VUMAT; stateNew(nblock, nstatev): SDVs of the increment;
#: stressNew: degraded stress to return; gHg(nblock): degradation factor of the hourglass
#: stiffness (leave < 0: (1-d)^2 of the solver). Same frame and units as the VUMAT.
_DARGS = "nblock, ndir, nshr, nstatev, nprops, cmname, props, dmg, stressEff, stateNew, stressNew, gHg"
_DDECL = """   implicit none
   integer :: ifile, nblock, ndir, nshr, nstatev, nprops
   character(len=80) :: cmname
   double precision :: props(*), dmg(*), stressEff(*), stateNew(*), stressNew(*), gHg(*)
"""


def degrade_dispatch(names: list[str | None]) -> str:
    """Dispatcher vudegrade_dispatch: names[k-1] = subroutine of the VUMAT file k (None: none)."""
    used = [n for n in names if n]
    calls = "".join(f"   case ({k})\n      call {n}({_DARGS})\n" for k, n in enumerate(names, start=1) if n)
    return ("!> Dispatcher generated by Cobra (vumat.py): phase-field degradation subroutines (vudegrade)\n"
            + f"subroutine vudegrade_dispatch(ifile, {_DARGS})\n" + _DDECL
            + (("   external :: " + ", ".join(dict.fromkeys(used)) + "\n") if used else "")
            + "   select case (ifile)\n" + calls + "   case default\n"
            + "      write(*, '(a, a)') 'ERROR: no subroutine vudegrade for the VUMAT material ', trim(cmname)\n"
            + "      error stop 1\n   end select\nend subroutine vudegrade_dispatch\n")


def _write_if_changed(path: Path, text: str) -> None:
    """Write the file only when its content changes (keeps the timestamps for the incremental build)."""
    if not path.exists() or path.read_text(encoding="latin-1", errors="replace") != text:
        path.write_text(text, encoding="latin-1", errors="replace")


# --------------------------------------------------------------------------
# Compilation
# --------------------------------------------------------------------------
def _main_cache() -> dict:
    """Settings of the main build (build/CMakeCache.txt) reused for the VUMAT builds: generator, compiler..."""
    cache = ROOT / "build" / "CMakeCache.txt"
    out = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^(CMAKE_GENERATOR|CMAKE_Fortran_COMPILER|CMAKE_MAKE_PROGRAM|COBRA_OPENMP|CMAKE_COMMAND|"
                         r"COBRA_NATIVE|CMAKE_GENERATOR_PLATFORM):[A-Z]+=(.*)$", line)
            if m:
                out[m.group(1)] = m.group(2)
    return out


def build_dir(vumat_file, static_locals=False, debug: bool = False, degrade=None) -> Path:
    """Build directory; static_locals: boolean (all the files) or set of the files compiled with
    persistent local variables; degrade: separate vudegrade files (aligned with the VUMAT files).
    The name encodes the files, the options (COBRA_VUMAT_FFLAGS, COBRA_VUMAT_HEAP) and debug mode.
    """
    files = [vumat_file] if isinstance(vumat_file, (str, Path)) else list(vumat_file)
    ps = [Path(f).resolve() for f in files]
    key = "|".join(str(p).lower() for p in ps)
    if degrade and any(degrade):
        key += "#" + "|".join(str(Path(g).resolve()).lower() if g else "" for g in degrade)
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", ps[0].stem)[:40] if len(ps) == 1 else \
        "multi" + str(len(ps)) + "_" + re.sub(r"[^A-Za-z0-9_-]", "_", ps[0].stem)[:24]
    extra = os.environ.get("COBRA_VUMAT_FFLAGS", "").strip()
    if extra:                                    # diagnostic options: separate build directory
        stem += "_" + hashlib.sha1(extra.encode()).hexdigest()[:6]
    if os.environ.get("COBRA_VUMAT_HEAP", "") not in ("", "0"):
        stem += "_heap"
    save = ""
    if isinstance(static_locals, bool):
        save = "_save" if static_locals else ""
    else:
        sel = {str(Path(f).resolve()).lower() for f in static_locals}
        idx = [str(i + 1) for i, q in enumerate(ps) if str(q).lower() in sel]
        save = ("_save" if len(idx) == len(ps) else "_save" + "-".join(idx)) if idx else ""
    return ROOT / "build_vumat" / f"{stem}_{h}{save}{'_debug' if debug else ''}"


def _exe_in(d: Path) -> Path:
    """Path of the Cobra executable in the build directory d (multi-config generators included)."""
    for name in ("cobra.exe", "cobra"):
        for sub in ("", "Release", "RelWithDebInfo"):
            c = d / sub / name
            if c.exists():
                return c
    return d / ("cobra.exe" if os.name == "nt" else "cobra")


def _setvars() -> Path | None:
    """Path of the oneAPI setvars.bat script (ONEAPI_ROOT or standard locations), or None."""
    cands = []
    if os.environ.get("ONEAPI_ROOT"):
        cands.append(Path(os.environ["ONEAPI_ROOT"]) / "setvars.bat")
    cands += [Path(r"C:\Program Files (x86)\Intel\oneAPI\setvars.bat"),
              Path(r"C:\Program Files\Intel\oneAPI\setvars.bat")]
    return next((c for c in cands if c.exists()), None)


def _run(cmd: list[str], log: list[str], intel_win: bool):
    """Run a build command (through setvars.bat for Intel under Windows); output appended to log, RuntimeError
    with the end of the output on failure.
    """
    if intel_win and shutil.which("ifx") is None and shutil.which("ifort") is None:
        sv = _setvars()
        if sv is None:
            raise RuntimeError("Intel compiler not found: start the interface from the "
                               "'Intel oneAPI command prompt' or set ONEAPI_ROOT")
        # Temporary .bat file: passing 'call "...setvars.bat" && cmake ...' as an argument of
        # cmd /c would make Python re-escape the quotes (\"C:\...\") and cmd would not find the file.
        line = subprocess.list2cmdline(cmd).replace("%", "%%")
        bat = Path(tempfile.mkdtemp(prefix="cobra_vumat_")) / "build.bat"
        bat.write_text("@echo off\r\nchcp 65001 >nul\r\n"
                       f'call "{sv}" intel64 >nul 2>&1\r\n'
                       f"{line}\r\nexit /b %errorlevel%\r\n", encoding="utf-8")
        log.append(f"> (oneAPI environment: {sv}) " + line)
        cmd = ["cmd", "/d", "/c", str(bat)]
    else:
        log.append("> " + subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, errors="replace")
    log.append(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
        raise RuntimeError(f"VUMAT build failed:\n{tail}")


_ARGS = ("nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal, stepTime, totalTime, dt, cmname, &\n"
         "      coordMp, charLength, props, density, strainInc, relSpinInc, tempOld, stretchOld, defgradOld, &\n"
         "      fieldOld, stressOld, stateOld, enerInternOld, enerInelasOld, tempNew, stretchNew, defgradNew, &\n"
         "      fieldNew, stressNew, stateNew, enerInternNew, enerInelasNew")
_DECL = """   implicit none
   integer :: ifile, nblock, ndir, nshr, nstatev, nfieldv, nprops, lanneal
   double precision :: stepTime, totalTime, dt
   character(len=80) :: cmname
   double precision :: coordMp(*), charLength(*), props(*), density(*), strainInc(*), relSpinInc(*), &
                       tempOld(*), stretchOld(*), defgradOld(*), fieldOld(*), stressOld(*), stateOld(*), &
                       enerInternOld(*), enerInelasOld(*), tempNew(*), stretchNew(*), defgradNew(*), &
                       fieldNew(*), stressNew(*), stateNew(*), enerInternNew(*), enerInelasNew(*)
"""


def _code_only(text: str, fixed: bool) -> str:
    """Source without comments (comment lines of fixed form, and text after '!')."""
    out = []
    for line in text.splitlines():
        if fixed and line[:1].upper() in ("C", "*", "!"):
            continue
        out.append(line.split("!")[0])
    return "\n".join(out)


_DEF = re.compile(r"^[ \t]*(?:(?:recursive|pure|elemental|impure|double\s+precision|real(?:\s*\*\s*\d+)?|"
                  r"integer(?:\s*\*\s*\d+)?|logical|complex)\s+)*(subroutine|function)\s+(\w+)", re.I | re.M)
_MOD = re.compile(r"^[ \t]*module\s+(?!procedure\b)(\w+)", re.I | re.M)
_COMMON = re.compile(r"common\s*/\s*(\w+)\s*/", re.I)


def _defined(text, fixed):
    """(subroutine / function / module names, COMMON block names) defined in a Fortran source."""
    code = _code_only(text, fixed)
    names = {m.group(2).lower() for m in _DEF.finditer(code)} | {m.group(1).lower() for m in _MOD.finditer(code)}
    commons = {m.group(1).lower() for m in _COMMON.finditer(code)}
    return names, commons


def prepare_sources(files, outdir: Path, log: list[str], groups=None) -> tuple[list[Path], Path]:
    """Renamed copies of the VUMATs (vumat -> vumat_k, vudegrade -> vudegrade_k, common names suffixed _k) and
    generated dispatcher. groups[i]: number k of the VUMAT the file i belongs to (separate vudegrade files);
    default i + 1. Returns (copied sources, dispatcher path).
    """
    outdir.mkdir(parents=True, exist_ok=True)
    groups = list(range(1, len(files) + 1)) if groups is None else list(groups)
    texts, fixeds, defs, coms = [], [], [], []
    for f in files:
        p = Path(f)
        t = p.read_text(encoding="latin-1", errors="replace")
        fx = p.suffix.lower() in (".for", ".f", ".f77")
        n, c = _defined(t, fx)
        texts.append(t); fixeds.append(fx); defs.append(n - {"vumat", "vudegrade"}); coms.append(c)
    dup = {n for i, d in enumerate(defs) for n in d
           if any(n in o for j, o in enumerate(defs) if groups[j] != groups[i])}
    dupc = {n for i, d in enumerate(coms) for n in d
            if any(n in o for j, o in enumerate(coms) if groups[j] != groups[i])}
    if dup:
        log.append("VUMAT: names defined in several files, renamed per file: " + ", ".join(sorted(dup)))
    if dupc:
        log.append("VUMAT: COMMON blocks present in several files, made independent: "
                   + ", ".join(sorted(dupc)))
    out = []
    for f, t, fx, d, c, k in zip(files, texts, fixeds, defs, coms, groups):
        t2 = re.sub(r"\b(subroutine\s+)vumat\b", rf"\g<1>vumat_{k}", t, flags=re.I)
        t2 = re.sub(r"\bvudegrade\b", f"vudegrade_{k}", t2, flags=re.I)
        for n in sorted(d & dup):
            t2 = re.sub(rf"\b{re.escape(n)}\b", f"{n}_{k}", t2, flags=re.I)
        for n in sorted(c & dupc):
            t2 = re.sub(rf"/\s*{re.escape(n)}\s*/", f"/{n}_{k}/", t2, flags=re.I)
        dst = outdir / f"vumat_{k}_{re.sub(r'[^A-Za-z0-9_]', '_', Path(f).stem)[:30]}{Path(f).suffix}"
        if dst in out:
            dst = dst.with_name(dst.stem + "_deg" + dst.suffix)
        if not dst.exists() or dst.read_text(encoding="latin-1", errors="replace") != t2:
            dst.write_text(t2, encoding="latin-1", errors="replace")
        out.append(dst)
    ng = max(groups)
    calls = "\n".join(f"   case ({k})\n      call vumat_{k}({_ARGS})" for k in range(1, ng + 1))
    disp = ("!> Dispatcher generated by Cobra (vumat.py): one VUMAT subroutine per file\n"
            + "".join(f"!>   {k} : {Path(f).name}\n" for f, k in zip(files, groups))
            + f"subroutine vumat_dispatch(ifile, {_ARGS})\n" + _DECL
            + "   external :: " + ", ".join(f"vumat_{k}" for k in range(1, ng + 1)) + "\n"
            + "   select case (ifile)\n" + calls + "\n   case default\n"
            + "      write(*, '(a, i0)') 'ERROR: unknown VUMAT file ', ifile\n      error stop 1\n"
            + "   end select\nend subroutine vumat_dispatch\n")
    dp = outdir / "vumat_dispatch.f90"
    if not dp.exists() or dp.read_text() != disp:
        dp.write_text(disp)
    return out, dp


def _remove_stale_modules(dirs, log):
    """Delete the compiled Fortran modules (cobra_*.mod) left in the source directories: they are found by -I
    before those of the build directory and cause "not a component name" errors when they come from an older
    version.
    """
    for dd in dict.fromkeys(Path(x) for x in dirs):
        for f in list(dd.glob("cobra_*.mod")) + list(dd.glob("cobra_*.smod")):
            try:
                f.unlink()
                log.append(f"removed stale module {f}")
            except OSError:
                pass


def ensure_executable(vumat_file, log: list[str] | None = None, static_locals=False,
                      debug: bool = False, degrade=None) -> Path:
    """Build (or update) the Cobra executable linked with the VUMAT(s); returns its path.

    vumat_file: one file or a list of files (the order gives the numbers 1, 2... of the dispatcher);
    degrade: separate files defining "subroutine vudegrade" (aligned with vumat_file, None: the VUMAT defines it
    itself or has none); static_locals: files compiled with persistent local variables; debug: diagnostic
    build (bounds checking, traceback).
    """
    log = [] if log is None else log
    files = [vumat_file] if isinstance(vumat_file, (str, Path)) else list(vumat_file)
    srcs = [Path(f).resolve() for f in files]
    degs = list(degrade or [])
    degs = [Path(g).resolve() if g else None for g in degs] + [None]*(len(srcs) - len(degs))
    for src in srcs:
        if not src.exists():
            raise FileNotFoundError(f"VUMAT file not found: {src}")
        if not scan(src)["has_vumat"]:
            raise ValueError(f"{src.name}: no 'subroutine vumat' found")
    for g in degs:
        if g is not None:
            if not g.exists():
                raise FileNotFoundError(f"degradation (vudegrade) file not found: {g}")
            if not scan(g)["has_vudegrade"]:
                raise ValueError(f"{g.name}: no 'subroutine vudegrade' found")
    has_deg = [g is not None or scan(s)["has_vudegrade"] for s, g in zip(srcs, degs)]
    if isinstance(static_locals, bool):
        save_set = set(srcs) if static_locals else set()
    else:
        sel = {str(Path(f).resolve()).lower() for f in static_locals}
        save_set = {q for q in srcs if str(q).lower() in sel}
    d = build_dir(srcs, save_set, debug, degs)
    dsrc = [g for g in degs if g is not None]
    _remove_stale_modules([ROOT / "src", *(q.parent for q in srcs + dsrc)], log)
    extra_cmake = []
    compiled = list(srcs)
    incs = ";".join(dict.fromkeys(s.parent.as_posix() for s in srcs + dsrc))
    if len(srcs) > 1:
        allf = srcs + dsrc
        grp = list(range(1, len(srcs) + 1)) + [k for k, g in enumerate(degs, start=1) if g is not None]
        copies, disp = prepare_sources(allf, d / "vumat_src", log, grp)
        compiled = copies[:len(srcs)]
        vum = ";".join(c.as_posix() for c in copies)
        extra_cmake = [f"-DCOBRA_VUMAT_DISPATCH={disp.as_posix()}", f"-DCOBRA_VUMAT_INCLUDES={incs}"]
        dnames = [f"vudegrade_{k}" if h else None for k, h in enumerate(has_deg, start=1)]
    else:
        vum = ";".join(c.as_posix() for c in srcs + dsrc)
        extra_cmake = [f"-DCOBRA_VUMAT_INCLUDES={incs}"]
        dnames = ["vudegrade" if has_deg[0] else None]
    d.mkdir(parents=True, exist_ok=True)
    _write_if_changed(d / "vudegrade_dispatch.f90", degrade_dispatch(dnames))
    if any(has_deg):
        log.append("phase-field degradation subroutine (vudegrade) linked for VUMAT file(s) "
                   + ", ".join(str(k) for k, h in enumerate(has_deg, start=1) if h))
    cache = _main_cache()
    comp = cache.get("CMAKE_Fortran_COMPILER", "")
    cmake = cache.get("CMAKE_COMMAND") or shutil.which("cmake") or "cmake"
    if not Path(cmake).exists() and shutil.which("cmake"):
        cmake = shutil.which("cmake")
    intel_win = os.name == "nt" and ("ifx" in comp.lower() or "ifort" in comp.lower() or not comp)
    if not (d / "CMakeCache.txt").exists():
        d.mkdir(parents=True, exist_ok=True)
        cmd = [cmake, "-S", str(ROOT), "-B", str(d), f"-DCOBRA_VUMAT={vum}", *extra_cmake,
               "-DCOBRA_VUMAT_SAVE=OFF",
               "-DCOBRA_VUMAT_SAVE_FILES=" + ";".join(c.as_posix() for c, q in zip(compiled, srcs) if q in save_set),
               f"-DCOBRA_VUMAT_DEBUG={'ON' if debug else 'OFF'}",
               f"-DCOBRA_VUMAT_HEAP={'ON' if os.environ.get('COBRA_VUMAT_HEAP', '') not in ('', '0') else 'OFF'}",
               "-DCOBRA_VUMAT_FLAGS=" + ";".join(os.environ.get("COBRA_VUMAT_FFLAGS", "").split()),
               "-DCMAKE_BUILD_TYPE=Release"]
        if cache.get("CMAKE_GENERATOR"):
            cmd += ["-G", cache["CMAKE_GENERATOR"]]
        if cache.get("CMAKE_GENERATOR_PLATFORM"):
            cmd += ["-A", cache["CMAKE_GENERATOR_PLATFORM"]]
        if comp:
            cmd.append(f"-DCMAKE_Fortran_COMPILER={comp}")
        if cache.get("CMAKE_MAKE_PROGRAM"):
            cmd.append(f"-DCMAKE_MAKE_PROGRAM={cache['CMAKE_MAKE_PROGRAM']}")
        for k in ("COBRA_OPENMP", "COBRA_NATIVE"):
            if k in cache:
                cmd.append(f"-D{k}={cache[k]}")
        try:
            _run(cmd, log, intel_win)
        except Exception:
            (d / "CMakeCache.txt").unlink(missing_ok=True)       # configuration to be redone
            raise
    _run([cmake, "--build", str(d), "--config", "Release", "--target", "cobra"], log, intel_win)
    exe = _exe_in(d)
    if not exe.exists():
        raise RuntimeError(f"VUMAT executable not produced in {d}")
    return exe


def degrade_files(materials: dict, files: list[str]) -> list[str | None]:
    """Separate vudegrade files (key vumat.degrade_file) aligned with the list of VUMAT files."""
    out: list[str | None] = [None]*len(files)
    for name, spec in materials.items():
        if spec.get("family") != "user" or not spec["vumat"].get("degrade_file"):
            continue
        k = files.index(str(Path(spec["vumat"]["file"]).resolve()))
        g = str(Path(spec["vumat"]["degrade_file"]).resolve())
        if out[k] not in (None, g):
            raise ValueError(f"material '{name}': two different vudegrade files for the VUMAT "
                             f"{Path(files[k]).name}")
        out[k] = g
    return out


def vumat_files(materials: dict) -> list[str]:
    """Distinct VUMAT files used by a dictionary of materials {name: spec}."""
    out = []
    for spec in materials.values():
        if spec.get("family") == "user":
            f = str(Path(spec["vumat"]["file"]).resolve())
            if f not in out:
                out.append(f)
    return out


# --------------------------------------------------------------------------
# Single-element test
# --------------------------------------------------------------------------
def single_element_test(spec: dict, name: str, strain: float = 0.05, rate: float = 1000.0,
                        n_frames: int = 10, log: list[str] | None = None, trace_calls: int = 4) -> str:
    """Uniaxial tension of a 1 mm cube (one C3D8R) with the VUMAT material: text report (axial stress, PEEQ,
    deletion, state variables, prints of the VUMAT, solver messages). Used to check PROPS / NSTATEV before a
    full computation.
    """
    import tempfile
    import numpy as np
    from . import materials as matlib
    from .model import Model, Control
    from . import meshgen
    spec = matlib.normalize(spec)
    matlib.validate(spec)
    info = scan(spec["vumat"]["file"], spec["vumat"]["props"])
    a = 1e-3
    nodes, conn = meshgen.box_hex(a, a, a, 1, 1, 1)
    m = Model(nodes)
    m.add_material(name, spec)
    m.add_block("C3D8R", conn, name)
    e = 1e-12
    m.fix_velocity(m.nodes_where(lambda x, y, z: z < e), "z")
    m.fix_velocity(m.nodes_where(lambda x, y, z: x < e), "x")
    m.fix_velocity(m.nodes_where(lambda x, y, z: y < e), "y")
    m.fix_velocity(m.nodes_where(lambda x, y, z: z > a - e), "z", rate * a)
    t_end = strain / rate
    lines = [f"Single-element test '{name}': uniaxial tension, ε̇ = {rate:g} 1/s up to ε = {strain:g}",
             f"VUMAT {Path(spec['vumat']['file']).name}: the source reads props(1..{info['nprops']}) and SDVs "
             f"up to {info['nstatev']}; given: {len(spec['vumat']['props'])} PROPS, NSTATEV = "
             f"{int(spec['vumat']['nstatev'])}", ""]
    old = os.environ.get("COBRA_VUMAT_TRACE")
    os.environ["COBRA_VUMAT_TRACE"] = f"1,{trace_calls}"          # initialisation + first increments
    old_mark = os.environ.get("COBRA_VUMAT_MARK")
    os.environ["COBRA_VUMAT_MARK"] = "1"                            # writes of the VUMAT isolated
    extra_files = {}
    try:
        with tempfile.TemporaryDirectory() as d:
            exe = m.executable(log=log)
            res = m.run(d, Control(t_end=t_end, n_frames=n_frames), exe=exe, quiet=True)
            slog = (Path(d) / "solver.log").read_text(encoding="utf-8", errors="replace")
            frames = [res.frame(i) for i in range(res.nframes)]
            known = {"history.csv", "solver.log", "blocks.txt", "mesh.npz", "results.bin", "input.bin"}
            for fp in sorted(Path(d).iterdir()):                  # files written by the VUMAT (fort.7...)
                if fp.is_file() and fp.name not in known:
                    try:
                        extra_files[fp.name] = fp.read_text(encoding="latin-1", errors="replace")
                    except OSError:
                        pass
    finally:
        for k, v in (("COBRA_VUMAT_TRACE", old), ("COBRA_VUMAT_MARK", old_mark)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    lines.append("   t (µs)     ε axial      σ_zz (MPa)    PEEQ       T (K)    state")
    for f in frames:
        eps = np.log(1 + rate * a * f.time / a)
        s = f.stress[0]
        st = "active" if f.status[0] > 0.5 else "DELETED"
        if not np.all(np.isfinite(s)):
            st += " (NaN)"
        lines.append(f"  {f.time*1e6:8.3f}   {eps:9.5f}   {s[2]/1e6:12.4g}   {f.peeq[0]:9.4g}  {f.temperature[0]:8.4g}   {st}")
    ns = frames[0].sdv.shape[1] if frames else 0
    if ns:
        allsdv = np.array([f.sdv[0] for f in frames])             # (frames, NSDV)
        zero = [k + 1 for k in range(ns) if np.all(allsdv[:, k] == 0)]
        nan = [k + 1 for k in range(ns) if np.any(~np.isfinite(allsdv[:, k]))]
        lines += ["", f"State variables at the end of the test (t = {frames[-1].time*1e6:.3f} µs):"]
        for k in range(ns):
            lines.append(f"  SDV{k + 1:<4d} = {allsdv[-1, k]: .6g}")
        if zero:
            lines.append("SDVs that stayed zero during the whole test: " + ", ".join(map(str, zero)))
        if nan:
            lines.append("SDVs non-finite (NaN / Inf) at some time of the test: " + ", ".join(map(str, nan)))
    lines += vumat_prints(slog, extra_files)
    trace = [ln[6:] for ln in slog.splitlines() if ln.startswith("TRACE ")]
    if trace:
        lines += ["", "Detailed VUMAT calls (initialisation call at t = 0, then first increments):"]
        lines += trace
    warn = [ln for ln in slog.splitlines() if ln.startswith(("WARNING", "ATTENTION", "  VUMAT", "  from the init", "  des l", "  stressNew",
                                                             "  strainInc", "  tempOld", "  PROPS", "    props",
                                                             "ERROR", "ERREUR"))]
    if warn:
        lines += ["", "Solver messages:"] + warn
    elif all(f.status[0] > 0.5 for f in frames):
        lines += ["", "No anomaly: finite stresses, element active until the end of the test."]
    return "\n".join(lines)


def vumat_prints(slog: str, files: dict | None = None, max_lines: int = 300) -> list[str]:
    """Writes of the VUMAT itself (print / write on standard output), isolated by the markers VUMAT>> / VUMAT<<
    of the solver (COBRA_VUMAT_MARK=1): distinct messages with their number of calls and first time, then the
    chronological output; files written by the VUMAT in the computation directory.
    """
    out, chrono, first, count = [], [], {}, {}
    head, ncalls, nprint = None, 0, 0
    for ln in slog.splitlines():
        if ln.startswith("VUMAT>>"):
            head = ln[7:].strip(); ncalls += 1
            continue
        if ln.startswith("VUMAT<<"):
            head = None
            continue
        if head is None or not ln.strip():
            continue
        nprint += 1
        key = ln.rstrip()
        if key not in count:
            first[key] = head
            count[key] = 0
        count[key] += 1
        if len(chrono) < max_lines:
            chrono.append(f"  [{head}]  {key}")
    if count:
        out += ["", f"VUMAT output (its own print / write statements): {nprint} line(s) during {ncalls} call(s)"]
        out.append("  distinct messages (number of times, first call):")
        for key, c in sorted(count.items(), key=lambda kv: -kv[1])[:60]:
            out.append(f"    ×{c:<6d} {key.strip()}    (first: {first[key]})")
        out.append(f"  chronological ({min(nprint, max_lines)} first lines):")
        out += chrono
    elif ncalls:
        out += ["", f"VUMAT output: nothing printed by the VUMAT during its {ncalls} call(s)."]
    for name, txt in (files or {}).items():
        tl = txt.splitlines()
        out += ["", f"File written by the VUMAT: {name} ({len(tl)} lines)"] + ["  " + t for t in tl[:max_lines]]
        if len(tl) > max_lines:
            out.append(f"  … {len(tl) - max_lines} more lines")
    return out


# --------------------------------------------------------------------------
# Crash inside the VUMAT (diagnostic build): file, line and cause read from the log
# --------------------------------------------------------------------------
_SRC = r"[^\s:'\"]+\.(?:for|f|f90|f77|FOR|F|F90)"


def vumat_fault(log: str) -> str | None:
    """Readable summary of a crash inside a VUMAT (gfortran or Intel), or None.
    Example: "floating-point exception (NaN, division by zero) at vumat_dyn.for, line 213".
    """
    import re as _re
    cause, where = None, None
    m = _re.search(r"At line (\d+) of file (" + _SRC + r")[^\n]*\n([^\n]*)", log)
    if m:                                                    # gfortran: runtime error (indices...)
        where = (Path(m.group(2)).name, int(m.group(1)))
        cause = m.group(3).replace("Fortran runtime error:", "").strip()
    if "SIGFPE" in log or "floating invalid" in log.lower() or "floating divide by zero" in log.lower():
        cause = cause or "floating-point exception (invalid operation such as sqrt / log of a negative number " \
                         "or 0/0, or division by zero)"
    m2 = _re.search(r"forrtl: severe \(\d+\): ([^\n]*)", log)            # Intel: index out of bounds...
    if m2:
        cause = cause or m2.group(1).strip()
    m3 = _re.search(r"forrtl: error \(\d+\): ([^\n]*)", log)
    if m3:
        cause = cause or m3.group(1).strip()
    if where is None:
        m = _re.search(r"\bat (" + _SRC + r"):(\d+)", log)             # gfortran backtrace
        if m:
            where = (Path(m.group(1)).name, int(m.group(2)))
    if where is None:                                        # Intel traceback: "image PC routine line source"
        for ln in log.splitlines():
            m = _re.search(r"\s(\d+)\s+(" + _SRC + r")\s*$", ln)
            if m:
                where = (Path(m.group(2)).name, int(m.group(1)))
                break
    if cause is None and where is None:
        return None
    sdv = _re.search(r"(?:Index '(\d+)' of dimension 2 of array 'statenew'|Subscript #2 of the array STATENEW "
                     r"has value (\d+))", log, _re.I)
    txt = cause or "error in the VUMAT"
    if sdv:
        txt += f" — the VUMAT writes SDV {sdv.group(1) or sdv.group(2)}, beyond NSTATEV"
    if where:
        txt += f" — at {where[0]}, line {where[1]}"
    return txt

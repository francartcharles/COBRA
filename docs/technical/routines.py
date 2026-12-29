"""Index of the Fortran routines (file, name, first and last line) -> routines.tex (appendix) and routines.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
start = re.compile(r"^\s*(?:(?:pure|elemental|recursive)\s+)*(?:(?:real\(dp\)|integer|logical|real\(sp\))\s+)?"
                   r"(subroutine|function)\s+([a-z_0-9]+)", re.IGNORECASE)
out = {}
for f in sorted((ROOT / "src").glob("*.f90")):
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    stack = []
    for i, l in enumerate(lines, 1):
        s = l.split("!")[0]
        m = start.match(s)
        if m and not re.match(r"^\s*end\b", s, re.IGNORECASE):
            stack.append((m.group(2).lower(), i))
            continue
        e = re.match(r"^\s*end\s+(subroutine|function)\s+([a-z_0-9]+)", s, re.IGNORECASE)
        if e and stack:
            name, i0 = stack.pop()
            out.setdefault(f.name, []).append((name, i0, i))
json.dump(out, open(Path(__file__).with_name("routines.json"), "w"), indent=0)
rows = []
for fn, rs in out.items():
    for name, a, b in sorted(rs, key=lambda r: r[1]):
        rows.append(f"\\filex{{{fn}}} & \\srcx{{{name}}} & {a}--{b} \\\\")
head = ("{\\small\n\\begin{longtable}{lll}\n\\toprule\nFile & Routine & Lines \\\\ \\midrule \\endhead\n")
tail = "\\bottomrule\n\\end{longtable}\n}\n"
(Path(__file__).parent / "chapters" / "_routines.tex").write_text(head + "\n".join(rows) + "\n" + tail, encoding="utf-8")
print(len(rows), "routines")

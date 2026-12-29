"""Figures of the verification chapter: Taylor bar (profile at 80 us and energy balance).

    python examples/taylor_bar.py --out runs/taylor_C3D8R_r1 --no-vtk     (from the repository root)
    python docs/technical/verification_figures.py runs/taylor_C3D8R_r1
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from cobra.results import Results

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/taylor_C3D8R_r1")
res = Results(run)
fr = res.frame(-1)
x0 = res.nodes
x = x0 + fr.u
# outer profile: nodes on the outer surface (initial radius R0), at their deformed radius
r0 = np.hypot(x0[:, 0], x0[:, 1])
outer = r0 > r0.max() * (1 - 1e-6)
z, r = x[outer, 2] * 1e3, np.hypot(x[outer, 0], x[outer, 1]) * 1e3
o = np.argsort(z)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 2.4]})
a1.plot(r[o], z[o], color="#1f5fa8", lw=2, label="computed, 80 µs")
a1.plot([r0.max() * 1e3] * 2, [0, 25.4], "k--", lw=1, label="initial")
a1.set_xlim(0, 10); a1.set_ylim(0, 26); a1.set_xlabel("radius (mm)"); a1.set_ylabel("z (mm)")
a1.set_title("Outer profile"); a1.grid(alpha=0.3); a1.legend(fontsize=8)
h = res.history
t = np.asarray(h["time"]) * 1e6
for k, lab, c in (("kinetic", "kinetic", "#1f5fa8"), ("internal", "internal", "#d9822b"),
                  ("hourglass", "hourglass", "#3a9a4a"), ("bulk_viscosity", "bulk viscosity", "#c03030"),
                  ("total", "total", "#7a4fb0")):
    if k in h.dtype.names:
        a2.plot(t, h[k], label=lab, color=c, lw=1.8)
a2.set_xlabel("time (µs)"); a2.set_ylabel("energy (J)"); a2.set_title("Energy balance (quarter model)")
a2.grid(alpha=0.3); a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "figures" / "taylor_verification.png", dpi=150)
print(h.dtype.names)

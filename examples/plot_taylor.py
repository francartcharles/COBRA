"""Summary figure of the Taylor bar runs (final outer profile and energy balance), saved to docs/taylor.png.

Usage:

    python examples/plot_taylor.py runs/taylor_C3D8R_r1 runs/taylor_C3D8R_r2 runs/taylor_C3D4_r1
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from cobra import Results  # noqa: E402


def outer_profile(res):
    """Final outer profile (radius, z in mm) along the generatrix in the plane y = 0."""
    fr = res.frame(-1)
    x = res.nodes + fr.u
    r0 = np.hypot(res.nodes[:, 0], res.nodes[:, 1])
    surf = r0 > r0.max() * (1 - 1e-6)
    surf &= np.abs(res.nodes[:, 1]) < 1e-9          # generatrix in the plane y = 0
    order = np.argsort(res.nodes[surf, 2])
    return x[surf][order, 0] * 1e3, x[surf][order, 2] * 1e3


def main(dirs):
    """Plots the profiles of all run folders dirs, and the energy history of the first one."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})
    for d in dirs:
        res = Results(d)
        label = Path(d).name.replace("taylor_", "")
        r, z = outer_profile(res)
        ax1.plot(r, z, lw=1.8, label=label)
        h = res.history
        if d == dirs[0]:
            t = h["time"] * 1e6
            for key, name in [("kinetic", "kinetic"), ("internal", "internal"),
                              ("hourglass", "hourglass"), ("bulk_viscosity", "bulk viscosity"), ("total", "total")]:
                ax2.plot(t, h[key], lw=1.6, label=name)
    ax1.plot([3.81, 3.81], [0, 25.4], "k--", lw=1, label="initial geometry")
    ax1.set_xlabel("radius (mm)"); ax1.set_ylabel("z (mm)")
    ax1.set_title("Final profile at 80 µs"); ax1.set_aspect("equal"); ax1.legend(fontsize=8, loc="upper right")
    ax1.set_xlim(0, 12); ax1.set_ylim(0, 26); ax1.grid(alpha=0.3)
    ax2.set_xlabel("time (µs)"); ax2.set_ylabel("energy (J)")
    ax2.set_title(f"Energy balance ({Path(dirs[0]).name.replace('taylor_', '')})")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "docs" / "taylor.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])

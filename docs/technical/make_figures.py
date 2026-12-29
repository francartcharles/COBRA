"""Figures of the technical documentation (figures/*.png, 220 dpi): the figures of the contextual help
(cobra.gui.help_figures) redrawn at print resolution, plus figures specific to this document."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
import importlib.util

spec = importlib.util.spec_from_file_location("hf", HERE.parents[1] / "python/cobra/gui/help_figures.py")
hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf)
hf.OUT = HERE / "figures"


def _save(fig, name):
    import matplotlib.pyplot as plt
    hf.OUT.mkdir(exist_ok=True)
    fig.savefig(hf.OUT / name, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


hf._save = _save


def crit_dt_factor():
    fig = hf._fig(7.0, 2.7)
    ax = fig.add_axes([0.09, 0.17, 0.4, 0.72])
    xi = np.linspace(0, 3, 200)
    ax.plot(xi, np.sqrt(1 + xi ** 2) - xi, color=hf.BLUE)
    ax.set_xlabel(r"$\xi = b_1 - b_2^2 (l_e/c)\,\min(\mathrm{tr}\,D, 0)$")
    ax.set_ylabel(r"$\Delta t_e / (l_e/c)$")
    ax.axvline(0.06, color=hf.GREY, ls=":", lw=1)
    ax.text(0.5, 0.9, r"$b_1 = 0.06$ alone: $\times 0.94$", fontsize=8, color=hf.GREY)
    ax.set_title("reduction of the step by the bulk viscosity", fontsize=9)
    ax2 = fig.add_axes([0.58, 0.17, 0.4, 0.72])
    r = np.linspace(0, 3.0, 300)
    dt0 = 1.0
    t, steps = 0.0, []
    outs = [0.33, 0.66, 1.0]
    # land_on: shortened step on the next output time, two equal steps if the remainder is 1 to 2 steps
    dtc = 0.07
    while t < 1.0 - 1e-12:
        dt = dtc
        nxt = min(o for o in outs if o > t + 1e-12)
        rr = nxt - t
        if rr <= dt:
            dt = rr
        elif rr < 2 * dt:
            dt = 0.5 * rr
        steps.append((t, dt)); t += dt
    tt = np.array([s[0] for s in steps]); dd = np.array([s[1] for s in steps])
    ax2.step(np.r_[tt, 1.0], np.r_[dd, dd[-1]] / dtc, where="post", color=hf.BLUE)
    for o in outs:
        ax2.axvline(o, color=hf.ORANGE, ls="--", lw=1)
    ax2.set_ylim(0, 1.15); ax2.set_xlabel("time / t$_{end}$"); ax2.set_ylabel(r"$\Delta t / (f\,\Delta t_{crit})$")
    ax2.set_title("land_on: exact output times (dashed)", fontsize=9)
    del r, dt0
    _save(fig, "crit_dt_landing.png")


def colouring():
    fig = hf._fig(7.0, 2.6)
    import matplotlib.patches as mp
    nx, ny = 6, 4
    used = {}
    col = {}
    for j in range(ny):
        for i in range(nx):
            nodes = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            forb = set()
            for n in nodes:
                forb |= used.get(n, set())
            c = 0
            while c in forb:
                c += 1
            col[(i, j)] = c
            for n in nodes:
                used.setdefault(n, set()).add(c)
    pal = [hf.BLUE, hf.ORANGE, hf.GREEN, hf.PURPLE, hf.RED, hf.GREY]
    ax = fig.add_axes([0.02, 0.05, 0.5, 0.88]); ax.axis("off"); ax.set_aspect("equal")
    for (i, j), c in col.items():
        ax.add_patch(mp.Rectangle((i, j), 1, 1, fc=pal[c], ec="white", lw=2, alpha=0.85))
        ax.text(i + 0.5, j + 0.5, str(c + 1), ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.set_xlim(-0.1, nx + 0.1); ax.set_ylim(-0.1, ny + 0.1)
    ax.set_title("greedy colouring: no two elements of a colour share a node", fontsize=9)
    ax2 = fig.add_axes([0.58, 0.12, 0.4, 0.75]); ax2.axis("off")
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 6)
    y = 5.2
    for c in range(4):
        n = sum(1 for v in col.values() if v == c)
        ax2.add_patch(mp.Rectangle((0.2, y - 0.35), 0.5, 0.7, fc=pal[c]))
        ax2.text(1.0, y, f"colour {c + 1}: {n} elements -> packets of NBLK,\n"
                         "one OpenMP loop (no write conflict)", va="center", fontsize=8)
        y -= 1.3
    _save(fig, "colouring.png")


def main():
    for f in (hf.central_difference, hf.explicit_loop, hf.elements, hf.hourglass, hf.radial_return, hf.hardening,
              hf.rate_temperature, hf.hyper_tabular, hf.damage_evolution, hf.contact, hf.phase_field, hf.sph_kernel,
              hf.xy_interp, hf.eos, crit_dt_factor, colouring):
        f()
    print("figures written to", hf.OUT)


if __name__ == "__main__":
    main()

"""Figures of the contextual help (help_img/*.png), drawn with matplotlib.

Development tool: the PNG files are shipped with the interface (matplotlib is not needed to run Cobra).
Regenerate them after a change with

    python -m cobra.gui.help_figures
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "help_img"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY, DARK = ("#2a6fdb", "#e0672a", "#2b9c5a", "#b03aa8", "#d6404e", "#8a8f98",
                                                "#17375e")


def _fig(w=7.6, h=3.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    return plt.figure(figsize=(w, h), dpi=100)


def _save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=100, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _box(ax, x, y, w, h, txt, fc="#eaf1fb", ec=BLUE, fs=8.5):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs)


def _arrow(ax, a, b, col=DARK):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))


# ---------------------------------------------------------------------------------------------------------------
def central_difference():
    fig = _fig(7.6, 2.3)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.9]); ax.axis("off"); ax.set_xlim(-0.5, 8.5); ax.set_ylim(-1.3, 1.5)
    ax.plot([-0.3, 8.3], [0, 0], color=DARK, lw=1.2)
    half = ["n−½", "n+½", "n+3/2"]
    for i, lab in enumerate(["n−1", "n", "n+1", "n+2"]):
        x = 0.5 + 2.4 * i
        ax.plot([x, x], [-0.12, 0.12], color=DARK, lw=1.5)
        ax.text(x, -0.42, f"t$^{{{lab}}}$", ha="center", fontsize=10)
        ax.text(x, 0.35, "u, a, σ", ha="center", color=BLUE, fontsize=9)
        if i < 3:
            xm = x + 1.2
            ax.plot([xm, xm], [-0.07, 0.07], color=ORANGE, lw=1.5)
            ax.text(xm, -0.42, f"t$^{{{half[i]}}}$", ha="center", color=ORANGE, fontsize=9)
            ax.text(xm, 0.35, "v", ha="center", color=ORANGE, fontsize=10, weight="bold")
    ax.annotate("", xy=(4.1, 1.0), xytext=(1.7, 1.0),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, connectionstyle="arc3,rad=-0.3"))
    ax.text(2.9, 1.32, "v$^{n+½}$ = v$^{n−½}$ + Δt$^n$ a$^n$", ha="center", color=ORANGE)
    ax.annotate("", xy=(5.3, 1.0), xytext=(2.9, 1.0),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, connectionstyle="arc3,rad=0.3"))
    ax.text(5.6, 1.32, "u$^{n+1}$ = u$^n$ + Δt$^{n+½}$ v$^{n+½}$", ha="left", color=BLUE)
    ax.text(4.1, -1.1, "a$^n$ = M$^{-1}$ (f$_{ext}$ − f$_{int}$)$^n$   (lumped mass: no system solved)", ha="center",
            color=DARK)
    _save(fig, "central_difference.png")


def explicit_loop():
    fig = _fig(7.6, 3.6)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    steps = [(1.5, 4.2, "Δt = f · min$_e$ (l$_e$ / c$_e$)\n(CFL, every step)"),
             (5.0, 4.2, "boundary conditions,\nimposed velocities, rigid bodies"),
             (8.5, 4.2, "contact, tie, cohesive\ninterfaces: nodal forces"),
             (8.5, 2.5, "elements (OpenMP colours):\nD = sym(∇v), W = skew(∇v)\nrotation (Hughes-Winget)"),
             (5.0, 2.5, "material update per point\nσ ← law(σ, D Δt, T, state)\n+ bulk viscosity q, hourglass"),
             (1.5, 2.5, "internal forces\nf$_{int}$ = Σ$_e$ ∫ Bᵀ σ dV\n(assembled)"),
             (1.5, 0.8, "a = (f$_{ext}$ − f$_{int}$) / m\nv$^{n+½}$, u$^{n+1}$"),
             (5.0, 0.8, "erosion, remeshing,\nphase-field (staggered)"),
             (8.5, 0.8, "outputs: frames, set\nhistories, energy, restart")]
    for x, y, t in steps:
        _box(ax, x, y, 3.0, 1.15, t)
    order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    for a, b in zip(order[:-1], order[1:]):
        (x1, y1, _), (x2, y2, _) = steps[a], steps[b]
        if y1 == y2:
            d = 1.5 if x2 > x1 else -1.5
            _arrow(ax, (x1 + d, y1), (x2 - d, y2))
        else:
            _arrow(ax, (x1, y1 - 0.58), (x2, y2 + 0.58))
    ax.annotate("", xy=(0.05, 4.2), xytext=(8.5, 0.2),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1, ls="--",
                                connectionstyle="angle,angleA=180,angleB=-90,rad=0"))
    ax.text(0.15, 0.08, "next step", color=GREY, fontsize=8)
    _save(fig, "explicit_loop.png")


def _iso(p):
    p = np.asarray(p, float)
    return np.c_[p[..., 0] - 0.55 * p[..., 1], p[..., 2] + 0.35 * p[..., 1]]


def elements():
    fig = _fig(7.8, 2.9)
    hexn = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    hidden = {(2, 3), (3, 0), (3, 7)}
    for k, (title, pts) in enumerate([("C3D8R: 1 point + hourglass", [[0.5, 0.5, 0.5]]),
                                      ("C3D8: 2 × 2 × 2 points (B-bar)",
                                       [[0.5 + s * 0.29, 0.5 + t * 0.29, 0.5 + u * 0.29]
                                        for s in (-1, 1) for t in (-1, 1) for u in (-1, 1)])]):
        ax = fig.add_axes([0.02 + 0.33 * k, 0.05, 0.3, 0.82]); ax.axis("off"); ax.set_aspect("equal")
        P = _iso(hexn)
        for a, b in edges:
            ax.plot(*P[[a, b]].T, color=DARK, lw=1.1, ls="--" if (a, b) in hidden else "-")
        ax.scatter(*P.T, s=18, color=DARK, zorder=3)
        for i, q in enumerate(P):
            ax.text(q[0] + 0.04, q[1] + 0.04, str(i + 1), fontsize=7, color=GREY)
        G = _iso(np.array(pts))
        ax.scatter(*G.T, s=28, color=RED, marker="x" if k else "o", zorder=4)
        ax.set_title(title, fontsize=9)
    ax = fig.add_axes([0.7, 0.05, 0.28, 0.82]); ax.axis("off"); ax.set_aspect("equal")
    tn = np.array([[0, 0, 0], [1, 0, 0], [0.35, 1, 0], [0.4, 0.35, 1]])
    P = _iso(tn)
    for a, b in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]:
        ax.plot(*P[[a, b]].T, color=DARK, lw=1.1, ls="--" if (a, b) == (2, 0) else "-")
    ax.scatter(*P.T, s=18, color=DARK, zorder=3)
    c = _iso(tn.mean(0)[None])[0]
    ax.scatter(*c, s=28, color=RED, zorder=4)
    ax.set_title("C3D4: constant strain", fontsize=9)
    _save(fig, "elements.png")


def hourglass():
    fig = _fig(7.6, 2.4)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    modes = [("rigid / uniform strain:\nseen by the single point", np.array([[0, 0], [1.15, 0], [1.15, 1], [0, 1]])),
             ("hourglass mode: x-pattern\n(+ − + −), zero strain at the centre",
              np.array([[0.15, 0], [0.85, 0], [1.15, 1], [-0.15, 1]])),
             ("bending: hourglass part +\nlinear part (needs control)", np.array([[0, 0], [1.1, 0], [0.9, 1], [0, 1]]))]
    for k, (t, q) in enumerate(modes):
        ax = fig.add_axes([0.02 + 0.33 * k, 0.05, 0.29, 0.7]); ax.axis("off"); ax.set_aspect("equal")
        ax.plot(*sq.T, color=GREY, lw=1, ls=":")
        qq = np.vstack([q, q[:1]])
        ax.plot(*qq.T, color=BLUE if k == 0 else (RED if k == 1 else ORANGE), lw=1.8)
        ax.scatter([qq[:4, 0].mean()], [qq[:4, 1].mean()], color=DARK, s=20, zorder=3)
        ax.set_xlim(-0.35, 1.35); ax.set_ylim(-0.15, 1.15)
        ax.set_title(t, fontsize=8.5)
    _save(fig, "hourglass.png")


def radial_return():
    fig = _fig(7.6, 3.1)
    ax = fig.add_axes([0.03, 0.06, 0.42, 0.88]); ax.set_aspect("equal"); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=BLUE, lw=1.6)
    ax.plot(1.15 * np.cos(th), 1.15 * np.sin(th), color=BLUE, lw=1, ls="--")
    o = np.array([0.0, 0.0]); s0 = np.array([0.42, 0.36]); tr = np.array([1.75, 1.2])
    s1 = tr / np.linalg.norm(tr) * 1.15
    ax.annotate("", xy=s0, xytext=o, arrowprops=dict(arrowstyle="-|>", color=GREY))
    ax.annotate("", xy=tr, xytext=s0, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.5))
    ax.annotate("", xy=s1, xytext=tr, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    ax.text(*(s0 + [-0.05, 0.08]), "s$^n$", ha="right")
    ax.text(*(tr + [0.03, 0.03]), "s$^{tr}$ = s$^n$ + 2G Δe", color=ORANGE)
    ax.text(*(s1 + [0.1, -0.2]), "s$^{n+1}$ (normal return)", color=RED, fontsize=8)
    ax.text(0.0, -0.75, "σ$_y$(ε$_p$)", color=BLUE, ha="center")
    ax.text(0.0, -1.38, "σ$_y$(ε$_p$ + Δγ)", color=BLUE, ha="center", fontsize=8)
    ax.set_xlim(-1.5, 2.3); ax.set_ylim(-1.5, 1.6)
    ax.text(-1.3, 1.35, "deviatoric plane", fontsize=8.5, color=DARK)
    ax2 = fig.add_axes([0.55, 0.15, 0.43, 0.72])
    g = np.linspace(0, 0.003, 100)
    q = 700 - 3 * 80e3 * g
    sy = 450 + 20000 * g
    ax2.plot(g * 1e3, q, color=ORANGE, label="q$^{tr}$ − 3G Δγ")
    ax2.plot(g * 1e3, sy, color=BLUE, label="σ$_y$(ε$_p$+Δγ, ε̇$_p$, T)")
    i = np.argmin(np.abs(q - sy))
    ax2.scatter([g[i] * 1e3], [q[i]], color=RED, zorder=3)
    ax2.set_xlabel("Δγ (×10$^{-3}$)"); ax2.set_ylabel("stress (MPa)")
    ax2.set_title("scalar equation: secured Newton", fontsize=9)
    ax2.legend(frameon=False, fontsize=8)
    _save(fig, "radial_return.png")


def hardening():
    fig = _fig(7.6, 3.0)
    ax = fig.add_axes([0.08, 0.15, 0.4, 0.75])
    e = np.linspace(0, 0.5, 300)
    ax.plot(e, 300 + 0 * e, color=GREY, label="perfect")
    ax.plot(e, 300 + 600 * e, color=BLUE, label="linear  σ$_0$ + H ε$_p$")
    ax.plot(e, 300 + 400 * e ** 0.3, color=ORANGE, label="Ludwik  A + B ε$_p^n$")
    ax.plot(e, 300 + 200 * (1 - np.exp(-12 * e)), color=GREEN, label="Voce  σ$_0$ + Q(1 − e$^{-bε_p}$)")
    ax.set_xlabel("plastic strain ε$_p$"); ax.set_ylabel("σ$_y$ (MPa)"); ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("analytical hardening laws", fontsize=9)
    ax2 = fig.add_axes([0.58, 0.15, 0.4, 0.75])
    te = np.array([0, 0.02, 0.05, 0.1, 0.2]); ts = np.array([300, 360, 400, 440, 480.0])
    b = np.polyfit(np.log(te[1:]), np.log(ts[1:]), 1)[0]
    ax2.plot(te, ts, "o-", color=BLUE, label="table (linear interpolation)")
    xx = np.linspace(0.2, 0.45, 50)
    ax2.plot(xx, 480 * (xx / 0.2) ** b, "--", color=RED, label=f"σ$_n$ (ε$_p$/ε$_n$)$^b$, b = {b:.3f}")
    ax2.set_xlabel("plastic strain ε$_p$"); ax2.legend(frameon=False, fontsize=7.5)
    ax2.set_title("piecewise linear + power-law trend", fontsize=9)
    _save(fig, "hardening.png")


def rate_temperature():
    fig = _fig(7.6, 3.0)
    ax = fig.add_axes([0.08, 0.15, 0.4, 0.75])
    x = np.logspace(-3, 5, 300)
    ax.semilogx(x, 1 + 0.02 * np.log(np.maximum(x, 1)), color=BLUE, label="Johnson-Cook  1 + C ln ε̇*")
    ax.semilogx(x, 1 + (x * 1 / 4e3) ** (1 / 5), color=ORANGE, label="Cowper-Symonds 1 + (ε̇/D)$^{1/p}$")
    ax.semilogx(x, np.maximum(x, 1e-3) ** 0.015, color=GREEN, label="power law (ε̇/ε̇$_0$)$^m$")
    ax.semilogx(x, 1 + 0.02 * np.log(np.maximum(x, 1)) + 0.1 * (x / 1e5) ** 0.5, color=PURPLE,
                label="JC + power  … + q ε̇*$^p$")
    ax.set_xlabel("ε̇$_p$ / ε̇$_0$"); ax.set_ylabel("rate factor R"); ax.legend(frameon=False, fontsize=7)
    ax2 = fig.add_axes([0.58, 0.15, 0.4, 0.75])
    T = np.linspace(293, 1700, 300); Ts = (T - 293) / (1700 - 293)
    ax2.plot(T, 1 - Ts ** 1.0, color=BLUE, label="Johnson-Cook  1 − T*$^m$")
    ax2.plot(T, (1 - Ts) ** 1.6, color=ORANGE, label="modified JC  (1 − T*)$^m$")
    x_ = T / 1700
    ax2.plot(T, 1 - x_ * np.exp(1.2 * (1 - 1 / x_)), color=GREEN, label="E(T)/E$_0$, θ* = 1.2")
    ax2.plot(T, (T / 293) ** -0.6, color=PURPLE, label="power  (T/T$_{ref}$)$^{-m}$")
    ax2.set_xlabel("temperature T (K)"); ax2.set_ylabel("thermal factor Θ"); ax2.legend(frameon=False, fontsize=7)
    ax2.set_ylim(0, 1.05)
    _save(fig, "rate_temperature.png")


def hyper_tabular():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cobra import materials as ml, eltest
    s = ml.default_material("elastomer"); s["rho"] = 1100.0
    s["elasticity"] = ml.default_module("elasticity", "tabular_hyper"); s["elasticity"]["params"]["K"] = 1e10
    fig = _fig(7.6, 3.0)
    ax = fig.add_axes([0.08, 0.15, 0.4, 0.75])
    tab = np.array(ml.DEFAULT_HYPER_TABLE)
    r = eltest.reference(s, "tension", 1.0, 293.0, np.log(4.6))
    lam = np.exp(r["x"])
    ax.plot(tab[:, 0], tab[:, 1] / 1e6, "o", color=BLUE, label="tabulated (tension)")
    ax.plot(lam - 1, r["y"] / lam / 1e6, color=BLUE, label="model, uniaxial")
    ax.axvline(tab[-1, 0], color=GREY, ls=":", lw=1)
    ax.text(tab[-1, 0] + 0.05, 0.3, "power trend →", color=GREY, fontsize=8)
    ax.set_xlabel("nominal strain λ − 1"); ax.set_ylabel("nominal stress T (MPa)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("master curve reproduced", fontsize=9)
    ax2 = fig.add_axes([0.58, 0.15, 0.4, 0.75])
    rs = eltest.reference(s, "shear", 1.0, 293.0, 2.0)
    rc = eltest.reference(s, "compression", 1.0, 293.0, 0.7)
    ax2.plot(rs["x"], rs["y"] / 1e6, color=GREEN, label="simple shear (predicted)")
    ax2.plot(rc["x"], -rc["y"] / 1e6, color=ORANGE, label="compression (predicted)")
    ax2.set_xlabel("strain (shear γ / log strain)"); ax2.set_ylabel("|stress| (MPa)")
    ax2.legend(frameon=False, fontsize=8); ax2.set_title("other loadings from W(Ī$_1$)", fontsize=9)
    _save(fig, "hyper_tabular.png")


def damage_evolution():
    fig = _fig(7.6, 2.9)
    ax = fig.add_axes([0.08, 0.15, 0.55, 0.75])
    e0, sy, E = 0.05, 400.0, 8000.0
    e = np.linspace(0, e0, 50)
    ax.plot(e, np.minimum(E * e, sy), color=DARK)
    ef = 0.2
    x = np.linspace(e0, ef, 200); u = (x - e0) / (ef - e0)
    for lab, D, col in [("linear", u, BLUE), ("exponential (α)", (1 - np.exp(-4 * u)) / (1 - np.exp(-4)), ORANGE),
                        ("inverse exponential", 1 - (1 - np.exp(-4 * (1 - u))) / (1 - np.exp(-4)), GREEN)]:
        ax.plot(x, sy * (1 - D), color=col, label=lab)
    ax.fill_between(x, 0, sy * (1 - x * 0 - u), color=BLUE, alpha=0.08)
    ax.axvline(e0, color=GREY, ls=":", lw=1); ax.text(e0, 420, " initiation\n (criterion met)", fontsize=8,
                                                      va="bottom")
    ax.text(0.13, 80, "area = G$_v$ (J/m³)", color=BLUE, fontsize=8)
    ax.set_xlabel("strain"); ax.set_ylabel("stress σ = (1 − D) σ$_{eff}$"); ax.legend(frameon=False, fontsize=8)
    ax2 = fig.add_axes([0.72, 0.15, 0.26, 0.75])
    st = np.linspace(-1, 1.2, 200)
    ax2.plot(st, 0.1 + 0.6 * np.exp(-1.5 * st), color=RED)
    ax2.set_ylim(0, 3.2); ax2.set_xlabel("triaxiality σ* = σ$_m$/σ$_{eq}$"); ax2.set_ylabel("ε$_f$")
    ax2.set_title("Johnson-Cook ε$_f$", fontsize=9)
    _save(fig, "damage_evolution.png")


def contact():
    fig = _fig(7.6, 2.8)
    ax = fig.add_axes([0.02, 0.05, 0.5, 0.88]); ax.axis("off"); ax.set_aspect("equal")
    for i in range(4):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (i, 0), 1, 1, fc="#eaf1fb", ec=BLUE))
    ax.text(2, -0.3, "master part (active elements)", ha="center", color=BLUE, fontsize=8)
    ax.scatter([1.6], [0.82], color=RED, zorder=3, s=30)
    ax.plot([1.6, 1.6], [0.82, 1.0], color=RED, lw=1.5)
    ax.annotate("", xy=(1.6, 1.45), xytext=(1.6, 1.0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6))
    ax.text(1.68, 1.22, "f$_n$ = k g  (penalty)\nor kinematic correction (hard)", fontsize=8, color=ORANGE)
    ax.text(0.1, 0.45, "slave node inside an element\n→ g = penetration depth", fontsize=8, color=RED)
    ax.annotate("", xy=(2.35, 0.92), xytext=(1.65, 0.92), arrowprops=dict(arrowstyle="-|>", color=GREEN))
    ax.text(2.4, 0.9, "|f$_t$| ≤ μ f$_n$", fontsize=8, color=GREEN, va="center")
    ax.set_xlim(-0.2, 4.6); ax.set_ylim(-0.5, 1.7)
    ax2 = fig.add_axes([0.6, 0.17, 0.38, 0.72])
    d = np.linspace(0, 1, 100)
    ax2.plot([0, 0.15, 1.0], [0, 1, 0], color=BLUE, lw=1.6)
    ax2.fill_between([0, 0.15, 1.0], 0, [0, 1, 0], color=BLUE, alpha=0.12)
    ax2.text(0.42, 0.25, "G$_c$", color=BLUE, fontsize=11)
    ax2.plot([0, 0.55], [0, 0.5294], color=GREY, ls="--", lw=1)
    ax2.scatter([0.55], [0.5294], color=GREY, s=12)
    ax2.text(0.6, 0.58, "damaged: unloading\nto the origin", fontsize=7.5, color=GREY)
    ax2.set_xlabel("separation δ"); ax2.set_ylabel("traction / t$^0$")
    ax2.set_title("cohesive interface: bilinear law", fontsize=9)
    del d
    _save(fig, "contact_cohesive.png")


def phase_field():
    fig = _fig(7.6, 2.8)
    ax = fig.add_axes([0.08, 0.17, 0.4, 0.72])
    x = np.linspace(-4, 4, 400)
    ax.plot(x, np.exp(-np.abs(x)), color=BLUE, label="AT2: d = e$^{-|x|/l}$")
    ax.plot(x, np.maximum(1 - np.abs(x) / 2, 0) ** 2, color=ORANGE, label="AT1: (1 − |x|/2l)²")
    ax.set_xlabel("x / l (distance to the crack)"); ax.set_ylabel("phase field d"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("regularised crack of width ~ l", fontsize=9)
    ax2 = fig.add_axes([0.58, 0.17, 0.4, 0.72])
    d = np.linspace(0, 1, 200)
    ax2.plot(d, (1 - d) ** 2, color=BLUE, label="g = (1 − d)²")
    a1 = 4.0
    ax2.plot(d, (1 - d) ** 2 / ((1 - d) ** 2 + a1 * d * (1 - 0.5 * d)), color=GREEN, label="PF-CZM rational g")
    ax2.set_xlabel("d"); ax2.set_ylabel("degradation g(d)"); ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("σ = g(d) σ$^+$ + σ$^-$", fontsize=9)
    _save(fig, "phase_field.png")


def sph_kernel():
    fig = _fig(7.6, 2.6)
    ax = fig.add_axes([0.08, 0.18, 0.4, 0.7])
    q = np.linspace(0, 2, 300)
    W = np.where(q < 1, 1 - 1.5 * q ** 2 + 0.75 * q ** 3, np.where(q < 2, 0.25 * (2 - q) ** 3, 0)) / np.pi
    dW = np.where(q < 1, -3 * q + 2.25 * q ** 2, np.where(q < 2, -0.75 * (2 - q) ** 2, 0)) / np.pi
    ax.plot(q, W, color=BLUE, label="W(q) (h$^3$ W)"); ax.plot(q, dW, color=ORANGE, label="dW/dq")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("q = r / h"); ax.legend(frameon=False, fontsize=8); ax.set_title("cubic spline kernel", fontsize=9)
    ax2 = fig.add_axes([0.55, 0.05, 0.43, 0.88]); ax2.axis("off"); ax2.set_aspect("equal")
    rng = np.random.default_rng(3)
    P = np.array([[i + 0.5, j + 0.5] for i in range(7) for j in range(5)], float) + 0.06 * rng.standard_normal((35, 2))
    c = np.array([3.5, 2.5])
    r = np.linalg.norm(P - c, axis=1)
    ax2.scatter(*P.T, s=25, c=np.where(r < 2, BLUE, GREY))
    ax2.scatter(*c, s=45, color=RED, zorder=3)
    from matplotlib.patches import Circle
    ax2.add_patch(Circle(c, 2.0, fill=False, ec=RED, ls="--"))
    ax2.text(c[0] + 0.15, c[1] + 0.15, "i", color=RED)
    ax2.text(5.7, 4.9, "support 2h:\nneighbours j", fontsize=8, color=RED)
    _save(fig, "sph_kernel.png")


def xy_interp():
    fig = _fig(7.6, 2.5)
    ax = fig.add_axes([0.08, 0.2, 0.4, 0.7])
    ty = np.linspace(0, 1, 6); tx = np.linspace(0, 1, 30)
    ax.plot(tx, np.sin(3 * tx), ".-", color=ORANGE, ms=3, label="X source (fine: energy / set output)")
    ax.plot(ty, np.sin(3 * ty), "s", color=BLUE, ms=6, label="X interpolated at the times of Y")
    ax.set_xlabel("time"); ax.legend(frameon=False, fontsize=7.5)
    ax2 = fig.add_axes([0.58, 0.2, 0.4, 0.7])
    u = np.linspace(0, 1, 50)
    ax2.plot(u, 1 - (1 - u) ** 3 - 0.9 * np.maximum(u - 0.7, 0) ** 0.5, color=BLUE)
    ax2.set_xlabel("X: e.g. U3 mean on a node set"); ax2.set_ylabel("Y: e.g. S33 sum ×(−1)")
    ax2.set_title("X/Y curve", fontsize=9)
    _save(fig, "xy_interp.png")


def eos():
    fig = _fig(7.6, 2.6)
    ax = fig.add_axes([0.08, 0.18, 0.4, 0.72])
    mu = np.linspace(-0.1, 0.35, 200)
    K = 140
    ax.plot(mu, K * mu + 280 * np.maximum(mu, 0) ** 2 + 350 * np.maximum(mu, 0) ** 3, color=BLUE,
            label="polynomial K$_1$μ + K$_2$μ² + K$_3$μ³")
    ax.plot(mu, K * mu, color=GREY, ls="--", label="linear (bulk modulus)")
    ax.set_xlabel("μ = ρ/ρ$_0$ − 1"); ax.set_ylabel("pressure p (GPa)"); ax.legend(frameon=False, fontsize=7.5)
    ax2 = fig.add_axes([0.58, 0.18, 0.4, 0.72])
    up = np.linspace(0, 2, 50)
    ax2.plot(up, 3.94 + 1.49 * up, color=ORANGE)
    ax2.set_xlabel("particle velocity u$_p$ (km/s)"); ax2.set_ylabel("U$_s$ (km/s)")
    ax2.set_title("Mie-Grüneisen: U$_s$ = c$_0$ + s u$_p$", fontsize=9)
    _save(fig, "eos.png")


def main():
    for f in (central_difference, explicit_loop, elements, hourglass, radial_return, hardening, rate_temperature,
              hyper_tabular, damage_evolution, contact, phase_field, sph_kernel, xy_interp, eos):
        f()
        print("written", f.__name__)


if __name__ == "__main__":
    main()

"""Taylor bar example: an OFHC copper cylinder fired at a rigid wall.

"Cu-D" case of Johnson & Cook (1983): L0 = 25.4 mm, D0 = 7.62 mm, V0 = 190 m/s, T0 = 298 K.
Quarter-cylinder model (symmetry planes x = 0 and y = 0), smooth rigid wall at z = 0
(zero normal velocity on the impact face). Prints the final length / foot diameter ratios,
the energy balance and optionally writes a ParaView (.pvd) series.

Usage:

    python examples/taylor_bar.py --elem C3D8R --refine 1 --threads 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from cobra import Model, Control, JohnsonCook, meshgen  # noqa: E402

# OFHC copper, Johnson-Cook parameters (1983)
COPPER = JohnsonCook(E=124e9, nu=0.34, rho=8960.0,
                     A=90e6, B=292e6, n=0.31, C=0.025, epsdot0=1.0, m=1.09,
                     Tref=298.0, Tmelt=1356.0, Cp=383.0, chi=0.9)

L0, R0, V0 = 25.4e-3, 3.81e-3, 190.0


def build(elem: str, refine: int) -> Model:
    """Builds the quarter-cylinder model.

    elem: "C3D8R" (hexahedra) or "C3D4" (each hexahedron split into 24 tetrahedra);
    refine: mesh refinement factor (multiplies the number of divisions in every direction).
    """
    nodes, conn = meshgen.quarter_cylinder_hex(R0, L0, n_core=4 * refine, n_ring=4 * refine, n_z=50 * refine)
    if elem == "C3D4":
        nodes, conn = meshgen.hex_to_tet24(nodes, conn)
    m = Model(nodes)
    m.add_material("copper", COPPER)
    m.add_block(elem, conn, "copper")
    m.set_initial_velocity([0.0, 0.0, -V0])
    eps = 1e-9
    m.fix_velocity(m.nodes_where(lambda x, y, z: x < eps), "x")   # symmetry
    m.fix_velocity(m.nodes_where(lambda x, y, z: y < eps), "y")   # symmetry
    m.fix_velocity(m.nodes_where(lambda x, y, z: z < eps), "z")   # smooth rigid wall
    return m


def main():
    """Parses the command line, runs the simulation and prints the comparison quantities."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--elem", default="C3D8R", choices=["C3D8R", "C3D4"])
    ap.add_argument("--refine", type=int, default=1)
    ap.add_argument("--t-end", type=float, default=80e-6)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-vtk", action="store_true")
    args = ap.parse_args()

    m = build(args.elem, args.refine)
    out = Path(args.out or f"runs/taylor_{args.elem}_r{args.refine}")
    print(f"Taylor {args.elem}: {m.nnode} nodes, {sum(b.conn.shape[0] for b in m.blocks)} elements -> {out}")
    res = m.run(out, Control(t_end=args.t_end, n_frames=40), threads=args.threads)

    fr = res.frame(-1)
    x = res.nodes + fr.u
    r = np.hypot(x[:, 0], x[:, 1])
    on_axis = np.hypot(res.nodes[:, 0], res.nodes[:, 1]) < 1e-9
    top = on_axis & (res.nodes[:, 2] > L0 - 1e-9)
    L_f = x[top, 2].max()
    D_f = 2 * r[res.nodes[:, 2] < 1e-9].max()
    h = res.history
    drift = (h["total"][-1] - h["total"][0]) / h["total"][0]
    print("\nResults at t = %.1f us" % (fr.time * 1e6))
    print(f"  final length       L/L0 = {L_f / L0:.3f}   (L = {L_f * 1e3:.2f} mm)")
    print(f"  foot diameter      D/D0 = {D_f / (2 * R0):.3f}   (D = {D_f * 1e3:.2f} mm)")
    print(f"  PEEQ max = {fr.peeq.max():.3f}   T max = {fr.temperature.max():.0f} K")
    print(f"  residual kinetic energy = {100 * h['kinetic'][-1] / h['kinetic'][0]:.2f} %;"
          f" hourglass / internal = {100 * h['hourglass'][-1] / h['internal'][-1]:.2f} %;"
          f" energy balance drift = {100 * drift:.2f} %")
    if not args.no_vtk:
        pvd = res.to_vtk()
        print(f"  ParaView: {pvd}")


if __name__ == "__main__":
    main()

"""
FEA Structural Analysis — Main Entry Point
==========================================
Run a cantilever plate problem and display results.

Usage:
    python main.py
    python main.py --E 200e9 --nu 0.3 --force 50000 --plot
"""

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from mesh import generate_mesh, apply_cantilever_bc
from solver import FEASolver, Material


def parse_args():
    p = argparse.ArgumentParser(description="2D FEA Structural Solver")
    p.add_argument("--E",       type=float, default=200e9,  help="Young's modulus [Pa]")
    p.add_argument("--nu",      type=float, default=0.3,    help="Poisson's ratio")
    p.add_argument("--t",       type=float, default=0.01,   help="Thickness [m]")
    p.add_argument("--width",   type=float, default=1.0,    help="Plate width [m]")
    p.add_argument("--height",  type=float, default=0.5,    help="Plate height [m]")
    p.add_argument("--nx",      type=int,   default=20,     help="Elements in x")
    p.add_argument("--ny",      type=int,   default=10,     help="Elements in y")
    p.add_argument("--force",   type=float, default=50_000, help="Applied force [N]")
    p.add_argument("--plot",    action="store_true",        help="Show plots")
    return p.parse_args()


def plot_results(mesh, u, von_mises, scale=100.0):
    """Plot deformed mesh and von Mises stress contour."""
    nodes = mesh.nodes
    elements = mesh.elements

    u_x = u[0::2]
    u_y = u[1::2]
    deformed = nodes + scale * np.column_stack([u_x, u_y])

    triang_orig = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elements)
    triang_def  = mtri.Triangulation(deformed[:, 0], deformed[:, 1], elements)

    # Interpolate element stresses to nodes (simple averaging)
    node_stress = np.zeros(len(nodes))
    counts = np.zeros(len(nodes))
    for i, elem in enumerate(elements):
        node_stress[elem] += von_mises[i]
        counts[elem] += 1
    node_stress /= np.maximum(counts, 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FEA — Cantilever Plate (Plane Stress)", fontsize=13)

    # Deformed mesh
    ax = axes[0]
    ax.triplot(triang_orig, color="lightgrey", lw=0.4, label="Original")
    ax.triplot(triang_def,  color="steelblue", lw=0.5, label=f"Deformed (×{scale:.0f})")
    ax.set_title("Deformed Shape")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # von Mises stress
    ax = axes[1]
    tc = ax.tripcolor(triang_def, node_stress / 1e6, cmap="plasma", shading="gouraud")
    plt.colorbar(tc, ax=ax, label="von Mises stress [MPa]")
    ax.set_title("von Mises Stress")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    plt.tight_layout()
    plt.savefig("results/fea_results.png", dpi=150)
    print("Plot saved to results/fea_results.png")
    plt.show()


def main():
    args = parse_args()

    print("=" * 50)
    print("  2D FEA Structural Solver")
    print("=" * 50)
    print(f"  Material : E = {args.E/1e9:.1f} GPa, ν = {args.nu}")
    print(f"  Domain   : {args.width} m × {args.height} m")
    print(f"  Mesh     : {args.nx} × {args.ny} ({2*args.nx*args.ny} elements)")
    print(f"  Load     : {args.force/1e3:.1f} kN (tip shear)")
    print()

    # Build model
    material = Material(E=args.E, nu=args.nu, thickness=args.t)
    mesh = generate_mesh(args.width, args.height, args.nx, args.ny)
    bc = apply_cantilever_bc(mesh, force=args.force)

    print(f"  DOFs     : {2 * len(mesh.nodes)}")

    # Solve
    t0 = time.perf_counter()
    solver = FEASolver(mesh, material, bc)
    u, von_mises = solver.solve()
    elapsed = time.perf_counter() - t0

    # Results summary
    u_max = np.max(np.abs(u)) * 1e3
    s_max = np.max(von_mises) / 1e6
    u_tip = u[1::2][np.argmax(mesh.nodes[:, 0])] * 1e3

    print(f"\n  ✓ Solved in {elapsed:.3f} s")
    print(f"  Max displacement  : {u_max:.4f} mm")
    print(f"  Tip deflection    : {u_tip:.4f} mm")
    print(f"  Max von Mises     : {s_max:.2f} MPa")

    import os
    os.makedirs("results", exist_ok=True)
    np.save("results/displacements.npy", u)
    np.save("results/von_mises.npy", von_mises)

    if args.plot:
        plot_results(mesh, u, von_mises)


if __name__ == "__main__":
    main()

"""
CFD Pipe Flow Simulator
=======================
Solves 2D incompressible Navier-Stokes equations in a rectangular channel
using the finite difference method (staggered grid, pressure-velocity coupling
via the Chorin projection / fractional step method).

Physics
-------
Continuity:  ∇·u = 0
Momentum:    ∂u/∂t + (u·∇)u = -∇p/ρ + ν∇²u

Method
------
1. Advection-diffusion step (explicit, forward Euler)
2. Pressure Poisson equation (iterative Jacobi solver)
3. Velocity correction for divergence-free field

Author: Portfolio Project
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FlowConfig:
    """Configuration for the pipe flow simulation."""
    # Domain
    L: float = 2.0          # channel length [m]
    H: float = 0.5          # channel height [m]
    nx: int  = 80           # grid points in x
    ny: int  = 20           # grid points in y

    # Fluid
    rho: float = 1.0        # density [kg/m³] (normalised)
    nu:  float = 0.01       # kinematic viscosity [m²/s]

    # Boundary
    U_in: float = 1.0       # inlet velocity [m/s]

    # Solver
    dt: float   = 0.001     # time step [s]
    n_steps: int = 500      # number of time steps
    p_tol: float = 1e-4     # pressure solver tolerance
    p_max_iter: int = 50    # max Poisson iterations

    @property
    def Re(self) -> float:
        """Reynolds number based on channel height."""
        return self.U_in * self.H / self.nu

    @property
    def dx(self) -> float:
        return self.L / self.nx

    @property
    def dy(self) -> float:
        return self.H / self.ny


class PipeFlowSolver:
    """
    2D incompressible Navier-Stokes solver for channel/pipe flow.

    Example
    -------
    >>> cfg = FlowConfig(Re=100, n_steps=1000)
    >>> solver = PipeFlowSolver(cfg)
    >>> u, v, p = solver.run()
    """

    def __init__(self, cfg: FlowConfig):
        self.cfg = cfg
        nx, ny = cfg.nx, cfg.ny

        # Velocity and pressure fields
        self.u = np.zeros((ny + 2, nx + 2))   # x-velocity (+ghost cells)
        self.v = np.zeros((ny + 2, nx + 2))   # y-velocity
        self.p = np.zeros((ny + 2, nx + 2))   # pressure

        # Apply parabolic inlet profile: u(y) = 6 * U_in * y/H * (1 - y/H)
        y = np.linspace(0, cfg.H, ny + 2)
        self.u_inlet = 6 * cfg.U_in * y / cfg.H * (1 - y / cfg.H)
        self.u[:, 0] = self.u_inlet
        self.u[:, 1] = self.u_inlet

    def _apply_boundary_conditions(self):
        cfg = self.cfg
        # Inlet (left): parabolic profile
        self.u[:, 0] = self.u_inlet
        self.u[:, 1] = self.u_inlet
        self.v[:, 0] = 0.0

        # Outlet (right): zero-gradient (Neumann)
        self.u[:, -1] = self.u[:, -2]
        self.v[:, -1] = self.v[:, -2]
        self.p[:, -1] = 0.0           # reference pressure

        # Top and bottom walls: no-slip
        self.u[0,  :] = -self.u[1,  :]   # ghost cell reflection
        self.u[-1, :] = -self.u[-2, :]
        self.v[0,  :] = 0.0
        self.v[-1, :] = 0.0

    def _momentum_step(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute intermediate velocity (without pressure gradient)."""
        u, v = self.u, self.v
        dx, dy = self.cfg.dx, self.cfg.dy
        dt, nu = self.cfg.dt, self.cfg.nu

        i = slice(1, -1)   # interior indices

        # Advection terms (upwind)
        du_dx = np.where(u[i, i] > 0,
                         (u[i, i] - u[i, :-2]) / dx,
                         (u[i, 2:] - u[i, i])  / dx)
        du_dy = np.where(v[i, i] > 0,
                         (u[i, i] - u[:-2, i]) / dy,
                         (u[2:, i] - u[i, i])  / dy)

        # Diffusion terms (central)
        d2u_dx2 = (u[i, 2:] - 2*u[i, i] + u[i, :-2]) / dx**2
        d2u_dy2 = (u[2:, i] - 2*u[i, i] + u[:-2, i]) / dy**2

        u_star = u[i, i] + dt * (
            -u[i, i] * du_dx - v[i, i] * du_dy + nu * (d2u_dx2 + d2u_dy2)
        )

        # Same for v-momentum
        dv_dx = np.where(u[i, i] > 0,
                         (v[i, i] - v[i, :-2]) / dx,
                         (v[i, 2:] - v[i, i])  / dx)
        dv_dy = np.where(v[i, i] > 0,
                         (v[i, i] - v[:-2, i]) / dy,
                         (v[2:, i] - v[i, i])  / dy)

        d2v_dx2 = (v[i, 2:] - 2*v[i, i] + v[i, :-2]) / dx**2
        d2v_dy2 = (v[2:, i] - 2*v[i, i] + v[:-2, i]) / dy**2

        v_star = v[i, i] + dt * (
            -u[i, i] * dv_dx - v[i, i] * dv_dy + nu * (d2v_dx2 + d2v_dy2)
        )

        return u_star, v_star

    def _pressure_poisson(self, u_star: np.ndarray, v_star: np.ndarray):
        """Solve pressure Poisson equation: ∇²p = (ρ/dt) * ∇·u*"""
        dx, dy = self.cfg.dx, self.cfg.dy
        dt, rho = self.cfg.dt, self.cfg.rho
        i = slice(1, -1)

        div = (u_star[:, 1:] - u_star[:, :-1]) / dx \
            + (v_star[1:, :] - v_star[:-1, :]) / dy
        rhs = (rho / dt) * div

        p = self.p.copy()
        for _ in range(self.cfg.p_max_iter):
            p_old = p.copy()
            p[i, i] = (
                (p[i, 2:] + p[i, :-2]) * dy**2 +
                (p[2:, i] + p[:-2, i]) * dx**2 -
                rhs * dx**2 * dy**2
            ) / (2 * (dx**2 + dy**2))

            # Neumann BC on walls
            p[:, 0]  = p[:, 1]
            p[0, :]  = p[1, :]
            p[-1, :] = p[-2, :]

            if np.max(np.abs(p - p_old)) < self.cfg.p_tol:
                break

        self.p = p

    def _velocity_correction(self, u_star: np.ndarray, v_star: np.ndarray):
        """Correct velocity using pressure gradient."""
        dx, dy = self.cfg.dx, self.cfg.dy
        dt, rho = self.cfg.dt, self.cfg.rho
        i = slice(1, -1)

        self.u[i, i] = u_star - (dt / rho) * (self.p[i, 2:] - self.p[i, :-2]) / (2*dx)
        self.v[i, i] = v_star - (dt / rho) * (self.p[2:, i] - self.p[:-2, i]) / (2*dy)

    def run(self, verbose: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run the time-stepping loop.

        Returns
        -------
        u, v, p : final velocity and pressure fields
        """
        cfg = self.cfg
        print(f"CFD Pipe Flow | Re = {cfg.Re:.1f} | {cfg.n_steps} steps")
        print(f"Grid: {cfg.nx} × {cfg.ny} | dt = {cfg.dt}")

        for step in range(cfg.n_steps):
            self._apply_boundary_conditions()
            u_star, v_star = self._momentum_step()
            self._pressure_poisson(u_star, v_star)
            self._velocity_correction(u_star, v_star)

            if verbose and (step + 1) % 100 == 0:
                u_max = np.max(np.abs(self.u))
                print(f"  Step {step+1:4d}/{cfg.n_steps} | u_max = {u_max:.4f}")

        print("  ✓ Simulation complete")
        return self.u, self.v, self.p


def plot_flow_field(solver: PipeFlowSolver):
    """Visualise velocity magnitude and pressure."""
    cfg = solver.cfg
    u, v, p = solver.u, solver.v, solver.p

    x = np.linspace(0, cfg.L, cfg.nx + 2)
    y = np.linspace(0, cfg.H, cfg.ny + 2)
    X, Y = np.meshgrid(x, y)

    speed = np.sqrt(u**2 + v**2)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    fig.suptitle(f"2D Pipe Flow | Re = {cfg.Re:.0f}", fontsize=13)

    ax = axes[0]
    c = ax.contourf(X, Y, speed, levels=20, cmap="viridis")
    plt.colorbar(c, ax=ax, label="|u| [m/s]")
    skip = 4
    ax.quiver(X[::skip, ::skip], Y[::skip, ::skip],
              u[::skip, ::skip], v[::skip, ::skip],
              scale=10, width=0.002, color="white", alpha=0.6)
    ax.set_title("Velocity Magnitude + Vectors")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_aspect("equal")

    ax = axes[1]
    c2 = ax.contourf(X, Y, p, levels=20, cmap="RdBu_r")
    plt.colorbar(c2, ax=ax, label="Pressure [Pa]")
    ax.set_title("Pressure Field")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("results/cfd_flow_field.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    import os; os.makedirs("results", exist_ok=True)
    cfg = FlowConfig(nx=80, ny=20, nu=0.01, n_steps=500)
    solver = PipeFlowSolver(cfg)
    u, v, p = solver.run()
    plot_flow_field(solver)

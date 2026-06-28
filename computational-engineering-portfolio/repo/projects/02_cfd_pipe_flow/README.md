# Project 02 — CFD Pipe Flow Simulator

A 2D incompressible Navier-Stokes solver for channel flow using the finite difference method and the Chorin fractional step (projection) method.

## Physics

Solves:
- **Continuity**: ∇·u = 0
- **Momentum**: ∂u/∂t + (u·∇)u = −∇p/ρ + ν∇²u

**Numerical scheme:**
1. Advection-diffusion step (upwind advection, explicit Euler)
2. Pressure Poisson solve (Jacobi iteration)
3. Velocity correction (ensure divergence-free field)

## Usage

```bash
cd projects/02_cfd_pipe_flow
python cfd_solver.py
```

Or import and configure:

```python
from cfd_solver import FlowConfig, PipeFlowSolver

cfg = FlowConfig(
    L=3.0, H=0.5,
    nx=120, ny=24,
    nu=0.005,        # Re ≈ 100
    n_steps=1000,
)
solver = PipeFlowSolver(cfg)
u, v, p = solver.run()
```

## Key Results

| Re   | Flow type       | Max velocity |
|------|-----------------|-------------|
| 50   | Laminar         | ~1.5 U_in   |
| 100  | Laminar         | ~1.5 U_in   |
| 500  | Transitional    | Unsteady    |

## Files

```
02_cfd_pipe_flow/
├── cfd_solver.py    # Full solver + visualisation
├── results/         # Output plots (gitignored)
└── README.md
```

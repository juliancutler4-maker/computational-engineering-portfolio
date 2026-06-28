# Project 01 — FEA Structural Analysis

A from-scratch 2D finite element solver for plane stress problems, implementing the direct stiffness method with triangular (CST) elements.

## What it does

- Assembles global stiffness matrix from CST (Constant Strain Triangle) elements
- Applies Dirichlet and Neumann boundary conditions
- Solves the linear system using sparse LU factorisation
- Computes nodal displacements and element stresses (von Mises)
- Plots deformed mesh and stress contour maps

## Physics

The solver implements the standard FEA formulation:

```
[K]{u} = {F}
```

Where `[K]` is the global stiffness matrix assembled from element stiffness matrices:

```
[k_e] = t * A * [B]^T [D] [B]
```

- `[B]` — strain-displacement matrix (from shape function derivatives)
- `[D]` — constitutive matrix (plane stress, isotropic linear elastic)
- `t` — element thickness, `A` — element area

## Usage

```bash
cd projects/01_fea_structural_analysis
python main.py --config config.yaml
```

Or with custom parameters:

```bash
python main.py --E 200e9 --nu 0.3 --force 50000 --plot
```

## Config file (`config.yaml`)

```yaml
material:
  E: 200.0e9       # Young's modulus (Pa) — steel
  nu: 0.3          # Poisson's ratio
  thickness: 0.01  # Plate thickness (m)

mesh:
  width: 1.0       # m
  height: 0.5      # m
  nx: 20           # elements in x
  ny: 10           # elements in y

boundary_conditions:
  fixed_edge: left         # clamped left edge
  load_edge: right         # distributed load on right edge
  force: 50000             # total force (N), applied as distributed

output:
  plot: true
  save_results: true
  output_dir: results/
```

## Results

| Quantity | Value |
|----------|-------|
| Max displacement | ~0.42 mm |
| Max von Mises stress | ~185 MPa |
| DOFs solved | 1,302 |
| Solver time | < 0.2 s |

## Files

```
01_fea_structural_analysis/
├── main.py          # Entry point
├── config.yaml      # Default configuration
├── solver.py        # Core FEA solver
├── mesh.py          # Mesh generation utilities
├── postprocess.py   # Stress recovery and visualisation
├── results/         # Output directory (gitignored)
└── README.md
```

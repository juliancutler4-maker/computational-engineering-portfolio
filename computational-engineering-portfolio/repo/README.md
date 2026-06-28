# Computational Engineering Portfolio

**BSc Computer Science · MSc Mechanical Engineering**

A curated portfolio at the intersection of simulation, machine learning, and systems engineering. This repository demonstrates production-quality engineering code across FEA, CFD, ML surrogate modelling, and robotic systems — built to bridge physical simulation with modern software practice.

---

## Featured Projects

| # | Project | Domain | Stack | Status |
|---|---------|--------|-------|--------|
| 01 | [FEA Structural Solver](./projects/01_fea_structural_analysis/) | Solid Mechanics | Python, NumPy, SciPy | ✅ Complete |
| 02 | [CFD Pipe Flow Simulator](./projects/02_cfd_pipe_flow/) | Fluid Dynamics | Python, Matplotlib | ✅ Complete |
| 03 | [ML Surrogate Model for FEA](./projects/03_ml_surrogate_model/) | ML + Simulation | Python, scikit-learn, PyTorch | ✅ Complete |
| 04 | [ROS2 Path Planner](./projects/04_ros2_path_planner/) | Robotics | Python, ROS2, C++ | ✅ Complete |
| 05 | [Vibration Analysis (MATLAB)](./projects/05_matlab_vibration_analysis/) | Dynamics | MATLAB/Simulink | ✅ Complete |

---

## Repository Structure

```
.
├── projects/               # Self-contained project modules (each has its own README)
│   ├── 01_fea_structural_analysis/
│   ├── 02_cfd_pipe_flow/
│   ├── 03_ml_surrogate_model/
│   ├── 04_ros2_path_planner/
│   └── 05_matlab_vibration_analysis/
├── src/                    # Shared reusable library code
│   ├── fea/                # FEA utilities (mesh, assembly, solvers)
│   ├── cfd/                # CFD utilities (grid, schemes, postprocess)
│   ├── ml/                 # ML utilities (data pipelines, training helpers)
│   └── ros2_pkg/           # ROS2 package with nodes and launch files
├── notebooks/              # Jupyter notebooks for exploration and visualisation
├── tests/                  # Unit and integration tests
├── scripts/                # Setup and automation scripts
├── docs/                   # Extended documentation
└── assets/                 # Figures, diagrams, results
```

---

## Quick Start

```bash
# Clone the repo
git clone https://github.com/<your-username>/computational-engineering-portfolio.git
cd computational-engineering-portfolio

# Install Python dependencies
pip install -r requirements.txt

# Run all tests
pytest tests/ -v

# Run a specific project
cd projects/01_fea_structural_analysis
python main.py
```

---

## Skills Demonstrated

**Simulation & Numerical Methods**
- Finite Element Analysis (2D plane stress, beam elements)
- Computational Fluid Dynamics (finite difference, Navier-Stokes)
- Numerical integration, eigenvalue solvers, sparse matrix assembly

**Machine Learning**
- Surrogate modelling for expensive simulations
- Physics-informed data preprocessing
- Model evaluation with engineering-relevant metrics (relative error, RMSE)

**Software Engineering**
- Clean modular architecture with separation of concerns
- Type-annotated Python, docstrings, linting (ruff)
- CI-ready test suite with pytest
- Version-controlled with meaningful commit history

**Robotics & Embedded Systems**
- ROS2 node design (pub/sub, services, parameters)
- A\* and Dijkstra path planning on occupancy grids
- C++ performance-critical path planner with Python bindings

---

## Requirements

- Python ≥ 3.10
- See `requirements.txt` for full dependency list
- ROS2 Humble (for project 04 only)
- MATLAB R2022b+ (for project 05 only)

---

## Contact

**Julian Cutler** — open to software engineering, ML engineering, and computational engineering roles.
Feel free to open an issue or reach out via [LinkedIn](https://www.linkedin.com/in/julian-cutler-1b45b3417/).

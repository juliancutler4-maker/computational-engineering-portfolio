#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup.sh — Initialise the repo, install dependencies, run tests
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
# ─────────────────────────────────────────────────────────────────────────────

set -e

BOLD="\033[1m"
GREEN="\033[32m"
CYAN="\033[36m"
RESET="\033[0m"

echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════════╗${RESET}"
echo -e "${BOLD}${CYAN}║  Computational Engineering Portfolio Setup   ║${RESET}"
echo -e "${BOLD}${CYAN}╚══════════════════════════════════════════════╝${RESET}"
echo ""

# ── 1. Git init ───────────────────────────────────────────────────────────────
if [ ! -d ".git" ]; then
  echo -e "${BOLD}Initialising git repository...${RESET}"
  git init
  git add .
  git commit -m "feat: initial portfolio commit

- Project 01: 2D FEA structural solver (CST elements, plane stress)
- Project 02: CFD pipe flow simulator (Navier-Stokes, projection method)
- Project 03: ML surrogate model for FEA (neural network, PyTorch)
- Project 04: ROS2 A* path planner node
- Project 05: MATLAB multi-DOF vibration analysis
- CI/CD workflow with GitHub Actions
- Full pytest test suite"
  echo -e "${GREEN}✓ Git repository initialised with initial commit${RESET}"
else
  echo -e "${GREEN}✓ Git repository already exists${RESET}"
fi

# ── 2. Python environment ────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Setting up Python environment...${RESET}"

if command -v python3 &>/dev/null; then
  PYTHON=python3
elif command -v python &>/dev/null; then
  PYTHON=python
else
  echo "ERROR: Python not found. Please install Python ≥ 3.10"
  exit 1
fi

$PYTHON -m venv .venv
source .venv/bin/activate

pip install --quiet --upgrade pip
pip install --quiet numpy scipy matplotlib pandas scikit-learn
pip install --quiet pytest pytest-cov ruff tqdm pyyaml
echo -e "${GREEN}✓ Core dependencies installed (PyTorch optional — run: pip install torch)${RESET}"

# ── 3. Create results directories ────────────────────────────────────────────
echo ""
echo -e "${BOLD}Creating output directories...${RESET}"
for dir in \
  projects/01_fea_structural_analysis/results \
  projects/02_cfd_pipe_flow/results \
  projects/03_ml_surrogate_model/models \
  projects/05_matlab_vibration_analysis/results; do
  mkdir -p "$dir"
  touch "$dir/.gitkeep"
done
echo -e "${GREEN}✓ Results directories created${RESET}"

# ── 4. Run tests ──────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Running test suite...${RESET}"
python -m pytest tests/ -v --tb=short 2>&1 | tail -20
echo ""

# ── 5. Summary ────────────────────────────────────────────────────────────────
echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${BOLD}${GREEN}  Setup complete! Next steps:${RESET}"
echo ""
echo -e "  1. Update ${BOLD}README.md${RESET} with your name and LinkedIn"
echo -e "  2. Create a GitHub repo and push:"
echo -e "     ${CYAN}git remote add origin https://github.com/<your-username>/<repo-name>.git${RESET}"
echo -e "     ${CYAN}git push -u origin main${RESET}"
echo -e "  3. Run a project:"
echo -e "     ${CYAN}cd projects/01_fea_structural_analysis && python main.py --plot${RESET}"
echo -e "  4. Install optional deps for ML project:"
echo -e "     ${CYAN}pip install torch torchvision${RESET}"
echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"

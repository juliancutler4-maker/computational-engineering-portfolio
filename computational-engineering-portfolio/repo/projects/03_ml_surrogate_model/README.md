# Project 03 — ML Surrogate Model for FEA

A neural network surrogate that learns to predict FEA outputs (max displacement, peak von Mises stress) from design parameters — enabling ~1000× speedup for design optimisation loops.

## Motivation

Full FEA on a fine mesh can take seconds to minutes per evaluation. When running design-of-experiments or gradient-free optimisation (hundreds of evaluations), a trained surrogate reduces total compute from hours to seconds.

## Architecture

```
Input (7): [E, ν, L, H, F, nx, ny]
    │
    ├── Linear(7 → 64) → BatchNorm → ReLU → Dropout(0.1)
    ├── Linear(64 → 128) → BatchNorm → ReLU → Dropout(0.1)
    ├── Linear(128 → 64) → BatchNorm → ReLU → Dropout(0.1)
    │
Output (2): [max_displacement, max_von_mises_stress]
```

## Results

| Metric | Displacement | Stress |
|--------|-------------|--------|
| R²     | > 0.99      | > 0.98 |
| MAPE   | < 3%        | < 5%   |

## Usage

```bash
cd projects/03_ml_surrogate_model
pip install torch scikit-learn
python surrogate.py
```

For inference only:

```python
import torch, numpy as np
from sklearn.preprocessing import StandardScaler
from surrogate import SurrogateNet

model = SurrogateNet()
model.load_state_dict(torch.load("models/surrogate.pt"))
model.eval()

# Design point: E=200GPa, nu=0.3, L=1m, H=0.5m, F=50kN, nx=20, ny=10
x = np.array([[200e9, 0.3, 1.0, 0.5, 50000, 20, 10]], dtype=np.float32)
# (remember to apply the same StandardScaler used during training)
with torch.no_grad():
    y_pred = model(torch.from_numpy(x))
print(y_pred)   # [displacement_m, stress_Pa]
```

## Files

```
03_ml_surrogate_model/
├── surrogate.py       # Dataset generation, model, training
├── models/            # Saved model weights (gitignored)
└── README.md
```

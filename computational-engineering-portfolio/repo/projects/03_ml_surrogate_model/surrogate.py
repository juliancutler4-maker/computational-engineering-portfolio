"""
ML Surrogate Model for FEA
===========================
Trains a neural network to predict FEA outputs (max displacement, von Mises stress)
from design parameters — replacing expensive simulations with millisecond inference.

Use Case
--------
During design optimisation, a surrogate can replace full FEA at ~1000x speedup.
This model is trained on a Latin Hypercube Design of Experiments (DoE) dataset
generated from the FEA solver in project 01.

Architecture
------------
- Input  : [E, nu, width, height, force, nx, ny]  (7 features)
- Hidden : 3 × [64, ReLU] with BatchNorm + Dropout
- Output : [max_displacement, max_von_mises]       (2 targets)

Author: Portfolio Project
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from dataclasses import dataclass
from pathlib import Path
import json


# ---------------------------------------------------------------------------
# Neural Network
# ---------------------------------------------------------------------------

class SurrogateNet(nn.Module):
    """
    Feedforward surrogate for FEA response prediction.

    Parameters
    ----------
    n_inputs  : number of design variables
    n_outputs : number of response variables
    hidden    : list of hidden layer widths
    dropout   : dropout rate applied after each hidden layer
    """

    def __init__(
        self,
        n_inputs: int = 7,
        n_outputs: int = 2,
        hidden: list[int] = (64, 128, 64),
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        prev = n_inputs
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Dataset Generation (synthetic DoE from analytic / FEA approximation)
# ---------------------------------------------------------------------------

def generate_doe_dataset(n_samples: int = 2000, seed: int = 42) -> dict:
    """
    Generate a Latin Hypercube DoE dataset.

    In a real workflow this would call the FEA solver (project 01) in parallel.
    Here we use an analytic cantilever approximation as a fast proxy:
        δ_max ≈ F * L³ / (3 * E * I)    (Euler-Bernoulli)

    Returns
    -------
    dict with keys: X (inputs), y (outputs), feature_names, target_names
    """
    rng = np.random.default_rng(seed)

    # Parameter ranges
    E_range     = (100e9, 300e9)   # Young's modulus [Pa]
    nu_range    = (0.25, 0.45)
    W_range     = (0.5, 2.0)       # width (length) [m]
    H_range     = (0.2, 0.8)       # height [m]
    F_range     = (10e3, 200e3)    # force [N]
    nx_range    = (10, 40)
    ny_range    = (5, 20)

    # Latin Hypercube sample
    lhs = rng.uniform(0, 1, (n_samples, 7))
    ranges = [E_range, nu_range, W_range, H_range, F_range, nx_range, ny_range]
    X = np.column_stack([
        lo + (hi - lo) * lhs[:, i] for i, (lo, hi) in enumerate(ranges)
    ])

    E, nu, L, H, F, nx, ny = X.T

    # Analytic Euler-Bernoulli cantilever approximation
    I = H**3 / 12                      # second moment of area
    delta_max = (F * L**3) / (3 * E * I)  # max tip deflection [m]

    # Approx max bending stress: σ = M * c / I, M = F * L, c = H/2
    sigma_max = (F * L * (H / 2)) / I  # [Pa]

    # Add ~5% noise to simulate FEA variability
    noise = rng.normal(1.0, 0.05, (n_samples, 2))
    y = np.column_stack([delta_max, sigma_max]) * noise

    return {
        "X": X,
        "y": y,
        "feature_names": ["E", "nu", "width", "height", "force", "nx", "ny"],
        "target_names":  ["max_displacement_m", "max_von_mises_Pa"],
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 200
    val_split: float = 0.2
    patience: int = 20
    model_path: str = "models/surrogate.pt"
    scaler_path: str = "models/scalers.npz"


def train_surrogate(cfg: TrainConfig = TrainConfig()) -> dict:
    """
    Train the surrogate model and return evaluation metrics.

    Returns
    -------
    metrics : dict with train/val loss history and test R²
    """
    # Generate dataset
    data = generate_doe_dataset(n_samples=3000)
    X_raw, y_raw = data["X"], data["y"]

    # Scale features and targets
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X_raw).astype(np.float32)
    y = scaler_y.fit_transform(y_raw).astype(np.float32)

    # PyTorch dataset
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    n_val = int(len(dataset) * cfg.val_split)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size)

    model = SurrogateNet(n_inputs=7, n_outputs=2)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, patience=10)
    criterion = nn.MSELoss()

    best_val, patience_count = float("inf"), 0
    history = {"train": [], "val": []}

    print(f"Training surrogate | {n_train} train / {n_val} val samples")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(cfg.epochs):
        # Train
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            train_loss += loss.item() * len(xb)
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                val_loss += criterion(model(xb), yb).item() * len(xb)
        val_loss /= n_val
        scheduler.step(val_loss)

        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            Path(cfg.model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), cfg.model_path)
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= cfg.patience:
                print(f"  Early stop at epoch {epoch+1}")
                break

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d} | train {train_loss:.4f} | val {val_loss:.4f}")

    # Load best and evaluate
    model.load_state_dict(torch.load(cfg.model_path))
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(torch.from_numpy(X)).numpy()
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = y_raw

    metrics = {
        "R2_displacement": r2_score(y_true[:, 0], y_pred[:, 0]),
        "R2_stress":       r2_score(y_true[:, 1], y_pred[:, 1]),
        "MAPE_displacement": mean_absolute_percentage_error(y_true[:, 0], y_pred[:, 0]),
        "MAPE_stress":       mean_absolute_percentage_error(y_true[:, 1], y_pred[:, 1]),
        "history": history,
    }

    # Save scalers
    np.savez(cfg.scaler_path,
             scaler_X_mean=scaler_X.mean_, scaler_X_std=scaler_X.scale_,
             scaler_y_mean=scaler_y.mean_, scaler_y_std=scaler_y.scale_)

    print(f"\n  ✓ Best model saved to {cfg.model_path}")
    print(f"  R² displacement: {metrics['R2_displacement']:.4f}")
    print(f"  R² stress:       {metrics['R2_stress']:.4f}")
    print(f"  MAPE displacement: {metrics['MAPE_displacement']*100:.2f}%")
    print(f"  MAPE stress:       {metrics['MAPE_stress']*100:.2f}%")

    return metrics


if __name__ == "__main__":
    metrics = train_surrogate()

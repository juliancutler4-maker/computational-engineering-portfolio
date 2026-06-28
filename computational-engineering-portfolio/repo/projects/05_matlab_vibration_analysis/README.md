# Project 05 — Multi-DOF Vibration Analysis (MATLAB)

Computes natural frequencies, mode shapes, and forced response for an n-DOF lumped mass-spring-damper system using classical analytical and numerical methods.

## Methods

| Method | Purpose |
|--------|---------|
| Generalised eigenvalue problem | Natural frequencies + mode shapes |
| Rayleigh damping | Physical damping matrix from modal damping ratio |
| Frequency Response Function | Steady-state harmonic response |
| `ode45` (RK45) | Time-domain transient response |

## Governing Equation

```
[M]{ü} + [C]{u̇} + [K]{u} = {F₀}sin(ωt)
```

Where `[C] = α[M] + β[K]` (Rayleigh damping).

## Results (n=4 DOF system)

| Mode | ωₙ [rad/s] | fₙ [Hz] |
|------|-----------|--------|
| 1    | ~44.7     | ~7.1   |
| 2    | ~126      | ~20.1  |
| 3    | ~194      | ~30.9  |
| 4    | ~237      | ~37.7  |

## Usage

```matlab
% In MATLAB:
cd projects/05_matlab_vibration_analysis
run vibration_analysis.m
```

Requires MATLAB R2022b or later. No additional toolboxes required.

## Files

```
05_matlab_vibration_analysis/
├── vibration_analysis.m   # Complete analysis script
├── results/               # Output figures (gitignored)
└── README.md
```

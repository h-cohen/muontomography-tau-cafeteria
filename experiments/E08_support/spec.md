# E08 — Reconstruction support: coverage damping vs two-view support

> Written on 2026-12-07 from `run.py`. Run after the settings were chosen by inspecting renders;
> it is a disclosed post-hoc study, and the every-voxel solve is kept as a registered
> reconstruction systematic in E07.

## Decision and claim
- Decision: which solver support/damping the production 3D uses.
- Question: where does the solver put opacity that the ceiling does not contain?

## Data
- Phantom: the measured ceiling (triangulated centres and height, continued-array width and
  depth over a thin uniform slab) projected through the real rows, scaled to the data near the
  zenith; noise-free and with Gaussian noise of the per-row σ. Empty below its bottom − 1 m.
- The data rows of the production baseline.

## Method
- Three settings: damped (μ = 0.05, every voxel), undamped (every voxel), undamped two-view
  support (production).
- Metrics: percent of opacity in the empty air (phantom and data), χ² per row, cross-position
  prediction χ² (fit one position, score the other).

## Outcome
- Damping moves opacity into the air near the detectors; the two-view support halves the
  noiseless air fraction; on the data it raises χ²/row from 0.57 to 2.37. Values in
  `results/production/3d/support.json`.

## Implementation contract
- Command: `make support3d` (~15 min).
- Artifact: `results/production/3d/support.json`.

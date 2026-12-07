# E01 — Retrospective internal-validation pilot

> Written on 2026-12-07 from `configs/internal-validation.yaml`, `src/cafetomo/internal_validation.py`
> and the run manifests. The settings themselves were frozen in that config before the pilot ran.

## Decision and claim
- Decision: whether the voxel image can be shown in the paper as more than a rendering, i.e.
  whether it predicts held-out data better than a featureless slab.
- Hypothesis: the reconstructed field predicts held-out counts better than a uniform slab of the
  same mean opacity.
- Claim it can support: "the image carries information beyond a slab" (descriptive only; the
  data are reused, so no significance is claimed).
- Smallest experiment: binomial count thinning plus masked angular folds on the existing data.

## Data
- Pilot on the reviewed DAQ-histogram baseline (`runs/response-aware-2026-10-07`); rerun on the
  production 3D (`make joint3d-internal`, `runs/internal-validation/pilot-joint3d-2026-10-30`).
- Splits: 3 count-thinning folds (train fraction 0.5, every row kept); 5 angular folds
  (5×5 tiles, guard 1, assignment `(tile_x + 2 tile_y) % 5`).
- Leakage controls: roof counts thinned with the training split for count folds; angular folds
  condition on the full roof reference. Every fold's inputs and masks registered before fitting.

## Method
- Model: the production solver; inner selection over TV α ∈ {0.015, 0.03, 0.06} × damping
  ∈ {0, 0.05, 0.1} on training data only; selected model refits the pose on training counts.
- Metric: held-out Poisson deviance on commonly covered bins, relative to a uniform slab.
- Synthetic recovery: thin and thick known ceilings, 2 noiseless cases, 5 noisy replicas each.

## Settings
- Seeds: root 314159, separate SeedSequence streams for stage, fold and replica.
- Compute: ~1.3 h (draft baseline), ~5 h with weight correction and trace (production).

## Criteria
- Reported whatever the outcome; failures and censored outcomes kept.

## Known defect
- The training support is built from the training rows, so angular folds remove the voxels one
  position sees only through masked rows; held-out rows then cross a ceiling held at zero.
  The angular result therefore does not test the two-view image. Fix (open): build the support
  from the full row geometry, then rerun (`STATE.md`).

## Implementation contract
- Code: `src/cafetomo/internal_validation.py`, `validation_split.py`, `prediction.py`, `recovery.py`.
- Commands: `make internal-validate IVOUT=<fresh>`; production: `make joint3d-internal`.
- Artifacts: `manifest.json`, fold archives, `results/internalvalidation.json` (draft),
  `results/production/3d/internalvalidation.json` (production).

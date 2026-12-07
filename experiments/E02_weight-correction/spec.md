# E02 — Corrected-weight comparison on the pilot

> Written on 2026-12-07 from `compare.py` and `settings.json`; the run's own `registration.json`
> (under `runs/internal-validation/weight-correction*`) is the registered record.

## Decision and claim
- Decision: whether the pilot's weight-sensitivity failure was a numerical defect or a property
  of the data, and whether the pilot's persistence findings survive corrected weights.
- Finding that motivated it: opacity rows whose Poisson replicas were all identical (e.g.
  floor-clipped bins) got σ from floating-point roundoff, hence enormous weights (objective
  5.04e22 in the original pilot).
- Hypothesis: with zero weight for exactly constant replicas, the weight choices give ordinary
  objectives and the density/beam-excess persistence is unchanged.

## Data
- The archived pilot (E01), its frozen pose and settings (`settings.json`). The pilot is never
  modified; output goes to a fresh directory.

## Method
- Refit the pilot's weight choices with corrected opacity weights; compare density and
  beam-excess persistence with the original weights.

## Criteria
- Descriptive comparison; outcomes reported as found.

## Implementation contract
- Command: `make weight-correction` (reads `IVPAPERARCHIVE`, writes `IVCORRECTION`).
- Artifacts: `registration.json`, `comparison.json`, `choices/`.

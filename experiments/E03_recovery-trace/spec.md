# E03 — Recovery trace replay and support supplement

> Written on 2026-12-07 from `trace.py` and `support_supplement.py`; each run writes its own
> `registration.json` before computing, which is the registered record.

## Decision and claim
- Decision: whether the pilot's synthetic-recovery and support findings can be audited, since
  the original pilot did not keep its synthetic voxel fields or solver histories.
- Hypothesis: a deterministic replay of the ten noisy recovery cases and two known-geometry
  controls reproduces every original outcome field within registered tolerances.

## Data
- The archived pilot (E01), baseline ingest and config. Never edits the pilot.

## Method
- `trace.py`: replay recovery cases with saved volumes, row weights and solver diagnostics.
- `support_supplement.py`: rebuild the support diagnostics (background polynomial, excluded and
  eligible rows) for all 8 folds × 6 settings and compare with the 48 original masks.

## Outcome (draft baseline)
- All 12 replayed outcomes agree within tolerance (32 matching NaN pairs kept).
- All 48 support masks reproduce exactly; a first rebuild that omitted angular masks is kept in
  `attempt-1/` with its amendment.

## Implementation contract
- Command: `make recovery-trace` (single-threaded BLAS).
- Artifacts: `registration.json`, `comparison-adjudicated.json`, `support-supplement/`.

# E06 — Production 3D on the joint open-sky reference

> Written on 2026-12-07 from `seed.py`, `configs/production3d.yaml`, the Makefile `joint3d`
> recipe and the decisions log (`RESEARCH.md`).

## Decision and claim
- Decision: the 3D result the production paper reports.
- Claims it supports: the voxel image (main result), the pose, the three ceiling heights, the
  pitch and the conditional continued-array depth (see `PAPER.md`).

## Data
- Room counts: pos0, pos1 rebuilt from the event files with the pedestal-based hit selection and
  gain-corrected charges (`make raw`).
- Reference: the joint open-sky reference of both roof orientations, m ≤ 3, φ = 0 (E04).
- `seed.py` copies the joint ingest into `ROOT/baseline/ingest` and writes `ROOT/results/data.json`.

## Method
- Full 3D chain (`src/cafetomo`): pose self-calibration, opacity rows, forward model, weighted
  SIRT + horizontal TV, triangulation, autofocus (corrected layer), continued-array depth,
  50-replica bootstrap and systematics.
- Config: `configs/production3d.yaml` = `cafeteria.yaml` with `coverage_damping: 0` and
  `min_views: 2` (two-view support). Chosen after inspecting renders and the E08 phantom.

## Settings
- Bootstrap 50 replicas; single-threaded BLAS; ~17 h.

## Criteria
- Results promoted to `results/production/3d/` only after review; numbers enter the paper only
  as macros (`make production-sync`).

## Implementation contract
- Command: `make joint3d` (after `make sky-joint`); internal pilot rerun: `make joint3d-internal`.
- Run: `runs/joint3d-2026-10-30/` (`baseline/`, `results/`).

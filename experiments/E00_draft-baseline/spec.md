# E00 — Draft baseline on the DAQ histograms

> Written on 2026-12-07 from the Makefile, `configs/cafeteria.yaml` and `docs/REPRODUCE.md`.

## Decision and claim
- Decision: the numbers of the short reviewed draft (`paper-draft/`), the first complete
  analysis of the two positions.
- Claims: the same estimator family as the production 3D (E06), on the DAQ angular histograms
  in `data/` with the plain open-sky run as reference.

## Data
- `data/HistsOutDataCafePos{0,1}.root`, `data/HistsOutSkyRoofRuns37-77.root` (DAQ hit flag,
  no gain correction, one roof reference for both orientations).

## Method
- Full chain `make viewer validation depthcheck arraydepth` with `configs/cafeteria.yaml`
  (coverage damping on, every voxel solved).

## Status
- Archived run `runs/response-aware-2026-10-07` (commit `a9d066f` with uncommitted changes).
  Superseded for the production paper by E06; kept because the reviewed draft and its hash
  guards depend on `results/*.json`.

## Implementation contract
- Commands: see `docs/PIPELINE.md`; reproduction in `docs/REPRODUCE.md`.
- Artifacts: top-level `results/*.json` (never add files there).

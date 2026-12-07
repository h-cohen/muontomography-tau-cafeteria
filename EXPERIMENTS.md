# EXPERIMENTS
<!-- One row per experiment. Details: experiments/<id>/spec.md. Numbers: experiments/results.jsonl.
Status: planned -> impl -> review -> running -> done | stopped -->

Runs are Make targets writing into `runs/` (gitignored); the `runs/` directory is named in the
run record. Promoted values live in `results/` (draft) and `results/production/` (production).

| ID | Decision it informs | Status | Review | Run IDs | Key result | Next / stop |
|---|---|---|---|---|---|---|
| E00 | Numbers of the short reviewed draft | done | reviewed (draft) | E00_20261007_response-aware-2026-10-07 | z_y 6.99, z 6.85 m; h 1.45 m (conditional) | superseded by E06 for the production paper; keep for the draft |
| E01 | Can the image be shown as more than a rendering? | done | reviewed (draft run) | E01_20261014_pilot-2026-10-13-a, E01_20261030_pilot-joint3d-2026-10-30 | production: count folds 37.7% below slab; angular folds broken by the training-row support | fix in E09 |
| E02 | Was the weight-sensitivity failure numerical? | done | registered | E02_20261030_weight-correction-joint3d-2026-10-30 | zero weight for constant replicas removes the 5e22 objective | — |
| E03 | Can the pilot's recovery and support findings be audited? | done | registered | E03_20261030_recovery-trace-joint3d-2026-10-30 | draft: 12/12 outcomes and 48/48 support masks reproduce | — |
| E04 | Which open-sky reference? | done | preregistered | E04_20261023_skyjoint | χ²/dof 1.05; dipole 2.9%, 6.4% peak-to-peak at tan θ 0.5 | orientation alternatives are systematics (E07) |
| E05 | What do the 2D maps measure; does the hit selection matter? | done | preregistered + amendment 1 | E05_20261028_stripes | period 0.2313; common shift 0.256 ± 0.001; FWHM ratio 1.03 | — |
| E06 | The production 3D | done | user review of renders | E06_20261030_joint3d-2026-10-30 | pose (1.79, 0.62) m; z_y 6.91, z 6.76, ẑ 7.42 m; pitch 1.56 m; h 1.46 m | — |
| E07 | Uncertainty budget of the production 3D | done | preregistered + amendment | E07_20261101_systematics3d-twoview-2026-10-30 | totals z_y 0.73, z 1.61, ẑ 0.92, h 0.94 m | — |
| E08 | Damping vs two-view support | done | post hoc, disclosed | E08_20261101_support3d | damping puts 37–47% of phantom opacity in empty air; two-view 11–13% | — |
| E09 | Can the angular held-out test be quoted for the two-view image? | planned | | | | spec: support of each training fold from the full row geometry; rerun `joint3d-internal` (~5 h); only on user request |

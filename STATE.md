# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-07

## Phase
writing (production paper with coauthors in Overleaf); analysis frozen at E06/E07/E08

## Current question / hypothesis
- Is the production 3D (E06, undamped two-view) ready to publish as the main result, and which open checks must land first?

## Latest evidence (one line each: run_id or artifact -> finding)
- E06_20261030_joint3d-2026-10-30 -> z_y 6.91, z 6.76, ẑ 7.42 m; pitch 1.56 m; h 1.46 m (conditional)
- E07_20261101_systematics3d-twoview-2026-10-30 -> totals z_y 0.73, z 1.61, ẑ 0.92, h 0.94 m; pose dominates heights
- E08_20261101_support3d -> damping moves opacity into the air; two-view support halves it; data χ²/row 0.57 -> 2.37
- E01_20261030_pilot-joint3d-2026-10-30 -> count folds 38% better than slab; angular folds broken by training-row support

## Next action
- Task: decide with the user which open item comes first (list below); default: E09, the pilot with the support built from the full row geometry.
- Decision it informs: whether the held-out angular test can be quoted for the two-view image.
- Read first: `EXPERIMENTS.md` (E01, E09), `experiments/E01_internal-pilot/spec.md` § Known defect.
- Done when: E09 spec registered, implemented, reviewed and run (`make joint3d-internal` on a fresh root, ~5 h).
- Stop / ask user if: the fix changes anything beyond the support of the training folds.

## Resume notes (this machine)
- Checks: `make test` (Node ≥ 24 is not installed here: the node viewer tests fail with "node: not found"; Python suite 647 passed on 2026-12-07).
- Paper: `paper-production/` is 1 commit behind Overleaf (Igor's intro, refs, setup); pull with `make production-sync` before editing. Tectonic: `runs/tools/tectonic`.
- Raw event data: path in the local, uncommitted edit of `configs/cafeteria.yaml` (`raw:`); never commit that edit.
- Viewer for the production 3D: `make studio RUNS=runs/joint3d-2026-10-30/baseline`.
- Delegation: OpenCode workers set up and pinged (`scripts/delegate.sh --check live` passed 2026-12-07); delegate via `scripts/delegate.sh` per `CLAUDE.md`.

## Blockers / open questions
- Coauthor: pedestal-fit paragraph in `paper-production/rawdata.tex` (Igor) disagrees with the pipeline (per data set, 2σ/1σ window, 10-ADC bins); Yan's calibration placeholders.
- Coauthor (`setup.tex`): steel vs aluminium rack; beam spacing 1.2 m (clear gap?) vs pitch; 0.6 m sideways pose offset; empty `\label{}`s. Igor's intro landed upstream (not yet pulled).
- Pitch 1.56 m vs 1.60–1.62 m spacing of the beam centres; oblique pos1 excess away from pos0 (origin open).
- Reproduction: `runs/repro` failed at the raw stage (`rawdata.json` AttributeError); full `make production-sync` not rerun since hand staging.
- Viewer: studio (`viewer/studio/`) has no node tests yet; old viewer remains the `make viewer` default.

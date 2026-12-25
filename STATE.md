# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-25

## Phase
writing (production paper with coauthors in Overleaf); analysis frozen at E06/E07/E08

## Current question / hypothesis
- Coauthors flagged geometry disagreements (beam spacing 2.4 m measured; lever arm 31.5 cm in their 2D vs our 37.0/36.8 cm tangent gaps, 38.9 cm acceptance edge): do any change the 3D result?
- Is the production 3D (E06) ready to publish as the main result, and which open checks must land first?

## Latest evidence (one line each: run_id or artifact -> finding)
- E06_20261030_joint3d-2026-10-30 -> z_y 6.91, z 6.76, ẑ 7.42 m; pitch 1.56 m; h 1.46 m (conditional)
- E07_20261101_systematics3d-twoview-2026-10-30 -> totals z_y 0.73, z 1.61, ẑ 0.92, h 0.94 m; pose dominates heights
- E08_20261101_support3d -> damping moves opacity into the air; two-view support halves it; data χ²/row 0.57 -> 2.37
- E01_20261030_pilot-joint3d-2026-10-30 -> count folds 38% better than slab; angular folds broken by training-row support

## Next action
- Task: settle the open geometry with the coauthors: layer gap 31.5 vs 37.0/36.8 cm (rescales our heights by ~15%, not the pitch), beam spacing 2.4 m vs pitch 1.56 m, 0.62 m offset along the beams. The paper now states all three as open (`main.tex` Secs. 8.1, 8.4, 8.5). Then E09 (~5 h).
- Read first: `paper-production/main.tex` (`\IZ`, `\draftnote`), `paper-production/2d.tex`, `PAPER.md`.
- Done when: each note has an evidence-based reply in `main.tex` or to the coauthor. Stop / ask user if: a reply needs a config change (never tune to tape values).

## Paper state (Overleaf 03d099f, pushed 2026-12-25; layout and ownership in `PAPER.md`)
- Decision (user, 2026-12-25): keep Igor's flat single-file `main.tex` (f60c23f); put macros into it. Done: `\input{generated/*}` + siunitx/`\rnd` preamble, 302 typed numbers -> macros (all equal), figs 07,08,10-18 -> `generated/figures/*.pdf`, `figures/voxels.png` (new caption). Our raw-data, sky and 3D text refined 2026-12-25: labelled references, hit-selection subsection restored, geometry paragraphs. Build: `runs/production-build-2026-12-25b/` (27 pp, no undefined references).
- `PRODUCTION_LINT` now `main.tex` (Makefile, docs/PIPELINE.md); 268 warnings left (coauthor text, bibliography, and three quoted from the coauthor 2D/setup text). Old section files (`3d.tex`, `rawdata.tex`, `sky.tex`, ...) are no longer compiled.
- `2d.tex` is Igor's separate pos0 analysis (`cafe_pos0.py`, not in this repo): typed numbers, period T = 0.2718 (ours 0.2313), lever arm 31.5 cm, heights 5.5-6.1 m.

## Resume notes (this machine)
- Checks: `make test` (Node ≥ 24 is not installed here: the node viewer tests fail with "node: not found"; Python suite 647 passed on 2026-12-07).
- Paper: pull with `git -C paper-production merge --ff-only origin/main` after a fetch (`make production-sync` regenerates macros, it does not pull). Tectonic: `runs/tools/tectonic`.
- Raw event data: path in the local, uncommitted edit of `configs/cafeteria.yaml` (`raw:`); never commit that edit.
- Viewer for the production 3D: `make studio RUNS=runs/joint3d-2026-10-30/baseline` (studio has no node tests yet).
- Delegation: OpenCode workers set up and pinged (`scripts/delegate.sh --check live` passed 2026-12-07); delegate via `scripts/delegate.sh` per `CLAUDE.md`.

## Blockers / open questions
- Coauthor: pedestal-fit paragraph in `paper-production/rawdata.tex` (Igor) disagrees with the pipeline (per data set, 2σ/1σ window, 10-ADC bins); Yan's calibration placeholders.
- Coauthor: steel vs aluminium rack; beam spacing now quoted 2.4 m centre to centre (vs 1.2/1.5 m in text, our pitch 1.56 m); 0.6 m sideways pose offset; lever arm 31.5 vs 38.9 cm.
- Pitch 1.56 m vs 1.60–1.62 m spacing of the beam centres; oblique pos1 excess away from pos0 (origin open).
- Reproduction: `runs/repro` failed at the raw stage (`rawdata.json` AttributeError); full `make production-sync` not rerun since hand staging.

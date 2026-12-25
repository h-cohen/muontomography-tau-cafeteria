# PAPER
<!-- Fill the ledger before drafting. Drafts come from this file and the artifacts it cites, never from chat history. -->

Two manuscripts:
- **Production paper** (`paper-production/`, Overleaf submodule, coauthors): *Seeing a Ceiling
  with Cosmic Muons: Three-Dimensional Imaging from Two Views*. Since Igor's f60c23f (2026-12-06)
  the paper is one flat `main.tex` (user decision 2026-12-25: keep it flat); only `sim.tex` and
  `2d.tex` are `\input`. The old section files (`rawdata.tex`, `sky.tex`, `3d.tex`, `setup.tex`, ...)
  are no longer compiled; edit `main.tex`.
  - Ours inside `main.tex`: raw data treatment (except the pedestal-fit paragraph, Igor, and the
    charge calibration, Yan), sky data, experimental-setup numbers, 3D analysis, Uncertainties.
  - Coauthors': introduction, setup (detector, readout), conclusion, `sim.tex`, and `2d.tex`
    (Igor's own pos0 analysis with `cafe_pos0.py`, outside this pipeline, typed numbers).
  - Numbers: `generated/*.tex` macros only (`make production-sync`; `make production-check`
    lints `main.tex`). Figures from our scripts point to `generated/figures/*.pdf` and
    `figures/voxels.png`; `figs/*.png` are coauthor or legacy rasters.
  - Build: `runs/tools/tectonic main.tex` in a copy under `runs/` (last: `runs/production-build-2026-12-25/`).
- **Short draft** (`paper-draft/`): reviewed, hash-guarded; built by `make paper`. Not edited further.

## Workflow
1. **Ledger:** fill the tables below. Have an agent compile and cross-check them from specs, `results.jsonl` and analysis outputs.
2. **Outline:** cheaper model writes the outline from the ledger: each section's claims plus evidence IDs.
3. **Draft** section by section: Methods and Results first, then Introduction, Related Work, Discussion. Use the draft prompt below.
4. **Edit:** cheaper model checks consistency, references and `[NEEDS INPUT]` items. Edit only changed sections; no full rewrites.
5. **Audit:** Claude runs one skeptical scientific audit (prompt below). It reports issues and does not rewrite.
6. **Fix:** cheaper model applies the fixes and records how each issue was resolved. Claude re-checks only material scientific changes.

**Draft prompt:** "Draft section <X> of the paper using only PAPER.md and the artifacts it cites. Do not invent citations, data, methods, results or conclusions. Every number cites a run_id. Label each claim demonstrated, supported, hypothesis or speculative. Mark gaps `[NEEDS INPUT]`. Do not touch other sections. Then list: evidence used, `[NEEDS INPUT]` items, claims needing verification."

**Audit prompt:** "Act as a skeptical reviewer, not an editor. Audit the manuscript against PAPER.md for: unsupported or overstated claims, statistical or methodological errors, leakage or evaluation flaws, alternative explanations, missing controls, reproducibility gaps, novelty overclaiming, contradictions. For each issue give severity, location, evidence, why it matters, and the fix. No prose rewrites. Stop after the report."

Style (user): scientific, plain human prose; no LLM-style formatting; every number a macro.

## Claims
| ID | Claim | Status | Evidence | Caveat / boundary | Section |
|---|---|---|---|---|---|
| C1 | Two views of one tracker give a 3D effective-opacity image showing the repeated beams | supported | E06, E01 (count folds), Fig. voxels | lateral structure robust; vertical extent is resolution, not depth | 3d |
| C2 | The beams are stripes in each position's angular opacity, with one common parallax shift | demonstrated | E05 | shift scatter 0.003 between beams | 2d |
| C3 | Height of the effective ceiling plane 6.9 / 6.8 / 7.4 m by three estimators, consistent | supported | E06, E07 | relative to tracker plane; pose-dominated; shared data | 3d |
| C4 | Beam pitch 1.56 ± 0.34 m | supported | E06, E07 | at the joint height; depends on pose | 3d |
| C5 | Beam depth 1.46 ± 0.94 m | hypothesis (conditional) | E06, E07 | conditional on the continued-array model; flexible fit unresolved | 3d |
| C6 | The open sky has a measurable azimuthal dipole (6.4% peak-to-peak at tan θ 0.5) | demonstrated | E04 | geomagnetic vs local shadowing not distinguishable | sky |
| C7 | The pedestal-based hit selection changes beam width/contrast by ≤ few % | demonstrated | E05 | — | 2d |
| C8 | Coverage damping moves opacity into empty air; two-view support reduces it | supported | E08 | support chosen post hoc; every-voxel solve is a systematic | 3d |
| C9 | The image predicts held-out counts better than a slab | supported (descriptive) | E01 | reused data; angular folds not a valid test (E09) | 3d |

## Results (every value traces to results.jsonl)
| Result | Value ± uncertainty | Run IDs | Analysis artifact | Interpretation / caveat |
|---|---|---|---|---|
| pos1 pose | x 1.79 ± 0.19, y 0.62 ± 0.05 m, φ −0.2 ± 1.0° | E06 | `results/production/3d/pose.json` | prior-dependent |
| z_y | 6.91 ± 0.73 m | E06, E07 | `beams.json`, `systematics.json` | pose dominates |
| z (joint) | 6.76 ± 1.61 m | E06, E07 | same | sky reference dominates |
| ẑ (autofocus) | 7.42 ± 0.92 m | E06, E07 | `autofocuslayer.json` | +0.26 m phantom bias, uncorrected |
| pitch | 1.56 ± 0.34 m | E06, E07 | `beams.json` | |
| h, w, z₀ | 1.46 ± 0.94, 0.475 ± 0.079, 6.06 ± 0.83 m | E06, E07 | `arraydepth.json` | conditional |
| χ²/row | 2.37 | E06 | `reconstruction.json` | not a calibrated GoF |
| sky fit | χ²/dof 1.05, c = 1.0009 ± 0.0004 | E04 | `skyjoint.json` | |
| held-out count deviance vs slab | −37.7% | E01 | `results/production/3d/internalvalidation.json` | descriptive |

## Figures / tables
Figure scripts: `paper-draft/figures/make_*.py` (`--frame detector` for production). Mapping of
figure to source run: `paper-production/generated/MANIFEST.json`. The voxel figure is the user's
viewer render (`paper-production/figures/voxels.png`).

## Methods facts
- Specs: `experiments/E0*/spec.md`; full method: `docs/METHOD.md`.
- Deviations from specs: support choice post hoc (E08); pilot angular folds artefact (E01).

## Limitations, null results, failed experiments
- Flexible matched-beam depth runs to its bound (no thickness reported).
- Image gate of the voxel layer fails (mean offset 0.34 m > 0.15 m).
- Pilot angular folds do worse than the slab in 5 of 5 folds (artefact, disclosed).
- Oblique pos1 excess away from pos0, origin unknown.

## Claim boundaries
- Not established: physical beam depth from the image; absolute height above the floor; mass density.
- Alternative explanations: local shadowing for the sky dipole; pose prior for the height scale.
- Claims to avoid: "measured depth 1.2 m", "beam height", any significance from the pilot.

## Coauthor notes to answer (open, 2026-12-25)
- Beam spacing "measured again: 2.4 m centre to centre" (`2d.tex` \IZ) vs our pitch 1.56 ± 0.34 m and the 1.2/1.5 m text. Tape values stay comparisons.
- Lever arm: Igor's 2D uses 31.5 cm; our pipeline 37.0/36.8 cm tangent gaps (`configs/cafeteria.yaml` `gap_cm`), 38.9 cm acceptance edge. Rescales all tangents (~17%).
- Beam-profile caption: why 1.65 m and not "about 2 m".
- Igor's 2D period T = 0.2718 vs our 0.2313; heights 5.5-6.1 m vs our 6.9 m.
- Written into `main.tex` 2026-12-25 (Overleaf 03d099f), still open physically: layer gap (Sec. 8.1), offset along the beams (8.4), spacing vs pitch (8.5). The 15% height shift is arithmetic (31.5/37), not a pipeline run.
- Answered in the text and note removed: "what is pos0?", "should W not be 40 cm?". Left in place: Figs. 4-6 not cited, hit-selection plot request, 0.6 m question.

## Missing inputs
- [NEEDS INPUT] Abstract, conclusion (coauthors); Yan's calibration subsection; Igor's pedestal paragraph to reconcile with the pipeline.

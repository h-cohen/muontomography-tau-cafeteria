# RESEARCH
<!-- Top: framing, changes rarely. Bottom: decisions log, append-only. -->

## Problem and motivation
Muon transmission tomography images large structures (pyramids, volcanoes, tunnels) whose scale
is metres or more. Whether a single, compact four-plane scintillator tracker can resolve
building-scale structure of tens of centimetres, and reconstruct it in three dimensions from
only two positions, is untested. A cafeteria ceiling with a regular array of concrete beams at
known on-site dimensions is a controlled target.

## Research question
Can two exposures of one tracker, normalised by an open-sky run of the same detector, give a
three-dimensional image of a beamed ceiling, and which of its geometric parameters (height,
pitch, width, depth) do the data actually determine?

## Hypotheses
- H1: the beams are visible as stripes in the angular opacity of each position.
  Falsified if no stripe stands out by more than 2 standard errors.
- H2: one parallax shift describes all beams seen from both positions (beams at a common
  height). Falsified if the per-beam shifts scatter beyond their errors.
- H3: a two-view voxel reconstruction predicts held-out data better than a uniform slab.
  Falsified if held-out deviance is not lower than the slab's.
- H4: the beam depth is determined by the angular data. Expected to fail for a free model with
  two views; tested by the flexible fit (fails: bound) and a conditional array fit.

## Expected contribution (provisional)
- A complete, reproducible two-view analysis chain for a compact tracker, with a calibrated
  open-sky reference that measures the azimuthal sky structure from a turned roof run.
- A 3D effective-opacity image of a real ceiling, with explicit limits: height from parallax,
  depth only under a structural model.
- An honest error budget dominated by the unsurveyed pose; lessons for survey and design.

## Scope / non-goals
- Not a mass-density measurement; not a detector simulation; no absolute floor origin.
- Not a depth measurement from the voxel image.

## Data, compute and constraints
- pos0 236 h, pos1 91.8 h, open sky 981 h (two orientations). Event files ~40 GB outside the
  repo; DAQ histograms in `data/`.
- Single workstation; full production chain ~17 h, systematics ~3 h.

## Evaluation protocol
- Internal: held-out count/angular prediction vs slab (descriptive), phantom recovery,
  registered systematics, time-stability halves.
- External comparison only: on-site tape values (bottom 7.3 m, depth 1.2 m).

## Risks / alternative explanations
- Pose prior drives the height scale. Sky azimuthal structure vs local shadowing of the roof.
- Coverage-dependent solver artefacts at the edges of the viewing cone.
- Oblique pos1 excess of unknown origin.

## Key literature
- Alvarez et al., Science 167 (1970) 832 — doi:10.1126/science.167.3919.832
- Morishima et al. (ScanPyramids), Nature 552 (2017) 386 — doi:10.1038/nature24647
- Gilbert, J. Theor. Biol. 36 (1972) 105 — SIRT
- Chambolle, J. Math. Imaging Vis. 20 (2004) 89 — TV dual projection
- Sidky & Pan, Phys. Med. Biol. 53 (2008) 4777 — ASD-POCS
- Full list: `paper-production/refs.bib`, `docs/METHOD.md` § References.

## Decisions log
<!-- YYYY-MM-DD | decision | alternatives rejected | evidence (run_ids/spec) | implication -->
2026-10-07 | Draft baseline on the DAQ histograms with one roof reference | waiting for the raw chain | E00_20261007_response-aware-2026-10-07 | reviewed short draft (`paper-draft/`) and hash guards built on `results/*.json`
2026-10-14 | Retrospective internal pilot reported descriptively, no significance | formal hypothesis tests on reused data | E01_20261014_pilot-2026-10-13-a | count/angular deviance vs slab, synthetic recovery in the draft
2026-10-18 | Production paper in Overleaf as git submodule; numbers only as generated macros | prose numbers | `make production-sync/check` | coauthors edit prose, macros written only from this repo
2026-10-21 | Autofocus layer fixed (0.3 m, centred); draft keeps its reviewed value | rewriting the reviewed draft | commit cbb0dcf, `results/production/autofocuslayer.json` | production uses corrected autofocus
2026-10-21 | Rows with constant Poisson replicas get zero weight | roundoff σ (weight 5e22) | E02 | weights well defined in every later run
2026-10-22 | Roof run split at run 58 into two orientations (B turned 90° clockwise, user-confirmed) | one reference | commits e49f899, 9faf3ac | sky structure measurable from the split
2026-10-23 | Joint open-sky reference, harmonics m ≤ 3, roof A assumed aligned with the room | plain sum; m ≤ 2 | E04_20261023_skyjoint (χ²/dof 1.05) | all production opacities use it; alternatives are systematics
2026-10-28 | Pedestal-based 3σ neighbour hit selection nominal (coauthor's method) | DAQ flag only | E05_20261028_stripes (FWHM ×1.03, contrast unchanged) | used by every production count
2026-10-28 | Per-channel gain correction of cluster charges nominal | uncalibrated charges | commit 1cbfb38, `rawdata.json` | opacity scale unchanged, tracks move between bins
2026-10-29 | Production 3D on the gain-corrected joint reference | DAQ histograms | E06 | `results/production/3d/` is the paper's 3D
2026-10-30 | Coverage damping off; two-view support (min_views 2) — user's choice after inspecting renders | damped every-voxel solve | E08_20261101_support3d | wider height budgets accepted; every-voxel solve kept as systematic
2026-10-30 | 3D systematics registered before any variant; amended before the two-view rerun | ad-hoc variations | E07 spec | totals in `systematics.json`
2026-10-30 | The 2026-10-23 draft preregistration of array-depth systematics and null/misspecification controls (local, never run) is folded into E07 | a separate study | E07 spec | depth systematics and controls come from E07 only
2026-10-31 | Pose and autofocus scores always solve every voxel | two-view support in scoring (biased baseline to 1.38 m) | commit a5ad20c | pose and autofocus independent of the support
2026-11-02 | Angular-fold artefact of the pilot disclosed in the paper; fix deferred | rerun before submission | E01 spec | open item E09
2026-11-02 | No-beam null-control sentence removed from the paper (user) | keep it | paper-production bd7e507 | not quoted
2026-12-06 | Three.js studio viewer added beside the WebGL viewer | replace the old viewer | `viewer/studio/` | old viewer stays the `make viewer` default until the studio has tests
2026-12-07 | Repository migrated to the research starter-kit layout; pipeline paths kept | moving configs/results into experiments/ (breaks guards) | this commit series | studies are experiments E00–E08; memory in STATE/RESEARCH/EXPERIMENTS/PAPER
2026-12-25 | Keep the coauthors' flat single-file main.tex (f60c23f) and restore macros/generated figures inside it (user) | restore the \input section structure | paper-production/main.tex; PRODUCTION_LINT=main.tex | old section files no longer compiled; 2d.tex is a coauthor analysis outside the pipeline

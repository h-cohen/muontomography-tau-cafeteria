# Pipeline and commands

How to run every stage of the analysis, the raw-data chain, the papers and the registered
campaigns. The method behind each stage is in [METHOD.md](METHOD.md); full reproduction from a
fresh clone is in [REPRODUCE.md](REPRODUCE.md); experiments and their run records are in
[`EXPERIMENTS.md`](../EXPERIMENTS.md).

## Setup

Run commands from the repository root. Requirements:

- Python >= 3.12, managed by [uv](https://docs.astral.sh/uv/).
- GNU make >= 4.3.
- Node >= 24 for viewer unit tests.
- For full `make paper`/`make arxiv`/`make all`: Tectonic at `runs/tools/tectonic` (`make tools`)
  (or set `TECTONIC` to its executable path) and the reviewed pilot,
  correction, nominal volume, and baseline inputs described below.

```bash
uv sync
uv run playwright install chromium
```

The Playwright installation is needed for browser tests. On Linux, its system
libraries can also be installed with `uv run playwright install --with-deps chromium`.
The ROOT input histograms are under `data/`; settings are in `configs/cafeteria.yaml`.

## Full execution

Build the analysis, paper and self-contained viewer:

```bash
make all
```

Run the analysis and generate all figures/numbers without a TeX installation:

```bash
make validation uncertainty arraydepth viewer figures numbers
```

Make resolves upstream dependencies automatically. The analysis commands above
include the 50-replica reconstruction bootstrap and a separate 50-replica
conditional depth study. Up-to-date stages are reused; changes to analysis code,
dependencies or configuration rebuild affected stages. `make all` builds the
viewer and then the guarded publication; internal validation is a separate
registered campaign and is not launched by `make all`.

To force a fresh full analysis without replacing the reviewed products, choose
an unused output directory:

```bash
make -B validation uncertainty arraydepth viewer figures numbers \
  RUNS=runs/rebuild-YYYY-MM-DD \
  RESULTS=runs/rebuild-YYYY-MM-DD/results \
  GEN=runs/rebuild-YYYY-MM-DD/generated
```

Replace `YYYY-MM-DD` with a unique run label. This does not promote new paper
measurements. Publication uses explicitly reviewed archives and baseline hashes;
changed baseline results require a fresh reviewed selection before compilation.

## Individual stages

| Stage | Command | Output |
|---|---|---|
| Ingest ROOT counts and live times | `make ingest` | `runs/ingest/`, `results/data.json` |
| Fit the second detector pose | `make selfcal` | `results/pose.json` |
| Opacity maps and weights | `make opacity` | `runs/opacity/` |
| Full and single-position voxel reconstructions | `make reconstruct` | `runs/voxels/`, `results/reconstruction.json` |
| Autofocus, beam triangulation and flexible depth fit | `make analysis` | `results/{autofocus,beams,beamdepth}.json` |
| Alternative count-weight depth diagnostic | `make depthcheck` | `results/depthdiagnostics.json` |
| Conditional continued-array depth study | `make arraydepth` | `results/arraydepth.json` |
| Phantom validation | `make validation` | `results/validation.json` |
| Count bootstrap and sensitivity budget | `make uncertainty` | `runs/bootstrap/`, `results/uncertainty.json` |
| Viewer data export | `make export` | `runs/export/` |
| Self-contained interactive viewer | `make viewer` | `runs/viewer.html` |
| Scripted paper figures | `make figures` | `paper-draft/generated/figures/` |
| Result macros for the paper | `make numbers` | `paper-draft/generated/numbers.tex` |
| Compile paper | `make paper` | `paper-draft/generated/paper.pdf` |
| Package arXiv sources | `make arxiv` | `paper-draft/generated/arxiv.tar.gz` |

## Raw event data

The ROOT histograms are the baseline. The raw chain rebuilds every source from the DAQ's
event-level `.data` files instead (directories under `raw:` in `configs/cafeteria.yaml`:
pos0, pos1 and the roof sky; both DAQ exports, the semicolon table and the multi-line
record file, are read):

```bash
make raw JOBS=5   # ingest-raw, beams2d, channelcal and rawcheck (~15 min cold, cached after)
```

| Target | Output |
|---|---|
| `ingest-raw` | `runs/raw/ingest/`: a full ingest directory, usable as `--ingest` by later stages |
| `beams2d` | `runs/raw/beams2d/<id>_beams2d.{png,npz,json}`: sky-divided angular opacity per position |
| `channelcal` | `runs/raw/channelcal/<id>_channelcal*`: per-channel Landau x Gauss calibration |
| `rawcheck` | `runs/raw/results/rawdata.json`: raw-versus-ROOT and stability checks, macro-ready keys |

Reconstruction follows the DAQ (charge-centroid hit positions; tangent pairs and layer gaps
fixed by matching the ROOT tangent combs): the raw pos0 and pos1 histograms reproduce the
ROOT ones (chi2 per bin 0.33 and 0.30 on shared clusters). The run clock reads 50x too long
(`clock_divisor`); raw live times are exact clock sums, and the ROOT sources then use an
interpolated `dT` sum, since bin centres overstate them by ~1%. `rawdata.json` is not read
by the paper until it is reviewed and promoted into `results/`; `rawcheck` reads the
reviewed ROOT ingest and pose but never rebuilds them.

The top row of `beams2d` is round, not square, by choice: the `view:` count floors (150
position and 100 sky counts per 0.025 bin) drop the low-acceptance corners, which are too
noisy to read. The bottom row shows the same counts with no floor over the whole square.

The raw roof file holds runs 37-77 (981 h). From run 58 the detector was turned 90 deg
clockwise about the vertical, so `raw.subsets` splits the roof into `SKY_A` (runs 37-57,
502 h) and `SKY_B` (runs 58-77, 479 h); `raw.restarts` maps runs to clock segments (run 37
spans two). `cafetomo ingest-raw --sky SKY_A|SKY_B` takes the sky reference from one
part. The parts differ by more than counting noise as a smooth dipole: the sky's own
azimuthal structure, which turns with the world, not the detector (see Joint open-sky
reference below).

### Channel calibration

`channelcal` fits every channel's single-hit high-gain spectrum (net of its pedestal) with a
Landau convolved with a Gaussian, on the summed data and per file (day): MPV, error,
empirical peak, pedestal, day-to-day spread and status. Unmapped channels carry ~0.05% of
hits and are reported `inactive`, not flagged; bars at the ends (0 and 22) have a flat
spectrum and are `poor_fit`. The Landau model is not exact for triangular bars (chi2 per
degree of freedom >> 1), so the empirical peak is the check on the MPV; the high-gain
range saturates near 10,000 ADC net. Pedestals agree between the three sources to a few
ADC and channel gains to a few per cent. Since 2026-10-28 the raw chain divides each cluster
charge by its channel's MPV relative to its ASIC median, from the calibration of the same data
set (`raw.gain_correction`); every production count uses the corrected charges. The opacity
scale is unchanged, but tracks move between neighbouring angular bins (see `docs/METHOD.md`
§ 3.4). The DAQ-histogram baseline of the draft (`data/*.root`) is uncorrected.

## FAST smoke execution

```bash
make all FAST=1
```

FAST uses reduced solver/replica settings and writes into `runs/fast/`, including
`runs/fast/results/` and `runs/fast/viewer.html`. It can also render the baseline
figures and numbers under `runs/fast/generated/`, but it does not generate the
reviewed internal publication or its diagnostic scalars. `FAST=1 paper` fails
with a scope reminder; `FAST=1 arxiv` can package an already compiled FAST PDF
for the archive regression fixture. The normal FAST smoke target is
analysis/viewer only. No FAST target writes full-run `results/` or
`paper-draft/generated/`.

Open the smoke viewer:

```bash
xdg-open runs/fast/viewer.html
```

Or use the same server above and open
[http://localhost:8000/fast/viewer.html](http://localhost:8000/fast/viewer.html).

## Paper and submission archive

```bash
make paper TECTONIC=runs/tools/tectonic
make arxiv TECTONIC=runs/tools/tectonic
```

The reviewed paper uses baseline numbers from `results/*.json` and separate
internal diagnostics from `results/internalvalidation.json`. Its source archive
contains the selected PDF panels, number macros, manuscript sections and the
formatted bibliography. The author-provided `paper-draft/figures/voxels.png` is a
selected, hashed input for the separately labelled conditional illustration.

## Production paper (Overleaf)

`paper-draft/` is the short inner draft built above. The longer technical paper
is written in Overleaf and lives here as the git submodule `paper-production/`.
Coauthors edit its prose in Overleaf; its `generated/` directory (number macros
and figures) is written only from this repository.

```bash
git submodule update --init paper-production   # once per clone, then:
git -C paper-production checkout main           # sync needs a branch, not a detached HEAD
make production-sync TECTONIC=runs/tools/tectonic
make production-check
make production-push                           # only when agreed
```

`production-sync` stages, into `runs/production-stage/`:

| Generated file | Source |
|---|---|
| `numbers.tex` | `results/production/3d/` (the 3D on the joint open-sky reference, `make joint3d`, and its pilot summary, `make joint3d-internal`) |
| `internal-numbers.tex` | the internal-validation pilot on the joint-sky 3D (`make joint3d-internal`) |
| `config-numbers.tex` | `configs/cafeteria.yaml`, named code constants, and the baseline volume's selected iterate |
| `production-numbers.tex` | `results/production/*.json` (joint open-sky reference, stripes) |
| `raw-numbers.tex` | `results/production/raw/rawdata.json` (reviewed copy of `runs/raw/results/rawdata.json`, `make rawdata-promote`) and the calibration/view settings |
| `figures/*.pdf` | `paper-draft/figures/make_*.py` with `--frame detector`, from the joint-sky 3D run `runs/joint3d-2026-10-30/baseline` (solver history included), `runs/raw` and `runs/skyswap/joint` (`skyroof`, `skyjoint`) |

It refuses when this repository or `paper-production/` has uncommitted changes,
pulls Overleaf edits by fast-forward only (refusing diverged histories), replaces
`generated/` and its `MANIFEST.json` (source commit and sha256 of every result,
including `results/production/`, and of every file), and commits inside
`paper-production/`. It never pushes; the submodule pointer here is updated by a
normal commit when wanted.

`production-check` fails when a generated file was edited or a result changed
since the last sync, and warns about numbers typed into `PRODUCTION_LINT`
(`main.tex`, the single file the coauthors flattened the paper into). `make test` runs it whenever the
submodule is checked out.

**Axis naming.** The analysis code and `results/` have the beams along y. The
production paper follows the detector naming used by the coauthors: beams along
X, pos1 displaced along Y. Production figures swap axes through
`paper-draft/figures/frame.py` (`--frame detector`); the draft keeps the
analysis frame. `paper-draft/figures/style.py` and the set of top-level
`results/*.json` are inputs of the reviewed draft selection, so production-only
results go in `results/production/`.

**Corrected autofocus.** The autofocus layer was 0.4 m thick and offset by
+0.05 m (a rounding of thickness/spacing); it is now the configured 0.3 m,
centred on the trial height. `cafetomo autofocus-study` reruns only autofocus
(nominal scan, the original bootstrap's 50 replicas, pose/flux/scattering/
background shifts, phantom check); `make joint3d` runs it on the joint-sky 3D and
promotes it to `results/production/3d/autofocuslayer.json`. The draft keeps the
reviewed value.

**Joint open-sky reference.** `make sky-joint` (preregistered,
`experiments/E04_sky-orientation/spec.md`) fits ln S, the sky's azimuthal structure
(harmonics m = 1-3, 18 parameters), plus an epoch rate ratio c to the binomial split of
each fine bin's roof tracks between `SKY_A` and `SKY_B`; the detector response cancels.
chi2/dof 1.05 (pull width 2.01 before), no detector-frame residual structure (no gain
change), c = 1.0009 +- 0.0004 (`results/production/skyjoint.json`). The reference for a room position uses all roof tracks with
the sky term turned to the room orientation. Roof A is assumed to share the room's
detector axes (not recorded); a 180 deg flip shifts lambda by up to 0.09 at the most
inclined bins (mean < 0.002), a smooth gradient that leaves the beam contrast unchanged.
Outputs `runs/skyswap/` (ingest per part, `joint/` with reference ingest dirs per
orientation hypothesis and their `beams2d`), promoted to
`results/production/skyjoint.json`; production figures `skyroof` (Fig. 5, roof rates)
and `skyjoint` (2D maps of pos0 and pos1).

**Joint-sky 3D.** `make joint3d` seeds a baseline from the joint reference ingest
(`experiments/E06_joint3d/seed.py`: pedestal-based hit selection, gain-corrected raw counts),
runs the full 3D chain and the corrected autofocus into `runs/joint3d-2026-10-30/` with
`configs/production3d.yaml` (the campaign config, `extends`-ed: no coverage damping, and only
voxels seen from both positions as unknowns), and
promotes its results to `results/production/3d/`, the production paper's 3D. The
top-level `results/` stay the reviewed draft's (DAQ histograms). `make joint3d-internal`
reruns the internal-validation pilot, weight correction and recovery trace on that baseline
(`runs/internal-validation/*-joint3d-2026-10-30`) and renders its panels and macros into
`runs/figure-review/joint3d-2026-10-30` and `results/production/3d/internalvalidation.json`; the
production convergence figure reads the solver history of the same baseline.

**3D systematics.** `make systematics3d` runs the registered study of
`experiments/E07_systematics3d/spec.md` on that baseline: alternative open-sky references,
early/late halves of the room runs, reconstruction choices, the continued-array scale
factor, centre/completeness/pose/background shifts, and null, recovery and misspecified
controls. Its summary, `results/production/3d/systematics.json`, gives the totals the
production paper quotes.

**Reconstruction support.** `make support3d` (`experiments/E08_support/run.py`) compares the
damped solve on every voxel, the undamped one, and the undamped two-view solve of the
production config: a ceiling-only phantom of the measured geometry and the data, each as the
share of opacity below the ceiling, the chi2 per row and the cross-position prediction. Output
`results/production/3d/support.json`. The pose and autofocus scores always solve every voxel. The
internal pilot's training folds define the support from their own rows, so its masked
angular folds lose support voxels and do not test the two-view image; its count-thinning
folds keep every row.

**Solver history.** `runs/convergence-2026-10-21` reruns the nominal
reconstruction with every iterate's chi2 kept; its volume is bit-identical to the
baseline.

Overleaf authenticates git with a personal token (Overleaf account settings,
Git integration, username `git`). Keep it in a git credential helper, never in
`.gitmodules` or a URL.

Push `paper-production` (`make production-push`) before pushing a commit of this
repository that moves its submodule pointer; otherwise other clones cannot
check out the recorded Overleaf commit.

## Direct analysis commands

Inspect the CLI options:

```bash
uv run cafetomo --help
uv run cafetomo reconstruct --help
uv run cafetomo --fast analyze --help
uv run python -m cafetomo.arraydepth --help
```

Run the conditional study against existing full-run products:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m cafetomo.arraydepth \
  --config configs/cafeteria.yaml \
  --pose results/pose.json \
  --opacity runs/opacity \
  --ingest runs/ingest \
  --beams results/beams.json \
  --out results/arraydepth.json \
  --replicas 50
```

When using direct commands, supply the fitted `--pose` after self-calibration.
The Make recipes already supply it.

## Verification

```bash
make test
uv run pytest -m slow
```

`make test` runs lint/format checks, vulture, fast Python and browser tests, and
Node viewer tests. The slow suite includes phantom recoveries and independent
noiseless ray-box checks for the conditional depth model.

Run selected checks:

```bash
uv run pytest -q tests/test_array_depth_study.py
uv run pytest -m browser
node --test viewer/test/*.test.mjs
```

## Outputs and cleanup

Tracked numerical results live in `results/`. Generated analysis products,
bootstrap arrays and viewer files live in `runs/`; paper build outputs live in
`paper-draft/generated/`. These generated directories are not committed.

`make clean` removes `runs/` and `paper-draft/generated/`, including the archived evidence the
guarded paper builds depend on, the caches and the Tectonic binary. Do not run it in a working
checkout; delete individual run directories instead.

## Internal validation execution

Internal validation runs are isolated from the paper pipeline:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run cafetomo internal-validate \
  --config configs/cafeteria.yaml --ingest runs/ingest \
  --settings configs/internal-validation.yaml \
  --out runs/internal-validation/pilot-001 \
  --cache runs/internal-validation/scientific-cache
```

Or, after generating `runs/ingest/`, use the Make wrapper with a fresh output root:

```bash
make internal-validate IVOUT=runs/internal-validation/pilot-NEW \
  IVSETTINGS=configs/internal-validation.yaml
```

The wrapper uses `runs/ingest/`. The completed reviewed campaign instead used
`runs/response-aware-2026-10-07/ingest/`; preserve that distinction when
reproducing its evidence. Inspect options with `uv run cafetomo internal-validate --help`.

The settings explicitly select `pilot`, `full`, or `smoke`. Global `--fast`
forces smoke scope. Pilot settings are declared before fitting: three count
splits, five guarded angular folds, inner selection over nine TV/damping choices,
two direct controls and five count realizations for each of two synthetic scenes.
Inner candidates share one training-only nuisance fit; the selected model refits
pose on all outer training counts. Angular inner/outer folds retain the complete
roof calibration and its acquisition time. Count folds thin the shared roof once.
The first fold of each protocol has two conditional prediction replicas; other
folds report descriptive predictions. Five refitted-pose count replicas and
one-factor reconstruction sensitivities use the first count training partition.

All new artifacts live under the supplied output root. Completed JSON summaries
appear in `results/` only after all stages succeed; `manifest.json` records
incomplete runs and failures. Scientific completed-training cache keys include
counts, masks, exposure, configuration, package source, and count-source order
(which controls Poisson draw order), with payload checksums.
The local cache is trusted generated data, not an interchange format. Use a new
output root for each attempt and reuse the scientific cache to avoid repeated
completed training fits. Full mode requires a written `production_budget` in the
settings before outcomes. These checks remain retrospective and conditional;
persistence and geometric support do not measure real-world accuracy.

Angular point scores condition on the observed complete roof calibration. Their
representative Poisson uncertainty replicas include full-reference counting
variation: one complete roof-count draw is shared across all room views in each
replica, while the full roof acquisition time stays unchanged. Fold and replica
manifests record this scope explicitly. These intervals therefore differ from
uncertainty with a fixed observed roof. Every fold's input counts, assignments,
masks, live times and reference/nuisance scope are registered before any fold
fitting, including for failed or interrupted attempts. Excluded training bins are
sanitized in archives and accompanied by masks defining their missingness.

## Reviewed internal pilot in the paper

The selected publication panels use the completed original pilot and the
separately registered clipped-bootstrap weight correction. Their quantities
are promoted only to `results/internalvalidation.json`; baseline result JSON
files retain their original values. The nominal main image is explicitly
`runs/response-aware-2026-10-07/voxels/volume_full.npz`, with both-position
coverage from its `views.npy`. Training-fold support and persistence have their
own fitted grids and scope. The author-supplied viewer render
`paper-draft/figures/voxels.png` is a separately labelled conditional box illustration
(voxel field, conditional boxes, detector positions and acceptance frusta).

```bash
make internal-selected
make internal-paper TECTONIC=runs/tools/tectonic
make arxiv TECTONIC=runs/tools/tectonic
```

Normal `make paper` and `make arxiv` use this same reviewed publication path.
They require the completed original/corrective archives and the archived baseline
figures; a fresh checkout must restore or generate those reviewed inputs first.
These publication targets never run baseline analysis again. The selected summary
binds all 16 consumed source hashes and their selected roles, baseline JSON
hashes, and nominal reconstruction metadata. Every normal paper/archive build
checks those identities before copying panels or compiling, including when its
PDFs already exist. Changed or missing inputs require a new reviewed promotion.
`make all` completes the analysis/viewer before this guarded build. The default reviewed selection lives in
`runs/figure-review/selected-paper-publication-2026-10-14-fix2/`. To create a new selection,
set `IVFIGOUT` to a new directory and `IVSUMMARY` to a new JSON path outside
`results/`. Set `IVPAPERARCHIVE`, `IVCORRECTION`, and `IVNOMINAL` to the intended
source bundles, then run `make internal-selected` with those variables. Review
the new panels, source hashes and scalars before copying that JSON to
`results/internalvalidation.json`; then build with the same `IVFIGOUT` and source
arguments. Existing output directories are refused by the renderer. Selected
paths are checkout-relative where possible, so identical relocated archives
retain their identity; changed bytes still fail the guard.
The generated paper is `paper-draft/generated/paper.pdf`; its self-contained LaTeX
source archive is `paper-draft/generated/arxiv.tar.gz` (`arxiv-internal` is an alias).

The full original diagnostic set is under
`runs/figure-review/pilot-2026-10-13-a-2026-10-14/`: 16 per-view prediction
panels, all 48 declared support settings and eight fold-volume images, outcome
and recovery plots, and separately labelled persistence groups. The original
Poisson-weight sensitivity is retained as a numerical failure, while corrected
weight evidence is identified as a separate registered comparison. Neither
bundle supplies external geometry, calibrated physical depth, or posterior
confidence. Count and angular summaries remain separate descriptive checks
using repeated data; the pilot's negative vertical and detection findings are
reported in the manuscript.

The original pilot did not retain its ten synthetic voxel fields or solver
histories. The registered recovery trace (`runs/internal-validation/recovery-trace-2026-10-14/registration.json`)
replays the same ten noisy cases and two known-geometry controls as a separate
supplement. Its comparison (`comparison-adjudicated.json` in the same directory)
checks every original outcome field except elapsed time: all 12 agree within
the registered tolerances. The raw comparison retains 32 matching NaN pairs.
Each noisy case has simulated counts, input metadata, a fitted volume, row
weights, and solver diagnostics; each direct control has its fit inputs and
volume. These are fixed-budget 150-iteration reconstructions;
the solver history does not establish convergence. The original findings and
29 promoted paper scalars are unchanged.

The support diagnostic supplement (`support-supplement/registration.json` in the same directory)
records polynomial coefficients, powers, excluded rows, and eligible rows for
all eight folds and six settings. Its corrected comparison reproduces all 48
original masks exactly. The first rebuild, which omitted angular observation
masks, is retained in `attempt-1/` with its correction note and amendment record.


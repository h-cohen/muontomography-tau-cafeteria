# Muon tomography of the TAU cafeteria ceiling

Code, data and analysis for *Seeing a Ceiling with Cosmic Muons: Three-Dimensional Imaging
from Two Views*.

One four-plane scintillator tracker recorded cosmic muons at two positions under the concrete
ceiling of the Tel Aviv University cafeteria, and for 981 h on the roof as an open-sky
reference. Dividing each room exposure by the open-sky run of the same detector gives angular
opacity maps in which the ceiling beams appear as sharp stripes. The two views are inverted
into a three-dimensional voxel field of effective opacity, the main result, and used to measure
the height of the ceiling plane, the beam pitch and, under an explicit array model, the beam
depth.

## Results

Production analysis (`results/production/`, experiment E06 with the E07 budget):

| Quantity | Value | Note |
|---|---|---|
| 3D effective-opacity field | 91 × 85 × 40 voxels of 0.2 m | repeated beams where both positions see the ceiling |
| Beam-centre height z_y | 6.91 ± 0.73 m | above the tracker plane; pose dominates the error |
| Joint and autofocus heights | 6.76 ± 1.61 m, 7.42 ± 0.92 m | consistent with one ceiling plane |
| Beam pitch | 1.56 ± 0.34 m | from the angular period (0.2313) and the height |
| Beam depth h | 1.46 ± 0.94 m | conditional on a continued-array model |
| Open-sky azimuthal modulation | 6.4% peak-to-peak at tan θ = 0.5 | measured from two roof orientations |

Not established by these data: the physical beam depth from the voxel image (two views resolve
height only to about 0.5 m here), an absolute height above the floor, and mass density (voxel
values are opacities per metre). Held-out checks reuse the data and are descriptive. The
on-site tape values (bottom 7.3 m, depth 1.2 m) are comparisons, never fit inputs.

The method is written up in full in [docs/METHOD.md](docs/METHOD.md).

## Repository

```
src/cafetomo/        analysis package: raw data, sky reference, opacity, forward model,
                     solver, pose, heights, depth, bootstrap, validation, export
configs/             pipeline settings (cafeteria.yaml; production3d.yaml for the paper's 3D)
data/                DAQ angular histograms of both positions and the roof (raw events are external)
experiments/         one directory per experiment (spec.md + scripts), results.jsonl run ledger
results/             promoted results: top level for the short draft, production/ for the paper
viewer/              interactive viewers: WebGL (viewer/src) and three.js studio (viewer/studio)
paper-draft/         short reviewed draft and every figure script (figures/make_*.py)
paper-production/    production paper (Overleaf, git submodule)
tests/               pytest suite and viewer browser tests
docs/                METHOD, PIPELINE, REPRODUCE, VIEWER
```

Generated outputs go to `runs/` (not tracked).

## Quick start

Requirements: Python ≥ 3.12 with [uv](https://docs.astral.sh/uv/), GNU make ≥ 4.3, Node ≥ 24
(viewer tests only).

```bash
uv sync
make test                                           # lint, unit tests, viewer tests
make all FAST=1                                     # smoke run of the whole chain into runs/fast/
make viewer && xdg-open runs/viewer.html            # full baseline analysis and viewer (~6 h)
```

All stages, the raw-event chain and the paper builds: [docs/PIPELINE.md](docs/PIPELINE.md).
Reproducing every result from a fresh clone: [docs/REPRODUCE.md](docs/REPRODUCE.md).
Viewers: [docs/VIEWER.md](docs/VIEWER.md).

## Research records

The project is run with the [research starter kit](https://github.com/h-cohen/claude-research-starter-kit)
workflow; the repository is its own lab notebook:

| File | Content |
|---|---|
| [STATE.md](STATE.md) | where the project stands and the next action |
| [RESEARCH.md](RESEARCH.md) | question, hypotheses, scope and the decisions log |
| [EXPERIMENTS.md](EXPERIMENTS.md) | experiment registry E00–E09 with run IDs and key results |
| [PAPER.md](PAPER.md) | claims-to-evidence ledger and limitations |
| [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md) | rules for the orchestrating and the worker agents |

Preregistered studies (E04, E05, E07) keep their registration text unchanged in `spec.md`.

## Citation and license

See [CITATION.cff](CITATION.cff). Code under the MIT license ([LICENSE](LICENSE)).

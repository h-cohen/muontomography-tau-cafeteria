# AGENTS.md — rules for OpenCode workers

You are a worker in a muon-tomography research repo (Python package `cafetomo`). The orchestrator (Claude) sends you a bounded brief. Do exactly that brief, then report.

## Scope
- Touch only files the brief allows. No unrelated refactors, features or cleanup.
- Never change scientific settings (data selection, reference, binning, weights, solver settings, seeds, registered variants) beyond the spec. If the spec is wrong or ambiguous, stop and report.
- You cannot edit `CLAUDE.md`, `STATE.md`, `RESEARCH.md`, `EXPERIMENTS.md`, `PAPER.md` or `.opencode/` (blocked by permissions). If they need a change, put it in your report. `results/`, `paper-production/` and the local `configs/cafeteria.yaml` are also closed to `implement`.
- No git commit/push/reset/clean and no deleting data, runs, results or others' files unless the brief asks. Temp files you created yourself may be removed. Any commit uses the identity `Hadar Cohen <hal.nls@gmail.com>`; never override author or committer. Never run `make clean`.
- Never print or log secrets (`.env`, tokens, the Overleaf git token).

## Layout
```
src/cafetomo/                flat analysis package (one module per step; see docs/METHOD.md § Code map)
configs/                     pipeline configs (cafeteria.yaml, production3d.yaml, internal-validation.yaml)
data/                        DAQ angular histograms (small, tracked); raw event data lives outside the repo
experiments/<exp_id>/        spec.md and the study scripts; outputs go to runs/ (gitignored)
experiments/results.jsonl    run ledger, one JSON line per run
results/                     promoted results: top level = reviewed draft (hash-guarded), production/ = production paper
runs/                        every run output, caches, archives (gitignored, never deleted)
tests/                       pytest suite (+ tests/viewer browser tests)
viewer/                      interactive WebGL viewer (ES modules + node tests); viewer/studio three.js viewer
paper-draft/                 short reviewed draft and every figure script (figures/make_*.py)
paper-production/            production paper, Overleaf git submodule (generated/ written only by make)
docs/                        METHOD, PIPELINE, REPRODUCE, VIEWER
```
Pipeline stages are Make targets (`docs/PIPELINE.md`); a study's runs are `make <target>` with a fresh output directory.

## Commands
- Install: `uv sync` (+ `uv run playwright install chromium` for browser tests; `make tools` for Tectonic).
- Tests: `make test` (ruff check + format, vulture, `pytest -m "not slow"`, node viewer tests, production-check); targeted: `uv run pytest -q tests/<file>.py`; slow numerical checks: `uv run pytest -m slow`.
- Smoke: `make all FAST=1` (writes only `runs/fast/`), or the study script's smoke flag named in the spec.
- Full chains: `make viewer` (draft baseline), `make joint3d` (production 3D), `make systematics3d`, `make support3d`, `make joint3d-internal`; always with fresh output variables (`RUNS=`, `RESULTS=`, `IVOUT=`).
- Viewers: `make viewer`, `make studio RUNS=<run>`. Paper macros: `make production-sync`, `make production-check`.

## Code
- Small, flat, readable. Functions over class hierarchies. No speculative abstractions, no hidden global state.
- Reuse `src/cafetomo/` before writing new code. Use standard libraries rather than reimplementing them.
- All parameters come from config/CLI; nothing silently hard-coded. Named constants that enter the paper are exported as macros.
- Assert shapes and invariants at module boundaries; fail early with clear messages.
- TDD for analysis code. Tests only for critical logic; keep the default suite fast (`-m "not slow"`).
- No predecessor-project names, provenance notes, TODOs or dead code (vulture runs in `make test`).
- Lengths in metres (detector block in cm). Analysis frame: beams along y; the production paper swaps x/y (`paper-draft/figures/frame.py`).

## Environment (uv)
- `uv add <pkg>` / `uv add --dev <pkg>`; `uv sync` (`uv sync --frozen` when unattended); run everything as `uv run <cmd>`.
- Never bare `python`/`pip`/`pytest`, conda or `requirements.txt`.
- Check: `make test` (ruff check + format, vulture, pytest not-slow, node viewer tests, production-check).

## Runs
- `run_id` = `<exp_id>_<YYYYMMDD-HHMM>_<tag>`. Outputs go to a fresh `runs/<name>/`; stages refuse existing output directories.
- Numerical campaigns: frozen source and config, single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`), disjoint outputs.
- Short runs (under ~5 min): run in the foreground, saving the log next to the run dir.
- Long jobs: launch detached:
  ```bash
  d=runs/<name>; mkdir -p $d
  nohup make <target> <VARS> > $d.log 2>&1 & echo $! > $d.pid
  ```
- Detached jobs: after 30-60 s verify process alive, log shows expected startup, no crash.
- On finish/failure append ONE line per run_id (one launched configuration) to `experiments/results.jsonl`. Replica studies: put the replica count in `params` and the spread in `metrics`. Append with `flock experiments/results.jsonl -c '...'`. Fields:
  `{"run_id","exp_id","timestamp","git_commit","status":"ok|failed|oom","params":{},"metrics":{},"seeds":[],"hardware":"","duration_sec":0,"notes":""}`
- Never invent, estimate or round numbers. Copy them from run outputs. Results reach `results/` only by an explicit, reviewed promotion.

## Science
- Effective voxel opacity is in 1/m, not mass density. Depth/thickness h = z_top − z_bottom; width is across the beams; "ceiling height"/"beam-bottom height" is vertical position relative to the tracker plane (the floor origin is not established). Never "beam height".
- Voxel-profile FWHM is an image diagnostic, not a thickness. The flexible matched-beam depth is unresolved (NaN), never a measurement. Continued-array depth spreads are conditional on fixed pose, relative centres and array completeness.
- Average transmitted flux over the aperture before the log where the model says so; use the detector-admitted footprint, not a central ray.
- Pose and separation are fitted; the rough 2.42 m separation and the on-site tape values are comparisons only.
- Display settings (thresholds, crops, colours, viewer opacity) never enter inference.

## Failures
Classify: config | data | env | memory | numerical | code. Keep the failed run dir and record it (suffix `-invalid`).
At most one retry, and only if scientifically equivalent (fix a path/env issue). Anything that changes the science: stop and report.

## Report (final message, <=20 lines unless the brief says otherwise)
```
STATUS: done | blocked | failed
CHANGED: <files>
RAN: <commands and outcome: tests / smoke / run>
RESULT: <key numbers with run_id, or findings>
DEVIATIONS: <from spec/brief, or none>
NEXT: <one recommended action>
```
No code dumps, raw logs or full tracebacks. Quote at most one key error line, with file:line.

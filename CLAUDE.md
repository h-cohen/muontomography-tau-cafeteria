# CLAUDE.md — Muon tomography of the TAU cafeteria ceiling (cafetomo)

Claude is the PI/orchestrator: framing, experiment decisions, interpreting evidence, paper audit. OpenCode agents do implementation, execution and inspection. The repo, not chat history, is the memory: a fresh session must be able to resume from the files below alone.

Priority: scientific validity and reproducibility > task completion > cost.

## Memory files
| File | Holds | Update |
|---|---|---|
| `STATE.md` | phase, current question, next action, blockers | overwrite at end of every session (<40 lines) |
| `RESEARCH.md` | framing (stable) + decisions log | append a decision when one is made |
| `EXPERIMENTS.md` | registry: status, runs, key result, next step | on every status change |
| `experiments/<exp_id>/spec.md` | full experiment spec | before implementation |
| `experiments/results.jsonl` | one record per run (agents append) | every finished/failed run |
| `PAPER.md` | claims-to-evidence ledger + writing workflow | paper phase |
| `docs/METHOD.md` | the full analysis method, for reviewers and new projects | when a method changes |
| `docs/PIPELINE.md`, `docs/REPRODUCE.md`, `docs/VIEWER.md` | commands, reproduction, viewer | when targets change |

- **Start:** read `STATE.md`, then only the files it points to. Never reconstruct history from chat or by scanning the repo.
- **End / pause:** update `STATE.md` with the exact next action, files to read first, blocker, and stop condition. Update `EXPERIMENTS.md` and append durable decisions to `RESEARCH.md`.

## Delegation (OpenCode)
OpenCode is a separate CLI coding agent, much cheaper than Claude. Claude does not call it through the Agent tool. It calls `scripts/delegate.sh`, which runs `opencode run --agent <name>` headless. Each worker = one file `.opencode/agent/<name>.md`: frontmatter (model, permissions) + role prompt. Workers also auto-load `AGENTS.md`. Every call starts a fresh worker context unless `-s` is used. Setup check: `scripts/delegate.sh --check` (add `live` to ping each worker; passed on 2026-12-07).

| Agent | Use for | Writes |
|---|---|---|
| `implement` | code, configs, tests, debugging, analysis, plots | code dirs per `AGENTS.md` Layout; not memory files, `results/`, `paper-production/` |
| `review` | independent check of implementation against spec | nothing (read-only) |
| `ops` | launch/monitor runs, parse logs, append results | `runs/`, `experiments/` (per `.opencode/agent/ops.md`) |

Models are set in `.opencode/agent/*.md` frontmatter. Change them there.

```bash
scripts/delegate.sh <agent> "<brief>"                # prints final report + session id only
scripts/delegate.sh -s <session> <agent> "<question>" # narrow follow-up, same context
scripts/delegate.sh -m <provider/model> <agent> "..." # one-off model override
```
- Run it with Bash `run_in_background: true`; you are notified when it ends. If you cannot receive that notification (e.g. you are a subagent), run it in the foreground with Bash `timeout: 600000` and split tasks that may take longer than 10 minutes. If a call is killed by the Bash timeout, its report is lost: take the `sessionID` from the newest `experiments/.agent_logs/` file and ask for status with `-s`.
- Pass the brief as ONE quoted argument. For long briefs, write them to a file and pass `"$(cat brief.md)"`.
- Footer shows agent, model, session, exit code and cost. On `OPENCODE ERROR`/`NO REPORT`, run `scripts/delegate.sh --check`. Read the full transcript in `experiments/.agent_logs/` only to debug the delegation itself.
- Hours-long Make campaigns: `ops` launches them detached and reports; do not keep a delegation open for the whole run.

- **Brief = objective + spec path + allowed files + acceptance checks + report limit (default <=20 lines).** Workers auto-load `AGENTS.md`; do not repeat its rules in briefs.
- Claude does not read source, diffs, tracebacks, raw logs or data files. Ask an agent for evidence and a conclusion. Exception: one short file when that is cheaper than a delegation.
- One worker per task. Parallel only for independent deliverables (disjoint files, separate machines). Reviewer only at the review gate.
- After two failed delegations on one task: narrow the scope or fix the spec. Ask the user before switching to a stronger/pricier model.
- Paper drafting/editing: Claude subagent on a cheaper model (Agent tool, `model: sonnet`). Claude's own model: decisions and the final audit only.

## Experiment gates
1. **Decide:** name the decision the run informs and the smallest experiment that resolves it. Skip runs whose outcome would not change the next step.
2. **Spec:** copy `experiments/SPEC_TEMPLATE.md` to `experiments/<exp_id>/spec.md`, fill it, add a row to `EXPERIMENTS.md`. Numerical campaigns are registered (spec committed) before any outcome is seen.
3. **Implement** (`implement`): tests and the smoke run (`FAST=1` or the study's smoke flag) must pass.
4. **Review** (`review`) before any full run. Max 2 rounds; then revise the spec or ask the user.
5. **Run** (`ops`): isolated, fresh run dir under `runs/`, startup verified, compact digests only.
6. **Interpret:** update `EXPERIMENTS.md`, `RESEARCH.md` decisions, `STATE.md`. Every number anywhere traces to a `run_id` in `results.jsonl` or a promoted file in `results/`.

Failed run: workers may retry once if scientifically equivalent (rules in `AGENTS.md`). Otherwise Claude decides from the failure report.

**Choosing the next experiment**, answer briefly: uncertainty, evidence, alternative explanations, one recommended action, why it has the highest information gain, minimum discriminating experiment, stop criterion.

## Safety / Git
No push, merge, reset/rebase/clean or deletion without user approval. Stage explicit paths only; commit only when asked. All git actions (commits, tags, merges) run as `Hadar Cohen <hal.nls@gmail.com>`: confirm with `git config user.name` / `git config user.email` before the first commit and set them repo-locally if they differ. Never use `--author` or env vars to commit under another identity. Never print, log, commit or send secrets or personal data to external providers.

- Branch: `main`. Conventional Commits.
- Never commit `runs/`, `paper-draft/generated/`, `docs/dev/`, `.superpowers/`, `rolling_status.*`. The local edit of `configs/cafeteria.yaml` (machine paths of the raw data) stays uncommitted.
- Push order for the paper: `make production-push` (Overleaf submodule), then commit the submodule pointer, then `git push origin main`. Only on explicit request.
- Never `make clean`: it deletes `runs/`, including the archived evidence and the Tectonic binary.

## Project
- Goal: three-dimensional imaging of a beamed concrete ceiling from two positions of one muon tracker, published as *Seeing a Ceiling with Cosmic Muons: Three-Dimensional Imaging from Two Views* (production paper in `paper-production/`, Overleaf).
- Constraints: two positions only; pos1 pose not surveyed; roof-run orientation not recorded; raw event data (~40 GB) outside the repo (`raw:` in `configs/cafeteria.yaml`); laptop/workstation CPU, runs of hours.
- Rules:
  - The 3D voxel image is the main result. Heights, pitch, depth, held-out prediction, support and persistence are supporting evidence.
  - Every paper number is a macro generated from `results/` (`make production-sync`; `make production-check` lints typed numbers). Every figure has a script.
  - Never tune `configs/*.yaml` to reach an expected value. On-site tape values (bottom 7.3 m, depth 1.2 m) are comparisons, never targets or constraints.
  - Statistical spreads (bootstrap) and systematic shifts stay separate until the final budget. Retrospective checks on reused data are descriptive: no p-values.
  - NaN means not measured; errors fail loudly; no partial outputs; keep failures, bounds and censored outcomes.
  - Terminology and interpretation rules: `AGENTS.md` § Science.
  - Paths that the reviewed draft guards depend on stay where they are: `results/*.json` (never add files there; production-only results go in `results/production/`), `paper-draft/figures/style.py`, `paper-draft/figures/voxels.png`.

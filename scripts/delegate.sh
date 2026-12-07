#!/usr/bin/env bash
# Run an OpenCode agent headless and print only its final report + session id.
# Usage: scripts/delegate.sh [-s SESSION_ID] [-m provider/model] <agent> "<brief>"
# Full event stream is saved to experiments/.agent_logs/<timestamp>_<agent>.jsonl
set -uo pipefail
cd "$(dirname "$0")/.."

extra=()
while getopts "s:m:" opt; do
  case $opt in
    s) extra+=(--session "$OPTARG") ;;
    m) extra+=(--model "$OPTARG") ;;
    *) echo "usage: $0 [-s session] [-m model] <agent> \"<brief>\"" >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
agent=${1:?agent name required}
brief=${2:?brief required}

mkdir -p experiments/.agent_logs
log="experiments/.agent_logs/$(date +%Y%m%d-%H%M%S)_${agent}.jsonl"
opencode run --agent "$agent" --format json ${extra[@]+"${extra[@]}"} "$brief" >"$log" 2>&1
rc=$?

python3 - "$log" "$rc" <<'PY'
import json, sys
path, rc = sys.argv[1], sys.argv[2]
session, steps, tin, tout, cost, other = None, [], 0, 0, 0.0, []
for line in open(path, errors="replace"):
    try:
        ev = json.loads(line)
    except ValueError:
        other.append(line.rstrip())
        continue
    session = ev.get("sessionID", session)
    part = ev.get("part", {})
    if ev.get("type") == "step_start":
        steps.append([])
    elif ev.get("type") == "text" and part.get("text"):
        if not steps:
            steps.append([])
        steps[-1].append(part["text"])
    elif ev.get("type") == "step_finish":
        tok = part.get("tokens", {})
        tin += tok.get("input", 0)
        tout += tok.get("output", 0)
        cost += part.get("cost", 0) or 0
texts = [s for s in steps if s]
if texts:
    print("\n".join(texts[-1]).strip())
else:
    print("NO REPORT. Last log lines:")
    print("\n".join(other[-15:]))
print(f"\n-- session {session} | exit {rc} | tokens in {tin} out {tout} | cost {cost:.4f} | log {path}")
PY
exit $rc

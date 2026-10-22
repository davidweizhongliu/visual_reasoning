#!/bin/bash
# Launch the agent evaluation (Claude Code + Fable 5.1, Codex + GPT-6 Astra)
# over the fable_test_data subset.
#
#   ./run_agents.sh              # both agents in the background
#   ./run_agents.sh fable        # one agent
#   ./run_agents.sh status       # progress and whether anything is running
#   ./run_agents.sh stop         # stop cleanly (by PID, never by pattern)
#
# Runs on a login node on purpose: compute nodes have no outbound HTTPS, and
# both CLIs need to reach their APIs. No GPU required.
#
# Env overrides: WORKERS (default 4), LIMIT, VIDEO, QGREP, TIMEOUT.

set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EVAL_DIR"

# Both CLIs live in ~/.local/bin, which a non-interactive shell may not have.
export PATH="$HOME/.local/bin:$PATH"
PY="${PY:-/scratch/gpfs/KARTHIKN/dl3533/conda/envs/llava-ov2/bin/python}"
WORKERS="${WORKERS:-3}"
AGENTS=(fable astra)

mkdir -p logs

# TAG separates corpora (e.g. TAG=full for the whole VSTAT tree). It has to be
# reflected in every derived filename, or status/progress would report on a
# different run's predictions file than the one being written.
SLUG="${TAG:+_$TAG}"

pidfile() { echo "logs/agent_$1${SLUG}.pid"; }
logfile() { echo "logs/agent_$1${SLUG}.log"; }
outfile() { echo "results/agent_predictions_$1${SLUG}.jsonl"; }

running() {
  # Alive only if the pidfile exists AND that PID is still ours. Guards against
  # a stale pidfile from a crashed run.
  local pf; pf="$(pidfile "$1")"
  [[ -f "$pf" ]] && kill -0 "$(cat "$pf")" 2>/dev/null
}

progress() {
  local out; out="$(outfile "$1")"
  [[ -f "$out" ]] && wc -l < "$out" | tr -d ' ' || echo 0
}

total_questions() {
  # Counts only questions whose video is actually on disk, and honours a
  # DATASET override so the denominator matches what the runner will attempt.
  "$PY" - <<'EOF'
import json, os, yaml
cfg = yaml.safe_load(open("config.yaml"))
root = os.environ.get("DATASET", cfg["agent_dataset"])
with open(os.path.join(root, "vstat_qa_clean.json")) as f:
    data = json.load(f)["data"]
qs = [q for task in data.values() for q in task]
print(sum(1 for q in qs if os.path.exists(os.path.join(root, q["video_path"]))))
EOF
}

preflight() {
  local agent="$1" fail=0
  [[ -x "$PY" ]] || { echo "  MISSING python: $PY"; fail=1; }
  case "$agent" in
    fable)
      command -v claude >/dev/null || { echo "  MISSING 'claude' on PATH"; fail=1; }
      # Claude Code is run with --bare, which reads ANTHROPIC_API_KEY only:
      # OAuth and keychain are deliberately ignored so the run can't depend on
      # this machine's login state.
      [[ -n "${ANTHROPIC_API_KEY:-}" ]] || { echo "  MISSING ANTHROPIC_API_KEY (--bare needs it)"; fail=1; }
      ;;
    astra)
      command -v codex >/dev/null || { echo "  MISSING 'codex' on PATH"; fail=1; }
      # codex reads its key from CODEX_HOME/auth.json, not the environment.
      [[ -f "${CODEX_HOME:-$HOME/.codex}/auth.json" ]] || {
        echo "  MISSING codex auth (run: codex login --with-api-key)"; fail=1; }
      ;;
  esac
  return $fail
}

launch() {
  local agent="$1"
  if running "$agent"; then
    # Two processes appending to one predictions file would each hold a stale
    # resume set, duplicating work and rows. Refuse rather than corrupt.
    echo "$agent: already running (pid $(cat "$(pidfile "$agent")")) -- not launching a second"
    return 0
  fi
  if ! preflight "$agent"; then
    echo "$agent: preflight failed, skipping"
    return 1
  fi

  local done_n total
  done_n="$(progress "$agent")"
  total="$(total_questions)"

  AGENT="$agent" WORKERS="$WORKERS" \
    nohup "$PY" inference/agent_evaluation.py >> "$(logfile "$agent")" 2>&1 &
  echo $! > "$(pidfile "$agent")"
  echo "$agent: pid $! ($done_n/$total already done, resuming; $WORKERS workers)"
}

status() {
  local total; total="$(total_questions)"
  for agent in "${AGENTS[@]}"; do
    local state="stopped"
    running "$agent" && state="RUNNING (pid $(cat "$(pidfile "$agent")"))"
    printf '  %-6s %-26s %s/%s answered\n' "$agent" "$state" "$(progress "$agent")" "$total"
  done
  local incomplete
  incomplete="$(find results/agent_traces -mindepth 2 -type d \
      '!' -exec test -e '{}/transcript.txt' ';' -print 2>/dev/null | wc -l | tr -d ' ')"
  [[ "$incomplete" != "0" ]] && echo "  note: $incomplete trace dir(s) without a transcript (killed mid-run)"
  return 0
}

stop() {
  for agent in "${AGENTS[@]}"; do
    if running "$agent"; then
      local pid; pid="$(cat "$(pidfile "$agent")")"
      # Kill the process group so in-flight `claude`/`codex` children go too.
      # Never `pkill -f agent_evaluation`: that pattern also matches the shell
      # that invoked it, so it kills the caller's own terminal.
      kill -- "-$(ps -o pgid= "$pid" | tr -d ' ')" 2>/dev/null || kill "$pid" 2>/dev/null || true
      rm -f "$(pidfile "$agent")"
      echo "$agent: stopped (pid $pid)"
    else
      echo "$agent: not running"
    fi
  done
  echo "orphaned workdirs: rm -rf $EVAL_DIR/agent_tmp/*"
}

case "${1:-both}" in
  status) status ;;
  stop)   stop ;;
  fable|astra) launch "$1" ;;
  both)
    for agent in "${AGENTS[@]}"; do launch "$agent"; done
    echo
    echo "monitor:  tail -f $EVAL_DIR/logs/agent_fable.log"
    echo "progress: $EVAL_DIR/run_agents.sh status"
    echo "stop:     $EVAL_DIR/run_agents.sh stop"
    echo
    echo "grade when done:"
    echo "  $PY grading/grade_lmms_eval.py results/agent_predictions_fable.jsonl"
    echo "  $PY grading/grade_lmms_eval.py results/agent_predictions_astra.jsonl"
    echo "  (LLaVA on the same 77 questions: 33.6%)"
    ;;
  *) echo "usage: $0 [both|fable|astra|status|stop]"; exit 2 ;;
esac

#!/usr/bin/env bash
# Start (or resume) a coursework part inside a detached tmux session, so it keeps running after you
# disconnect from SSH. Activate the environment first:
#
#   conda activate crisismmd-ucl-gpu
#   bash ucl/start_task.sh A                 # Part A
#   bash ucl/start_task.sh B                 # Part B
#   bash ucl/start_task.sh C                 # Part C2 (generalisation to a new disaster)
#   bash ucl/start_task.sh A --dry-run       # extra arguments go to scripts/run_task.py
#
# Then:  tmux attach -t crisismmd-A    (detach again with Ctrl-b then d; the run keeps going)
# Everything printed is also saved to logs/console/part<P>_<timestamp>.log
set -euo pipefail
cd "$(dirname "$0")/.."

part="${1:-}"; shift || true
case "$part" in
  A|a) task=informative; part=A ;;
  B|b) task=humanitarian; part=B ;;
  C|c) task=event_shift; part=C ;;
  *) echo "usage: bash ucl/start_task.sh A|B|C [run_task.py options]" >&2; exit 2 ;;
esac

python_bin="$(command -v python || true)"
if [[ -z "$python_bin" ]] || ! "$python_bin" -c "import codecarbon, torch; assert codecarbon.__version__ == '3.3.2' and torch.__version__.startswith('2.5.1')" 2>/dev/null; then
  echo "The crisismmd-ucl-gpu environment is not active. Run:  conda activate crisismmd-ucl-gpu" >&2
  exit 1
fi
command -v tmux >/dev/null || { echo "tmux is not installed on this machine." >&2; exit 1; }

session="crisismmd-$part"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "tmux session '$session' already exists (a run may still be going)."
  echo "Attach with:  tmux attach -t $session      or close it first with:  tmux kill-session -t $session"
  exit 1
fi

mkdir -p logs/console
log="logs/console/part${part}_$(date -u +%Y%m%dT%H%M%SZ).log"
extra=""
for arg in "$@"; do extra+=" $(printf '%q' "$arg")"; done   # no arguments -> nothing (not an empty '' argument)
cmd="cd $(printf '%q' "$PWD") && $(printf '%q' "$python_bin") -u scripts/run_task.py --task $task$extra 2>&1 | tee -a $log; \
status=\${PIPESTATUS[0]}; echo; echo \"run_task.py exited with status \$status (log: $log)\"; \
echo \"This tmux window stays open; press Ctrl-d or type exit to close it.\"; exec bash"
tmux new-session -d -s "$session" -x 200 -y 50 "bash -c $(printf '%q' "$cmd")"
echo "Started Part $part in tmux session '$session'."
echo "  watch it:      tmux attach -t $session     (detach: Ctrl-b then d)"
echo "  console log:   $log"
echo "  quick status:  bash ucl/status.sh"

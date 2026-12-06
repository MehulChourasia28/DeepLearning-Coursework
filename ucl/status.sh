#!/usr/bin/env bash
# Quick progress check without attaching to tmux:  bash ucl/status.sh [member prefix, default UCLGPU]
cd "$(dirname "$0")/.." || exit 1
member="${1:-UCLGPU}"
echo "== tmux sessions"; tmux ls 2>/dev/null || echo "(none)"
echo; echo "== GPU"; nvidia-smi --query-gpu=name,utilization.gpu,power.draw,temperature.gpu,clocks.sm,memory.used --format=csv 2>/dev/null
echo; echo "== runs for $member by status"
python - "$member" <<'EOF'
import json, sys, collections, pathlib
member = sys.argv[1]
rows = [json.loads(p.read_text()) for p in sorted(pathlib.Path("logs/runs").glob(f"{member}_*/summary.json"))]
count = collections.Counter((r.get("coursework_part"), r.get("activity"), r.get("run_type"), r.get("run_status")) for r in rows)
for (part, activity, run_type, status), n in sorted(count.items(), key=str):
    print(f"  part {part}  {activity:18s} {run_type:12s} {status:14s} {n}")
latest = max(rows, key=lambda r: r.get("started_at") or "", default=None)
if latest:
    print(f"\n  latest: {latest['experiment_id']}  status={latest['run_status']}  epochs={latest.get('epochs_completed')}")
EOF
latest_log=$(ls -t logs/console/*.log 2>/dev/null | head -1)
if [[ -n "$latest_log" ]]; then echo; echo "== last lines of $latest_log"; tail -n 15 "$latest_log"; fi

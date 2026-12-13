#!/usr/bin/env python3
"""Record this machine's idle power with the group run logger.

CodeCarbon measures the whole machine, so this is the background draw we separate
out in the scaling analysis. Close other programs and leave it alone while it runs.

  python scripts/idle_baseline.py            # 60 s
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crisismmd import experiment  # noqa: E402


# file it under the part's own task, e.g. B -> five_class_humanitarian
PART_TASK = {part: experiment.TASK_NAMES[task] for task, part in experiment.TASK_PART.items()}


def main():
    """Record the machine's idle power for a fixed time with the run logger."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--part", default="A", help="coursework part to file the record under")
    parser.add_argument("--task", default=None,
                        help="task name to file the record under (default: the part's task, e.g. B -> "
                             "five_class_humanitarian)")
    parser.add_argument("--member", default=os.environ.get("CRISISMMD_MEMBER"))
    parser.add_argument("--rerun-of", default=None, help="experiment_id this run repeats, if any")
    parser.add_argument("--rerun-reason", default=None, help="error, planned replication, changed configuration, ...")
    args = parser.parse_args()
    if not args.member:
        parser.error("set --member or export CRISISMMD_MEMBER (e.g. SHC)")
    experiment.enter_repo_root()
    from scripts.run_logger import RunLogger, new_run_config

    task = args.task or PART_TASK.get(args.part.upper()[:1], "binary_informativeness")
    config = new_run_config("templates/idle_baseline_config.json", f"{args.member}_{args.part}_idle_baseline",
                            coursework_part=args.part, task=task, baseline_seconds=args.seconds,
                            rerun_of=args.rerun_of, rerun_reason=args.rerun_reason)
    print(f"Measuring idle draw for {args.seconds} s: please don't use the computer...", flush=True)
    # the script just sleeps while CodeCarbon measures the whole machine
    with RunLogger(config, root=experiment.LOG_ROOT) as run:
        time.sleep(run.config["baseline_seconds"])
    print(run.describe())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pull the teammates' run records straight from their git branches (nothing is checked out).

Their runs on their own laptops/desktop still count towards the group's energy, so they're
reported as development on other hardware. They stay out of logs/runs/ so they never mix
with the UCL GPU totals. Aayan's come from results/part_a/runs/*/run.json, Mehul's and
Helitha's from logs/runs/*/summary.json (Helitha's legacy SHC-A-* runs are already
converted there, so the old run.json files aren't read twice).

Writes teammate_runs.csv, teammate_summary.csv and teammate_hardware.csv to
results/environment/other_hardware/.

  git fetch origin
  python scripts/import_teammate_runs.py
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SOURCES = {  # member: (branch, record files)
    "Aayan": ("origin/Aayan", "results/part_a/runs/", "run.json"),
    "Mehul": ("origin/Mehul", "logs/runs/", "summary.json"),
    "helitha": ("origin/helitha", "logs/runs/", "summary.json"),
}
# fields kept from each record (Aayan's run.json and the logger's summary.json share these names)
COLUMNS = ["member", "branch", "branch_commit", "experiment_id", "coursework_part", "task", "run_type",
           "original_run_type", "activity", "workflow_stage", "model", "seed", "dataset_fraction",
           "epochs_completed", "batch_size", "execution_device", "cpu_model", "gpu_model", "ram_gb", "os",
           "runtime_seconds", "energy_kwh", "energy_kwh_low", "energy_kwh_high", "cpu_energy_kwh",
           "gpu_energy_kwh", "ram_energy_kwh", "cpu_energy_status", "gpu_energy_status",
           "carbon_intensity_gco2e_per_kwh", "emissions_kgco2e", "emissions_kgco2e_low", "emissions_kgco2e_high",
           "validation_macro_f1", "test_macro_f1", "run_status", "rerun_of", "rerun_reason", "tracker_name",
           "tracker_version", "measurement_method_id", "started_at", "finished_at"]


def git(*args):
    """Run a git command and return its output."""
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def records(member, branch, prefix, filename):
    """Read one member's run records straight from their branch."""
    commit = git("rev-parse", branch).strip()
    files = [f for f in git("ls-tree", "-r", "--name-only", branch, "--", prefix).splitlines()
             if f.endswith("/" + filename) and f.count("/") == prefix.count("/") + 1]  # <prefix><run>/<file>
    for f in files:
        r = json.loads(git("show", f"{branch}:{f}"))
        r.setdefault("workflow_stage", r.get("stage"))  # Aayan's records call it "stage"
        yield {**{c: r.get(c) for c in COLUMNS}, "member": member, "branch": branch, "branch_commit": commit}


def main():
    """Import every member's runs and write the three tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("results/environment/other_hardware"))
    args = parser.parse_args()
    # Every record from every branch, one row each
    rows = []
    for member, (branch, prefix, filename) in SOURCES.items():
        try:
            found = list(records(member, branch, prefix, filename))
        except subprocess.CalledProcessError as exc:
            print(f"warning: could not read {branch} ({exc.stderr.strip()}); run `git fetch origin` first",
                  file=sys.stderr)
            continue
        print(f"{member:8s} {branch:16s} {len(found):4d} runs")
        rows += found
    if not rows:
        raise SystemExit("no teammate records found")
    df = pd.DataFrame(rows, columns=COLUMNS).sort_values(["member", "started_at", "experiment_id"])
    dupes = df[df.duplicated(["member", "experiment_id"], keep=False)]
    if not dupes.empty:
        raise SystemExit(f"duplicate experiment IDs within a member: {dupes.experiment_id.tolist()}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "teammate_runs.csv", index=False)

    # Totals per member, part and stage, then the hardware each member used
    energy_cols = ["energy_kwh", "energy_kwh_low", "energy_kwh_high", "emissions_kgco2e",
                   "emissions_kgco2e_low", "emissions_kgco2e_high", "runtime_seconds"]
    for c in energy_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    summary = (df.groupby(["member", "coursework_part", "workflow_stage"], dropna=False)
               .agg(runs=("experiment_id", "size"), failed_runs=("run_type", lambda s: int((s == "failed").sum())),
                    missing_energy=("energy_kwh", lambda s: int(s.isna().sum())),
                    **{c: (c, "sum") for c in energy_cols}).reset_index())
    total = summary[energy_cols + ["runs", "failed_runs", "missing_energy"]].sum()
    summary.loc[len(summary)] = {"member": "TOTAL", **total.to_dict()}
    summary.to_csv(args.out_dir / "teammate_summary.csv", index=False)
    hardware = (df.groupby(["member", "execution_device", "cpu_model", "gpu_model", "tracker_name",
                            "tracker_version", "measurement_method_id"], dropna=False)
                .size().rename("runs").reset_index())
    hardware.to_csv(args.out_dir / "teammate_hardware.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Wrote {args.out_dir}/teammate_runs.csv, teammate_summary.csv, teammate_hardware.csv")


if __name__ == "__main__":
    main()

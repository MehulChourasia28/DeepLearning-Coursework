"""The group's full environmental reporting boundary (guidance 1 and 4.2): every computation from the first
model-development run, wherever it ran.

Sources:
  1. UCL RTX 4070 Ti SUPER, ground-truth runs (logs/runs/, member prefix UCLGPU): Parts A, B and C2
  2. UCL RTX 4070 Ti SUPER, superseded runs kept in logs/superseded/<label>/ (repeated after a fix)
  3. Teammates' development on their own hardware (results/environment/other_hardware/teammate_runs.csv,
     written by scripts/import_teammate_runs.py from the members' branches)

Outputs (results/environment/):
  group_boundary.csv  one row per source x part x workflow stage, subtotals per source, and the group total
  group_boundary.md   report-ready summary: E_group by source and stage, the guidance's wasted-compute ratio,
                      a reflective "avoidable compute" ratio that also counts superseded runs, and every exclusion

Energy on other hardware was measured with each member's own tracker setup and carbon intensity (recorded per
run in teammate_runs.csv), so it is not directly comparable with the UCL runs: it is added to the boundary total,
never to model comparisons.

Example:
  python scripts/group_boundary.py
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STAGES = ["development", "final_training", "evaluation", "part_c_extension", "artefact_production"]
SUMS = ["runtime_seconds", "energy_kwh", "energy_kwh_low", "energy_kwh_high",
        "emissions_kgco2e", "emissions_kgco2e_low", "emissions_kgco2e_high"]
COLUMNS = ["experiment_id", "coursework_part", "workflow_stage", "run_type", "activity", "run_status"] + SUMS


def records(pattern):
    rows = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(pattern)))]
    return pd.DataFrame(rows, columns=None)[COLUMNS] if rows else pd.DataFrame(columns=COLUMNS)


def load(member):
    sources = []
    ucl = records(REPO / "logs/runs" / f"{member}_*" / "summary.json")
    sources.append(("UCL RTX 4070 Ti SUPER: ground-truth runs (Parts A, B, C2)", "UCL RTX 4070 Ti SUPER", ucl))
    for folder in sorted((REPO / "logs/superseded").glob("*/")):
        old = records(folder / "*" / "summary.json")
        if len(old):
            sources.append((f"UCL RTX 4070 Ti SUPER: superseded ({folder.name.replace('_', ' ')})",
                            "UCL RTX 4070 Ti SUPER", old.assign(superseded=True)))
    teammates = REPO / "results/environment/other_hardware/teammate_runs.csv"
    if teammates.exists():
        t = pd.read_csv(teammates, dtype={"experiment_id": str})
        for member_name, g in t.groupby("member"):
            hardware = ", ".join(sorted({str(x) for x in g.gpu_model.fillna(g.cpu_model).dropna()}))[:80]
            sources.append((f"{member_name}: development on own hardware", hardware or "unknown",
                            g[[c for c in COLUMNS if c in g]]))
    return sources


def table(sources):
    rows = []
    for name, hardware, d in sources:
        d = d.copy()
        for c in SUMS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        failed = (d.run_type.astype(str) == "failed") | (d.run_status.astype(str) == "failed")
        for (part, stage), g in d.groupby(["coursework_part", "workflow_stage"], dropna=False):
            rows.append({"source": name, "hardware": hardware, "coursework_part": part, "workflow_stage": stage,
                         "runs": len(g), "failed_runs": int(failed[g.index].sum()),
                         **{c: g[c].sum() for c in SUMS}})
        rows.append({"source": name, "hardware": hardware, "coursework_part": "all", "workflow_stage": "SUBTOTAL",
                     "runs": len(d), "failed_runs": int(failed.sum()), **{c: d[c].sum() for c in SUMS}})
    out = pd.DataFrame(rows)
    sub = out[out.workflow_stage == "SUBTOTAL"]
    total = {"source": "GROUP TOTAL", "hardware": "all", "coursework_part": "all", "workflow_stage": "TOTAL",
             "runs": int(sub.runs.sum()), "failed_runs": int(sub.failed_runs.sum()),
             **{c: sub[c].sum() for c in SUMS}}
    out = pd.concat([out, pd.DataFrame([total])], ignore_index=True)
    out["energy_share"] = out.energy_kwh / total["energy_kwh"]
    # Keep the sources in load order (UCL ground truth, UCL superseded, teammates) with the total last; within
    # a source, parts A-C then stages in guidance order, subtotal last.
    source_rank = {name: i for i, name in enumerate(dict.fromkeys(out.source))}
    stage_rank = {s: i for i, s in enumerate(STAGES + ["SUBTOTAL", "TOTAL"])}
    key = (out.source.map(source_rank).astype(str).str.zfill(3) + "|" + out.coursework_part.astype(str)
           .str.replace("all", "~") + "|" + out.workflow_stage.map(stage_rank).fillna(-1).astype(int)
           .astype(str).str.zfill(2))
    return out.iloc[key.argsort(kind="stable")].reset_index(drop=True)


def ratios(sources):
    """Guidance 4.3: (E_failed + E_unreported exploratory) / E_total training. Every exploratory run is reported
    here, so that term is 0. The reflective ratio also counts superseded (avoidable) runs."""
    allruns = pd.concat([d.assign(superseded=d.get("superseded", False)) for _, _, d in sources], ignore_index=True)
    allruns["energy_kwh"] = pd.to_numeric(allruns.energy_kwh, errors="coerce")
    training = allruns[allruns.activity.astype(str) == "training"].energy_kwh.sum()
    failed = allruns[(allruns.run_type.astype(str) == "failed") | (allruns.run_status.astype(str) == "failed")]
    superseded = allruns[allruns.superseded.fillna(False).astype(bool)]
    return {"training_energy_kwh": training, "failed_energy_kwh": failed.energy_kwh.sum(),
            "failed_runs": len(failed), "superseded_energy_kwh": superseded.energy_kwh.sum(),
            "superseded_runs": len(superseded),
            "wasted_compute_ratio": failed.energy_kwh.sum() / training if training else None,
            "avoidable_compute_ratio": ((failed.energy_kwh.sum() + superseded.energy_kwh.sum()) / training
                                        if training else None)}


def markdown(out, r, method):
    wh = lambda x: f"{1000 * x:.2f}"
    g = lambda x: f"{1000 * x:.2f}"
    sub = out[out.workflow_stage.isin(["SUBTOTAL", "TOTAL"])]
    lines = ["# Group environmental boundary", "",
             "Every computation from the first model-development run (guidance 1 and 4.2), on every machine. "
             "Model comparisons use only the UCL ground-truth runs; this table is the footprint total.", "",
             "| Source | Hardware | Runs | Failed | Energy (Wh) [range] | Emissions (gCO₂e) [range] | Share |",
             "|---|---|---:|---:|---|---|---:|"]
    for _, x in sub.iterrows():
        bold = "**" if x.workflow_stage == "TOTAL" else ""
        lines.append(f"| {bold}{x.source}{bold} | {x.hardware} | {x.runs} | {x.failed_runs} | "
                     f"{bold}{wh(x.energy_kwh)}{bold} [{wh(x.energy_kwh_low)}–{wh(x.energy_kwh_high)}] | "
                     f"{g(x.emissions_kgco2e)} [{g(x.emissions_kgco2e_low)}–{g(x.emissions_kgco2e_high)}] | "
                     f"{x.energy_share:.0%} |")
    stage = (out[~out.workflow_stage.isin(["SUBTOTAL", "TOTAL"])].groupby("workflow_stage")
             .agg(runs=("runs", "sum"), energy_kwh=("energy_kwh", "sum"), emissions_kgco2e=("emissions_kgco2e", "sum"))
             .reindex([s for s in STAGES if s in set(out.workflow_stage)]))
    total = out[out.workflow_stage == "TOTAL"].iloc[0]
    lines += ["", "E_group by workflow stage, all sources (guidance 4.2):", "",
              "| Stage | Runs | Energy (Wh) | Emissions (gCO₂e) | Share |", "|---|---:|---:|---:|---:|"]
    for s, x in stage.iterrows():
        lines.append(f"| {s} | {int(x.runs)} | {wh(x.energy_kwh)} | {g(x.emissions_kgco2e)} | "
                     f"{x.energy_kwh / total.energy_kwh:.0%} |")
    lines += ["", "Wasted compute (guidance 4.3, a reflective indicator):", "",
              f"- (E_failed + E_unreported exploratory) / E_total training = {wh(r['failed_energy_kwh'])} Wh / "
              f"{wh(r['training_energy_kwh'])} Wh = **{r['wasted_compute_ratio']:.1%}** "
              f"({r['failed_runs']} failed runs; every exploratory run is reported, so that term is 0).",
              f"- Including the {r['superseded_runs']} superseded runs as avoidable: "
              f"({wh(r['failed_energy_kwh'])} + {wh(r['superseded_energy_kwh'])}) Wh / "
              f"{wh(r['training_energy_kwh'])} Wh = **{r['avoidable_compute_ratio']:.1%}**. They were repeated "
              "after logging fixes; testing the logging code on a data subset before the full run would have "
              "avoided them.", "",
              "Teammates' runs used their own hardware, trackers and carbon-intensity settings (per run in "
              "`results/environment/other_hardware/teammate_runs.csv`), so their figures are added to the "
              "boundary total but never compared with the UCL runs.", "",
              "Exclusions (declared):", "",
              f"- From the measurement method: {method.get('measurement_exclusions', '')}",
              "- Dataset download and preparation (`scripts/prepare_crisismmd.py`), as allowed by guidance 1.",
              "- Unit tests and pipeline dry runs on the UCL machine (seconds of CPU time; not tracked).",
              "- Pipeline tests run by the AI coding assistant on its own cloud CPU sandbox while the code was "
              "written (not group hardware; not measured).",
              "- Report writing and video production (guidance 1.2)."]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--member", default="UCLGPU")
    p.add_argument("--method", type=Path, default=REPO / "templates/measurement_method.json")
    p.add_argument("--out-dir", type=Path, default=REPO / "results/environment")
    args = p.parse_args()
    sources = load(args.member)
    out, r = table(sources), ratios(sources)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_dir / "group_boundary.csv", index=False)
    md = markdown(out, r, json.loads(args.method.read_text()))
    (args.out_dir / "group_boundary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

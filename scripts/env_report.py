#!/usr/bin/env python3
"""Environmental analysis beyond energy_figures.py, for one coursework part. Ported from Aayan's part_a/report.py
to the group run-logger records, plus machine-consistency evidence for the single-machine (UCL GPU) runs.

Run after `python -m scripts.aggregate_runs` (reads logs/run_log.csv). Writes to results/environment/part<P>/:

  model_dominance.csv        Table 2 with interpretation: test macro-F1, energy/emissions per seed and in total,
                             F1/kWh, F1/kgCO2e, marginal gCO2e per +1 macro-F1 point vs majority, and whether a
                             cheaper model scores at least as well ("environmentally dominated", guidance 4.4)
  marginal_comparisons.csv   Marginal carbon cost for the design comparisons (fusion vs single modality,
                             BiLSTM vs TextCNN swap; Part B: each imbalance intervention vs plain CE): (C_model - C_base) / (F1_model - F1_base)
  scaling_scenarios.csv      Guidance 6.6: measured, 10x and 100x data, plus a hyperparameter-search sensitivity
                             (guidance 6.4). Each run's energy is split into fixed (setup) and data-dependent
                             (training/inference loop) parts using setup_seconds / training_loop_seconds.
  scaling_by_stage.csv       The same split per workflow stage (fixed vs data-dependent vs experiment-dependent)
  storage_scaling.json       Cache, prediction and checkpoint sizes at 1x / 10x / 100x
  machine_consistency.csv/.json  Per-run hostname, GPU UUID, driver, CPU, cores, software and git commit;
                             the JSON lists the distinct values of each field (should be exactly one each)
  run_telemetry.csv          Per run, from logs/telemetry/*.csv: mean/max GPU SM clock, temperature, power,
                             utilisation, CPU frequency, throttling, other GPU processes, and the NVML-integrated
                             GPU energy next to CodeCarbon's GPU energy (cross-check)
  energy_by_model.png, energy_scaling.png, machine_consistency.png

With --part all (every part of the member together) it writes results/environment/all_parts/ instead: the group
total by part and workflow stage (energy_by_part_and_stage.csv, guidance 4.2), group-level 10x/100x scaling (the
shared feature extraction counted once), and machine consistency ACROSS parts (git_commit is expected to differ
between parts and is listed separately; every other field must have one value).

Examples:
  python scripts/env_report.py --part A --member UCLGPU
  python scripts/env_report.py --part all --member UCLGPU
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crisismmd import experiment, plotting  # noqa: E402

plt = plotting.plt
DONE = {"completed", "early-stopped"}
STAGES = ["development", "final_training", "evaluation", "part_c_extension", "artefact_production"]
NAMES = {"majority": "Majority class", "text_textcnn": "Text (TextCNN)", "text_bilstm": "Text (BiLSTM)",
         "image": "Image (ResNet18)", "fusion_textcnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)",
         # Part B: imbalance interventions (class-weighted loss on every modality; weighted sampler on fusion)
         "text_textcnn_weighted_loss": "Text (TextCNN) + weighted loss",
         "image_weighted_loss": "Image (ResNet18) + weighted loss",
         "fusion_textcnn_weighted_loss": "Fusion (TextCNN) + weighted loss",
         "fusion_textcnn_weighted_sampler": "Fusion (TextCNN) + weighted sampler",
         # Part C2: event-balanced sampling (the change) and uniform resampling (the controlled ablation)
         "fusion_textcnn_event_balanced": "Fusion (TextCNN) + event-balanced sampling",
         "fusion_textcnn_uniform_resample": "Fusion (TextCNN) + uniform resampling",
         "image_event_balanced": "Image (ResNet18) + event-balanced sampling"}
# Display order: each model directly followed by its intervention variants (Part A order is unchanged).
ORDER = ["majority", "text_textcnn", "text_textcnn_weighted_loss", "text_bilstm", "image", "image_weighted_loss",
         "image_event_balanced", "fusion_textcnn", "fusion_textcnn_weighted_loss", "fusion_textcnn_weighted_sampler",
         "fusion_textcnn_event_balanced", "fusion_textcnn_uniform_resample", "fusion_bilstm"]
# One fixed colour per model, the same as in energy_figures.py, so a model keeps its colour in every figure and part.
COLORS = {"majority": "#2a78d6", "text_textcnn": "#eb6834", "text_bilstm": "#6250d6", "image": "#1baf7a",
          "fusion_textcnn": "#eda100", "fusion_bilstm": "#e87ba4", "text_textcnn_weighted_loss": "#a8441a",
          "image_weighted_loss": "#0e7551", "fusion_textcnn_weighted_loss": "#008300",
          "fusion_textcnn_weighted_sampler": "#e34948", "fusion_textcnn_event_balanced": "#008300",
          "fusion_textcnn_uniform_resample": "#e34948", "image_event_balanced": "#0e7551"}
# Design comparisons: (model, baseline, what the comparison means). A pair is used only when both models exist,
# so Part A uses the first four and Part B the modality and intervention pairs.
COMPARISONS = [
    ("fusion_textcnn", "text_textcnn", "add the image branch to the TextCNN text model"),
    ("fusion_textcnn", "image", "add the TextCNN text branch to the image model"),
    ("fusion_bilstm", "fusion_textcnn", "swap TextCNN for BiLSTM inside the fusion model"),
    ("text_bilstm", "text_textcnn", "swap TextCNN for BiLSTM in the text-only model"),
    ("fusion_textcnn_weighted_loss", "fusion_textcnn", "class-weighted loss instead of plain cross-entropy (fusion)"),
    ("fusion_textcnn_weighted_sampler", "fusion_textcnn", "weighted sampler instead of plain cross-entropy (fusion)"),
    ("fusion_textcnn_weighted_sampler", "fusion_textcnn_weighted_loss", "weighted sampler instead of weighted loss"),
    ("text_textcnn_weighted_loss", "text_textcnn", "class-weighted loss instead of plain cross-entropy (text)"),
    ("image_weighted_loss", "image", "class-weighted loss instead of plain cross-entropy (image)"),
    ("fusion_textcnn_event_balanced", "fusion_textcnn", "C2 hypothesis: event-balanced sampling vs plain shuffling"),
    ("fusion_textcnn_event_balanced", "fusion_textcnn_uniform_resample",
     "C2 ablation: event balancing itself (same resampling mechanics)"),
    ("fusion_textcnn_uniform_resample", "fusion_textcnn", "C2 ablation: resampling with replacement itself"),
    ("image", "text_textcnn", "image-only instead of text-only"),
    ("image_event_balanced", "image", "event-balanced sampling on the image model"),
]
CONSISTENCY_FIELDS = ["hostname", "gpu_model", "gpu_uuid", "gpu_driver_version", "gpu_memory_total_gb",
                      "gpu_power_limit_w", "gpu_max_sm_clock_mhz", "cpu_model", "cpu_count_logical",
                      "cpu_count_physical", "cpu_freq_max_mhz", "cpu_scaling_governor", "ram_gb", "os",
                      "python_version", "environment_hash", "environment_matches_lock", "torch_version", "cuda_runtime_version", "cudnn_version",
                      "tracker_version", "measurement_method_id", "git_commit", "git_dirty", "rapl_readable",
                      "cpu_energy_status", "gpu_energy_status"]  # determinism flags differ by activity, not machine
THROTTLE_BITS = {0x1: "gpu_idle", 0x2: "app_clock_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
                 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake"}


def num(frame, columns):
    for c in columns:
        frame[c] = pd.to_numeric(frame[c], errors="coerce") if c in frame else np.nan
    return frame


# ---------------------------------------------------------------------------------------------- model table
def per_seed_table(part):
    train = part[(part.activity == "training") & (part.run_type == "final") & part.run_status.isin(DONE)]
    evals = (part[(part.activity == "evaluation") & (part.run_status == "completed")]
             .sort_values("started_at").drop_duplicates("evaluated_experiment_id", keep="last")
             .set_index("evaluated_experiment_id"))
    rows = []
    for _, t in train.iterrows():
        e = evals.loc[t.experiment_id] if t.experiment_id in evals.index else None
        rows.append({
            "model": t.model, "seed": t.seed, "train_id": t.experiment_id,
            "eval_id": None if e is None else e.experiment_id,
            "val_macro_f1": t.validation_macro_f1, "test_macro_f1": None if e is None else e.test_macro_f1,
            "train_energy_kwh": t.energy_kwh, "eval_energy_kwh": 0.0 if e is None else e.energy_kwh,
            "train_emissions_kgco2e": t.emissions_kgco2e,
            "eval_emissions_kgco2e": 0.0 if e is None else e.emissions_kgco2e,
            "training_loop_seconds": t.training_loop_seconds, "runtime_seconds": t.runtime_seconds})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["energy_kwh"] = out.train_energy_kwh.fillna(0) + out.eval_energy_kwh.fillna(0)
    out["emissions_kgco2e"] = out.train_emissions_kgco2e.fillna(0) + out.eval_emissions_kgco2e.fillna(0)
    out["order"] = out.model.map(lambda m: ORDER.index(m) if m in ORDER else 99)
    return out.sort_values(["order", "seed"]).drop(columns="order").reset_index(drop=True)


def model_table(per_seed):
    rows = []
    for model, g in per_seed.groupby("model", sort=False):
        f1 = g.test_macro_f1.astype(float)
        e, c = g.energy_kwh.mean(), g.emissions_kgco2e.mean()
        rows.append({"model": model, "name": NAMES.get(model, model), "seeds": len(g),
                     "test_macro_f1_mean": f1.mean(), "test_macro_f1_std": f1.std(ddof=1) if len(g) > 1 else None,
                     "energy_kwh_per_seed": e, "emissions_kgco2e_per_seed": c,
                     "energy_kwh_all_seeds": g.energy_kwh.sum(), "emissions_kgco2e_all_seeds": g.emissions_kgco2e.sum(),
                     "training_loop_seconds_mean": g.training_loop_seconds.mean(),
                     # undefined for the majority baseline: its energy is only process start-up, so the ratio
                     # is meaningless (the guidance's indicators are for learned models)
                     "f1_per_kwh": f1.mean() / e if e and model != "majority" else None,
                     "f1_per_kgco2e": f1.mean() / c if c and model != "majority" else None})
    t = pd.DataFrame(rows)
    maj = t[t.model == "majority"]
    if not maj.empty:
        f1_maj, c_maj = maj.test_macro_f1_mean.iloc[0], maj.emissions_kgco2e_per_seed.iloc[0]
        gain = (t.test_macro_f1_mean - f1_maj) * 100
        t["marginal_gco2e_per_f1_point_vs_majority"] = np.where(
            (t.model != "majority") & (gain > 0), (t.emissions_kgco2e_per_seed - c_maj) * 1000 / gain, np.nan)
    learned = t[t.model != "majority"]
    notes = []
    for _, r in t.iterrows():
        if r.model == "majority":
            notes.append("Reference: no learning, near-zero energy, lowest macro-F1")
            continue
        dom = learned[(learned.model != r.model) & (learned.test_macro_f1_mean >= r.test_macro_f1_mean)
                      & (learned.energy_kwh_per_seed < r.energy_kwh_per_seed)]
        notes.append("Environmentally dominated by " + ", ".join(dom.name) if len(dom)
                     else "Not dominated (no cheaper model scores at least as high)")
    t["interpretation"] = notes
    return t


def marginal_comparisons(t):
    s = t.set_index("model")
    rows = []
    for model, base, meaning in COMPARISONS:
        if model not in s.index or base not in s.index:
            continue
        d_f1 = (s.loc[model, "test_macro_f1_mean"] - s.loc[base, "test_macro_f1_mean"]) * 100
        d_c = (s.loc[model, "emissions_kgco2e_per_seed"] - s.loc[base, "emissions_kgco2e_per_seed"]) * 1000
        d_e = (s.loc[model, "energy_kwh_per_seed"] - s.loc[base, "energy_kwh_per_seed"]) * 1000
        verdict = ("better and cheaper" if d_f1 > 0 and d_c <= 0 else
                   "better but costs more" if d_f1 > 0 else
                   "environmentally dominated (no F1 gain for extra emissions)" if d_c > 0 else
                   "cheaper but worse")
        rows.append({"model": model, "baseline": base, "comparison": meaning,
                     "delta_macro_f1_points": d_f1, "delta_energy_wh_per_seed": d_e,
                     "delta_emissions_gco2e_per_seed": d_c,
                     "marginal_gco2e_per_f1_point": d_c / d_f1 if d_f1 > 0 else None, "verdict": verdict})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- scaling
def split_fixed_data(part):
    """Per run: data-dependent share = training_loop_seconds / runtime_seconds (assumes roughly constant power
    within a run); the rest (tracker start, data/model loading, saving) is fixed per run. Runs without a loop
    (idle baseline) are entirely fixed."""
    d = part.copy()
    frac = (d.training_loop_seconds / d.runtime_seconds).clip(0, 1).fillna(0)
    frac[d.activity.isin(["idle_baseline"])] = 0
    d["data_share"] = frac
    for col in ["energy_kwh", "energy_kwh_low", "energy_kwh_high"]:
        d[f"{col}_data"] = d[col].fillna(0) * frac
        d[f"{col}_fixed"] = d[col].fillna(0) - d[f"{col}_data"]
    return d


def scaling(part, method, search_configs=5):
    d = split_fixed_data(part)
    ci = method["carbon_intensity_gco2e_per_kwh"]
    ci_lo, ci_hi = method["carbon_intensity_range_gco2e_per_kwh"]
    n_runs = len(d)
    reused = "" if (d.activity == "feature_extraction").any() else (
        " Image features were reused from the cache made once in Part A, so feature extraction is not in these "
        "runs; a 10x/100x dataset would also need its new images encoded (see results/environment/all_parts/, "
        "where extraction is counted once).")
    sums = {k: d[k].sum() for k in d.columns if k.startswith("energy_kwh") and ("_data" in k or "_fixed" in k)}
    rows = []
    for name, s, note in [
            ("Measured", 1, "Actual logged runs on the UCL RTX 4070 Ti SUPER machine."),
            ("Medium scale", 10, "N x10 with the same epochs H, runs R, seeds and hardware. Data-dependent "
             "energy (feature extraction, tokenisation, training batches, prediction) x10; per-run setup unchanged." + reused),
            ("Large scale", 100, "N x100, as above. Assumes the same number of epochs; early stopping may "
             "stop earlier or later with more data, which changes H." + reused)]:
        e, lo, hi = (sums[f"{k}_fixed"] + s * sums[f"{k}_data"] for k in ("energy_kwh", "energy_kwh_low", "energy_kwh_high"))
        rows.append({"scenario": name, "dataset": f"{s}x", "runs": n_runs,
                     "fixed_kwh": sums["energy_kwh_fixed"], "data_dependent_kwh": s * sums["energy_kwh_data"],
                     "energy_kwh": e, "energy_kwh_low": lo, "energy_kwh_high": hi,
                     "emissions_kgco2e": e * ci / 1000, "emissions_kgco2e_low": lo * ci_lo / 1000,
                     "emissions_kgco2e_high": hi * ci_hi / 1000, "assumptions": note})
    # Hyperparameter search sensitivity: E_search ~ N x H x S x K (guidance 6.4).
    # Final training runs by what they are, not by stage: Part C2's final runs are filed under part_c_extension
    # (guidance Table 1), so selecting workflow_stage == "final_training" would leave them out of the search.
    is_final = d.run_type == "final" if "run_type" in d else d.workflow_stage == "final_training"
    ft = d[(d.activity == "training") & is_final]
    ft_fixed, ft_data = ft.energy_kwh_fixed.sum(), ft.energy_kwh_data.sum()
    ft_lo = ft.energy_kwh_low_fixed.sum() + 100 * ft.energy_kwh_low_data.sum()
    ft_hi = ft.energy_kwh_high_fixed.sum() + 100 * ft.energy_kwh_high_data.sum()
    base = rows[-1]
    extra = (search_configs - 1) * (ft_fixed + 100 * ft_data)
    e = base["energy_kwh"] + extra
    lo = base["energy_kwh_low"] + (search_configs - 1) * ft_lo
    hi = base["energy_kwh_high"] + (search_configs - 1) * ft_hi
    rows.append({"scenario": "Large scale + search", "dataset": "100x",
                 "runs": n_runs + (search_configs - 1) * len(ft), "fixed_kwh": None, "data_dependent_kwh": None,
                 "energy_kwh": e, "energy_kwh_low": lo, "energy_kwh_high": hi,
                 "emissions_kgco2e": e * ci / 1000, "emissions_kgco2e_low": lo * ci_lo / 1000,
                 "emissions_kgco2e_high": hi * ci_hi / 1000,
                 "assumptions": f"Sensitivity: every final-training configuration repeated for K={search_configs} "
                                "hyperparameter settings x the same 3 seeds at 100x data (E ~ N x H x S x K): "
                                "growth is multiplicative in data size and search breadth."})
    by_stage = (d.groupby("workflow_stage")
                .agg(runs=("experiment_id", "size"), runtime_seconds=("runtime_seconds", "sum"),
                     fixed_kwh=("energy_kwh_fixed", "sum"), data_dependent_kwh=("energy_kwh_data", "sum"),
                     energy_kwh=("energy_kwh", "sum"))
                .reindex([s for s in STAGES if s in set(d.workflow_stage)]).reset_index())
    by_stage["fixed_share"] = by_stage.fixed_kwh / by_stage.energy_kwh
    by_stage["scales_with"] = by_stage.workflow_stage.map({
        "development": "runs (debug/smoke tests, idle baseline): experiment-dependent, mostly fixed",
        "final_training": "N (data) x H (epochs) x R (seeds x models)",
        "evaluation": "N_test (data) x R (one per trained model)",
        "part_c_extension": "N x H x R of the extension",
        "artefact_production": "N (images to encode; done once and cached)"})
    return pd.DataFrame(rows), by_stage


def storage(features_path, part):
    paths = {"feature_cache": [Path(features_path)] if Path(features_path).exists() else [],
             "predictions": [], "checkpoints": []}
    for p in part.predictions_path.dropna():
        run_dir = Path(p).parent
        paths["predictions"] += list(run_dir.glob("predictions_*.csv"))
        paths["checkpoints"] += list(run_dir.glob("best.pt"))
    out = {}
    for kind, files in paths.items():
        size = sum(f.stat().st_size for f in set(files))
        factor = 1 if kind == "checkpoints" else None
        out[kind] = {"files": len(set(files)), "1x_MB": size / 1e6,
                     "10x_MB": size * (factor or 10) / 1e6, "100x_MB": size * (factor or 100) / 1e6}
    out["note"] = ("The feature cache and predictions grow with the number of examples. Checkpoints are fixed per "
                   "run except the embedding table, which grows sub-linearly with vocabulary size.")
    return out


# ---------------------------------------------------------------------------------------------- machine
def consistency(part, expected_to_vary=()):
    """Distinct values of every machine/software field. Fields in expected_to_vary (e.g. git_commit when several
    parts are compared: each part is run from its own commit) are listed but not counted as a change."""
    cols = (["experiment_id", "coursework_part", "activity", "model", "seed", "started_at"]
            + [c for c in CONSISTENCY_FIELDS if c in part])
    table = part[[c for c in cols if c in part]].sort_values("started_at")
    distinct = {c: sorted({str(v) for v in part[c].dropna()}) for c in CONSISTENCY_FIELDS if c in part}
    return table, {"runs": len(part), "distinct_values": distinct,
                   "fields_with_more_than_one_value": [c for c, v in distinct.items()
                                                       if len(v) > 1 and c not in expected_to_vary],
                   "expected_to_vary": {c: distinct.get(c) for c in expected_to_vary}}


def telemetry_per_run(part, telemetry_dir):
    files = sorted(Path(telemetry_dir).glob("*.csv"))
    if not files:
        return None
    tel = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    tel["t"] = pd.to_datetime(tel["time_utc"], utc=True, format="ISO8601")
    tel = tel.sort_values("t")
    rows = []
    for _, r in part.iterrows():
        if pd.isna(r.started_at) or pd.isna(r.finished_at):
            continue
        start, end = pd.to_datetime(r.started_at, utc=True), pd.to_datetime(r.finished_at, utc=True)
        w = tel[(tel.t >= start) & (tel.t <= end)]
        if w.empty:
            continue
        seconds = (w.t - w.t.iloc[0]).dt.total_seconds().to_numpy()
        power = pd.to_numeric(w.gpu_power_w, errors="coerce").to_numpy()
        nvml_kwh = float(np.trapz(power, seconds)) / 3.6e6 if len(w) > 1 else None
        counter = pd.to_numeric(w.gpu_energy_counter_mj, errors="coerce").dropna()
        counter_kwh = (counter.iloc[-1] - counter.iloc[0]) / 3.6e9 if len(counter) > 1 else None
        reasons = pd.to_numeric(w.gpu_throttle_reasons, errors="coerce").fillna(0).astype(int)
        seen = sorted({name for bits in reasons.unique() for bit, name in THROTTLE_BITS.items() if bits & bit})
        rows.append({
            "experiment_id": r.experiment_id, "activity": r.activity, "model": r.model, "seed": r.seed,
            "samples": len(w), "gpu_sm_clock_mean_mhz": w.gpu_sm_clock_mhz.mean(),
            "gpu_sm_clock_max_mhz": w.gpu_sm_clock_mhz.max(), "gpu_temp_mean_c": w.gpu_temp_c.mean(),
            "gpu_temp_max_c": w.gpu_temp_c.max(), "gpu_power_mean_w": w.gpu_power_w.mean(),
            "gpu_util_mean_pct": w.gpu_util_pct.mean(), "cpu_util_mean_pct": w.cpu_util_pct.mean(),
            "cpu_freq_mean_mhz": w.cpu_freq_mhz.mean(), "gpu_processes_max": w.gpu_processes.max(),
            "throttle_reasons_seen": ";".join(t for t in seen if t != "gpu_idle"),
            "gpu_energy_kwh_nvml_integrated": nvml_kwh, "gpu_energy_kwh_nvml_counter": counter_kwh,
            "gpu_energy_kwh_codecarbon": r.get("gpu_energy_kwh")})
    return pd.DataFrame(rows) if rows else None  # None: no telemetry sample falls inside these runs


# ---------------------------------------------------------------------------------------------- figures
def fig_energy_by_model(t, per_seed, out):
    t = t.set_index("model").reindex([m for m in ORDER if m in set(t.model)])
    g = per_seed.groupby("model")[["train_energy_kwh", "eval_energy_kwh"]].sum().reindex(t.index)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(t) + 1.6))
    y = np.arange(len(t))[::-1]
    colors = [COLORS.get(m, plotting.TEXT_2) for m in t.index]
    ax.barh(y, g.train_energy_kwh * 1000, color=colors, height=0.6)
    ax.barh(y, g.eval_energy_kwh.fillna(0) * 1000, left=g.train_energy_kwh * 1000, color=colors, alpha=0.45,
            height=0.6, hatch="///", edgecolor="white")
    for yi, (m, r) in zip(y, t.iterrows()):
        ax.text(r.energy_kwh_all_seeds * 1000 * 1.02, yi, f"  {r.energy_kwh_all_seeds * 1000:.2f} Wh · "
                f"{r.emissions_kgco2e_all_seeds * 1000:.3f} gCO₂e", va="center", fontsize=8.5)
    ax.set_yticks(y, [NAMES.get(m, m) for m in t.index])
    ax.set_xlim(0, max(t.energy_kwh_all_seeds.max() * 1000 * 1.55, 1e-3))
    ax.set_xlabel("Energy (Wh)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=plotting.TEXT_2, label="Training (all seeds)"),
                       Patch(facecolor=plotting.TEXT_2, alpha=0.45, hatch="///", edgecolor="white",
                             label="Test evaluation")],
              loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Energy and emissions by model (final runs, sum over seeds)")
    plotting.save(fig, out / "energy_by_model.png")


def fig_scaling(sc, out):
    t = sc.iloc[:3]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(t))
    a1.bar(x, t.energy_kwh, color=plotting.SERIES[:3], width=0.55,
           yerr=[t.energy_kwh - t.energy_kwh_low, t.energy_kwh_high - t.energy_kwh],
           error_kw={"ecolor": plotting.MUTED, "capsize": 4})
    a1.set_yscale("log")
    for xi, (_, r) in zip(x, t.iterrows()):
        a1.text(xi, r.energy_kwh_high * 1.3, f"{r.energy_kwh:.3g} kWh\n{r.emissions_kgco2e * 1000:.3g} gCO₂e",
                ha="center", fontsize=9)
    a1.set_xticks(x, [f"{d}\n{s}" for d, s in zip(t.dataset, t.scenario)])
    a1.set_ylabel("Energy (kWh, log scale)")
    a1.set_ylim(t.energy_kwh_low.min() / 2, t.energy_kwh_high.max() * 10)
    a1.set_title("Projected energy for larger datasets")
    share = (t.fixed_kwh / t.energy_kwh).to_numpy()
    a2.bar(x, share * 100, color=plotting.MUTED, width=0.55, label="Fixed (per-run setup)")
    a2.bar(x, (1 - share) * 100, bottom=share * 100, color=plotting.SERIES[2], width=0.55,
           label="Data-dependent (scales with N)")
    for xi, v in zip(x, share):
        a2.text(xi, 101, f"{v:.0%} fixed", ha="center", fontsize=9)
    a2.set_xticks(x, t.dataset)
    a2.set_ylim(0, 112)
    a2.set_ylabel("Share of energy (%)")
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    a2.set_title("Fixed costs shrink as data grows")
    fig.tight_layout()
    plotting.save(fig, out / "energy_scaling.png")


def fig_machine(tel, out):
    if tel is None or tel.empty:
        return
    runs = tel[tel.activity.isin(["training", "evaluation", "feature_extraction"])].reset_index(drop=True)
    if runs.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col, label in [(axes[0], "gpu_sm_clock_mean_mhz", "Mean GPU SM clock (MHz)"),
                           (axes[1], "gpu_temp_mean_c", "Mean GPU temperature (°C)"),
                           (axes[2], "cpu_freq_mean_mhz", "Mean CPU frequency (MHz)")]:
        colors = [COLORS.get(str(m), plotting.TEXT_2) for m in runs.model]
        ax.scatter(np.arange(len(runs)), runs[col], c=colors, s=22)
        v = runs[col].dropna()
        if len(v):
            ax.axhline(v.mean(), color=plotting.MUTED, lw=1, ls="--")
            ax.set_title(f"{label}\nmean {v.mean():.0f}, CV {v.std(ddof=1) / v.mean():.1%}" if len(v) > 1
                         else label, fontsize=10)
        ax.set_xlabel("Run (in execution order)")
    fig.tight_layout()
    plotting.save(fig, out / "machine_consistency.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", required=True)
    parser.add_argument("--member", default=None, help="only this member's runs (experiment-ID prefix)")
    parser.add_argument("--run-log", default="logs/run_log.csv")
    parser.add_argument("--telemetry-dir", default="logs/telemetry")
    parser.add_argument("--features", default="data/crisismmd/features/resnet18_imagenet1k_v1.npz")
    parser.add_argument("--method", default="templates/measurement_method.json")
    parser.add_argument("--search-configs", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir.resolve() if args.out_dir else None
    experiment.enter_repo_root()
    group = args.part.lower() == "all"  # every part together: group totals and cross-part consistency
    out = out_dir or Path("results/environment/" + ("all_parts" if group else f"part{args.part}"))
    out.mkdir(parents=True, exist_ok=True)
    plotting.apply_style()
    method = json.loads(Path(args.method).read_text())

    log = pd.read_csv(args.run_log, dtype={"experiment_id": str, "evaluated_experiment_id": str})
    if args.member:
        log = log[log.experiment_id.str.startswith((f"{args.member}_", f"{args.member}-"))]
    part = log.copy() if group else log[log.coursework_part.astype(str) == args.part].copy()
    if part.empty:
        raise SystemExit(f"No records for part {args.part} in {args.run_log}")
    part = num(part, ["energy_kwh", "energy_kwh_low", "energy_kwh_high", "emissions_kgco2e",
                      "emissions_kgco2e_low", "emissions_kgco2e_high", "runtime_seconds", "setup_seconds",
                      "training_loop_seconds", "validation_macro_f1", "test_macro_f1", "gpu_energy_kwh", "seed"])
    if part.training_loop_seconds.isna().all():
        print("warning: no training_loop_seconds in these records; every run is treated as fixed cost")

    if group:
        # E_group = E_development + E_final + E_evaluation + E_PartC + E_artefacts (guidance 4.2), per part and total.
        # Model tables are per task (the same model name means a different classifier in each part), so not here.
        by = (part.groupby(["coursework_part", "workflow_stage"])
              .agg(runs=("experiment_id", "size"), runtime_seconds=("runtime_seconds", "sum"),
                   energy_kwh=("energy_kwh", "sum"), energy_kwh_low=("energy_kwh_low", "sum"),
                   energy_kwh_high=("energy_kwh_high", "sum"), emissions_kgco2e=("emissions_kgco2e", "sum"),
                   emissions_kgco2e_low=("emissions_kgco2e_low", "sum"),
                   emissions_kgco2e_high=("emissions_kgco2e_high", "sum")).reset_index())
        total = by.drop(columns=["coursework_part", "workflow_stage"]).sum().to_frame().T
        total.insert(0, "workflow_stage", "TOTAL")
        total.insert(0, "coursework_part", "all")
        by = pd.concat([by, total], ignore_index=True)
        by["runs"] = by.runs.astype(int)
        by["energy_share"] = by.energy_kwh / part.energy_kwh.sum()
        by.to_csv(out / "energy_by_part_and_stage.csv", index=False)
    else:
        per_seed = per_seed_table(part)
        if not per_seed.empty:
            t = model_table(per_seed)
            t.to_csv(out / "model_dominance.csv", index=False)
            marginal_comparisons(t).to_csv(out / "marginal_comparisons.csv", index=False)
            fig_energy_by_model(t, per_seed, out)
    sc, by_stage = scaling(part, method, args.search_configs)
    sc.to_csv(out / "scaling_scenarios.csv", index=False)
    by_stage.to_csv(out / "scaling_by_stage.csv", index=False)
    fig_scaling(sc, out)
    (out / "storage_scaling.json").write_text(json.dumps(storage(args.features, part), indent=2) + "\n")

    table, summary = consistency(part, expected_to_vary=("git_commit",) if group else ())
    if group:
        summary["git_commit_by_part"] = {str(k): sorted(set(v.dropna().astype(str)))
                                         for k, v in part.groupby("coursework_part").git_commit}
    table.to_csv(out / "machine_consistency.csv", index=False)
    tel = telemetry_per_run(part, args.telemetry_dir)
    if tel is not None:
        tel.to_csv(out / "run_telemetry.csv", index=False)
        summary["telemetry"] = {
            "runs_with_samples": int(len(tel)),
            "runs_with_other_gpu_processes": tel.loc[tel.gpu_processes_max > 1, "experiment_id"].tolist(),
            "runs_with_power_or_thermal_throttling": tel.loc[tel.throttle_reasons_seen.str.contains(
                "thermal|power|slowdown", na=False), "experiment_id"].tolist()}
        fig_machine(tel, out)
    else:
        print(f"note: no telemetry samples in {args.telemetry_dir} fall inside these runs; run_telemetry.csv skipped")
    (out / "machine_consistency.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    print(sc[["scenario", "dataset", "energy_kwh", "energy_kwh_low", "energy_kwh_high", "emissions_kgco2e"]]
          .to_string(index=False))
    if summary["fields_with_more_than_one_value"]:
        print("WARNING: these fields changed between runs:", summary["fields_with_more_than_one_value"])
    else:
        print(f"Machine consistency: all {len(part)} runs share one value for every recorded hardware/software field")
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()

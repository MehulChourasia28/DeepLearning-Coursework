#!/usr/bin/env python3
"""Summarise completed runs for one task: mean ± std over seeds, median-run selection, figures.

For each model configuration (model + text encoder + imbalance method):
  * mean ± sample std (ddof=1) over seeds of validation and test metrics, parameters, time and energy;
  * the run with the MEDIAN validation macro-F1 is selected (before looking at test results) and its
    confusion matrix is plotted;
  * learning curves for every seed.
For Part A it also selects examples where fusion helps (fusion right, unimodal models wrong) or fails
(fusion wrong, a unimodal model right), using the selected runs. For Part B it compares per-class F1/recall of
plain cross-entropy vs the imbalance intervention (common vs rare classes) and picks the selected
intervention run's most confident errors (rarest class first, then the most frequent confusions).
For Part C2 (task event_shift: train on five events, validate on California, test on the unseen Mexico
earthquake) it adds the fusion helps/fails examples, the training-event composition per sampling option and
the generalisation gap: Part A models (which saw Mexico examples in training) vs C2 models on the same
Mexico rows of the official test split.

Output: results/summary/<task>/<run-type>/
  runs.csv, summary.csv, summary.md, selected_runs.json, literature_comparison.md,
  model_comparison.png, learning_curves_<config>.png, confusion_<config>.png,
  fusion_examples.csv / fusion_examples.png (Part A)
  class_tradeoff.csv / class_tradeoff.png, error_examples.csv / error_examples.png, confusion_pairs.csv (Part B)
  class_tradeoff_all.csv / class_tradeoff_all.png (Part B, when interventions exist for several models)
  training_composition.csv / .png, generalisation_gap.csv / .png, fusion_examples.* (Part C2, event_shift)

Reads the group run-logger records in logs/runs/ (default; includes converted Part A runs), or the
legacy results/runs/*/run.json with --source legacy. Test metrics come from the linked evaluation records.

Example:
  python scripts/summarise.py --task informative --run-type final
  python scripts/summarise.py --task event_shift --run-type final
"""
import argparse
import html
import json
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from crisismmd import data, experiment, plotting, tracking  # noqa: E402
from crisismmd.metrics import compute_metrics  # noqa: E402
from crisismmd.text import fix_mojibake  # noqa: E402

DONE = {"completed", "early-stopped"}
ORDER = ["majority", "text", "image", "fusion"]
SAMPLING_ORDER = ["shuffle", "event_balanced", "uniform_resample"]
SAMPLING_NAMES = {"event_balanced": "event-balanced sampling", "uniform_resample": "uniform resampling"}
# Ofli et al. (2020), test accuracy. Literature values: kept separate from our runs.
LITERATURE = {"informative": {"Text CNN": 0.808, "Image VGG16": 0.833, "Text + image fusion": 0.844},
              "humanitarian": {"Text CNN": 0.704, "Image VGG16": 0.768, "Text + image fusion": 0.784}}


def config_key(run):
    parts = [run["model"]]
    if run.get("text_encoder"):
        parts.append(run["text_encoder"])
    if run.get("imbalance", "none") != "none":
        parts.append(run["imbalance"])
    if run.get("sampling", "shuffle") != "shuffle":
        parts.append(run["sampling"])
    return "_".join(parts)


def config_label(run):
    name = {"majority": "Majority baseline", "text": "Text", "image": "Image", "fusion": "Fusion"}[run["model"]]
    if run.get("text_encoder"):
        name += " (" + {"textcnn": "TextCNN", "bilstm": "BiLSTM"}[run["text_encoder"]] + ")"
    if run.get("imbalance", "none") != "none":
        name += " + " + run["imbalance"].replace("_", " ")
    if run.get("sampling", "shuffle") != "shuffle":
        name += " + " + SAMPLING_NAMES[run["sampling"]]
    return name


def load_legacy_runs(results_dir, task, run_type, member):
    """Pre-logger records: results/runs/<ID>/run.json (Part A, crisismmd/tracking.py)."""
    runs = []
    for path in sorted((results_dir / "runs").glob("*/run.json")):
        run = json.loads(path.read_text())
        if (run.get("task") != task or run.get("run_type") != run_type or run.get("status") not in DONE
                or (member and run.get("member") != member)):
            continue
        run["dir"] = path.parent
        run["pred_dirs"] = {"valid": path.parent, "test": path.parent}
        run["metrics"] = json.loads((path.parent / "metrics.json").read_text())
        runs.append(run)
    return runs


def load_logged_runs(log_root, task, run_type, member):
    """Group run-logger records: logs/runs/<id>/summary.json, test metrics from the linked evaluation record.

    Works for new runs (artefacts in logs/runs/<id>/) and converted legacy runs (artefacts stay in
    results/runs/<ID>/, found through predictions_path).
    """
    task_name = experiment.TASK_NAMES[task]
    records = [json.loads(p.read_text()) for p in sorted(Path(log_root).glob("*/summary.json"))]
    evals = {r["evaluated_experiment_id"]: r for r in records
             if r.get("activity") == "evaluation" and r.get("run_status") == "completed"}
    runs = []
    for s in records:
        if (s.get("activity") != "training" or s.get("task") != task_name or s.get("run_type") != run_type
                or s.get("run_status") not in DONE or not s.get("predictions_path")
                or (member and not s["experiment_id"].startswith((f"{member}_", f"{member}-")))):
            continue
        hp = s.get("hyperparameters") or {}
        train_dir = Path(s["predictions_path"]).parent
        metrics = json.loads((train_dir / "metrics.json").read_text())
        metrics = {"valid": metrics["valid"], **({"test": metrics["test"]} if "test" in metrics else {}),
                   **({"majority_class": metrics["majority_class"]} if "majority_class" in metrics else {})}
        ev = evals.get(s["experiment_id"])
        test_dir = train_dir
        if ev is not None:
            test_dir = Path(ev["predictions_path"]).parent
            if (test_dir / "metrics.json").exists():
                ev_metrics = json.loads((test_dir / "metrics.json").read_text())
                if "test" in ev_metrics:
                    metrics["test"] = ev_metrics["test"]
        runs.append({
            "experiment_id": s["experiment_id"], "model": s["model"].split("_")[0],
            "text_encoder": hp.get("text_encoder"), "imbalance": hp.get("imbalance") or "none",
            "sampling": hp.get("sampling") or "shuffle",
            "seed": s.get("seed"), "best_epoch": s.get("selected_epoch"), "epochs_completed": s.get("epochs_completed"),
            "trainable_params": s.get("trainable_parameters"), "train_time_s": s.get("training_loop_seconds"),
            "run_time_s": s.get("runtime_seconds"),
            "energy_kwh": (s.get("energy_kwh") or 0) + ((ev or {}).get("energy_kwh") or 0),
            "emissions_kgco2e": (s.get("emissions_kgco2e") or 0) + ((ev or {}).get("emissions_kgco2e") or 0),
            "member": s["experiment_id"].split("_")[0].split("-")[0],
            "dir": train_dir, "pred_dirs": {"valid": train_dir, "test": test_dir}, "metrics": metrics})
    return runs


def load_runs(source, results_dir, task, run_type, member):
    runs = (load_logged_runs(experiment.LOG_ROOT, task, run_type, member) if source == "logs"
            else load_legacy_runs(results_dir, task, run_type, member))
    for run in runs:
        run["config_key"], run["config_label"] = config_key(run), config_label(run)
    # If a configuration/seed was run more than once, keep the latest and report the others.
    latest = {}
    for run in runs:
        key = (run["config_key"], run["seed"])
        if key in latest:
            print(f"note: {latest[key]['experiment_id']} superseded by {run['experiment_id']} "
                  f"(same config and seed); only the latest is summarised")
        latest[key] = run
    encoders = [None, "textcnn", "bilstm"]
    imbalances = ["none", "weighted_loss", "weighted_sampler"]
    return sorted(latest.values(), key=lambda r: (ORDER.index(r["model"]), encoders.index(r.get("text_encoder")),
                                                  imbalances.index(r.get("imbalance", "none")),
                                                  SAMPLING_ORDER.index(r.get("sampling", "shuffle")), r["seed"] or 0))


def short_id(experiment_id):
    """Drop the logger's timestamp/random suffix for figure titles (full ID stays in the CSVs)."""
    return re.sub(r"_\d{8}T\d{6}_[0-9a-f]{8}$", "", experiment_id)


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def fmt(mean, std, digits=3):
    return "—" if mean is None else f"{mean:.{digits}f} ± {std:.{digits}f}"


def median_run(runs):
    """Run with the median validation macro-F1 (lower middle for an even count)."""
    ranked = sorted(runs, key=lambda r: (r["metrics"]["valid"]["macro_f1"], r.get("seed") or 0))
    return ranked[(len(ranked) - 1) // 2]


def summarise_config(runs, task, split):
    first = runs[0]
    row = {"config": first["config_key"], "model": first["config_label"], "n_seeds": len(runs),
           "seeds": " ".join(str(r["seed"]) for r in runs),
           "experiment_ids": " ".join(r["experiment_id"] for r in runs),
           "trainable_params": first.get("trainable_params")}
    metric_names = ["macro_f1", "accuracy", "weighted_f1"]
    if task in data.POSITIVE_LABEL:
        positive = data.POSITIVE_LABEL[task]
        metric_names += [f"{positive}_precision", f"{positive}_recall"]
    for name in metric_names:
        for s in ("valid", "test"):
            row[f"{s}_{name}_mean"], row[f"{s}_{name}_std"] = mean_std(
                [r["metrics"].get(s, {}).get(name) for r in runs])
    for label in data.TASK_LABELS[task]:
        row[f"{split}_f1_{label}_mean"], row[f"{split}_f1_{label}_std"] = mean_std(
            [r["metrics"][split]["per_class"][label]["f1"] for r in runs])
        row[f"{split}_correct_{label}"] = " ".join(
            f"{r['metrics'][split]['per_class'][label]['correct']}/{r['metrics'][split]['per_class'][label]['support']}"
            for r in runs)
    for name in ("epochs_completed", "best_epoch", "train_time_s", "energy_kwh", "emissions_kgco2e"):
        row[f"{name}_mean"], row[f"{name}_std"] = mean_std([r.get(name) for r in runs])
    row["energy_kwh_total"] = sum(r.get("energy_kwh") or 0 for r in runs)
    row["selected_run"] = median_run(runs)["experiment_id"]
    return row


def write_markdown(rows, task, split, path):
    positive = data.POSITIVE_LABEL.get(task)
    header = ["Model", "Seeds", "Val macro-F1", f"{split.title()} macro-F1", f"{split.title()} accuracy",
              f"{split.title()} weighted-F1"]
    if positive:
        header += [f"{split.title()} {positive} P", f"{split.title()} {positive} R"]
    header += ["Params", "Epochs (best)", "Train time (s)", "Energy/run (kWh)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["model"], str(row["n_seeds"]), fmt(row["valid_macro_f1_mean"], row["valid_macro_f1_std"]),
                 fmt(row[f"{split}_macro_f1_mean"], row[f"{split}_macro_f1_std"]),
                 fmt(row[f"{split}_accuracy_mean"], row[f"{split}_accuracy_std"]),
                 fmt(row[f"{split}_weighted_f1_mean"], row[f"{split}_weighted_f1_std"])]
        if positive:
            cells += [fmt(row[f"{split}_{positive}_precision_mean"], row[f"{split}_{positive}_precision_std"]),
                      fmt(row[f"{split}_{positive}_recall_mean"], row[f"{split}_{positive}_recall_std"])]
        cells += [f"{row['trainable_params']:,}" if row["trainable_params"] else "0",
                  "—" if row["epochs_completed_mean"] in (None, 0) else
                  f"{row['epochs_completed_mean']:.1f} ({row['best_epoch_mean']:.1f})",
                  fmt(row["train_time_s_mean"], row["train_time_s_std"], 1),
                  "—" if row["energy_kwh_mean"] is None else f"{row['energy_kwh_mean']:.2e}"]
        lines.append("| " + " | ".join(cells) + " |")
    per_class = ["", f"Per-class {split} F1 (mean ± std) and number correct per seed:", "",
                 "| Model | " + " | ".join(data.TASK_LABELS[task]) + " |",
                 "|" + "---|" * (len(data.TASK_LABELS[task]) + 1)]
    for row in rows:
        per_class.append("| " + row["model"] + " | " + " | ".join(
            f"{fmt(row[f'{split}_f1_{label}_mean'], row[f'{split}_f1_{label}_std'])} ({row[f'{split}_correct_{label}']})"
            for label in data.TASK_LABELS[task]) + " |")
    notes = ["", f"Mean ± sample standard deviation (ddof=1) over seeds. Confusion matrices use the run with the "
             f"median validation macro-F1 (`selected_run` in summary.csv)."]
    path.write_text("\n".join(lines + per_class + notes) + "\n")


def write_literature(rows, task, split, path):
    if task not in LITERATURE:
        path.write_text("# Literature comparison\n\nOfli et al. (2020) report the official random splits only; there "
                        "is no published number for this event split, so no literature row is given.\n")
        return
    lines = [f"# Comparison with Ofli et al. (2020) — accuracy only", "",
             "Published values use pretrained word vectors (text CNN) and VGG16 (image); they are literature",
             "values, not our runs. Our macro-F1 is reported separately in summary.md.", "",
             "| Source | Model | Accuracy |", "|---|---|---|"]
    lines += [f"| Ofli et al. (2020) | {name} | {value:.1%} |" for name, value in LITERATURE[task].items()]
    lines += [f"| Ours ({split}, mean ± std) | {row['model']} | "
              + ("—" if row[f"{split}_accuracy_mean"] is None else
                 f"{row[f'{split}_accuracy_mean']:.1%} ± {row[f'{split}_accuracy_std']:.1%}") + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n")


def read_predictions(run, split):
    return pd.read_csv(run["pred_dirs"][split] / f"predictions_{split}.csv", dtype={"tweet_id": str, "image_id": str})


def lenient_mojibake_fix(text):
    """Display-only repair of UTF-8 that was mis-decoded as cp1252 ('â€™' -> '’') or Mac Roman ('‚Ä¶' -> '…').

    Works on each run of non-ASCII characters separately, so genuine accents elsewhere in the tweet ('café') are
    kept. A run is re-decoded only if it round-trips cleanly, or if it starts like cp1252 mojibake (â, Ã, Â, ð):
    then bytes undefined in cp1252 (e.g. the end of 'â€\x9d') are allowed and orphaned bytes whose partner was
    lost upstream (e.g. 'Â ' where a non-breaking space became a space) are dropped.

    Not used for training, so the text the models saw stays exactly as in crisismmd.text.
    """
    return re.sub(r"[^\x00-\x7f]+", lambda m: repair_run(m.group()), text)


def repair_run(run):
    try:
        raw = b"".join(ch.encode("cp1252") if ch not in "\x81\x8d\x8f\x90\x9d" else ch.encode("latin-1")
                       for ch in run)
    except UnicodeError:  # characters outside cp1252 (emoji, Mac Roman mojibake, ...)
        return mac_roman_fix(run)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    fixed = mac_roman_fix(run)
    if fixed != run:
        return fixed
    return raw.decode("utf-8", errors="ignore") if run[0] in "âÃÂð" else run


def mac_roman_fix(text):
    """Display-only repair of UTF-8 that was mis-decoded as Mac Roman ('‚Ä¶' -> '…', '‚Äô' -> '’'): each run of
    two or more non-ASCII characters is re-decoded only if it round-trips cleanly, so genuine text is kept."""
    def repair(match):
        try:
            return match.group().encode("mac_roman").decode("utf-8")
        except UnicodeError:
            return match.group()
    return re.sub(r"[^\x00-\x7f]{2,}", repair, text)


def display_text(text, width=48, max_lines=5):
    # Remnants whose bytes were partly lost before publication: a split emoji whose third byte became a space
    # ('á½ 1', '·Ω 1') and a lone Mac Roman '¬' (an orphaned non-breaking-space byte).
    text = re.sub("(?:á½|á¼|·Ω|·º).?[0-9A-Fa-f]", "", text)
    text = re.sub("¬(?=\\s)", "", text)
    text = re.sub("¬(?=\\d)", "€", text)  # '€' whose first two bytes were lost: 'â‚¬60m' -> '¬60m'
    text = text.replace("\xa0", " ")
    text = html.unescape(lenient_mojibake_fix(text))
    # Emoji split upstream into a 4-digit code point plus a literal hex digit ('ὤF' = U+1F64F 🙏): drop them,
    # like the other emoji below (the figure font has no emoji glyphs).
    text = re.sub("[\u1f00-\u1fff][0-9A-Fa-f]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = "".join(ch for ch in text if ord(ch) < 0x2000 or ch in "’‘“”—–…€")  # drop glyphs fonts lack (emoji)
    text = re.sub(" {2,}", " ", text)
    lines = textwrap.wrap(text.strip(), width)
    return "\n".join(lines[:max_lines]) + (" …" if len(lines) > max_lines else "")


def fusion_examples(selected, task, split, out_dir, fusion_key, data_root, per_side=3):
    """Pick examples where fusion helps or fails relative to the matching text-only and image-only runs."""
    encoder = fusion_key.split("_")[1]
    needed = {"fusion": fusion_key, "text": f"text_{encoder}", "image": "image"}
    if any(key not in selected for key in needed.values()):
        print(f"fusion examples skipped: need configs {list(needed.values())}")
        return
    merged = None
    for name, key in needed.items():
        frame = read_predictions(selected[key], split)
        prob = frame[[c for c in frame.columns if c.startswith("prob_")]]
        frame = frame[["tweet_id", "image_id", "event_name", "image", "tweet_text", "label"]].assign(
            **{f"{name}_pred": frame["pred"], f"{name}_correct": frame["correct"],
               f"{name}_p_true": [prob.iloc[i][f"prob_{label}"] for i, label in enumerate(frame["label"])]})
        merged = frame if merged is None else merged.merge(
            frame[["tweet_id", "image_id", f"{name}_pred", f"{name}_correct", f"{name}_p_true"]],
            on=["tweet_id", "image_id"], validate="one_to_one")
    f, t, i = merged["fusion_correct"], merged["text_correct"], merged["image_correct"]
    merged["case"] = np.select(
        [f & ~t & ~i, f & (~t | ~i), ~f & t & i, ~f & (t | i)],
        ["helps: both unimodal wrong", "helps: one unimodal wrong", "fails: both unimodal right",
         "fails: one unimodal right"], default="")
    counts = merged["case"].replace("", "all agree or all wrong").value_counts().to_dict()
    picks = []
    for side, cases in (("helps", ["helps: both unimodal wrong", "helps: one unimodal wrong"]),
                        ("fails", ["fails: both unimodal right", "fails: one unimodal right"])):
        pool = merged[merged["case"].isin(cases)].copy()
        pool["priority"] = pool["case"].map({c: n for n, c in enumerate(cases)})
        # Most confident cases first: fusion's probability of the true class (helps) or of its wrong answer.
        pool["confidence"] = pool["fusion_p_true"] if side == "helps" else 1 - pool["fusion_p_true"]
        pool = pool.sort_values(["priority", "confidence"], ascending=[True, False])
        pool = pool.drop_duplicates("tweet_id")  # avoid the same tweet twice with different images
        picks.append(pool.head(per_side))
    chosen = pd.concat(picks)
    chosen.drop(columns=["priority"]).to_csv(out_dir / "fusion_examples.csv", index=False)
    merged["case"].replace("", "all agree or all wrong").value_counts().rename_axis("case").to_csv(
        out_dir / "fusion_case_counts.csv")
    print(f"fusion example cases ({split}): {counts}")

    if chosen.empty:
        print("no helps/fails examples found")
        return
    verdict = lambda row, name: f"{'✓' if row[f'{name}_correct'] else '✗'} {row[f'{name}_pred'].replace('_', ' ')}"
    example_grid(
        chosen, data_root, out_dir / "fusion_examples.png",
        f"Where fusion helps and fails ({split} split, selected runs)",
        heading=lambda row: row["case"].replace(":", " —"),
        heading_color=lambda row: plotting.SERIES[0] if row["case"].startswith("helps") else plotting.SERIES[1],
        details=lambda row: (f"true: {row['label'].replace('_', ' ')}  ·  {row['event_name'].replace('_', ' ')}\n"
                             f"text {verdict(row, 'text')}   image {verdict(row, 'image')}\n"
                             f"fusion {verdict(row, 'fusion')}  (p(true) = {row['fusion_p_true']:.2f})"))


def example_grid(chosen, data_root, path, title, heading, heading_color, details):
    """Two rows of examples: image, italic tweet text, then a details caption under each."""
    from PIL import Image
    plotting.apply_style()
    columns = -(-len(chosen) // 2)  # ceil
    fig = plotting.plt.figure(figsize=(4.4 * columns, 12.5))
    grid = fig.add_gridspec(4, columns, height_ratios=[3, 1.55, 3, 1.55], hspace=0.12, wspace=0.08)
    for index, (_, row) in enumerate(chosen.iterrows()):
        r, c = divmod(index, columns)
        image_ax, text_ax = fig.add_subplot(grid[2 * r, c]), fig.add_subplot(grid[2 * r + 1, c])
        with Image.open(data_root / row["image"]) as image:
            image.thumbnail((448, 448))
            image_ax.imshow(image.convert("RGB"))
        image_ax.set_title(heading(row), fontsize=10, loc="left", color=heading_color(row))
        text_ax.text(0, 1, display_text(row["tweet_text"]), va="top", fontsize=8.5, color=plotting.TEXT,
                     transform=text_ax.transAxes, style="italic")
        text_ax.text(0, 0.38, details(row), va="top", fontsize=8.5, color=plotting.TEXT_2, transform=text_ax.transAxes)
        for ax in (image_ax, text_ax):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
        text_ax.set_facecolor(plotting.SURFACE)
    fig.suptitle(title, x=0.12, y=0.93, ha="left", fontsize=13, fontweight="semibold")
    plotting.save(fig, path)


def class_tradeoff(groups, task, split, out_dir, base_key, imbalance_key, data_root):
    """Per-class F1 and recall: plain cross-entropy vs the imbalance intervention (common vs rare classes)."""
    if base_key not in groups or imbalance_key not in groups:
        print(f"class trade-off skipped: need configs {base_key} and {imbalance_key}")
        return
    counts = data.load_split(task, "train", data_root)["label"].value_counts()
    labels = sorted(data.TASK_LABELS[task], key=lambda l: -counts.get(l, 0))  # common -> rare
    rows = []
    for label in labels:
        row = {"class": label, "train_count": int(counts.get(label, 0)),
               f"{split}_support": groups[base_key][0]["metrics"][split]["per_class"][label]["support"]}
        for name, key in (("base", base_key), ("imbalance", imbalance_key)):
            for metric in ("f1", "recall", "precision"):
                values = [r["metrics"][split]["per_class"][label][metric] for r in groups[key]]
                row[f"{name}_{metric}_mean"], row[f"{name}_{metric}_std"] = mean_std(values)
                row[f"{name}_{metric}_seeds"] = values
            row[f"{name}_correct"] = " ".join(str(r["metrics"][split]["per_class"][label]["correct"])
                                              for r in groups[key])
        row["f1_change"] = row["imbalance_f1_mean"] - row["base_f1_mean"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.drop(columns=[c for c in table.columns if c.endswith("_seeds")]).to_csv(
        out_dir / "class_tradeoff.csv", index=False)

    plotting.apply_style()
    colors = {"base": "#eda100", "imbalance": "#008300"}  # same colours as the energy figures
    names = {"base": groups[base_key][0]["config_label"], "imbalance": groups[imbalance_key][0]["config_label"]}
    fig, axes = plotting.plt.subplots(1, 2, figsize=(12, 0.7 * len(labels) + 1.8), sharey=True)
    y = np.arange(len(labels))
    for ax, metric in zip(axes, ("f1", "recall")):
        for i, row in table.iterrows():
            ax.plot([row[f"base_{metric}_mean"], row[f"imbalance_{metric}_mean"]], [i, i], color=plotting.GRID,
                    linewidth=3, solid_capstyle="round", zorder=1)
        for name in ("base", "imbalance"):
            for i, row in table.iterrows():
                ax.scatter(row[f"{name}_{metric}_seeds"], [i] * len(row[f"{name}_{metric}_seeds"]), s=12,
                           color=colors[name], alpha=0.45, zorder=2)
            ax.scatter(table[f"{name}_{metric}_mean"], y, s=70, color=colors[name], edgecolor=plotting.SURFACE,
                       linewidth=2, zorder=3, label=names[name])
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{split.title()} {'F1' if metric == 'f1' else 'recall'} (large dot = mean, small = seeds)")
        ax.set_title("F1 per class" if metric == "f1" else "Recall per class")
    axes[0].set_yticks(y, [f"{r['class'].replace('_', ' ')}\n(train n={r['train_count']:,})" for r in rows])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle("Common vs rare classes: plain cross-entropy vs imbalance intervention (classes ordered common → rare)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    plotting.save(fig, out_dir / "class_tradeoff.png")
    print(table[["class", "train_count", "base_f1_mean", "imbalance_f1_mean", "f1_change", "base_correct",
                 "imbalance_correct"]].round(3).to_string(index=False))


# Plain cross-entropy model -> its imbalance-intervention variants (Part B extras). Colours match energy_figures.py.
INTERVENTION_PAIRS = [("text_textcnn", "text_textcnn_weighted_loss", "#a8441a"),
                      ("image", "image_weighted_loss", "#0e7551"),
                      ("fusion_textcnn", "fusion_textcnn_weighted_loss", "#008300"),
                      ("fusion_textcnn", "fusion_textcnn_weighted_sampler", "#e34948")]


def class_tradeoff_all(groups, task, split, out_dir, data_root):
    """Every plain-CE model vs each of its interventions: per-class F1/recall change, classes common -> rare.
    Shows whether the rare-class gain belongs to one model or to the intervention in general."""
    pairs = [(b, i, c) for b, i, c in INTERVENTION_PAIRS if b in groups and i in groups]
    if len(pairs) < 2:
        return
    counts = data.load_split(task, "train", data_root)["label"].value_counts()
    labels = sorted(data.TASK_LABELS[task], key=lambda l: -counts.get(l, 0))
    rows = []
    for base, inter, _ in pairs:
        for label in labels:
            row = {"baseline": base, "intervention": inter, "class": label, "train_count": int(counts.get(label, 0)),
                   f"{split}_support": groups[base][0]["metrics"][split]["per_class"][label]["support"]}
            for name, key in (("base", base), ("intervention", inter)):
                for metric in ("f1", "recall", "precision"):
                    row[f"{name}_{metric}_mean"], row[f"{name}_{metric}_std"] = mean_std(
                        [r["metrics"][split]["per_class"][label][metric] for r in groups[key]])
                row[f"{name}_correct"] = " ".join(str(r["metrics"][split]["per_class"][label]["correct"])
                                                  for r in groups[key])
            row["f1_change"] = row["intervention_f1_mean"] - row["base_f1_mean"]
            row["recall_change"] = row["intervention_recall_mean"] - row["base_recall_mean"]
            rows.append(row)
        for metric in ("macro_f1", "weighted_f1", "accuracy"):  # overall change, for the same table
            b = mean_std([r["metrics"][split][metric] for r in groups[base]])[0]
            i = mean_std([r["metrics"][split][metric] for r in groups[inter]])[0]
            rows.append({"baseline": base, "intervention": inter, "class": f"(all classes: {metric})",
                         "base_f1_mean": b, "intervention_f1_mean": i, "f1_change": i - b})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "class_tradeoff_all.csv", index=False)

    plotting.apply_style()
    per_class = table[~table["class"].str.startswith("(")]
    lo = min(-0.05, per_class.f1_change.min() - 0.05)
    hi = max(0.05, per_class.f1_change.max() + 0.05)
    fig, axes = plotting.plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs) + 1.6, 0.62 * len(labels) + 2.0),
                                      sharey=True, sharex=True)
    y = np.arange(len(labels))
    for ax, (base, inter, color) in zip(np.atleast_1d(axes), pairs):
        t = per_class[(per_class.baseline == base) & (per_class.intervention == inter)].set_index("class").loc[labels]
        ax.barh(y, t.f1_change, height=0.6, color=color)
        ax.axvline(0, color=plotting.TEXT_2, linewidth=1)
        ax.set_xlim(lo, hi)
        ax.grid(axis="y", visible=False)
        for yi, (label, r) in enumerate(t.iterrows()):
            if label == labels[-1]:  # rarest class: correct counts per seed, as the brief asks
                ax.annotate(f"{r.base_correct.replace(' ', '/')} → {r.intervention_correct.replace(' ', '/')} "
                            f"of {int(r[f'{split}_support'])}", (r.f1_change, yi), xytext=(4 if r.f1_change >= 0 else -4, 0),
                            textcoords="offset points", va="center", ha="left" if r.f1_change >= 0 else "right",
                            fontsize=8, color=plotting.TEXT)
        ax.set_title(f"{groups[inter][0]['config_label']}\nvs {groups[base][0]['config_label']}", fontsize=9.5)
        ax.set_xlabel(f"Δ {split} F1 (mean over seeds)")
    first = np.atleast_1d(axes)[0]
    first.set_yticks(y, [f"{l.replace('_', ' ')}\n(train n={int(counts.get(l, 0)):,})" for l in labels])
    first.invert_yaxis()
    fig.suptitle("Per-class F1 change from each imbalance intervention (classes common → rare; "
                 "rarest class: correct per seed)", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    plotting.save(fig, out_dir / "class_tradeoff_all.png")


def error_examples(selected, task, split, out_dir, model_key, compare_key, data_root, n=6, rare_first=2):
    """Most confident errors of the selected run: rarest class first, then the most frequent confusions."""
    if model_key not in selected:
        print(f"error examples skipped: no {model_key} run")
        return
    frame = read_predictions(selected[model_key], split)
    frame["p_pred"] = [frame.iloc[i][f"prob_{p}"] for i, p in enumerate(frame["pred"])]
    frame["p_true"] = [frame.iloc[i][f"prob_{t}"] for i, t in enumerate(frame["label"])]
    if compare_key in selected:
        other = read_predictions(selected[compare_key], split)[["tweet_id", "image_id", "pred", "correct"]]
        frame = frame.merge(other.rename(columns={"pred": "compare_pred", "correct": "compare_correct"}),
                            on=["tweet_id", "image_id"], validate="one_to_one")
    errors = frame[~frame["correct"]].sort_values("p_pred", ascending=False)
    pairs = errors.groupby(["label", "pred"]).size().rename("count").reset_index().sort_values("count", ascending=False)
    pairs.to_csv(out_dir / "confusion_pairs.csv", index=False)
    counts = data.load_split(task, "train", data_root)["label"].value_counts()
    rarest = min(data.TASK_LABELS[task], key=lambda l: counts.get(l, 0))
    picks = list(errors[errors["label"] == rarest].drop_duplicates("tweet_id").head(rare_first).index)
    for _, pair in pairs.iterrows():
        if len(picks) >= n:
            break
        pool = errors[(errors["label"] == pair["label"]) & (errors["pred"] == pair["pred"])
                      & ~errors["tweet_id"].isin(frame.loc[picks, "tweet_id"])]
        if not pool.empty:
            picks.append(pool.index[0])
    chosen = frame.loc[picks].copy()
    chosen["reason"] = ["rarest class missed" if l == rarest else "frequent confusion" for l in chosen["label"]]
    chosen.drop(columns=[c for c in chosen.columns if c.startswith("prob_")]).to_csv(
        out_dir / "error_examples.csv", index=False)
    print(f"error examples ({split}, {model_key}): top confusions\n{pairs.head(6).to_string(index=False)}")
    short = lambda s: s.replace("_", " ").replace("rescue volunteering or donation effort", "rescue/donation") \
        .replace("infrastructure and utility damage", "infrastructure damage") \
        .replace("other relevant information", "other relevant")
    model_label = selected[model_key]["config_label"]
    compare_label = selected[compare_key]["config_label"] if compare_key in selected else None
    example_grid(
        chosen, data_root, out_dir / "error_examples.png",
        f"Errors of {model_label} ({split} split, selected run): most confident, rarest class first",
        heading=lambda row: f"{short(row['label'])} → {short(row['pred'])}",
        heading_color=lambda row: plotting.SERIES[1] if row["label"] == rarest else plotting.TEXT,
        details=lambda row: (f"true: {short(row['label'])}  ·  {row['event_name'].replace('_', ' ')}\n"
                             f"predicted: {short(row['pred'])} (p = {row['p_pred']:.2f}, p(true) = {row['p_true']:.2f})"
                             + (f"\n{compare_label}: {'✓' if row['compare_correct'] else '✗'} {short(row['compare_pred'])}"
                                if compare_label else "")))


def training_composition(out_dir, data_root):
    """Part C2: share of each training event per epoch under plain/uniform sampling vs event balancing."""
    train = data.load_split("event_shift", "train", data_root)
    counts = train["event_name"].value_counts()  # largest first
    events = list(counts.index)
    rate = train.groupby("event_name")["label"].apply(lambda s: float((s == "informative").mean()))
    shares = {"Shuffle / uniform resampling": counts / counts.sum(),
              "Event-balanced sampling": pd.Series(1 / len(events), index=events)}
    rows = []
    for name, share in shares.items():
        rows.append({"sampling": name, **{f"share_{e}": float(share[e]) for e in events},
                     "expected_informative_rate": float((share * rate[events]).sum()),
                     "expected_earthquake_share": float(share[[e for e in events if "earthquake" in e]].sum())})
    pd.DataFrame(rows).to_csv(out_dir / "training_composition.csv", index=False)

    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(11, 3.1))
    y = np.arange(len(shares))
    for i, (name, share) in enumerate(shares.items()):
        left = 0.0
        for j, event in enumerate(events):
            width = float(share[event])
            ax.barh(i, width, left=left, height=0.55, color=plotting.SERIES[j % len(plotting.SERIES)],
                    edgecolor=plotting.SURFACE, linewidth=1.5, label=None if i else
                    f"{event.replace('_', ' ')} (n={counts[event]:,}, {rate[event]:.0%} informative)")
            if width > 0.035:  # small segments (Iraq-Iran, 4.8%) get a smaller label rather than none
                ax.text(left + width / 2, i, f"{width:.0%}", ha="center", va="center",
                        fontsize=9 if width > 0.06 else 7.5, color=plotting.TEXT, fontweight="semibold")
            left += width
    ax.set_yticks(y, [f"{name}\n(informative rate {r['expected_informative_rate']:.1%})"
                      for name, r in zip(shares, rows)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(False)
    ax.set_xlabel("Expected share of training draws per epoch")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Part C2 training data per epoch: source events (validation California, test Mexico earthquake "
                 "never seen)", loc="left", fontsize=11)
    fig.tight_layout()
    plotting.save(fig, out_dir / "training_composition.png")


def subset_macro_f1(frame, labels):
    ids = {label: i for i, label in enumerate(labels)}
    return compute_metrics(frame["label"].map(ids), frame["pred"].map(ids), labels)["macro_f1"]


def generalisation_gap(groups, out_dir, data_root, member):
    """Part C2: the same Mexico rows (official test split) scored by Part A models, which saw Mexico examples
    in training, and by C2 models, which never did. Also the C2 score on all Mexico rows."""
    labels = data.TASK_LABELS["event_shift"]
    official_test = data.load_split("informative", "test", data_root)
    rows_key = set(official_test.loc[official_test["event_name"] == "mexico_earthquake",
                                     ["tweet_id", "image_id"]].itertuples(index=False, name=None))
    part_a = {}
    for run in load_logged_runs(experiment.LOG_ROOT, "informative", "final", member):
        if "test" in run["metrics"]:
            part_a.setdefault(config_key(run), []).append(run)
    in_subset = lambda f: f[[k in rows_key for k in zip(f["tweet_id"], f["image_id"])]]
    table = []
    for key, group in groups.items():
        unseen_sub = [subset_macro_f1(in_subset(read_predictions(r, "test")), labels) for r in group]
        unseen_all = [r["metrics"]["test"]["macro_f1"] for r in group]
        row = {"config": key, "model": group[0]["config_label"], "mexico_rows_in_official_test": len(rows_key)}
        for name, values in (("unseen_same_rows", unseen_sub), ("unseen_all_mexico", unseen_all)):
            row[f"{name}_mean"], row[f"{name}_std"] = mean_std(values)
            row[f"{name}_seeds"] = " ".join(f"{v:.4f}" for v in values)
        seen = [subset_macro_f1(read_predictions(r, "test").query("event_name == 'mexico_earthquake'"), labels)
                for r in part_a.get(key, [])]
        row["seen_same_rows_mean"], row["seen_same_rows_std"] = mean_std(seen)
        row["seen_same_rows_seeds"] = " ".join(f"{v:.4f}" for v in seen)
        row["part_a_all_events_test_mean"] = mean_std([r["metrics"]["test"]["macro_f1"] for r in part_a.get(key, [])])[0]
        row["gap_seen_minus_unseen"] = (None if row["seen_same_rows_mean"] is None
                                        else row["seen_same_rows_mean"] - row["unseen_same_rows_mean"])
        table.append(row)
    table = pd.DataFrame(table)
    # Sampling noise of macro-F1 on the small shared subset: bootstrap over rows of the selected fusion run.
    ci = None
    if "fusion_textcnn" in groups:
        frame = in_subset(read_predictions(median_run(groups["fusion_textcnn"]), "test"))
        rng = np.random.default_rng(0)
        boots = [subset_macro_f1(frame.iloc[rng.integers(0, len(frame), len(frame))], labels) for _ in range(2000)]
        ci = np.percentile(boots, [2.5, 97.5])
        table["subset_bootstrap_ci95_fusion_selected_run"] = f"{ci[0]:.3f}-{ci[1]:.3f}"
    table.to_csv(out_dir / "generalisation_gap.csv", index=False)
    print(f"generalisation gap on the {len(rows_key)} Mexico rows of the official test split "
          f"(small subset: read with the seed spread)")
    print(table[["config", "seen_same_rows_mean", "unseen_same_rows_mean", "gap_seen_minus_unseen",
                 "unseen_all_mexico_mean"]].round(3).to_string(index=False))

    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(10, 0.6 * len(table) + 1.9))
    y = np.arange(len(table))
    series = [("seen_same_rows", f"Part A model, Mexico seen in training ({len(rows_key)} official-test rows)",
               plotting.SERIES[0], -0.15),
              ("unseen_same_rows", f"C2 model, Mexico unseen (same {len(rows_key)} rows)", plotting.SERIES[1], 0.0),
              ("unseen_all_mexico", "C2 model, Mexico unseen (all 1,114 rows)", plotting.SERIES[2], 0.15)]
    for name, label, color, offset in series:
        means = pd.to_numeric(table[f"{name}_mean"], errors="coerce")
        stds = pd.to_numeric(table[f"{name}_std"], errors="coerce")
        ok = means.notna().to_numpy()
        ax.errorbar(means[ok], y[ok] + offset, xerr=stds[ok], fmt="o", color=color, markersize=7,
                    markeredgecolor=plotting.SURFACE, markeredgewidth=1.2, elinewidth=1, capsize=2, label=label)
    ax.set_yticks(y, table["model"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mexico earthquake macro-F1 (mean ± std over seeds)")
    ax.set_title("Seen vs unseen disaster: the same Mexico tweets, with and without Mexico in training",
                 loc="left", fontsize=11, pad=24 if ci is not None else 6)
    if ci is not None:
        ax.text(0, 1.015, f"Noise on {len(rows_key)} rows: one run's 95% bootstrap interval spans {ci[0]:.2f}–{ci[1]:.2f}, "
                f"so gaps below ~{(ci[1] - ci[0]) / 2:.2f} cannot be detected.", transform=ax.transAxes,
                fontsize=8.5, color=plotting.TEXT_2, va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8, frameon=False)
    fig.tight_layout()
    plotting.save(fig, out_dir / "generalisation_gap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=list(data.TASK_LABELS))
    parser.add_argument("--run-type", default="final", choices=["debug", "exploratory", "final"])
    parser.add_argument("--member", default=None, help="only include this member's runs")
    parser.add_argument("--results-dir", type=Path, default=tracking.RESULTS_DIR)
    parser.add_argument("--data-root", type=Path, default=data.DATA_ROOT)
    parser.add_argument("--fusion-config", default="fusion_textcnn",
                        help="fusion config used for the helps/fails examples (Part A)")
    parser.add_argument("--base-config", default="fusion_textcnn",
                        help="Part B: plain cross-entropy fusion config for the class trade-off")
    parser.add_argument("--imbalance-config", default="fusion_textcnn_weighted_loss",
                        help="Part B: imbalance-intervention config (trade-off chart and error examples)")
    parser.add_argument("--source", default="logs", choices=["logs", "legacy"],
                        help="logs = group run-logger records in logs/runs (default); legacy = results/runs/*/run.json")
    args = parser.parse_args()
    args.results_dir, args.data_root = args.results_dir.resolve(), args.data_root.resolve()
    experiment.enter_repo_root()

    runs = load_runs(args.source, args.results_dir, args.task, args.run_type, args.member)
    if not runs:
        raise SystemExit(f"no completed {args.run_type} runs for task {args.task}")
    split = "test" if all("test" in r["metrics"] for r in runs) else "valid"
    out_dir = args.results_dir / "summary" / args.task / args.run_type
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs; reporting on the {split} split -> {tracking.portable(out_dir)}")

    groups = {}
    for run in runs:
        groups.setdefault(run["config_key"], []).append(run)
    rows = [summarise_config(group, args.task, split) for group in groups.values()]
    selected = {key: median_run(group) for key, group in groups.items()}

    pd.DataFrame([{"experiment_id": r["experiment_id"], "config": r["config_key"], "seed": r["seed"],
                   "best_epoch": r.get("best_epoch"), "epochs_completed": r.get("epochs_completed"),
                   "val_macro_f1": r["metrics"]["valid"]["macro_f1"],
                   "test_macro_f1": r["metrics"].get("test", {}).get("macro_f1"),
                   "test_accuracy": r["metrics"].get("test", {}).get("accuracy"),
                   "trainable_params": r.get("trainable_params"), "train_time_s": r.get("train_time_s"), "run_time_s": r.get("run_time_s"),
                   "energy_kwh": r.get("energy_kwh"), "selected": selected[r["config_key"]] is r}
                  for r in runs]).to_csv(out_dir / "runs.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    write_markdown(rows, args.task, split, out_dir / "summary.md")
    write_literature(rows, args.task, split, out_dir / "literature_comparison.md")
    tracking.write_json(out_dir / "selected_runs.json",
                        {key: {"experiment_id": run["experiment_id"], "seed": run["seed"],
                               "val_macro_f1": run["metrics"]["valid"]["macro_f1"],
                               "rule": "median validation macro-F1 over seeds"} for key, run in selected.items()})

    majority = next((g for k, g in groups.items() if k == "majority"), None)
    learned = [(g[0]["config_label"], [r["metrics"][split]["macro_f1"] for r in g])
               for k, g in groups.items() if k != "majority"]
    if learned:
        reference = ("majority baseline", majority[0]["metrics"][split]["macro_f1"]) if majority else None
        plotting.model_comparison(learned, f"{split.title()} macro-F1", out_dir / "model_comparison.png", reference)
    for key, group in groups.items():
        histories = {r["seed"]: pd.read_csv(r["dir"] / "history.csv") for r in group
                     if (r["dir"] / "history.csv").exists()}
        if histories:
            plotting.learning_curves(histories, f"{group[0]['config_label']} — {args.task}",
                                     out_dir / f"learning_curves_{key}.png")
        run = selected[key]
        plotting.confusion_matrix(run["metrics"][split]["confusion_matrix"], data.TASK_LABELS[args.task],
                                  f"{group[0]['config_label']} — {split} confusion matrix\n"
                                  f"{short_id(run['experiment_id'])} (seed {run['seed']}, median val macro-F1)",
                                  out_dir / f"confusion_{key}.png")
    if args.task == "humanitarian":
        class_tradeoff(groups, args.task, split, out_dir, args.base_config, args.imbalance_config, args.data_root)
        class_tradeoff_all(groups, args.task, split, out_dir, args.data_root)
        error_examples(selected, args.task, split, out_dir,
                       args.imbalance_config if args.imbalance_config in selected else args.base_config,
                       args.base_config, args.data_root)
    else:
        fusion_examples(selected, args.task, split, out_dir, args.fusion_config, args.data_root)
    if args.task == "event_shift":
        training_composition(out_dir, args.data_root)
        if split == "test":
            generalisation_gap(groups, out_dir, args.data_root, args.member)
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()

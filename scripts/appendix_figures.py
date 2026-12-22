"""Appendix figures for the report: confusion matrices and significance tests.

  confusion_matrices.png  test confusion matrices of the median-validation run of every
                          Task A model and of the planned Task C models (counts and row
                          shares). The runs come from selected_runs.json, which was written
                          before any test evaluation.
  significance_forest.png difference in test macro-F1 (points) with the 95% paired-bootstrap
                          interval for every comparison in significance.csv, per task;
                          filled markers are significant after Holm correction.

Only reads existing prediction and summary files: no training, no test-set selection.

Example (run folders and summaries as merged on main):
    python scripts/appendix_figures.py --runs-dir logs/runs --summary-dir results/summary \
        --out-dir results/summary/appendix
"""

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Task folder in results/summary, part letter in run IDs, row title.
TASKS = {
    "A": ("informative", "Task A test"),
    "B": ("humanitarian", "Task B test"),
    "C": ("event_shift", "Task C (Mexico)"),
}
BINARY = ["not_informative", "informative"]
BINARY_SHORT = ["Not inf.", "Inf."]

CONFUSION_MODELS = {
    "A": ["text_textcnn", "text_bilstm", "image", "fusion_textcnn", "fusion_bilstm"],
    "C": ["text_textcnn", "image", "fusion_textcnn", "fusion_textcnn_event_balanced",
          "fusion_textcnn_uniform_resample"],
}

NAMES = {
    "text_textcnn": "Text",
    "text_bilstm": "Text (BiLSTM)",
    "image": "Image",
    "fusion_textcnn": "Fusion",
    "fusion_bilstm": "Fusion (BiLSTM)",
    "text_textcnn_weighted_loss": "Text + WL",
    "image_weighted_loss": "Image + WL",
    "fusion_textcnn_weighted_loss": "Fusion + WL",
    "fusion_textcnn_weighted_sampler": "Fusion + WS",
    "fusion_textcnn_event_balanced": "Fusion + balanced",
    "fusion_textcnn_uniform_resample": "Fusion + uniform",
    "image_event_balanced": "Image + balanced",
}

# Same colours as the report's other figures.
SIGNIFICANT = "#3B6EA5"
NOT_SIGNIFICANT = "#8C8C8C"

TEXT_WIDTH = 6.0  # inches, acmart manuscript text width


def style():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.dpi": 300,
    })


def selected_prediction(runs_dir, summary_dir, part, model):
    folder, _ = TASKS[part]
    selected = json.loads(Path(summary_dir, folder, "final", "selected_runs.json").read_text())
    train_id = selected[model]["experiment_id"]
    seed = selected[model]["seed"]
    pattern = f"{runs_dir}/{train_id.split('_')[0]}_{part}_{model}_seed{seed}_test_eval_*/predictions_test.csv"
    files = sorted(glob.glob(pattern))
    if len(files) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(files)}")
    return pd.read_csv(files[0], dtype=str), seed


def confusion_figure(runs_dir, summary_dir, out):
    n_cols = max(len(m) for m in CONFUSION_MODELS.values())
    fig, axes = plt.subplots(len(CONFUSION_MODELS), n_cols,
                             figsize=(TEXT_WIDTH, 3.0), constrained_layout=True)
    rows = []
    for r, (part, models) in enumerate(CONFUSION_MODELS.items()):
        for c, model in enumerate(models):
            ax = axes[r, c]
            pred, seed = selected_prediction(runs_dir, summary_dir, part, model)
            counts = pd.crosstab(pd.Categorical(pred["label"], BINARY),
                                 pd.Categorical(pred["pred"], BINARY), dropna=False).to_numpy()
            share = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Greys", vmin=0, vmax=1.15)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{counts[i, j]}\n({share[i, j]:.0%})", ha="center", va="center",
                            fontsize=7, linespacing=1.1,
                            color="white" if share[i, j] > 0.55 else "black")
            ax.set_title(f"{NAMES[model]}\n(seed {seed})", pad=3, linespacing=1.1)
            ax.set_xticks([0, 1], BINARY_SHORT)
            ax.set_yticks([0, 1], BINARY_SHORT if c == 0 else ["", ""])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(f"{TASKS[part][1]}\nTrue class")
            rows.append({"task": part, "model": model, "seed": seed,
                         "tn": counts[0, 0], "fp": counts[0, 1], "fn": counts[1, 0], "tp": counts[1, 1]})
        for c in range(len(models), n_cols):
            axes[r, c].axis("off")
    fig.supxlabel("Predicted class", fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    return pd.DataFrame(rows)


def forest_figure(summary_dir, out):
    frames = []
    for part, (folder, title) in TASKS.items():
        sig = pd.read_csv(Path(summary_dir, folder, "final", "significance.csv"))
        sig["task"] = title.replace(" test", "")
        frames.append(sig)
    sig = pd.concat(frames, ignore_index=True)
    sig["label"] = [f"{NAMES[m]} vs {NAMES[b]}" for m, b in zip(sig["model"], sig["baseline"])]
    for col in ("delta_macro_f1", "ci95_low", "ci95_high"):
        sig[col] = sig[col] * 100

    tasks = list(dict.fromkeys(sig["task"]))
    heights = [len(sig[sig["task"] == t]) + 0.6 for t in tasks]
    fig, axes = plt.subplots(len(tasks), 1, figsize=(TEXT_WIDTH * 0.78, 0.165 * sum(heights) + 0.6),
                             sharex=True, gridspec_kw={"height_ratios": heights},
                             constrained_layout=True)
    for ax, task in zip(axes, tasks):
        part = sig[sig["task"] == task].reset_index(drop=True)
        y = np.arange(len(part))[::-1]
        ax.axvline(0, color="black", lw=0.6)
        secondary = part.index[part["family"] == "secondary"]
        if len(secondary):
            boundary = y[secondary[0]] + 0.5
            ax.axhline(boundary, color="#BBBBBB", lw=0.5, ls=(0, (2, 2)))
        for yi, (_, row) in zip(y, part.iterrows()):
            colour = SIGNIFICANT if row["significant_5pct_holm"] else NOT_SIGNIFICANT
            ax.plot([row["ci95_low"], row["ci95_high"]], [yi, yi], color=colour, lw=1.2,
                    solid_capstyle="butt")
            ax.plot(row["delta_macro_f1"], yi, "o", ms=4, mec=colour,
                    mfc=colour if row["significant_5pct_holm"] else "white", mew=1)
        ax.set_yticks(y, part["label"])
        ax.set_ylim(-0.7, len(part) - 0.3)
        ax.tick_params(axis="y", length=0)
        ax.set_title(task, loc="left", fontsize=8, fontweight="bold", pad=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#E3E3E3", lw=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Difference in test macro-F1 (points)")
    handles = [
        plt.Line2D([], [], color=SIGNIFICANT, marker="o", mfc=SIGNIFICANT, lw=1.2,
                   label="Significant after Holm correction"),
        plt.Line2D([], [], color=NOT_SIGNIFICANT, marker="o", mfc="white", lw=1.2,
                   label="Not significant"),
    ]
    axes[0].legend(handles=handles, loc="lower right", frameon=False, ncol=1,
                   bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out)
    plt.close(fig)
    return sig[["task", "family", "label", "delta_macro_f1", "ci95_low", "ci95_high",
                "p_holm", "significant_5pct_holm"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", default="logs/runs")
    parser.add_argument("--summary-dir", default="results/summary")
    parser.add_argument("--out-dir", default="results/summary/appendix")
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    style()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cm = confusion_figure(args.runs_dir, args.summary_dir, out / f"confusion_matrices.{args.format}")
    cm.to_csv(out / "confusion_matrices.csv", index=False)
    print(cm.to_string(index=False))
    forest = forest_figure(args.summary_dir, out / f"significance_forest.{args.format}")
    forest.round(2).to_csv(out / "significance_forest.csv", index=False)
    print(forest.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

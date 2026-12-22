"""Complementarity figures for the report (Task A test set vs Task C Mexico test set).

Reads the per-example test predictions of the final text-only (TextCNN), image-only and
fusion (TextCNN) runs, seeds 0-2, and draws two panels sized for half the text width:

  complementarity_agreement.png  how often the two single-input models are right on the
                                 same tweet (both / only text / only image / neither),
                                 with fusion accuracy marked
  complementarity_recall.png     recall per class for text, image and fusion
                                 (mean and std over seeds), Task A vs Mexico

and complementarity.csv with every number behind them (per seed and mean).
Only reads prediction CSVs: no training, no test-set selection.

Example (run folders as merged on main):
    python scripts/complementarity_figures.py --runs-dir logs/runs --member UCLGPU \
        --out-dir results/summary/complementarity
"""

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TASKS = {"A": "Task A test", "C": "Task C (Mexico)"}
MODELS = {"text_textcnn": "Text", "image": "Image", "fusion_textcnn": "Fusion"}
SEEDS = (0, 1, 2)
CLASSES = {"not_informative": "Not informative", "informative": "Informative"}

# Same colours as the report's existing figures (Figs. 4 and 8).
COLOURS = {"Text": "#8C8C8C", "Image": "#4D8B57", "Fusion": "#3B6EA5"}
BOTH_RIGHT = "#E3E3E3"
BOTH_WRONG = "#3A3A3A"

PANEL_SIZE = (2.7, 2.15)  # inches: one subfigure at 0.49 of the text width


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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def load(runs_dir, member, part, model, seed):
    pattern = f"{runs_dir}/{member}_{part}_{model}_seed{seed}_test_eval_*/predictions_test.csv"
    files = sorted(glob.glob(pattern))
    if len(files) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(files)}")
    return pd.read_csv(files[0], dtype=str)


def compute(runs_dir, member):
    rows = []
    for part in TASKS:
        for seed in SEEDS:
            frames = {m: load(runs_dir, member, part, m, seed) for m in MODELS}
            ids = frames["image"]["image_id"]
            for frame in frames.values():
                if not frame["image_id"].equals(ids):
                    raise SystemExit(f"row order differs between models ({part}, seed {seed})")
            right = {MODELS[m]: (f["correct"] == "True").to_numpy() for m, f in frames.items()}
            t, i, f = right["Text"], right["Image"], right["Fusion"]
            split = t ^ i
            row = {
                "task": part, "seed": seed, "n": len(ids),
                "both_right": (t & i).mean(), "only_text": (t & ~i).mean(),
                "only_image": (~t & i).mean(), "both_wrong": (~t & ~i).mean(),
                "best_possible": (t | i).mean(),
                "expected_both_wrong_if_independent": (1 - t.mean()) * (1 - i.mean()),
                "fusion_right_on_split": f[split].mean(),
                "fusion_right_when_only_text_right": f[t & ~i].mean(),
                "fusion_right_when_only_image_right": f[~t & i].mean(),
            }
            label = frames["image"]["label"].to_numpy()
            for name, frame in frames.items():
                row[f"accuracy_{MODELS[name].lower()}"] = right[MODELS[name]].mean()
                pred = frame["pred"].to_numpy()
                for cls in CLASSES:
                    row[f"recall_{cls}_{MODELS[name].lower()}"] = (pred[label == cls] == cls).mean()
            rows.append(row)
    per_seed = pd.DataFrame(rows)
    mean = per_seed.groupby("task").mean(numeric_only=True).reset_index().assign(seed="mean")
    std = per_seed.groupby("task").std(numeric_only=True).reset_index().assign(seed="std")
    return per_seed, pd.concat([per_seed, mean, std], ignore_index=True)


def agreement_figure(mean, out):
    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout="constrained")
    segments = [("both_right", "Both right", BOTH_RIGHT, "black"),
                ("only_text", "Only text right", COLOURS["Text"], "white"),
                ("only_image", "Only image right", COLOURS["Image"], "white"),
                ("both_wrong", "Both wrong", BOTH_WRONG, "white")]
    tasks = list(TASKS)
    y = np.arange(len(tasks))[::-1]
    for yi, task in zip(y, tasks):
        r = mean.loc[mean["task"] == task].iloc[0]
        left = 0.0
        for key, name, colour, ink in segments:
            width = 100 * r[key]
            ax.barh(yi, width, left=left, height=0.5, color=colour, edgecolor="white",
                    linewidth=0.6, label=name if yi == y[0] else None)
            if key == "both_wrong":
                ax.text(left + width + 1.2, yi, f"{width:.1f}", va="center", ha="left", fontsize=7)
            else:
                ax.text(left + width / 2, yi, f"{width:.1f}", va="center", ha="center",
                        fontsize=7, color=ink)
            left += width
        acc = 100 * r["accuracy_fusion"]
        ax.plot(acc, yi + 0.36, marker="v", markersize=5, color=COLOURS["Fusion"], ls="none",
                label="Fusion accuracy" if yi == y[0] else None)
        ax.text(acc, yi + 0.47, f"{acc:.1f}", color=COLOURS["Fusion"], ha="center",
                va="bottom", fontsize=7)
    ax.set_yticks(y, [TASKS[t].replace(" (", "\n(") for t in tasks])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of test tweets (%)")
    ax.set_ylim(-0.6, 1.75)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_bounds(0, 100)
    # legend fills column by column; this order reads row by row
    handles, labels = ax.get_legend_handles_labels()
    order = ["Both right", "Both wrong", "Only text right", "Fusion accuracy", "Only image right"]
    handles = [handles[labels.index(name)] for name in order]
    ax.legend(handles, order, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, handlelength=1.1, columnspacing=0.7, handletextpad=0.35,
              borderaxespad=0.2)
    fig.savefig(out)
    plt.close(fig)


def recall_figure(mean, std, out):
    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout="constrained")
    groups = [(cls, task) for cls in CLASSES for task in TASKS]
    centres = np.array([0, 1, 2.4, 3.4])
    width = 0.26
    for k, name in enumerate(["Text", "Image", "Fusion"]):
        vals, errs = [], []
        for cls, task in groups:
            col = f"recall_{cls}_{name.lower()}"
            vals.append(mean.loc[mean["task"] == task, col].iloc[0])
            errs.append(std.loc[std["task"] == task, col].iloc[0])
        ax.bar(centres + (k - 1) * width, vals, width, yerr=errs, color=COLOURS[name],
               label=name, error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6})
    ax.set_xticks(centres, ["Task A", "Mexico"] * 2)
    for x, cls in zip([0.5, 2.9], CLASSES.values()):
        ax.text(x, -0.17, cls, ha="center", va="top", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Test recall")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", default="logs/runs")
    parser.add_argument("--member", default="UCLGPU")
    parser.add_argument("--out-dir", default="results/summary/complementarity")
    parser.add_argument("--format", default="png", choices=["png", "pdf"])
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    _, table = compute(args.runs_dir, args.member)
    table.to_csv(out / "complementarity.csv", index=False, float_format="%.4f")
    mean = table[table["seed"] == "mean"]
    std = table[table["seed"] == "std"]
    agreement_figure(mean, out / f"complementarity_agreement.{args.format}")
    recall_figure(mean, std, out / f"complementarity_recall.{args.format}")

    show = ["task", "both_right", "only_text", "only_image", "both_wrong", "best_possible",
            "accuracy_fusion", "fusion_right_on_split"]
    print(mean[show].round(3).to_string(index=False))
    print(f"wrote {out}/complementarity_agreement.{args.format}, "
          f"complementarity_recall.{args.format}, complementarity.csv")


if __name__ == "__main__":
    main()

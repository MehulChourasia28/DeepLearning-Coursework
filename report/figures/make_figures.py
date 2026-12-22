"""Draw every figure in the report from the files in the repository.

Reads only the run folders and the generated tables of the workstation runs (member UCLGPU):
logs/runs/, results/summary/ and results/environment/. Nothing is trained or re-evaluated.
The two example figures also need the CrisisMMD images in data/crisismmd/ (prepare_crisismmd.py);
without them they are skipped.

    python report/figures/make_figures.py                  # all figures -> report/figures/
    python report/figures/make_figures.py --only taskC_results energy_vs_f1

Figures (file names as used in the LaTeX source):
    architecture.pdf          Fig. 1   fusion model
    complementarity_*.png     Fig. 2   via scripts/complementarity_figures.py
    taskA_examples.png        Fig. 3   where fusion helps and fails (Task A)
    taskB_confusion.pdf       Fig. 4   Task B confusion matrices, plain vs weighted fusion
    taskB_tradeoff.pdf        Fig. 5   Task B recall and precision per class
    taskB_errors.png          Fig. 6   confident Task B errors
    taskC_results.pdf         Fig. 7   Task C training mix and Mexico results
    energy_stage_scaling.pdf  Fig. 8   energy by stage and scaling
    energy_vs_f1.pdf          Fig. 9   macro-F1 against energy
    learning_curves.pdf       Fig. 10  learning curves
    confusion_matrices.png,
    significance_forest.png   appendix, via scripts/appendix_figures.py
"""

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from summarise import display_text  # noqa: E402  (shared tweet clean-up for figures)

TEXT_WIDTH = 6.0  # inches, acmart manuscript text width

TEXT, IMAGE, FUSION = "#8C8C8C", "#4D8B57", "#3B6EA5"
SHUFFLE, BALANCED, UNIFORM = "#222222", "#3B6EA5", "#D9822B"
OWN_MACHINES = "#CFCFCF"

TASK_DIR = {"A": "informative", "B": "humanitarian", "C": "event_shift"}
B_CLASSES = ["affected_individuals", "infrastructure_and_utility_damage",
             "rescue_volunteering_or_donation_effort", "other_relevant_information", "not_humanitarian"]
B_SHORT = ["Affected", "Infrastr.", "Rescue", "Other rel.", "Not hum."]
# Training examples per class in the official Task B split (Table 2 of the report).
B_TRAIN = [71, 612, 912, 1279, 3252]
LABEL_NAMES = {
    "informative": "inf.", "not_informative": "not inf.",
    "affected_individuals": "affected individuals",
    "infrastructure_and_utility_damage": "infrastructure damage",
    "rescue_volunteering_or_donation_effort": "rescue/donation",
    "other_relevant_information": "other relevant",
    "not_humanitarian": "not humanitarian",
}


def whole(fig):
    """Save the whole canvas (no tight cropping), so the printed size is exactly the figure size."""
    return Bbox.from_bounds(0, 0, *fig.get_size_inches())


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
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


# ---------------------------------------------------------------- data access

def summary_dir(part):
    return ROOT / "results" / "summary" / TASK_DIR[part] / "final"


def selected_seed(part, model):
    return json.loads((summary_dir(part) / "selected_runs.json").read_text())[model]["seed"]


def one_file(pattern):
    files = sorted(glob.glob(str(ROOT / pattern)))
    if len(files) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(files)}")
    return files[0]


def predictions(member, part, model, seed):
    return pd.read_csv(one_file(
        f"logs/runs/{member}_{part}_{model}_seed{seed}_test_eval_*/predictions_test.csv"), dtype=str)


def history(member, part, model, seed):
    return pd.read_csv(one_file(f"logs/runs/{member}_{part}_{model}_seed{seed}_final_*/history.csv"))


def per_class(frame, classes):
    recall = [(frame.loc[frame["label"] == c, "pred"] == c).mean() for c in classes]
    precision = [(frame.loc[frame["pred"] == c, "label"] == c).mean() if (frame["pred"] == c).any() else 0.0
                 for c in classes]
    return np.array(recall), np.array(precision)


# ---------------------------------------------------------------- Fig. 1

def architecture(out, **_):
    fig = plt.figure(figsize=(TEXT_WIDTH * 0.88, 1.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.03, 10.4)
    ax.set_ylim(0.1, 2.52)
    ax.axis("off")

    def box(x, y, w, text):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="square,pad=0", fc="white", ec="black", lw=0.7))
        ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", fontsize=7.5, linespacing=1.1)
        return x, y, w

    def arrow(x0, y0, x1, y1, label=None, offset=(0.08, 0.1)):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black",
                                                           shrinkA=0, shrinkB=0, mutation_scale=7))
        if label:
            ax.text(x0 + offset[0], y0 + offset[1], label, fontsize=7.5)

    top, bottom, middle = 1.85, 0.15, 1.0
    box(0.0, top, 1.0, "Tweet")
    box(1.6, top, 1.5, "Embedding\n(128-d)")
    box(3.7, top, 1.5, "TextCNN\nor BiLSTM")
    box(0.0, bottom, 1.0, "Image")
    box(1.6, bottom, 3.6, "ResNet18, ImageNet weights\n(frozen, features cached)")
    box(6.2, middle, 1.2, "Concat\n(812-d)")
    box(7.95, middle, 1.0, "MLP\n(256)")
    box(9.5, middle, 0.85, "Class")
    for x0, x1 in ((1.0, 1.6), (3.1, 3.7)):
        arrow(x0, top + 0.31, x1, top + 0.31)
    arrow(1.0, bottom + 0.31, 1.6, bottom + 0.31)
    arrow(5.2, top + 0.31, 6.2, middle + 0.5, "300-d", offset=(0.05, 0.05))
    arrow(5.2, bottom + 0.31, 6.2, middle + 0.12, "512-d", offset=(0.05, -0.3))
    arrow(7.4, middle + 0.31, 7.95, middle + 0.31)
    arrow(8.95, middle + 0.31, 9.5, middle + 0.31)
    fig.savefig(out, bbox_inches=whole(fig))
    plt.close(fig)


# ---------------------------------------------------------------- Figs. 3 and 6

def example_grid(rows, out, data_root, ncols, size, caption, wrap, max_lines=3, text_height=0.62):
    """Thumbnails in equal boxes, with the cleaned tweet and the labels underneath."""
    from PIL import Image

    data_root = Path(data_root)
    missing = [r["image"] for _, r in rows.iterrows() if not (data_root / r["image"]).exists()]
    if missing:
        print(f"  skipped {out.name}: CrisisMMD images not found under {data_root} (run prepare_crisismmd.py)")
        return
    nrows = int(np.ceil(len(rows) / ncols))
    fig = plt.figure(figsize=size)
    grid = fig.add_gridspec(nrows * 2, ncols, height_ratios=[1.0, text_height] * nrows, hspace=0.04, wspace=0.1,
                            left=0, right=1, top=1, bottom=0)
    line = 7.5 * 1.2  # points per caption line
    for k, (_, row) in enumerate(rows.iterrows()):
        r, c = divmod(k, ncols)
        image_ax = fig.add_subplot(grid[2 * r, c])
        text_ax = fig.add_subplot(grid[2 * r + 1, c])
        image = Image.open(data_root / row["image"]).convert("RGB")
        image.thumbnail((600, 600))
        image_ax.imshow(np.asarray(image))
        image_ax.set_anchor("S")  # images of any shape sit on the same baseline
        image_ax.axis("off")
        text_ax.axis("off")
        tweet = display_text(row["tweet_text"], width=wrap, max_lines=max_lines)
        text_ax.text(0.5, 0.97, f"({'abcdefgh'[k]}) {tweet}", transform=text_ax.transAxes, ha="center",
                     va="top", fontsize=7.5, style="italic", linespacing=1.2)
        text_ax.annotate(caption(row), (0.5, 0.97), xycoords="axes fraction", textcoords="offset points",
                         xytext=(0, -line * (tweet.count("\n") + 1) - 3), ha="center", va="top",
                         fontsize=7.5, linespacing=1.2)
    fig.savefig(out, bbox_inches=whole(fig))
    plt.close(fig)


def taskA_examples(out, data_root, **_):
    rows = pd.read_csv(summary_dir("A") / "fusion_examples.csv", dtype=str)
    rows = pd.concat([rows[rows["case"].str.startswith("helps")].head(3),
                      rows[rows["case"].str.startswith("fails")].head(3)])

    def caption(r):
        return (f"True: {LABEL_NAMES[r['label']]}   Fusion: {LABEL_NAMES[r['fusion_pred']]}\n"
                f"Text: {LABEL_NAMES[r['text_pred']]}   Image: {LABEL_NAMES[r['image_pred']]}")

    example_grid(rows, out, data_root, 3, (TEXT_WIDTH * 0.86, 3.35), caption, wrap=28, text_height=0.75)


def taskB_errors(out, data_root, **_):
    rows = pd.read_csv(summary_dir("B") / "error_examples.csv", dtype=str)
    rows = rows[rows["reason"] == "frequent confusion"].head(4)

    def caption(r):
        return f"True: {LABEL_NAMES[r['label']]}\nPred.: {LABEL_NAMES[r['pred']]}"

    example_grid(rows, out, data_root, 4, (TEXT_WIDTH * 0.9, 2.2), caption, wrap=22, max_lines=5,
                 text_height=0.79)


# ---------------------------------------------------------------- Fig. 4

def taskB_confusion(out, member, **_):
    panels = [("fusion_textcnn", "(a) Fusion, cross-entropy"),
              ("fusion_textcnn_weighted_loss", "(b) Fusion, class-weighted loss")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH * 0.82, 2.3), constrained_layout=True)
    for ax, (model, title) in zip(axes, panels):
        frame = predictions(member, "B", model, selected_seed("B", model))
        counts = pd.crosstab(pd.Categorical(frame["label"], B_CLASSES),
                             pd.Categorical(frame["pred"], B_CLASSES), dropna=False).to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Greys", vmin=0, vmax=1.15)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=7.5,
                        color="white" if share[i, j] > 0.55 else "black")
        ax.set_xticks(range(5), B_SHORT, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(5), B_SHORT if ax is axes[0] else [""] * 5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, pad=4)
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    fig.savefig(out, bbox_inches=whole(fig))
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 5

def taskB_tradeoff(out, member, **_):
    stats = {}
    for model in ("fusion_textcnn", "fusion_textcnn_weighted_loss"):
        values = [per_class(predictions(member, "B", model, s), B_CLASSES) for s in (0, 1, 2)]
        recall = np.array([v[0] for v in values])
        precision = np.array([v[1] for v in values])
        stats[model] = {"Test recall": (recall.mean(0), recall.std(0, ddof=1)),
                        "Test precision": (precision.mean(0), precision.std(0, ddof=1))}
    labels = [f"{name}\n({n:,})" for name, n in zip(B_SHORT, B_TRAIN)]
    x = np.arange(5)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH * 0.84, 1.4), constrained_layout=True)
    for ax, metric in zip(axes, ("Test recall", "Test precision")):
        for k, (model, colour, name) in enumerate((("fusion_textcnn", TEXT, "Cross-entropy"),
                                                   ("fusion_textcnn_weighted_loss", FUSION, "Class-weighted"))):
            mean, std = stats[model][metric]
            ax.bar(x + (k - 0.5) * 0.38, mean, 0.38, yerr=std, color=colour, label=name,
                   error_kw=dict(lw=0.6, capsize=1.5, capthick=0.6))
        ax.set_xticks(x, labels, fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(metric)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 7

def taskC_results(out, **_):
    composition = pd.read_csv(summary_dir("C") / "training_composition.csv")
    events = [("hurricane_harvey", "Harvey"), ("hurricane_maria", "Maria"), ("hurricane_irma", "Irma"),
              ("srilanka_floods", "Sri Lanka"), ("iraq_iran_earthquake", "Iraq-Iran")]
    runs = pd.read_csv(summary_dir("C") / "runs.csv")
    models = [("text_textcnn", "Text", SHUFFLE), ("image", "Image", SHUFFLE),
              ("image_event_balanced", "Image, event-bal.", BALANCED), ("fusion_textcnn", "Fusion", SHUFFLE),
              ("fusion_textcnn_event_balanced", "Fusion, event-bal.", BALANCED),
              ("fusion_textcnn_uniform_resample", "Fusion, uniform", UNIFORM)]

    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH * 0.92, 1.8), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(events))
    for k, (row, colour) in enumerate(zip(composition.itertuples(index=False), (TEXT, BALANCED))):
        shares = [getattr(row, f"share_{key}") * 100 for key, _ in events]
        left.bar(x + (k - 0.5) * 0.38, shares, 0.38, color=colour,
                 label="Shuffle / uniform" if k == 0 else "Event-balanced")
    left.set_xticks(x, [name for _, name in events], rotation=30, ha="right", rotation_mode="anchor")
    left.tick_params(axis="x", length=0)
    left.set_ylabel("Share of training draws (%)")
    left.set_ylim(0, 41)
    left.legend(frameon=False, loc="upper right")
    left.set_title("(a) Training event mix")

    for y, (model, name, colour) in enumerate(reversed(models)):
        scores = runs.loc[runs["config"] == model, "test_macro_f1"].to_numpy()
        right.errorbar(scores.mean(), y, xerr=scores.std(ddof=1), fmt="s", ms=4, color=colour,
                       capsize=2, lw=0.8, capthick=0.8)
        right.plot(scores, [y - 0.22] * len(scores), "o", ms=2.6, mfc="white", mec=colour, mew=0.7)
    right.set_yticks(range(len(models)), [name for _, name, _ in reversed(models)])
    right.tick_params(axis="y", length=0)
    right.set_ylim(-0.6, len(models) - 0.4)
    right.grid(axis="x", color="#E3E3E3", lw=0.5)
    right.set_axisbelow(True)
    right.set_xlabel("Mexico test macro-F1")
    right.set_title("(b) Unseen-event results")
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, ms=4, label=l)
               for c, l in ((SHUFFLE, "Shuffle"), (BALANCED, "Event-balanced"), (UNIFORM, "Uniform resampling"))]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=2.6, mew=0.7,
                              label="Single seed"))
    right.legend(handles=handles, loc="lower left", frameon=False, fontsize=6.5, handletextpad=0.3,
                 borderaxespad=0.2)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 8

def energy_stage_scaling(out, **_):
    boundary = pd.read_csv(ROOT / "results" / "environment" / "group_boundary.csv")
    boundary = boundary[~boundary["workflow_stage"].isin(["SUBTOTAL", "TOTAL"])]
    stages = [("final_training", "Final training"), ("development", "Development"),
              ("artefact_production", "Artefacts"), ("part_c_extension", "Task C"), ("evaluation", "Evaluation")]
    workstation = boundary["hardware"] == "UCL RTX 4070 Ti SUPER"
    scaling = pd.read_csv(ROOT / "results" / "environment" / "all_parts" / "scaling_scenarios.csv")
    scaling = scaling[scaling["runs"] == scaling["runs"].iloc[0]].head(3)

    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH * 0.92, 1.62), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(stages))[::-1]
    for yi, (key, _) in zip(y, stages):
        rows = boundary[boundary["workflow_stage"] == key]
        ucl = rows.loc[workstation, "energy_kwh"].sum() * 1000
        own = rows.loc[~workstation, "energy_kwh"].sum() * 1000
        low, high = rows["energy_kwh_low"].sum() * 1000, rows["energy_kwh_high"].sum() * 1000
        left.barh(yi, ucl, 0.6, color=FUSION, label="UCL workstation" if key == "final_training" else None)
        left.barh(yi, own, 0.6, left=ucl, color=OWN_MACHINES, label="Own machines" if key == "final_training" else None)
        total = ucl + own
        left.errorbar(total, yi, xerr=[[total - low], [high - total]], fmt="none", ecolor="black",
                      lw=0.6, capsize=1.5)
        left.text(high + 0.8, yi, f"{total:.1f}", va="center", fontsize=7)
    left.set_yticks(y, [name for _, name in stages])
    left.tick_params(axis="y", length=0)
    left.set_xlabel("Energy (Wh)")
    left.set_xlim(0, 52)
    left.legend(frameon=False, loc="lower right")
    left.set_title("(a) All 380 runs by stage")

    sizes = [1, 10, 100]
    fixed = scaling["fixed_kwh"].to_numpy() * 1000
    data = scaling["data_dependent_kwh"].to_numpy() * 1000
    total = scaling["energy_kwh"].to_numpy() * 1000
    right.plot(sizes, data, "--", color=FUSION, lw=0.9, label="Data-dependent")
    right.plot(sizes, fixed, ":", color="black", lw=0.9, label="Fixed")
    right.plot(sizes, total, "-o", color="black", lw=0.9, ms=3, label="Total")
    for s, t in zip(sizes, total):
        right.annotate(f"{t:.3g}", (s, t), textcoords="offset points", xytext=(0, 5) if s == 1 else (-4, 5),
                       ha="center" if s == 1 else "right", va="bottom", fontsize=7)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xticks(sizes, ["1×", "10×", "100×"])
    right.set_xlim(0.7, 140)
    right.set_xlabel("Dataset size (multiple of ours)")
    right.set_ylabel("Energy (Wh)")
    right.legend(frameon=False, loc="upper left")
    right.set_title("(b) Scaling the UCL runs")
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 9

# Model name in environmental_indicators.csv -> (label, kind, side of the point for the label)
ENERGY_POINTS = {
    "A": {
        "Text only (TextCNN)": ("Text", "text", "l"),
        "Text only (BiLSTM)": ("Text BiLSTM", "text", "b"),
        "Image only (ResNet18)": ("Image", "image", "r"),
        "Fusion (TextCNN + image)": ("Fusion", "fusion", "l"),
        "Fusion (BiLSTM + image)": ("Fusion BiLSTM", "fusion", "b"),
    },
    "B": {
        "Text only (TextCNN)": ("Text", "text", "l"),
        "Text only (BiLSTM)": ("Text BiLSTM", "text", "a"),
        "Image only (ResNet18)": ("Image", "image", "r"),
        "Fusion (TextCNN + image)": ("Fusion", "fusion", "l"),
        "Fusion (TextCNN + image) + weighted loss": ("Weighted loss", "fusion", "r"),
        "Fusion (TextCNN + image) + weighted sampler": ("Sampler", "fusion", "l"),
        "Fusion (BiLSTM + image)": ("Fusion BiLSTM", "fusion", "b"),
    },
    "C": {
        "Text only (TextCNN)": ("Text", "text", "r"),
        "Text only (BiLSTM)": ("Text BiLSTM", "text", "l"),
        "Image only (ResNet18)": ("Image", "image", "b"),
        "Image only (ResNet18) + event-balanced sampling": ("Image, ev.-bal.", "image", "r"),
        "Fusion (TextCNN + image)": ("Fusion", "fusion", "r"),
        "Fusion (TextCNN + image) + event-balanced sampling": ("Ev.-bal.", "fusion", "l"),
        "Fusion (TextCNN + image) + uniform resampling": ("Uniform", "fusion", "b"),
        "Fusion (BiLSTM + image)": ("Fusion BiLSTM", "fusion", "b"),
    },
}
SIDES = {"l": ((-5, 0), "right", "center"), "r": ((5, 0), "left", "center"),
         "a": ((0, 5), "center", "bottom"), "b": ((0, -5), "center", "top")}
KIND = {"text": ("^", TEXT), "image": ("s", IMAGE), "fusion": ("o", FUSION)}


def energy_vs_f1(out, **_):
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH * 0.94, 1.72), constrained_layout=True)
    for ax, part in zip(axes, "ABC"):
        table = pd.read_csv(ROOT / "results" / "environment" / f"part{part}" / "environmental_indicators.csv")
        table = table.set_index("Model")
        for name, (label, kind, side) in ENERGY_POINTS[part].items():
            energy = table.loc[name, "Energy per seed (kWh)"] * 1000
            score = table.loc[name, "Test macro-F1"]
            marker, colour = KIND[kind]
            ax.plot(energy, score, marker, color=colour, ms=4.5, mec="white", mew=0.4)
            offset, ha, va = SIDES[side]
            ax.annotate(label, (energy, score), textcoords="offset points", xytext=offset, ha=ha, va=va,
                        fontsize=6.5)
        ax.set_title(f"Task {part}")
        ax.set_xlabel("Energy per seed (Wh)")
        ax.margins(x=0.22, y=0.14)
    axes[0].set_ylabel("Test macro-F1")
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 10

def learning_curves(out, member, **_):
    panels = [("A", "text_textcnn", "A: Text (TextCNN)"), ("A", "text_bilstm", "A: Text (BiLSTM)"),
              ("A", "image", "A: Image"), ("A", "fusion_textcnn", "A: Fusion (TextCNN)"),
              ("B", "fusion_textcnn", "B: Fusion, cross-entropy"),
              ("B", "fusion_textcnn_weighted_loss", "B: Fusion, weighted loss"),
              ("C", "image", "C: Image"), ("C", "fusion_textcnn", "C: Fusion"),
              ("C", "fusion_textcnn_event_balanced", "C: Fusion, event-balanced")]
    fig, axes = plt.subplots(3, 3, figsize=(TEXT_WIDTH * 0.95, 5.0), sharex=True, constrained_layout=True)
    for ax, (part, model, title) in zip(axes.flat, panels):
        for seed in (0, 1, 2):
            h = history(member, part, model, seed)
            best = h["val_macro_f1"].idxmax()
            ax.plot(h["epoch"], h["train_loss"], "-", color=TEXT, lw=0.9,
                    label="Training" if seed == 0 else None)
            ax.plot(h["epoch"], h["val_loss"], "--", color=FUSION, lw=0.9,
                    label="Validation" if seed == 0 else None)
            ax.plot(h.loc[best, "epoch"], h.loc[best, "val_loss"], "o", color=FUSION, ms=3.5,
                    label="Selected epoch" if seed == 0 else None)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0.5, 17)
    for ax in axes[:, 0]:
        ax.set_ylabel("Loss")
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- figures from other scripts

def other_scripts(out_dir, member):
    for script, extra in (("complementarity_figures.py", ["--member", member]), ("appendix_figures.py", [])):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script),
                        "--runs-dir", str(ROOT / "logs" / "runs"), "--out-dir", str(out_dir), *extra]
                       + (["--summary-dir", str(ROOT / "results" / "summary")] if script == "appendix_figures.py" else []),
                       check=True, stdout=subprocess.DEVNULL)


FIGURES = {
    "architecture": ("architecture.pdf", architecture),
    "taskA_examples": ("taskA_examples.png", taskA_examples),
    "taskB_confusion": ("taskB_confusion.pdf", taskB_confusion),
    "taskB_tradeoff": ("taskB_tradeoff.pdf", taskB_tradeoff),
    "taskB_errors": ("taskB_errors.png", taskB_errors),
    "taskC_results": ("taskC_results.pdf", taskC_results),
    "energy_stage_scaling": ("energy_stage_scaling.pdf", energy_stage_scaling),
    "energy_vs_f1": ("energy_vs_f1.pdf", energy_vs_f1),
    "learning_curves": ("learning_curves.pdf", learning_curves),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=str(ROOT / "report" / "figures"))
    parser.add_argument("--member", default="UCLGPU")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "crisismmd"),
                        help="CrisisMMD folder with data_image/ (only for the two example figures)")
    parser.add_argument("--only", nargs="+", choices=[*FIGURES, "others"],
                        help="draw only these figures ('others' = complementarity and appendix figures)")
    args = parser.parse_args()

    style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, (name, draw) in FIGURES.items():
        if args.only and key not in args.only:
            continue
        print(name)
        draw(out_dir / name, member=args.member, data_root=args.data_root)
    if not args.only or "others" in args.only:
        print("complementarity and appendix figures")
        other_scripts(out_dir, args.member)


if __name__ == "__main__":
    main()

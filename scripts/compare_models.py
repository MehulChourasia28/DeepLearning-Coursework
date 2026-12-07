"""Show two (or more) models side by side on real test examples: the image, the tweet, the true label and what
each model predicted. Uses the selected (median-validation) run of each model, plus all seeds to say how
consistently a model gets an example right.

Two modes:
  compare (default)  where model A is right and B wrong, where B is right and A wrong, and where both are wrong.
                     Without --models: A = the best learned model, B = the worst (by mean test macro-F1).
  --class LABEL      every test example of one class (e.g. all 9 affected_individuals), with every listed
                     model's prediction: the "number correct" the brief asks for, made visible.

Outputs go to results/summary/<task>/final/comparisons/: <name>.png and <name>.csv (one row per example shown,
with every model's prediction, p(true) and seeds correct).

Examples:
  python scripts/compare_models.py --task informative
  python scripts/compare_models.py --task humanitarian
  python scripts/compare_models.py --task humanitarian --models text_textcnn image
  python scripts/compare_models.py --task humanitarian --class affected_individuals \
      --models fusion_textcnn_weighted_loss fusion_textcnn image_weighted_loss text_textcnn
  python scripts/compare_models.py --task humanitarian --pick random --seed 1     # different examples

Needs the images (data/crisismmd/data_image, as for training); reads only logs/runs and results/selection.
"""
import argparse
import glob
import json
import sys
import textwrap
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from crisismmd import experiment, plotting  # noqa: E402
from summarise import display_text  # noqa: E402  (same tweet clean-up as the other example figures)

PARTS = {"informative": "A", "humanitarian": "B", "event_shift": "C"}
NAMES = {"majority": "Majority", "text_textcnn": "Text (TextCNN)", "text_bilstm": "Text (BiLSTM)",
         "image": "Image", "fusion_textcnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)",
         "text_textcnn_weighted_loss": "Text + weighted loss", "image_weighted_loss": "Image + weighted loss",
         "fusion_textcnn_weighted_loss": "Fusion + weighted loss",
         "fusion_textcnn_weighted_sampler": "Fusion + weighted sampler",
         "fusion_textcnn_event_balanced": "Fusion + event-balanced", "fusion_textcnn_uniform_resample":
         "Fusion + uniform resampling", "image_event_balanced": "Image + event-balanced"}
SHORT = {"rescue_volunteering_or_donation_effort": "rescue/donation",
         "infrastructure_and_utility_damage": "infrastructure damage",
         "other_relevant_information": "other relevant", "not_humanitarian": "not humanitarian",
         "affected_individuals": "affected individuals", "not_informative": "not informative"}
GOOD, BAD = plotting.SERIES[0], plotting.SERIES[1]  # blue: A right / B wrong; orange: the reverse


def short(label):
    return SHORT.get(label, label.replace("_", " "))


def load(task, member, data_root):
    """Test predictions of every final run, per model and seed, plus each model's selected run."""
    part = PARTS[task]
    task_name = experiment.TASK_NAMES[task]
    selection = json.loads((REPO / f"results/selection/part{part}_{task}_median_validation_selection.json")
                           .read_text())["runs"]
    by_id = {}
    for path in glob.glob(str(REPO / experiment.LOG_ROOT / f"{member}_*" / "summary.json")):
        s = json.loads(Path(path).read_text())
        by_id[s["experiment_id"]] = (s, Path(path).parent)
    preds = {}  # model -> {seed: frame}
    selected_seed = {}
    for eid, (s, folder) in by_id.items():
        if s.get("activity") != "evaluation" or s.get("task") != task_name or s.get("run_type") != "final":
            continue
        trained = by_id[s["evaluated_experiment_id"]][0]
        frame = pd.read_csv(folder / "predictions_test.csv", dtype={"tweet_id": str, "image_id": str})
        preds.setdefault(s["model"], {})[trained.get("seed")] = frame
        if selection.get(s["model"], {}).get("experiment_id") == trained["experiment_id"]:
            selected_seed[s["model"]] = trained.get("seed")
    macro = {m: pd.Series([experiment_f1(f) for f in seeds.values()]).mean() for m, seeds in preds.items()}
    return preds, selected_seed, macro


def experiment_f1(frame):
    from sklearn.metrics import f1_score
    labels = sorted(c[len("prob_"):] for c in frame.columns if c.startswith("prob_"))
    return f1_score(frame["label"], frame["pred"], average="macro", labels=labels)


def table(models, preds, selected_seed):
    """One row per test example: each model's selected prediction, p(true), and seeds correct."""
    key = ["tweet_id", "image_id"]
    first = preds[models[0]][selected_seed[models[0]]]
    out = first[key + ["event_name", "image", "tweet_text", "label"]].copy()
    for m in models:
        sel = preds[m][selected_seed[m]].set_index(key)
        sel = sel.loc[pd.MultiIndex.from_frame(out[key])]
        out[f"{m}__pred"] = sel["pred"].to_numpy()
        out[f"{m}__p_true"] = [sel.iloc[i][f"prob_{l}"] for i, l in enumerate(out["label"])]
        out[f"{m}__right"] = out[f"{m}__pred"] == out["label"]
        right = sum((f.set_index(key).loc[pd.MultiIndex.from_frame(out[key]), "pred"].to_numpy()
                     == out["label"].to_numpy()).astype(int) for f in preds[m].values())
        out[f"{m}__seeds_right"] = [f"{r}/{len(preds[m])}" for r in right]
    return out


def pick(frame, models, n, how, seed):
    a, b = models[:2]
    na, nb = NAMES.get(a, a), NAMES.get(b, b)
    groups = [(f"{na} right, {nb} wrong", frame[frame[f"{a}__right"] & ~frame[f"{b}__right"]], GOOD,
               lambda f: f[f"{a}__p_true"] - f[f"{b}__p_true"]),
              (f"{nb} right, {na} wrong", frame[~frame[f"{a}__right"] & frame[f"{b}__right"]], BAD,
               lambda f: f[f"{b}__p_true"] - f[f"{a}__p_true"]),
              ("both wrong", frame[~frame[f"{a}__right"] & ~frame[f"{b}__right"]], plotting.TEXT,
               lambda f: -(f[f"{a}__p_true"] + f[f"{b}__p_true"]))]
    rows = []
    for name, pool, color, score in groups:
        pool = pool.drop_duplicates("tweet_id")  # one image per tweet, so a gallery shows different posts
        if how == "random":
            chosen = pool.sample(min(n, len(pool)), random_state=seed)
        else:  # the clearest cases: the largest gap in confidence in the true label
            chosen = pool.assign(_s=score(pool)).sort_values("_s", ascending=False).head(n).drop(columns="_s")
        rows.append((name, color, chosen, len(pool)))
    return rows


def heading(group, models):
    """Two short lines per panel, e.g. '✓ Fusion + weighted loss' / '✗ Text (TextCNN)'."""
    a, b = (NAMES.get(m, m) for m in models[:2])
    return {f"{a} right, {b} wrong": f"✓ {a}\n✗ {b}", f"{b} right, {a} wrong": f"✗ {a}\n✓ {b}",
            "both wrong": f"✗ {a}\n✗ {b}"}.get(group, group)


def draw(sections, models, data_root, path, title, columns):
    from PIL import Image
    plotting.apply_style()
    panels = [(heading(name, models) if name else f"{k + 1}. {row['event_name'].replace('_', ' ')}", color, row)
              for name, color, chosen, _ in sections for k, (_, row) in enumerate(chosen.iterrows())]
    if not panels:
        raise SystemExit("nothing to show")
    rows = -(-len(panels) // columns)
    height = 6.4 * rows + 1.0
    fig = plotting.plt.figure(figsize=(4.6 * columns, height))
    grid = fig.add_gridspec(2 * rows, columns, height_ratios=[3, 2.6] * rows, hspace=0.2, wspace=0.12,
                            top=1 - 1.25 / height, bottom=0.01, left=0.02, right=0.98)
    for index, (name, color, row) in enumerate(panels):
        r, c = divmod(index, columns)
        image_ax, text_ax = fig.add_subplot(grid[2 * r, c]), fig.add_subplot(grid[2 * r + 1, c])
        try:
            with Image.open(data_root / row["image"]) as image:
                image.thumbnail((448, 448))
                image_ax.imshow(image.convert("RGB"))
        except OSError:
            image_ax.text(0.5, 0.5, "image not found", ha="center", va="center", color=plotting.TEXT_2)
        image_ax.set_anchor("SW")  # image flush left, under its heading and above its caption
        image_ax.set_title(name, fontsize=10, loc="left", color=color, fontweight="semibold")
        text_ax.text(0, 1, display_text(row["tweet_text"], width=50, max_lines=4), va="top", fontsize=8.5,
                     color=plotting.TEXT, style="italic", transform=text_ax.transAxes)
        lines = [f"true: {short(row['label'])}  ·  {row['event_name'].replace('_', ' ')}"]
        for m in models:
            mark = "✓" if row[f"{m}__right"] else "✗"
            line = (f"{mark} {NAMES.get(m, m)}: {short(row[f'{m}__pred'])}  "
                    f"(p(true) {row[f'{m}__p_true']:.2f}, seeds right {row[f'{m}__seeds_right']})")
            lines += textwrap.wrap(line, 62, subsequent_indent="    ")
        text_ax.text(0, 0.5, "\n".join(lines), va="top", fontsize=8.3, color=plotting.TEXT_2,
                     transform=text_ax.transAxes, linespacing=1.35)
        for ax in (image_ax, text_ax):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle(title, x=0.02, y=0.995, ha="left", va="top", fontsize=13, fontweight="semibold")
    path.parent.mkdir(parents=True, exist_ok=True)
    plotting.save(fig, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(PARTS))
    p.add_argument("--models", nargs="+", help="model keys, e.g. fusion_textcnn image (default: best vs worst)")
    p.add_argument("--class", dest="label", help="show every test example of this class instead")
    p.add_argument("--n", type=int, default=3, help="examples per group in compare mode (default 3)")
    p.add_argument("--pick", choices=["clearest", "random"], default="clearest",
                   help="clearest = largest confidence gap (default); random = a random sample (see --seed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--member", default="UCLGPU")
    p.add_argument("--data-root", type=Path, default=REPO / "data/crisismmd")
    p.add_argument("--name", help="output file name (without extension)")
    args = p.parse_args()

    preds, selected_seed, macro = load(args.task, args.member, args.data_root)
    learned = sorted((m for m in preds if m != "majority"), key=lambda m: macro[m], reverse=True)
    models = args.models or [learned[0], learned[-1]]
    unknown = [m for m in models if m not in preds]
    if unknown:
        raise SystemExit(f"no final runs for {unknown}; available: {sorted(preds)}")
    if not args.label and len(models) < 2:
        raise SystemExit("compare mode needs two models (A B)")
    frame = table(models, preds, selected_seed)
    out_dir = REPO / f"results/summary/{args.task}/final/comparisons"
    f1s = ", ".join(f"{NAMES.get(m, m)} {macro[m]:.3f}" for m in models)

    if args.label:
        chosen = frame[frame["label"] == args.label].drop_duplicates(["tweet_id", "image_id"])
        if chosen.empty:
            raise SystemExit(f"no test examples of class {args.label!r}")
        if len(chosen) > 12:
            chosen = chosen.sample(12, random_state=args.seed)
        counts = "; ".join(f"{NAMES.get(m, m)} {int(chosen[f'{m}__right'].sum())}/{len(chosen)}" for m in models)
        sections = [("", plotting.TEXT, chosen, len(chosen))]
        name = args.name or f"class_{args.label}"
        title = (f"All {len(chosen)} test examples of '{short(args.label)}': correct (selected runs) — {counts}")
        columns = 3 if len(chosen) <= 9 else 4
    else:
        sections = pick(frame, models, args.n, args.pick, args.seed)
        name = args.name or f"{models[0]}_vs_{models[1]}" + ("" if args.pick == "clearest" else f"_random{args.seed}")
        sizes = "; ".join(f"{s[0]}: {s[3]}" for s in sections)
        title = (f"{NAMES.get(models[0], models[0])} vs {NAMES.get(models[1], models[1])} on the test set "
                 f"(selected runs; mean test macro-F1 {f1s})\nTest examples per group — {sizes}")
        chosen = pd.concat([s[2].assign(group=s[0]) for s in sections])
        columns = args.n

    out_dir.mkdir(parents=True, exist_ok=True)
    chosen.drop(columns=["image"]).to_csv(out_dir / f"{name}.csv", index=False)
    draw(sections, models, args.data_root, out_dir / f"{name}.png", title, columns)
    print(f"Wrote {out_dir.relative_to(REPO)}/{name}.png and .csv")


if __name__ == "__main__":
    main()

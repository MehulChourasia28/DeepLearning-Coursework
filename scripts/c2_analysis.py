"""Part C2 analyses that need only the saved Mexico (test) predictions, no training:

1. The decision rule fixed before any C2 training (docs/part_c.md, Helitha):
   event-balanced sampling "helps" only if its mean Mexico macro-F1 is higher than BOTH plain fusion
   (the baseline) and uniform resampling (the controlled ablation) by more than the seed standard deviation.
   Applied mechanically here. The threshold for each comparison is the larger of the two configurations'
   seed standard deviations (the stricter reading). Verdict: helps / hurts (below both by more than the
   threshold) / no effect.

2. Near-duplicate sensitivity: every model re-scored on Mexico without the rows that have an exact or near
   copy (tweet or image) in the training or validation events (data/crisismmd/prepared/event_shift/
   near_duplicates.json, written by scripts/build_event_split.py). If scores barely move, leakage through
   duplicated posts is not driving the results.

Outputs (results/summary/event_shift/final/): decision_rule.json / .md, near_duplicate_sensitivity.csv / .md

Example:
  python scripts/c2_analysis.py --member UCLGPU
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from compare_models import NAMES, load  # noqa: E402

BASELINE, CHANGE, ABLATION = "fusion_textcnn", "fusion_textcnn_event_balanced", "fusion_textcnn_uniform_resample"
NAMES = {**NAMES, CHANGE: "Fusion + event-balanced sampling", ABLATION: "Fusion + uniform resampling",
         "image_event_balanced": "Image + event-balanced sampling"}
ORDER = ["majority", "text_textcnn", "text_bilstm", "image", "image_event_balanced", "fusion_textcnn",
         CHANGE, ABLATION, "fusion_bilstm"]


def macro_f1(frame, mask=None):
    labels = sorted(c[len("prob_"):] for c in frame.columns if c.startswith("prob_"))
    f = frame if mask is None else frame[mask]
    return f1_score(f["label"], f["pred"], average="macro", labels=labels)


def per_seed(preds, model, mask_of=None):
    return np.array([macro_f1(f, None if mask_of is None else mask_of(f))
                     for _, f in sorted(preds[model].items(), key=lambda kv: (kv[0] is None, kv[0]))])


def decision_rule(preds):
    scores = {m: per_seed(preds, m) for m in (BASELINE, CHANGE, ABLATION)}
    stats = {m: {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                 "per_seed": [round(float(x), 4) for x in v]} for m, v in scores.items()}
    comparisons = {}
    for other in (BASELINE, ABLATION):
        margin = stats[CHANGE]["mean"] - stats[other]["mean"]
        threshold = max(stats[CHANGE]["std"], stats[other]["std"])
        comparisons[other] = {"margin": margin, "threshold": threshold,
                              "above": margin > threshold, "below": margin < -threshold}
    if all(c["above"] for c in comparisons.values()):
        verdict = "helps (hypothesis supported)"
    elif all(c["below"] for c in comparisons.values()):
        verdict = "hurts (negative result)"
    else:
        verdict = "no effect (hypothesis not supported)"
    return {"rule": "event-balanced must beat BOTH plain fusion and uniform resampling by more than the seed "
                    "std (threshold = the larger seed std of the two configurations compared)",
            "metric": "Mexico (test) macro-F1, mean over seeds 0, 1, 2", "configurations": stats,
            "comparisons": comparisons, "verdict": verdict}


def decision_markdown(d):
    s = d["configurations"]
    lines = ["# Part C2: pre-registered decision rule", "",
             f"Rule (fixed before any C2 training): {d['rule']}.", f"Metric: {d['metric']}.", "",
             "| Configuration | Mexico macro-F1 (mean ± std) | Per seed |", "|---|---|---|"]
    for m in (BASELINE, CHANGE, ABLATION):
        lines.append(f"| {NAMES.get(m, m)} | {s[m]['mean']:.3f} ± {s[m]['std']:.3f} | "
                     f"{', '.join(f'{x:.3f}' for x in s[m]['per_seed'])} |")
    lines += ["", "| Event-balanced vs | Margin | Threshold (seed std) | Clears it? |", "|---|---|---|---|"]
    for other, c in d["comparisons"].items():
        clears = "yes, above" if c["above"] else ("yes, below" if c["below"] else "no")
        lines.append(f"| {NAMES.get(other, other)} | {c['margin']:+.3f} | {c['threshold']:.3f} | {clears} |")
    lines += ["", f"**Verdict: {d['verdict']}.**", "",
              "The paired bootstrap tests in significance.md test the same comparisons on test-set sampling "
              "variation; this rule uses seed variation. Report both."]
    return "\n".join(lines) + "\n"


def sensitivity(preds, flagged_path):
    flagged = json.loads(flagged_path.read_text())
    # If the builder found the image features degenerate, its image-based flags are meaningless: keep only the
    # tweet and exact-copy flags (stated in the output).
    usable = lambda reasons: [r for r in reasons if not (flagged.get("warning") and r.startswith("image_cosine"))]
    keys = {(r["tweet_id"], r["image_id"]) for r in flagged["rows"]["test"] if usable(r["reasons"])}
    clean = lambda f: ~pd.Series(list(zip(f["tweet_id"], f["image_id"]))).isin(keys).to_numpy()
    rows = []
    any_frame = next(iter(next(iter(preds.values())).values()))
    n_clean = int(clean(any_frame).sum())
    if n_clean == 0:
        raise SystemExit("every Mexico row is flagged; nothing left to re-score")
    for model in [m for m in ORDER if m in preds] + sorted(set(preds) - set(ORDER)):
        full, sub = per_seed(preds, model), per_seed(preds, model, clean)
        rows.append({"model": model, "name": NAMES.get(model, model), "seeds": len(full),
                     "mexico_rows": len(any_frame), "mexico_rows_without_duplicates": n_clean,
                     "macro_f1_all_mean": full.mean(), "macro_f1_all_std": full.std(ddof=1) if len(full) > 1 else 0,
                     "macro_f1_clean_mean": sub.mean(),
                     "macro_f1_clean_std": sub.std(ddof=1) if len(sub) > 1 else 0,
                     "change_mean": (sub - full).mean()})
    return pd.DataFrame(rows), flagged


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--member", default="UCLGPU")
    p.add_argument("--data-root", type=Path, default=REPO / "data/crisismmd")
    args = p.parse_args()
    preds, _, _ = load("event_shift", args.member, args.data_root)
    out = REPO / "results/summary/event_shift/final"
    out.mkdir(parents=True, exist_ok=True)

    if all(m in preds for m in (BASELINE, CHANGE, ABLATION)):
        d = decision_rule(preds)
        (out / "decision_rule.json").write_text(json.dumps(d, indent=2) + "\n")
        (out / "decision_rule.md").write_text(decision_markdown(d))
        print(decision_markdown(d))
    else:
        print("decision rule skipped: baseline, change and ablation are not all present")

    path = args.data_root / "prepared/event_shift/near_duplicates.json"
    if not path.exists():
        print(f"near-duplicate sensitivity skipped: {path} not found (run scripts/build_event_split.py)")
        return
    table, flagged = sensitivity(preds, path)
    table.to_csv(out / "near_duplicate_sensitivity.csv", index=False)
    n, k = int(table.mexico_rows.iloc[0]), int(table.mexico_rows_without_duplicates.iloc[0])
    lines = ["# Part C2: Mexico scores without near-duplicate posts", "",
             f"{n - k} of {n} Mexico rows have an exact or near copy in the training or validation events "
             f"(tweet token Jaccard >= {flagged['thresholds']['text_jaccard']}, image feature cosine >= "
             f"{flagged['thresholds']['image_cosine']}, identical image file or identical normalised text; "
             f"image check: {flagged['image_check']}). Scores below leave them out; no retraining.", ""]
    if flagged.get("warning"):
        lines += [f"**Warning:** {flagged['warning']}. Image-based flags are therefore ignored here; only "
                  "tweet and exact-copy flags are used.", ""]
    lines += ["| Model | All Mexico rows | Without near-duplicates | Change |", "|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['name']} | {r.macro_f1_all_mean:.3f} ± {r.macro_f1_all_std:.3f} | "
                     f"{r.macro_f1_clean_mean:.3f} ± {r.macro_f1_clean_std:.3f} | {r.change_mean:+.3f} |")
    (out / "near_duplicate_sensitivity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

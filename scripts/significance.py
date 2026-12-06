#!/usr/bin/env python3
"""Significance tests for model comparisons, from the saved test predictions (no training, no new runs).

For each comparison (model vs baseline) on the same test examples:
  - paired bootstrap of the macro-F1 difference: test examples are resampled with replacement (the same
    resample for every seed and both models), and the statistic is the difference averaged over seeds 0-2.
    Gives a 95% confidence interval and a two-sided p-value.
  - McNemar's exact test per seed on paired correctness (b = only the model right, c = only the baseline right).
  - Holm-Bonferroni correction of the bootstrap p-values across all comparisons of the task.

Reads the linked test-evaluation records of one member's final runs (logs/runs/<eval id>/predictions_test.csv).
Writes results/summary/<task>/final/significance.csv and significance.md.

  python scripts/significance.py --task informative --member UCLGPU
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from crisismmd import experiment  # noqa: E402

DONE = {"completed", "early-stopped"}
NAMES = {"majority": "Majority", "text_textcnn": "Text (TextCNN)", "text_bilstm": "Text (BiLSTM)",
         "image": "Image", "fusion_textcnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)"}
COMPARISONS = {  # (model, baseline, question it answers)
    "informative": [
        ("fusion_textcnn", "text_textcnn", "Does adding the image branch help the TextCNN text model?"),
        ("fusion_textcnn", "image", "Does adding the TextCNN text branch help the image model?"),
        ("fusion_bilstm", "text_bilstm", "Does adding the image branch help the BiLSTM text model?"),
        ("fusion_bilstm", "image", "Does adding the BiLSTM text branch help the image model?"),
        ("fusion_bilstm", "fusion_textcnn", "Does swapping TextCNN for BiLSTM change the fusion model?"),
        ("text_bilstm", "text_textcnn", "Does swapping TextCNN for BiLSTM change the text-only model?"),
        ("text_textcnn", "image", "Is text-only different from image-only?"),
    ],
}


def macro_f1_batch(y, p, idx, labels):
    """Macro-F1 for each row of resample indices idx (B x n); y and p are int arrays. Classes absent from both
    truth and prediction in a resample contribute F1 = 0, matching sklearn's zero_division=0 over a fixed label set."""
    yi, pi = y[idx], p[idx]
    f1s = []
    for k in labels:
        tp = ((yi == k) & (pi == k)).sum(1)
        fp = ((yi != k) & (pi == k)).sum(1)
        fn = ((yi == k) & (pi != k)).sum(1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return np.mean(f1s, axis=0)


def load_predictions(member, task_name):
    """{model: {seed: DataFrame}} from the latest completed test evaluation of each final training run."""
    runs = {}
    for p in sorted(Path(experiment.LOG_ROOT).glob(f"{member}_*/summary.json")):
        runs[p.parent.name] = json.loads(p.read_text())
    finals = {k: r for k, r in runs.items() if r.get("activity") == "training" and r.get("run_type") == "final"
              and r.get("run_status") in DONE and r.get("task") == task_name}
    evals = sorted((r for r in runs.values() if r.get("activity") == "evaluation" and r.get("run_status") == "completed"
                    and r.get("evaluated_experiment_id") in finals), key=lambda r: r.get("started_at") or "")
    out = {}
    for e in evals:  # later evaluations of the same training run overwrite earlier ones
        t = finals[e["evaluated_experiment_id"]]
        path = Path(experiment.LOG_ROOT) / e["experiment_id"] / "predictions_test.csv"
        if path.exists():
            out.setdefault(t["model"], {})[t.get("seed") if t.get("seed") is not None else 0] = (
                pd.read_csv(path, dtype={"tweet_id": str, "image_id": str}))
    return out


def fmt_p(p, resamples):
    """A bootstrap p-value of 0 only means smaller than the resolution 1/resamples."""
    return f"< {1 / resamples:.0e}" if p == 0 else f"{p:.3g}"


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--member", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed (fixed for reproducibility)")
    args = parser.parse_args()
    experiment.enter_repo_root()
    preds = load_predictions(args.member, experiment.TASK_NAMES[args.task])
    if not preds:
        raise SystemExit(f"No test predictions found for member {args.member}, task {args.task}")
    comparisons = COMPARISONS.get(args.task) or [
        (a, b, f"{a} vs {b}") for i, a in enumerate(sorted(preds)) for b in sorted(preds)[i + 1:]
        if "majority" not in (a, b)]

    rng = np.random.default_rng(args.seed)
    rows = []
    for model, base, question in comparisons:
        if model not in preds or base not in preds:
            continue
        seeds = sorted(set(preds[model]) & set(preds[base]))
        ref = preds[model][seeds[0]][["image_id", "label"]].reset_index(drop=True)
        labels_all = sorted(set(ref.label))
        code = {lab: i for i, lab in enumerate(labels_all)}
        y = ref.label.map(code).to_numpy()
        pairs = []
        for s in seeds:
            a = preds[model][s].set_index("image_id").loc[ref.image_id]
            b = preds[base][s].set_index("image_id").loc[ref.image_id]
            assert (a.label.to_numpy() == ref.label.to_numpy()).all() and (b.label.to_numpy() == ref.label.to_numpy()).all()
            pairs.append((a.pred.map(code).fillna(-1).astype(int).to_numpy(),
                          b.pred.map(code).fillna(-1).astype(int).to_numpy()))
        n, labels = len(y), list(range(len(labels_all)))
        full = np.arange(n)[None, :]
        observed = np.mean([macro_f1_batch(y, pa, full, labels)[0] - macro_f1_batch(y, pb, full, labels)[0]
                            for pa, pb in pairs])
        diffs = []
        for start in range(0, args.resamples, 1000):
            idx = rng.integers(0, n, size=(min(1000, args.resamples - start), n))
            diffs.append(np.mean([macro_f1_batch(y, pa, idx, labels) - macro_f1_batch(y, pb, idx, labels)
                                  for pa, pb in pairs], axis=0))
        diffs = np.concatenate(diffs)
        p_boot = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        mcnemar = []
        for pa, pb in pairs:
            only_a, only_b = int(((pa == y) & (pb != y)).sum()), int(((pa != y) & (pb == y)).sum())
            mcnemar.append((only_a, only_b, binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0))
        rows.append({
            "model": model, "baseline": base, "question": question, "seeds": len(seeds), "test_examples": n,
            "delta_macro_f1": observed, "ci95_low": np.percentile(diffs, 2.5), "ci95_high": np.percentile(diffs, 97.5),
            "p_bootstrap": p_boot,
            "mcnemar_only_model_right": ";".join(str(m[0]) for m in mcnemar),
            "mcnemar_only_baseline_right": ";".join(str(m[1]) for m in mcnemar),
            "mcnemar_p_per_seed": ";".join(f"{m[2]:.3g}" for m in mcnemar)})
    if not rows:
        raise SystemExit("No comparison had predictions for both models")
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_bootstrap.to_numpy())
    table["significant_5pct_holm"] = table.p_holm < 0.05
    out = experiment.REPO_ROOT / "results" / "summary" / args.task / "final"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "significance.csv", index=False)

    lines = [f"# Significance tests: {args.task} (member {args.member}, test set)", "",
             f"Paired bootstrap over the {table.test_examples.iloc[0]:,} test examples ({args.resamples:,} resamples, "
             f"RNG seed {args.seed}); the statistic is the macro-F1 difference averaged over seeds. McNemar's exact "
             "test per seed on paired correctness. p-values Holm-corrected across the comparisons below.", "",
             "| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |",
             "|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        verdict = ("significant" if r.significant_5pct_holm else "not significant") + " at 5%"
        lines.append(f"| {NAMES.get(r.model, r.model)} vs {NAMES.get(r.baseline, r.baseline)} | "
                     f"{100 * r.delta_macro_f1:+.1f} | [{100 * r.ci95_low:+.1f}, {100 * r.ci95_high:+.1f}] | "
                     f"{fmt_p(r.p_holm, args.resamples)} | {r.mcnemar_p_per_seed.replace(';', ', ')} | {verdict} |")
    lines += ["", "A non-significant difference means the test set cannot distinguish the two models, not that they "
              "are equal. The bootstrap captures test-set sampling variation; seed variation is shown by the "
              "per-seed McNemar results and the mean ± std tables."]
    (out / "significance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:4 + len(table) + 2]))
    print(f"Wrote {out / 'significance.csv'} and significance.md")


if __name__ == "__main__":
    main()

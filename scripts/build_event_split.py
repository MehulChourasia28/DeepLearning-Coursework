#!/usr/bin/env python3
"""Part C2 (new disaster): regroup Part A's agreed-label informativeness data by disaster event.

  train  Harvey, Irma, Maria, Iraq-Iran earthquake, Sri Lanka floods   (brief: 10,399 rows)
  valid  California wildfires                                           (brief:  1,195 rows)
  test   Mexico earthquake                                              (brief:  1,114 rows)

The three official Part A splits are pooled and each row goes to its event's split
(data/crisismmd/prepared/event_shift/, with an extra official_split column).
The split report checks overlap between splits: same IDs, same image file (SHA-256), same
normalised text, plus near-duplicates (token Jaccard >= 0.8, ResNet18 cosine >= 0.95).
Those rows are listed in near_duplicates.json so c2_analysis.py can re-score Mexico without
them. Nothing is dropped unless --drop-overlap is given.

  python scripts/build_event_split.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crisismmd import data  # noqa: E402
from crisismmd.experiment import RESULTS_DIR, write_json  # noqa: E402
from crisismmd.text import normalise, tokenize  # noqa: E402

EXPECTED = {"train": 10399, "valid": 1195, "test": 1114}  # rows per split given in the brief
PAIRS = [("train", "valid"), ("train", "test"), ("valid", "test")]
# Near-duplicate thresholds, both fixed before any C2 training; LEVELS are reported as a sensitivity check
TEXT_JACCARD = 0.8
IMAGE_COSINE = 0.95
LEVELS = {"text_jaccard": (0.7, 0.8, 0.9), "image_cosine": (0.90, 0.95, 0.98)}


def overlap(frames, column, a, b):
    """IDs shared between two splits, with up to ten examples."""
    shared = sorted(set(frames[a][column]) & set(frames[b][column]))
    return {"count": len(shared), "examples": shared[:10]}


def best_text_match(later, earlier):
    """For each row of `later`: the highest token-set Jaccard similarity to any row of `earlier`, and which."""
    from scipy import sparse
    vocab = {}
    def matrix(frame):
        """Sparse row x token matrix of which tokens each tweet contains."""
        rows, cols = [], []
        for i, text in enumerate(frame["tweet_text"]):
            for token in set(tokenize(text)):
                rows.append(i)
                cols.append(vocab.setdefault(token, len(vocab)))
        return rows, cols
    a, b = matrix(later), matrix(earlier)
    shape = len(vocab)
    A = sparse.csr_matrix((np.ones(len(a[0]), np.float32), a), shape=(len(later), shape))
    B = sparse.csr_matrix((np.ones(len(b[0]), np.float32), b), shape=(len(earlier), shape))
    inter = (A @ B.T).toarray()
    union = np.asarray(A.sum(1)) + np.asarray(B.sum(1)).T - inter
    jaccard = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return jaccard.max(1), jaccard.argmax(1)


def best_image_match(later, earlier, features):
    """For each row of `later`: the highest cosine similarity of its image features to any row of `earlier`."""
    a, b = features[later["image"]], features[earlier["image"]]
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    cosine = a @ b.T
    return cosine.max(1), cosine.argmax(1)


def near_duplicates(frames, features):
    """Near-duplicate report per split pair, and the evaluation rows to leave out in the sensitivity analysis."""
    report, flagged = {}, {"valid": {}, "test": {}}
    for later, earlier_splits in (("valid", ["train"]), ("test", ["train", "valid"])):
        for earlier in earlier_splits:
            L, E = frames[later], frames[earlier]
            checks = {"text_jaccard": best_text_match(L, E)}
            if features is not None:
                checks["image_cosine"] = best_image_match(L, E, features)
            pair = {}
            for kind, (score, index) in checks.items():
                threshold = TEXT_JACCARD if kind == "text_jaccard" else IMAGE_COSINE
                order = np.argsort(-score)
                pair[kind] = {
                    "threshold": threshold,
                    "rows_at_or_above": {str(t): int((score >= t).sum()) for t in LEVELS[kind]},
                    "same_label_rate_above_threshold": (
                        round(float((L["label"].to_numpy()[score >= threshold]
                                     == E["label"].to_numpy()[index[score >= threshold]]).mean()), 4)
                        if (score >= threshold).any() else None),
                    "top": [{"score": round(float(score[i]), 4),
                             later: {k: str(L.iloc[i][k]) for k in ("tweet_id", "image_id", "label")}
                             | {"text": str(L.iloc[i]["tweet_text"])[:140]},
                             earlier: {k: str(E.iloc[index[i]][k]) for k in ("tweet_id", "image_id", "label",
                                                                           "event_name")}
                             | {"text": str(E.iloc[index[i]]["tweet_text"])[:140]}}
                            for i in order[:10]]}
                for i in np.flatnonzero(score >= threshold):
                    key = f"{L.iloc[i]['tweet_id']}|{L.iloc[i]['image_id']}"
                    flagged[later].setdefault(key, []).append(f"{kind}>={threshold} vs {earlier}")
            # exact copies (same image file or same normalised text) are near-duplicates too
            for column in ("image_sha256", "text_norm"):
                hit = L[column].isin(set(E[column]))
                for _, row in L[hit].iterrows():
                    flagged[later].setdefault(f"{row['tweet_id']}|{row['image_id']}", []).append(
                        f"identical {column} vs {earlier}")
            report[f"{earlier}_vs_{later}"] = pair
    return report, flagged


def main():
    """Build the event split, run the overlap checks and write the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=data.DATA_ROOT)
    parser.add_argument("--report-dir", type=Path, default=RESULTS_DIR / "partC",
                        help="where the in-repo copy of the split report goes (default results/partC/)")
    parser.add_argument("--features", type=Path, default=None,
                        help="cached image features for the near-duplicate image check "
                             "(default: data/crisismmd/features/resnet18_imagenet1k_v1.npz; skipped if missing)")
    parser.add_argument("--drop-overlap", action="store_true",
                        help="remove valid/test rows sharing tweet text or image content with an earlier split")
    args = parser.parse_args()

    # Pool Part A's official splits, then regroup the rows by event
    source = pd.concat([data.load_split("informative", split, args.data_root).assign(official_split=split)
                        for split in data.SPLITS], ignore_index=True)
    known = {event for events in data.EVENT_SPLIT.values() for event in events}
    unknown = sorted(set(source["event_name"]) - known)
    if unknown:
        raise SystemExit(f"events not assigned to any split: {unknown}")

    # Exact-copy keys (image file hash, normalised tweet text), then exact overlap between the new splits
    hashes = json.loads((args.data_root / "image_sha256.json").read_text())
    source["image_sha256"] = source["image"].map(hashes)
    if source["image_sha256"].isna().any():
        raise SystemExit(f"{int(source['image_sha256'].isna().sum())} images have no SHA-256 entry")
    source["text_norm"] = source["tweet_text"].map(lambda t: " ".join(normalise(t).split()))

    frames = {split: source[source["event_name"].isin(events)].reset_index(drop=True)
              for split, events in data.EVENT_SPLIT.items()}
    checks = {f"{a}_vs_{b}": {column: overlap(frames, column, a, b)
                              for column in ("tweet_id", "image_id", "image", "image_sha256", "text_norm")}
              for a, b in PAIRS}

    # Near duplicates: similar tweet text, or very similar image features
    feature_path = args.features or args.data_root / "features" / "resnet18_imagenet1k_v1.npz"
    features = None
    if feature_path.exists():
        cache = np.load(feature_path)
        features = pd.Series(list(cache["features"].astype(np.float32)), index=cache["image"]).to_dict()
        features = _Lookup(features)
    else:
        print(f"note: no feature cache at {feature_path}; near-duplicate IMAGE check skipped")
    near, flagged = near_duplicates(frames, features)
    warning = None
    if features is not None:
        share = max(v["image_cosine"]["rows_at_or_above"][str(IMAGE_COSINE)] / len(frames[k.split("_vs_")[1]])
                    for k, v in near.items())
        if share > 0.25:  # this many near copies means the features aren't telling photos apart
            warning = (f"{share:.0%} of an evaluation split has an image cosine >= {IMAGE_COSINE}: the feature cache "
                       "looks degenerate (e.g. placeholder images or untrained weights); do not use the image "
                       "near-duplicate results")
            print(f"WARNING: {warning}")

    # Optionally drop valid/test rows that copy an earlier split (off for the runs we report)
    dropped = {}
    if args.drop_overlap:
        for later, earlier in (("valid", ["train"]), ("test", ["train", "valid"])):
            seen = pd.concat([frames[e] for e in earlier])
            mask = (frames[later]["text_norm"].isin(seen["text_norm"])
                    | frames[later]["image_sha256"].isin(seen["image_sha256"]))
            dropped[later] = int(mask.sum())
            frames[later] = frames[later][~mask].reset_index(drop=True)

    # Write the split TSVs and the report (one copy next to the data, one in results/partC/)
    out_dir = args.data_root / "prepared" / "event_shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [c for c in source.columns if c not in ("image_sha256", "text_norm")]
    report = {
        "description": "Part C2 event split of the agreed-label informativeness data (official splits pooled).",
        "events": data.EVENT_SPLIT, "drop_overlap": args.drop_overlap, "dropped_rows": dropped,
        "rows": {split: len(frame) for split, frame in frames.items()},
        "expected_rows_in_brief": EXPECTED,
        "matches_brief": {split: len(frames[split]) == n for split, n in EXPECTED.items()},
        "per_event": {}, "overlap": checks,
        "near_duplicates": {"thresholds": {"text_jaccard": TEXT_JACCARD, "image_cosine": IMAGE_COSINE},
                            "image_check": "done" if features is not None else "skipped (no feature cache)",
                            "warning": warning,
                            "pairs": near,
                            "flagged_rows": {split: len(rows) for split, rows in flagged.items()}},
    }
    for split, frame in frames.items():
        frame[columns].to_csv(out_dir / f"{split}.tsv", sep="\t", index=False)
        for event, group in frame.groupby("event_name", sort=False):
            report["per_event"][event] = {
                "split": split, "rows": len(group), "share_of_split": round(len(group) / len(frame), 4),
                "informative_rate": round(float((group["label"] == "informative").mean()), 4),
                "labels": group["label"].value_counts().to_dict(),
                "official_split_rows": group["official_split"].value_counts().to_dict()}
    flagged_out = {"description": "valid/test rows with an exact or near copy in an earlier split (valid: train; "
                                  "test: train or valid); leave them out to re-score without possible leakage",
                   "thresholds": report["near_duplicates"]["thresholds"],
                   "image_check": report["near_duplicates"]["image_check"],
                   "warning": warning,
                   "rows": {split: [{"tweet_id": k.split("|")[0], "image_id": k.split("|")[1], "reasons": v}
                                    for k, v in sorted(rows.items())] for split, rows in flagged.items()}}
    for folder in (out_dir, args.report_dir):
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / ("split_report.json" if folder == out_dir else "event_split_report.json"), report)
        write_json(folder / "near_duplicates.json", flagged_out)

    # Console summary
    print(f"{'split':6s} {'rows':>6s}  brief   events")
    for split, frame in frames.items():
        print(f"{split:6s} {len(frame):6,d} {'  ok  ' if report['matches_brief'][split] else ' DIFF '}  "
              + ", ".join(f"{e} {n:,}" for e, n in frame["event_name"].value_counts().items()))
    print("\nevent                  split  rows   share  informative")
    for event, info in report["per_event"].items():
        print(f"{event:22s} {info['split']:5s} {info['rows']:5,d}  {info['share_of_split']:6.1%}  "
              f"{info['informative_rate']:.1%}")
    print("\noverlap between new splits (count of shared values):")
    for pair, result in checks.items():
        print(f"  {pair:14s} " + "  ".join(f"{column} {r['count']}" for column, r in result.items()))
    print(f"\nnear duplicates (text Jaccard >= {TEXT_JACCARD}, image cosine >= {IMAGE_COSINE}"
          f"{'' if features is not None else '; image check skipped'}):")
    for pair, kinds in near.items():
        print(f"  {pair:14s} " + "  ".join(f"{k} {v['rows_at_or_above'][str(v['threshold'])]}" for k, v in kinds.items()))
    print("  rows flagged (exact or near copy in an earlier split): "
          + ", ".join(f"{s} {len(r)}" for s, r in flagged.items()))
    if dropped:
        print(f"dropped rows: {dropped}")
    print(f"\nwrote {out_dir}/{{train,valid,test}}.tsv, split_report.json and near_duplicates.json; "
          f"copies in {args.report_dir}/")


class _Lookup:
    """Stack the cached features for a list of image paths (KeyError if one is missing)."""
    def __init__(self, mapping):
        """Wrap a {image path: feature vector} dict."""
        self.mapping = mapping

    def __getitem__(self, paths):
        """Stack the features for a list of image paths."""
        return np.stack([self.mapping[p] for p in paths])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Part C2 (new disaster): regroup Part A's agreed-label informativeness data by disaster event.

  train  Harvey, Irma, Maria, Iraq-Iran earthquake, Sri Lanka floods   (brief: 10,399 rows)
  valid  California wildfires                                           (brief:  1,195 rows)
  test   Mexico earthquake                                              (brief:  1,114 rows)

Input: data/crisismmd/prepared/informative/{train,valid,test}.tsv (all three official splits are pooled,
then every row goes to the split of its event). Output: data/crisismmd/prepared/event_shift/{train,valid,
test}.tsv with the same columns plus `official_split` (which official Part A split the row came from), and
a split report with per-event counts, label rates and overlap checks between the new splits:
  * tweet IDs, image IDs and image paths,
  * identical image files (SHA-256 from data/crisismmd/image_sha256.json, written by the prep script),
  * identical tweet text after the training normalisation (crisismmd.text.normalise).
Rows are only reported, never dropped, unless --drop-overlap is given (then rows of valid/test that share
a tweet text or image file with train, and test rows that share one with valid, are removed).

The report is written to the prepared folder and to results/partC/ (in the repo; it holds counts and IDs only).

Example:
  python scripts/build_event_split.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from crisismmd import data  # noqa: E402
from crisismmd.text import normalise  # noqa: E402
from crisismmd.tracking import write_json  # noqa: E402

EXPECTED = {"train": 10399, "valid": 1195, "test": 1114}
PAIRS = [("train", "valid"), ("train", "test"), ("valid", "test")]


def overlap(frames, column, a, b):
    shared = sorted(set(frames[a][column]) & set(frames[b][column]))
    return {"count": len(shared), "examples": shared[:10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=data.DATA_ROOT)
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "partC",
                        help="where the in-repo copy of the split report goes (default results/partC/)")
    parser.add_argument("--drop-overlap", action="store_true",
                        help="remove valid/test rows sharing tweet text or image content with an earlier split")
    args = parser.parse_args()
    source = pd.concat([data.load_split("informative", split, args.data_root).assign(official_split=split)
                        for split in data.SPLITS], ignore_index=True)
    known = {event for events in data.EVENT_SPLIT.values() for event in events}
    unknown = sorted(set(source["event_name"]) - known)
    if unknown:
        raise SystemExit(f"events not assigned to any split: {unknown}")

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

    dropped = {}
    if args.drop_overlap:
        for later, earlier in (("valid", ["train"]), ("test", ["train", "valid"])):
            seen = pd.concat([frames[e] for e in earlier])
            mask = (frames[later]["text_norm"].isin(seen["text_norm"])
                    | frames[later]["image_sha256"].isin(seen["image_sha256"]))
            dropped[later] = int(mask.sum())
            frames[later] = frames[later][~mask].reset_index(drop=True)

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
    }
    for split, frame in frames.items():
        frame[columns].to_csv(out_dir / f"{split}.tsv", sep="\t", index=False)
        for event, group in frame.groupby("event_name", sort=False):
            report["per_event"][event] = {
                "split": split, "rows": len(group), "share_of_split": round(len(group) / len(frame), 4),
                "informative_rate": round(float((group["label"] == "informative").mean()), 4),
                "labels": group["label"].value_counts().to_dict(),
                "official_split_rows": group["official_split"].value_counts().to_dict()}
    for path in (out_dir / "split_report.json", args.report_dir / "event_split_report.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, report)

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
    if dropped:
        print(f"dropped rows: {dropped}")
    print(f"\nwrote {out_dir}/{{train,valid,test}}.tsv and split_report.json; copy in {args.report_dir}/")


if __name__ == "__main__":
    main()

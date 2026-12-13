#!/usr/bin/env python3
"""Cache frozen ResNet18 (ImageNet) 512-d features for every image in the prepared splits.

fc layer removed, weights' own transforms (resize 256, crop 224, ImageNet norm).
Writes resnet18_imagenet1k_v1.npz (image paths + N x 512 features) and a .json with
versions/runtime/energy to data/crisismmd/features/. Run once, all image and fusion
models reuse it. --log-run also records it as a group run so it counts in the energy totals.

  python scripts/extract_image_features.py --limit 64 --log-run --member ABC   # quick test
  python scripts/extract_image_features.py --log-run --member ABC              # all images
"""
import argparse
import contextlib
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crisismmd import experiment  # noqa: E402
from crisismmd.data import DATA_ROOT  # noqa: E402

NAME = "resnet18_imagenet1k_v1"


class ImageFiles(Dataset):
    """The image files, decoded and resized for ResNet18."""

    def __init__(self, root, paths, transform):
        """Images under root, loaded with the given transform."""
        self.root, self.paths, self.transform = root, paths, transform

    def __len__(self):
        """Number of images."""
        return len(self.paths)

    def __getitem__(self, index):
        """Load one image as RGB and transform it."""
        with Image.open(self.root / self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def required_images(root):
    """Unique image paths referenced by any prepared TSV, in sorted order."""
    paths = set()
    for tsv in sorted((root / "prepared").glob("*/*.tsv")):
        with tsv.open(encoding="utf-8", newline="") as stream:
            paths.update(row["image"] for row in csv.DictReader(stream, delimiter="\t"))
    if not paths:
        raise SystemExit(f"No prepared TSVs found under {root / 'prepared'}; run prepare_crisismmd.py first.")
    return sorted(paths)


def start_tracker(enabled, country):
    """Start an offline CodeCarbon tracker if enabled and installed, else return None."""
    if not enabled:
        return None
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        print("codecarbon not installed: recording runtime only.", flush=True)
        return None
    # offline, and don't write emissions.csv
    tracker = OfflineEmissionsTracker(project_name=NAME, country_iso_code=country,
                                      log_level="error", save_to_file=False)
    tracker.start()
    return tracker


def main():
    """Extract and cache the features for every image in the prepared splits."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None, help="default: <data-root>/features")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-codecarbon", action="store_true", help="skip energy tracking")
    parser.add_argument("--country", default="GBR", help="ISO code for codecarbon's grid carbon intensity")
    parser.add_argument("--limit", type=int, default=None, help="debug: only encode the first N images")
    parser.add_argument("--log-run", action="store_true", help="also record the run with the group run logger")
    parser.add_argument("--member", default=os.environ.get("CRISISMMD_MEMBER"),
                        help="experiment-ID prefix for --log-run (default: $CRISISMMD_MEMBER)")
    parser.add_argument("--rerun-of", default=None, help="experiment_id this run repeats, if any")
    parser.add_argument("--rerun-reason", default=None, help="error, planned replication, changed configuration, ...")
    args = parser.parse_args()
    if args.log_run and not args.member:
        parser.error("--log-run needs --member or $CRISISMMD_MEMBER")

    args.data_root = args.data_root.resolve()
    out_dir = (args.out_dir or args.data_root / "features").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = required_images(args.data_root)
    if args.limit:
        paths = paths[:args.limit]
    print(f"Encoding {len(paths):,} images on {args.device}", flush=True)

    weights = ResNet18_Weights.IMAGENET1K_V1

    # Optional run record. Feature runs use F in place of the part, because every part shares the cache.
    suffix = f"_limit{args.limit}" if args.limit else ""
    logger = contextlib.nullcontext(None)
    if args.log_run:
        experiment.enter_repo_root()
        from scripts.run_logger import RunLogger, new_run_config
        config = new_run_config(
            "templates/feature_extraction_config.json", f"{args.member}_F_resnet18_features{suffix}",
            run_type="debug" if args.limit else "final", batch_size=args.batch_size, country_iso_code=args.country,
            workflow_stage="development" if args.limit else "artefact_production",  # debug runs are development
            rerun_of=args.rerun_of, rerun_reason=args.rerun_reason,
            notes=(f"{len(paths):,} unique images referenced by the prepared TSVs, on {args.device}; output "
                   f"{experiment.relative(out_dir / (NAME + suffix + '.npz'))}. Deterministic inference, no seed."))
        logger = RunLogger(config, root=experiment.LOG_ROOT, track_energy=not args.no_codecarbon)

    with logger as run:
        tracker = None if run is not None else start_tracker(not args.no_codecarbon, args.country)
        # model loading is measured too (see templates/feature_extraction_config.json)
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval().requires_grad_(False).to(args.device)
        loader = DataLoader(ImageFiles(args.data_root, paths, weights.transforms()), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
        if run is not None:
            run.mark_training_start()  # decode + ResNet18 loop
        started = time.perf_counter()
        chunks = []
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, 1):
                chunks.append(model(batch.to(args.device, non_blocking=True)).float().cpu().numpy())
                if run is not None:
                    run.progress(split="feature_extraction", examples=len(batch))
                if batch_index % 20 == 0 or batch_index == len(loader):
                    print(f"  {min(batch_index * args.batch_size, len(paths)):,}/{len(paths):,}", flush=True)
        if run is not None:
            run.mark_training_end()
        runtime = time.perf_counter() - started
        emissions = tracker.stop() if tracker else None
        features = np.concatenate(chunks).astype(np.float32)
        assert features.shape == (len(paths), 512), features.shape
        assert np.isfinite(features).all()
        np.savez(out_dir / f"{NAME}{suffix}.npz", image=np.array(paths), features=features)
    if run is not None:
        print(run.describe())
    # Metadata saved next to the cache
    metadata = {
        "encoder": "torchvision resnet18, ImageNet IMAGENET1K_V1 weights, fc removed, eval mode, frozen",
        "preprocessing": str(weights.transforms()),
        "num_images": len(paths), "feature_dim": int(features.shape[1]),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else experiment.cpu_model(),
        "batch_size": args.batch_size, "runtime_seconds": round(runtime, 2),
        "emissions_kgco2e": run.summary.get("emissions_kgco2e") if run is not None else emissions,
        "carbon_country": args.country if (tracker or run is not None) else None,
        "energy_kwh": (run.summary.get("energy_kwh") if run is not None else
                       tracker.final_emissions_data.energy_consumed if tracker else None),
        "run_logger_experiment_id": run.summary["experiment_id"] if run is not None else None,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
    }
    (out_dir / f"{NAME}{suffix}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {features.shape} features in {runtime:.1f}s to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

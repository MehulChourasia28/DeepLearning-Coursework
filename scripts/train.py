#!/usr/bin/env python3
"""Train one model on one task and log it with the group run logger.

Models: majority, text, image, fusion. Text encoders: textcnn, bilstm.
Best epoch is picked on validation macro-F1 with early stopping. Test is never
used here, scripts/evaluate_final.py does that once all final runs are done.

Each run writes logs/runs/<experiment_id>/ with the logger files plus train.log,
history.csv, metrics.json, predictions_valid.csv and best.pt.

Sampling (Part C2): shuffle (default), event_balanced (each training event drawn
equally often) or uniform_resample (same sampler with equal weights, the ablation).

  export CRISISMMD_MEMBER=SHC
  python scripts/train.py --task humanitarian --model fusion --run-type debug --fraction 0.1 --max-epochs 2
  python scripts/train.py --task humanitarian --model fusion --imbalance weighted_loss --seed 1 --run-type final
  python scripts/train.py --task event_shift --model fusion --sampling event_balanced --seed 0 --run-type final
"""
import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

from crisismmd import data, experiment  # noqa: E402
from crisismmd.engine import class_weights, constant_probs, fit, predict  # noqa: E402
from crisismmd.metrics import compute_metrics  # noqa: E402
from crisismmd.models import build_model, count_trainable  # noqa: E402
from crisismmd.text import Vocab, tokenize  # noqa: E402


def parse_args():
    """Command-line options for one training run."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # What to train
    p.add_argument("--task", required=True, choices=list(data.TASK_LABELS))
    p.add_argument("--model", required=True, choices=["majority", "text", "image", "fusion"])
    p.add_argument("--text-encoder", default="textcnn", choices=["textcnn", "bilstm"])
    p.add_argument("--imbalance", default="none", choices=["none", "weighted_loss", "weighted_sampler"])
    p.add_argument("--sampling", default="shuffle", choices=["shuffle", "event_balanced", "uniform_resample"],
                   help="order of training rows per epoch (Part C2 intervention and ablation)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-type", required=True, choices=["debug", "exploratory", "final"])
    p.add_argument("--purpose", default="", help="short free-text reason for this run (stored as notes)")
    p.add_argument("--rerun-of", default=None, help="experiment_id this run repeats, if any")
    p.add_argument("--rerun-reason", default=None, help="error, planned replication, changed configuration, ...")
    p.add_argument("--member", default=os.environ.get("CRISISMMD_MEMBER"),
                   help="member prefix for experiment IDs (default: $CRISISMMD_MEMBER)")
    p.add_argument("--part", default=None, help="override coursework part (default A/B/C from task)")
    # Data
    p.add_argument("--data-root", type=Path, default=data.DATA_ROOT)
    p.add_argument("--features", type=Path, default=data.DEFAULT_FEATURES)
    p.add_argument("--fraction", type=float, default=1.0, help="random fraction of training rows (debug)")
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--min-freq", type=int, default=2, help="minimum training-set count for a vocab token")
    # Model and optimisation
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    # Hardware and tracking
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    p.add_argument("--no-codecarbon", action="store_true", help="disable energy tracking (not for real runs)")
    args = p.parse_args()

    # Reject combinations that make no sense
    if not args.member:
        p.error("set --member or export CRISISMMD_MEMBER (e.g. SHC)")
    if not 0 < args.fraction <= 1:
        p.error("--fraction must be in (0, 1]")
    if args.model in ("majority", "image"):
        args.text_encoder = None
    if args.model == "majority" and args.imbalance != "none":
        p.error("--imbalance does not apply to the majority baseline")
    if args.sampling != "shuffle" and (args.model == "majority" or args.imbalance == "weighted_sampler"):
        p.error("--sampling needs a learned model and cannot be combined with --imbalance weighted_sampler")
    args.data_root, args.features = args.data_root.resolve(), args.features.resolve()
    return args


def set_seed(seed):
    """Seed every random number generator and turn on deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Train one model and log the run."""
    args = parse_args()
    experiment.enter_repo_root()
    from scripts.run_logger import RunLogger, new_run_config

    if args.threads:
        torch.set_num_threads(args.threads)
    part = args.part or experiment.TASK_PART[args.task]
    key = experiment.model_key(args.model, args.text_encoder, args.imbalance, args.sampling)
    majority = args.model == "majority"
    uses_image = args.model in ("image", "fusion")
    seed_tag = "" if majority else f"_seed{args.seed}"
    # The run record is written before training starts, then filled in as the run goes
    hyperparameters = {
        "model_key": key, "text_encoder": args.text_encoder, "imbalance": args.imbalance,
        "sampling": args.sampling,
        "max_tokens": args.max_len, "min_freq": args.min_freq, "emb_dim": args.emb_dim,
        "head_hidden": args.hidden, "dropout": args.dropout, "weight_decay": args.weight_decay,
        "loss": "cross_entropy" + (" (class-weighted)" if args.imbalance == "weighted_loss" else ""),
        "selection": "best validation macro-F1", "member": args.member,
        "code": "crisismmd package + scripts/train.py",
    }
    config = new_run_config(
        "templates/run_config.json", f"{args.member}_{part}_{key}{seed_tag}_{args.run_type}",
        coursework_part=part, task=experiment.TASK_NAMES[args.task], activity="training",
        workflow_stage=experiment.workflow_stage(part, args.run_type), run_type=args.run_type, model=key,
        seed=None if majority else args.seed, training_examples=None, dataset_fraction=args.fraction,
        batch_size=None if majority else args.batch_size,
        max_epochs=None if majority else args.max_epochs,
        early_stopping_patience=None if majority else args.patience,
        optimizer=None if majority else "Adam", initial_lr=None if majority else args.lr,
        scheduler=None, hyperparameters=hyperparameters, measurement_boundary=experiment.TRAIN_BOUNDARY,
        cache_used=uses_image, cache_path=experiment.relative(args.features) if uses_image else None,
        reuse_notes=("Frozen ResNet18 features reused from the cached .npz; no image decoding or ResNet18 "
                     "inference." if uses_image else "No image features used by this model."),
        rerun_of=args.rerun_of, rerun_reason=args.rerun_reason, notes=args.purpose or None,
    )

    labels = data.TASK_LABELS[args.task]
    num_classes = len(labels)
    with RunLogger(config, root=experiment.LOG_ROOT, track_energy=not args.no_codecarbon) as run:
        log_file = (run.path / "train.log").open("w", encoding="utf-8")

        def log(message):
            """Print a message and append it to train.log."""
            print(message, flush=True)
            log_file.write(message + "\n")

        try:
            log(f"{run.summary['experiment_id']}: task={args.task} model={key} seed="
                f"{'-' if majority else args.seed} run_type={args.run_type} device={args.device}")
            set_seed(args.seed)

            # Load train and valid only, optionally a random fraction of train for debug runs
            image_index, features = data.load_image_features(args.features)
            frames, excluded = {}, 0
            for split in ("train", "valid"):  # never load test here
                frames[split], missing = data.drop_missing_images(
                    data.load_split(args.task, split, args.data_root), image_index)
                excluded += missing
            if args.fraction < 1:
                rng = np.random.default_rng(args.seed)
                size = max(1, round(args.fraction * len(frames["train"])))
                keep = np.sort(rng.choice(len(frames["train"]), size=size, replace=False))
                frames["train"] = frames["train"].iloc[keep].reset_index(drop=True)
            vocab = (Vocab.build((tokenize(t) for t in frames["train"]["tweet_text"]), min_freq=args.min_freq)
                     if args.model in ("text", "fusion") else None)  # vocab from train only
            datasets = {split: data.encode_frame(frames[split], args.task, vocab, image_index, features,
                                                 args.max_len) for split in frames}
            train_labels = datasets["train"].tensors[3].numpy()
            hyperparameters.update(vocab_size=len(vocab) if vocab else None, excluded_rows=excluded)
            if args.task == "event_shift":
                hyperparameters["train_event_rows"] = frames["train"]["event_name"].value_counts().to_dict()
                hyperparameters["valid_events"] = sorted(set(frames["valid"]["event_name"]))
            run.update(training_examples=len(train_labels), hyperparameters=hyperparameters)
            log(f"train rows {len(train_labels):,}, excluded (missing image) {excluded}, "
                f"vocab {len(vocab) if vocab else '-'}")

            # Everything needed to rebuild the model later (scripts/evaluate_final.py)
            checkpoint = {"experiment_id": run.summary["experiment_id"], "labels": labels,
                          "vocab": vocab.itos if vocab else None, "config": {
                              "task": args.task, "model": args.model, "text_encoder": args.text_encoder,
                              "imbalance": args.imbalance, "sampling": args.sampling,
                              "seed": None if majority else args.seed,
                              "emb_dim": args.emb_dim, "hidden": args.hidden, "dropout": args.dropout,
                              "max_len": args.max_len, "min_freq": args.min_freq}}
            if majority:
                # No training: always predict the most common training label
                run.mark_training_start()
                majority_id = int(np.bincount(train_labels, minlength=num_classes).argmax())
                run.progress(split="train", examples=len(train_labels))
                probs = constant_probs(len(datasets["valid"]), num_classes, majority_id)
                checkpoint["majority_class"] = labels[majority_id]
                run.mark_training_end()
                run.update(trainable_parameters=0)
                log(f"majority class: {labels[majority_id]}")
            else:
                # Learned models: build, then train with early stopping on validation macro-F1
                device = torch.device(args.device)
                model = build_model(args.model, num_classes, len(vocab) if vocab else None,
                                    args.text_encoder or "textcnn", args.emb_dim, args.hidden,
                                    args.dropout).to(device)
                run.update(trainable_parameters=count_trainable(model))
                log(f"trainable parameters: {count_trainable(model):,}")
                weights = (class_weights(train_labels, num_classes).to(device)
                           if args.imbalance == "weighted_loss" else None)
                if weights is not None:
                    hyperparameters["class_weights"] = dict(zip(labels, [round(w, 4) for w in weights.tolist()]))
                    run.update(hyperparameters=hyperparameters)
                    log("class weights: " + ", ".join(f"{k} {v}" for k, v in hyperparameters["class_weights"].items()))
                criterion = nn.CrossEntropyLoss(weight=weights)

                # Order of training rows: plain shuffling, or a weighted sampler (with replacement)
                generator = torch.Generator().manual_seed(args.seed)
                row_weights = None
                if args.imbalance == "weighted_sampler":
                    # each class is drawn equally often
                    counts = np.maximum(np.bincount(train_labels, minlength=num_classes), 1)
                    row_weights = 1.0 / counts[train_labels]
                elif args.sampling != "shuffle":
                    # event_balanced and uniform_resample use the same sampler, only the row weights differ
                    names, inverse, counts = np.unique(frames["train"]["event_name"].to_numpy(),
                                                       return_inverse=True, return_counts=True)
                    row_weights = (1.0 / counts[inverse] if args.sampling == "event_balanced"
                                   else np.ones(len(train_labels)))
                    shares = {str(n): round(float(row_weights[inverse == i].sum() / row_weights.sum()), 4)
                              for i, n in enumerate(names)}
                    hyperparameters["expected_event_share_per_epoch"] = shares
                    run.update(hyperparameters=hyperparameters)
                    log(f"sampling {args.sampling}: expected event share per epoch "
                        + ", ".join(f"{n} {v:.1%}" for n, v in shares.items()))
                if row_weights is None:
                    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                                              generator=generator)
                else:
                    sampler = WeightedRandomSampler(torch.as_tensor(row_weights, dtype=torch.double),
                                                    len(train_labels), replacement=True, generator=generator)
                    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, sampler=sampler)
                val_loader = DataLoader(datasets["valid"], batch_size=256)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                run.mark_training_start()  # everything before this counts as setup
                best_state, history, best_epoch, stop_reason = fit(
                    model, train_loader, val_loader, criterion, optimizer, device, args.max_epochs,
                    args.patience, log,
                    on_batch=lambda epoch, batch, loss, n: run.log_batch(loss, optimizer, epoch=epoch,
                                                                         batch=batch, examples=n),
                    on_epoch=lambda epoch, row: run.log_epoch(
                        epoch, train_loss=row["train_loss"], valid_loss=row["val_loss"],
                        valid_macro_f1=row["val_macro_f1"], optimizer=optimizer))
                run.mark_training_end()
                if stop_reason == "early_stopped":
                    run.early_stop()
                model.load_state_dict(best_state)
                checkpoint["state_dict"] = model.state_dict()
                pd.DataFrame(history).to_csv(run.path / "history.csv", index=False)
                probs = predict(model, val_loader, device)
                log(f"selected epoch {best_epoch} ({stop_reason})")

            # Save the checkpoint, validation metrics and validation predictions
            torch.save(checkpoint, run.path / "best.pt")
            metrics = {"valid": compute_metrics(datasets["valid"].tensors[3].numpy(), probs.argmax(1), labels,
                                                data.POSITIVE_LABEL.get(args.task))}
            experiment.write_json(run.path / "metrics.json", metrics)
            data.predictions_frame(frames["valid"], "valid", labels, probs).to_csv(
                run.path / "predictions_valid.csv", index=False)
            run.update(validation_macro_f1=metrics["valid"]["macro_f1"],
                       checkpoint_path=(run.path / "best.pt").as_posix(),
                       predictions_path=(run.path / "predictions_valid.csv").as_posix())
            log(f"val macro-F1 {metrics['valid']['macro_f1']:.4f}  val acc {metrics['valid']['accuracy']:.4f}")
        finally:
            log_file.close()
    print(run.describe())
    if args.run_type == "final":
        print("Test not evaluated here: after all final runs, use scripts/evaluate_final.py")


if __name__ == "__main__":
    main()

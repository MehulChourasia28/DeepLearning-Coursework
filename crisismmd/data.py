"""Loading the prepared splits and cached image features."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from .text import tokenize

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "crisismmd"
DEFAULT_FEATURES = DATA_ROOT / "features" / "resnet18_imagenet1k_v1.npz"

# class order per task (index = class id)
TASK_LABELS = {
    "informative": ["not_informative", "informative"],
    "humanitarian": ["affected_individuals", "infrastructure_and_utility_damage",
                     "rescue_volunteering_or_donation_effort", "other_relevant_information",
                     "not_humanitarian"],
    # Part C2: Part A's labels regrouped by event (see scripts/build_event_split.py)
    "event_shift": ["not_informative", "informative"],
}
POSITIVE_LABEL = {"informative": "informative", "event_shift": "informative"}
# C2 event split from the brief. Mexico is only used for the final test.
EVENT_SPLIT = {
    "train": ["hurricane_harvey", "hurricane_irma", "hurricane_maria", "iraq_iran_earthquake", "srilanka_floods"],
    "valid": ["california_wildfires"],
    "test": ["mexico_earthquake"],
}
SPLITS = ("train", "valid", "test")


# Reading the files made by prepare_crisismmd.py and extract_image_features.py

def load_split(task, split, data_root=DATA_ROOT):
    """Read a prepared TSV as strings so the IDs don't get turned into numbers."""
    return pd.read_csv(Path(data_root) / "prepared" / task / f"{split}.tsv", sep="\t", dtype=str,
                       keep_default_na=False)


def load_image_features(path=DEFAULT_FEATURES):
    """Return ({image path: row}, features array) from the cached .npz."""
    with np.load(path) as cache:
        paths, features = cache["image"].tolist(), cache["features"].astype(np.float32)
    return {p: i for i, p in enumerate(paths)}, features


def drop_missing_images(frame, image_index):
    """Drop rows with no cached image feature (same rows for every model)."""
    keep = frame["image"].isin(image_index)
    return frame[keep].reset_index(drop=True), int((~keep).sum())


# Turning rows into model inputs, and model outputs back into rows

def encode_frame(frame, task, vocab, image_index, features, max_len):
    """Token ids, lengths, image features and labels for one split, in row order."""
    label_to_id = {label: i for i, label in enumerate(TASK_LABELS[task])}
    if vocab is not None:
        encoded = [vocab.encode(tokenize(text), max_len) for text in frame["tweet_text"]]
        tokens = torch.tensor([ids for ids, _ in encoded], dtype=torch.long)
        lengths = torch.tensor([length for _, length in encoded], dtype=torch.long)
    else:
        # image-only and majority models ignore the text, but every batch must have the same
        # four tensors, so they get a single dummy token per row
        tokens = torch.zeros((len(frame), 1), dtype=torch.long)
        lengths = torch.ones(len(frame), dtype=torch.long)
    image = torch.from_numpy(features[[image_index[p] for p in frame["image"]]])
    labels = torch.tensor([label_to_id[label] for label in frame["label"]], dtype=torch.long)
    return TensorDataset(tokens, lengths, image, labels)


def predictions_frame(frame, split, labels, probs):
    """Per-example predictions and class probabilities for one split (the predictions_*.csv files)."""
    out = frame[["event_name", "tweet_id", "image_id", "image", "tweet_text", "label"]].copy()
    out.insert(0, "split", split)
    out["pred"] = [labels[i] for i in probs.argmax(1)]
    out["correct"] = out["label"] == out["pred"]
    for i, label in enumerate(labels):
        out[f"prob_{label}"] = probs[:, i]
    return out

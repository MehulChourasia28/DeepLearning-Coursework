"""Small helpers the scripts share, mostly to connect them to the run logger (scripts/run_logger.py).

The logger uses paths relative to the repo root, so scripts call enter_repo_root() first.
"""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
LOG_ROOT = "logs/runs"  # relative so no home directory ends up in the logs
# Run statuses that count as a finished run (anything else crashed or was interrupted)
DONE = {"completed", "early-stopped"}

# Names and boundary text copied into every run record
TASK_NAMES = {"informative": "binary_informativeness", "humanitarian": "five_class_humanitarian",
              "event_shift": "binary_informativeness_event_shift"}
TASK_PART = {"informative": "A", "humanitarian": "B", "event_shift": "C"}
MACHINE_NOTE = ("CodeCarbon machine mode measures the whole computer, so the idle desktop, display output "
                "and any other open programs are included; see the idle-baseline run for this fixed "
                "background draw.")
TRAIN_BOUNDARY = ("Loading the prepared TSVs and cached image features, tokenisation and training-only "
                  "vocabulary, model construction, training, per-epoch validation, best-epoch validation "
                  "predictions and checkpoint saving; excludes feature extraction (own record), dataset "
                  "download and test evaluation (separate evaluation record). " + MACHINE_NOTE)
EVAL_BOUNDARY = ("Loading the selected checkpoint, the test TSV and cached image features, tokenisation with "
                 "the checkpoint's training vocabulary, test-set prediction, metric calculation and saving "
                 "predictions; excludes training (see evaluated_experiment_id). " + MACHINE_NOTE)


# Paths and files

def enter_repo_root():
    """cd to the repo root so the logger's relative paths and scripts.* imports work."""
    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def relative(path):
    """Path relative to the repo, so logs don't contain anyone's home directory."""
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name


def write_json(path, obj):
    """Write obj as indented JSON."""
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def cpu_model():
    """CPU model name on Linux, macOS or Windows."""
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


# Naming used in run records and result tables

def model_key(model, text_encoder=None, imbalance="none", sampling="shuffle"):
    """Config name like 'fusion_textcnn' or 'fusion_textcnn_weighted_loss'."""
    parts = [model] + ([text_encoder] if model in ("text", "fusion") and text_encoder else [])
    if imbalance and imbalance != "none":
        parts.append(imbalance)
    if sampling and sampling != "shuffle":
        parts.append(sampling)
    return "_".join(parts)


def workflow_stage(part, run_type):
    """Guidance workflow stage for a part and run type."""
    if str(part).upper().startswith("C"):
        return "part_c_extension"
    return "final_training" if run_type == "final" else "development"

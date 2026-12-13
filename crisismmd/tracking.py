"""A few small helpers the scripts share. The actual run tracking is in scripts/run_logger.py."""
import json
import platform
import subprocess
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
REPO_ROOT = RESULTS_DIR.parent


def cpu_model():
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


def portable(path):
    """Repo-relative path, so committed files don't show a home directory."""
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n")

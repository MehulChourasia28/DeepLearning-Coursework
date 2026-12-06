#!/usr/bin/env bash
# One-time environment setup on the UCL RTX 4070 Ti SUPER machine. No sudo needed.
#
#   bash ucl/setup_env.sh
#
# What it does:
#   1. Shows the GPU, driver and CUDA version (the driver must support CUDA >= 12.4).
#   2. Finds conda, or installs Miniforge into $HOME/miniforge3 (override with MINIFORGE_DIR=...).
#   3. Creates (or updates) the conda env "crisismmd-ucl-gpu" from envs/crisismmd-ucl-gpu.yml.
#      Set ENV_PREFIX=/some/scratch/dir/crisismmd-ucl-gpu to build it somewhere other than your home
#      directory, e.g. if your home quota is small (the env is about 6 GB).
#   4. Checks that torch sees the GPU and runs the unit tests.
#
# Alternative without conda (only if python3.12 exists on the machine):  USE_VENV=1 bash ucl/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_NO_CACHE_DIR=1   # don't fill the home quota with a pip cache

echo "== GPU"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: this is not a GPU machine (or the driver is missing). Stopping." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
cuda_version=$(nvidia-smi | grep -oP 'CUDA Version:\s*\K[0-9.]+' || echo "unknown")
echo "Driver supports CUDA ${cuda_version} (needs >= 12.4 for the torch 2.5.1 CUDA 12.4 build)"

if [[ "${USE_VENV:-0}" == "1" ]]; then
  echo "== venv (.venv) with python3.12"
  command -v python3.12 >/dev/null || { echo "python3.12 not found; use the conda route instead." >&2; exit 1; }
  python3.12 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r envs/requirements-ucl-gpu.lock.txt
  PY=.venv/bin/python
  ACTIVATE="source .venv/bin/activate"
else
  echo "== conda"
  CONDA=""
  for candidate in "$(command -v conda || true)" "${MINIFORGE_DIR:-$HOME/miniforge3}/bin/conda" \
                   "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then CONDA="$candidate"; break; fi
  done
  if [[ -z "$CONDA" ]]; then
    dir="${MINIFORGE_DIR:-$HOME/miniforge3}"
    echo "conda not found: installing Miniforge into $dir"
    installer=$(mktemp --suffix=.sh)
    curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" -o "$installer"
    bash "$installer" -b -p "$dir"
    rm -f "$installer"
    CONDA="$dir/bin/conda"
    "$CONDA" init bash >/dev/null   # only for the Miniforge we installed: makes `conda activate` work in new shells
    echo "Miniforge installed; open a new shell (or run: source ~/.bashrc) before using conda activate."
  fi
  echo "using $CONDA"
  if [[ -n "${ENV_PREFIX:-}" ]]; then
    target=(-p "$ENV_PREFIX"); ACTIVATE="conda activate $ENV_PREFIX"
  else
    target=(-n crisismmd-ucl-gpu); ACTIVATE="conda activate crisismmd-ucl-gpu"
  fi
  if "$CONDA" run "${target[@]}" python -c "pass" 2>/dev/null; then
    echo "environment exists: updating it to match envs/crisismmd-ucl-gpu.yml"
    "$CONDA" env update "${target[@]}" -f envs/crisismmd-ucl-gpu.yml --prune
  else
    "$CONDA" env create "${target[@]}" -f envs/crisismmd-ucl-gpu.yml
  fi
  PY=("$CONDA" run --no-capture-output "${target[@]}" python)
fi

echo "== check"
"${PY[@]}" - <<'EOF'
import codecarbon, torch, torchvision
print("python ok | torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| codecarbon", codecarbon.__version__)
print("CUDA build", torch.version.cuda, "| cuDNN", torch.backends.cudnn.version())
assert torch.cuda.is_available(), "torch cannot see the GPU (driver too old for CUDA 12.4?)"
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
EOF
"${PY[@]}" - <<'EOF'
from scripts.run_logger import environment_state
env_hash, mismatches = environment_state()
print("environment hash:", env_hash, "(every run records this; it must stay the same for Parts A, B and C)")
if mismatches:
    raise SystemExit("installed packages differ from envs/requirements-ucl-gpu.lock.txt:\n  " + "\n  ".join(mismatches))
print("all locked packages match exactly")
EOF
"${PY[@]}" -m unittest discover -s tests -t . 2>&1 | tail -3

echo
echo "Setup finished. In every new shell (and inside tmux):  $ACTIVATE"

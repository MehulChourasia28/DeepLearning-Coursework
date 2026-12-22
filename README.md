# CrisisMMD Deep Learning Coursework - Team 1

We trained text-only, image-only and fusion classifiers on CrisisMMD v2.0 tweets from seven 2017 disasters,
for three tasks: informative vs not informative (Part A), five humanitarian categories with a class-imbalance
fix (Part B), and generalisation to a disaster held out from training, the Mexico earthquake (Part C2). The
energy and emissions of every run were logged with CodeCarbon, and all reported results came from a single
UCL RTX 4070 Ti SUPER machine.

## 1. Introduction

CrisisMMD has about 16,000 tweets and 18,000 images from seven disasters in 2017: Hurricanes Harvey, Irma and
Maria, the Mexico and Iraq-Iran earthquakes, the California wildfires and the Sri Lanka floods. The coursework
has three parts:

| Part | Task | What we wanted to know |
|---|---|---|
| A | Informative or not (2 classes) | Does using the text and image together beat either one alone? |
| B | Humanitarian category (5 classes) | Does handling class imbalance help the rare classes? |
| C2 | Informative or not, on a disaster the model never saw | Does balancing the training events help on a new disaster (the Mexico earthquake)? |

Images go through a frozen, pretrained ResNet18 once and the features are cached. On top of that we train
text-only, image-only and fusion (text + image) models, each with three seeds. For every model we pick the
run with the median validation score before looking at any test results, and every final run is tested once.
Energy is logged for all runs, including failed and exploratory ones.

A few terms used throughout: macro-F1 is the F1 score averaged over classes so that rare classes count as
much as common ones. A seed is the random starting point of a run. An ablation is a control run that
removes one ingredient, to check what actually causes an effect. Superseded runs are runs we repeated after
fixing something; they stay in `logs/superseded/` and still count towards the energy total.

## 2. Environment setup and installation

### 2.1 Requirements

- Windows 10/11, macOS or Linux
- [Git](https://git-scm.com/downloads)
- **One of:** [Miniconda](https://www.anaconda.com/download/success) (scroll down to *Miniconda Installers*) for the conda method, **or** [Python 3.12](https://www.python.org/downloads/) for the venv method
- 8 GB RAM and about 10 GB free disk space (about 2 GB of it for the dataset)
- A GPU is **optional**: everything is designed to run on a CPU. The GPU environment needs an NVIDIA GPU whose driver supports CUDA 12.4 or newer.

### 2.2 Installation

There are two ways to set up the environment. Both install Python 3.12 and the same pinned package versions, so **pick one**:

- **Method A: conda (recommended).** Conda installs Python 3.12 for you, so it works even if you have a different Python version installed.
- **Method B: venv.** Use this if you already have Python 3.12 installed and don't want conda.

#### Step 1: Clone the repository

```bash
git clone https://github.com/MehulChourasia28/DeepLearning-Coursework.git
cd DeepLearning-Coursework
```

#### Step 2: Choose CPU or GPU

Use **CPU** if you have no NVIDIA GPU, are on a Mac, or are unsure. The coursework is designed to run on a CPU, so a GPU is only a speed-up.

To check for an NVIDIA GPU, run `nvidia-smi`. An error means use **CPU**. A table means you have one: if **CUDA Version** (top right) is **12.4 or higher**, you can use **GPU**; otherwise update your NVIDIA driver or use CPU.

#### Step 3A: Install with conda

> **Windows:** type these commands into **Anaconda Prompt (miniconda3)** (press the Windows key and search for it). **macOS / Linux:** use a normal terminal.

| File | Environment name | Use it for |
| --- | --- | --- |
| `crisismmd-cpu.yml` | `crisismmd-cpu` | CPU (any OS) |
| `crisismmd-gpu.yml` | `crisismmd-gpu` | NVIDIA GPU (Windows/Linux) |

Create and activate the environment. This takes 5–15 minutes (the GPU version downloads about 2.5 GB). Run the pair that matches your choice:

```bash
conda env create -f crisismmd-cpu.yml
conda activate crisismmd-cpu
```

```bash
conda env create -f crisismmd-gpu.yml
conda activate crisismmd-gpu
```

Your command line should now start with `(crisismmd-cpu)` or `(crisismmd-gpu)`. **Run the `conda activate` line every time you open a new terminal.**

#### Step 3B: Install with venv

> **Windows:** use **Command Prompt**. **macOS / Linux:** use a normal terminal.

**Check that you have Python 3.12.** This should print `Python 3.12.x`:

```bash
py -3.12 --version
```

```bash
python3.12 --version
```

Use the `py -3.12` line on Windows and `python3.12` on macOS/Linux. If you get an error, install Python 3.12 from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** during installation.

**Create the virtual environment.** This makes a `.venv` folder inside the repo, which Git ignores. Use the first line on Windows and the second on macOS/Linux:

```bash
py -3.12 -m venv .venv
```

```bash
python3.12 -m venv .venv
```

**Activate it.** Use the line for your system:
 
| System | Command |
| --- | --- |
| Windows (Command Prompt) | `.venv\Scripts\activate` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| macOS / Linux | `source .venv/bin/activate` |

Your command line should now start with `(.venv)`. **Activate it every time you open a new terminal.**

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and try again (or just use Command Prompt).

**Install the packages.** Run the block that matches your choice. It takes 5–15 minutes.

CPU:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU (installs the CUDA build of PyTorch first, then everything else):

```bash
python -m pip install --upgrade pip
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

#### Step 4: Check the installation

With your environment activated (either method), run:

```bash
python --version
python -c "import torch, torchvision, codecarbon, tensorboard; print(torch.__version__, torch.cuda.is_available(), codecarbon.__version__)"
```

Expected: `Python 3.12.x`, then `2.5.1+cpu False 3.3.2` for CPU (macOS shows `2.5.1 False 3.3.2`; Linux may show `2.5.1+cu124 False 3.3.2`) or `2.5.1+cu124 True 3.3.2` for GPU. If GPU prints `False`, your NVIDIA driver is probably too old. CodeCarbon must be 3.3.2: the run logger needs it (an environment made before this was pinned has 2.8.2; update it as below).

### 2.3 Updating the environment

When someone adds or changes a package, they must update **all three** files: `crisismmd-cpu.yml`, `crisismmd-gpu.yml` and `requirements.txt`. Everyone else then pulls the changes and runs the line for their setup:

| Setup | Command |
| --- | --- |
| Conda, CPU | `conda env update -n crisismmd-cpu -f crisismmd-cpu.yml --prune` |
| Conda, GPU | `conda env update -n crisismmd-gpu -f crisismmd-gpu.yml --prune` |
| venv (CPU or GPU, environment activated) | `pip install -r requirements.txt` |

## 3. Dataset

### 3.1 Download

With your environment activated (conda or venv; both include everything the preparation script needs), run:

```bash
python scripts/prepare_crisismmd.py --workers 12
```

The script downloads the official agreed-label TSVs and their **12,708 unique images**, prepares the targets, and checks sample counts and image decoding. It pins the author repository and image mirror revisions. Re-run the same command to resume an interrupted download; it waits automatically if the mirror rate-limits requests. No GPU or PyTorch is needed for preparation.

### 3.2 Folder structure

```text
data/crisismmd/
  data_image/            Images grouped by disaster and collection date
  splits/                Six unchanged official TSVs (dev = validation)
  prepared/
    informative/         Part A: train.tsv, valid.tsv, test.tsv
    humanitarian/        Part B: train.tsv, valid.tsv, test.tsv
    event_shift/         Part C2: built by scripts/build_event_split.py (the pipeline runs it)
  features/              Cached frozen-ResNet18 features (scripts/extract_image_features.py)
```

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| A — Informativeness (2 classes) | 9,601 | 1,573 | 1,534 |
| B — Humanitarian (5 classes) | 6,126 | 998 | 955 |

Use **`prepared/` for modelling** and predict `label`. Rows contain tweet text, event, IDs and an image path relative to `data/crisismmd/`. Keep `tweet_id` and `image_id` as strings. Official split membership and row order are preserved.

For Part B, injured/dead and missing/found labels map to `affected_individuals`; vehicle damage maps to `infrastructure_and_utility_damage`. This matches the authors' five-class agreed labels. `label_original` retains the source value.

To recheck local files without downloading:

```bash
python scripts/prepare_crisismmd.py --verify-only
```

## 4. Repository layout

```text
crisismmd/                      Shared library
├── data.py                     Load prepared splits and cached image features
├── text.py                     Tweet clean-up, tokeniser, vocabulary
├── models.py                   TextCNN, BiLSTM, text / image / fusion classifiers
├── engine.py                   Training loop with early stopping
├── metrics.py                  Accuracy, F1, per-class scores, confusion matrix
├── plotting.py                 Figure style, model colours, standard plots
└── experiment.py               Shared helpers, glue to the run logger
scripts/
├── prepare_crisismmd.py        Download and verify the dataset
├── extract_image_features.py   Cache ResNet18 image features
├── build_event_split.py        Part C2 event split and duplicate checks
├── train.py                    One training run
├── evaluate_final.py           Pick the median run, then test every final run
├── evaluate_checkpoint.py      Re-score a saved checkpoint
├── run_task.py                 Whole pipeline for one part
├── run_logger.py               Run records and energy tracking
├── idle_baseline.py            Idle power of the machine
├── gpu_telemetry.py            GPU/CPU readings every second
├── energy_tensorboard.py       Live energy in TensorBoard
├── aggregate_runs.py           Build logs/run_log.csv and summary tables
├── summarise.py                Results tables and figures
├── significance.py             Bootstrap and McNemar tests
├── c2_analysis.py              Part C2 decision rule and duplicate check
├── compare_models.py           Side-by-side test examples
├── energy_figures.py           Energy figures and indicators
├── env_report.py               Scaling, dominance, machine consistency
├── import_teammate_runs.py     Teammates' runs from their branches
├── group_boundary.py           Group energy footprint
├── complementarity_figures.py  Report: how often text and image are right on the same tweet
└── appendix_figures.py         Report: confusion matrices and significance forest plot
templates/                      Run configs and measurement method
tests/                          Unit tests, no data or GPU needed
ucl/                            Setup and launch scripts for the UCL machine
envs/                           Pinned environment for the UCL runs
docs/                           Part C2 design
logs/                           Run records (see section 7)
results/                        Generated tables and figures
report/figures/                 Every figure in the report and make_figures.py, which draws them
checkpoints/                    Selected checkpoint of every model, per part
data/                           Dataset and feature cache (not in Git)
requirements.txt                Group environment (pip)
crisismmd-cpu.yml               Group environment (conda, CPU)
crisismmd-gpu.yml               Group environment (conda, GPU)
UCL_GPU_RUNS.md                 How the UCL runs were set up and done
```

## 5. Running the experiments

> **Ground truth.** Every reported result comes from one machine (UCL workstation, NVIDIA RTX 4070 Ti SUPER)
> and one pinned environment (`envs/`, hash `ee906d5dce3f0701`), run by `scripts/run_task.py`.
> Step-by-step run instructions and a map from each brief/guidance requirement to its file:
> [UCL_GPU_RUNS.md](UCL_GPU_RUNS.md).

Hardware of every reported run: AMD Ryzen 9 7900X3D, about 61 GiB RAM,
NVIDIA RTX 4070 Ti SUPER 16 GB, driver 580.126.09, PyTorch 2.5.1 + CUDA 12.4 (recorded per run).

```bash
python scripts/prepare_crisismmd.py --workers 12            # dataset (once)

# Whole parts, as run for the results (GPU, about 5 minutes each):
python scripts/run_task.py --task informative               # Part A
python scripts/run_task.py --task humanitarian              # Part B
python scripts/run_task.py --task event_shift               # Part C2
# Same pipeline on a CPU (1-2 minutes per training run; a pipeline test, not the ground truth):
python scripts/run_task.py --task informative --device cpu --member MYNAME
# Add --dry-run to any of these to see the plan without running anything.

# Single runs:
python scripts/train.py --task informative --model fusion --text-encoder textcnn --seed 0 --run-type final --member MYNAME
python scripts/train.py --task humanitarian --model fusion --imbalance weighted_loss --seed 1 --run-type final --member MYNAME
python scripts/build_event_split.py                                 # Part C2 split (run_task.py does this)
python scripts/train.py --task event_shift --model fusion --sampling event_balanced --seed 2 --run-type final --member MYNAME
python scripts/evaluate_final.py --task informative --member MYNAME   # selection, then test evaluation

# Re-score a submitted checkpoint (no retraining):
python scripts/evaluate_checkpoint.py checkpoints/partA/<file>.pt --split test

# Regenerate every table and figure from the run folders (no training):
python -m scripts.aggregate_runs
python scripts/summarise.py --task informative --member UCLGPU        # also humanitarian, event_shift
python scripts/significance.py --task informative --member UCLGPU     # also humanitarian, event_shift
python scripts/c2_analysis.py --member UCLGPU
python scripts/energy_figures.py --part A --member UCLGPU             # also B, C
python scripts/env_report.py --part A --member UCLGPU                 # also B, C, all
python scripts/import_teammate_runs.py
python scripts/group_boundary.py
python scripts/complementarity_figures.py                             # -> results/summary/complementarity/
python scripts/appendix_figures.py                                    # -> results/summary/appendix/
python report/figures/make_figures.py                                 # every report figure -> report/figures/
```

### 5.1 Configuration

| Setting | Value |
|---|---|
| Image encoder | torchvision ResNet18, ImageNet `IMAGENET1K_V1` weights, frozen in eval mode, its own preprocessing; 512-d features cached once |
| Text | 128-d embeddings; TextCNN (filters 3/4/5 × 100 → 300-d) or one-layer BiLSTM (150 per direction → 300-d); vocabulary from the training split only (min count 2); 64-token limit |
| Fusion | Concatenate text and image features → MLP (dropout 0.5, 256 hidden, ReLU, dropout 0.5) |
| Training | Adam, learning rate 1e-3, batch size 64, at most 20 epochs, early stopping on validation macro-F1 with patience 3 |
| Part B intervention | Class-weighted cross-entropy, w_c = N / (C · n_c) from training labels; extras: weighted sampler, weighted loss on text and image |
| Part C2 change / ablation | Event-balanced sampling (20% per source event) / uniform resampling (same sampler, natural event shares) |
| Seeds | 0, 1, 2 for every learned model; mean ± sample std reported |
| Selection | Checkpoint per run by validation macro-F1; per model, the run with the median validation macro-F1 is chosen (recorded before any test evaluation) for confusion matrices and checkpoints |
| Determinism | `torch.manual_seed`, cuDNN deterministic, benchmark off: re-running Part A reproduced every score exactly |

## 6. Results

Test macro-F1, mean ± std over seeds 0, 1, 2.

| Part A: informative (1,534 test) | | Part B: humanitarian (955 test) | | Part C2: Mexico, unseen (1,114 test) | |
|---|---|---|---|---|---|
| Majority | 0.402 | Majority | 0.138 | Majority | 0.419 |
| Text (TextCNN) | 0.798 ± 0.006 | Text (TextCNN) | 0.513 ± 0.016 | Text (TextCNN) | 0.656 ± 0.016 |
| Text (BiLSTM) | 0.796 ± 0.006 | Image | 0.591 ± 0.006 | Image | 0.771 ± 0.003 |
| Image | 0.791 ± 0.011 | Fusion (TextCNN) | 0.676 ± 0.033 | Fusion (TextCNN), baseline | 0.772 ± 0.006 |
| Fusion (TextCNN) | 0.859 ± 0.013 | Fusion + class-weighted loss | 0.713 ± 0.022 | Fusion + event-balanced sampling | 0.755 ± 0.008 |
| Fusion (BiLSTM) | 0.854 ± 0.014 | Fusion + weighted sampler | 0.699 ± 0.012 | Fusion + uniform resampling (ablation) | 0.751 ± 0.016 |

Full tables (accuracy, precision/recall, per-class scores with the number correct, parameters, training time,
energy) are in `results/summary/<task>/final/summary.md`; significance tests in `significance.md` beside it.
Energy: `results/environment/` (per part, all parts, and the group boundary in `group_boundary.md`).

### 6.1 Findings

- Part A: fusion does clearly better (macro-F1 0.859, against about 0.79 for text or image alone).
- Part B: class-weighted loss gives the best model (0.713 against 0.676), and most of the gain is on the
  rarest class, where F1 goes from 0.15 to 0.37.
- Part C2: event-balanced sampling didn't help on the Mexico earthquake. It scored slightly below plain
  fusion (0.755 against 0.772), and the rule we fixed before training counts it as no effect.
- The whole project used 53.6 Wh across every machine and run, and only 0.3% of the training energy went on
  failed runs.

### 6.2 Selected checkpoints

`checkpoints/partA/` (6 models), `checkpoints/partB/` (10) and `checkpoints/partC/` (9) hold the
median-validation checkpoint of every model, named `<task>_<model>_<run ID>.pt`. Each contains the weights (just
the predicted class for the majority baseline), the training vocabulary, the class order and the training config,
so `scripts/evaluate_checkpoint.py` rebuilds the model and reproduces the logged test scores.

## 7. Conventions for contributors

- **Run IDs** are `<MEMBER>_<PART>_<model>_seed<k>_<run_type>_<UTC timestamp>_<hash>`, e.g.
  `UCLGPU_B_fusion_textcnn_weighted_loss_seed2_final_20261206T182404_1a2b3c4d`. `UCLGPU` marks the ground-truth
  runs; teammates' branches use their own prefixes (`SHC`, `AYN`) or none. New runs should always set a prefix
  (`--member` or `CRISISMMD_MEMBER`) so members' records never collide. Feature-extraction runs use `F` in place
  of the part (e.g. `UCLGPU_F_resnet18_features_...`), because one feature cache is shared by every part.
- **One folder per run** in `logs/runs/<run ID>/`: `summary.json` (the complete record), `config.json`,
  `energy.csv` and `energy_timeseries.csv`, plus `history.csv`, `epochs.csv`, `metrics.json`,
  `predictions_valid.csv`, `train.log` for training runs and `predictions_test.csv` for test evaluations.
  Run folders are **never edited or deleted**: a replaced run moves to `logs/superseded/<label>/` with a note
  (the guidance penalises hiding runs).
- **Generated, not hand-written**: `logs/run_log.csv`, `logs/*summary*`, everything in `results/` and
  `checkpoints/`. Never hand-edit or hand-merge them; regenerate them from the run folders (commands below).
- **Not in Git** (`.gitignore`): `data/`, per-run `best.pt` (selected ones are copied to `checkpoints/`),
  `codecarbon.log` and CodeCarbon `emissions*.csv` (they contain local paths or coordinates).
- **Merging into main**: use a merge commit, not a squash, so that the history keeps the pre-registered C2
  design (`3051726`, committed before the C2 runs) and the superseded Part A execution (`4ab26a9`). If generated
  files conflict, keep this branch's version and regenerate. Teammates' branches stay as development evidence:
  `scripts/import_teammate_runs.py` reads them from `origin/<member>` into `results/environment/other_hardware/`.

## 8. Citations and licences

- **CrisisMMD v2.0** dataset: Alam, Ofli and Imran (2018), *CrisisMMD: Multimodal Twitter Datasets from
  Natural Disasters*, ICWSM. Licence CC BY-NC-SA 4.0 (Hugging Face `QCRI/CrisisMMD`). Not redistributed here;
  `scripts/prepare_crisismmd.py` downloads it at pinned revisions.
- **Official task splits and baselines**: Ofli, Alam and Imran (2020), *Analysis of Social Media Data using
  Multimodal Deep Learning for Disaster Response*, ISCRAM. Agreed-label TSVs from
  `github.com/firojalam/multimodal_social_media` (Python 2.7 author code, used as a reference only; no licence
  stated in that repository).
- **ResNet18 weights and preprocessing**: torchvision (BSD-3-Clause), He et al. (2016), *Deep Residual Learning
  for Image Recognition*, CVPR.
- **Energy tracking**: CodeCarbon 3.3.2 (MIT licence). Carbon intensity: NESO Carbon Intensity API
  (`api.carbonintensity.org.uk`), see `templates/measurement_method.json`.
- **Related work named in the brief**: Abavisani et al. (2020), CVPR; Teng and Ohman (2025), NLP4DH.
- **Code**: written by the group (Part C2 design and event split by Helitha, `docs/part_c.md`), with AI
  assistance declared according to the module's AI-use policy.

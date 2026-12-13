# Ground-truth runs on the UCL RTX 4070 Ti SUPER machine (branch `ucl-gpu-runs`)

The results that go into the report, presentation and video come from **one machine**: a UCL GPU workstation
with an NVIDIA RTX 4070 Ti SUPER. Every Part A, B and C run uses it, with one pinned software environment. That
way, training times, metrics and energy can be compared directly: the CPU, GPU, core count, driver, library
versions and measurement method stay the same throughout. Each run records these facts, so this can be shown
rather than just claimed.

All three parts were run this way: Part A (6 Dec 2026), Part B (6 Dec) and Part C2 (7 Dec), all with member prefix `UCLGPU`, the same environment hash and the same measurement method. The README has the headline results, the repository layout and the conventions for merging into main.

## What this branch contains, and where it came from

| Piece | Source | Notes |
|---|---|---|
| `crisismmd/` package, `scripts/train.py`, `evaluate_final.py`, `extract_image_features.py`, `summarise.py`, `energy_figures.py`, `idle_baseline.py` | helitha's branch | Task-generic (A/B/C), GPU-aware; the test split is evaluated only after the median-validation selection is saved |
| Architecture | helitha's | TextCNN 3/4/5×100 or BiLSTM 150×2 → 300-d text; frozen ResNet18 512-d image; concat → MLP 256, dropout 0.5; Adam 1e-3, batch 64, ≤20 epochs, patience 3 on validation macro-F1; vocab min freq 2 (training split only), 64 tokens |
| `scripts/run_logger.py`, `aggregate_runs.py`, `templates/` | group logger (Mehul/helitha) | CodeCarbon 3.3.2; GPU energy from NVML, CPU from RAPL if readable; per-component uncertainty bounds; TensorBoard |
| `scripts/env_report.py` | ported from Aayan's `part_a/report.py` | 1×/10×/100× scaling (fixed vs data-dependent), hyperparameter-search sensitivity, "environmentally dominated" labels, marginal carbon cost, storage scaling |
| `scripts/import_teammate_runs.py` | new | Teammates' earlier runs on other hardware → separate development table (they are never mixed into this machine's log) |
| `scripts/run_task.py`, `scripts/gpu_telemetry.py`, `ucl/*.sh`, `envs/` | new | Resumable pipeline, pre-flight checks, 1 Hz GPU/CPU telemetry, tmux launcher, pinned environment |
| `scripts/build_event_split.py`, `docs/part_c.md` | helitha's (C2 design and split) | Restored unchanged, then extended with near-duplicate tweet and image checks |
| `scripts/significance.py`, `c2_analysis.py`, `compare_models.py`, `group_boundary.py` | new | Paired bootstrap + McNemar with Holm per family; C2 decision rule and near-duplicate sensitivity; real-example comparison figures; group footprint over every machine |

Changes made to the code taken from other branches:
- The run logger also records `hostname`, `gpu_uuid`, the GPU driver, power limit and max clock, CPU cores and
  maximum frequency, the CPU governor, Python/CUDA/cuDNN versions, `git_commit`/`git_dirty`, whether RAPL is
  readable, the determinism flags and peak GPU memory. It also records **`setup_seconds`** (data, vocabulary and
  model construction) separately from **`training_loop_seconds`** (epochs including per-epoch validation).
  "Training time" in the results tables is `training_loop_seconds`.
- `train.py` sets `cudnn.deterministic=True`, `cudnn.benchmark=False` and seeds CUDA (`torch.cuda.manual_seed`; one GPU).
- `extract_image_features.py` now loads ResNet18 *inside* the measured run (the boundary text already said it
  did), and files the 64-image debug extraction under `development`.
- Training runs sample CPU/RAM power every 1 s, not 5 s (`templates/run_config.json`), matching the other
  templates. GPU training runs last only seconds, and the CPU estimate is load × TDP per sample. GPU energy
  comes from NVML's cumulative counter either way.
- `templates/measurement_method.json` describes this machine (method ID `M2_ucl_rtx4070tisuper_…`). The carbon
  intensity (122 gCO₂e/kWh, NESO 12-month GB average) and uncertainty factors are the group's, unchanged.

## 1. One-time setup on the UCL machine

SSH in the way UCL told you to (through the CS gateway if you're off campus). Then:

```bash
git clone https://github.com/MehulChourasia28/DeepLearning-Coursework.git
cd DeepLearning-Coursework
git checkout ucl-gpu-runs

bash ucl/setup_env.sh          # about 6 GB; installs Miniforge in your home dir if there is no conda; no sudo
conda activate crisismmd-ucl-gpu
```

`setup_env.sh` prints the GPU, driver and CUDA version. It then checks that torch 2.5.1 (CUDA 12.4 build) can
see the GPU, and runs the unit tests. If your home quota is small, build the environment elsewhere with
`ENV_PREFIX=/path/to/scratch/crisismmd-ucl-gpu bash ucl/setup_env.sh`, then
`conda activate /path/to/scratch/crisismmd-ucl-gpu`.

**One environment for Parts A, B and C.** Create the environment once and don't install or upgrade anything in
it afterwards. All Part B and Part C options (C1 missing modalities, C2 new disaster, C3 separate labels) use the
same building blocks as Part A: small PyTorch text networks, cached frozen-ResNet18 features and scikit-learn
metrics. So they need no extra packages. Python is pinned to 3.12.3, and every package (including the CUDA
libraries) to an exact version in `envs/requirements-ucl-gpu.lock.txt`. `setup_env.sh` prints an
**environment hash**, and every run records it (`environment_hash`, `environment_matches_lock`).
`scripts/run_task.py` refuses to start if any installed package differs from the lock file, and warns if the hash
differs from earlier runs. The consistency report lists the hash with the other machine fields. If something does
drift, `bash ucl/setup_env.sh` re-syncs the environment to the lock file.

**Data** (about 1.4 GB). Downloading is outside the reporting boundary, so it isn't a logged run:

```bash
# Optional, if home quota is small: keep the data on scratch space and link it in
#   mkdir -p /path/to/scratch/crisismmd-data && ln -s /path/to/scratch/crisismmd-data data
python scripts/prepare_crisismmd.py --workers 12   # re-run until it says "Verified 12,708/12,708 images"
```

**CPU energy counter (optional, only if you have sudo).** Without root, Linux usually hides the RAPL counter.
CodeCarbon then *estimates* CPU energy, while GPU energy is still *measured* through NVML. Either is fine;
each run records which applied. Just keep the setting the same for A, B and C. With sudo:
`sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*/*/energy_uj`
(this resets at reboot).

## 2. Run Part A

```bash
conda activate crisismmd-ucl-gpu
python scripts/run_task.py --task informative --dry-run   # checks + plan, runs nothing
bash ucl/start_task.sh A                                    # starts the real run inside tmux
```

- Watch it: `tmux attach -t crisismmd-A`. Detach with **Ctrl-b then d**; the run keeps going after you log out.
- Quick status without attaching: `bash ucl/status.sh`.
- Everything printed is also saved to `logs/console/partA_<timestamp>.log`.

The pipeline, in order (each step is its own process and its own logged run):

| Step | Run type / stage | What |
|---|---|---|
| 0 | not a run | Pre-flight checks. It refuses to start if: the GPU isn't a 4070 Ti SUPER; another process is using the GPU; the data isn't verified; or tracked code differs from the last commit. Then a machine snapshot (`logs/machine/`) and 1 Hz telemetry (`logs/telemetry/`) |
| 1 | debug / development | Idle baseline, 120 s: this machine's background power draw |
| 2 | debug / development, then final / artefact_production | ResNet18 feature cache, 64-image test, then all 12,708 images (A and B share it) |
| 3 | debug / development | GPU smoke tests: both fusion models, 10% of the training data, 2 epochs |
| 4 | final / final_training | Majority baseline, then {TextCNN, BiLSTM, image, fusion-TextCNN, fusion-BiLSTM} × seeds 0, 1, 2. Seeds are the outer loop, so any drift in the machine's state is spread across all models |
| 5 | final / evaluation | Median-validation selection saved with a timestamp, **then** one linked test-evaluation record per trained model |
| 6 | not a run | Experiment log, results tables/figures, energy figures, scaling and consistency report, teammates' table, selected checkpoints → `checkpoints/partA/` |

**Interrupted or failed?** Close the old session (`tmux kill-session -t crisismmd-A`) and run
`bash ucl/start_task.sh A` again. Finished runs are skipped. A run that failed or was interrupted keeps its
record (`run_type=failed`, as the guidance requires). The repeat is linked to it through `rerun_of` and
`rerun_reason`.

**Rules for comparable runs.** Don't run anything else on the GPU machine while a part is running. Don't edit
code in the middle of a part: commit first, otherwise pre-flight stops. Keep the same machine, driver and
environment for A, B and C. The consistency report shows any field that changed.

## 2b. Run Part B (five-class humanitarian)

Same machine, same environment (hash `ee906d5dce3f0701`), same pipeline. Commit any code changes first.

```bash
conda activate crisismmd-ucl-gpu
python scripts/run_task.py --task humanitarian --dry-run   # checks + plan, runs and writes nothing
bash ucl/start_task.sh B                                     # real run in tmux session crisismmd-B
```

What differs from Part A:

| Step | Run type / stage | What |
|---|---|---|
| 1 | debug / development | A new 120 s idle baseline, filed under Part B: evidence that the machine is in the same state as for Part A |
| 2 | not a run | The feature cache made in Part A is reused (all Part B images are in it); no extraction |
| 3 | debug / development | Smoke tests of the two imbalance code paths: fusion + weighted loss, fusion + weighted sampler |
| 3b | exploratory / development | Seed 0, validation only, never test-evaluated: fusion with plain CE, with class-weighted loss and with a weighted sampler. Repeats the group's choice of intervention on this machine. The headline intervention (class-weighted loss, `w_c = N / (C × n_c)` from the training labels only) was fixed in advance; these runs document it |
| 4 | final / final_training | Majority, then 9 configurations × seeds 0, 1, 2. **Brief:** text (TextCNN), image, fusion (TextCNN) with plain CE, and fusion + class-weighted loss (same architecture, optimiser, batch size, epochs, early stopping). **Extras:** class-weighted loss on text and on image, a weighted sampler on fusion, BiLSTM text and fusion |
| 5–6 | as Part A | Selection, then test evaluation; reports; checkpoints → `checkpoints/partB/`; plus a group report over all parts (`results/environment/all_parts/`) |

Significance tests are Holm-corrected within two families: **primary** (the brief's four comparisons: the
intervention on fusion, fusion vs text, fusion vs image, text vs image) and **secondary** (the extras), so the
extras don't weaken the headline tests.

Then commit and push as for Part A:

```bash
git add logs results checkpoints
git commit -m "Part B ground-truth runs on UCL RTX 4070 Ti SUPER"
git push origin ucl-gpu-runs
```

## 2c. Example figures: real images and tweets (no training)

The brief's qualitative analysis is produced by the pipeline: Part A `fusion_examples.png` (6 cases where fusion
helps or fails), Part B `error_examples.png` (6 errors, rarest class first), `confusion_pairs.csv`,
`class_tradeoff*.png` and the per-class table with the number correct per seed (`summary.md`).

`scripts/compare_models.py` puts models side by side on test examples (selected runs; "seeds right" uses all
three seeds). It reads only `logs/runs` and the images, so it can be run at any time:

```bash
python scripts/compare_models.py --task informative          # best vs worst learned model
python scripts/compare_models.py --task humanitarian
python scripts/compare_models.py --task humanitarian --class affected_individuals \
    --models fusion_textcnn_weighted_loss fusion_textcnn image_weighted_loss text_textcnn
python scripts/compare_models.py --task humanitarian --models image text_textcnn --pick random --seed 1
```

Outputs: `results/summary/<task>/final/comparisons/<name>.png` and `.csv`.

## 2d. Run Part C2 (generalisation to a new disaster)

Same machine, environment and pipeline. It replicates the design Helitha fixed before his C2 runs
(`docs/part_c.md`), now with the hypothesis, ablation and decision rule committed to git **before** any UCL C2
training.

```bash
conda activate crisismmd-ucl-gpu
python scripts/run_task.py --task event_shift --dry-run   # checks + plan; runs and writes nothing
bash ucl/start_task.sh C                                   # real run in tmux session crisismmd-C
```

| Step | Run type / stage | What |
|---|---|---|
| 1 | debug / development | A new 120 s idle baseline, filed under Part C (stage `development`, like the Part A and B baselines: it measures the machine, not the extension) |
| 2 | not a run | Feature cache from Part A reused. **Event split built** (`scripts/build_event_split.py`): train = Harvey, Irma, Maria, Iraq-Iran, Sri Lanka (10,399); valid = California (1,195); test = Mexico (1,114). Checks: shared tweet/image IDs and paths, identical image files (SHA-256), identical normalised tweets, **near-duplicate tweets** (token Jaccard ≥ 0.8) and **near-duplicate images** (frozen-ResNet18 feature cosine ≥ 0.95). Report: `results/partC/event_split_report.json`; flagged rows: `results/partC/near_duplicates.json` |
| 3 | debug / part_c_extension | Smoke tests of event-balanced sampling and uniform resampling |
| 4 | final / part_c_extension | Majority + 8 configurations × seeds 0, 1, 2. **Design:** text (TextCNN), image, fusion (baseline), fusion + event-balanced sampling (the change), fusion + uniform resampling (the controlled ablation). **Extras:** event-balanced image, BiLSTM text and fusion. Vocabulary from the training events only; early stopping and selection on California only. No exploratory runs |
| 5 | final / part_c_extension | Median-validation (California) selection recorded, then the one Mexico evaluation |
| 6 | no training | Significance (primary family = hypothesis + ablation), the **pre-registered decision rule** (`decision_rule.md`), Mexico **re-scored without near-duplicates** (`near_duplicate_sensitivity.md`), comparison figures, seen-vs-unseen Mexico gap, event mix per epoch, energy for Part C, and the group report over A + B + C |

## 3. After each part finishes: commit and push the results

```bash
git add logs results checkpoints
git commit -m "Part <A|B|C2> ground-truth runs on UCL RTX 4070 Ti SUPER"
git push origin ucl-gpu-runs
```

Per-run `best.pt` files and `codecarbon.log` are git-ignored (the logs contain absolute paths). The
median-validation checkpoints are copied to `checkpoints/partA/` (6 models), `checkpoints/partB/` (10) and
`checkpoints/partC/` (9), and are committed.

## 4. Where everything is (and which requirement it covers)

| Output | Requirement |
|---|---|
| `logs/run_log.csv` (one row per run) | Guidance §3 compulsory experiment log: ID, part/task, run type, model/seed, examples and fraction, epochs and batch size, hardware, runtime, energy, carbon intensity, emissions, validation/test macro-F1, status, cache/checkpoint reuse, rerun reason |
| `logs/stage_summary.csv`, `logs/model_summary.csv`, `logs/aggregate_summary.json` | Guidance §8 Tables 1 and 2, run counts, wasted-compute ratio |
| `logs/runs/<id>/` | Per run: `summary.json`, `config.json`, `epochs.csv`, `history.csv`, `metrics.json`, predictions with probabilities, `energy_timeseries.csv`, TensorBoard events, `train.log` |
| `results/summary/informative/final/` | Brief Part A: macro-F1, accuracy, informative precision/recall (mean ± std over seeds), confusion matrices (median-validation run), trainable parameters, training time, learning curves, 6 fusion helps/fails examples, comparison with Ofli et al. |
| `results/selection/partA_informative_median_validation_selection.json` | Confusion-matrix runs chosen before any test result was seen (timestamped) |
| `results/environment/partA/` | Energy by stage, energy vs performance, energy by component vs idle, F1/kWh, F1/kgCO₂e, marginal carbon cost, dominance, 10×/100× scaling (§6.6 table), storage scaling, machine consistency, per-run telemetry with NVML cross-check of GPU energy |
| `results/environment/other_hardware/` | Teammates' earlier runs, reported separately as development on other hardware (§1.1: all group computation) |
| `logs/machine/`, `logs/telemetry/`, `logs/pipeline/`, `logs/console/` | Evidence that the machine stayed constant; exact commands, timings and console output |
| `checkpoints/partA/` | Selected checkpoint per model (brief: reproducibility) |
| `results/summary/humanitarian/final/` | Brief Part B: macro-F1, weighted-F1, accuracy, per-class F1 with the number correct per seed (affected_individuals: x/9), confusion matrices, learning curves, error examples and confusion pairs (≥4 errors), common-vs-rare trade-off for fusion (`class_tradeoff.*`) and for every intervention (`class_tradeoff_all.*`), significance (primary/secondary), comparison with Ofli et al. |
| `results/environment/partB/`, `checkpoints/partB/` | As for Part A. Part B reuses Part A's feature cache, so its scaling table notes that extraction is counted once, in Part A |
| `results/summary/event_shift/final/` | Part C2: California and Mexico scores (mean ± std), confusion matrices, learning curves, `significance.md`, `decision_rule.md`, `near_duplicate_sensitivity.md`, `generalisation_gap.*` (Mexico seen in Part A vs unseen in C2), `training_composition.*` (event mix per epoch), `fusion_examples.*`, `comparisons/` |
| `results/partC/`, `results/environment/partC/`, `checkpoints/partC/` | Split and near-duplicate reports; Part C energy (every run in stage `part_c_extension` except the idle baseline, which is `development`); selected checkpoints |
| `results/environment/group_boundary.md` / `.csv` | Guidance §1 and §4.2: the group footprint over every machine (UCL ground truth + superseded runs + teammates' runs on their own hardware), E_group by stage, the wasted-compute ratio and an "avoidable compute" ratio, and every exclusion (`scripts/group_boundary.py`) |
| `logs/superseded/` | Guidance §9.1: runs replaced after a fix (the first Part A execution) are kept, not deleted, and counted in the group boundary |
| `scripts/evaluate_checkpoint.py` | Brief: re-scores any selected checkpoint without retraining (reproducibility) |
| `results/environment/all_parts/` | Group total by part and workflow stage (guidance §4.2), group 10×/100× scaling with feature extraction counted once, and machine consistency **across** parts (only `git_commit` may differ between parts) |

**Measured vs estimated.** GPU energy is measured (NVML counter). CPU energy is measured only if RAPL is readable,
otherwise estimated from load × TDP. RAM energy is always a CodeCarbon heuristic. All three statuses are
recorded per run, and the uncertainty bounds are widened to match. Machine mode measures the whole computer,
so the idle baseline is what separates fixed background draw from model computation.

# Reproducing Parts A, B and C from scratch on a GPU

This guide re-runs the whole `helitha` pipeline (data → image features → Part A → Part B → Part C →
energy figures) on an NVIDIA GPU machine, such as a RunPod pod, a university GPU server or a desktop with an
NVIDIA card. It is written so that **the existing CPU results in the repo are never overwritten.** Your runs get
their own experiment IDs, and every table, figure and selection file goes to folders named after you.

Throughout, replace `ABC` with your own member prefix.

> **Status:** the code picks the GPU automatically (`--device` defaults to `cuda` when available), but the
> full pipeline has so far only been run on CPU. Do the smoke test in step 4 before anything long.
> You need a version of `helitha` that includes the TextCNN device fix in `crisismmd/models.py`
> (`lengths.to(h.device)`); without it, text and fusion runs crash on a GPU.

---

## 0. What is protected, and how

| Existing CPU work | Where it lives | Why your run can't touch it |
|---|---|---|
| Run records (`SHC_*`, `SHC-A-*`, `SHC-F-*`) | `logs/runs/` | your records are new folders named `ABC_…` |
| Combined run log and stage/model summaries | `logs/*.csv`, `logs/aggregate_summary.json` | you aggregate into `logs/ABC/` (`--out`) |
| Median-validation selections | `results/selection/` | you use `--results-dir results_ABC` |
| Results tables and figures | `results/summary/…` | you use `--results-dir results_ABC` |
| Energy figures | `results/environment/part*/` | you use `--out-dir results_ABC/environment/part*` and `--member ABC` |
| Part C split report | `results/partC/` | you use `--report-dir results_ABC/partC` |
| Submitted checkpoints | `checkpoints/` | nothing in this guide writes there |
| Dataset and feature cache | `data/` (not in Git) | your machine has its own copy |

The golden rules:
1. **Work on your own branch**, never on `helitha`.
2. **Always pass `--member ABC`, or `export CRISISMMD_MEMBER=ABC`.** Pass it to `evaluate_final.py`, `summarise.py`
   and `energy_figures.py` as well, otherwise they mix your runs with the existing `SHC` runs.
3. **Always use the `results_ABC` / `logs/ABC` output options shown below.**
4. **Before committing, run the checks in step 10.**

---

## 1. Get a GPU machine and the code

Any Linux machine with an NVIDIA GPU, CUDA 12 drivers and about 20 GB of disk works. A small GPU (8 GB or more) is
plenty: the models are small. On RunPod, a PyTorch template pod with a persistent volume is the simplest option.
(Modal needs the scripts wrapped in a Modal app, which this guide doesn't cover.)

```bash
git clone <repo URL> DeepLearning-Coursework
cd DeepLearning-Coursework
git fetch origin
git checkout -b ABC-gpu-repro origin/helitha     # your own branch, based on helitha's code
```

## 2. Install

```bash
python -m venv .venv && source .venv/bin/activate         # Python 3.10–3.12 (developed on 3.12)
python -m pip install --upgrade pip
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -r scripts/requirements-logging.txt           # REQUIRED: group logger needs codecarbon 3.3.2 + tensorboard
python -c "import torch, codecarbon; print(torch.__version__, codecarbon.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line should print `2.5.1+cu124 3.3.2 True <GPU name>`.

Set these once per terminal:
```bash
export CRISISMMD_MEMBER=ABC
export M=ABC
export GPUNOTE="GPU run: <GPU model>, <provider> <region>"   # e.g. "GPU run: RTX A4000, RunPod EU-RO-1"
```
`GPUNOTE` goes into each run's notes, because the energy report needs the GPU model and the data-centre region.

## 3. Data and image features

```bash
python scripts/prepare_crisismmd.py --workers 12          # ≈1.4 GB download; resumable; ends with a verification report
python scripts/extract_image_features.py --limit 64 --log-run     # quick test, logged as run type "debug"
python scripts/extract_image_features.py --log-run                # all 12,708 images, logged as an artefact-production run
```
**Check:**
- prepare says all images verified, with splits 9,601 / 1,573 / 1,534 (A) and 6,126 / 998 / 955 (B);
- extraction ends with `Saved (12708, 512) features`;
- each `--log-run` prints a record `ABC_F_resnet18_features_…: completed`.

The cache goes to `data/crisismmd/features/` on *your* machine. GPU features differ from the CPU features in about
the 6th decimal place; that's expected.

## 4. Idle baseline and GPU smoke test

```bash
python scripts/idle_baseline.py                           # 60 s; this machine's background power draw
python scripts/train.py --task informative --model fusion --run-type debug --fraction 0.1 --max-epochs 2 --purpose "GPU smoke test (TextCNN); $GPUNOTE"
python scripts/train.py --task informative --model fusion --text-encoder bilstm --run-type debug --fraction 0.1 --max-epochs 2 --purpose "GPU smoke test (BiLSTM); $GPUNOTE"
```
**Check, in each output:**
- the first line says `device=cuda`;
- the run ends with `completed`;
- the `average power` line shows a GPU wattage above 0;
- the `method:` line says `GPU: measured`.

CPU energy will usually be *estimated* on cloud machines, because the RAPL counter isn't exposed there. That's
fine: it is recorded in each record's `missing` field.

If any of these fail, stop and report the error; don't continue to the long runs.

## 5. Part A (binary informativeness)

```bash
python scripts/train.py --task informative --model majority --run-type final --purpose "Part A final; $GPUNOTE"
for seed in 0 1 2; do
  for m in "text --text-encoder textcnn" "text --text-encoder bilstm" "image" "fusion --text-encoder textcnn" "fusion --text-encoder bilstm"; do
    python scripts/train.py --task informative --model $m --seed $seed --run-type final --purpose "Part A final; $GPUNOTE"
  done
done
python scripts/evaluate_final.py --task informative --member $M --results-dir results_$M
python scripts/summarise.py --task informative --run-type final --member $M --results-dir results_$M
```

## 6. Part B (five humanitarian classes)

The imbalance fix (class-weighted loss) was chosen with exploratory runs. To repeat that choice as well, first
run the five `--run-type exploratory` commands from `docs/part_b.md` §1, step 1 (adding `--purpose "…; $GPUNOTE"`).
Then:

```bash
python scripts/train.py --task humanitarian --model majority --run-type final --purpose "Part B final; $GPUNOTE"
for seed in 0 1 2; do
  for m in "text --text-encoder textcnn" "image" "fusion --text-encoder textcnn" "fusion --text-encoder textcnn --imbalance weighted_loss"; do
    python scripts/train.py --task humanitarian --model $m --seed $seed --run-type final --purpose "Part B final; $GPUNOTE"
  done
done
python scripts/evaluate_final.py --task humanitarian --member $M --results-dir results_$M
python scripts/summarise.py --task humanitarian --run-type final --member $M --results-dir results_$M
```

## 7. Part C2 (new disaster)

```bash
python scripts/build_event_split.py --report-dir results_$M/partC        # expect: train 10,399 / valid 1,195 / test 1,114, all "ok"
python scripts/train.py --task event_shift --model majority --run-type final --purpose "C2 majority baseline; $GPUNOTE"
for seed in 0 1 2; do
  python scripts/train.py --task event_shift --model text   --seed $seed --run-type final --purpose "C2 baseline; $GPUNOTE"
  python scripts/train.py --task event_shift --model image  --seed $seed --run-type final --purpose "C2 baseline; $GPUNOTE"
  python scripts/train.py --task event_shift --model fusion --seed $seed --run-type final --purpose "C2 baseline; $GPUNOTE"
  python scripts/train.py --task event_shift --model fusion --sampling event_balanced   --seed $seed --run-type final --purpose "C2 change; $GPUNOTE"
  python scripts/train.py --task event_shift --model fusion --sampling uniform_resample --seed $seed --run-type final --purpose "C2 ablation; $GPUNOTE"
done
python scripts/evaluate_final.py --task event_shift --member $M --results-dir results_$M
python scripts/summarise.py --task event_shift --run-type final --member $M --results-dir results_$M
```
The Part C "seen vs unseen" figure compares against **your own** Part A runs (because of `--member`), so do step 5 first.

## 8. Run log and energy figures

```bash
python -m scripts.aggregate_runs --out logs/$M
for P in A B C; do
  python scripts/energy_figures.py --part $P --member $M --run-log logs/$M/run_log.csv --out-dir results_$M/environment/part$P
done
```
- `logs/ABC/run_log.csv` lists **every** record in `logs/runs/`, the existing `SHC` ones included, so the group
  log stays complete.
- The energy figures and `environmental_indicators.csv` use **only your** runs (`--member`), with your own idle
  baseline. They are matched by CPU model.

## 9. Compare with the CPU results

Expect differences of about the size of the seed standard deviation: GPU arithmetic, a different feature
cache and different library versions all play a part. The majority baselines should match exactly.

Mean test macro-F1 over seeds 0/1/2 from the CPU runs:

| Part A (informative) | CPU | Part B (humanitarian) | CPU | Part C (Mexico) | CPU |
|---|---:|---|---:|---|---:|
| Majority | 0.402 | Majority | 0.138 | Majority | 0.419 |
| Text TextCNN | 0.797 ± 0.007 | Text | 0.521 | Text | 0.651 ± 0.011 |
| Text BiLSTM | 0.801 ± 0.009 | Image | 0.596 | Image | 0.769 ± 0.002 |
| Image | 0.794 ± 0.008 | Fusion | 0.646 | Fusion | 0.764 ± 0.013 |
| Fusion TextCNN | 0.857 ± 0.007 | Fusion + weighted loss | 0.711 ± 0.033 | + event-balanced | 0.756 ± 0.011 |
| Fusion BiLSTM | 0.857 ± 0.004 | | | + uniform resampling | 0.749 ± 0.010 |

Your results are in `results_ABC/summary/<task>/final/summary.md`.

**Energy is not directly comparable** between the two machines, because a GPU and a laptop CPU draw very different
power. Compare *within* each machine (which model costs more), and state the hardware in the report.

## 10. Before you commit: checks

```bash
# 1. No existing file was modified (should print nothing)
git status --short | grep -v '^??'

# 2. Nothing new in the protected output folders (should print nothing)
git status --short | grep -E 'results/(summary|environment|selection|partC)/|^.. logs/[^/]+\.(csv|json)$|checkpoints/'

# 3. No location data: codecarbon latitude/longitude must be empty (should print "OK")
python - <<'EOF'
import csv, glob, re, sys
bad = [f for f in glob.glob("logs/runs/*/energy.csv") for row in csv.DictReader(open(f))
       if any((row.get(k) or "").strip() for k in ("latitude", "longitude"))]
bad += [f for f in glob.glob("logs/runs/**/*.json", recursive=True)
        if re.search(r'(latitude|longitude)"?\s*:\s*"?-?[0-9]', open(f).read())]
print("OK" if not bad else f"LOCATION DATA FOUND in {bad}"); sys.exit(1 if bad else 0)
EOF
```
- **If check 1 or 2 prints anything:** restore that file with `git restore <file>` (or delete the new file) before
  committing.
- **If check 3 finds location data:** do not commit. All scripts use codecarbon's *offline* tracker, which never looks up a
  location, so this should not happen.

Then commit to your branch only:
```bash
git add logs/runs/${M}_* logs/$M results_$M
git commit -m "GPU reproduction of Parts A-C (member $M)"
git push origin ABC-gpu-repro
```
`best.pt` checkpoints and `codecarbon.log` files are git-ignored automatically.

## 11. Rough cost

All the training is small (feature extraction is the only heavy step), so the full sequence fits in about an hour
of GPU-machine time including the download. A GPU is **not** expected to be much faster than the CPU for the
training runs, because the models are tiny and batches of 64 can't keep a GPU busy. Feature extraction is where
it helps. Stop or delete the pod when you are done: an idle GPU still draws power.

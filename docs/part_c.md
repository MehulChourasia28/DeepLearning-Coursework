# Part C2: generalising to a new disaster

Binary informativeness (Part A labels), but split **by disaster event** instead of at random:

| Split | Events | Rows |
|---|---|---:|
| train | Hurricane Harvey 3,157 · Hurricane Maria 3,101 · Hurricane Irma 2,782 · Sri Lanka floods 859 · Iraq-Iran earthquake 500 | 10,399 |
| valid | California wildfires | 1,195 |
| test  | Mexico earthquake | 1,114 |

The Mexico earthquake is never used for any decision. It is evaluated once, at the end, after the
median-validation runs have been recorded.

## 1. Hypothesis and design (fixed before any Part C training)

**Observation.** The source data is 87% hurricanes. The only earthquake, Iraq-Iran, is 4.8% of training rows, but
the test event is an earthquake. Events also differ in label balance: Sri Lanka posts are 27% informative, the
others 58–80%.

**Hypothesis.** With plain shuffling, the model mostly learns what *hurricane* posts look like. Sampling so
that every source event is drawn equally often (20% each) gives the earthquake and flood examples more
influence. This should raise macro-F1 on the unseen Mexico earthquake.

| Role | Configuration (all 3 seeds: 0, 1, 2) | Model key |
|---|---|---|
| floor | majority class (one run) | `majority` |
| baselines | text only (TextCNN), image only, fusion (TextCNN + image), plain shuffle | `text_textcnn`, `image`, `fusion_textcnn` |
| **change** | fusion + **event-balanced sampling** | `fusion_textcnn_event_balanced` |
| **controlled ablation** | fusion + **uniform resampling** | `fusion_textcnn_uniform_resample` |

**Why this ablation.** Event-balanced sampling differs from plain shuffling in two ways:

1. It draws *with replacement*, so each epoch repeats some rows and skips others.
2. It changes *how often each event* appears.

Uniform resampling uses exactly the same sampler with equal weights per row. It keeps (1) and removes (2):

- plain vs uniform resampling isolates the effect of resampling itself;
- uniform vs event-balanced isolates the effect of event balancing, which is what the hypothesis is about.

**Everything else is fixed** and identical to Part A:

- same architecture, Adam (lr 1e-3), batch 64, at most 20 epochs;
- early stopping on California macro-F1, patience 3;
- one training-set-sized pass per epoch, so every configuration has the same number of steps per epoch;
- vocabulary built from the source events only, because the training split *is* the source events.

**Decision rule, set in advance.** Event balancing "helps" only if its mean Mexico macro-F1 is higher than
*both* plain fusion and uniform resampling by more than the seed standard deviation. Otherwise the result is
reported as no effect, or as a negative result.

**No exploratory runs.** The design above is fixed, and nothing is tuned on California. Only smoke tests (debug
runs) come before the finals, which saves compute and avoids any appearance of choosing settings by
looking at results.

**Known confound, reported alongside the results.** Event balancing also shifts the class balance slightly:
the expected informative rate per epoch falls from 64.5% to 61.7%, because Sri Lanka is upweighted. This is
quantified in `training_composition.csv`.

## 2. Data checks (scripts/build_event_split.py)

- The split sizes match the brief exactly (10,399 / 1,195 / 1,114).
- No tweet ID, image ID, image path or normalised tweet text appears in more than one split.
- Identical image *files* (SHA-256): one file is shared between train and valid (2 California rows) and one
  between train and test (2 Mexico rows).
  - Both are generic, re-posted images: a CNN video thumbnail and a USGS earthquake-bot map. They appear across
    many events, and every row using them is labelled `not_informative`.
  - The official random splits have 260 rows with a duplicated image file, so this is a property of the dataset.
  - The rows are kept, so the counts match the brief. This is noted as negligible: 4 of 2,309 evaluation rows.
    `--drop-overlap` would remove them.
- The full report goes to `data/crisismmd/prepared/event_shift/split_report.json`, with a copy in
  `results/partC/event_split_report.json`.

## 3. Commands (CPU, about 6–8 minutes for the finals)

```bash
export CRISISMMD_MEMBER=SHC
# Linux/Intel: let CodeCarbon read the CPU energy counter (RAPL), otherwise CPU energy is only estimated.
# Root-only by default; the permission resets at reboot.
sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj

# 1. Build the event split (reads prepared/informative, writes prepared/event_shift)
python scripts/build_event_split.py

# 2. Smoke tests: 10% of the training rows, 2 epochs, both new sampling options
python scripts/train.py --task event_shift --model fusion --sampling event_balanced \
    --run-type debug --fraction 0.1 --max-epochs 2 --purpose "C2 smoke test: event-balanced sampler"
python scripts/train.py --task event_shift --model fusion --sampling uniform_resample \
    --run-type debug --fraction 0.1 --max-epochs 2 --purpose "C2 smoke test: uniform resampling"

# 3. Final runs: majority + 5 configurations x 3 seeds (the test split is never loaded here)
python scripts/train.py --task event_shift --model majority --run-type final --purpose "C2 majority baseline"
for seed in 0 1 2; do
  python scripts/train.py --task event_shift --model text   --seed $seed --run-type final --purpose "C2 baseline"
  python scripts/train.py --task event_shift --model image  --seed $seed --run-type final --purpose "C2 baseline"
  python scripts/train.py --task event_shift --model fusion --seed $seed --run-type final --purpose "C2 baseline"
  python scripts/train.py --task event_shift --model fusion --sampling event_balanced   --seed $seed \
      --run-type final --purpose "C2 change: event-balanced sampling"
  python scripts/train.py --task event_shift --model fusion --sampling uniform_resample --seed $seed \
      --run-type final --purpose "C2 ablation: uniform resampling"
done

# 4. Record the median-validation (California) selection, THEN evaluate on Mexico
python scripts/evaluate_final.py --task event_shift

# 5. Logs, tables, figures
python -m scripts.aggregate_runs
python scripts/summarise.py --task event_shift --run-type final
python scripts/energy_figures.py --part C
```

Every Part C record (debug, final and test evaluation) is in workflow stage `part_c_extension`. IDs look like
`SHC_C_fusion_textcnn_event_balanced_seed0_final_<timestamp>_<hex>`.

## 4. Outputs

`results/summary/event_shift/final/`:

| File | Contents |
|---|---|
| `summary.md` / `summary.csv` / `runs.csv` | California (valid) and Mexico (test) macro-F1, accuracy, informative P/R, mean ± std |
| `confusion_<config>.png` | Mexico confusion matrix of the median-validation run |
| `learning_curves_<config>.png` | per seed |
| `model_comparison.png` | Mexico macro-F1 per seed and configuration |
| `training_composition.csv` / `.png` | event share per epoch: plain/uniform vs event-balanced; expected informative rate |
| `generalisation_gap.csv` / `.png` | the same 127 Mexico rows of the official test split, scored by Part A models (Mexico *seen* in training) and by C2 models (Mexico *unseen*), plus C2 on all 1,114 Mexico rows |
| `fusion_examples.csv` / `.png` | where fusion helps or fails on Mexico |

Energy outputs go to `results/environment/partC/`: energy by phase, energy per model, F1 against energy,
components, and indicators.

**Generalisation gap, how to read it.** The Part A models were trained on official random splits, which include
Mexico tweets. The C2 models never saw Mexico. On the *same* 127 rows, the difference is the cost of meeting a
disaster for the first time. C2 actually trains on *more* rows than Part A (10,399 vs 9,601), so the gap is
not explained by less data. 127 rows is a small sample, so read the gap together with the seed spread.

## 5. Development results (Helitha's CPU laptop, before the UCL runs)

> **These are development numbers, not the reported results.** The final Part C2 results come from the UCL
> RTX 4070 Ti SUPER runs (member prefix `UCLGPU`, same design and code): see the README headline table and
> `results/summary/event_shift/final/` (`summary.md`, `significance.md`, `decision_rule.md`,
> `near_duplicate_sensitivity.md`). Their energy is in `results/environment/partC/`, and these laptop runs
> count towards the group footprint in `results/environment/group_boundary.md`. The verdict is the same on
> the UCL machine (hypothesis not supported), but stronger: there, event-balanced sampling is *significantly
> below* plain fusion on Mexico (−1.7 points, paired bootstrap, Holm p = 0.028), and image-only and fusion
> are level (0.771 vs 0.772).

The median-validation selection for these runs was recorded at 2026-11-29 17:26:39 UTC, before any Mexico
evaluation, on Helitha's branch (`origin/helitha`).

| Model | California (val) macro-F1 | Mexico (test) macro-F1 | Mexico accuracy | Energy per run (Wh) |
|---|---:|---:|---:|---:|
| Majority | 0.436 | 0.419 | 0.721 | 0.008 |
| Text (TextCNN) | 0.625 ± 0.008 | 0.651 ± 0.011 | 0.702 ± 0.031 | 0.54 |
| **Image** | **0.752 ± 0.005** | **0.769 ± 0.002** | **0.820 ± 0.009** | **0.06** |
| Fusion (TextCNN) | 0.743 ± 0.010 | 0.764 ± 0.013 | 0.815 ± 0.006 | 0.42 |
| Fusion + event-balanced sampling | 0.746 ± 0.024 | 0.756 ± 0.011 | 0.815 ± 0.012 | 0.36 |
| Fusion + uniform resampling (ablation) | 0.743 ± 0.009 | 0.749 ± 0.010 | 0.808 ± 0.006 | 0.30 |

Values are the mean ± sample std over seeds 0/1/2. Per-class scores and confusion matrices are in `results/summary/event_shift/final/`.

**Hypothesis: not supported (negative result).** Event-balanced sampling scores 0.008 *below* plain fusion and
0.008 above uniform resampling. Both differences are smaller than the seed standard deviation (about 0.011),
so the decision rule set in advance is not met. The ablation explains why:

- Resampling with replacement on its own (uniform vs plain) costs about 0.015 macro-F1.
- Event balancing wins back roughly half of that, but no more.
- A likely reason: the only earthquake source (Iraq-Iran) has just 500 rows. Balancing shows them about 4 times
  per epoch, which repeats the same few examples rather than adding new information.
- Balancing also lowers recall on `not_informative` (F1 0.637 vs 0.654). This fits the confound noted above,
  a lower informative rate per epoch, plus earlier overfitting.

**Modalities under event shift.** On a random split (Part A) fusion beat image-only by about 0.06. On an
unseen disaster, image-only is the best model and fusion is level with it:

| Validation macro-F1 | Random split (Part A) | Unseen event (California) | Change |
|---|---:|---:|---:|
| Text | 0.784 | 0.625 | −0.16 |
| Image | 0.787 | 0.752 | −0.04 |
| Fusion | 0.845 | 0.743 | −0.10 |

Text depends on event-specific words: place names, storm names, "flood" vs "fire". Frozen ImageNet features
describe what is *in* the picture (rubble, people, water), which transfers across disasters. Image-only is also
the cheapest model: about 7× less energy per run than fusion.

**Seen vs unseen Mexico** (`generalisation_gap.*`), on the 127 Mexico rows of the official test split:

| Model | Part A model, Mexico seen | C2 model, Mexico unseen |
|---|---:|---:|
| Text | 0.710 | 0.708 |
| Image | 0.831 | 0.811 |
| Fusion | 0.825 | 0.829 |

On these rows, having Mexico in the training data made **no measurable difference**. However, 127 rows is far
too few to detect small gaps: one run's 95% bootstrap interval is 0.78–0.92 (±0.07). The 127 rows also
happen to be easier than the rest of Mexico: the selected C2 fusion run (seed 2) scores 0.852 on them vs 0.736 and 0.755 on the
Mexico rows that were in the official train (839) and validation (148) splits. So the honest reading is that any benefit of seeing Mexico is below what this subset can measure, not
that there is none.

**Energy (laptop development runs).** These Part C runs used 5.12 Wh in total (range 3.87–6.95), about
0.62 gCO₂e at 122 g/kWh:

- final training 4.99 Wh (16 runs);
- debug 0.09 Wh (3 runs, two with estimated CPU energy before RAPL was made readable);
- Mexico evaluation 0.04 Wh.

They are listed per run in `results/environment/other_hardware/teammate_runs.csv`. The figures in
`results/environment/partC/` are for the UCL runs.

## Credits

- Dataset and event list: CrisisMMD v2.0 (Alam et al., 2018).
- Literature baselines: Ofli et al. (2020) report random splits only; there is no published number for this split.
- `torch.utils.data.WeightedRandomSampler` (PyTorch) for both resampling options.

# Significance tests: event_shift (member UCLGPU, test set)

Paired bootstrap over the 1,114 test examples (10,000 resamples, RNG seed 0); the statistic is the macro-F1 difference averaged over seeds. McNemar's exact test per seed on paired correctness. p-values Holm-corrected across the comparisons below (within each family: primary = the brief's comparisons, secondary = extra analyses).

**Primary comparisons**

| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |
|---|---|---|---|---|---|
| Fusion + event-balanced sampling vs Fusion (TextCNN) | -1.7 | [-3.1, -0.4] | 0.0276 | 0.00906, 0.456, 0.719 | significant at 5% |
| Fusion + event-balanced sampling vs Fusion + uniform resampling | +0.3 | [-1.0, +1.7] | 0.624 | 0.139, 0.762, 0.822 | not significant at 5% |
| Fusion + uniform resampling vs Fusion (TextCNN) | -2.1 | [-3.3, -0.8] | 0.0048 | 7.39e-07, 0.169, 0.927 | significant at 5% |

**Secondary comparisons**

| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |
|---|---|---|---|---|---|
| Fusion (TextCNN) vs Text (TextCNN) | +11.6 | [+9.3, +13.8] | < 1e-04 | 4.52e-22, 2.46e-14, 7.68e-16 | significant at 5% |
| Fusion (TextCNN) vs Image | +0.1 | [-2.3, +2.5] | 0.949 | 0.873, 0.758, 0.533 | not significant at 5% |
| Image vs Text (TextCNN) | +11.5 | [+8.1, +14.9] | < 1e-04 | 1.09e-14, 1.97e-07, 1.03e-10 | significant at 5% |
| Image + event-balanced sampling vs Image | +1.4 | [+0.3, +2.5] | 0.0264 | 0.00109, 0.716, 0.892 | significant at 5% |
| Fusion (BiLSTM) vs Fusion (TextCNN) | -1.9 | [-3.3, -0.5] | 0.0264 | 0.000156, 0.00464, 0.467 | significant at 5% |
| Text (BiLSTM) vs Text (TextCNN) | -2.3 | [-3.9, -0.7] | 0.0168 | 0.274, 1, 0.0897 | significant at 5% |

A non-significant difference means the test set cannot distinguish the two models, not that they are equal. The bootstrap captures test-set sampling variation; seed variation is shown by the per-seed McNemar results and the mean ± std tables.

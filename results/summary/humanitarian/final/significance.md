# Significance tests: humanitarian (member UCLGPU, test set)

Paired bootstrap over the 955 test examples (10,000 resamples, RNG seed 0); the statistic is the macro-F1 difference averaged over seeds. McNemar's exact test per seed on paired correctness. p-values Holm-corrected across the comparisons below (within each family: primary = the brief's comparisons, secondary = extra analyses).

**Primary comparisons**

| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |
|---|---|---|---|---|---|
| Fusion (TextCNN) + weighted loss vs Fusion (TextCNN) | +3.7 | [-0.4, +7.7] | 0.0838 | 0.926, 0.022, 0.00192 | not significant at 5% |
| Fusion (TextCNN) vs Text (TextCNN) | +16.2 | [+12.1, +20.5] | < 1e-04 | 3.75e-16, 2.1e-15, 6.3e-15 | significant at 5% |
| Fusion (TextCNN) vs Image | +8.5 | [+4.4, +12.7] | < 1e-04 | 0.00049, 8.41e-05, 2.2e-05 | significant at 5% |
| Text (TextCNN) vs Image | -7.7 | [-11.1, -4.3] | < 1e-04 | 5.14e-05, 0.0236, 0.0116 | significant at 5% |

**Secondary comparisons**

| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |
|---|---|---|---|---|---|
| Text (TextCNN) + weighted loss vs Text (TextCNN) | +3.3 | [+0.4, +6.3] | 0.114 | 0.184, 8.72e-05, 0.366 | not significant at 5% |
| Image + weighted loss vs Image | +1.3 | [-2.8, +5.2] | 1 | 6.17e-14, 1.25e-08, 8.37e-07 | not significant at 5% |
| Fusion (TextCNN) + weighted sampler vs Fusion (TextCNN) | +2.4 | [-1.6, +6.1] | 1 | 0.0857, 0.0527, 0.653 | not significant at 5% |
| Fusion (TextCNN) + weighted sampler vs Fusion (TextCNN) + weighted loss | -1.3 | [-5.3, +2.5] | 1 | 0.0871, 0.919, 0.0129 | not significant at 5% |
| Fusion (BiLSTM) vs Fusion (TextCNN) | -1.1 | [-7.3, +4.6] | 1 | 0.315, 0.00294, 0.232 | not significant at 5% |
| Text (BiLSTM) vs Text (TextCNN) | +0.9 | [-1.3, +3.1] | 1 | 0.652, 0.342, 0.585 | not significant at 5% |

A non-significant difference means the test set cannot distinguish the two models, not that they are equal. The bootstrap captures test-set sampling variation; seed variation is shown by the per-seed McNemar results and the mean ± std tables.

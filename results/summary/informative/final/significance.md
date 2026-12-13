# Significance tests: informative (member UCLGPU, test set)

Paired bootstrap over the 1,534 test examples (10,000 resamples, RNG seed 0); the statistic is the macro-F1 difference averaged over seeds. McNemar's exact test per seed on paired correctness. p-values Holm-corrected across the comparisons below.

| Comparison | Δ macro-F1 (points) | 95% CI | p (Holm) | McNemar p per seed | Verdict |
|---|---|---|---|---|---|
| Fusion (TextCNN) vs Text (TextCNN) | +6.1 | [+4.6, +7.6] | < 1e-04 | 1.91e-10, 1.93e-08, 1.04e-06 | significant at 5% |
| Fusion (TextCNN) vs Image | +6.8 | [+4.9, +8.8] | < 1e-04 | 4.79e-12, 1.53e-06, 8.34e-05 | significant at 5% |
| Fusion (BiLSTM) vs Text (BiLSTM) | +5.9 | [+4.4, +7.3] | < 1e-04 | 2.25e-09, 1.41e-06, 3.77e-05 | significant at 5% |
| Fusion (BiLSTM) vs Image | +6.4 | [+4.3, +8.4] | < 1e-04 | 8.3e-11, 4.99e-05, 0.00279 | significant at 5% |
| Fusion (BiLSTM) vs Fusion (TextCNN) | -0.5 | [-1.4, +0.5] | 1 | 0.572, 0.452, 0.474 | not significant at 5% |
| Text (BiLSTM) vs Text (TextCNN) | -0.2 | [-1.4, +0.9] | 1 | 0.933, 0.939, 1 | not significant at 5% |
| Text (TextCNN) vs Image | +0.7 | [-1.9, +3.4] | 1 | 0.506, 0.838, 0.754 | not significant at 5% |

A non-significant difference means the test set cannot distinguish the two models, not that they are equal. The bootstrap captures test-set sampling variation; seed variation is shown by the per-seed McNemar results and the mean ± std tables.

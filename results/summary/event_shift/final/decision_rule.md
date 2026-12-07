# Part C2: pre-registered decision rule

Rule (fixed before any C2 training): event-balanced must beat BOTH plain fusion and uniform resampling by more than the seed std (threshold = the larger seed std of the two configurations compared).
Metric: Mexico (test) macro-F1, mean over seeds 0, 1, 2.

| Configuration | Mexico macro-F1 (mean ± std) | Per seed |
|---|---|---|
| Fusion (TextCNN) | 0.772 ± 0.006 | 0.779, 0.766, 0.770 |
| Fusion + event-balanced sampling | 0.755 ± 0.008 | 0.752, 0.748, 0.763 |
| Fusion + uniform resampling | 0.751 ± 0.016 | 0.733, 0.755, 0.765 |

| Event-balanced vs | Margin | Threshold (seed std) | Clears it? |
|---|---|---|---|
| Fusion (TextCNN) | -0.017 | 0.008 | yes, below |
| Fusion + uniform resampling | +0.003 | 0.016 | no |

**Verdict: no effect (hypothesis not supported).**

The paired bootstrap tests in significance.md test the same comparisons on test-set sampling variation; this rule uses seed variation. Report both.

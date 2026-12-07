# Part C2: Mexico scores without near-duplicate posts

38 of 1114 Mexico rows have an exact or near copy in the training or validation events (tweet token Jaccard >= 0.8, image feature cosine >= 0.95, identical image file or identical normalised text; image check: done). Scores below leave them out; no retraining.

| Model | All Mexico rows | Without near-duplicates | Change |
|---|---|---|---|
| Majority | 0.419 ± 0.000 | 0.424 ± 0.000 | +0.005 |
| Text (TextCNN) | 0.656 ± 0.016 | 0.648 ± 0.017 | -0.008 |
| Text (BiLSTM) | 0.633 ± 0.028 | 0.630 ± 0.024 | -0.004 |
| Image | 0.771 ± 0.003 | 0.764 ± 0.002 | -0.007 |
| Image + event-balanced sampling | 0.785 ± 0.007 | 0.780 ± 0.007 | -0.005 |
| Fusion (TextCNN) | 0.772 ± 0.006 | 0.767 ± 0.008 | -0.005 |
| Fusion + event-balanced sampling | 0.755 ± 0.008 | 0.753 ± 0.011 | -0.002 |
| Fusion + uniform resampling | 0.751 ± 0.016 | 0.753 ± 0.016 | +0.002 |
| Fusion (BiLSTM) | 0.753 ± 0.011 | 0.753 ± 0.012 | +0.001 |

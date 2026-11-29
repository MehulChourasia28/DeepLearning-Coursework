| Model | Seeds | Val macro-F1 | Test macro-F1 | Test accuracy | Test weighted-F1 | Test informative P | Test informative R | Params | Epochs (best) | Train time (s) | Energy/run (kWh) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Majority baseline | 1 | 0.436 ± 0.000 | 0.419 ± 0.000 | 0.721 ± 0.000 | 0.604 ± 0.000 | 0.721 ± 0.000 | 1.000 ± 0.000 | 0 | — | 2.3 ± 0.0 | 8.45e-06 |
| Text (TextCNN) | 3 | 0.625 ± 0.008 | 0.651 ± 0.011 | 0.702 ± 0.031 | 0.709 ± 0.020 | 0.826 ± 0.023 | 0.745 ± 0.086 | 1,138,862 | 10.0 (7.0) | 41.5 ± 9.2 | 5.37e-04 |
| Image | 3 | 0.752 ± 0.005 | 0.769 ± 0.002 | 0.820 ± 0.009 | 0.817 ± 0.005 | 0.861 ± 0.012 | 0.897 ± 0.033 | 131,842 | 5.3 (2.3) | 5.5 ± 1.7 | 6.11e-05 |
| Fusion (TextCNN) | 3 | 0.743 ± 0.010 | 0.764 ± 0.013 | 0.815 ± 0.006 | 0.813 ± 0.008 | 0.860 ± 0.013 | 0.889 ± 0.010 | 1,269,934 | 7.7 (4.7) | 33.9 ± 13.4 | 4.17e-04 |
| Fusion (TextCNN) + event-balanced sampling | 3 | 0.746 ± 0.024 | 0.756 ± 0.011 | 0.815 ± 0.012 | 0.809 ± 0.010 | 0.848 ± 0.007 | 0.905 ± 0.022 | 1,269,934 | 6.3 (3.3) | 29.0 ± 14.1 | 3.58e-04 |
| Fusion (TextCNN) + uniform resampling | 3 | 0.743 ± 0.009 | 0.749 ± 0.010 | 0.808 ± 0.006 | 0.802 ± 0.007 | 0.846 ± 0.012 | 0.897 ± 0.021 | 1,269,934 | 5.3 (2.3) | 24.7 ± 2.7 | 3.02e-04 |

Per-class test F1 (mean ± std) and number correct per seed:

| Model | not_informative | informative |
|---|---|---|
| Majority baseline | 0.000 ± 0.000 (0/311) | 0.838 ± 0.000 (803/803) |
| Text (TextCNN) | 0.522 ± 0.030 (207/311 142/311 201/311) | 0.781 ± 0.036 (541/803 675/803 579/803) |
| Image | 0.659 ± 0.009 (201/311 206/311 175/311) | 0.878 ± 0.009 (706/803 703/803 751/803) |
| Fusion (TextCNN) | 0.654 ± 0.023 (209/311 193/311 182/311) | 0.874 ± 0.003 (707/803 712/803 722/803) |
| Fusion (TextCNN) + event-balanced sampling | 0.637 ± 0.015 (182/311 171/311 189/311) | 0.876 ± 0.009 (711/803 746/803 724/803) |
| Fusion (TextCNN) + uniform resampling | 0.627 ± 0.021 (187/311 163/311 190/311) | 0.871 ± 0.006 (720/803 737/803 703/803) |

Mean ± sample standard deviation (ddof=1) over seeds. Confusion matrices use the run with the median validation macro-F1 (`selected_run` in summary.csv).

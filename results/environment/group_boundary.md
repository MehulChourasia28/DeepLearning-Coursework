# Group environmental boundary

Every computation from the first model-development run (guidance 1 and 4.2), on every machine. Model comparisons use only the UCL ground-truth runs; this table is the footprint total.

| Source | Hardware | Runs | Failed | Energy (Wh) [range] | Emissions (gCO₂e) [range] | Share |
|---|---|---:|---:|---|---|---:|
| UCL RTX 4070 Ti SUPER: ground-truth runs (Parts A, B, C2) | UCL RTX 4070 Ti SUPER | 152 | 0 | 11.61 [7.62–17.53] | 1.42 [0.72–4.17] | 22% |
| UCL RTX 4070 Ti SUPER: superseded (partA first execution) | UCL RTX 4070 Ti SUPER | 37 | 0 | 3.38 [2.17–5.15] | 0.41 [0.20–1.22] | 6% |
| Aayan: development on own hardware | 13th Gen Intel(R) Core(TM) i5-13500H | 42 | 2 | 14.55 [7.28–36.38] | 1.78 [0.68–8.64] | 27% |
| Mehul: development on own hardware | NVIDIA GeForce RTX 5060 Ti | 34 | 0 | 4.69 [3.76–6.27] | 0.57 [0.35–1.49] | 9% |
| helitha: development on own hardware | 13th Gen Intel(R) Core(TM) i5-13500H | 115 | 0 | 19.37 [14.09–28.74] | 2.36 [1.32–6.83] | 36% |
| **GROUP TOTAL** | all | 380 | 2 | **53.60** [34.91–94.07] | 6.54 [3.28–22.35] | 100% |

E_group by workflow stage, all sources (guidance 4.2):

| Stage | Runs | Energy (Wh) | Emissions (gCO₂e) | Share |
|---|---:|---:|---:|---:|
| development | 46 | 12.50 | 1.53 | 23% |
| final_training | 118 | 24.82 | 3.03 | 46% |
| evaluation | 118 | 0.31 | 0.04 | 1% |
| part_c_extension | 87 | 7.36 | 0.90 | 14% |
| artefact_production | 11 | 8.61 | 1.05 | 16% |

Wasted compute (guidance 4.3, a reflective indicator):

- (E_failed + E_unreported exploratory) / E_total training = 0.09 Wh / 36.10 Wh = **0.3%** (2 failed runs; every exploratory run is reported, so that term is 0).
- Including the 37 superseded runs as avoidable: (0.09 + 3.38) Wh / 36.10 Wh = **9.6%**. They were repeated after logging fixes; testing the logging code on a data subset before the full run would have avoided them.

Teammates' runs used their own hardware, trackers and carbon-intensity settings (per run in `results/environment/other_hardware/teammate_runs.csv`), so their figures are added to the boundary total but never compared with the UCL runs.

Exclusions (declared):

- From the measurement method: Monitor, network equipment, room lighting and cooling, embodied/manufacturing carbon, dataset download (scripts/prepare_crisismmd.py) and the SSH client laptop. The 1 Hz telemetry sampler (scripts/gpu_telemetry.py) runs during every measured run and is included in machine-mode totals. Wall-socket losses are not metered; they are covered only by the uncertainty upper bound. The CPU's integrated AMD Radeon graphics are unused and not measured separately; their power is part of the CPU package estimate. The machine's display server (Xorg, about 11 MiB of GPU memory) stays resident on the GPU; its draw is part of the idle baseline.
- Dataset download and preparation (`scripts/prepare_crisismmd.py`), as allowed by guidance 1.
- Unit tests and pipeline dry runs on the UCL machine (seconds of CPU time; not tracked).
- Pipeline tests run by the AI coding assistant on its own cloud CPU sandbox while the code was written (not group hardware; not measured).
- Report writing and video production (guidance 1.2).

# Superseded runs (kept for the environmental boundary)

The environmental guidance counts **all** computation from the first model-development run, including runs
repeated after an error, and penalises hiding runs to make the footprint smaller. Runs that were later
replaced are therefore kept here, outside `logs/runs/`, so no pipeline script reads them as results.

| Folder | What | Why it was replaced | Source |
|---|---|---|---|
| `partA_first_execution/` | First Part A ground-truth execution on the UCL RTX 4070 Ti SUPER: 37 runs (4 development, 16 final training, 16 test evaluations, 1 feature extraction), 6 Dec 2026 14:00 UTC | Re-run after two logging fixes: the feature-extraction training-loop timer covered one batch instead of the whole loop, and the environment check falsely reported a package mismatch (setuptools' vendored copy). Every test score of the re-run matched this execution exactly | Commit `4ab26a9` on branch `ucl-gpu-runs` |

Each run folder keeps only `summary.json` (the full record, including energy and emissions), `config.json`,
`energy.csv` and `train.log`. The execution's console, pipeline, machine and telemetry logs are alongside.
Predictions and figures of these runs are in git history at the commit above.

`scripts/group_boundary.py` adds these runs to the group total in `results/environment/group_boundary.md`.

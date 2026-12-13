"""Tests for scripts/group_boundary.py: every source is in the total, superseded runs count as avoidable but
not as failed, and teammates' failed runs enter the guidance's wasted-compute ratio."""
import unittest

import pandas as pd

from scripts import group_boundary as gb


def runs(n, energy, run_type="final", activity="training", status="completed", stage="final_training", part="A"):
    """n identical run records with the given energy."""
    return pd.DataFrame([dict(experiment_id=f"x{i}", coursework_part=part, workflow_stage=stage, run_type=run_type,
                              activity=activity, run_status=status, runtime_seconds=1.0, energy_kwh=energy,
                              energy_kwh_low=energy / 2, energy_kwh_high=energy * 2, emissions_kgco2e=energy / 10,
                              emissions_kgco2e_low=energy / 20, emissions_kgco2e_high=energy / 5)
                         for i in range(n)])


class GroupBoundaryTests(unittest.TestCase):
    """Group energy totals and the wasted-compute ratios."""

    def sources(self):
        """UCL, superseded and teammate sources with known energy."""
        ucl = pd.concat([runs(4, 0.001), runs(2, 0.0005, activity="evaluation", stage="evaluation")])
        old = runs(2, 0.001).assign(superseded=True)
        mate = pd.concat([runs(3, 0.002), runs(1, 0.004, run_type="failed", status="failed")])
        return [("UCL", "gpu", ucl), ("UCL superseded", "gpu", old), ("Mate", "laptop", mate)]

    def test_total_and_order(self):
        """Every source is in the total, which comes last."""
        out = gb.table(self.sources())
        self.assertEqual(out.iloc[-1].source, "GROUP TOTAL")
        self.assertAlmostEqual(out.iloc[-1].energy_kwh, 4 * 0.001 + 2 * 0.0005 + 2 * 0.001 + 3 * 0.002 + 0.004)
        self.assertEqual(out.iloc[-1].runs, 12)
        self.assertEqual(list(dict.fromkeys(out.source)), ["UCL", "UCL superseded", "Mate", "GROUP TOTAL"])
        self.assertAlmostEqual(out[out.workflow_stage == "SUBTOTAL"].energy_share.sum(), 1.0)

    def test_ratios(self):
        """Failed runs count as wasted, superseded only as avoidable."""
        r = gb.ratios(self.sources())
        training = 4 * 0.001 + 2 * 0.001 + 3 * 0.002 + 0.004       # evaluation runs are not training
        self.assertAlmostEqual(r["training_energy_kwh"], training)
        self.assertAlmostEqual(r["wasted_compute_ratio"], 0.004 / training)
        self.assertAlmostEqual(r["avoidable_compute_ratio"], (0.004 + 0.002) / training)
        self.assertEqual((r["failed_runs"], r["superseded_runs"]), (1, 2))


if __name__ == "__main__":
    unittest.main()

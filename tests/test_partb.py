"""Tests for the Part B additions: the humanitarian plan of scripts/run_task.py, Holm correction within
families in scripts/significance.py, the idle baseline's task, and env_report's majority ratio and
cross-part consistency (no GPU or data needed)."""
import unittest

import numpy as np
import pandas as pd

from scripts import env_report, idle_baseline, run_task, significance


class PartBPlanTests(unittest.TestCase):
    """The Part A and B plans in run_task.py, and where each idle baseline is filed."""

    def test_plan_has_brief_minimum_and_agreed_extras(self):
        """The Part B plan has the brief's models and the agreed extras."""
        plan = run_task.PLANS["humanitarian"]
        self.assertEqual((plan["part"], plan["task_name"]), ("B", "five_class_humanitarian"))
        keys = [k for k, _ in plan["models"]]
        self.assertEqual(len(keys), len(set(keys)))
        brief = {"text_textcnn", "image", "fusion_textcnn", "fusion_textcnn_weighted_loss"}
        extras = {"text_textcnn_weighted_loss", "image_weighted_loss", "fusion_textcnn_weighted_sampler",
                  "text_bilstm", "fusion_bilstm"}
        self.assertEqual(set(keys), brief | extras)
        self.assertEqual(keys[:4], ["text_textcnn", "image", "fusion_textcnn", "fusion_textcnn_weighted_loss"])
        self.assertTrue(plan["majority"])
        self.assertEqual([k for k, _ in plan["exploratory"]],
                         ["fusion_textcnn", "fusion_textcnn_weighted_loss", "fusion_textcnn_weighted_sampler"])

    def test_plan_keys_match_what_train_py_logs(self):
        """run_task skips finished runs by the logged model key, so the plan's key must equal model_key(args)."""
        from crisismmd import experiment
        for section in ("models", "smoke", "exploratory"):
            for key, args in run_task.PLANS["humanitarian"][section]:
                opt = dict(zip(args[::2], args[1::2]))
                logged = experiment.model_key(opt["--model"], opt.get("--text-encoder"),
                                              opt.get("--imbalance", "none"))
                self.assertEqual(key, logged, f"{section}: {args}")

    def test_part_a_plan_unchanged(self):
        """Part A's plan is still the original one."""
        self.assertEqual([k for k, _ in run_task.PLANS["informative"]["models"]],
                         ["text_textcnn", "text_bilstm", "image", "fusion_textcnn", "fusion_bilstm"])
        self.assertNotIn("exploratory", run_task.PLANS["informative"])

    def test_idle_baseline_is_filed_under_its_parts_task(self):
        """Each part's idle baseline uses that part's task."""
        self.assertEqual(idle_baseline.PART_TASK["A"], "binary_informativeness")
        self.assertEqual(idle_baseline.PART_TASK["B"], "five_class_humanitarian")


class SignificanceFamilyTests(unittest.TestCase):
    """Holm correction and the primary/secondary comparison families."""

    def test_holm(self):
        """Holm adjustment matches a hand-worked example."""
        np.testing.assert_allclose(significance.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])

    def test_part_a_is_one_family_part_b_has_primary_and_secondary(self):
        """Part A has one family, Part B primary and secondary."""
        fam = lambda task: [(c + ("primary",))[3] for c in significance.COMPARISONS[task]]
        self.assertEqual(set(fam("informative")), {"primary"})
        b = significance.COMPARISONS["humanitarian"]
        self.assertEqual(b[0][:2], ("fusion_textcnn_weighted_loss", "fusion_textcnn"))
        self.assertEqual(fam("humanitarian").count("primary"), 4)
        for model, base, *_ in b:
            self.assertIn(model, significance.NAMES)
            self.assertIn(base, significance.NAMES)


class EnvReportPartBTests(unittest.TestCase):
    """env_report.py tables with the Part B intervention models."""

    def test_majority_has_no_efficiency_ratio(self):
        """The majority baseline gets no F1-per-energy ratio."""
        per_seed = pd.DataFrame([
            dict(model="majority", seed=None, test_macro_f1=0.14, energy_kwh=1e-6, emissions_kgco2e=1e-7,
                 training_loop_seconds=0),
            dict(model="fusion_textcnn", seed=0, test_macro_f1=0.65, energy_kwh=1e-4, emissions_kgco2e=1e-5,
                 training_loop_seconds=3)])
        t = env_report.model_table(per_seed).set_index("model")
        self.assertTrue(pd.isna(t.loc["majority", "f1_per_kwh"]))
        self.assertAlmostEqual(t.loc["fusion_textcnn", "f1_per_kwh"], 6500)

    def test_intervention_comparisons_and_names(self):
        """Intervention comparisons are made and named correctly."""
        t = pd.DataFrame([
            dict(model="fusion_textcnn", test_macro_f1_mean=0.65, emissions_kgco2e_per_seed=1.0e-5,
                 energy_kwh_per_seed=1e-4),
            dict(model="fusion_textcnn_weighted_loss", test_macro_f1_mean=0.70, emissions_kgco2e_per_seed=1.2e-5,
                 energy_kwh_per_seed=1.2e-4)])
        m = env_report.marginal_comparisons(t).set_index(["model", "baseline"])
        r = m.loc[("fusion_textcnn_weighted_loss", "fusion_textcnn")]
        self.assertAlmostEqual(r.delta_macro_f1_points, 5)
        self.assertAlmostEqual(r.marginal_gco2e_per_f1_point, 0.002 / 5)
        self.assertEqual(set(env_report.ORDER), set(env_report.NAMES))
        self.assertEqual(set(env_report.plotting.MODEL_COLORS), set(env_report.NAMES))

    def test_cross_part_consistency_allows_commit_to_differ(self):
        """Across parts only git_commit may differ."""
        part = pd.DataFrame([dict(experiment_id="a", coursework_part="A", activity="training", model="m", seed=0,
                                  started_at="1", hostname="h", git_commit="c1", gpu_uuid="g"),
                             dict(experiment_id="b", coursework_part="B", activity="training", model="m", seed=0,
                                  started_at="2", hostname="h", git_commit="c2", gpu_uuid="g")])
        _, s = env_report.consistency(part, expected_to_vary=("git_commit",))
        self.assertEqual(s["fields_with_more_than_one_value"], [])
        self.assertEqual(s["expected_to_vary"]["git_commit"], ["c1", "c2"])
        _, s = env_report.consistency(part.assign(gpu_uuid=["g", "other"]), expected_to_vary=("git_commit",))
        self.assertEqual(s["fields_with_more_than_one_value"], ["gpu_uuid"])


if __name__ == "__main__":
    unittest.main()

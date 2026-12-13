"""Tests for Part C2: the event_shift plan, near-duplicate detection in the event-split builder, the
pre-registered decision rule and the significance families. No GPU, data or images needed."""
import unittest

import numpy as np
import pandas as pd

from scripts import build_event_split as bes
from scripts import c2_analysis, idle_baseline, run_task, significance


class PlanTests(unittest.TestCase):
    """The Part C2 plan in run_task.py: Helitha's design, the extras, and how the runs are filed."""

    plan = run_task.PLANS["event_shift"]

    def test_replicates_helithas_design_plus_extras(self):
        """The C2 plan runs Helitha's design first, then the extras."""
        self.assertEqual((self.plan["part"], self.plan["task_name"]), ("C", "binary_informativeness_event_shift"))
        keys = [k for k, _ in self.plan["models"]]
        self.assertEqual(keys[:5], ["text_textcnn", "image", "fusion_textcnn", "fusion_textcnn_event_balanced",
                                    "fusion_textcnn_uniform_resample"])
        self.assertEqual(set(keys[5:]), {"image_event_balanced", "text_bilstm", "fusion_bilstm"})
        self.assertNotIn("exploratory", self.plan)  # nothing tuned on California
        self.assertEqual(self.plan["prepare"][0][1], ["build_event_split.py"])
        self.assertTrue(self.plan["majority"])

    def test_keys_match_what_train_py_logs(self):
        """Plan keys match the model keys train.py logs, so skipping works."""
        from crisismmd import experiment
        for section in ("models", "smoke"):
            for key, args in self.plan[section]:
                opt = dict(zip(args[::2], args[1::2]))
                self.assertEqual(key, experiment.model_key(opt["--model"], opt.get("--text-encoder"),
                                                           opt.get("--imbalance", "none"),
                                                           opt.get("--sampling", "shuffle")))

    def test_c2_runs_are_part_c_extension(self):
        """Every C2 run is filed under part_c_extension."""
        from crisismmd import experiment
        self.assertEqual(experiment.TASK_PART["event_shift"], "C")
        for run_type in ("debug", "final"):
            self.assertEqual(experiment.workflow_stage("C", run_type), "part_c_extension")
        self.assertEqual(idle_baseline.PART_TASK["C"], "binary_informativeness_event_shift")


class NearDuplicateTests(unittest.TestCase):
    """Near-duplicate text and image checks in build_event_split.py."""

    def frames(self):
        """Tiny train/valid/test frames with one near-duplicate tweet."""
        mk = lambda texts, labels, prefix: pd.DataFrame({
            "tweet_id": [f"{prefix}{i}" for i in range(len(texts))],
            "image_id": [f"{prefix}{i}_0" for i in range(len(texts))],
            "image": [f"{prefix}/{i}.jpg" for i in range(len(texts))], "tweet_text": texts, "label": labels,
            "event_name": prefix, "image_sha256": [f"sha_{prefix}{i}" for i in range(len(texts))],
            "text_norm": texts})
        train = mk(["flood waters rise in houston tonight", "red cross shelters open across texas",
                    "my cat is asleep"], ["informative", "informative", "not_informative"], "tr")
        valid = mk(["wildfire smoke covers the bay area"], ["informative"], "va")
        test = mk(["flood waters rise in houston tonight again", "earthquake hits central mexico",
                   "a lovely sunset"], ["informative", "informative", "not_informative"], "te")
        test.loc[2, "image_sha256"] = "sha_tr2"  # identical image file in train
        return {"train": train, "valid": valid, "test": test}

    def test_text_jaccard(self):
        """A tweet sharing most tokens with a training tweet is flagged."""
        f = self.frames()
        score, index = bes.best_text_match(f["test"], f["train"])
        self.assertGreaterEqual(score[0], bes.TEXT_JACCARD)  # 6 of 7 tokens shared
        self.assertEqual(index[0], 0)
        self.assertLess(score[1], 0.3)

    def test_image_cosine_and_flags(self):
        """Near-identical image features and identical files are flagged."""
        f = self.frames()
        rng = np.random.default_rng(0)
        vectors = {p: rng.normal(size=16) for fr in f.values() for p in fr["image"]}
        vectors["te/1.jpg"] = vectors["tr/1.jpg"] * 1.01 + 0.001  # a re-saved copy
        features = bes._Lookup(vectors)
        score, index = bes.best_image_match(f["test"], f["train"], features)
        self.assertGreater(score[1], 0.99)
        self.assertEqual(index[1], 1)
        _, flagged = bes.near_duplicates(f, features)
        reasons = {k.split("|")[0]: v for k, v in flagged["test"].items()}
        self.assertIn("te0", reasons)                                  # near-identical tweet
        self.assertIn("te1", reasons)                                  # near-identical image
        self.assertTrue(any("identical image_sha256" in r for r in reasons["te2"]))  # same file
        self.assertEqual(flagged["valid"], {})


class DecisionRuleTests(unittest.TestCase):
    """The pre-registered C2 decision rule in c2_analysis.py."""

    def preds(self, f1s):
        """Fake per-seed predictions whose macro-F1 equals the requested values (binary, 100 rows)."""
        out = {}
        for model, values in f1s.items():
            out[model] = {}
            for seed, target in enumerate(values):
                best, best_err = None, 1e9
                for wrong in range(0, 60):
                    y = np.array(["informative"] * 50 + ["not_informative"] * 50)
                    p = y.copy()
                    p[:wrong] = "not_informative"
                    frame = pd.DataFrame({"label": y, "pred": p, "prob_informative": 0.5,
                                          "prob_not_informative": 0.5})
                    err = abs(c2_analysis.experiment_f1(frame) - target)
                    if err < best_err:
                        best, best_err = frame, err
                out[model][seed] = best
        return out

    def verdict(self, base, change, ablation):
        """Verdict of the decision rule for the given per-seed scores."""
        return c2_analysis.decision_rule(self.preds({c2_analysis.BASELINE: base, c2_analysis.CHANGE: change,
                                                     c2_analysis.ABLATION: ablation}))["verdict"]

    def test_helps_no_effect_hurts(self):
        """The rule gives all three verdicts."""
        self.assertTrue(self.verdict([.70, .71, .70], [.80, .81, .80], [.71, .70, .71]).startswith("helps"))
        self.assertTrue(self.verdict([.76, .77, .75], [.75, .76, .77], [.75, .74, .76]).startswith("no effect"))
        self.assertTrue(self.verdict([.80, .81, .80], [.70, .71, .70], [.80, .80, .81]).startswith("hurts"))

    def test_must_beat_both(self):
        """Beating only the baseline isn't enough."""
        # beats the baseline clearly but not the ablation -> not supported
        self.assertTrue(self.verdict([.70, .70, .71], [.80, .81, .80], [.80, .80, .81]).startswith("no effect"))


class SignificanceTests(unittest.TestCase):
    """Which C2 comparisons count as primary in significance.py."""

    def test_primary_family_is_hypothesis_and_ablation(self):
        """The primary family is the hypothesis and its ablation."""
        c = significance.COMPARISONS["event_shift"]
        primary = [x[:2] for x in c if (x + ("primary",))[3] == "primary"]
        self.assertEqual(primary, [("fusion_textcnn_event_balanced", "fusion_textcnn"),
                                   ("fusion_textcnn_event_balanced", "fusion_textcnn_uniform_resample"),
                                   ("fusion_textcnn_uniform_resample", "fusion_textcnn")])
        for model, base, *_ in c:
            self.assertIn(model, significance.NAMES)
            self.assertIn(base, significance.NAMES)


class ScalingSearchTests(unittest.TestCase):
    """C2 runs in the 10x/100x search-scaling estimate."""

    def test_search_repeats_final_training_filed_under_part_c(self):
        """Part C2's final runs are in stage part_c_extension; the K-config search must still repeat them."""
        from scripts import env_report
        rows = []
        for stage, run_type, activity in (("part_c_extension", "final", "training"),
                                          ("part_c_extension", "final", "evaluation"),
                                          ("part_c_extension", "debug", "training")):
            rows.append(dict(experiment_id=f"X_{len(rows)}", workflow_stage=stage, run_type=run_type,
                             activity=activity, energy_kwh=1e-4,
                             energy_kwh_low=8e-5, energy_kwh_high=1.2e-4, runtime_seconds=4.0, setup_seconds=1.0,
                             training_loop_seconds=3.0, emissions_kgco2e=1.2e-5))
        method = {"carbon_intensity_gco2e_per_kwh": 122, "carbon_intensity_range_gco2e_per_kwh": [94, 238]}
        sc = env_report.scaling(pd.DataFrame(rows), method, search_configs=5)[0].set_index("scenario")
        self.assertGreater(sc.loc["Large scale + search", "energy_kwh"], sc.loc["Large scale", "energy_kwh"])
        self.assertEqual(sc.loc["Large scale + search", "runs"], 3 + 4 * 1)  # only the final TRAINING run repeats


if __name__ == "__main__":
    unittest.main()

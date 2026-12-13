"""Tests for the UCL-branch additions: run-skip/rerun logic of scripts/run_task.py and the scaling,
dominance and telemetry calculations of scripts/env_report.py (no GPU or data needed)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from scripts import env_report, run_task


def record(eid, **fields):
    """Minimal run record with overrides."""
    base = dict(experiment_id=eid, coursework_part="A", task="binary_informativeness", activity="training",
                workflow_stage="final_training", run_type="final", run_status="completed", model="fusion_textcnn",
                seed=0, started_at="2026-12-01T10:00:00+00:00")
    return {**base, **fields}


class RunTaskTests(unittest.TestCase):
    """Which runs run_task.py skips, repeats or links, using a temporary repo."""

    def setUp(self):
        """Temporary repo with an empty logs/runs folder."""
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        patcher = patch.object(run_task, "REPO", self.repo)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, rec):
        """Save a run record into the temporary repo."""
        d = self.repo / "logs" / "runs" / rec["experiment_id"]
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(rec))

    def pipeline(self):
        """Dry-run Part A pipeline pointed at the temporary repo."""
        args = SimpleNamespace(task="informative", member="UCLGPU", dry_run=True, device="cuda",
                               supersedes=None, rerun_reason="planned re-execution")
        p = run_task.Pipeline(args)
        p.purpose_note = "test"
        return p

    def test_completed_run_is_skipped(self):
        """A finished run isn't run again."""
        self.write(record("UCLGPU_A_fusion_textcnn_seed0_final_x"))
        p = self.pipeline()
        p.train("fusion_textcnn", ["--model", "fusion"], 0, "final")
        self.assertEqual(p.steps, [])
        p.train("fusion_textcnn", ["--model", "fusion"], 1, "final")  # other seed: not done yet
        self.assertEqual(len(p.steps), 1)

    def test_failed_run_is_repeated_and_linked(self):
        """A failed run is repeated and linked to the latest attempt."""
        self.write(record("UCLGPU_A_fusion_textcnn_seed0_final_a", run_type="failed", original_run_type="final",
                          run_status="failed", failure_reason="CUDA error"))
        self.write(record("UCLGPU_A_fusion_textcnn_seed0_final_b", run_status="running",
                          started_at="2026-12-01T11:00:00+00:00"))  # killed process: never finished
        p = self.pipeline()
        p.train("fusion_textcnn", ["--model", "fusion"], 0, "final")
        cmd = p.steps[0]["command"]
        self.assertIn("--rerun-of", cmd)
        self.assertEqual(cmd[cmd.index("--rerun-of") + 1], "UCLGPU_A_fusion_textcnn_seed0_final_b")  # latest attempt

    def test_other_members_runs_are_ignored(self):
        """Other members' runs don't count as done."""
        self.write(record("SHC_A_fusion_textcnn_seed0_final_x"))
        p = self.pipeline()
        p.train("fusion_textcnn", ["--model", "fusion"], 0, "final")
        self.assertEqual(len(p.steps), 1)

    def test_supersedes_links_to_previous_execution(self):
        """--supersedes links to the latest earlier run."""
        self.write(record("OLD_A_fusion_textcnn_seed0_final_a", started_at="2026-12-01T09:00:00+00:00"))
        self.write(record("OLD_A_fusion_textcnn_seed0_final_b", started_at="2026-12-01T10:00:00+00:00"))
        self.write(record("OLD_A_fusion_textcnn_seed1_final_c", seed=1))
        p = self.pipeline()
        p.args.supersedes = "OLD"
        p.train("fusion_textcnn", ["--model", "fusion"], 0, "final")
        cmd = p.steps[0]["command"]
        self.assertEqual(cmd[cmd.index("--rerun-of") + 1], "OLD_A_fusion_textcnn_seed0_final_b")
        self.assertEqual(cmd[cmd.index("--rerun-reason") + 1], "planned re-execution")
        p.args.supersedes = None
        p.train("fusion_textcnn", ["--model", "fusion"], 2, "final")
        self.assertNotIn("--rerun-of", p.steps[1]["command"])

    def test_debug_smoke_needs_fraction_below_one(self):
        """A full-data debug run doesn't count as a smoke test."""
        self.write(record("UCLGPU_A_fusion_textcnn_seed0_debug_x", run_type="debug", dataset_fraction=1.0))
        p = self.pipeline()
        p.train("fusion_textcnn", ["--model", "fusion"], 0, "debug", ["--fraction", "0.1"])
        self.assertEqual(len(p.steps), 1)


class EnvironmentLockTests(unittest.TestCase):
    """Installed packages checked against the lock file."""

    def test_matching_and_drifted_environment(self):
        """The environment hash matches, and drift is reported."""
        from importlib import metadata
        from scripts.run_logger import environment_state
        numpy_version = metadata.version("numpy")
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.txt"
            lock.write_text(f"# comment\nNumPy=={numpy_version}\n")
            same_hash, mismatches = environment_state(lock)
            self.assertEqual(mismatches, [])
            self.assertEqual(environment_state(lock)[0], same_hash)  # deterministic
            lock.write_text("numpy==0.0.1\nnot_a_real_package==1.0\n")
            other_hash, mismatches = environment_state(lock)
            self.assertEqual(len(mismatches), 2)
            self.assertNotEqual(other_hash, same_hash)

    def test_setuptools_vendored_copies_are_ignored(self):
        """Importing setuptools appends setuptools/_vendor (with its own older 'packaging') to sys.path."""
        import setuptools  # noqa: F401
        from importlib import metadata
        from scripts.run_logger import environment_state
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.txt"
            lock.write_text(f"packaging=={metadata.version('packaging')}\n")
            self.assertEqual(environment_state(lock)[1], [])


class EnvReportTests(unittest.TestCase):
    """Scaling, dominance and telemetry calculations in env_report.py."""

    def part(self):
        """Small run log with an idle baseline and training runs."""
        rows = [
            dict(experiment_id="i", activity="idle_baseline", workflow_stage="development", model=None, seed=None,
                 runtime_seconds=100, training_loop_seconds=None, energy_kwh=0.01),
            dict(experiment_id="t", activity="training", workflow_stage="final_training", model="text_textcnn",
                 seed=0, runtime_seconds=100, training_loop_seconds=80, energy_kwh=0.1),
        ]
        df = pd.DataFrame(rows)
        df["energy_kwh_low"], df["energy_kwh_high"] = df.energy_kwh * 0.5, df.energy_kwh * 2
        return df

    def test_fixed_and_data_dependent_split_and_scaling(self):
        """Energy is split into fixed and data-dependent parts and scaled."""
        method = {"carbon_intensity_gco2e_per_kwh": 100, "carbon_intensity_range_gco2e_per_kwh": [50, 200]}
        sc, by_stage = env_report.scaling(self.part(), method, search_configs=5)
        measured, medium, large, search = sc.to_dict("records")
        self.assertAlmostEqual(measured["fixed_kwh"], 0.01 + 0.02)      # idle all fixed + 20% of training
        self.assertAlmostEqual(measured["energy_kwh"], 0.11)
        self.assertAlmostEqual(medium["energy_kwh"], 0.03 + 10 * 0.08)
        self.assertAlmostEqual(large["emissions_kgco2e"], (0.03 + 100 * 0.08) * 100 / 1000)
        self.assertAlmostEqual(large["energy_kwh_high"], 2 * (0.03 + 100 * 0.08))
        self.assertAlmostEqual(search["energy_kwh"], large["energy_kwh"] + 4 * (0.02 + 100 * 0.08))
        self.assertEqual(set(by_stage.workflow_stage), {"development", "final_training"})

    def test_dominance_and_marginal_cost(self):
        """Dominance and marginal cost are worked out correctly."""
        per_seed = pd.DataFrame([
            dict(model="majority", seed=None, test_macro_f1=0.40, energy_kwh=0.0, emissions_kgco2e=0.0,
                 training_loop_seconds=0),
            dict(model="image", seed=0, test_macro_f1=0.79, energy_kwh=0.001, emissions_kgco2e=0.0001,
                 training_loop_seconds=1),
            dict(model="text_textcnn", seed=0, test_macro_f1=0.78, energy_kwh=0.004, emissions_kgco2e=0.0004,
                 training_loop_seconds=5),
            dict(model="fusion_textcnn", seed=0, test_macro_f1=0.86, energy_kwh=0.005, emissions_kgco2e=0.0005,
                 training_loop_seconds=5)])
        t = env_report.model_table(per_seed).set_index("model")
        self.assertIn("dominated by Image", t.loc["text_textcnn", "interpretation"])
        self.assertTrue(t.loc["fusion_textcnn", "interpretation"].startswith("Not dominated"))
        self.assertAlmostEqual(t.loc["fusion_textcnn", "marginal_gco2e_per_f1_point_vs_majority"], 0.5 / 46)
        m = env_report.marginal_comparisons(t.reset_index()).set_index(["model", "baseline"])
        self.assertAlmostEqual(m.loc[("fusion_textcnn", "text_textcnn"), "delta_macro_f1_points"], 8)

    def test_telemetry_window_and_nvml_integral(self):
        """Telemetry is cut to each run's window and NVML power integrated."""
        with tempfile.TemporaryDirectory() as tmp:
            times = pd.date_range("2026-12-01T10:00:00Z", periods=11, freq="1s")
            pd.DataFrame({"time_utc": [t.isoformat() for t in times], "gpu_power_w": [100.0] * 11,
                          "gpu_sm_clock_mhz": 2500, "gpu_temp_c": 50, "gpu_util_pct": 30, "cpu_util_pct": 20,
                          "cpu_freq_mhz": 4000, "gpu_processes": 1, "gpu_throttle_reasons": 0x4,
                          "gpu_energy_counter_mj": [i * 100_000 for i in range(11)]}).to_csv(Path(tmp) / "t.csv")
            part = pd.DataFrame([dict(experiment_id="r", activity="training", model="image", seed=0,
                                      started_at="2026-12-01T10:00:00+00:00", finished_at="2026-12-01T10:00:10+00:00",
                                      gpu_energy_kwh=0.0003)])
            tel = env_report.telemetry_per_run(part, tmp).iloc[0]
        self.assertEqual(tel.samples, 11)
        self.assertAlmostEqual(tel.gpu_energy_kwh_nvml_integrated, 100 * 10 / 3.6e6)
        self.assertAlmostEqual(tel.gpu_energy_kwh_nvml_counter, 1_000_000 / 3.6e9)
        self.assertEqual(tel.throttle_reasons_seen, "sw_power_cap")


if __name__ == "__main__":
    unittest.main()

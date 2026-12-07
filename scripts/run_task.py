#!/usr/bin/env python3
"""Run one coursework part end to end on the UCL RTX 4070 Ti SUPER machine, in a fixed order, with every
step logged. Safe to re-run after an interruption: finished runs are skipped, and a run that failed or was
interrupted is repeated with --rerun-of pointing at the failed record (the failed record is kept, as the
environmental guidance requires).

  python scripts/run_task.py --task informative          # Part A
  python scripts/run_task.py --task humanitarian         # Part B
  python scripts/run_task.py --task event_shift          # Part C2
  python scripts/run_task.py --task humanitarian --dry-run

Normally started inside tmux by `bash ucl/start_task.sh A` (or B), which also saves the console output.

Order for Part A (informative):
  0. pre-flight checks (GPU model, no other GPU processes, data verified, code committed) and a machine
     snapshot (logs/machine/), then GPU/CPU telemetry at 1 Hz for the whole pipeline (logs/telemetry/)
  1. idle baseline (fixed background power of this machine)                      development
  2. ResNet18 feature cache: 64-image debug run, then all images, on this GPU    development / artefact_production
  3. GPU smoke tests: both fusion models, 10% of training data, 2 epochs         development (debug)
  4. majority baseline, then 5 learned models x seeds 0, 1, 2                    final_training
     (seed-outer order, so any slow drift in machine state is spread over all models)
  5. median-validation selection is saved, THEN each final checkpoint is tested  evaluation
  6. run log, results tables/figures, energy figures, scaling and machine-consistency report,
     teammates' runs as a separate table, selected checkpoints copied to checkpoints/part<P>/

Part B (humanitarian) follows the same order, with these differences:
  - the feature cache made in Part A is reused (no extraction), and the idle baseline is measured again
    (evidence that the machine was in the same state as for Part A)
  - smoke tests exercise the two imbalance code paths (weighted loss, weighted sampler)
  - before final training, three seed-0 EXPLORATORY runs (validation only, never test-evaluated) repeat the
    group's choice of intervention on this machine: fusion with plain CE, class-weighted loss, weighted sampler.
    The headline intervention (class-weighted loss) was fixed in advance; these runs document the choice.
  - final training: majority + 9 learned configurations x seeds 0, 1, 2 (headline: text, image, fusion
    (TextCNN) with plain CE and fusion + class-weighted loss; extras: weighted loss on text and image, a
    weighted sampler on fusion, BiLSTM text and fusion)
  - after the per-part reports, a group-level report over all parts (results/environment/all_parts/)

Part C2 (event_shift) replicates the design Helitha fixed before any C2 training (docs/part_c.md):
  - after the idle baseline and the (reused) feature cache, the event split is built: train = Harvey, Irma,
    Maria, Iraq-Iran, Sri Lanka (10,399); valid = California (1,195); test = Mexico (1,114), with overlap and
    near-duplicate checks (scripts/build_event_split.py). The vocabulary is built from the training events only.
  - smoke tests of the two sampling options; no exploratory runs (nothing is tuned on California)
  - final training: majority + text, image, fusion (baseline), fusion + event-balanced sampling (the change),
    fusion + uniform resampling (the controlled ablation); extras: event-balanced image, BiLSTM text and fusion
  - every C2 record is in workflow stage part_c_extension; Mexico is evaluated only after the median-validation
    (California) selection is recorded
  - after evaluation: the pre-registered decision rule, Mexico re-scored without near-duplicates, and comparison
    figures (scripts/c2_analysis.py, scripts/compare_models.py)
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DONE = {"completed", "early-stopped"}
FEATURES = REPO / "data" / "crisismmd" / "features" / "resnet18_imagenet1k_v1.npz"
SEEDS = (0, 1, 2)
PLANS = {
    "informative": {
        "part": "A", "task_name": "binary_informativeness",
        "majority": True,
        # (model key as logged, train.py arguments)
        "models": [("text_textcnn", ["--model", "text", "--text-encoder", "textcnn"]),
                   ("text_bilstm", ["--model", "text", "--text-encoder", "bilstm"]),
                   ("image", ["--model", "image"]),
                   ("fusion_textcnn", ["--model", "fusion", "--text-encoder", "textcnn"]),
                   ("fusion_bilstm", ["--model", "fusion", "--text-encoder", "bilstm"])],
        "smoke": [("fusion_textcnn", ["--model", "fusion", "--text-encoder", "textcnn"]),
                  ("fusion_bilstm", ["--model", "fusion", "--text-encoder", "bilstm"])],
    },
    "humanitarian": {
        "part": "B", "task_name": "five_class_humanitarian",
        "majority": True,
        # Headline comparison first (brief: text, image, fusion; plain CE vs one intervention on fusion), then the
        # extras. Same architecture, optimiser, batch size, epochs, early stopping and seeds for every configuration.
        "models": [("text_textcnn", ["--model", "text", "--text-encoder", "textcnn"]),
                   ("image", ["--model", "image"]),
                   ("fusion_textcnn", ["--model", "fusion", "--text-encoder", "textcnn"]),
                   ("fusion_textcnn_weighted_loss", ["--model", "fusion", "--text-encoder", "textcnn",
                                                     "--imbalance", "weighted_loss"]),
                   ("text_textcnn_weighted_loss", ["--model", "text", "--text-encoder", "textcnn",
                                                   "--imbalance", "weighted_loss"]),
                   ("image_weighted_loss", ["--model", "image", "--imbalance", "weighted_loss"]),
                   ("fusion_textcnn_weighted_sampler", ["--model", "fusion", "--text-encoder", "textcnn",
                                                        "--imbalance", "weighted_sampler"]),
                   ("text_bilstm", ["--model", "text", "--text-encoder", "bilstm"]),
                   ("fusion_bilstm", ["--model", "fusion", "--text-encoder", "bilstm"])],
        "smoke": [("fusion_textcnn_weighted_loss", ["--model", "fusion", "--text-encoder", "textcnn",
                                                    "--imbalance", "weighted_loss"]),
                  ("fusion_textcnn_weighted_sampler", ["--model", "fusion", "--text-encoder", "textcnn",
                                                       "--imbalance", "weighted_sampler"])],
        # Seed 0, validation only: replicates the group's intervention choice on this machine (development stage).
        "exploratory": [("fusion_textcnn", ["--model", "fusion", "--text-encoder", "textcnn"]),
                        ("fusion_textcnn_weighted_loss", ["--model", "fusion", "--text-encoder", "textcnn",
                                                          "--imbalance", "weighted_loss"]),
                        ("fusion_textcnn_weighted_sampler", ["--model", "fusion", "--text-encoder", "textcnn",
                                                             "--imbalance", "weighted_sampler"])],
    },
    "event_shift": {
        # Part C2, replicating the design Helitha fixed before any C2 training (docs/part_c.md): hypothesis =
        # event-balanced sampling helps on the unseen Mexico earthquake; baseline = plain fusion; controlled
        # ablation = uniform resampling (same sampler, equal weights). Then the agreed extras (secondary).
        "part": "C", "task_name": "binary_informativeness_event_shift",
        "majority": True,
        "prepare": [("event split: Harvey/Irma/Maria/Iraq-Iran/Sri Lanka -> California (valid) -> Mexico (test); "
                     "overlap and near-duplicate checks", ["build_event_split.py"])],
        "models": [("text_textcnn", ["--model", "text", "--text-encoder", "textcnn"]),
                   ("image", ["--model", "image"]),
                   ("fusion_textcnn", ["--model", "fusion", "--text-encoder", "textcnn"]),
                   ("fusion_textcnn_event_balanced", ["--model", "fusion", "--text-encoder", "textcnn",
                                                      "--sampling", "event_balanced"]),
                   ("fusion_textcnn_uniform_resample", ["--model", "fusion", "--text-encoder", "textcnn",
                                                        "--sampling", "uniform_resample"]),
                   ("image_event_balanced", ["--model", "image", "--sampling", "event_balanced"]),
                   ("text_bilstm", ["--model", "text", "--text-encoder", "bilstm"]),
                   ("fusion_bilstm", ["--model", "fusion", "--text-encoder", "bilstm"])],
        "smoke": [("fusion_textcnn_event_balanced", ["--model", "fusion", "--text-encoder", "textcnn",
                                                     "--sampling", "event_balanced"]),
                  ("fusion_textcnn_uniform_resample", ["--model", "fusion", "--text-encoder", "textcnn",
                                                       "--sampling", "uniform_resample"])],
        # No exploratory runs: the design was fixed in advance and nothing is tuned on California.
        "analyses": [("C2 pre-registered decision rule and near-duplicate sensitivity (saved predictions only)",
                      ["c2_analysis.py"]),
                     ("C2 comparison figures: hypothesis (event-balanced vs plain fusion)",
                      ["compare_models.py", "--task", "event_shift", "--models", "fusion_textcnn_event_balanced",
                       "fusion_textcnn"]),
                     ("C2 comparison figures: best vs worst learned model", ["compare_models.py", "--task",
                                                                           "event_shift"])],
    },
}


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def say(message):
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def records(member):
    out = []
    for p in sorted((REPO / "logs" / "runs").glob(f"{member}_*/summary.json")):
        try:
            out.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            pass
    return out


def find(member, **match):
    return [r for r in records(member) if all(r.get(k) == v for k, v in match.items())]


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.plan = PLANS[args.task]
        self.part = self.plan["part"]
        self.member = args.member
        self.stamp = now()
        self.steps = []
        self.telemetry = None
        self.child = None
        self.purpose_note = ""
        self.pipeline_log = REPO / "logs" / "pipeline" / f"{self.stamp}_part{self.part}.json"

    # ------------------------------------------------------------------------------------ helpers
    def run(self, label, cmd, required=True):
        """Run one step as its own process (clean CodeCarbon state per run); stream its output."""
        say(f"{label}\n    $ {' '.join(cmd)}")
        entry = {"step": label, "command": cmd, "started_at": datetime.now(timezone.utc).isoformat()}
        self.steps.append(entry)
        if self.args.dry_run:
            entry["exit_code"] = "dry-run"
            return 0
        env = {**os.environ, "CRISISMMD_MEMBER": self.member, "PYTHONHASHSEED": "0",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUNBUFFERED": "1"}
        self.child = subprocess.Popen(cmd, cwd=REPO, env=env)
        code = self.child.wait()
        self.child = None
        entry.update(exit_code=code, finished_at=datetime.now(timezone.utc).isoformat())
        self.save_log()
        if code != 0 and required:
            raise SystemExit(f"Step failed (exit {code}): {label}. The run record (if any) is kept as 'failed'. "
                             "Fix the cause, then run the same command again: finished runs are skipped and "
                             "this one is repeated with --rerun-of.")
        return code

    def py(self, script, *args):
        return [sys.executable, str(REPO / "scripts" / script), *map(str, args)]

    def save_log(self):
        if self.args.dry_run:  # a dry run executes nothing, so it leaves no record in logs/
            return
        self.pipeline_log.parent.mkdir(parents=True, exist_ok=True)
        self.pipeline_log.write_text(json.dumps({
            "task": self.args.task, "part": self.part, "member": self.member, "stamp": self.stamp,
            "git_commit": git("rev-parse", "HEAD"), "arguments": vars(self.args), "steps": self.steps},
            indent=2, default=str) + "\n")

    def supersede_args(self, **match):
        """With --supersedes OLD: link this run to OLD's latest finished run of the same configuration."""
        if not self.args.supersedes:
            return []
        old = [r for r in find(self.args.supersedes, **match) if r.get("run_status") in DONE]
        if not old:
            return []
        last = sorted(old, key=lambda r: r.get("started_at") or "")[-1]
        return ["--rerun-of", last["experiment_id"], "--rerun-reason", self.args.rerun_reason]

    def rerun_args(self, failed):
        """Link a repeat to the most recent failed/interrupted attempt of the same configuration."""
        if not failed:
            return []
        last = sorted(failed, key=lambda r: r.get("started_at") or "")[-1]
        reason = last.get("failure_reason") or f"previous attempt ended with status {last.get('run_status')}"
        return ["--rerun-of", last["experiment_id"], "--rerun-reason", f"retry after failed run: {reason}"[:300]]

    # ------------------------------------------------------------------------------------ pre-flight
    def preflight(self):
        say("Pre-flight checks")
        import torch
        problems, warnings = [], []
        gpu = None
        if self.args.device != "cuda":
            warnings.append(f"--device {self.args.device}: this is NOT a ground-truth GPU run (pipeline test only); "
                            "GPU checks skipped")
        elif not torch.cuda.is_available():
            problems.append("torch cannot see a CUDA GPU (wrong environment, or driver too old for CUDA 12.4)")
        else:
            gpu = torch.cuda.get_device_name(0)
            print(f"  GPU: {gpu} (torch {torch.__version__}, CUDA {torch.version.cuda})")
            if self.args.expect_gpu.lower() not in gpu.lower():
                problems.append(f"GPU is '{gpu}', expected '{self.args.expect_gpu}'. All ground-truth runs must use "
                                "the same machine; use --expect-gpu only if the group agreed to change it.")
            others, display = self.other_gpu_processes()
            if display:
                print(f"  note: graphics-only GPU processes {display} (e.g. the Xorg display server) stay resident; "
                      "their draw is part of the idle baseline, so they don't block the run")
            if others:
                msg = f"other processes are using the GPU: {others}"
                (warnings if self.args.allow_other_gpu else problems).append(
                    msg + ("" if self.args.allow_other_gpu else " (they would distort energy and timing; "
                           "wait for them to finish, or pass --allow-other-gpu to record it and continue)"))
        # Part C2's split is built by the pipeline itself (prepare step) from Part A's prepared data
        source_task = "informative" if self.plan.get("prepare") else self.args.task
        prepared = REPO / "data" / "crisismmd" / "prepared" / source_task
        report = REPO / "data" / "crisismmd" / "verification_report.json"
        if not all((prepared / f"{s}.tsv").exists() for s in ("train", "valid", "test")):
            problems.append(f"missing {prepared}/*.tsv: run `python scripts/prepare_crisismmd.py --workers 12`")
        elif not report.exists() or not json.loads(report.read_text()).get("passed"):
            problems.append("data/crisismmd/verification_report.json missing or not passed: re-run "
                            "`python scripts/prepare_crisismmd.py --workers 12` until it verifies every image")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        if dirty:
            msg = ("tracked files differ from the last commit, so results could not be traced to exact code:\n"
                   + "\n".join("      " + line for line in dirty.splitlines()))
            (warnings if self.args.allow_dirty else problems).append(
                msg + ("" if self.args.allow_dirty else "\n    Commit (or stash) first, or pass --allow-dirty."))
        sys.path.insert(0, str(REPO))
        from scripts.run_logger import environment_state
        env_hash, mismatches = environment_state()
        print(f"  environment hash: {env_hash} (same hash = same software environment for every part)")
        if mismatches:
            msg = ("installed packages differ from envs/requirements-ucl-gpu.lock.txt, so this would not be the same "
                   "environment as the other parts:\n" + "\n".join("      " + m for m in mismatches[:20]))
            (warnings if self.args.allow_env_drift else problems).append(
                msg + ("" if self.args.allow_env_drift else "\n    Fix with `bash ucl/setup_env.sh` (it re-syncs the "
                       "environment to the lock file), or pass --allow-env-drift."))
        previous = {r.get("environment_hash") for r in records(self.member)
                    if r.get("environment_hash") and r.get("run_status") in DONE}
        if previous and env_hash not in previous:
            warnings.append(f"earlier {self.member} runs used environment hash(es) {sorted(previous)}, this one is "
                            f"{env_hash}: results across parts would not share one environment")
        rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
        if not os.access(rapl, os.R_OK):
            warnings.append("CPU RAPL energy counter not readable: CodeCarbon will ESTIMATE CPU energy (recorded "
                            "per run). If you have sudo: `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj "
                            "/sys/class/powercap/intel-rapl:*/*/energy_uj` before starting, and keep it the same "
                            "for every part.")
        for w in warnings:
            print(f"  WARNING: {w}")
        if problems:
            for p in problems:
                print(f"  PROBLEM: {p}")
            if not self.args.dry_run:
                raise SystemExit("Pre-flight failed; nothing was run.")
        self.purpose_note = (f"UCL GPU ground truth; {gpu or 'no GPU'} on {os.uname().nodename}; "
                             f"commit {git('rev-parse', '--short', 'HEAD')}")
        print("  pre-flight OK" if not problems else "  (dry run: continuing despite problems)")

    def other_gpu_processes(self):
        """(compute PIDs, graphics-only PIDs) on GPU 0. Only compute jobs block a run: a display server such as
        Xorg is always resident on a workstation GPU and its small draw is captured by the idle baseline."""
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            compute = {p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)} - {os.getpid()}
            graphics = {p.pid for p in pynvml.nvmlDeviceGetGraphicsRunningProcesses(h)} - {os.getpid()} - compute
            pynvml.nvmlShutdown()
            return sorted(compute), sorted(graphics)
        except Exception:
            return [], []

    def snapshot(self, when):
        """Plain-text machine facts at the start and end of the pipeline (constancy evidence)."""
        out = REPO / "logs" / "machine" / f"{self.stamp}_part{self.part}_{when}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        if self.args.dry_run:
            return
        sections = [("date (UTC)", ["date", "-u"]), ("hostname", ["hostname"]), ("uname", ["uname", "-a"]),
                    ("lscpu", ["lscpu"]), ("memory", ["free", "-g"]), ("nvidia-smi", ["nvidia-smi"]),
                    ("nvidia-smi -q (clocks, power, performance)",
                     ["nvidia-smi", "-q", "-d", "CLOCK,POWER,PERFORMANCE,TEMPERATURE"]),
                    ("cpu governor", ["cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"]),
                    ("uptime/load", ["uptime"]), ("who is logged in", ["who"]),
                    ("top CPU processes", ["ps", "-eo", "pid,user,pcpu,pmem,comm", "--sort=-pcpu"]),
                    ("git", ["git", "log", "-1", "--format=%H %cd %s"]), ("git status", ["git", "status", "--short"]),
                    ("pip freeze", [sys.executable, "-m", "pip", "freeze"])]
        with out.open("w") as f:
            for title, cmd in sections:
                try:
                    text = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=60).stdout
                except (OSError, subprocess.SubprocessError) as exc:
                    text = f"unavailable: {exc}"
                if title == "top CPU processes":
                    text = "\n".join(text.splitlines()[:15])
                f.write(f"===== {title}\n{text.rstrip()}\n\n")
        print(f"  machine snapshot -> {out.relative_to(REPO)}")

    def start_telemetry(self):
        if self.args.dry_run or self.args.no_telemetry or self.args.device != "cuda":
            return
        path = REPO / "logs" / "telemetry" / f"gpu_{self.stamp}_part{self.part}.csv"
        self.telemetry = subprocess.Popen(self.py("gpu_telemetry.py", "--out", path), cwd=REPO)
        print(f"  telemetry (1 Hz) -> {path.relative_to(REPO)}")

    def stop_telemetry(self):
        if self.telemetry and self.telemetry.poll() is None:
            self.telemetry.send_signal(signal.SIGTERM)
            try:
                self.telemetry.wait(10)
            except subprocess.TimeoutExpired:
                self.telemetry.kill()

    # ------------------------------------------------------------------------------------ stages
    def idle_baseline(self):
        done = [r for r in find(self.member, activity="idle_baseline", coursework_part=self.part)
                if r.get("run_status") in DONE]
        if done and not self.args.redo_idle:
            say(f"Idle baseline: already done ({done[-1]['experiment_id']}), skipped")
            return
        say(f"Idle baseline: {self.args.idle_seconds} s. Don't run anything else on the machine now.")
        time.sleep(0 if self.args.dry_run else 10)  # let the machine settle after start-up
        self.run("idle baseline", self.py("idle_baseline.py", "--seconds", self.args.idle_seconds,
                                          "--part", self.part, "--task", self.plan["task_name"],
                                          "--member", self.member,
                                          *self.supersede_args(activity="idle_baseline", coursework_part=self.part)))

    def features(self):
        meta = FEATURES.with_suffix(".json")
        if FEATURES.exists() and meta.exists():
            made_by = json.loads(meta.read_text()).get("run_logger_experiment_id") or ""
            ok = [r for r in find(self.member, experiment_id=made_by) if r.get("run_status") in DONE]
            if made_by.startswith(f"{self.member}_") and ok:
                say(f"Feature cache: reusing {FEATURES.name} made on this machine by {made_by} (no recomputation)")
                return
            backup = FEATURES.with_name(f"{FEATURES.stem}_not_from_{self.member}_{self.stamp}.npz")
            say(f"Feature cache was not made by a {self.member} run on this machine; moving it to {backup.name} "
                "and regenerating, so the extraction is inside this machine's reporting boundary")
            if not self.args.dry_run:
                FEATURES.rename(backup)
                meta.rename(backup.with_suffix(".json"))
        debug = [r for r in find(self.member, activity="feature_extraction", run_type="debug") if r.get("run_status") in DONE]
        if not debug:
            self.run("feature extraction debug (64 images)",
                     self.py("extract_image_features.py", "--limit", 64, "--log-run", "--member", self.member,
                             "--device", self.args.device,
                             *self.supersede_args(activity="feature_extraction", run_type="debug")))
        self.run("feature extraction (all images)",
                 self.py("extract_image_features.py", "--log-run", "--member", self.member, "--device", self.args.device,
                         *self.supersede_args(activity="feature_extraction", run_type="final")))

    def train(self, key, model_args, seed, run_type, extra=(), label=None):
        task_name = self.plan["task_name"]
        match = dict(activity="training", task=task_name, model=key, run_type=run_type)
        if key != "majority":
            match["seed"] = seed
        ok = [r for r in find(self.member, **match) if r.get("run_status") in DONE
              and (run_type != "debug" or (r.get("dataset_fraction") or 1) < 1)]
        if ok:
            print(f"  skip {label or key}: already done ({ok[-1]['experiment_id']})")
            return
        failed = [r for r in find(self.member, activity="training", task=task_name, model=key, run_type="failed")
                  if r.get("original_run_type") == run_type and (key == "majority" or r.get("seed") == seed)]
        failed += [r for r in find(self.member, **match) if r.get("run_status") in {"registered", "running"}]
        seed_args = [] if key == "majority" else ["--seed", seed]
        purpose = f"Part {self.part} {run_type}; {self.purpose_note}"
        self.run(f"train {label or key}" + ("" if key == "majority" else f" seed {seed}") + f" ({run_type})",
                 self.py("train.py", "--task", self.args.task, *model_args, *seed_args, "--run-type", run_type,
                         "--device", self.args.device, "--member", self.member, "--purpose", purpose, *extra,
                         *(self.rerun_args(failed) or self.supersede_args(**match))))

    def prepare(self):
        """Task-specific data preparation that needs the feature cache (Part C2: the event split). Deterministic,
        so re-running it reproduces the same files."""
        for label, script in self.plan.get("prepare", []):
            self.run(label, self.py(*script))

    def smoke_tests(self):
        say("GPU smoke tests (debug: 10% of training data, 2 epochs)")
        for key, model_args in self.plan["smoke"]:
            self.train(key, model_args, 0, "debug", ["--fraction", "0.1", "--max-epochs", "2"], f"{key} smoke test")

    def exploratory(self):
        runs = self.plan.get("exploratory", [])
        if not runs:
            return
        say("Exploratory runs (seed 0, validation only; never test-evaluated): intervention choice on this machine")
        for key, model_args in runs:
            self.train(key, model_args, 0, "exploratory", label=f"{key} exploratory")

    def final_training(self):
        say("Final training")
        if self.plan["majority"]:
            self.train("majority", ["--model", "majority"], None, "final")
        for seed in SEEDS:
            for key, model_args in self.plan["models"]:
                self.train(key, model_args, seed, "final")

    def evaluate_and_report(self):
        m, part, task = self.member, self.part, self.args.task
        self.run("median-validation selection, then test evaluation",
                 self.py("evaluate_final.py", "--task", task, "--member", m, "--device", self.args.device))
        self.run("experiment log and Tables 1-2", [sys.executable, "-m", "scripts.aggregate_runs"])
        self.run("results tables and figures", self.py("summarise.py", "--task", task, "--member", m))
        self.run("significance tests (from saved test predictions; no training)",
                 self.py("significance.py", "--task", task, "--member", m), required=False)
        for label, script in self.plan.get("analyses", []):
            self.run(label, self.py(*script, "--member", m), required=False)
        self.run("energy figures", self.py("energy_figures.py", "--part", part, "--member", m), required=False)
        self.run("scaling, dominance and machine consistency", self.py("env_report.py", "--part", part, "--member", m),
                 required=False)
        self.run("group report over all parts (totals, scaling, cross-part machine consistency)",
                 self.py("env_report.py", "--part", "all", "--member", m), required=False)
        self.run("teammates' runs (separate development table)", self.py("import_teammate_runs.py"), required=False)
        self.run("group boundary: UCL + superseded + teammates' runs (guidance 4.2 total)",
                 self.py("group_boundary.py", "--member", m), required=False)
        self.copy_checkpoints()

    def copy_checkpoints(self):
        selected = REPO / "results" / "summary" / self.args.task / "final" / "selected_runs.json"
        if self.args.dry_run or not selected.exists():
            return
        out = REPO / "checkpoints" / f"part{self.part}"
        out.mkdir(parents=True, exist_ok=True)
        for key, sel in json.loads(selected.read_text()).items():
            src = REPO / "logs" / "runs" / sel["experiment_id"] / "best.pt"
            if src.exists():
                shutil.copy2(src, out / f"{self.args.task}_{key}_{sel['experiment_id']}.pt")
        say(f"Selected (median-validation) checkpoints copied to {out.relative_to(REPO)}/")

    # ------------------------------------------------------------------------------------ main
    def __call__(self):
        say(f"Part {self.part} ({self.args.task}) pipeline, member prefix {self.member}, stamp {self.stamp}"
            + ("  [DRY RUN]" if self.args.dry_run else ""))
        self.preflight()
        self.snapshot("start")
        self.start_telemetry()
        try:
            if not self.args.skip_idle:
                self.idle_baseline()
            self.features()
            self.prepare()
            if not self.args.skip_smoke:
                self.smoke_tests()
            self.exploratory()
            self.final_training()
            self.evaluate_and_report()
        finally:
            if self.child and self.child.poll() is None:
                self.child.send_signal(signal.SIGINT)  # let the run logger record "interrupted"
                try:
                    self.child.wait(30)
                except subprocess.TimeoutExpired:
                    self.child.kill()
            self.stop_telemetry()
            self.snapshot("end")
            self.save_log()
        say(f"Part {self.part} finished. Results: results/summary/{self.args.task}/final/, "
            f"results/environment/part{self.part}/, logs/run_log.csv. "
            + ("Dry run: nothing was executed or written." if self.args.dry_run
               else f"Pipeline log: {self.pipeline_log.relative_to(REPO)}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=list(PLANS))
    parser.add_argument("--member", default=os.environ.get("CRISISMMD_MEMBER", "UCLGPU"),
                        help="experiment-ID prefix for every run on this machine (default UCLGPU)")
    parser.add_argument("--supersedes", default=None, metavar="OLD_MEMBER",
                        help="link every run to the matching finished run of this earlier execution (rerun_of)")
    parser.add_argument("--rerun-reason", default=("planned re-execution of the full pipeline after fixing the "
                        "environment-hash check, the feature-extraction setup/loop timing split and the wasted-compute "
                        "formula; this execution is the reported result"),
                        help="rerun_reason recorded with --supersedes")
    parser.add_argument("--device", default="cuda", help="cuda for real runs; cpu only to test the pipeline")
    parser.add_argument("--expect-gpu", default="4070 Ti SUPER", help="refuse to run on any other GPU model")
    parser.add_argument("--idle-seconds", type=int, default=120)
    parser.add_argument("--redo-idle", action="store_true", help="measure a new idle baseline even if one exists")
    parser.add_argument("--skip-idle", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--allow-other-gpu", action="store_true", help="continue if other processes use the GPU")
    parser.add_argument("--allow-env-drift", action="store_true",
                        help="continue even if installed packages differ from the lock file")
    parser.add_argument("--allow-dirty", action="store_true", help="continue with uncommitted code changes")
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and checks, run nothing")
    args = parser.parse_args()
    os.chdir(REPO)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        Pipeline(args)()
    except KeyboardInterrupt:
        say("Interrupted. Re-run the same command to continue where it stopped.")
        sys.exit(130)


if __name__ == "__main__":
    main()

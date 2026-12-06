#!/usr/bin/env python3
"""Sample GPU and CPU state once per second into a CSV, for the whole duration of a pipeline.

Why: the UCL runs are meant to be comparable because the machine stays constant. This log is the
evidence for it (clocks, temperature, power limit and throttling per run), and an independent
cross-check of CodeCarbon's GPU energy (integrated NVML power).

Columns (timestamps in UTC ISO 8601, so they line up with started_at/finished_at in the run records):
  time_utc, gpu_power_w, gpu_util_pct, gpu_mem_util_pct, gpu_mem_used_mb, gpu_temp_c,
  gpu_sm_clock_mhz, gpu_mem_clock_mhz, gpu_pstate, gpu_throttle_reasons, gpu_energy_counter_mj,
  cpu_util_pct, cpu_freq_mhz, ram_used_gb, gpu_processes

Usage (scripts/run_task.py starts and stops this automatically):
  python scripts/gpu_telemetry.py --out logs/telemetry/gpu_<stamp>.csv [--interval 1.0]
Stop with Ctrl-C or SIGTERM; rows are flushed every sample, so nothing is lost.
"""
import argparse
import csv
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

COLUMNS = ["time_utc", "gpu_power_w", "gpu_util_pct", "gpu_mem_util_pct", "gpu_mem_used_mb", "gpu_temp_c",
           "gpu_sm_clock_mhz", "gpu_mem_clock_mhz", "gpu_pstate", "gpu_throttle_reasons",
           "gpu_energy_counter_mj", "cpu_util_pct", "cpu_freq_mhz", "ram_used_gb", "gpu_processes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()

    import pynvml  # from nvidia-ml-py, installed with codecarbon
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_index)

    def safe(fn, *a):
        try:
            return fn(*a)
        except pynvml.NVMLError:
            return None

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    psutil.cpu_percent(None)  # prime the counter
    with args.out.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        next_tick = time.monotonic()
        try:
            while not stop["now"]:
                util = safe(pynvml.nvmlDeviceGetUtilizationRates, handle)
                mem = safe(pynvml.nvmlDeviceGetMemoryInfo, handle)
                power = safe(pynvml.nvmlDeviceGetPowerUsage, handle)
                procs = safe(pynvml.nvmlDeviceGetComputeRunningProcesses, handle) or []
                freq = psutil.cpu_freq()
                writer.writerow({
                    "time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "gpu_power_w": None if power is None else power / 1000,
                    "gpu_util_pct": None if util is None else util.gpu,
                    "gpu_mem_util_pct": None if util is None else util.memory,
                    "gpu_mem_used_mb": None if mem is None else round(mem.used / 2**20, 1),
                    "gpu_temp_c": safe(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU),
                    "gpu_sm_clock_mhz": safe(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM),
                    "gpu_mem_clock_mhz": safe(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM),
                    "gpu_pstate": safe(pynvml.nvmlDeviceGetPerformanceState, handle),
                    "gpu_throttle_reasons": safe(pynvml.nvmlDeviceGetCurrentClocksEventReasons, handle),
                    "gpu_energy_counter_mj": safe(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle),
                    "cpu_util_pct": psutil.cpu_percent(None),
                    "cpu_freq_mhz": round(freq.current, 1) if freq else None,
                    "ram_used_gb": round(psutil.virtual_memory().used / 2**30, 2),
                    "gpu_processes": len(procs),
                })
                stream.flush()
                next_tick += args.interval
                time.sleep(max(0.0, next_tick - time.monotonic()))
        except KeyboardInterrupt:
            pass
    pynvml.nvmlShutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Prefill and decode speed with llama-bench, on the CPU alone and with full Metal offload.

The CPU runs pass `-dev none -nopo 1` as well as `-ngl 0`. Without those flags llama.cpp still
sends large prompt batches to the GPU even with zero offloaded layers, and the "CPU" prefill
number would quietly include the GPU.

Every run loads the weights fully into memory (`-lm none`) instead of memory-mapping the file.
With mmap, the FP16 CPU run kept faulting pages back in from disk (13 million page faults,
0.13 tok/s decode in a check run, against 2.6 tok/s fully loaded), so it measured the SSD.
"""

from __future__ import annotations

import json
import subprocess
import time

import pandas as pd

from . import config as C

PROMPTS = "128,512,2048"
GEN = "128"
REPS = 5

BACKENDS = {
    "cpu": ["-ngl", "0", "-dev", "none", "-nopo", "1", "-lm", "none"],
    "metal": ["-ngl", "99", "-lm", "none"],
}


def raw_path(level: str, backend: str):
    return C.RAW_RESULTS / "bench" / f"{level}_{backend}.json"


def run_one(level: str, backend: str, threads: int = C.THREADS, reps: int = REPS) -> list[dict]:
    args = ["llama-bench", "-m", str(C.model_path(level)), "-p", PROMPTS, "-n", GEN,
            "-t", str(threads), "-r", str(reps), "-o", "json", *BACKENDS[backend]]
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    rows = json.loads(out.stdout)
    for r in rows:  # keep machine specific absolute paths out of the saved results
        r["model_filename"] = f"models/{C.model_path(level).name}"
    return rows


def _idle_pct() -> float:
    """CPU idle share over one second, from `top`. Used to wait for a quiet machine."""
    out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True).stdout
    line = [ln for ln in out.splitlines() if ln.startswith("CPU usage")][-1]
    return float(line.split(",")[-1].split("%")[0])


def _conditions() -> dict:
    """System load average, idle share and power source, recorded around each run."""
    load = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout.split()
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return {"load_1min": float(load[1]), "idle_pct": _idle_pct(), "on_ac_power": "AC Power" in power}


def _wait_until_quiet(min_idle: float = 95.0, patience_s: int = 600) -> dict:
    """Wait (up to patience_s) for the CPU to be nearly idle, and refuse to run on battery."""
    waited = 0
    while True:
        cond = _conditions()
        if not cond["on_ac_power"]:
            raise RuntimeError("on battery: plug in before running the speed benchmark")
        if cond["idle_pct"] >= min_idle or waited >= patience_s:
            return {**cond, "waited_s": waited}
        time.sleep(15)
        waited += 15


def run_all(force: bool = False, cooldown_s: int = 60) -> None:
    """Run every level and backend, with a pause between runs so heat from one run does not carry over."""
    for level in C.LEVELS:
        for backend in BACKENDS:
            path = raw_path(level, backend)
            if path.exists() and not force:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            time.sleep(cooldown_s)
            before = _wait_until_quiet()
            rows = run_one(level, backend)
            path.write_text(json.dumps(rows, indent=2) + "\n")
            with open(path.parent / "conditions.jsonl", "a") as f:
                f.write(json.dumps({"level": level, "backend": backend, "start": before,
                                    "end": _conditions(), "cooldown_s": cooldown_s}) + "\n")
            print(f"{level} {backend}: done", flush=True)


def parse(rows: list[dict], level: str, backend: str) -> list[dict]:
    """One record per test: pp128/pp512/pp2048 for prefill, tg128 for decode."""
    out = []
    for r in rows:
        if r["n_prompt"] and not r["n_gen"]:
            test = f"pp{r['n_prompt']}"
        elif r["n_gen"] and not r["n_prompt"]:
            test = f"tg{r['n_gen']}"
        else:
            test = f"pp{r['n_prompt']}+tg{r['n_gen']}"
        samples = r.get("samples_ts") or []
        out.append({
            "level": level, "backend": backend, "test": test,
            "threads": r["n_threads"], "n_gpu_layers": r["n_gpu_layers"],
            "tok_s_mean": r["avg_ts"], "tok_s_sd": r["stddev_ts"], "reps": len(samples),
            "build_commit": r.get("build_commit"),
        })
    return out


def load_all() -> pd.DataFrame:
    recs = []
    for level in C.LEVELS:
        for backend in BACKENDS:
            path = raw_path(level, backend)
            if path.exists():
                recs += parse(json.loads(path.read_text()), level, backend)
    return pd.DataFrame(recs)

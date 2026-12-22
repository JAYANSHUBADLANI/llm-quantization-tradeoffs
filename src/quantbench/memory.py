"""Peak memory while generating, read from macOS `/usr/bin/time -l`.

One llama-completion run per level and backend: a fixed ~500-token prompt, then 128 forced new
tokens, with the weights fully loaded (`-lm none`) as in the speed runs. `time -l` reports the maximum
resident set size and the peak memory footprint (the figure Activity Monitor calls Memory), both
in bytes.
"""

from __future__ import annotations

import json
import re
import subprocess

from . import config as C

PROMPT = ("The history of computing is long and varied. " * 60).strip()

_RSS = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.MULTILINE)
_FOOT = re.compile(r"^\s*(\d+)\s+peak memory footprint", re.MULTILINE)


def parse_time_l(stderr: str) -> dict:
    rss = _RSS.search(stderr)
    foot = _FOOT.search(stderr)
    return {
        "max_rss_bytes": int(rss.group(1)) if rss else None,
        "peak_footprint_bytes": int(foot.group(1)) if foot else None,
    }


def measure(level: str, backend: str) -> dict:
    args = ["/usr/bin/time", "-l", "llama-completion", "-m", str(C.model_path(level)),
            "-no-cnv", "-p", PROMPT, "-n", "128", "--ignore-eos", "-c", "4096",
            "-t", str(C.THREADS), "--temp", "0", "--no-warmup", "-lm", "none"]
    if backend == "cpu":
        args += ["-ngl", "0", "-dev", "none"]
    else:
        args += ["-ngl", "99"]
    out = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    return {"level": level, "backend": backend, **parse_time_l(out.stderr)}


def measure_all() -> None:
    rows = [measure(level, backend) for level in C.LEVELS for backend in ("metal", "cpu")]
    for r in rows:
        print(r)
    C.RAW_RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RAW_RESULTS / "memory.json").write_text(json.dumps(rows, indent=2) + "\n")

"""Command line: `PYTHONPATH=src python -m quantbench <step>`."""

from __future__ import annotations

import argparse

from . import config as C


def main() -> None:
    p = argparse.ArgumentParser(prog="quantbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-data", help="download WikiText-2, MMLU and GSM8K and draw the samples")
    sub.add_parser("fetch-model", help="download the FP16 GGUF and merge its two shards")
    sub.add_parser("quantize", help="make Q8_0 down to Q2_K from the FP16 file")
    sub.add_parser("bench", help="llama-bench prefill and decode speed, CPU and Metal")
    sub.add_parser("memory", help="peak memory while generating, per level and backend")
    sub.add_parser("perplexity", help="WikiText-2 perplexity and KL divergence from FP16")
    t = sub.add_parser("tasks", help="answer MMLU and GSM8K with each level")
    t.add_argument("--levels", nargs="+", default=C.LEVELS)
    t.add_argument("--tasks", nargs="+", default=["mmlu", "gsm8k"])
    t.add_argument("--run", type=int, default=1)
    t.add_argument("--limit", type=int, default=None)
    sub.add_parser("report", help="write tables and figures into results/")
    args = p.parse_args()

    if args.cmd == "fetch-data":
        from .fetch import main as f
        f()
    elif args.cmd == "fetch-model":
        from .fetch import fetch_model
        fetch_model()
    elif args.cmd == "quantize":
        from .quantize import quantize_all
        quantize_all()
    elif args.cmd == "bench":
        from .bench import run_all
        run_all()
    elif args.cmd == "memory":
        from .memory import measure_all
        measure_all()
    elif args.cmd == "perplexity":
        from .perplexity import run_all
        run_all()
    elif args.cmd == "tasks":
        from .run_tasks import run_level
        for level in args.levels:
            run_level(level, args.tasks, run=args.run, limit=args.limit)
    elif args.cmd == "report":
        from .report import main as r
        r()


if __name__ == "__main__":
    main()

"""Answer every sampled question with every quantization level through llama-server.

Each answer is appended to a JSONL file as soon as it arrives, keyed by question id, so an
interrupted run picks up where it stopped instead of starting again from zero.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import requests

from . import config as C
from . import tasks as T

PORT = 8089
URL = f"http://127.0.0.1:{PORT}"
CTX = 4096


def load_questions(task: str) -> list[dict]:
    path = C.DATA / f"{task}_sample.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Server:
    """A single-slot llama-server with every layer on the GPU."""

    def __init__(self, level: str):
        self.level = level
        self.proc = None

    def __enter__(self):
        C.CACHE.mkdir(exist_ok=True)
        log = open(C.CACHE / f"server_{self.level}.log", "w")
        self.proc = subprocess.Popen(
            [
                "llama-server", "-m", str(C.model_path(self.level)),
                "-ngl", "99", "-c", str(CTX), "-np", "1", "-t", str(C.THREADS),
                "--port", str(PORT), "--host", "127.0.0.1", "--no-webui",
            ],
            stdout=log, stderr=subprocess.STDOUT,
        )
        for _ in range(240):
            try:
                if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                    return self
            except requests.ConnectionError:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see cache/server_{self.level}.log")
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def ask(prompt: str, max_tokens: int) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "seed": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    out = r.json()
    return {
        "reply": out["choices"][0]["message"]["content"],
        "finish_reason": out["choices"][0].get("finish_reason"),
        "completion_tokens": out.get("usage", {}).get("completion_tokens"),
        "wall_s": round(time.perf_counter() - t0, 4),
        "timings": out.get("timings", {}),
    }


TASKS = {
    "mmlu": (T.mmlu_prompt, T.score_mmlu, T.MMLU_MAX_TOKENS),
    "gsm8k": (T.gsm8k_prompt, T.score_gsm8k, T.GSM8K_MAX_TOKENS),
}


def answers_path(task: str, level: str, run: int) -> Path:
    return C.RAW_RESULTS / "answers" / f"{task}_{level}_run{run}.jsonl"


def run_level(level: str, task_names: list[str], run: int = 1, limit: int | None = None) -> None:
    pending = {}
    for task in task_names:
        path = answers_path(task, level, run)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if path.exists():
            good = []
            for line in path.read_text().splitlines():
                try:
                    good.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a line cut short by a power loss is asked again
            path.write_text("".join(json.dumps(r) + "\n" for r in good))
            done = {r["qid"] for r in good}
        qs = load_questions(task)[:limit] if limit else load_questions(task)
        todo = [q for q in qs if q["qid"] not in done]
        if todo:
            pending[task] = (path, todo)
    if not pending:
        print(f"{level} run{run}: nothing to do")
        return
    with Server(level):
        for task, (path, todo) in pending.items():
            make_prompt, score, max_tokens = TASKS[task]
            t0 = time.perf_counter()
            with open(path, "a") as f:
                for i, q in enumerate(todo, 1):
                    res = ask(make_prompt(q), max_tokens)
                    pred, ok = score(q, res["reply"])
                    rec = {"qid": q["qid"], "level": level, "run": run, "pred": pred, "correct": bool(ok), **res}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    if i % 50 == 0:
                        print(f"  {level} {task} run{run}: {i}/{len(todo)}", flush=True)
            el = time.perf_counter() - t0
            print(f"{level} {task} run{run}: {len(todo)} answered in {el:.1f} s ({el / len(todo):.2f} s each)", flush=True)

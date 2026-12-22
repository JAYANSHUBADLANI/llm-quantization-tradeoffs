"""Download the FP16 model and the three public datasets, and draw the fixed question samples."""

from __future__ import annotations

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import requests

from . import config as C


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    tmp.rename(dest)


def fetch_model() -> None:
    """Download the two FP16 shards from the official Qwen repo and merge them into one file."""
    C.MODELS.mkdir(exist_ok=True)
    merged = C.model_path("F16")
    if not merged.exists():
        for part in C.F16_PARTS:
            _download(f"https://huggingface.co/{C.MODEL_REPO}/resolve/main/{part}", C.MODELS / part)
        subprocess.run(
            ["llama-gguf-split", "--merge", str(C.MODELS / C.F16_PARTS[0]), str(merged)],
            check=True, stdout=subprocess.DEVNULL,
        )
        for part in C.F16_PARTS:  # the merged file holds the same tensors
            (C.MODELS / part).unlink()
    print(f"F16 ready: {merged.name} ({merged.stat().st_size / 1e9:.2f} GB)")


def fetch_data() -> dict:
    C.RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in C.DATASETS.items():
        dest = C.RAW / f"{name}.parquet"
        _download(url, dest)
        manifest[name] = {"url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size}
    return manifest


def wikitext_raw() -> None:
    """Rebuild wiki.test.raw by joining the parquet rows, which keep their own newlines."""
    df = pd.read_parquet(C.RAW / "wikitext2_test.parquet")
    (C.DATA / "wiki.test.raw").write_text("".join(df["text"].tolist()), encoding="utf-8")


def draw_samples() -> dict:
    rng = np.random.default_rng(C.SEED)
    mmlu = pd.read_parquet(C.RAW / "mmlu_test.parquet").reset_index(drop=True)
    idx = np.sort(rng.choice(len(mmlu), size=C.MMLU_N, replace=False))
    m = mmlu.iloc[idx].copy()
    m["qid"] = [f"mmlu-{i}" for i in idx]
    m["choices"] = m["choices"].map(list)
    m[["qid", "subject", "question", "choices", "answer"]].to_json(
        C.DATA / "mmlu_sample.jsonl", orient="records", lines=True
    )

    gsm = pd.read_parquet(C.RAW / "gsm8k_test.parquet").reset_index(drop=True)
    gidx = np.sort(rng.choice(len(gsm), size=C.GSM8K_N, replace=False))
    g = gsm.iloc[gidx].copy()
    g["qid"] = [f"gsm8k-{i}" for i in gidx]
    g["answer_number"] = g["answer"].str.split("####").str[-1].str.strip().str.replace(",", "")
    g[["qid", "question", "answer_number"]].to_json(
        C.DATA / "gsm8k_sample.jsonl", orient="records", lines=True
    )
    return {
        "seed": C.SEED,
        "mmlu": {"population": len(mmlu), "n": len(m), "subjects": int(m["subject"].nunique())},
        "gsm8k": {"population": len(gsm), "n": len(g)},
    }


def main() -> None:
    manifest = {"datasets": fetch_data()}
    wikitext_raw()
    manifest["samples"] = draw_samples()
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

"""Fixed settings for the whole study: paths, quantization levels, seeds and sample sizes."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
RAW_RESULTS = RESULTS / "raw"
FIGURES = RESULTS / "figures"
CACHE = ROOT / "cache"

MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
F16_PARTS = [
    "qwen2.5-3b-instruct-fp16-00001-of-00002.gguf",
    "qwen2.5-3b-instruct-fp16-00002-of-00002.gguf",
]
F16_MERGED = "qwen2.5-3b-instruct-f16.gguf"

# Reference first, then from the highest bit width down.
LEVELS = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
REFERENCE = "F16"

DATASETS = {
    "wikitext2_test": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/test/0.parquet",
    "mmlu_test": "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/test/0.parquet",
    "gsm8k_test": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
}

SEED = 20261204
MMLU_N = 500
GSM8K_N = 250

# Perplexity and KL settings.
PPL_CTX = 512
KL_CHUNKS = 50

THREADS = 4  # the M5 has 4 performance cores


def model_path(level: str) -> Path:
    if level == "F16":
        return MODELS / F16_MERGED
    return MODELS / f"qwen2.5-3b-instruct-{level.lower()}.gguf"

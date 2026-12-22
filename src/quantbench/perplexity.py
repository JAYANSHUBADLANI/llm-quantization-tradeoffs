"""WikiText-2 perplexity for every level, and KL divergence from the FP16 reference.

Perplexity runs on the whole test text at a 512-token context. KL divergence needs the
reference model's full next-token distribution saved to disk, which for Qwen2.5's ~152k-token
vocabulary is about 80 MB per 512-token chunk, so KL runs on the first KL_CHUNKS chunks only.
Every level's perplexity on that same subset is reported next to its KL.
"""

from __future__ import annotations

import json
import re
import subprocess

from . import config as C

WIKI = C.DATA / "wiki.test.raw"
KL_BASE = C.CACHE / "f16_kl_base.bin"


def _run(args: list[str], log_name: str) -> str:
    out = subprocess.run(args, capture_output=True, text=True)
    text = out.stdout + out.stderr
    log_dir = C.RAW_RESULTS / "perplexity"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / log_name).write_text(_strip_paths(text))
    if out.returncode != 0:
        raise RuntimeError(text[-2000:])
    return text


def _strip_paths(text: str) -> str:
    """Keep saved logs free of local absolute paths."""
    return text.replace(str(C.ROOT) + "/", "")


def _common(level: str) -> list[str]:
    return ["llama-perplexity", "-m", str(C.model_path(level)), "-f", str(WIKI),
            "-c", str(C.PPL_CTX), "-ngl", "99", "-t", str(C.THREADS)]


def run_full(level: str) -> None:
    if (C.RAW_RESULTS / "perplexity" / f"ppl_full_{level}.log").exists():
        return
    _run(_common(level), f"ppl_full_{level}.log")
    print(f"{level}: full perplexity done", flush=True)


def run_kl_base() -> None:
    C.CACHE.mkdir(exist_ok=True)
    if KL_BASE.exists():
        return
    _run(_common(C.REFERENCE) + ["--chunks", str(C.KL_CHUNKS), "--kl-divergence-base", str(KL_BASE)],
         "kl_base_F16.log")


def run_kl(level: str) -> None:
    if (C.RAW_RESULTS / "perplexity" / f"kl_{level}.log").exists():
        return
    _run(_common(level) + ["--chunks", str(C.KL_CHUNKS), "--kl-divergence-base", str(KL_BASE),
                           "--kl-divergence"], f"kl_{level}.log")
    print(f"{level}: KL done", flush=True)


def run_all() -> None:
    for level in C.LEVELS:
        run_full(level)
    run_kl_base()
    for level in C.LEVELS:
        if level != C.REFERENCE:
            run_kl(level)


_FINAL = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def parse_ppl(text: str) -> dict:
    m = _FINAL.search(text)
    if not m:
        raise ValueError("no final perplexity estimate in log")
    return {"ppl": float(m.group(1)), "ppl_se": float(m.group(2))}


def _grab(text: str, label: str) -> tuple[float, float | None]:
    m = re.search(rf"^{re.escape(label)}\s*:\s*(-?[\d.]+)(?:\s*±\s*([\d.]+))?", text, re.MULTILINE)
    if not m:
        raise ValueError(f"missing '{label}' in KL log")
    return float(m.group(1)), float(m.group(2)) if m.group(2) else None


def parse_kl(text: str) -> dict:
    """Read the summary block llama-perplexity prints after --kl-divergence."""
    ppl_q, ppl_q_se = _grab(text, "Mean PPL(Q)")
    ppl_base, _ = _grab(text, "Mean PPL(base)")
    kld, kld_se = _grab(text, "Mean    KLD")
    p99, _ = _grab(text, "99.0%   KLD")
    top1, top1_se = _grab(text, "Same top p")
    return {
        "ppl_subset": ppl_q, "ppl_subset_se": ppl_q_se, "ppl_subset_base": ppl_base,
        "kld_mean": kld, "kld_mean_se": kld_se, "kld_p99": p99,
        "same_top_pct": top1, "same_top_pct_se": top1_se,
    }


def load_all() -> list[dict]:
    d = C.RAW_RESULTS / "perplexity"
    rows = []
    for level in C.LEVELS:
        row = {"level": level}
        full = d / f"ppl_full_{level}.log"
        if full.exists():
            row.update(parse_ppl(full.read_text()))
        kl = d / f"kl_{level}.log"
        if kl.exists():
            row.update(parse_kl(kl.read_text()))
        elif level == C.REFERENCE and (d / "kl_base_F16.log").exists():
            base = parse_ppl((d / "kl_base_F16.log").read_text())
            row.update({"ppl_subset": base["ppl"], "ppl_subset_se": base["ppl_se"], "kld_mean": 0.0,
                        "kld_p99": 0.0, "same_top_pct": 100.0})
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(load_all(), indent=2))

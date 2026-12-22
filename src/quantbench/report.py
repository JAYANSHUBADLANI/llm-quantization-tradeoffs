"""Build every summary table and figure in results/ from the raw run outputs."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import bench
from . import config as C
from . import perplexity
from . import stats as S
from .run_tasks import answers_path, load_questions

TASK_NAMES = ["mmlu", "gsm8k"]
GB = 1e9


def _answers(task: str, level: str, run: int = 1) -> pd.DataFrame:
    path = answers_path(task, level, run)
    # Plain json keeps extracted answers as text ("10", not 10.0).
    df = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
    order = [q["qid"] for q in load_questions(task)]
    df = df.drop_duplicates("qid", keep="last").set_index("qid")
    missing = set(order) - set(df.index)
    if missing:
        raise ValueError(f"{task} {level} run{run}: {len(missing)} questions unanswered")
    return df.loc[order]


def size_table() -> pd.DataFrame:
    sizes = json.loads((C.RAW_RESULTS / "model_sizes.json").read_text())
    bench_rows = json.loads(bench.raw_path("F16", "metal").read_text())
    n_params = bench_rows[0]["model_n_params"]
    mem = pd.DataFrame(json.loads((C.RAW_RESULTS / "memory.json").read_text()))
    rows = []
    for level in C.LEVELS:
        m = mem[mem.level == level].set_index("backend")
        rows.append({
            "level": level,
            "size_gb": sizes[level] / GB,
            "bits_per_weight": sizes[level] * 8 / n_params,
            "peak_mem_metal_gb": m.loc["metal", "peak_footprint_bytes"] / GB,
            "peak_mem_cpu_gb": m.loc["cpu", "peak_footprint_bytes"] / GB,
            "max_rss_metal_gb": m.loc["metal", "max_rss_bytes"] / GB,
            "max_rss_cpu_gb": m.loc["cpu", "max_rss_bytes"] / GB,
        })
    return pd.DataFrame(rows), n_params


def speed_table() -> pd.DataFrame:
    df = bench.load_all()
    wide = df.pivot_table(index="level", columns=["backend", "test"], values=["tok_s_mean", "tok_s_sd"])
    out = pd.DataFrame(index=C.LEVELS)
    for backend in ("cpu", "metal"):
        for test in ("pp128", "pp512", "pp2048", "tg128"):
            out[f"{backend}_{test}"] = wide[("tok_s_mean", backend, test)]
            out[f"{backend}_{test}_sd"] = wide[("tok_s_sd", backend, test)]
    out.index.name = "level"
    return out.reset_index()


def accuracy_tables():
    acc_rows, test_rows = [], []
    for task in TASK_NAMES:
        ans = {lvl: _answers(task, lvl) for lvl in C.LEVELS}
        ref = ans[C.REFERENCE]
        for lvl in C.LEVELS:
            c = ans[lvl]["correct"].astype(int).to_numpy()
            lo, hi = S.bootstrap_ci(c, seed=C.SEED)
            acc_rows.append({
                "task": task, "level": lvl, "n": len(c), "accuracy": c.mean(), "ci_low": lo, "ci_high": hi,
                "agree_with_f16": S.agreement(ans[lvl]["pred"], ref["pred"]),
                "unreadable": int(ans[lvl]["pred"].isna().sum()),
                "hit_token_limit": int((ans[lvl]["finish_reason"] == "length").sum()),
                "mean_wall_s": ans[lvl]["wall_s"].mean(),
            })
        for base in (C.REFERENCE, "Q8_0"):
            b = ans[base]["correct"].astype(int).to_numpy()
            for lvl in C.LEVELS:
                if lvl == base or (base == "Q8_0" and lvl == C.REFERENCE):
                    continue
                a = ans[lvl]["correct"].astype(int).to_numpy()
                only_base, only_level = S.discordant(b, a)[1], S.discordant(b, a)[0]
                dlo, dhi = S.bootstrap_diff_ci(a, b, seed=C.SEED)
                test_rows.append({
                    "task": task, "level": lvl, "versus": base, "diff": a.mean() - b.mean(),
                    "diff_ci_low": dlo, "diff_ci_high": dhi,
                    "only_versus_right": only_base, "only_level_right": only_level,
                    "p_mcnemar": S.mcnemar_exact(a, b),
                })
    tests = pd.DataFrame(test_rows)
    tests["p_holm"] = S.holm(tests["p_mcnemar"].tolist())
    return pd.DataFrame(acc_rows), tests


def rerun_check() -> list[dict]:
    rows = []
    for task in TASK_NAMES:
        p2 = answers_path(task, "Q4_K_M", 2)
        if not p2.exists():
            continue
        a, b = _answers(task, "Q4_K_M", 1), _answers(task, "Q4_K_M", 2)
        rows.append({
            "task": task, "n": len(a),
            "reply_text_changed": int((a["reply"] != b["reply"]).sum()),
            "extracted_answer_changed": int((a["pred"].fillna("") != b["pred"].fillna("")).sum()),
            "correctness_changed": int((a["correct"] != b["correct"]).sum()),
            "accuracy_run1": a["correct"].mean(), "accuracy_run2": b["correct"].mean(),
        })
    return rows


FAILURE_PICKS = {"mmlu": 7, "gsm8k": 8}


def failure_sample() -> list[dict]:
    """15 questions the FP16 reference gets right and Q2_K gets wrong (7 MMLU, 8 GSM8K), drawn with the seed."""
    out = []
    for task in TASK_NAMES:
        n = FAILURE_PICKS[task]
        ref, low = _answers(task, C.REFERENCE), _answers(task, "Q2_K")
        mask = ref["correct"] & ~low["correct"]
        qids = list(ref.index[mask])
        rng = np.random.default_rng(C.SEED)
        pick = sorted(rng.choice(len(qids), size=min(n, len(qids)), replace=False)) if qids else []
        qs = {q["qid"]: q for q in load_questions(task)}
        for i in pick:
            qid = qids[i]
            out.append({"task": task, "qid": qid, "question": qs[qid]["question"],
                        "gold": qs[qid].get("answer_number", qs[qid].get("answer")),
                        "f16_reply": ref.loc[qid, "reply"], "q2k_reply": low.loc[qid, "reply"],
                        "q2k_pred": low.loc[qid, "pred"], "q2k_hit_limit": low.loc[qid, "finish_reason"] == "length"})
        out.append({"task": task, "pool_size": len(qids)})
    return out


LABEL_OFFSETS = {"F16": (6, -10), "Q8_0": (6, 4), "Q6_K": (6, -10), "Q5_K_M": (6, 4),
                 "Q4_K_M": (6, -10), "Q3_K_M": (6, 4), "Q2_K": (6, -10)}


def figures(sizes: pd.DataFrame, speed: pd.DataFrame, acc: pd.DataFrame) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    sz = sizes.set_index("level")["size_gb"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task, title in zip(axes, TASK_NAMES, ["MMLU (500 questions)", "GSM8K (250 questions)"]):
        d = acc[acc.task == task].set_index("level").loc[C.LEVELS]
        x = sz.loc[C.LEVELS].to_numpy()
        y = d["accuracy"].to_numpy() * 100
        err = np.vstack([y - d["ci_low"] * 100, d["ci_high"] * 100 - y])
        ax.errorbar(x, y, yerr=err, fmt="o-", color="#2b6cb0", ecolor="#90a4c0", capsize=4)
        for lvl, xi, yi in zip(C.LEVELS, x, y):
            ax.annotate(lvl, (xi, yi), textcoords="offset points", xytext=LABEL_OFFSETS[lvl], fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Model file size (GB)")
        ax.set_ylabel("Accuracy (%) with 95% bootstrap interval")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "accuracy_vs_size.png", dpi=150)
    plt.close(fig)

    sp = speed.set_index("level").loc[C.LEVELS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title in zip(axes, ["tg128", "pp512"], ["Decode: 128 new tokens", "Prefill: 512-token prompt"]):
        for backend, color in (("metal", "#c05621"), ("cpu", "#2f855a")):
            y = sp[f"{backend}_{col}"].to_numpy()
            e = sp[f"{backend}_{col}_sd"].to_numpy()
            ax.errorbar(sz.loc[C.LEVELS], y, yerr=e, fmt="o-", color=color, capsize=3,
                        label="Metal (all layers on GPU)" if backend == "metal" else f"CPU only, {C.THREADS} threads")
            if backend == "metal":
                for lvl, xi, yi in zip(C.LEVELS, sz.loc[C.LEVELS], y):
                    # The prefill points sit almost on top of each other, so label only the ends there.
                    if col == "tg128" or lvl in ("F16", "Q2_K"):
                        ax.annotate(lvl, (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Model file size (GB)")
        ax.set_ylabel("Tokens per second (mean, sd bars)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "speed_vs_size.png", dpi=150)
    plt.close(fig)


def claims(sizes, speed, acc, tests, ppl) -> dict:
    t = tests.set_index(["task", "level", "versus"])
    c1 = {task: {"diff": float(t.loc[(task, "Q4_K_M", "Q8_0"), "diff"]),
                 "ci": [float(t.loc[(task, "Q4_K_M", "Q8_0"), "diff_ci_low"]),
                        float(t.loc[(task, "Q4_K_M", "Q8_0"), "diff_ci_high"])],
                 "p_holm": float(t.loc[(task, "Q4_K_M", "Q8_0"), "p_holm"])} for task in TASK_NAMES}
    a = acc.set_index(["task", "level"])["accuracy"]
    steps = {task: {f"{hi}->{lo}": float(a[(task, lo)] - a[(task, hi)])
                    for hi, lo in zip(C.LEVELS[:-1], C.LEVELS[1:])} for task in TASK_NAMES}
    k = ppl.set_index("level")["kld_mean"]
    kl_steps = {f"{hi}->{lo}": float(k[lo] - k[hi]) for hi, lo in zip(C.LEVELS[:-1], C.LEVELS[1:])}
    sp = speed.set_index("level")
    ratio = {}
    for backend in ("cpu", "metal"):
        ratio[backend] = {
            "decode_q4_over_f16": float(sp.loc["Q4_K_M", f"{backend}_tg128"] / sp.loc["F16", f"{backend}_tg128"]),
            "prefill512_q4_over_f16": float(sp.loc["Q4_K_M", f"{backend}_pp512"] / sp.loc["F16", f"{backend}_pp512"]),
        }
    offload = {lvl: {"prefill512_metal_over_cpu": float(sp.loc[lvl, "metal_pp512"] / sp.loc[lvl, "cpu_pp512"]),
                     "decode_metal_over_cpu": float(sp.loc[lvl, "metal_tg128"] / sp.loc[lvl, "cpu_tg128"])}
               for lvl in C.LEVELS}
    return {"claim1_q4_vs_q8": c1, "claim2_accuracy_steps": steps, "claim2_kld_steps": kl_steps,
            "claim3_quant_speedup": ratio, "claim3_offload_speedup": offload}


def main() -> None:
    sizes, n_params = size_table()
    speed = speed_table()
    ppl = pd.DataFrame(perplexity.load_all())
    acc, tests = accuracy_tables()
    rerun = rerun_check()
    fails = failure_sample()

    sizes.to_csv(C.RESULTS / "size_memory.csv", index=False, float_format="%.4f")
    speed.to_csv(C.RESULTS / "speed.csv", index=False, float_format="%.2f")
    ppl.to_csv(C.RESULTS / "perplexity_kl.csv", index=False, float_format="%.5f")
    acc.to_csv(C.RESULTS / "accuracy.csv", index=False, float_format="%.4f")
    tests.to_csv(C.RESULTS / "mcnemar.csv", index=False, float_format="%.5g")
    (C.RESULTS / "rerun_check.json").write_text(json.dumps(rerun, indent=2) + "\n")
    (C.RESULTS / "f16_right_q2k_wrong.json").write_text(json.dumps(fails, indent=2, default=str) + "\n")
    summary = {"n_params": n_params, "claims": claims(sizes, speed, acc, tests, ppl)}
    (C.RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figures(sizes, speed, acc)
    print(json.dumps(summary, indent=2))

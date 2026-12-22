"""Parsing of saved llama.cpp output. The fixtures are excerpts from my own runs."""

import json
from pathlib import Path

import pytest

from quantbench import bench, memory, perplexity

FIX = Path(__file__).parent / "fixtures"


def test_parse_final_perplexity():
    out = perplexity.parse_ppl((FIX / "ppl_final_F16.txt").read_text())
    assert out == {"ppl": 9.0618, "ppl_se": 0.0642}


def test_parse_ppl_missing_raises():
    with pytest.raises(ValueError):
        perplexity.parse_ppl("no estimate here")


def test_parse_kl_summary():
    out = perplexity.parse_kl((FIX / "kl_summary_Q8_0.txt").read_text())
    assert out["ppl_subset"] == pytest.approx(8.359228)
    assert out["ppl_subset_se"] == pytest.approx(0.197660)
    assert out["ppl_subset_base"] == pytest.approx(8.332227)
    assert out["kld_mean"] == pytest.approx(0.000367)
    assert out["kld_mean_se"] == pytest.approx(0.000007)
    assert out["kld_p99"] == pytest.approx(0.002728)
    assert out["same_top_pct"] == pytest.approx(98.973)


def test_parse_llama_bench_json():
    rows = json.loads((FIX / "llama_bench_Q4_K_M_metal.json").read_text())
    out = bench.parse(rows, "Q4_K_M", "metal")
    tests = [r["test"] for r in out]
    assert tests == ["pp128", "pp512", "pp2048", "tg128"]
    for r in out:
        assert r["tok_s_mean"] > 0 and r["tok_s_sd"] >= 0
        assert r["reps"] == 5
        assert r["n_gpu_layers"] == 99


def test_parse_time_l():
    text = (
        "        2.81 real         1.10 user         0.52 sys\n"
        "          2335916032  maximum resident set size\n"
        "                   0  average shared memory size\n"
        "          2454872128  peak memory footprint\n"
    )
    assert memory.parse_time_l(text) == {"max_rss_bytes": 2335916032, "peak_footprint_bytes": 2454872128}


def test_parse_time_l_missing_fields():
    assert memory.parse_time_l("") == {"max_rss_bytes": None, "peak_footprint_bytes": None}

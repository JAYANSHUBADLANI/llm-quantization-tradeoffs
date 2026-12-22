import pytest

from quantbench import stats as S


def test_accuracy():
    assert S.accuracy([1, 0, 1, 1]) == 0.75


def test_discordant_counts():
    a = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1]
    b = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    # only b right: index 6 -> 1; only a right: indexes 0-4 -> 5
    assert S.discordant(a, b) == (1, 5)


def test_mcnemar_exact_hand_value():
    a = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1]
    b = [0, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    # n = 6 discordant, k = 1: p = 2 * (C(6,0) + C(6,1)) / 2^6 = 2 * 7 / 64
    assert S.mcnemar_exact(a, b) == pytest.approx(14 / 64)


def test_mcnemar_no_discordant_is_one():
    assert S.mcnemar_exact([1, 0, 1], [1, 0, 1]) == 1.0


def test_mcnemar_balanced_capped_at_one():
    assert S.mcnemar_exact([1, 0], [0, 1]) == 1.0


def test_holm_hand_values():
    # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> raised to 0.06
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    x = [1] * 70 + [0] * 30
    lo, hi = S.bootstrap_ci(x, n_boot=2000, seed=1)
    assert lo < 0.7 < hi
    assert (lo, hi) == S.bootstrap_ci(x, n_boot=2000, seed=1)
    assert S.bootstrap_ci([1] * 10, n_boot=500) == (1.0, 1.0)


def test_bootstrap_diff_ci_identical_is_zero():
    x = [1, 0, 1, 1, 0]
    assert S.bootstrap_diff_ci(x, x, n_boot=500) == (0.0, 0.0)


def test_agreement():
    assert S.agreement(["A", "B", None, "C"], ["A", "C", None, "C"]) == 0.75

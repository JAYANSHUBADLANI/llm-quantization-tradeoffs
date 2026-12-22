import pytest

from quantbench import tasks as T


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("B", "B"),
        ("B.", "B"),
        (" (C)", "C"),
        ("D) Paris", "D"),
        ("The answer is A.", "A"),
        ("Answer: c", "C"),
        ("I think it is B because", "B"),
        ("", None),
        ("none of these", None),
    ],
)
def test_extract_letter(reply, expected):
    assert T.extract_letter(reply) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("1,200", "1200"), ("$45", "45"), ("3.50", "3.5"), ("7.0", "7"), ("-4", "-4"), ("18.", "18"), ("abc", None)],
)
def test_normalize_number(raw, expected):
    assert T.normalize_number(raw) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("3 + 4 = 7 apples.\nThe answer is 7.", "7"),
        ("First 10, then 20.\nThe answer is $1,250.", "1250"),
        ("So x = 12, then 2x = 24. The answer is: **24**", "24"),
        ("The result is \\boxed{18}", "18"),
        ("He has 5 left, then buys 3, so 8", "8"),
        ("The answer is 6. Wait, recheck: the answer is 9.", "9"),
        ("no digits here", None),
    ],
)
def test_extract_number(reply, expected):
    assert T.extract_number(reply) == expected


def test_score_mmlu_uses_index_answer():
    q = {"subject": "x", "question": "q", "choices": ["a", "b", "c", "d"], "answer": 2}
    assert T.score_mmlu(q, "C") == ("C", True)
    assert T.score_mmlu(q, "A") == ("A", False)
    assert T.score_mmlu(q, "") == (None, False)


def test_score_gsm8k_compares_normalized():
    q = {"question": "q", "answer_number": "1200"}
    assert T.score_gsm8k(q, "The answer is 1,200.") == ("1200", True)
    assert T.score_gsm8k(q, "The answer is 1201.") == ("1201", False)
    assert T.score_gsm8k(q, "I don't know") == (None, False)


def test_prompts_are_identical_text_for_same_question():
    q = {"subject": "high_school_physics", "question": "Q?", "choices": ["1", "2", "3", "4"], "answer": 0}
    p = T.mmlu_prompt(q)
    assert p == T.mmlu_prompt(dict(q))
    assert "high school physics" in p and "A. 1" in p and "D. 4" in p

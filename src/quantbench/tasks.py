"""Prompt templates and answer extraction for MMLU and GSM8K.

Every quantization level sees exactly the same prompt text and goes through exactly the same
extraction, so any difference in a score comes from the weights and nothing else.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

LETTERS = "ABCD"

MMLU_MAX_TOKENS = 8
GSM8K_MAX_TOKENS = 512


def mmlu_prompt(q: dict) -> str:
    subject = q["subject"].replace("_", " ")
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q["choices"]))
    return (
        f"The following is a multiple choice question about {subject}. "
        "Reply with only the letter of the correct option.\n\n"
        f"{q['question']}\n{options}\nAnswer:"
    )


def gsm8k_prompt(q: dict) -> str:
    return (
        "Solve the following math problem step by step. "
        "End your reply with a final line of the form \"The answer is N.\" where N is a number.\n\n"
        f"{q['question']}"
    )


_LETTER_PATTERNS = [
    re.compile(r"^\s*\(?([A-D])\)?(?:[.:)\s]|$)"),  # "B", "B.", "(B)", "B) ..."
    re.compile(r"answer\s*(?:is|:)?\s*\(?([A-D])\b", re.IGNORECASE),
    re.compile(r"\b([A-D])\b"),
]


def extract_letter(text: str) -> str | None:
    """Return the chosen option letter, or None when no single letter can be read."""
    if text is None:
        return None
    t = text.strip()
    for pat in _LETTER_PATTERNS:
        m = pat.search(t)
        if m:
            return m.group(1).upper()
    return None


_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"
_FINAL = re.compile(r"answer\s+is\s*:?\s*\**\s*(" + _NUM + ")", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}")
_ANY = re.compile(_NUM)


def normalize_number(s: str) -> str | None:
    """Turn '$1,200.00' into '1200' and '3.50' into '3.5'; None if it is not a number."""
    if s is None:
        return None
    cleaned = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        d = Decimal(cleaned)
    except InvalidOperation:
        return None
    d = d.normalize()
    out = format(d, "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return "0" if out in ("-0", "") else out


def extract_number(text: str) -> str | None:
    """Prefer the last 'The answer is N', then the last \\boxed{N}, then the last number at all."""
    if not text:
        return None
    for pat in (_FINAL, _BOXED):
        found = pat.findall(text)
        if found:
            return normalize_number(found[-1])
    found = _ANY.findall(text)
    return normalize_number(found[-1]) if found else None


def score_mmlu(q: dict, reply: str) -> tuple[str | None, bool]:
    pred = extract_letter(reply)
    return pred, pred == LETTERS[int(q["answer"])]


def score_gsm8k(q: dict, reply: str) -> tuple[str | None, bool]:
    pred = extract_number(reply)
    return pred, pred is not None and pred == normalize_number(str(q["answer_number"]))

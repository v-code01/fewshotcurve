"""fewshotcurve core: build a k-shot GSM8K prompt from a fixed pool of exemplars, and score
answers exactly. Deterministic; the exemplar pool is disjoint from the test set. No judge.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence

_INT = re.compile(r"-?\d[\d,]*")
_CALC = re.compile(r"<<[^>]*>>")


def parse_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def parse_pred(text: str) -> Optional[str]:
    m = _INT.findall(text.replace(",", ""))
    return m[-1] if m else None


def exemplar_solution(answer: str) -> str:
    """The GSM8K worked solution with calculator annotations stripped, ending in the answer.
    Used as the demonstrated answer for a few-shot exemplar.
    """
    work = _CALC.sub("", answer.split("####")[0]).strip()
    return f"{work} The answer is {parse_gold(answer)}."


def build_prompt(question: str, exemplars: Sequence[dict[str, str]], k: int) -> str:
    """A k-shot prompt: k worked exemplars, then the target question. k=0 is zero-shot.
    Each exemplar is {'question','answer'} (raw GSM8K)."""
    shots = exemplars[:k]
    block = "".join(
        f"Question: {e['question']}\nAnswer: {exemplar_solution(e['answer'])}\n\n"
        for e in shots
    )
    return f"{block}Question: {question}\nAnswer:"


def correct(pred: Optional[str], gold: str) -> bool:
    return pred == gold

"""Shared type emulation (noul/score as choice) and fan-out chunking.

Adapters only translate wire formats; anything a vendor lacks natively is
mapped here so every provider sees only its native question types.
"""
from __future__ import annotations

from typing import Callable

from .models import Question

Back = Callable[[dict[str, dict]], dict[str, dict]]


def to_native(questions: dict[str, Question], native_types: frozenset[str]) -> tuple[dict[str, Question], Back]:
    emulated: dict[str, str] = {}
    native: dict[str, Question] = {}
    for qid, q in questions.items():
        if q.type in native_types:
            native[qid] = q
        elif q.type == "noul":
            if "choice" not in native_types:
                raise ValueError("provider supports neither noul nor choice")
            native[qid] = Question(type="choice", instructions=q.instructions,
                                   criteria={"yes": "The answer is yes", "no": "The answer is no"})
            emulated[qid] = "noul"
        else:  # score
            if "choice" not in native_types:
                raise ValueError("provider supports neither score nor choice")
            native[qid] = Question(type="choice", instructions=q.instructions,
                                   criteria={label: label for label in q.options})
            emulated[qid] = "score"

    def back(raw: dict[str, dict]) -> dict[str, dict]:
        out = dict(raw)
        for qid, kind in emulated.items():
            a = raw.get(qid)
            if not isinstance(a, dict) or a.get("type") == "refusal" or not a.get("probabilities"):
                continue
            probs = a["probabilities"]
            if kind == "noul":
                total = probs.get("yes", 0.0) + probs.get("no", 0.0)
                out[qid] = {"type": "noul", "noul": probs.get("yes", 0.0) / total if total else 0.0}
            else:
                labels = questions[qid].options
                out[qid] = {"type": "score",
                            "probabilities": {str(i): probs.get(lbl, 0.0) for i, lbl in enumerate(labels)}}
        return out

    return native, back


def chunks(questions: dict[str, Question], max_questions: int) -> list[dict[str, Question]]:
    items = list(questions.items())
    return [dict(items[i : i + max_questions]) for i in range(0, len(items), max_questions)]

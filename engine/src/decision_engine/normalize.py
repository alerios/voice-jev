"""Turn vendor answers into the canonical System One answer shapes."""
from __future__ import annotations

from .models import Question

REFUSAL = {"type": "refusal"}


def _clamp(p: float) -> float:
    return min(1.0, max(0.0, float(p)))


def _renormalise(probs: dict[str, float], keys: list[str]) -> dict[str, float] | None:
    kept = {k: _clamp(probs.get(k, 0.0)) for k in keys}
    total = sum(kept.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in kept.items()}


def _noul(raw: dict) -> dict:
    if "noul" not in raw:
        return REFUSAL
    p = _clamp(raw["noul"])
    conf = raw.get("confidence")
    return {"type": "noul", "noul": p, "confidence": _clamp(conf) if conf is not None else max(p, 1 - p)}


def _choice(raw: dict, q: Question) -> dict:
    options = q.options
    probs = raw.get("probabilities")
    if probs:
        norm = _renormalise(probs, options)
        if norm is None:
            return REFUSAL
    elif raw.get("choice") in options:
        norm = {k: 1.0 if k == raw["choice"] else 0.0 for k in options}
    else:
        return REFUSAL
    best = max(norm, key=norm.get)
    conf = raw.get("confidence")
    return {"type": "choice", "choice": best, "confidence": _clamp(conf) if conf is not None else norm[best],
            "probabilities": norm}


def _score(raw: dict, q: Question) -> dict:
    labels = q.options
    keys = [str(i) for i in range(len(labels))]
    probs = raw.get("probabilities") or {}
    # Index keys ("0".."n-1") are the contract; map label keys only when the vendor used labels.
    if all(k in keys for k in probs):
        by_index = probs
    else:
        by_index = {str(labels.index(k)) if k in labels else k: v for k, v in probs.items()}
    norm = _renormalise(by_index, keys)
    if norm is None:
        if "score" not in raw:
            return REFUSAL
        s = _clamp(raw["score"])
        idx = round(s * (len(keys) - 1))
        norm = {k: 1.0 if int(k) == idx else 0.0 for k in keys}
    expected = sum(int(k) * p for k, p in norm.items()) / (len(keys) - 1)
    conf = raw.get("confidence")
    return {"type": "score", "score": _clamp(raw["score"]) if "score" in raw else expected,
            "confidence": _clamp(conf) if conf is not None else max(norm.values()),
            "legend": dict(zip(keys, labels)), "probabilities": norm}


def _well_formed(a: dict) -> bool:
    probs = a.get("probabilities")
    if probs is not None and not (
        isinstance(probs, dict) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in probs.values())
    ):
        return False
    for key in ("noul", "score", "confidence"):
        if key in a and not (isinstance(a[key], (int, float)) and not isinstance(a[key], bool)):
            return False
    return True


def normalize_answers(raw: dict[str, dict], questions: dict[str, Question]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for qid, q in questions.items():
        a = raw.get(qid)
        if not isinstance(a, dict) or a.get("type") == "refusal" or not _well_formed(a):
            out[qid] = dict(REFUSAL)
        elif q.type == "noul":
            out[qid] = dict(_noul(a))
        elif q.type == "choice":
            out[qid] = dict(_choice(a, q))
        else:
            out[qid] = dict(_score(a, q))
    return out

import pytest

from decision_engine.models import Question
from decision_engine.normalize import normalize_answers

NOUL = Question(type="noul", instructions="Human?")
CHOICE = Question(type="choice", instructions="Which?", criteria={"a": "A", "b": "B", "other": "else"})
SCORE = Question(type="score", instructions="How?", criteria=["calm", "mild", "high", "angry"])


def test_noul_confidence_filled():
    out = normalize_answers({"q": {"type": "noul", "noul": 0.2}}, {"q": NOUL})
    assert out["q"] == {"type": "noul", "noul": 0.2, "confidence": pytest.approx(0.8)}


def test_noul_clamped():
    out = normalize_answers({"q": {"noul": 1.4}}, {"q": NOUL})
    assert out["q"]["noul"] == 1.0


def test_choice_renormalised_and_unknown_dropped():
    raw = {"q": {"type": "choice", "probabilities": {"a": 0.5, "b": 0.3, "zzz": 0.2}}}
    out = normalize_answers(raw, {"q": CHOICE})["q"]
    assert out["probabilities"] == pytest.approx({"a": 0.625, "b": 0.375, "other": 0.0})
    assert out["choice"] == "a"
    assert out["confidence"] == pytest.approx(0.625)


def test_choice_without_probabilities_uses_choice():
    out = normalize_answers({"q": {"choice": "b", "confidence": 0.7}}, {"q": CHOICE})["q"]
    assert out["choice"] == "b" and out["probabilities"]["b"] == 1.0 and out["confidence"] == 0.7


def test_choice_unknown_option_is_refusal():
    out = normalize_answers({"q": {"choice": "zzz"}}, {"q": CHOICE})["q"]
    assert out == {"type": "refusal"}


def test_missing_answer_is_refusal():
    assert normalize_answers({}, {"q": NOUL}) == {"q": {"type": "refusal"}}


def test_vendor_refusal_kept():
    assert normalize_answers({"q": {"type": "refusal", "reason": "x"}}, {"q": NOUL})["q"] == {"type": "refusal"}


def test_score_legend_and_expected_score():
    raw = {"q": {"type": "score", "probabilities": {"0": 0, "1": 0, "2": 0, "3": 1}}}
    out = normalize_answers(raw, {"q": SCORE})["q"]
    assert out["legend"] == {"0": "calm", "1": "mild", "2": "high", "3": "angry"}
    assert out["score"] == pytest.approx(1.0)
    assert out["confidence"] == pytest.approx(1.0)


def test_score_probabilities_by_label_accepted():
    raw = {"q": {"probabilities": {"calm": 0.5, "mild": 0.5}}}
    out = normalize_answers(raw, {"q": SCORE})["q"]
    assert out["probabilities"] == pytest.approx({"0": 0.5, "1": 0.5, "2": 0.0, "3": 0.0})
    assert out["score"] == pytest.approx(0.5 / 3)

import pytest

from decision_engine.emulate import chunks, to_native
from decision_engine.models import Question

Q = {
    "human": Question(type="noul", instructions="Human?"),
    "mood": Question(type="score", instructions="Mood?", criteria=["calm", "angry"]),
    "pick": Question(type="choice", instructions="Pick", criteria={"x": "X", "other": "O"}),
}


def test_emulate_identity_when_native():
    native, back = to_native(Q, frozenset({"noul", "choice", "score"}))
    assert native == Q
    raw = {"human": {"noul": 0.3}}
    assert back(raw) == raw


def test_emulate_noul_as_choice_roundtrip():
    native, back = to_native(Q, frozenset({"choice"}))
    assert native["human"].type == "choice" and set(native["human"].criteria) == {"yes", "no"}
    out = back({"human": {"type": "choice", "probabilities": {"yes": 0.9, "no": 0.1}}})
    assert out["human"]["type"] == "noul"
    assert out["human"]["noul"] == pytest.approx(0.9)


def test_emulate_score_as_choice_roundtrip():
    native, back = to_native(Q, frozenset({"choice"}))
    assert set(native["mood"].criteria) == {"calm", "angry"}
    out = back({"mood": {"probabilities": {"calm": 0.25, "angry": 0.75}}})
    assert out["mood"]["type"] == "score"
    assert out["mood"]["probabilities"] == {"0": 0.25, "1": 0.75}


def test_emulate_passes_refusal():
    _, back = to_native(Q, frozenset({"choice"}))
    assert back({"human": {"type": "refusal"}})["human"] == {"type": "refusal"}


def test_chunks():
    qs = {f"q{i}": Q["human"] for i in range(5)}
    parts = chunks(qs, 2)
    assert [list(p) for p in parts] == [["q0", "q1"], ["q2", "q3"], ["q4"]]

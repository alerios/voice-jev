import pytest

from decision_engine.models import Question
from decision_engine.providers import build_provider

QS = {
    "who": Question(type="choice", instructions="Who?", criteria={"person": "p", "machine": "m", "other": "o"}),
    "human": Question(type="noul", instructions="Human?"),
}


async def test_mock_deterministic():
    p = build_provider("mock", None, {"latency_ms": 0})
    a = await p.decide(b"RIFF-same", 1.0, QS, None)
    b = await p.decide(b"RIFF-same", 1.0, QS, None)
    assert a.answers == b.answers
    assert sum(a.answers["who"]["probabilities"].values()) == pytest.approx(1.0)
    assert a.answers["human"]["noul"] == 0.1


async def test_mock_fixed_answers():
    fixed = {"who": {"type": "choice", "choice": "machine", "probabilities": {"machine": 1.0}}}
    p = build_provider("mock", None, {"fixed": fixed, "latency_ms": 0})
    res = await p.decide(b"x", 1.0, QS, None)
    assert res.answers == fixed
    assert res.model == "mock"


def test_registry_unknown_kind_raises():
    with pytest.raises(KeyError):
        build_provider("nope", None, {})


def test_mock_capability_overrides():
    p = build_provider("mock", None, {"max_questions": 1, "min_seconds": 1.0})
    assert p.capabilities.max_questions == 1 and p.capabilities.min_seconds == 1.0

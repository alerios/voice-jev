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


CONFIRM_QS = {
    "confirm": Question(type="choice", instructions="Answer?",
                        criteria={"yes": "agrees", "no": "declines", "change": "other time", "other": "none"}),
    "wants_human": Question(type="noul", instructions="Human?"),
    "frustration": Question(type="score", instructions="Frustrated?", criteria=["calm", "mild", "high", "angry"]),
}
COMPACT = {"latency_ms": 0, "fixed_choice": {"confirm": "yes"}, "fixed_noul": {"wants_human": 0.05},
           "fixed_score": {"frustration": "calm"}}


async def test_compact_forms_expand_to_peaked_distributions():
    p = build_provider("mock", None, COMPACT)
    a = (await p.decide(b"any", 1.0, CONFIRM_QS, None)).answers
    probs = a["confirm"]["probabilities"]
    assert a["confirm"]["type"] == "choice" and probs["yes"] == pytest.approx(0.95)
    assert all(probs[o] == pytest.approx(0.05 / 3) for o in ("no", "change", "other"))
    assert sum(probs.values()) == pytest.approx(1.0)
    assert a["wants_human"] == {"type": "noul", "noul": 0.05}
    sp = a["frustration"]["probabilities"]
    assert a["frustration"]["type"] == "score" and sp["0"] == pytest.approx(0.95)
    assert sum(sp.values()) == pytest.approx(1.0) and set(sp) == {"0", "1", "2", "3"}


async def test_compact_choice_same_for_any_wav():
    p = build_provider("mock", None, COMPACT)
    a = (await p.decide(b"one", 1.0, CONFIRM_QS, None)).answers
    b = (await p.decide(b"two", 1.0, CONFIRM_QS, None)).answers
    assert a == b


async def test_compact_unknown_option_falls_back_to_hash():
    plain = build_provider("mock", None, {"latency_ms": 0})
    p = build_provider("mock", None, {"latency_ms": 0, "fixed_choice": {"confirm": "nope"},
                                      "fixed_score": {"frustration": "furious"}})
    a = (await p.decide(b"RIFF-x", 1.0, CONFIRM_QS, None)).answers
    b = (await plain.decide(b"RIFF-x", 1.0, CONFIRM_QS, None)).answers
    assert a == b


async def test_compact_ignores_questions_not_asked():
    p = build_provider("mock", None, COMPACT)
    only = {"wants_human": CONFIRM_QS["wants_human"]}
    assert set((await p.decide(b"x", 1.0, only, None)).answers) == {"wants_human"}


async def test_fixed_still_wins_over_compact():
    fixed = {"who": {"type": "choice", "choice": "machine", "probabilities": {"machine": 1.0}}}
    p = build_provider("mock", None, {"latency_ms": 0, "fixed": fixed, "fixed_choice": {"who": "person"}})
    assert (await p.decide(b"x", 1.0, QS, None)).answers == fixed


async def test_mock_default_hash_unchanged():
    p = build_provider("mock", None, {"latency_ms": 5})
    a = (await p.decide(b"RIFF-same", 1.0, CONFIRM_QS, None)).answers
    # sha256(b"RIFF-same")[:4] % 4 picks the peak; pinned so a refactor cannot change mock-default
    import hashlib
    idx = int.from_bytes(hashlib.sha256(b"RIFF-same").digest()[:4], "big") % 4
    best = max(a["confirm"]["probabilities"], key=a["confirm"]["probabilities"].get)
    assert best == CONFIRM_QS["confirm"].options[idx]
    assert a["confirm"]["probabilities"][best] == 0.85
    assert a["wants_human"]["noul"] == 0.1

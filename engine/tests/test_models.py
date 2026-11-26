import pytest
from pydantic import ValidationError

from decision_engine.models import DecideRequest, Question

SPEC_EXAMPLE = {
    "profile": "gemini-default",
    "state": "Agent asked: 'Can you still make Friday at 2pm?'",
    "audio": {"format": "wav", "sampleRate": 8000, "data": "AAAA"},
    "preprocess": "none",
    "questions": {
        "intent": {"type": "choice", "instructions": "What does the caller want?",
                   "criteria": {"confirm": "Confirms they will attend",
                                "reschedule": "Wants a different time",
                                "other": "Anything else, unclear, silence or noise"}},
        "wants_human": {"type": "noul", "instructions": "Is the caller asking for a human agent?"},
        "frustration": {"type": "score", "instructions": "How frustrated does the caller sound?",
                        "criteria": ["calm", "mild", "high", "angry"]},
    },
}


def test_choice_requires_two_options():
    with pytest.raises(ValidationError):
        Question(type="choice", instructions="x", criteria={"only": "one"})


def test_score_requires_list():
    with pytest.raises(ValidationError):
        Question(type="score", instructions="x", criteria={"a": "b", "c": "d"})


def test_request_parses_spec_example():
    req = DecideRequest.model_validate(SPEC_EXAMPLE)
    assert req.questions["frustration"].criteria == ["calm", "mild", "high", "angry"]
    assert req.audio.sampleRate == 8000


def test_request_needs_a_question():
    bad = dict(SPEC_EXAMPLE, questions={})
    with pytest.raises(ValidationError):
        DecideRequest.model_validate(bad)

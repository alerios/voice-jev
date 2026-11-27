"""DuplexJev via the Hugging Face Space (gradio /decide). No network: the client is injected."""
import base64

import pytest

from decision_engine.models import AudioIn, DecideRequest, Question
from decision_engine.profiles import Profile
from decision_engine.providers import build_provider
from decision_engine.providers.base import ProviderError, UnsupportedError
from decision_engine.providers.duplexjev import build_table, parse_table
from decision_engine.service import decide

WHO = Question(type="choice", instructions="Who answered this phone call?",
               criteria={"person": "A live human", "machine": "A voicemail greeting", "other": "Anything else"})


def md(ms: int = 150) -> str:
    return f"### 1 decisions · 1 forward pass · 0 decode steps · **{ms} ms** on the GPU"


class FakeClient:
    """Stands in for gradio_client.Client; records calls, replays scripted outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def submit(self, audio, lang, text, n_perm, api_name):
        self.calls.append({"audio": audio, "lang": lang, "text": text, "n_perm": n_perm, "api_name": api_name})
        return FakeJob(self.outcomes.pop(0))


class FakeJob:
    def __init__(self, out):
        self.out = out
        self.timeout = None
        self.cancelled = False

    def result(self, timeout=None):
        self.timeout = timeout
        if isinstance(self.out, Exception):
            raise self.out
        return self.out

    def cancel(self):
        self.cancelled = True


def provider(outcomes, **params):
    p = build_provider("duplexjev", None, {"retry_wait_s": 0, **params})
    fake = FakeClient(outcomes)
    p.connects = 0

    def factory():
        p.connects += 1
        return fake
    p.client_factory = factory
    return p, fake


def test_table_uses_option_descriptions():
    text, back = build_table({"who": WHO})
    assert text == "who | Who answered this phone call? | A live human; A voicemail greeting; Anything else"
    assert back == {"who": {"A live human": "person", "A voicemail greeting": "machine", "Anything else": "other"}}


def test_table_can_use_option_names():
    text, _ = build_table({"who": WHO}, option_text="name")
    assert text.endswith("| person; machine; other")


@pytest.mark.parametrize("q", [
    Question(type="choice", instructions="a | b", criteria={"x": "X", "y": "Y"}),
    Question(type="choice", instructions="ok", criteria={"x": "X; or", "y": "Y"}),
    Question(type="choice", instructions="two\nlines", criteria={"x": "X", "y": "Y"}),
    Question(type="choice", instructions="ok", criteria={"x": "a · b", "y": "Y"}),
    Question(type="choice", instructions="ok", criteria={"x": "same", "y": "same"}),
    Question(type="choice", instructions="ok", criteria={f"o{i}": f"O{i}" for i in range(27)}),
])
def test_table_rejects_what_the_space_cannot_parse(q):
    with pytest.raises(UnsupportedError):
        build_table({"who": q})


def test_parse_maps_percentages_back_to_option_ids():
    _, back = build_table({"who": WHO})
    df = {"headers": ["decision", "answer", "confidence", "others"],
          "data": [["who", "A voicemail greeting", "97%", "A live human 2% · Anything else 1%"]]}
    answers = parse_table(df, back)
    assert answers["who"]["type"] == "choice"
    assert answers["who"]["probabilities"] == pytest.approx({"machine": 0.97, "person": 0.02, "other": 0.01})


def test_parse_omits_unknown_rows_and_answers():
    _, back = build_table({"who": WHO})
    df = {"data": [["who", "a robot", "90%", ""], ["stranger", "x", "50%", ""]]}
    assert parse_table(df, back) == {}


def test_parse_rejects_non_table():
    with pytest.raises(ProviderError) as e:
        parse_table("nope", {})
    assert e.value.code == "bad_response" and e.value.status == 502


async def test_decide_calls_space_and_reports_gpu_ms():
    df = {"data": [["who", "A live human", "99%", "A voicemail greeting 1% · Anything else 0%"]]}
    p, fake = provider([(md(162), df)], lang="en")
    res = await p.decide(b"RIFFfake", 1.0, {"who": WHO}, None)
    call = fake.calls[0]
    assert call["api_name"] == "/decide" and call["lang"] == "en" and call["n_perm"] == 1
    assert call["text"].startswith("who | Who answered")
    assert res.answers["who"]["probabilities"]["person"] == pytest.approx(0.99)
    assert res.extra["gpu_ms"] == 162
    assert res.model == "BitKnight/DuplexJev"


async def test_transient_space_errors_are_retried():
    df = {"data": [["who", "A live human", "99%", ""]]}
    p, fake = provider([RuntimeError("GPU task aborted"), (md(), df)])
    res = await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 2 and "who" in res.answers


async def test_retries_are_bounded_and_end_in_a_retryable_502():
    p, fake = provider([RuntimeError("GPU task aborted")] * 5, max_attempts=3)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 3
    assert (e.value.code, e.value.status, e.value.retryable, e.value.vendor) == ("vendor_error", 502, True, "duplexjev")


async def test_quota_errors_are_not_retried():
    p, fake = provider([RuntimeError("You have exceeded your free GPU quota")] * 3)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 1 and e.value.code == "quota_exceeded" and e.value.status == 429


def test_capabilities_choice_only_no_state():
    caps = build_provider("duplexjev", None, {}).capabilities
    assert caps.native_types == frozenset({"choice"}) and caps.max_questions == 16
    assert caps.max_options == 26 and not caps.accepts_state and not caps.self_hosted


async def test_noul_is_emulated_through_the_shared_layer():
    """End to end through service.decide: a noul question goes out as yes/no choice and comes back as noul."""
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 16000)
    req = DecideRequest(audio=AudioIn(format="wav", data=base64.b64encode(buf.getvalue()).decode()),
                        questions={"human": Question(type="noul", instructions="Wants a human?")})
    df = {"data": [["human", "The answer is yes", "80%", "The answer is no 20%"]]}
    p, fake = provider([(md(), df)])
    resp = await decide(req, Profile(name="t", provider="duplexjev"), p)
    assert "The answer is yes; The answer is no" in fake.calls[0]["text"]
    assert resp.answers["human"]["type"] == "noul"
    assert resp.answers["human"]["noul"] == pytest.approx(0.8)
    assert resp.provider == "duplexjev"


def test_profile_exists():
    from pathlib import Path

    from decision_engine.profiles import load_profiles
    profiles = load_profiles(Path(__file__).resolve().parents[1] / "profiles.yaml")
    assert profiles["duplexjev-hf"].provider == "duplexjev"


def test_semicolons_and_dots_are_fine_in_question_text():
    q = Question(type="choice", instructions="Busy; or a callback · later?", criteria={"x": "X", "y": "Y"})
    text, _ = build_table({"who": q})
    assert "Busy; or a callback · later?" in text


def test_question_id_is_keyed_as_sent():
    text, back = build_table({" who ": WHO})
    assert text.startswith("who | ") and "who" in back


def test_unreadable_top_percentage_keeps_the_spaces_choice():
    _, back = build_table({"who": WHO})
    df = {"data": [["who", "A voicemail greeting", "n/a", "A live human 30% · Anything else 0%"]]}
    a = parse_table(df, back)["who"]
    assert a == {"type": "choice", "choice": "machine"}


async def test_space_call_has_a_timeout():
    from concurrent.futures import TimeoutError as FutTimeout
    p, fake = provider([FutTimeout()], timeout_s=7)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert (e.value.code, e.value.status, e.value.retryable) == ("timeout", 502, True)
    assert len(fake.calls) == 1  # a timeout is not retried: it already spent the caller's budget


async def test_client_is_rebuilt_after_a_failure():
    df = {"data": [["who", "A live human", "99%", ""]]}
    p, fake = provider([RuntimeError("Space restarted"), (md(), df)])
    await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert p.connects == 2

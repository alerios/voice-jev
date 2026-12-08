"""Qwen-Audio-3.1-Jev (full and Tiny) via a Gradio Space. No network: the client is injected."""
import base64
import io
import wave
from concurrent.futures import TimeoutError as FutTimeout

import pytest

from decision_engine.models import AudioIn, DecideRequest, Question
from decision_engine.profiles import Profile, load_profiles
from decision_engine.providers import build_provider
from decision_engine.providers.base import ProviderError, UnsupportedError
from decision_engine.providers.qwen_audio_jev import build_call, parse_output
from decision_engine.service import decide

WHO = Question(type="choice", instructions="Who answered this phone call?",
               criteria={"person": "A live human", "machine": "A voicemail greeting", "other": "Anything else"})
HUMAN = Question(type="noul", instructions="Is the caller asking to speak to a human agent?")
MOOD = Question(type="score", instructions="How frustrated does the caller sound?",
                criteria=["calm", "mild", "high", "angry"])


def out(label, confs, md="### x"):
    return ({"label": label, "confidences": [{"label": k, "confidence": v} for k, v in confs.items()]}, md)


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def submit(self, api_name, **kw):
        self.calls.append({"api_name": api_name, **kw})
        return FakeJob(self.outcomes.pop(0))


class FakeJob:
    def __init__(self, o):
        self.o, self.cancelled = o, False

    def result(self, timeout=None):
        if isinstance(self.o, Exception):
            raise self.o
        return self.o

    def cancel(self):
        self.cancelled = True


def provider(outcomes, kind_params=None, **params):
    p = build_provider("qwen_audio_jev", None, {"retry_wait_s": 0, **params})
    fake = FakeClient(outcomes)
    p.connects = 0

    def factory():
        p.connects += 1
        return fake
    p.client_factory = factory
    return p, fake


def test_choice_call_sends_name_equals_description_lines():
    kw = build_call("who", WHO)
    assert kw["mode"] == "choice" and kw["question"] == "Who answered this phone call?"
    assert kw["options_text"] == "person=A live human\nmachine=A voicemail greeting\nother=Anything else"


def test_choice_reversed_order():
    kw = build_call("who", WHO, order="reversed")
    assert kw["options_text"].splitlines() == ["other=Anything else", "machine=A voicemail greeting", "person=A live human"]


def test_noul_call_has_no_options():
    kw = build_call("h", HUMAN)
    assert kw["mode"] == "noul" and kw["question"] == HUMAN.instructions
    assert kw["true_desc"] == "" and kw["false_desc"] == ""


def test_score_call_sends_levels_and_numeric_scale():
    kw = build_call("m", MOOD)
    assert kw["mode"] == "score" and kw["levels_text"] == "calm\nmild\nhigh\nangry"
    assert kw["score_values_text"] == "1, 2, 3, 4"


@pytest.mark.parametrize("q", [
    Question(type="choice", instructions="ok", criteria={"x": "a\nb", "y": "Y"}),
    Question(type="choice", instructions="ok", criteria={"x=": "X", "y": "Y"}),
    Question(type="choice", instructions="ok", criteria={f"o{i}": f"O{i}" for i in range(65)}),
    Question(type="score", instructions="ok", criteria=["a\nb", "c"]),
])
def test_unsupported_shapes_are_rejected(q):
    with pytest.raises(UnsupportedError):
        build_call("q", q)


def test_parse_choice_maps_probabilities_by_option_name():
    a = parse_output(WHO, out("machine", {"machine": 0.9, "person": 0.08, "other": 0.02}))
    assert a["type"] == "choice" and a["choice"] == "machine"
    assert a["probabilities"] == pytest.approx({"machine": 0.9, "person": 0.08, "other": 0.02})


def test_parse_noul_takes_the_true_confidence():
    a = parse_output(HUMAN, out("True", {"True": 0.95, "False": 0.05}))
    assert a == {"type": "noul", "noul": pytest.approx(0.95)}
    a = parse_output(HUMAN, out("False", {"False": 0.7, "True": 0.3}))
    assert a["noul"] == pytest.approx(0.3)


def test_parse_score_strips_the_index_prefix():
    a = parse_output(MOOD, out("3. angry", {"3. angry": 0.7, "2. high": 0.15, "1. mild": 0.12, "0. calm": 0.03}))
    assert a["type"] == "score"
    assert a["probabilities"] == pytest.approx({"angry": 0.7, "high": 0.15, "mild": 0.12, "calm": 0.03})


@pytest.mark.parametrize("bad", ["nope", (), ({"label": "x"}, "md"), ({"confidences": "x"}, "md"),
                                 ({"label": "x", "confidences": []}, "md")])
def test_parse_garbage_is_a_refusal(bad):
    assert parse_output(WHO, bad) == {"type": "refusal"}


def test_parse_noul_without_true_is_a_refusal():
    assert parse_output(HUMAN, out("x", {"x": 1.0})) == {"type": "refusal"}


async def test_decide_one_call_per_question_and_all_native():
    p, fake = provider([out("a", {})])
    assert p.capabilities.native_types == frozenset({"choice", "noul", "score"})
    assert p.capabilities.max_questions == 1 and p.capabilities.max_options == 64


async def test_decide_calls_space_with_wav_and_endpoint():
    p, fake = provider([out("person", {"person": 0.99, "machine": 0.01})], space="X/y", api_name="/decide_tiny")
    res = await p.decide(b"RIFFfake", 1.0, {"who": WHO}, None)
    call = fake.calls[0]
    assert call["api_name"] == "/decide_tiny" and call["mode"] == "choice"
    assert call["audio_0"] is not None
    assert res.answers["who"]["probabilities"]["person"] == pytest.approx(0.99)
    assert res.model == "X/y"


async def test_option_order_param_reverses_candidates():
    p, fake = provider([out("person", {"person": 1.0})], option_order="reversed")
    await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert fake.calls[0]["options_text"].startswith("other=")


async def test_transient_errors_retry_then_end_in_retryable_502():
    p, fake = provider([RuntimeError("GPU task aborted"), out("person", {"person": 1.0})])
    res = await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 2 and "who" in res.answers
    p, fake = provider([RuntimeError("boom")] * 5, max_attempts=3)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 3
    assert (e.value.code, e.value.status, e.value.retryable, e.value.vendor) == ("vendor_error", 502, True, "qwen_audio_jev")


async def test_quota_errors_are_not_retried():
    p, fake = provider([RuntimeError("You have exceeded your free GPU quota")] * 3)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert len(fake.calls) == 1 and e.value.code == "quota_exceeded" and e.value.status == 429


async def test_timeout_is_a_retryable_502_and_not_retried():
    p, fake = provider([FutTimeout()], timeout_s=7)
    with pytest.raises(ProviderError) as e:
        await p.decide(b"RIFF", 1.0, {"who": WHO}, None)
    assert (e.value.code, e.value.status, e.value.retryable) == ("timeout", 502, True) and len(fake.calls) == 1


async def test_pipeline_fans_out_three_question_types():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 16000)
    req = DecideRequest(audio=AudioIn(format="wav", data=base64.b64encode(buf.getvalue()).decode()),
                        questions={"who": WHO, "human": HUMAN, "mood": MOOD})
    outcomes = {"choice": out("person", {"person": 0.8, "machine": 0.1, "other": 0.1}),
                "noul": out("True", {"True": 0.9, "False": 0.1}),
                "score": out("0. calm", {"0. calm": 0.6, "1. mild": 0.2, "2. high": 0.1, "3. angry": 0.1})}
    p = build_provider("qwen_audio_jev", None, {})

    class ByMode:
        def submit(self, api_name, **kw):
            return FakeJob(outcomes[kw["mode"]])
    p.client_factory = ByMode
    resp = await decide(req, Profile(name="t", provider="qwen_audio_jev"), p)
    assert resp.answers["who"]["choice"] == "person"
    assert resp.answers["human"]["noul"] == pytest.approx(0.9)
    assert resp.answers["mood"]["probabilities"]["0"] == pytest.approx(0.6)


def test_profiles_exist():
    from pathlib import Path
    profiles = load_profiles(Path(__file__).resolve().parents[1] / "profiles.yaml")
    for name in ("qwen-audio-jev-hf", "qwen-audio-jev-tiny-hf"):
        assert profiles[name].provider == "qwen_audio_jev"
    assert profiles["qwen-audio-jev-tiny-hf"].params["api_name"] == "/decide_tiny"


class RecordingClient:
    def __init__(self, src, token=None, verbose=True):
        self.src, self.token = src, token


@pytest.mark.parametrize("space,sends", [
    ("FunAudioLLM/qwen-audio-jev", True),
    ("https://funaudiollm-qwen-audio-jev.hf.space", True),
    ("https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev", True),
    ("http://127.0.0.1:7860", False),                       # self-hosted box over plain HTTP
    ("http://funaudiollm-qwen-audio-jev.hf.space", False),  # Hugging Face host, but not HTTPS
    ("https://example.com/qwen", False),                    # any other host
    ("https://hf.space.example.com", False),
])
def test_hf_token_goes_only_to_hugging_face_over_https(monkeypatch, space, sends):
    import gradio_client
    monkeypatch.setattr(gradio_client, "Client", RecordingClient)
    monkeypatch.setenv("HF_TOKEN", "test-token-value")
    c = build_provider("qwen_audio_jev", None, {"space": space})._connect()
    assert c.src == space and c.token == ("test-token-value" if sends else False)


def test_unset_hf_token_sends_no_saved_login_token(monkeypatch):
    import gradio_client
    monkeypatch.setattr(gradio_client, "Client", RecordingClient)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert build_provider("qwen_audio_jev", None, {})._connect().token is False  # False, never None
    assert build_provider("duplexjev", None, {})._connect().token is False


def test_duplexjev_token_scoped_too(monkeypatch):
    import gradio_client
    monkeypatch.setattr(gradio_client, "Client", RecordingClient)
    monkeypatch.setenv("HF_TOKEN", "test-token-value")
    assert build_provider("duplexjev", None, {})._connect().token == "test-token-value"
    assert build_provider("duplexjev", "http://127.0.0.1:7860", {})._connect().token is False


def test_capabilities_follow_where_the_space_runs():
    hf = build_provider("qwen_audio_jev", None, {}).capabilities
    local = build_provider("qwen_audio_jev", None, {"space": "http://127.0.0.1:7860"}).capabilities
    assert (hf.self_hosted, hf.data_leaves_network) == (False, True)
    assert (local.self_hosted, local.data_leaves_network) == (True, False)

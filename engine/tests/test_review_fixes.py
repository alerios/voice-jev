"""Regression tests for the final-review findings I1-I4."""
import httpx
import pytest
import respx

from decision_engine.models import DecideRequest, Question
from decision_engine.normalize import normalize_answers
from decision_engine.profiles import Profile
from decision_engine.providers import build_provider
from decision_engine.providers.base import ProviderError, UnsupportedError
from decision_engine.service import decide

URL = "http://localhost:9000/v1/systemone"
QS = {"intent": Question(type="choice", instructions="Want?", criteria={"confirm": "c", "other": "o"})}
PCM_2S = "AAAA" * 16000  # 2 s of 8 kHz pcm zeros


# I1: zero Retry-After must not loop forever
@respx.mock
async def test_retry_after_zero_is_bounded():
    route = respx.post(URL).mock(return_value=httpx.Response(429, headers={"Retry-After": "0"}))
    with pytest.raises(ProviderError) as e:
        await build_provider("http_generic", "m", {"url": URL}).decide(b"x", 1.0, QS, None)
    assert e.value.retryable and route.call_count <= 4


# I2: numeric score labels must not be shifted
def test_numeric_score_labels_keep_index_keys():
    q = Question(type="score", instructions="Rate", criteria=["1", "2", "3", "4", "5"])
    out = normalize_answers({"q": {"probabilities": {"4": 0.8, "0": 0.2}}}, {"q": q})["q"]
    assert out["probabilities"]["4"] == pytest.approx(0.8)
    assert out["probabilities"]["3"] == 0.0


# I3: capability checks run centrally, before any network call, also under fan-out
def _req(questions):
    return DecideRequest.model_validate({"audio": {"format": "pcm_s16le", "data": PCM_2S}, "questions": questions})


@respx.mock
async def test_too_many_options_rejected_before_call():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={"answers": {}}))
    prov = build_provider("http_generic", "m", {"url": URL, "max_options": 3})
    q = {"q": {"type": "choice", "instructions": "x", "criteria": {f"o{i}": "d" for i in range(4)}}}
    with pytest.raises(UnsupportedError):
        await decide(_req(q), Profile(name="p", provider="http_generic"), prov)
    assert route.call_count == 0


async def test_score_levels_over_limit_rejected():
    prov = build_provider("clef_omni", None, {})
    q = {"s": {"type": "score", "instructions": "x", "criteria": [f"l{i}" for i in range(11)]}}
    with pytest.raises(UnsupportedError):
        await decide(_req(q), Profile(name="p", provider="clef_omni"), prov)


@respx.mock
async def test_hume_fanout_validates_every_chunk_before_any_call(monkeypatch):
    monkeypatch.setenv("HUME_API_KEY", "dummy")
    route = respx.post("https://api.cloud.hume.ai/v0/decisions/file").mock(
        return_value=httpx.Response(200, json={"answers": {}}))
    qs = {f"q{i}": {"type": "noul", "instructions": "ok"} for i in range(21)}
    qs["q20"]["instructions"] = "x" * 501  # lands in the second chunk
    with pytest.raises(UnsupportedError):
        await decide(_req(qs), Profile(name="p", provider="hume_audio"), build_provider("hume_audio", None, {}))
    assert route.call_count == 0


# I4: malformed vendor answers become refusals; non-JSON bodies become 502 bad_response
CHOICE = Question(type="choice", instructions="x", criteria={"a": "A", "b": "B"})


@pytest.mark.parametrize("raw", [
    {"type": "noul", "noul": None},
    {"type": "choice", "probabilities": [0.5, 0.5]},
    {"type": "choice", "probabilities": {"a": "high"}},
])
def test_malformed_answers_become_refusal(raw):
    q = Question(type="noul", instructions="x") if raw["type"] == "noul" else CHOICE
    assert normalize_answers({"q": raw}, {"q": q})["q"] == {"type": "refusal"}


@respx.mock
async def test_non_json_body_is_bad_response():
    respx.post(URL).mock(return_value=httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(ProviderError) as e:
        await build_provider("http_generic", "m", {"url": URL}).decide(b"x", 1.0, QS, None)
    assert e.value.code == "bad_response" and e.value.status == 502


@respx.mock
async def test_list_body_is_bad_response():
    respx.post(URL).mock(return_value=httpx.Response(200, json=[1, 2]))
    with pytest.raises(ProviderError) as e:
        await build_provider("http_generic", "m", {"url": URL}).decide(b"x", 1.0, QS, None)
    assert e.value.code == "bad_response"

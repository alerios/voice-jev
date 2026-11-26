import json

import httpx
import pytest
import respx

from decision_engine.models import Question
from decision_engine.providers import build_provider
from decision_engine.providers.base import ProviderError, UnsupportedError

QS = {
    "intent": Question(type="choice", instructions="Want?",
                       criteria={"confirm": "Confirms", "reschedule": "Another time", "other": "Anything else"}),
    "human": Question(type="noul", instructions="Wants a human?"),
}
ANSWERS = {"intent": {"type": "choice", "choice": "confirm", "confidence": 0.8,
                      "probabilities": {"confirm": 0.8, "reschedule": 0.1, "other": 0.1}},
           "human": {"type": "noul", "noul": 0.05}}

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
CF_URL = "https://api.cloudflare.com/client/v4/accounts/acct123/ai/run/@cf/cloudflare/clef-omni"
HUME_URL = "https://api.cloud.hume.ai/v0/decisions/file"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "dummy-cf")
    monkeypatch.setenv("HUME_API_KEY", "dummy-hume")


@respx.mock
async def test_gemini_request_shape():
    route = respx.post(GEMINI_URL).mock(return_value=httpx.Response(200, json={"answers": ANSWERS}))
    await build_provider("gemini_decision", "gemini-decision-1", {}).decide(b"RIFF", 1.0, QS, "Agent asked: confirm?")
    req = route.calls[0].request
    body = json.loads(req.content)
    assert req.headers["x-goog-api-key"] == "dummy-gemini"
    assert body["model"] == "gemini-decision-1"
    assert body["input"][0] == {"type": "text", "text": "Agent asked: confirm?"}
    assert body["input"][1]["type"] == "audio" and body["input"][1]["mime_type"] == "audio/wav"
    assert body["questions"]["intent"]["criteria"]["confirm"] == "Confirms"


@respx.mock
async def test_gemini_parse():
    usage = {"input_tokens": 120, "input_tokens_by_modality": {"audio": 100, "text": 20}}
    respx.post(GEMINI_URL).mock(return_value=httpx.Response(200, json={"answers": ANSWERS, "usage": usage}))
    res = await build_provider("gemini_decision", None, {}).decide(b"RIFF", 1.0, QS, None)
    assert res.answers["intent"]["choice"] == "confirm" and res.input_tokens == 120


@respx.mock
async def test_clef_request_shape():
    route = respx.post(CF_URL).mock(return_value=httpx.Response(200, json={"result": {"answers": ANSWERS}, "success": True}))
    await build_provider("clef_omni", "clef-omni", {}).decide(b"RIFF", 1.0, QS, "ctx")
    req = route.calls[0].request
    body = json.loads(req.content)
    assert req.headers["authorization"] == "Bearer dummy-cf"
    assert body["model"] == "clef-omni" and body["state"] == "ctx"
    assert body["audio"][0].startswith("data:audio/wav;base64,")
    assert set(body["questions"]) == {"intent", "human"}


@respx.mock
async def test_clef_parse():
    payload = {"result": {"answers": ANSWERS, "usage": {"prompt_tokens": 55, "completion_tokens": 3}}, "success": True}
    respx.post(CF_URL).mock(return_value=httpx.Response(200, json=payload))
    res = await build_provider("clef_omni", None, {}).decide(b"RIFF", 1.0, QS, None)
    assert res.answers["human"]["noul"] == 0.05 and res.input_tokens == 55


@respx.mock
async def test_clef_error_code():
    body = {"success": False, "errors": [{"code": 3036, "message": "quota"}]}
    respx.post(CF_URL).mock(return_value=httpx.Response(400, json=body))
    with pytest.raises(ProviderError) as e:
        await build_provider("clef_omni", None, {}).decide(b"RIFF", 1.0, QS, None)
    assert e.value.code == "3036" and e.value.vendor == "clef_omni"


@respx.mock
async def test_hume_request_shape():
    route = respx.post(HUME_URL).mock(return_value=httpx.Response(200, json={"run_id": "r1", "answers": ANSWERS,
                                                                              "received": {"input_tokens": 77}}))
    res = await build_provider("hume_audio", None, {}).decide(b"RIFFwavbytes", 2.0, QS, "c" * 1500)
    req = route.calls[0].request
    assert req.headers["x-hume-api-key"] == "dummy-hume"
    raw = req.content.decode("latin-1")
    assert 'name="request"' in raw and 'name="file"; filename="clip.wav"' in raw and "RIFFwavbytes" in raw
    request_json = json.loads(raw.split('name="request"')[1].split("\r\n\r\n", 1)[1].split("\r\n--")[0])
    assert len(request_json["context"]) == 1000
    assert request_json["questions"]["intent"]["criteria"][0] == {"name": "confirm", "description": "Confirms"}
    assert res.input_tokens == 77 and res.extra["run_id"] == "r1"


async def test_hume_option_name_too_long_422():
    qs = {"q": Question(type="choice", instructions="x", criteria={"n" * 51: "a", "other": "b"})}
    with pytest.raises(UnsupportedError):
        await build_provider("hume_audio", None, {}).decide(b"RIFF", 2.0, qs, None)


async def test_hume_too_many_options_422():
    qs = {"q": Question(type="choice", instructions="x", criteria={f"o{i}": "d" for i in range(21)})}
    with pytest.raises(UnsupportedError):
        await build_provider("hume_audio", None, {}).decide(b"RIFF", 2.0, qs, None)


async def test_missing_key_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ProviderError) as e:
        await build_provider("gemini_decision", None, {}).decide(b"RIFF", 1.0, QS, None)
    assert e.value.code == "missing_key" and not e.value.retryable


def test_capabilities_declared():
    assert build_provider("hume_audio", None, {}).capabilities.min_seconds == 1.0
    assert build_provider("clef_omni", None, {}).capabilities.max_questions == 64
    assert build_provider("gemini_decision", None, {}).capabilities.data_leaves_network

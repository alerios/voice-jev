import json

import httpx
import pytest
import respx

from decision_engine.models import Question
from decision_engine.providers import build_provider
from decision_engine.providers.base import ProviderError

URL = "http://localhost:9000/v1/systemone"
QS = {"intent": Question(type="choice", instructions="Want?", criteria={"confirm": "c", "other": "o"})}
OK = {"answers": {"intent": {"type": "choice", "choice": "confirm", "confidence": 0.9,
                             "probabilities": {"confirm": 0.9, "other": 0.1}}},
      "usage": {"input_tokens": 42}}


def _prov(**params):
    return build_provider("http_generic", "local-model", {"url": URL, **params})


@respx.mock
async def test_passthrough_shape():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=OK))
    res = await _prov().decide(b"RIFFwav", 1.0, QS, "Agent asked: confirm?")
    body = json.loads(route.calls[0].request.content)
    assert body["questions"]["intent"]["criteria"] == {"confirm": "c", "other": "o"}
    assert body["audio"][0].startswith("data:audio/wav;base64,")
    assert body["state"] == "Agent asked: confirm?" and body["model"] == "local-model"
    assert res.answers["intent"]["choice"] == "confirm" and res.input_tokens == 42


@respx.mock
async def test_wrapped_result_accepted():
    respx.post(URL).mock(return_value=httpx.Response(200, json={"result": OK, "success": True}))
    res = await _prov().decide(b"x", 1.0, QS, None)
    assert "intent" in res.answers


@respx.mock
async def test_retry_then_success():
    route = respx.post(URL).mock(side_effect=[httpx.Response(503), httpx.Response(200, json=OK)])
    await _prov().decide(b"x", 1.0, QS, None)
    assert route.call_count == 2


@respx.mock
async def test_retry_after_over_budget():
    route = respx.post(URL).mock(return_value=httpx.Response(429, headers={"Retry-After": "5"}))
    with pytest.raises(ProviderError) as e:
        await _prov().decide(b"x", 1.0, QS, None)
    assert e.value.retryable and e.value.status == 429
    assert route.call_count == 1


@respx.mock
async def test_400_not_retried():
    route = respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {"code": "bad_question"}}))
    with pytest.raises(ProviderError) as e:
        await _prov().decide(b"x", 1.0, QS, None)
    assert route.call_count == 1 and not e.value.retryable and e.value.code == "bad_question"


@respx.mock
async def test_bearer_from_env(monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "dummy-token")
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=OK))
    await _prov(api_key_env="LOCAL_KEY").decide(b"x", 1.0, QS, None)
    assert route.calls[0].request.headers["authorization"] == "Bearer dummy-token"

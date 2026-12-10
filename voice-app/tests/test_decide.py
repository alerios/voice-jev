import base64
import json

import httpx
import respx

from voice_app.audio import SAMPLE_RATE
from voice_app.decide import DecideClient

URL = "http://engine:8088"
Q = {"intent": {"type": "noul", "instructions": "what did they say"}}


def _ok_body():
    return {
        "answers": {"intent": {"answer": "yes"}},
        "provider": "gemini", "model": "m", "requestId": "r1",
        "latencyMs": {"total": 321, "vendor": 300},
        "usage": {"estUsd": 0.0012, "inputTokens": 10},
    }


@respx.mock
async def test_request_shape():
    route = respx.post(f"{URL}/v1/decide").mock(return_value=httpx.Response(200, json=_ok_body()))
    await DecideClient(URL, "p1").decide(b"\x01\x02", "s1", Q)
    body = json.loads(route.calls[0].request.content)
    assert body["profile"] == "p1" and body["state"] == "s1" and body["questions"] == Q
    assert body["audio"]["format"] == "pcm_s16le"
    assert body["audio"]["sampleRate"] == SAMPLE_RATE == 8000
    assert base64.b64decode(body["audio"]["data"]) == b"\x01\x02"


@respx.mock
async def test_502_is_error_not_exception():
    respx.post(f"{URL}/v1/decide").mock(return_value=httpx.Response(
        502, json={"error": {"code": "vendor_down", "vendor": "x", "retryable": True}}))
    r = await DecideClient(URL, "p").decide(b"", "s", Q)
    assert not r.ok and r.error == "vendor_down" and r.answers == {}


@respx.mock
async def test_422_code():
    respx.post(f"{URL}/v1/decide").mock(return_value=httpx.Response(
        422, json={"error": {"code": "bad_audio", "reason": "x"}}))
    r = await DecideClient(URL, "p").decide(b"", "s", Q)
    assert not r.ok and r.error == "bad_audio"


@respx.mock
async def test_timeout_is_error():
    respx.post(f"{URL}/v1/decide").mock(side_effect=httpx.ReadTimeout("t"))
    r = await DecideClient(URL, "p").decide(b"", "s", Q)
    assert not r.ok and r.error == "timeout"


@respx.mock
async def test_connection_error_is_error():
    respx.post(f"{URL}/v1/decide").mock(side_effect=httpx.ConnectError("no"))
    r = await DecideClient(URL, "p").decide(b"", "s", Q)
    assert not r.ok and r.error


@respx.mock
async def test_ok_parses_answers_and_usage():
    respx.post(f"{URL}/v1/decide").mock(return_value=httpx.Response(200, json=_ok_body()))
    r = await DecideClient(URL, "p").decide(b"", "s", Q)
    assert r.ok and r.error is None
    assert r.answers == {"intent": {"answer": "yes"}}
    assert r.latency_ms == 321 and r.est_usd == 0.0012

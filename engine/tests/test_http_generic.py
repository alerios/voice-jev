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


from decision_engine.providers.http_generic import UrlPool  # noqa: E402

A, B, C = "http://a/v1/systemone", "http://b/v1/systemone", "http://c/v1/systemone"


def test_pool_prefers_least_inflight():
    p = UrlPool([A, B, C])
    assert [p.acquire(), p.acquire(), p.acquire()] == [A, B, C]
    p.release(B)
    assert p.acquire() == B


def test_pool_round_robins_ties():
    p = UrlPool([A, B, C])
    seen = []
    for _ in range(6):
        u = p.acquire()
        seen.append(u)
        p.release(u)
    assert sorted(seen) == [A, A, B, B, C, C]


def test_pool_skips_down_unless_all_down():
    p = UrlPool([A, B])
    p.mark_down(A)
    assert [p.acquire(), p.acquire()] == [B, B]
    p.mark_down(B)
    assert p.acquire() in (A, B)


def test_pool_down_expires(monkeypatch):
    t = [100.0]
    monkeypatch.setattr("decision_engine.providers.http_generic.time.monotonic", lambda: t[0])
    p = UrlPool([A, B], down_s=5.0)
    p.mark_down(A)
    assert p.acquire() == B
    p.release(B)
    t[0] += 6
    assert {p.acquire(), p.acquire()} == {A, B}


def test_urls_from_env(monkeypatch):
    monkeypatch.setenv("HTTP_GENERIC_URLS", f"{A}, {B}")
    monkeypatch.setenv("HTTP_GENERIC_URL", C)
    prov = build_provider("http_generic", "m", {"url": URL})
    assert prov._pool().urls == [A, B]


def test_urls_precedence(monkeypatch):
    monkeypatch.delenv("HTTP_GENERIC_URLS", raising=False)
    monkeypatch.setenv("HTTP_GENERIC_URL", C)
    assert build_provider("http_generic", "m", {"urls": [A]})._pool().urls == [A]
    assert build_provider("http_generic", "m", {"url": B})._pool().urls == [B]
    assert build_provider("http_generic", "m", {})._pool().urls == [C]


@respx.mock
async def test_connect_error_fails_over_to_next_url():
    ra = respx.post(A).mock(side_effect=httpx.ConnectError("refused"))
    rb = respx.post(B).mock(return_value=httpx.Response(200, json=OK))
    prov = build_provider("http_generic", "m", {"urls": [A, B]})
    res = await prov.decide(b"x", 1.0, QS, None)
    assert "intent" in res.answers and ra.call_count == 1 and rb.call_count == 1
    await prov.decide(b"x", 1.0, QS, None)
    assert ra.call_count == 1 and rb.call_count == 2  # A skipped while down
    assert all(n == 0 for n in prov._pool().inflight.values())


@respx.mock
async def test_connect_error_on_both_raises_and_releases():
    respx.post(A).mock(side_effect=httpx.ConnectTimeout("t"))
    respx.post(B).mock(side_effect=httpx.ConnectError("refused"))
    prov = build_provider("http_generic", "m", {"urls": [A, B]})
    with pytest.raises(ProviderError) as e:
        await prov.decide(b"x", 1.0, QS, None)
    assert e.value.code == "network"
    assert all(n == 0 for n in prov._pool().inflight.values())


@respx.mock
async def test_non_connect_error_does_not_fail_over():
    ra = respx.post(A).mock(return_value=httpx.Response(400, json={"error": {"code": "bad"}}))
    rb = respx.post(B).mock(return_value=httpx.Response(200, json=OK))
    prov = build_provider("http_generic", "m", {"urls": [A, B]})
    with pytest.raises(ProviderError):
        await prov.decide(b"x", 1.0, QS, None)
    assert ra.call_count == 1 and rb.call_count == 0
    assert all(n == 0 for n in prov._pool().inflight.values())


@respx.mock
async def test_single_url_connect_error_does_not_retry_same_url():
    r = respx.post(A).mock(side_effect=httpx.ConnectError("refused"))
    prov = build_provider("http_generic", "m", {"urls": [A]})
    with pytest.raises(ProviderError) as e:
        await prov.decide(b"x", 1.0, QS, None)
    assert e.value.code == "network"
    assert r.call_count == 1  # nothing to fail over to: the same URL is not hit again
    assert all(n == 0 for n in prov._pool().inflight.values())


def test_client_connect_timeout_is_short_by_default():
    t = build_provider("http_generic", "m", {"urls": [A], "timeout_s": 60})._timeout()
    assert t.connect == 3.0 and t.read == 60.0
    assert build_provider("http_generic", "m", {"urls": [A], "connect_timeout_s": 1})._timeout().connect == 1.0


@respx.mock
async def test_second_attempt_connect_failure_marks_down():
    respx.post(A).mock(side_effect=httpx.ConnectError("x"))
    respx.post(B).mock(side_effect=httpx.ConnectError("x"))
    prov = build_provider("http_generic", "m", {"urls": [A, B]})
    with pytest.raises(ProviderError):
        await prov.decide(b"x", 1.0, QS, None)
    assert set(prov._pool()._down_until) == {A, B}

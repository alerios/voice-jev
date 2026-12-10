"""Transfer webhook on transfer: POST, keep the media stream open until the call ends, fall back to hangup."""
import json
import logging
import re
import time
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from voice_app.app import Deps, create_app
from voice_app.audio import FRAME_BYTES, SAMPLE_RATE, load_wav
from voice_app.config import Settings
from voice_app.decide import DecideResult
from voice_app.tts import MockTts
from test_app_protocol import CLIPS, SID, new_session, pace, token_of

BASE = "http://hook.test:18080"
TOKEN = "s3cr3t-transfer-token-XYZ"
IID = "id-42"
URL = f"{BASE}/v1/calls/{{id}}/transfer".replace("{id}", IID)
URL_TEMPLATE = f"{BASE}/v1/calls/{{id}}/transfer"
HEADERS = {"headers": {"X-Anchor-Id": IID, "X-Other": "t1"}}


class ChangeDecide:
    async def decide(self, pcm, state, questions):
        qid = next(k for k, v in questions.items() if v["type"] == "choice")
        return DecideResult(ok=True, answers={
            qid: {"type": "choice", "choice": "change", "confidence": 0.95, "probabilities": {"change": 0.95}},
            "wants_human": {"type": "noul", "noul": 0.01},
            "frustration": {"type": "score", "score": "calm"},
        })


def make(tmp_path, enabled=True, max_wait=3600.0, unknown_wait=60.0, **extra):
    kw = {"transfer_webhook_url": URL_TEMPLATE, "transfer_webhook_token": TOKEN,
          "transfer_webhook_max_wait_s": max_wait,
          "transfer_webhook_unknown_max_wait_s": unknown_wait} if enabled else {}
    kw.update(extra)
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path), **kw)
    return create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=ChangeDecide()))


def drive_to_transfer(m):
    m.send_text(json.dumps({"callSid": SID, "sampleRate": SAMPLE_RATE}))
    for _ in range(20):
        m.receive_bytes()
    time.sleep(1.2)
    pace(m, load_wav(CLIPS / "confirm" / "yes-book-it.wav"))
    pace(m, b"\x00" * (SAMPLE_RATE * 2))


def wait_for(cond, secs=15.0):
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return False


def drain_to_close(m, secs=15.0):
    deadline = time.monotonic() + secs
    while time.monotonic() < deadline:
        msg = m.receive()
        if msg["type"] == "websocket.close":
            return msg["code"]
    return None


def test_transfer_posts_webhook_and_waits(tmp_path):
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(202, json={"transferId": "h1"}))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.called)
                req = route.calls.last.request
                assert req.headers["authorization"] == f"Bearer {TOKEN}"
                assert json.loads(req.content) == {"reason": "completed"}
                time.sleep(0.5)
                ctx = app.state.registry.get(SID)
                assert ctx is not None and not ctx.finished and not ctx.media.closed  # stream kept open
                ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
                assert drain_to_close(m) == 1000
            assert wait_for(lambda: app.state.registry.get(SID) is None)
            assert route.call_count == 1


def test_transfer_not_202_falls_back_to_hangup(tmp_path):
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(409))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000  # media closed -> actionHook -> hangup
            assert route.called
            ws.send_text(json.dumps({"type": "verb:hook", "msgid": "m2", "call_sid": SID, "hook": "voicejev", "data": {}}))
            assert json.loads(ws.receive_text())["data"] == [{"verb": "hangup"}]


def test_no_id_header_keeps_old_behaviour(tmp_path):
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(202, json={"transferId": "h1"}))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip={"headers": {"X-Other": "1"}}))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000
        assert not route.called


def test_disabled_keeps_old_behaviour(tmp_path):
    app = make(tmp_path, enabled=False)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(202, json={"transferId": "h1"}))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000
        assert not route.called


def test_token_never_logged(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    for side in (httpx.Response(500, text=f"bad {IID}"), httpx.ConnectError("boom")):
        app = make(tmp_path)
        with respx.mock(assert_all_called=False) as rx:
            route = rx.post(URL).mock(side_effect=[side] if isinstance(side, Exception) else None,
                                      return_value=None if isinstance(side, Exception) else side)
            with TestClient(app) as c, c.websocket_connect("/app") as ws:
                tok = token_of(new_session(ws, sip=HEADERS))
                with c.websocket_connect(f"/media/{tok}") as m:
                    drive_to_transfer(m)
                    assert drain_to_close(m) == 1000
            assert route.called
    assert TOKEN not in caplog.text
    assert TOKEN not in repr(Settings(transfer_webhook_token=TOKEN))


def test_lost_bye_hits_safety_cap(tmp_path):
    app = make(tmp_path, max_wait=0.5)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(202, json={"transferId": "h1"}))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)  # no call:status ever arrives
                assert drain_to_close(m) == 1000
            assert route.called
            assert wait_for(lambda: app.state.registry.get(SID) is None)
            assert 'voiceapp_calls_total{reason="transfer_timeout"} 1' in c.get("/metrics").text


# ------------------------------------------------- ambiguous outcomes (review I4)

def _fast_retries(monkeypatch):
    import voice_app.app as appmod
    monkeypatch.setattr(appmod, "TRANSFER_RETRY_DELAY_S", 0.05)
    monkeypatch.setattr(appmod, "TRANSFER_TIMEOUT_S", 1.0)


def test_read_timeout_then_202_retries_with_same_key_and_keeps_stream(tmp_path, monkeypatch):
    """A timeout after the request was sent is "unknown": retry with the same Idempotency-Key, never hang up."""
    _fast_retries(monkeypatch)
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=[httpx.ReadTimeout("slow 202"),
                                               httpx.Response(202, json={"transferId": "h1"})])
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.call_count == 2)
                keys = [call.request.headers.get("idempotency-key") for call in route.calls]
                assert keys[0] and keys[0] == keys[1], keys
                time.sleep(0.3)
                ctx = app.state.registry.get(SID)
                assert ctx is not None and ctx.transferred and not ctx.media.closed
                ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
                assert drain_to_close(m) == 1000
            assert route.call_count == 2


def test_still_ambiguous_keeps_stream_open_under_the_cap(tmp_path, monkeypatch):
    """Every attempt ends ambiguously: keep the stream (the transfer may be in progress) until the call ends."""
    _fast_retries(monkeypatch)
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=httpx.RemoteProtocolError("peer closed after send"))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.call_count >= 3)
                time.sleep(0.5)
                assert route.call_count == 3, "bounded retries"
                ctx = app.state.registry.get(SID)
                assert ctx is not None and ctx.transferred and not ctx.media.closed, "no hangup mid-transfer"
                ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
                assert drain_to_close(m) == 1000


def test_ambiguous_then_409_is_not_a_refusal(tmp_path, monkeypatch):
    """After an ambiguous attempt a 409 means another transfer is pending (ours would replay as 202): keep the stream."""
    _fast_retries(monkeypatch)
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=[httpx.ReadTimeout("slow"), httpx.Response(409)])
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.call_count == 2)
                time.sleep(0.3)
                ctx = app.state.registry.get(SID)
                assert ctx is not None and ctx.transferred and not ctx.media.closed
                ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
                assert drain_to_close(m) == 1000


def test_connect_error_is_not_sent_and_falls_back_at_once(tmp_path, monkeypatch):
    """A connect failure means the POST never left: fall back to hangup, no retry."""
    _fast_retries(monkeypatch)
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=httpx.ConnectError("refused"))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000
            assert route.call_count == 1
            ws.send_text(json.dumps({"type": "verb:hook", "msgid": "m2", "call_sid": SID, "hook": "voicejev", "data": {}}))
            assert json.loads(ws.receive_text())["data"] == [{"verb": "hangup"}]


def test_ambiguous_then_5xx_is_refused_and_hangs_up(tmp_path, monkeypatch):
    """A landed request replays as 202, so a 5xx on the same-key retry means nothing is pending: fall back."""
    _fast_retries(monkeypatch)
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=[httpx.ReadTimeout("slow"), httpx.Response(503)])
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000
            assert route.call_count == 2
            ws.send_text(json.dumps({"type": "verb:hook", "msgid": "m2", "call_sid": SID, "hook": "voicejev", "data": {}}))
            assert json.loads(ws.receive_text())["data"] == [{"verb": "hangup"}]


def test_unknown_outcome_falls_back_after_the_short_cap(tmp_path, monkeypatch):
    """Still ambiguous: the stream is kept only for the unknown cap (not the 3600 s accepted cap), then hang up."""
    _fast_retries(monkeypatch)
    app = make(tmp_path, unknown_wait=1.0)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(side_effect=httpx.RemoteProtocolError("peer closed after send"))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip=HEADERS))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.call_count == 3)
                ctx = app.state.registry.get(SID)
                assert ctx is not None and ctx.transferred and not ctx.media.closed
                assert drain_to_close(m) == 1000
            ws.send_text(json.dumps({"type": "verb:hook", "msgid": "m2", "call_sid": SID, "hook": "voicejev", "data": {}}))
            assert json.loads(ws.receive_text())["data"] == [{"verb": "hangup"}]


# ------------------------------------------------- URL template, id header, body template

def test_transfer_url_quotes_id_and_body_escapes_reason(tmp_path):
    from voice_app.app import build_transfer_request
    s = Settings(transfer_webhook_url=URL_TEMPLATE, transfer_webhook_token=TOKEN)
    url, body = build_transfer_request(s, {"X-Anchor-Id": "a/b?c#d é"}, 'say "hi"')
    assert url == f"{BASE}/v1/calls/a%2Fb%3Fc%23d%20%C3%A9/transfer"
    assert json.loads(body) == {"reason": 'say "hi"'}
    # backslashes and control characters stay valid JSON too
    _, body = build_transfer_request(s, {"X-Anchor-Id": "x"}, 'a\\b\nc')
    assert json.loads(body)["reason"] == 'a\\b\nc'
    # a custom nested template
    nested = Settings(transfer_webhook_url=URL_TEMPLATE, transfer_webhook_token=TOKEN,
                      transfer_webhook_body='{"outcome":"handed_over","context":{"reason":"{reason}"}}')
    _, body = build_transfer_request(nested, {"X-Anchor-Id": "x"}, 'say "hi"')
    assert json.loads(body) == {"outcome": "handed_over", "context": {"reason": 'say "hi"'}}


def test_build_transfer_request_disabled_cases():
    from voice_app.app import build_transfer_request
    ok = {"X-Anchor-Id": "x"}
    assert build_transfer_request(Settings(transfer_webhook_url=URL_TEMPLATE), ok, "r") is None  # no token
    assert build_transfer_request(Settings(transfer_webhook_token=TOKEN), ok, "r") is None  # no url
    s = Settings(transfer_webhook_url=URL_TEMPLATE, transfer_webhook_token=TOKEN)
    assert build_transfer_request(s, {}, "r") is None
    assert build_transfer_request(s, {"X-Anchor-Id": "  "}, "r") is None
    assert build_transfer_request(s, {"x-anchor-id": " x "}, "r")[0] == f"{BASE}/v1/calls/x/transfer"


def test_missing_id_header_hangs_up(tmp_path):
    app = make(tmp_path)
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(re.compile(r".*")).mock(return_value=httpx.Response(202))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip={"headers": {"X-Anchor-Id": "  "}}))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert drain_to_close(m) == 1000
        assert not route.called


def test_custom_id_header_name(tmp_path, monkeypatch):
    monkeypatch.setattr("voice_app.config.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("TRANSFER_WEBHOOK_URL", URL_TEMPLATE)
    monkeypatch.setenv("TRANSFER_WEBHOOK_TOKEN", TOKEN)
    monkeypatch.setenv("TRANSFER_WEBHOOK_ID_HEADER", "X-Acme-Call")
    s = Settings.from_env()
    assert s.transfer_webhook_id_header == "X-Acme-Call"
    app = create_app(Settings(**{**s.__dict__, "tts_provider": "mock", "dialogue": "confirm_only",
                                 "calls_dir": str(tmp_path)}),
                     Deps(tts=MockTts(ms_per_char=20), decide=ChangeDecide()))
    with respx.mock(assert_all_called=False) as rx:
        route = rx.post(URL).mock(return_value=httpx.Response(202))
        with TestClient(app) as c, c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws, sip={"headers": {"x-acme-call": IID}}))
            with c.websocket_connect(f"/media/{tok}") as m:
                drive_to_transfer(m)
                assert wait_for(lambda: route.called)
                ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
                assert drain_to_close(m) == 1000


def test_blank_env_values_fall_back(monkeypatch):
    monkeypatch.setattr("voice_app.config.load_dotenv", lambda *a, **k: False)
    for k in ("URL", "ID_HEADER", "TOKEN", "BODY", "MAX_WAIT_S", "UNKNOWN_MAX_WAIT_S"):
        monkeypatch.setenv(f"TRANSFER_WEBHOOK_{k}", " ")
    s, d = Settings.from_env(), Settings()
    for f in ("transfer_webhook_url", "transfer_webhook_id_header", "transfer_webhook_token",
              "transfer_webhook_body", "transfer_webhook_max_wait_s", "transfer_webhook_unknown_max_wait_s"):
        assert getattr(s, f) == getattr(d, f), f
    assert d.transfer_webhook_id_header == "X-Anchor-Id"


def test_invalid_body_template_rejected_at_startup(tmp_path):
    with pytest.raises(ValueError, match="TRANSFER_WEBHOOK_BODY"):
        Settings(transfer_webhook_body='{"outcome": {reason}}')
    with pytest.raises(ValueError):
        create_app(Settings(tts_provider="mock", calls_dir=str(tmp_path), transfer_webhook_body="not json {reason}"))
    Settings(transfer_webhook_body='{"r":"{reason}","n":1}')  # valid templates pass


# ------------------------------------------------- cleartext webhook warning

def test_cleartext_webhook_detection():
    from voice_app.app import transfer_webhook_in_clear as clear
    assert clear("http://hooks.example/v1/calls/{id}/transfer")
    assert clear("http://10.0.0.5:8080/{id}")
    assert not clear("https://hooks.example/v1/calls/{id}/transfer")
    assert not clear("http://127.0.0.1:9000/{id}")
    assert not clear("http://127.8.0.1/{id}")
    assert not clear("http://[::1]:9000/{id}")
    assert not clear("http://localhost:9000/{id}")
    assert not clear("")


def test_cleartext_webhook_warns_at_startup(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="voice_app.app")
    create_app(Settings(tts_provider="mock", calls_dir=str(tmp_path), transfer_webhook_token=TOKEN,
                        transfer_webhook_url="http://hooks.example/v1/calls/{id}/transfer"))
    msgs = [r.getMessage() for r in caplog.records if "in clear" in r.getMessage()]
    assert len(msgs) == 1 and TOKEN not in msgs[0]
    caplog.clear()
    create_app(Settings(tts_provider="mock", calls_dir=str(tmp_path), transfer_webhook_token=TOKEN,
                        transfer_webhook_url="https://hooks.example/v1/calls/{id}/transfer"))
    assert not [r for r in caplog.records if "in clear" in r.getMessage()]

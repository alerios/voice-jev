"""App socket + media endpoint protocol tests (FastAPI TestClient websockets, real-time paced audio)."""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice_app.app import Deps, create_app
from voice_app.audio import FRAME_BYTES, SAMPLE_RATE, frames, load_wav
from voice_app.config import Settings
from voice_app.decide import DecideResult
from voice_app.tts import MockTts

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "silero_vad.onnx"
CLIPS = ROOT.parent / "data" / "clips"

SID = "call-abc-1"


class FakeDecide:
    def __init__(self, delay: float = 0.0):
        self.calls = 0
        self.delay = delay
        self.requests = []

    async def decide(self, pcm, state, questions):
        import asyncio

        self.calls += 1
        self.requests.append(dict(questions))
        if self.delay:
            await asyncio.sleep(self.delay)
        qid = next(k for k, v in questions.items() if v["type"] == "choice")
        return DecideResult(
            ok=True,
            answers={
                qid: {"type": "choice", "choice": "yes", "confidence": 0.95, "probabilities": {"yes": 0.95}},
                "wants_human": {"type": "noul", "noul": 0.01},
                "frustration": {"type": "score", "score": "calm"},
            },
        )


def make(tmp_path, **kw):
    kw.setdefault("dialogue", "confirm_only")
    s = Settings(tts_provider="mock", calls_dir=str(tmp_path), **kw)
    decide = FakeDecide()
    app = create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=decide))
    return app, decide


def new_session(ws, sid=SID, **data):
    ws.send_text(json.dumps({"type": "session:new", "msgid": "m1", "call_sid": sid, "data": data}))
    return json.loads(ws.receive_text())


def token_of(ack):
    return ack["data"][0]["url"].rsplit("/media/", 1)[1]


def pace(ws, pcm: bytes):
    t0 = time.monotonic()
    for i, f in enumerate(frames(pcm)):
        ws.send_bytes(f)
        d = t0 + (i + 1) * 0.02 - time.monotonic()
        if d > 0:
            time.sleep(d)


def test_healthz(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}


def test_session_new_acks_listen_8k(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ack = new_session(ws)
        assert ack["type"] == "ack" and ack["msgid"] == "m1"
        a = ack["data"][0]
        assert a["verb"] == "listen" and a["sampleRate"] == SAMPLE_RATE == 8000 and a["mixType"] == "mono"
        assert a["bidirectionalAudio"] == {"enabled": True, "streaming": True, "sampleRate": SAMPLE_RATE, "maxBufferMs": 60000}
        assert a["vad"]["enabled"] is True
        assert a["passDtmf"] is True and a["actionHook"] == "voicejev"
        assert a["url"].startswith("ws://localhost:8100/media/") and len(token_of(ack)) >= 20


def test_full_call_confirm_only_books_and_closes(tmp_path):
    app, decide = make(tmp_path)
    with TestClient(app) as c:
        with c.websocket_connect("/app", subprotocols=["ws.jambonz.org"]) as ws:
            ack = new_session(ws)
            tok = token_of(ack)
            with c.websocket_connect(f"/media/{tok}") as m:
                m.send_text(json.dumps({"callSid": SID, "sampleRate": SAMPLE_RATE}))
                first = m.receive_bytes()
                assert len(first) == FRAME_BYTES
                # drain the prompt (barge-in off in confirm node), then speak
                n = 1
                while n < 20:  # prompt is long enough for >20 frames
                    m.receive_bytes()
                    n += 1
                # prompt playback must finish before capture is used (bargeIn False); wait it out
                time.sleep(1.2)
                pace(m, load_wav(CLIPS / "confirm" / "yes-book-it.wav"))
                pace(m, b"\x00" * (SAMPLE_RATE * 2))
                # goodbye prompt then close 1000
                code = None
                deadline = time.monotonic() + 15
                frames_after = 0
                while time.monotonic() < deadline:
                    msg = m.receive()
                    if msg["type"] == "websocket.close":
                        code = msg["code"]
                        break
                    if msg.get("bytes"):
                        frames_after += 1
                assert code == 1000
                assert frames_after > 10
            ws.send_text(json.dumps({"type": "verb:hook", "msgid": "m2", "call_sid": SID, "hook": "voicejev", "data": {}}))
            assert json.loads(ws.receive_text()) == {"type": "ack", "msgid": "m2", "data": [{"verb": "hangup"}]}
            ws.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
    log = json.loads((tmp_path / f"{SID}.json").read_text())
    assert log["reason"] == "booked"
    assert decide.calls == 1


def test_unknown_token_closed_4404(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/media/nope") as m:
        assert m.receive()["code"] == 4404


def test_token_single_use_and_registry_cleaned(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c:
        with c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws))
            assert c.app.state.registry.size() == 1
            with c.websocket_connect(f"/media/{tok}") as m:
                m.send_text("{}")
                m.receive_bytes()
                with c.websocket_connect(f"/media/{tok}") as m2:
                    assert m2.receive()["code"] == 4404
            deadline = time.monotonic() + 3
            while c.app.state.registry.size() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert c.app.state.registry.size() == 0
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:  # forget() precedes the log write; poll for it
                try:
                    if json.loads((tmp_path / f"{SID}.json").read_text())["reason"]:
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.02)
    log = json.loads((tmp_path / f"{SID}.json").read_text())
    assert log["reason"] == "media_closed"


def test_unknown_and_malformed_messages_ignored(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ws.send_text("not json {")
        ws.send_text("[1,2]")
        ws.send_text(json.dumps({"type": "weird:thing", "msgid": "x"}))
        ws.send_text(json.dumps({"type": "call:status", "call_sid": "ghost", "data": {"call_status": "completed"}}))
        assert new_session(ws)["type"] == "ack"  # socket still alive


class BlockingDecide:
    def __init__(self):
        self.calls = 0
        self.cancelled = False
        self.completed = False
        self.release = None

    async def decide(self, pcm, state, questions):
        import asyncio

        self.calls += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.completed = True


def test_engine_drop_mid_turn_closes_log_media_closed(tmp_path):
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path))
    decide = BlockingDecide()
    app = create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=decide))
    with TestClient(app) as c:
        with c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws))
            with c.websocket_connect(f"/media/{tok}") as m:
                m.send_text("{}")
                m.receive_bytes()
                time.sleep(1.2)
                pace(m, load_wav(CLIPS / "confirm" / "yes-book-it.wav"))
                deadline = time.monotonic() + 5
                while decide.calls < 1 and time.monotonic() < deadline:
                    pace(m, b"\x00" * FRAME_BYTES)
                assert decide.calls == 1  # the decide is in flight; now the engine drops the socket
            deadline = time.monotonic() + 3
            while c.app.state.registry.size() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert c.app.state.registry.size() == 0
            time.sleep(0.2)
    assert decide.cancelled and not decide.completed
    log = json.loads((tmp_path / f"{SID}.json").read_text())
    assert log["reason"] == "media_closed"
    assert log["turns"] == []


def test_two_concurrent_calls_both_book(tmp_path):
    app, decide = make(tmp_path)
    with TestClient(app) as c:
        with c.websocket_connect("/app") as ws1, c.websocket_connect("/app") as ws2:
            t1 = token_of(new_session(ws1, sid="call-A"))
            t2 = token_of(new_session(ws2, sid="call-B"))
            with c.websocket_connect(f"/media/{t1}") as m1, c.websocket_connect(f"/media/{t2}") as m2:
                for m in (m1, m2):
                    m.send_text("{}")
                    m.receive_bytes()
                time.sleep(1.2)
                import threading

                pcm = load_wav(CLIPS / "confirm" / "yes-book-it.wav") + b"\x00" * (SAMPLE_RATE * 2)
                th = [threading.Thread(target=pace, args=(m, pcm)) for m in (m1, m2)]
                [t.start() for t in th]
                [t.join() for t in th]
                for m in (m1, m2):
                    deadline, code = time.monotonic() + 15, None
                    while time.monotonic() < deadline:
                        msg = m.receive()
                        if msg["type"] == "websocket.close":
                            code = msg["code"]
                            break
                    assert code == 1000
    for sid in ("call-A", "call-B"):
        assert json.loads((tmp_path / f"{sid}.json").read_text())["reason"] == "booked"
    assert decide.calls == 2


def test_binary_frame_on_app_socket_ignored(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ws.send_bytes(b"\x00\x01")
        assert new_session(ws)["type"] == "ack"


def test_non_voicejev_hook_acks_empty(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ws.send_text(json.dumps({"type": "verb:hook", "msgid": "h", "call_sid": SID, "hook": "other", "data": {}}))
        assert json.loads(ws.receive_text()) == {"type": "ack", "msgid": "h", "data": []}


def test_redaction_filter_hides_token_through_real_formatter():
    import logging

    from uvicorn.logging import AccessFormatter

    from voice_app.app import install_log_redaction

    install_log_redaction()
    install_log_redaction()
    assert sum(type(f).__name__ == "RedactMediaToken" for f in logging.getLogger("uvicorn.access").filters) == 1
    acc = logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
        ("1.2.3.4:5", "GET", "/media/SECRETtok-en_1?x=1", "1.1", 404), None,
    )
    for f in logging.getLogger("uvicorn.access").filters:
        f.filter(acc)
    out = AccessFormatter("%(client_addr)s - \"%(request_line)s\" %(status_code)s", use_colors=False).format(acc)
    assert "SECRET" not in out and "/media/<redacted>" in out
    err = logging.LogRecord("uvicorn.error", logging.INFO, "", 0, "WebSocket %s [accepted]", ("/media/SECRETtok-en_1",), None)
    for f in logging.getLogger("uvicorn.error").filters:
        f.filter(err)
    assert "SECRET" not in err.getMessage() and "/media/<redacted>" in err.getMessage()


def test_http_get_media_token_access_log_redacted(tmp_path):
    import io
    import logging

    import uvicorn.logging

    app, _ = make(tmp_path)
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(uvicorn.logging.AccessFormatter("%(client_addr)s - \"%(request_line)s\" %(status_code)s", use_colors=False))
    lg = logging.getLogger("uvicorn.access")
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        with TestClient(app):
            lg.info('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/media/SECRETtok-en_1", "1.1", 404)
    finally:
        lg.removeHandler(h)
    assert "SECRET" not in buf.getvalue() and "/media/<redacted>" in buf.getvalue()
    assert "Logging error" not in buf.getvalue()


async def test_shutdown_waits_for_finish_tasks():
    import asyncio

    from voice_app.app import CallRegistry

    reg = CallRegistry()
    done = []

    async def slow_finish():
        await asyncio.sleep(0.3)
        done.append(1)

    reg.spawn(slow_finish(), "finish:x")
    await reg.shutdown()
    assert done == [1] and not reg._bg


def test_app_logs_never_contain_token(tmp_path, caplog):
    import logging

    caplog.set_level(logging.DEBUG)
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ack = new_session(ws)
        tok = token_of(ack)
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text("{}")
            m.receive_bytes()
        with c.websocket_connect(f"/media/{tok}") as m2:
            m2.receive()
        time.sleep(0.2)
    assert tok not in caplog.text


async def test_finish_failure_logged_and_shutdown_clean(caplog):
    import asyncio

    from voice_app.app import CallRegistry

    reg = CallRegistry()

    async def boom():
        raise ValueError("kaboom")

    reg.spawn(boom(), "finish:x")
    await asyncio.sleep(0.05)
    assert "background task finish:x failed" in caplog.text
    reg.spawn(asyncio.sleep(60), "slow")
    await reg.shutdown()
    assert not reg._bg


def test_unconnected_call_expires(tmp_path):
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path), media_connect_timeout_s=0.2)
    app = create_app(s, Deps(tts=MockTts(), decide=FakeDecide()))
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        new_session(ws)
        assert c.app.state.registry.size() == 1
        time.sleep(0.6)
        assert c.app.state.registry.size() == 0
    assert json.loads((tmp_path / f"{SID}.json").read_text())["reason"] == "media_timeout"


def test_call_status_from_other_socket_ignored(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as owner:
        tok = token_of(new_session(owner))
        with c.websocket_connect("/app") as other:
            other.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
            time.sleep(0.3)
            assert c.app.state.registry.get(SID) is not None  # not ended by a foreign socket
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text("{}")
            m.receive_bytes()
            owner.send_text(json.dumps({"type": "call:status", "call_sid": SID, "data": {"call_status": "completed"}}))
            time.sleep(0.3)
            assert c.app.state.registry.get(SID) is None  # the owner can


def test_oversized_app_message_closes_1009(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ws.send_text("x" * (256 * 1024 + 1))
        assert ws.receive()["code"] == 1009


def test_oversized_media_frame_closes_1009(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = token_of(new_session(ws))
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text("{}")
            m.send_bytes(b"\x00" * ((1 << 20) + 1))
            deadline = time.monotonic() + 5
            code = None
            while time.monotonic() < deadline:
                msg = m.receive()
                if msg["type"] == "websocket.close":
                    code = msg["code"]
                    break
            assert code == 1009


def test_end_reason_wins_over_media_closed_label(tmp_path):
    import asyncio

    from voice_app.app import CallContext, CallRegistry
    from voice_app.metrics import Metrics

    async def go():
        m = Metrics()
        reg = CallRegistry(m)
        ctx = CallContext("c1", "tok", reg)
        reg.add(ctx)
        await ctx.end_call("booked")  # closes media (no socket) and spawns finish
        await ctx.finish("media_closed")  # the media handler's finally getting there first
        out = m.render()
        out = out.decode() if isinstance(out, bytes) else out
        assert 'voiceapp_calls_total{reason="booked"} 1' in out
        assert 'voiceapp_calls_total{reason="media_closed"} 0' in out

    asyncio.run(go())


async def test_no_pump_created_after_finish(tmp_path):
    from voice_app.app import CallContext, CallRegistry

    ctx = CallContext("c2", "tok", CallRegistry())
    await ctx.finish("media_closed")
    assert ctx.finished and ctx.pump is None


def test_outbound_session_uses_outbound_dialogue(tmp_path):
    app, decide = make(tmp_path, dialogue="confirm_only", dialogue_outbound="outbound_amd")
    with TestClient(app) as c, c.websocket_connect("/app", subprotocols=["ws.jambonz.org"]) as ws:
        tok = token_of(new_session(ws, direction="outbound"))
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": SID, "sampleRate": SAMPLE_RATE}))
            time.sleep(0.5)  # no prompt audio: the first node has nothing to say
            pace(m, load_wav(CLIPS / "confirm" / "yes-book-it.wav"))
            pace(m, b"\x00" * (SAMPLE_RATE * 4))  # who has endSilenceMs 1500
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not decide.requests:
                msg = m.receive()
                assert not msg.get("bytes") or not any(msg["bytes"]), "unexpected prompt audio"
                if msg["type"] == "websocket.close":
                    break
    assert decide.requests and "who" in decide.requests[0] and "confirm" not in decide.requests[0]


def test_engine_call_id_in_call_log(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        new_session(ws, call_id="abc")
        new_session(ws, sid="CA-no-id")
    assert json.loads((tmp_path / f"{SID}.json").read_text())["engineCallId"] == "abc"
    assert json.loads((tmp_path / "CA-no-id.json").read_text())["engineCallId"] == ""

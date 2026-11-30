"""App socket + media endpoint protocol tests (FastAPI TestClient websockets, real-time paced audio)."""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice_app.app import Deps, create_app
from voice_app.audio import FRAME_BYTES, frames, load_wav_16k
from voice_app.config import Settings
from voice_app.decide import DecideResult
from voice_app.tts import MockTts

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "silero_vad.onnx"
CLIPS = ROOT.parent / "data" / "clips"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="silero model missing")

SID = "call-abc-1"


class FakeDecide:
    def __init__(self, delay: float = 0.0):
        self.calls = 0
        self.delay = delay

    async def decide(self, pcm16k, state, questions):
        import asyncio

        self.calls += 1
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
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path), **kw)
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


def test_session_new_acks_listen_16k(tmp_path):
    app, _ = make(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        ack = new_session(ws)
        assert ack["type"] == "ack" and ack["msgid"] == "m1"
        a = ack["data"][0]
        assert a["verb"] == "listen" and a["sampleRate"] == 16000 and a["mixType"] == "mono"
        assert a["bidirectionalAudio"] == {"enabled": True, "streaming": True, "sampleRate": 16000}
        assert a["passDtmf"] is True and a["actionHook"] == "voicejev"
        assert a["url"].startswith("ws://localhost:8100/media/") and len(token_of(ack)) >= 20


def test_full_call_confirm_only_books_and_closes(tmp_path):
    app, decide = make(tmp_path)
    with TestClient(app) as c:
        with c.websocket_connect("/app", subprotocols=["ws.jambonz.org"]) as ws:
            ack = new_session(ws)
            tok = token_of(ack)
            with c.websocket_connect(f"/media/{tok}") as m:
                m.send_text(json.dumps({"callSid": SID, "sampleRate": 16000}))
                first = m.receive_bytes()
                assert len(first) == FRAME_BYTES
                # drain the prompt (barge-in off in confirm node), then speak
                n = 1
                while n < 20:  # prompt is long enough for >20 frames
                    m.receive_bytes()
                    n += 1
                # prompt playback must finish before capture is used (bargeIn False); wait it out
                time.sleep(1.2)
                pace(m, load_wav_16k(CLIPS / "confirm" / "yes-book-it.wav"))
                pace(m, b"\x00" * 32000)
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


def test_media_drop_mid_turn_closes_log_media_closed(tmp_path):
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path))
    decide = FakeDecide(delay=2.0)
    app = create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=decide))
    with TestClient(app) as c:
        with c.websocket_connect("/app") as ws:
            tok = token_of(new_session(ws))
            with c.websocket_connect(f"/media/{tok}") as m:
                m.send_text("{}")
                m.receive_bytes()
                time.sleep(1.2)
                pace(m, load_wav_16k(CLIPS / "confirm" / "yes-book-it.wav"))
                pace(m, b"\x00" * 32000)  # decide now pending (2 s)
                time.sleep(0.3)
            time.sleep(0.2)
            assert c.app.state.registry.size() == 0
        time.sleep(2.2)
    log = json.loads((tmp_path / f"{SID}.json").read_text())
    assert log["reason"] == "media_closed"
    assert log["turns"] == []  # the pending decide result was never used


def test_unconnected_call_expires(tmp_path):
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path), media_connect_timeout_s=0.2)
    app = create_app(s, Deps(tts=MockTts(), decide=FakeDecide()))
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        new_session(ws)
        assert c.app.state.registry.size() == 1
        time.sleep(0.6)
        assert c.app.state.registry.size() == 0

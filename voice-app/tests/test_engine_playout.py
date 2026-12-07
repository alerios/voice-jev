"""EnginePlayout: the engine paces the prompt; voice-app waits on mark events."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from voice_app.app import Deps, create_app
from voice_app.config import Settings
from voice_app.decide import DecideResult
from voice_app.tts import MockTts
from voice_app.turns import EnginePlayout


class Wire:
    def __init__(self):
        self.audio: list[bytes] = []
        self.texts: list[dict] = []
        self.order: list[str] = []

    async def send_audio(self, b: bytes) -> None:
        self.audio.append(b)
        self.order.append("a")

    async def send_text(self, o: dict) -> None:
        self.texts.append(o)
        self.order.append("t")


@pytest.fixture
async def ep():
    w = Wire()
    p = EnginePlayout(w.send_audio, w.send_text)
    p.wire = w
    yield p
    await p.aclose()


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_play_sends_chunks_then_mark(ep):
    ep.play(b"\x01" * (262144 * 2 + 100))
    await settle()
    assert [len(a) for a in ep.wire.audio] == [262144, 262144, 100]
    assert ep.wire.texts == [{"type": "mark", "name": "p1"}]
    assert ep.wire.order == ["a", "a", "a", "t"]
    ep.play(b"\x01" * 640)
    await settle()
    assert ep.wire.texts[-1] == {"type": "mark", "name": "p2"}


async def test_drained_returns_at_once_when_idle(ep):
    await asyncio.wait_for(ep.drained(), 0.5)


async def test_drained_waits_for_played(ep):
    ep.play(b"\x01" * 640)
    t = asyncio.ensure_future(ep.drained())
    await settle()
    assert not t.done()
    ep.on_mark("p1", "played")
    await asyncio.wait_for(t, 0.5)


async def test_kill_resolves_on_cleared(ep):
    ep.play(b"\x01" * 640)
    await settle()
    ep.stop()
    t = asyncio.ensure_future(ep.drained())
    await settle()
    assert not t.done()  # stop sends nothing itself; waits for the engine's cleared
    ep.on_mark("p1", "cleared")
    await asyncio.wait_for(t, 0.5)


async def test_drained_resolves_on_stream_close(ep):
    ep.play(b"\x01" * 640)
    ep.play(b"\x01" * 640)
    t = asyncio.ensure_future(ep.drained())
    await settle()
    assert not t.done()
    ep.closed()
    await asyncio.wait_for(t, 0.5)


async def test_two_prompts_wait_for_last_mark(ep):
    ep.play(b"\x01" * 640)
    ep.play(b"\x01" * 640)
    t = asyncio.ensure_future(ep.drained())
    await settle()
    ep.on_mark("p1", "played")
    await settle()
    assert not t.done()
    ep.on_mark("p2", "played")
    await asyncio.wait_for(t, 0.5)


async def test_unknown_mark_ignored(ep):
    ep.on_mark("zzz", "played")
    ep.on_mark("p9", "cleared")


async def test_send_failure_resolves_drained():
    async def bad(_):
        raise RuntimeError("socket gone")

    w = Wire()
    p = EnginePlayout(bad, w.send_text)
    p.play(b"\x01" * 640)
    await asyncio.wait_for(p.drained(), 0.5)
    await p.aclose()


class FakeDecide:
    async def decide(self, pcm16k, state, questions):
        return DecideResult(ok=True, answers={}, latency_ms=1, est_usd=0.0)


def _first_binary(m):
    while True:
        msg = m.receive()
        if msg.get("bytes") is not None:
            return msg["bytes"]


def _app(tmp_path):
    s = Settings(tts_provider="mock", calls_dir=str(tmp_path), dialogue="confirm_only")
    return create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=FakeDecide()))


def _tok(ws):
    ws.send_text(json.dumps({"type": "session:new", "msgid": "m1", "call_sid": "c1", "data": {}}))
    return json.loads(ws.receive_text())["data"][0]["url"].rsplit("/media/", 1)[1]


def test_capabilities_marks_false_uses_pacer(tmp_path):
    app = _app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        with c.websocket_connect(f"/media/{_tok(ws)}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": 16000, "capabilities": {"vad": True, "marks": False}}))
            assert len(_first_binary(m)) == 640  # paced 20 ms frames
            assert not isinstance(app.state.registry.get("c1").engine._pacer, EnginePlayout)


def test_capabilities_marks_true_sends_whole_prompt_then_mark(tmp_path):
    app = _app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        with c.websocket_connect(f"/media/{_tok(ws)}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": 16000, "capabilities": {"vad": True, "marks": True}}))
            assert len(_first_binary(m)) > 640  # not 20 ms frames
            mark = json.loads(m.receive_text())
            assert mark["type"] == "mark" and mark["name"].startswith("p")
            ctx = app.state.registry.get("c1")
            assert isinstance(ctx.engine._pacer, EnginePlayout)
            m.send_text(json.dumps({"event": "mark", "name": mark["name"], "state": "played"}))

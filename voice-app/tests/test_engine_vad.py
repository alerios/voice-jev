"""Engine-VAD path: voice-app consumes the engine's speech events and one binary clip per utterance.
Scripted fake media port and fake decide; no model, no real audio."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from voice_app.app import CallContext, CallRegistry, Deps, create_app
from voice_app.audio import FRAME_BYTES, SAMPLE_RATE
from voice_app.config import Settings
from voice_app.decide import DecideResult
from voice_app.metrics import Metrics
from voice_app.tts import MockTts
from voice_app.turns import Decision, Listen, Turn, TurnEngine

Q = {"slot": {"type": "choice", "instructions": "which", "options": {"a": "A", "b": "B"}}}
CLIP = b"\x01\x00" * SAMPLE_RATE  # 1 s


class FakeMedia:
    def __init__(self):
        self.texts: list[dict] = []
        self.kills = 0

    async def send_audio(self, frame: bytes) -> None:
        pass

    async def kill_audio(self) -> None:
        self.kills += 1

    async def send_text(self, obj: dict) -> None:
        self.texts.append(obj)


class FakeDecide:
    def __init__(self):
        self.calls: list[bytes] = []

    async def decide(self, pcm, state, questions):
        self.calls.append(pcm)
        return DecideResult(ok=True, answers={"slot": {"choice": "a"}}, latency_ms=5, est_usd=0.0)


class StubDetector:
    default_end_silence_ms = 600

    def reset(self):
        pass


class H:
    def __init__(self, trailing=None):
        self.media, self.decide = FakeMedia(), FakeDecide()
        self.results: list = []
        self.got = asyncio.Event()
        self.engine = TurnEngine(self.media, MockTts(ms_per_char=1), self.decide, StubDetector(), "v", self._res,
                                 engine_vad=True, vad_trailing_ms=trailing)

    async def _res(self, r):
        self.results.append(r)
        self.got.set()

    async def wait(self, t=3.0):
        await asyncio.wait_for(self.got.wait(), t)
        return self.results[-1]

    def vad(self, type_, **kw):
        return self.engine.on_vad_event({"event": "vad", "type": type_, **kw})


@pytest.fixture
async def h():
    x = H()
    yield x
    await x.engine.close()


def turn(say=(), mode="utterance", bargeIn=True, **kw) -> Turn:
    return Turn(turnId="t1", say=list(say), bargeIn=bargeIn,
                listen=Listen(mode=mode, state="S", questions=Q, **kw))


async def settle(n=3):
    for _ in range(n):
        await asyncio.sleep(0)


async def test_turn_start_sends_vad_reset_and_config(h):
    await h.engine.start(turn(endSilenceMs=800, maxUtteranceMs=9000))
    assert h.media.texts[-1] == {"type": "vad", "reset": True, "armed": True, "endSilenceMs": 800,
                                 "maxUtteranceMs": 9000, "trailingMs": 800}
    await h.engine.start(turn(mode="utterance"))
    assert h.media.texts[-1]["endSilenceMs"] == 600 and h.media.texts[-1]["maxUtteranceMs"] == 12000
    await h.engine.start(turn(mode="window", windowMs=2500))
    assert h.media.texts[-1] == {"type": "vad", "reset": True, "armed": True, "endSilenceMs": 0,
                                 "maxUtteranceMs": 2500, "trailingMs": 0}
    await h.engine.start(turn(mode="silence"))
    assert h.media.texts[-1] == {"type": "vad", "reset": True, "armed": True, "endSilenceMs": 600,
                                 "maxUtteranceMs": 12000, "trailingMs": 600}


async def test_trailing_ms_from_config_is_clamped_to_end_silence():
    x = H(trailing=300)
    try:
        await x.engine.start(turn(endSilenceMs=800))
        assert x.media.texts[-1]["trailingMs"] == 300
        await x.engine.start(turn(mode="window", windowMs=2000))
        assert x.media.texts[-1]["trailingMs"] == 0  # E=0 forces T=0 (engine requires T <= E)
    finally:
        await x.engine.close()


async def test_utterance_finalizes_once_and_disarms(h):
    await h.engine.start(turn())
    await h.vad("speechStart", ms=0)
    await h.vad("speaking", ms=300)
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    await h.engine.on_utterance(CLIP)  # a duplicate is ignored
    d = await h.wait()
    assert isinstance(d, Decision) and d.source == "voice"
    assert h.decide.calls == [CLIP]
    assert h.media.texts[-1] == {"type": "vad", "armed": False}
    await asyncio.sleep(0.05)
    assert len(h.results) == 1


async def test_window_mode_finalizes_on_max_clip(h):
    await h.engine.start(turn(mode="window", windowMs=1000))
    await h.vad("speechStart", ms=0)
    await h.vad("speechEnd", reason="max", ms=1000, durationMs=1000, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    assert (await h.wait()).source == "voice"
    assert h.media.texts[-1] == {"type": "vad", "armed": False}


async def test_barge_in_on_speaking_ms(h):
    await h.engine.start(turn(say=["hello there how are you doing today"] * 3, bargeIn=True))
    await settle()
    await h.vad("speechStart", ms=0)
    await h.vad("speaking", ms=200)
    assert h.media.kills == 0
    await h.vad("speaking", ms=256)
    assert h.media.kills == 1
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    d = await h.wait()
    assert d.source == "voice" and d.bargedIn is True


async def test_talk_over_prompt_without_barge_is_discarded(h):
    await h.engine.start(turn(say=["hello there how are you doing today"] * 3, bargeIn=False))
    await settle()
    await h.vad("speechStart", ms=0)
    await h.vad("speaking", ms=500)
    assert h.media.kills == 0
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    await asyncio.sleep(0.05)
    assert h.decide.calls == [] and h.results == []
    assert {"type": "vad", "armed": False} not in h.media.texts  # keeps listening


async def test_silence_mode_ends_after_silence_ms(h):
    await h.engine.start(turn(mode="silence", silenceMs=200, maxWaitMs=5000))
    t0 = asyncio.get_running_loop().time()
    d = await h.wait()
    el = asyncio.get_running_loop().time() - t0
    assert d.source == "silence" and 0.18 <= el <= 0.45
    assert h.decide.calls == []


async def test_silence_mode_voice_moves_deadline(h):
    await h.engine.start(turn(mode="silence", silenceMs=300, maxWaitMs=5000))
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    for _ in range(4):  # voiced events every 100 ms keep the turn alive
        await asyncio.sleep(0.1)
        await h.vad("speaking", ms=100)
    assert not h.got.is_set()
    await h.wait()
    assert loop.time() - t0 >= 0.4 + 0.28


async def test_silence_mode_max_wait(h):
    await h.engine.start(turn(mode="silence", silenceMs=5000, maxWaitMs=250))
    t0 = asyncio.get_running_loop().time()
    assert (await h.wait()).source == "silence"
    assert asyncio.get_running_loop().time() - t0 < 0.6


async def test_stale_speech_start_does_not_stall_turn(h):
    await h.engine.start(turn())
    await h.vad("speechStart", ms=0)  # stale: its segment was dropped by the engine, no speechEnd
    await h.vad("speechStart", ms=0)
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    assert (await h.wait()).source == "voice"
    assert h.decide.calls == [CLIP]


async def test_dropped_clip_keeps_turn_listening(h):
    await h.engine.start(turn(noInputTimeoutMs=300))
    await h.vad("speechStart", ms=0)
    h.engine.on_clip_dropped()
    await h.vad("speechStart", ms=0)
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    await h.engine.on_utterance(CLIP)
    assert (await h.wait()).source == "voice"
    # and with no further speech the no-input timer fires
    h2 = H()
    try:
        await h2.engine.start(turn(noInputTimeoutMs=200))
        await h2.vad("speechStart", ms=0)  # cancels no-input
        h2.engine.on_clip_dropped()
        assert (await h2.wait()).source == "noInput"
    finally:
        await h2.engine.close()


async def test_silence_watch_stops_after_dtmf(h):
    await h.engine.start(Turn(turnId="t1", listen=Listen(mode="silence", silenceMs=5000, maxWaitMs=5000,
                                                         dtmfMap={"1": ["slot", "a"]})))
    await settle()
    run = h.engine._run
    await h.engine.feed_dtmf("1")
    assert (await h.wait()).source == "dtmf"
    await asyncio.sleep(0.1)
    assert run.noinput_task is None or run.noinput_task.done()
    assert len(h.results) == 1


async def test_stale_speech_start_without_end_restarts_no_input(h):
    await h.engine.start(turn(noInputTimeoutMs=200, maxUtteranceMs=100, endSilenceMs=100))
    t0 = asyncio.get_running_loop().time()
    await h.vad("speechStart", ms=0)  # then nothing: the engine dropped the segment
    d = await h.wait(5.0)
    assert d.source == "noInput"
    assert asyncio.get_running_loop().time() - t0 >= 1.2 + 0.18  # watchdog (M+E+1 s) then the no-input timeout


async def test_speech_end_cancels_watchdog(h):
    await h.engine.start(turn(noInputTimeoutMs=200, maxUtteranceMs=100, endSilenceMs=100))
    await h.vad("speechStart", ms=0)
    run = h.engine._run
    await h.vad("speechEnd", reason="silence", ms=90, durationMs=90, bytes=len(CLIP))
    assert run.watchdog is None
    await h.engine.on_utterance(CLIP)
    assert (await h.wait()).source == "voice"


# ---- app level -----------------------------------------------------------------------------

def _ctx(metrics=None):
    reg = CallRegistry(metrics)
    ctx = CallContext("sid", "tok", reg)
    got: list[bytes] = []

    async def on_utt(pcm):
        got.append(pcm)

    ctx.engine = SimpleNamespace(on_clip_dropped=lambda: None, on_utterance=on_utt, on_vad_event=lambda ev: asyncio.sleep(0))
    ctx.engine_vad = True
    return ctx, got


async def test_unexpected_binary_counted_bad_frame():
    ctx, got = _ctx()
    await ctx.feed_media(b"\x00" * FRAME_BYTES)  # no speechEnd before it
    assert ctx.bad_frames == 1 and got == []
    await ctx.on_vad_event({"event": "vad", "type": "speechEnd", "bytes": 100})
    await ctx.feed_media(b"\x00" * 99)  # wrong length
    assert ctx.bad_frames == 2 and got == []
    await ctx.feed_media(b"\x00" * 100)  # the expectation was consumed by the bad one
    assert ctx.bad_frames == 3 and got == []
    await ctx.on_vad_event({"event": "vad", "type": "speechEnd", "bytes": 100})
    await ctx.feed_media(b"\x01" * 100)
    assert ctx.bad_frames == 3 and got == [b"\x01" * 100]


async def test_one_mib_utterance_accepted():
    m = Metrics()
    ctx, got = _ctx(m)
    n = 1 << 20
    await ctx.on_vad_event({"event": "vad", "type": "speechEnd", "bytes": n})
    await ctx.feed_media(b"\x00" * n)
    assert ctx.bad_frames == 0 and len(got) == 1 and len(got[0]) == n
    assert "voiceapp_utterances_total 1" in m.render()


def first_audio(m) -> bytes:
    """Next binary message (the engine-VAD path sends a vad reset text frame first)."""
    while True:
        msg = m.receive()
        if msg.get("bytes") is not None:
            return msg["bytes"]


def make_app(tmp_path, **kw):
    s = Settings(tts_provider="mock", calls_dir=str(tmp_path), dialogue="confirm_only", **kw)
    return create_app(s, Deps(tts=MockTts(ms_per_char=20), decide=FakeDecide())), s


def _open(c, ws):
    ws.send_text(json.dumps({"type": "session:new", "msgid": "m1", "call_sid": "c1", "data": {}}))
    return json.loads(ws.receive_text())["data"][0]


def test_listen_verb_asks_for_vad_and_buffer(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        a = _open(c, ws)
        assert a["bidirectionalAudio"] == {"enabled": True, "streaming": True, "sampleRate": SAMPLE_RATE,
                                           "maxBufferMs": 60000}
        assert a["vad"] == {"enabled": True, "progressMs": 64}  # R2: no trailingMs unless VAD_TRAILING_MS is set
    app, _ = make_app(tmp_path, vad_trailing_ms=400, engine_vad_progress_ms=96)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        assert _open(c, ws)["vad"] == {"enabled": True, "trailingMs": 400, "progressMs": 96}


def test_capabilities_false_uses_python_vad(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = _open(c, ws)["url"].rsplit("/media/", 1)[1]
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": SAMPLE_RATE, "capabilities": {"vad": False, "marks": False}}))
            first = first_audio(m)  # the prompt is paced out: the Python path (Pacer) is in use
            assert len(first) == FRAME_BYTES
            ctx = app.state.registry.get("c1")
            assert ctx.engine_vad is False and ctx.engine.engine_vad is False
            assert "voiceapp_engine_vad_calls_total 0" in app.state.metrics.render()


def test_capabilities_true_selects_engine_vad_and_accepts_1mib(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = _open(c, ws)["url"].rsplit("/media/", 1)[1]
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": SAMPLE_RATE,
                                    "capabilities": {"vad": True, "marks": True, "maxBufferMs": 60000}}))
            first_audio(m)  # prompt audio (marks offered: sent whole, engine-paced)
            ctx = app.state.registry.get("c1")
            assert ctx.engine_vad and ctx.engine.engine_vad
            n = 1 << 20
            m.send_text(json.dumps({"event": "vad", "type": "speechEnd", "reason": "max", "ms": 1, "durationMs": 1,
                                    "bytes": n}))
            m.send_bytes(b"\x00" * n)
            m.send_text(json.dumps({"event": "dtmf", "dtmf": "9"}))  # a round trip: the binary was processed
            for _ in range(200):
                if "voiceapp_utterances_total 1" in app.state.metrics.render():
                    break
                import time; time.sleep(0.01)
            assert "voiceapp_utterances_total 1" in app.state.metrics.render()
            assert ctx.bad_frames == 0 and not ctx.finished
            assert "voiceapp_engine_vad_calls_total 1" in app.state.metrics.render()


# ---- final-review fixes --------------------------------------------------------------------

DISARM = {"type": "vad", "armed": False}


async def test_turn_replaced_during_disarm_send_does_not_decide(h):
    await h.engine.start(turn())
    await h.vad("speechStart", ms=0)
    await h.vad("speechEnd", reason="silence", ms=900, durationMs=900, bytes=len(CLIP))
    gate = asyncio.Event()
    orig = h.media.send_text

    async def slow_disarm(obj):
        if obj == DISARM:
            await gate.wait()
        await orig(obj)

    h.media.send_text = slow_disarm
    utt = asyncio.ensure_future(h.engine.on_utterance(CLIP))
    await settle()
    h.media.send_text = orig
    await h.engine.start(turn())  # the turn is replaced while the disarm is in flight
    gate.set()
    await utt
    await asyncio.sleep(0.05)
    assert h.decide.calls == [] and h.results == []


async def test_dtmf_decision_disarms_engine_vad(h):
    await h.engine.start(turn(dtmfMap={"1": ["slot", "a"]}))
    await h.engine.feed_dtmf("1")
    assert (await h.wait()).source == "dtmf"
    assert h.media.texts[-1] == DISARM


async def test_no_input_disarms_engine_vad(h):
    await h.engine.start(turn(noInputTimeoutMs=100))
    assert (await h.wait()).source == "noInput"
    assert h.media.texts[-1] == DISARM


async def test_silence_end_disarms_engine_vad(h):
    await h.engine.start(turn(mode="silence", silenceMs=100, maxWaitMs=5000))
    assert (await h.wait()).source == "silence"
    assert h.media.texts[-1] == DISARM


class SecondFailsTts:
    async def synth(self, text, voice):
        if text == "boom":
            raise RuntimeError("tts down")
        return b"\x00\x00" * 1600  # 100 ms


def _playout_engine(h: H) -> None:
    h.engine = TurnEngine(h.media, SecondFailsTts(), h.decide, StubDetector(), "v", h._res, engine_vad=True)
    h.engine.use_engine_playout()


async def test_tts_failure_after_engine_playout_kills_sent_audio():
    x = H()
    _playout_engine(x)
    try:
        await x.engine.start(turn(say=["fine", "boom"]))
        d = await x.wait()
        assert d.source == "error" and d.error.startswith("tts_error")
        assert x.media.kills == 1  # the first prompt is in the engine: it must not play into the next turn
        assert x.media.texts[-1] == DISARM
    finally:
        await x.engine.close()


async def test_tts_failure_before_any_audio_does_not_kill():
    x = H()
    _playout_engine(x)
    try:
        await x.engine.start(turn(say=["boom"]))
        assert (await x.wait()).source == "error"
        assert x.media.kills == 0
    finally:
        await x.engine.close()


def test_engine_vad_call_releases_python_vad_slot(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = _open(c, ws)["url"].rsplit("/media/", 1)[1]
        assert app.state.vad_batcher.live_slots == 1  # allocated at session:new (capabilities unknown yet)
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": SAMPLE_RATE, "capabilities": {"vad": True}}))
            first_audio(m)
            assert app.state.vad_batcher.live_slots == 0
            assert app.state.registry.get("c1").vad_slot is None


def test_python_vad_call_keeps_its_slot(tmp_path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = _open(c, ws)["url"].rsplit("/media/", 1)[1]
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": "c1", "sampleRate": SAMPLE_RATE, "capabilities": {"vad": False}}))
            first_audio(m)
            assert app.state.vad_batcher.live_slots == 1

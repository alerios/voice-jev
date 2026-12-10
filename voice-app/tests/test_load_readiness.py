"""Load readiness: /metrics, TTS warm-up, decide concurrency, first_prompt_ms, late-frame counter."""
import asyncio
import json
import logging
import re
import time
from collections import Counter

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from test_app_protocol import CLIPS, FakeDecide, SID, new_session, pace, token_of
from voice_app.app import Deps, create_app
from voice_app.audio import FRAME_BYTES, SAMPLE_RATE, load_wav
from voice_app.config import Settings
from voice_app.decide import DecideClient
from voice_app.metrics import Metrics
from voice_app.runtime.dialogue import load as load_dialogue
from voice_app.runtime.runner import static_prompts
from voice_app.tts import CachedTts, MockTts
from voice_app.turns import Pacer


def metric(text: str, name: str, labels: str = "") -> float:
    m = re.search(rf"^{re.escape(name)}{re.escape(labels)} (\S+)$", text, re.M)
    assert m, f"{name}{labels} not in:\n{text}"
    return float(m.group(1))


class CountingTts:
    def __init__(self, fail: bool = False):
        self.texts: list[str] = []
        self.fail = fail
        self._inner = MockTts(ms_per_char=5)

    async def synth(self, text, voice):
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("HTTP 429 sekret-key-123")
        return await self._inner.synth(text, voice)


def wait_warm(c, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if metric(c.get("/metrics").text, "voiceapp_tts_warm_done") == 1:
            return
        time.sleep(0.02)
    raise AssertionError("warm-up did not finish")


def run_booking_call(c):
    with c.websocket_connect("/app", subprotocols=["ws.jambonz.org"]) as ws:
        tok = token_of(new_session(ws))
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text(json.dumps({"callSid": SID, "sampleRate": SAMPLE_RATE}))
            for _ in range(20):
                m.receive_bytes()
            time.sleep(1.2)
            pace(m, load_wav(CLIPS / "confirm" / "yes-book-it.wav"))
            pace(m, b"\x00" * (SAMPLE_RATE * 2))
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if m.receive()["type"] == "websocket.close":
                    break
        time.sleep(0.3)


def app_for(tmp_path, tts, decide=None, **kw):
    s = Settings(tts_provider="mock", dialogue="confirm_only", calls_dir=str(tmp_path), **kw)
    return create_app(s, Deps(tts=tts, decide=decide or FakeDecide()))


def test_metrics_exposes_counters_after_a_call(tmp_path):
    app = app_for(tmp_path, CachedTts(MockTts(ms_per_char=20)))
    with TestClient(app) as c:
        run_booking_call(c)
        r = c.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    t = r.text
    assert "# TYPE voiceapp_decide_ms histogram" in t and "# HELP voiceapp_active_calls" in t
    assert metric(t, "voiceapp_active_calls") == 0
    assert metric(t, "voiceapp_calls_total", '{reason="booked"}') == 1
    assert metric(t, "voiceapp_decisions_total", '{source="voice"}') == 1
    assert metric(t, "voiceapp_decide_ms_count") == 1
    assert metric(t, "voiceapp_decide_ms_bucket", '{le="+Inf"}') == 1
    assert metric(t, "voiceapp_tts_requests_total") >= 2
    assert "voiceapp_tts_cache_hits_total" in t and "voiceapp_media_frames_late_total" in t
    assert SID not in t and "token" not in t.lower()


def test_tts_warm_synthesizes_static_prompts_once(tmp_path):
    inner = CountingTts()
    tts = CachedTts(inner)
    dlg = load_dialogue("confirm_only")
    static = static_prompts(dlg)
    assert "Transferring you to an agent now." in static and "Sorry, I didn't catch that." in static
    assert "Sorry, I didn't hear anything." in static and "Okay, goodbye." in static
    assert not any("{" in s for s in static) and len(static) == len(set(static))
    app = app_for(tmp_path, tts, tts_warm=True, dialogue_outbound="confirm_only")
    with TestClient(app) as c:
        wait_warm(c)
        assert Counter(inner.texts) == Counter(static)
        run_booking_call(c)
        after = Counter(inner.texts)
    assert all(after[s] == 1 for s in static)  # the call added no synth for any static prompt


def test_warm_covers_both_dialogues(tmp_path):
    inner = CountingTts()
    app = app_for(tmp_path, CachedTts(inner), tts_warm=True, dialogue_outbound="outbound_amd")
    out_prompts = static_prompts(load_dialogue("outbound_amd"))
    assert "Thank you, goodbye." in out_prompts and "This is the clinic, calling about your appointment." in out_prompts
    with TestClient(app) as c:
        wait_warm(c)
    assert set(out_prompts) <= set(inner.texts)
    both = static_prompts(load_dialogue("confirm_only")) + out_prompts
    assert Counter(inner.texts) == Counter(dict.fromkeys(both, 1))  # deduplicated


def test_tts_warm_off_reports_done(tmp_path):
    inner = CountingTts()
    with TestClient(app_for(tmp_path, CachedTts(inner))) as c:
        assert metric(c.get("/metrics").text, "voiceapp_tts_warm_done") == 1
    assert inner.texts == []


def test_tts_warm_failure_is_non_fatal_and_key_free(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    inner = CountingTts(fail=True)
    app = app_for(tmp_path, CachedTts(inner), tts_warm=True, dialogue_outbound="confirm_only")
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        wait_warm(c)
    assert len(inner.texts) == len(static_prompts(load_dialogue("confirm_only")))
    assert "sekret-key-123" not in caplog.text


async def test_tts_warm_bounded_concurrency():
    from voice_app.tts import warm

    cur = peak = 0

    class Slow:
        async def synth(self, text, voice):
            nonlocal cur, peak
            cur += 1
            peak = max(peak, cur)
            await asyncio.sleep(0.02)
            cur -= 1
            return b""

    ok, failed = await warm(CachedTts(Slow()), "Kore", [f"p{i}" for i in range(12)], concurrency=3)
    assert (ok, failed) == (12, 0) and peak == 3


@respx.mock
async def test_decide_semaphore_limits_inflight():
    cur = peak = 0

    async def slow(request):
        nonlocal cur, peak
        cur += 1
        peak = max(peak, cur)
        await asyncio.sleep(0.05)
        cur -= 1
        return httpx.Response(200, json={"answers": {}, "latencyMs": {"total": 1}, "usage": {}})

    respx.post("http://e/v1/decide").mock(side_effect=slow)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=20)) as http:
        d = DecideClient("http://e", "p", max_inflight=10, http=http)
        rs = await asyncio.gather(*[d.decide(b"\x00", "s", {}) for _ in range(20)])
    assert all(r.ok for r in rs)
    assert 1 < peak <= 10


def test_settings_defaults_and_env(monkeypatch):
    s = Settings()
    assert s.tts_warm is False and s.decide_max_inflight == 10
    monkeypatch.setenv("TTS_WARM", "1")
    monkeypatch.setenv("DECIDE_MAX_INFLIGHT", "4")
    s = Settings.from_env(load_dotenv_file=False)
    assert s.tts_warm is True and s.decide_max_inflight == 4


def test_call_log_has_first_prompt_ms(tmp_path):
    app = app_for(tmp_path, MockTts(ms_per_char=20))
    with TestClient(app) as c, c.websocket_connect("/app") as ws:
        tok = token_of(new_session(ws))
        with c.websocket_connect(f"/media/{tok}") as m:
            m.send_text("{}")
            assert len(m.receive_bytes()) == FRAME_BYTES
            time.sleep(0.2)
        time.sleep(0.3)
    log = json.loads((tmp_path / f"{SID}.json").read_text())
    assert isinstance(log["first_prompt_ms"], int) and 0 <= log["first_prompt_ms"] < 650  # prompt is ~680 ms long


def test_label_cardinality_is_bounded():
    m = Metrics()
    for i in range(50):
        m.inc("voiceapp_calls_total", f"weird-{i}")
        m.inc("voiceapp_decisions_total", f"src{i}")
    m.inc("voiceapp_calls_total", "booked")
    t = m.render()
    assert metric(t, "voiceapp_calls_total", '{reason="other"}') == 50
    assert metric(t, "voiceapp_calls_total", '{reason="booked"}') == 1
    assert metric(t, "voiceapp_decisions_total", '{source="other"}') == 50
    assert "weird" not in t


def test_histogram_buckets_cumulative():
    m = Metrics()
    for v in (50, 300, 3000):
        m.observe("voiceapp_decide_ms", v)
    t = m.render()
    got = [metric(t, "voiceapp_decide_ms_bucket", f'{{le="{le}"}}') for le in ("100", "250", "500", "1000", "2000", "+Inf")]
    assert got == [1, 1, 2, 2, 2, 3]
    assert metric(t, "voiceapp_decide_ms_count") == 3 and metric(t, "voiceapp_decide_ms_sum") == 3350


async def test_late_frame_counter():
    late: list[float] = []
    sent = []

    async def fast(f):
        sent.append(f)

    async def slow(f):
        await asyncio.sleep(0.06)
        sent.append(f)

    p = Pacer(fast, on_late=late.append)
    p.play(b"\x00" * FRAME_BYTES * 5)
    await p.drained()
    await p.aclose()
    assert len(sent) == 5 and late == []

    p = Pacer(slow, on_late=late.append)
    p.play(b"\x00" * FRAME_BYTES * 2)
    await p.drained()
    await p.aclose()
    assert len(late) >= 1


def test_number_formatting_is_exact():
    m = Metrics()
    m.inc("voiceapp_tts_requests_total", n=12_345_678)
    m.observe("voiceapp_decide_ms", 1_234_567.5)
    t = m.render()
    assert "voiceapp_tts_requests_total 12345678\n" in t
    assert "voiceapp_decide_ms_sum 1234567.5\n" in t and "e+" not in t


async def test_cache_hits_counted():
    m = Metrics()
    tts = CachedTts(MockTts(ms_per_char=1), m)
    await tts.synth("hi", "Kore")
    await tts.synth("hi", "Kore")
    t = m.render()
    assert metric(t, "voiceapp_tts_requests_total") == 2
    assert metric(t, "voiceapp_tts_cache_hits_total") == 1


async def test_on_time_pacer_leaves_late_counter_zero():
    m = Metrics()

    async def fast(f):
        pass

    p = Pacer(fast, on_late=lambda _l: m.inc("voiceapp_media_frames_late_total"))
    p.play(b"\x00" * FRAME_BYTES * 5)
    await p.drained()
    await p.aclose()
    assert metric(m.render(), "voiceapp_media_frames_late_total") == 0


def _slow_route(delay):
    async def h(request):
        await asyncio.sleep(delay)
        return httpx.Response(200, json={"answers": {}, "latencyMs": {"total": 1}, "usage": {}})

    respx.post("http://e/v1/decide").mock(side_effect=h)


@respx.mock
async def test_semaphore_wait_counts_in_decide_time():
    """The engine times the whole decide() call, so queueing behind a busy slot shows up in the second turn's ms."""
    _slow_route(0.2)
    d = DecideClient("http://e", "p", max_inflight=1)

    async def timed():
        t0 = time.monotonic()
        await d.decide(b"\x00", "s", {})
        return time.monotonic() - t0

    first, second = await asyncio.gather(timed(), timed())
    assert min(first, second) >= 0.19 and max(first, second) >= 0.38


@respx.mock
async def test_cancelled_decide_releases_slot():
    _slow_route(5)
    d = DecideClient("http://e", "p", max_inflight=1)
    t = asyncio.ensure_future(d.decide(b"\x00", "s", {}))
    await asyncio.sleep(0.05)
    t.cancel()
    await asyncio.gather(t, return_exceptions=True)
    respx.reset()
    _slow_route(0.01)
    r = await asyncio.wait_for(d.decide(b"\x00", "s", {}), 1.0)
    assert r.ok

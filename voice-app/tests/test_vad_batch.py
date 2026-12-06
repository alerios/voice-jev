import asyncio
from pathlib import Path

import numpy as np
import pytest

from voice_app.audio import frames, load_wav_16k, to_int16
from voice_app.metrics import Metrics
from voice_app.vad import CHUNK, SileroVad, TurnDetector
from voice_app.vad_batch import SlotReleased, VadBatcher

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "silero_vad.onnx"
CLIPS_DIR = ROOT.parent / "data" / "clips"
CLIPS = ["confirm/yes-book-it.wav", "amd/voicemail.wav", "amd/screener.wav"]


def chunks_of(rel: str, limit: int | None = None) -> list[np.ndarray]:
    x = to_int16(load_wav_16k(CLIPS_DIR / rel)).astype(np.float32) / 32768.0
    out = [x[i : i + CHUNK] for i in range(0, x.size - CHUNK + 1, CHUNK)]
    return out[:limit] if limit else out


def count(m: Metrics, name: str) -> float:
    return m._v[(name, None)]


@pytest.fixture(scope="module")
def session():
    return SileroVad.load_session(MODEL)


@pytest.fixture
async def mb(session):
    m = Metrics()
    b = VadBatcher(session, metrics=m)
    await b.start()
    yield b, m
    await b.aclose()


async def test_batched_probs_match_per_call_within_1e4(session, mb):
    b, _ = mb
    clips = [chunks_of(c, 60) for c in CLIPS]
    refs = []
    for cs in clips:
        v = SileroVad(session=session)
        refs.append([v.prob(c) for c in cs])

    async def run(cs):
        s = b.slot()
        try:
            return [await s.aprob(c) for c in cs]
        finally:
            s.release()

    got = await asyncio.gather(*(run(cs) for cs in clips))
    for ref, g in zip(refs, got):
        assert len(ref) == len(g)
        assert max(abs(a - c) for a, c in zip(ref, g)) <= 1e-4


async def test_many_calls_share_one_onnx_run_per_tick(mb):
    b, m = mb
    slots = [b.slot() for _ in range(50)]
    chunk = chunks_of(CLIPS[0], 1)[0]
    # all 50 coroutines register their request in one loop iteration, before the tick wakes
    await asyncio.gather(*(s.aprob(chunk) for s in slots))
    assert count(m, "voiceapp_vad_batches_total") == 1
    assert count(m, "voiceapp_vad_chunks_total") == 50


async def test_reset_during_inflight_chunk_keeps_fresh_state(session, mb):
    b, _ = mb
    cs = chunks_of(CLIPS[0], 20)
    voiced = cs[8]
    nxt = cs[9]
    s = b.slot()
    task = asyncio.ensure_future(s.aprob(voiced))
    await asyncio.sleep(0)  # request registered, tick not yet run
    s.reset()
    await task
    fresh = SileroVad(session=session)
    assert abs(await s.aprob(nxt) - fresh.prob(nxt)) <= 1e-4


async def test_release_with_pending_chunk(mb):
    b, _ = mb
    s = b.slot()
    other = b.slot()
    assert b.live_slots == 2
    chunk = chunks_of(CLIPS[0], 1)[0]
    t = asyncio.ensure_future(s.aprob(chunk))
    t2 = asyncio.ensure_future(other.aprob(chunk))
    await asyncio.sleep(0)
    s.release()
    with pytest.raises(SlotReleased):  # not CancelledError: the awaiting task itself was not cancelled
        await t
    await t2  # the tick ran without raising and still served the other slot
    other.release()
    assert b.live_slots == 0


async def test_afeed_returns_empty_when_slot_released_mid_chunk(mb):
    b, _ = mb
    slot = b.slot()
    det = TurnDetector(slot)
    pcm = load_wav_16k(CLIPS_DIR / CLIPS[0])
    fs = list(frames(pcm))
    for f in fs[:25]:
        await det.afeed(f)
    t = asyncio.ensure_future(det.afeed(fs[25]))  # completes a chunk
    await asyncio.sleep(0)
    slot.release()
    assert await t == []
    assert b.live_slots == 0


async def test_realtime_cadence_lag_is_bounded(session):
    tick = 32.0
    b = VadBatcher(session, tick_ms=tick)
    await b.start()
    try:
        cs = chunks_of(CLIPS[1], 94)
        slots = [b.slot() for _ in range(8)]  # a busy process: 8 calls at once
        loop = asyncio.get_running_loop()
        lags: list[float] = []

        async def drive(s):
            t0 = loop.time()
            for i, c in enumerate(cs):
                delay = t0 + i * tick / 1000 - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                sub = loop.time()
                await s.aprob(c)
                lags.append((loop.time() - sub) * 1000)

        await asyncio.gather(*(drive(s) for s in slots))
        assert max(lags) <= 2 * tick
        n = len(cs)
        first, last = lags[: 8 * 10], lags[-8 * 10 :]
        assert sum(last) / len(last) <= sum(first) / len(first) + tick / 2  # no drift
    finally:
        await b.aclose()


async def test_onnx_error_yields_zero_and_counts():
    class Boom:
        def run(self, *a, **k):
            raise RuntimeError("boom")

    m = Metrics()
    b = VadBatcher(Boom(), metrics=m)
    await b.start()
    try:
        s = b.slot()
        assert await s.aprob(chunks_of(CLIPS[0], 1)[0]) == 0.0
        assert count(m, "voiceapp_vad_errors_total") == 1
    finally:
        await b.aclose()


async def test_second_pending_request_raises(mb):
    b, _ = mb
    s = b.slot()
    chunk = chunks_of(CLIPS[0], 1)[0]
    t = asyncio.ensure_future(s.aprob(chunk))
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError):
        await s.aprob(chunk)
    await t


async def test_afeed_matches_feed_events(session, mb):
    b, _ = mb
    pcm = load_wav_16k(CLIPS_DIR / CLIPS[0]) + b"\x00" * 32000
    ref = TurnDetector(SileroVad(session=session))
    exp = [e for f in frames(pcm) for e in ref.feed(f)]
    det = TurnDetector(b.slot())
    got = [e for f in frames(pcm) for e in await det.afeed(f)]
    assert exp and got == exp

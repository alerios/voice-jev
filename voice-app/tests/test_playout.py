import asyncio
import time

from voice_app.audio import FRAME_BYTES, FRAME_MS
from voice_app.playout import PlayoutClock
from voice_app.turns import Pacer


def pcm_ms(ms: int) -> bytes:
    return b"\x01\x00" * (16 * ms)


def _clock_tasks() -> int:
    return sum(1 for t in asyncio.all_tasks() if t.get_name() == "playout-clock" and not t.done())


async def test_one_clock_task_for_many_pacers():
    clock = PlayoutClock()
    counts = [0] * 100

    def mk(i):
        async def send(f):
            counts[i] += 1
        return send

    pacers = [Pacer(mk(i), clock=clock) for i in range(100)]
    before = set(asyncio.all_tasks())
    for p in pacers:
        p.play(pcm_ms(1000))
    seen_clock = 0
    for _ in range(10):
        await asyncio.sleep(0.05)
        seen_clock = max(seen_clock, _clock_tasks())
        extra = [t for t in asyncio.all_tasks() - before if t.get_name() not in ("playout-clock", "playout-send")]
        assert extra == []  # no Pacer owns a task while playing
    assert seen_clock == 1
    await asyncio.gather(*(p.drained() for p in pacers))
    assert all(c == 50 for c in counts)
    for p in pacers:
        await p.aclose()
    await clock.aclose()
    assert _clock_tasks() == 0


async def test_frames_paced_and_lead_bounded():
    clock = PlayoutClock()
    sent: list[float] = []

    async def send(f):
        assert len(f) == FRAME_BYTES
        sent.append(time.monotonic())

    p = Pacer(send, lead_ms=200, clock=clock)
    t0 = time.monotonic()
    p.play(pcm_ms(1000))
    await p.drained()
    elapsed = time.monotonic() - t0
    assert len(sent) == 50
    for i, ts in enumerate(sent):
        assert (i + 1) * FRAME_MS - (ts - t0) * 1000 <= 200 + 5
    assert 1.0 - 0.01 <= elapsed <= 1.0 + 0.1
    await p.aclose()
    await clock.aclose()


async def test_slow_sender_does_not_delay_others():
    clock = PlayoutClock()
    never = asyncio.Event()
    late_a: list[float] = []
    sent_a: list[bytes] = []
    sent_b: list[float] = []

    async def send_a(f):
        sent_a.append(f)
        await never.wait()

    async def send_b(f):
        sent_b.append(time.monotonic())

    a = Pacer(send_a, on_late=late_a.append, clock=clock)
    b = Pacer(send_b, clock=clock)
    t0 = time.monotonic()
    a.play(pcm_ms(1000))
    b.play(pcm_ms(1000))
    await b.drained()
    assert len(sent_b) == 50
    assert time.monotonic() - t0 <= 1.0 + 0.1
    assert len(sent_a) == 1  # stuck in its first send, the rest stay queued
    assert len(a._queue) == 49
    assert len(late_a) >= 30  # one report per missed tick (about 45 in 1 s)
    a.stop()
    await a.aclose()
    await b.aclose()
    await clock.aclose()


async def test_stop_clears_and_drained_returns():
    clock = PlayoutClock()
    sent: list[bytes] = []

    async def send(f):
        sent.append(f)

    p = Pacer(send, clock=clock)
    p.play(pcm_ms(2000))
    await asyncio.sleep(0.1)
    p.stop()
    t = time.monotonic()
    await p.drained()
    assert time.monotonic() - t < 0.02
    n = len(sent)
    await asyncio.sleep(0.2)
    assert len(sent) == n < 50
    await p.aclose()
    await clock.aclose()


async def test_default_clock_is_one_per_loop_and_restarts():
    c = PlayoutClock.default()
    assert PlayoutClock.default() is c
    sent = []

    async def send(f):
        sent.append(f)

    p = Pacer(send)  # default clock
    p.play(pcm_ms(100))
    await p.drained()
    await asyncio.sleep(0.05)  # clock task exits when nobody is registered
    assert _clock_tasks() == 0
    p.play(pcm_ms(100))  # and starts again on demand
    await p.drained()
    assert len(sent) == 10
    await p.aclose()
    await c.aclose()

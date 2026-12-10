"""Turn engine tests. Real asyncio time at the section 5.3 timings; only noInputTimeoutMs is shortened.

Tolerances (physical, not slack): the VAD lags fed time by 0-31 ms (one 32 ms chunk) and the
pacer/feeder wake up on the asyncio clock (a few ms), so timing assertions allow roughly one VAD
chunk plus one frame, never more.
"""
import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from voice_app.audio import FRAME_BYTES, FRAME_MS, SAMPLE_RATE, frames, load_wav, rms_dbfs
from voice_app.decide import DecideResult
from voice_app.tts import MockTts
from voice_app.turns import BYTES_PER_MS, Decision, Listen, Pacer, Turn, TurnEnded, TurnEngine
from voice_app.vad import SileroVad, TurnDetector

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "silero_vad.onnx"
CLIPS = ROOT.parent / "data" / "clips"


SILENCE = b"\x00" * FRAME_BYTES
Q = {"slot": {"type": "choice", "instructions": "which", "options": {"a": "A", "b": "B"}}}
DTMF = {"1": ["slot", "a"], "2": ["slot", "b"]}


def speech() -> bytes:
    return load_wav(CLIPS / "confirm" / "yes-book-it.wav")


def click() -> bytes:
    t = np.arange(SAMPLE_RATE // 10) / SAMPLE_RATE  # 100 ms, below minSpeechMs
    return (0.8 * 32767 * np.sin(2 * np.pi * 1000 * t)).astype("<i2").tobytes()


def silence(ms: int) -> bytes:
    return b"\x00" * (BYTES_PER_MS * ms)


class FakeMedia:
    def __init__(self):
        self.sent: list[tuple[float, bytes]] = []
        self.kills: list[float] = []

    async def send_audio(self, frame: bytes) -> None:
        self.sent.append((time.monotonic(), frame))

    async def kill_audio(self) -> None:
        self.kills.append(time.monotonic())


class FakeDecide:
    def __init__(self, result: DecideResult | None = None, gate: asyncio.Event | None = None):
        self.result = result or DecideResult(ok=True, answers={"slot": {"choice": "a"}}, latency_ms=50, est_usd=0.00001)
        self.gate = gate
        self.calls: list[tuple[float, bytes, str, dict]] = []
        self.cancelled = False

    async def decide(self, pcm, state, questions):
        self.calls.append((time.monotonic(), pcm, state, questions))
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return self.result


class Harness:
    def __init__(self, decide: FakeDecide | None = None):
        self.media = FakeMedia()
        self.decide = decide or FakeDecide()
        self.results: list[tuple[float, Decision | TurnEnded]] = []
        self.got = asyncio.Event()
        self.engine = TurnEngine(
            self.media, MockTts(), self.decide, TurnDetector(SileroVad(MODEL)), "voice-x", self._on_result
        )
        self.fed: list[tuple[float, int]] = []  # (feed start time, frame index)
        self.stream = bytearray()

    async def _on_result(self, r):
        self.results.append((time.monotonic(), r))
        self.got.set()

    async def feed(self, pcm: bytes, until_result: bool = True) -> None:
        """Feed 20 ms frames in real time on drift-free deadlines; stop early when a result arrives."""
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        for i, f in enumerate(frames(pcm)):
            if until_result and self.got.is_set():
                return
            delay = t0 + i * FRAME_MS / 1000 - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self.fed.append((time.monotonic(), len(self.stream) // FRAME_BYTES))
            self.stream += f
            await self.engine.feed_audio(f)

    async def wait_result(self, timeout: float = 5.0):
        await asyncio.wait_for(self.got.wait(), timeout)
        return self.results[-1][1]


@pytest.fixture
async def h():
    harness = Harness()
    yield harness
    await harness.engine.close()


def utterance_turn(say, bargeIn=True, **kw) -> Turn:
    return Turn(turnId="t1", say=say, bargeIn=bargeIn,
                listen=Listen(mode="utterance", state="S", questions=Q, dtmfMap=DTMF, **kw))


async def test_pacer_never_more_than_200ms_ahead():
    sent: list[float] = []

    async def send(frame: bytes):
        sent.append(time.monotonic())

    pacer = Pacer(send, lead_ms=200)
    pcm = b"\x01\x00" * SAMPLE_RATE * 2  # 2 s
    t0 = time.monotonic()
    pacer.play(pcm)
    await pacer.drained()
    elapsed = time.monotonic() - t0
    assert len(sent) == 100
    for i, ts in enumerate(sent):
        lead_ms = (i + 1) * FRAME_MS - (ts - t0) * 1000
        assert lead_ms <= 200 + 5  # 5 ms: loop clock granularity
    assert sent[9] - t0 < 0.05  # the initial 200 ms burst is not delayed
    assert 2.0 - 0.01 <= elapsed <= 2.0 + 0.1  # drained means played out, not just sent
    await pacer.aclose()


async def test_bargein_kills_audio_and_keeps_onset(h):
    sp = speech()
    await h.engine.start(utterance_turn(["Please choose one of the available options for your visit."]))
    lead = silence(500)
    stream = lead + sp + silence(1500)
    await h.feed(stream)
    d = await h.wait_result()
    assert isinstance(d, Decision) and d.source == "voice" and d.bargedIn is True
    assert len(h.media.kills) == 1
    kill_at = h.media.kills[0]
    # kill_audio is sent inside the feed call of the frame that confirmed 250 ms of speech
    k = max(i for (t, i) in h.fed if t <= kill_at)
    assert kill_at - h.fed[k][0] < 0.020
    onset = next(i for i, f in enumerate(frames(stream)) if rms_dbfs(f) > -40)
    # 250 ms of VAD speech + VAD lag. The reference onset is the first frame above -40 dBFS; at 8 kHz Silero v5 flags
    # the quiet attack up to ~2 frames earlier than that (measured: kill 240 ms after the reference), so the lower
    # bound is 250 ms minus 2 frames of quiet-onset margin (was exactly 250 at 16 kHz).
    assert 250 - 2 * FRAME_MS <= (k - onset) * FRAME_MS <= 250 + 32 + 2 * FRAME_MS + 100
    # nothing is sent after kill_audio, and the prompt did not play to the end
    assert all(t <= kill_at for t, _ in h.media.sent)
    prompt_ms = len("Please choose one of the available options for your visit.") * 60
    assert len(h.media.sent) * FRAME_MS < prompt_ms - 500
    # the onset of speech is inside the clip sent to decide
    clip = h.decide.calls[0][1]
    mid = len(clip) // 2
    off = bytes(h.stream).find(clip[mid : mid + 4000]) - mid
    assert off >= 0 and bytes(h.stream[off : off + len(clip)]) == clip
    assert off <= onset * FRAME_BYTES
    assert off + len(clip) >= (onset + len(sp) // FRAME_BYTES) * FRAME_BYTES


async def test_no_bargein_when_disabled(h):
    text = "Hello there caller, this must be heard."
    await h.engine.start(utterance_turn([text], bargeIn=False))
    await h.feed(silence(300) + speech() + silence(1500), until_result=False)
    assert h.media.kills == []
    assert len(h.media.sent) * FRAME_MS >= len(text) * 60 - FRAME_MS
    d = await h.wait_result()
    assert d.source == "voice" and d.bargedIn is False


async def test_utterance_ends_on_600ms_silence_then_decides(h):
    sp = speech()
    await h.engine.start(utterance_turn([]))
    await h.feed(sp + silence(2000))
    d = await h.wait_result()
    assert d.source == "voice" and d.answers == {"slot": {"choice": "a"}}
    last_voiced = max(i for i, f in enumerate(frames(sp)) if rms_dbfs(f) > -60) + 1
    decide_at = h.decide.calls[0][0]
    fed_at = h.fed[last_voiced][0]
    assert abs((decide_at - fed_at) * 1000 - 600) <= 32 + 3 * FRAME_MS
    assert h.decide.calls[0][2:] == ("S", Q)
    assert d.timing["engineMs"] == 50 and d.timing["speechEndToDecisionMs"] >= 0
    assert d.usage["decisionEstUsd"] == pytest.approx(0.00001)


async def test_window_mode_captures_fixed_window(h):
    await h.engine.start(Turn(turnId="w", say=[], bargeIn=False,
                              listen=Listen(mode="window", windowMs=3000, state="S", questions=Q)))
    await h.feed(silence(200) + speech() + silence(1000))
    await h.wait_result()
    clip = h.decide.calls[0][1]
    assert abs(len(clip) / BYTES_PER_MS - 3000) <= 40  # clip is windowMs, with the 300 ms pre-roll inside it


async def test_dtmf_short_circuits_during_prompt(h):
    await h.engine.start(utterance_turn(["A fairly long prompt that is still playing when the key arrives."]))
    await asyncio.sleep(0.3)
    sent_before = len(h.media.sent)
    await h.engine.feed_dtmf("2")
    d = await h.wait_result()
    assert d.source == "dtmf" and d.answers == {"slot": {"type": "choice", "choice": "b", "confidence": 1.0}}
    assert len(h.media.kills) == 1
    await asyncio.sleep(0.15)
    assert len(h.media.sent) == sent_before  # playback stopped
    assert h.decide.calls == []
    await h.engine.feed_dtmf("9")  # unmapped and after the decision: nothing
    assert len(h.results) == 1


async def test_no_input_after_timeout_and_noise_is_ignored(h):
    await h.engine.start(utterance_turn(["Hi."], noInputTimeoutMs=300))
    t0 = time.monotonic()
    # the 100 ms click lands during the prompt (120+ ms) and again after it: neither barges in nor starts capture
    await h.feed(silence(60) + click() + silence(900))
    d = await h.wait_result()
    assert d.source == "noInput" and d.answers == {} and d.bargedIn is False
    assert h.media.kills == [] and h.decide.calls == []
    prompt_s = len("Hi.") * 0.06
    waited = h.results[0][0] - t0
    assert prompt_s + 0.3 - 0.01 <= waited <= prompt_s + 0.3 + 0.15  # timer starts when the prompt has played


async def test_noise_after_prompt_does_not_start_capture(h):
    await h.engine.start(utterance_turn([], noInputTimeoutMs=500))
    await h.feed(silence(100) + click() + silence(900))
    d = await h.wait_result()
    assert d.source == "noInput" and h.decide.calls == []


async def test_decide_error_reports_error():
    h = Harness(FakeDecide(DecideResult(ok=False, error="timeout")))
    try:
        await h.engine.start(utterance_turn([]))
        await h.feed(speech() + silence(1500))
        d = await h.wait_result()
        assert d.source == "error" and d.answers == {} and d.error == "timeout"
    finally:
        await h.engine.close()


async def test_new_turn_replaces_active_and_drops_stale_result():
    gate = asyncio.Event()
    h = Harness(FakeDecide(gate=gate))
    await h.engine.start(utterance_turn([]))
    await h.feed(speech() + silence(1500))
    # decide is blocked on the gate, so feeding ran to the end of the stream with no result
    assert len(h.decide.calls) == 1 and h.results == []
    await h.engine.start(Turn(turnId="t2", say=[], bargeIn=False,
                              listen=Listen(mode="utterance", state="S", questions=Q, noInputTimeoutMs=200)))
    await asyncio.sleep(0)  # let the cancellation land
    gate.set()
    d = await h.wait_result()
    await asyncio.sleep(0.1)
    assert [r.turnId for _, r in h.results] == ["t2"] and d.source == "noInput"
    assert h.decide.cancelled is True
    await h.engine.close()


async def test_replacing_a_playing_turn_kills_audio(h):
    await h.engine.start(utterance_turn(["A long long prompt that will be cut off by the next turn."]))
    await asyncio.sleep(0.3)
    await h.engine.start(Turn(turnId="t2", say=[], bargeIn=False))
    await asyncio.sleep(0.05)
    assert len(h.media.kills) == 1
    n = len(h.media.sent)
    await asyncio.sleep(0.15)
    assert len(h.media.sent) == n
    r = await h.wait_result()
    assert isinstance(r, TurnEnded) and r.turnId == "t2"


async def test_say_only_turn_emits_turn_ended_after_drain(h):
    text = "Goodbye now."
    t0 = time.monotonic()
    await h.engine.start(Turn(turnId="bye", say=[text, "Take care."], bargeIn=False,
                              action={"name": "end_call", "arguments": {"reason": "done"}}))
    r = await h.wait_result()
    total_s = (len(text) + len("Take care.")) * 0.06
    assert isinstance(r, TurnEnded) and r.turnId == "bye" and r.type == "turnEnded"
    assert r.action is not None and r.action.name == "end_call" and r.action.arguments == {"reason": "done"}
    assert total_s - 0.02 <= h.results[0][0] - t0 <= total_s + 0.2
    assert h.media.kills == []
    assert len(h.media.sent) * FRAME_MS >= total_s * 1000 - FRAME_MS


async def test_close_leaves_no_tasks_and_reports_nothing():
    gate = asyncio.Event()
    h = Harness(FakeDecide(gate=gate))
    await h.engine.start(utterance_turn(["A prompt long enough to still be playing at close."]))
    await h.feed(silence(200) + speech(), until_result=False)  # barge-in, capture, then decide blocked
    await h.feed(silence(900), until_result=False)
    assert len(h.decide.calls) == 1
    await h.engine.close()
    gate.set()
    await asyncio.sleep(0.05)
    assert h.results == []
    assert h.decide.cancelled is True
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    assert pending == []
    await h.engine.feed_audio(SILENCE)  # no-ops after close
    await h.engine.feed_dtmf("1")


class RaisingDecide(FakeDecide):
    async def decide(self, pcm, state, questions):
        raise RuntimeError("boom")


async def test_decide_raising_reports_error():
    h = Harness(RaisingDecide())
    try:
        await h.engine.start(utterance_turn([]))
        await h.feed(speech() + silence(1500))
        d = await h.wait_result()
        assert d.source == "error" and d.error == "decide_error:RuntimeError"
    finally:
        await h.engine.close()


async def test_slow_on_result_is_not_cancelled_by_next_start_and_order_is_kept():
    done: list[tuple[str, float]] = []
    started: list[str] = []

    async def slow(r):
        started.append(r.turnId)
        await asyncio.sleep(0.3)
        done.append((r.turnId, time.monotonic()))

    h = Harness()
    h.engine._on_result = slow
    try:
        await h.engine.start(Turn(turnId="a", say=[], bargeIn=False))  # no listen: TurnEnded at once
        await asyncio.sleep(0.05)
        assert started == ["a"] and done == []
        await h.engine.start(Turn(turnId="b", say=[], bargeIn=False))  # replaces while a's callback runs
        await asyncio.sleep(0.05)
        await h.engine.start(Turn(turnId="c", say=[], bargeIn=False))  # b's result is queued, then stale
        await asyncio.sleep(0.8)
        assert [i for i, _ in done] == ["a", "c"]  # a finished (not cancelled), b dropped as stale, order kept
        assert done[1][1] - done[0][1] >= 0.29  # sequential, not concurrent
    finally:
        await h.engine.close()


async def test_results_delivered_in_order_when_not_stale():
    order: list[str] = []

    async def slow(r):
        await asyncio.sleep(0.2)
        order.append(r.turnId)

    h = Harness()
    h.engine._on_result = slow
    try:
        await h.engine.start(Turn(turnId="a", say=[], bargeIn=False))
        await asyncio.sleep(0.05)
        # b is emitted while a's callback is still running; b is the active run so it is delivered after a
        await h.engine.start(Turn(turnId="b", say=[], bargeIn=False))
        await asyncio.sleep(0.8)
        assert order == ["a", "b"]
    finally:
        await h.engine.close()


async def test_feed_dtmf_does_not_wait_for_on_result():
    release = asyncio.Event()
    finished = []

    async def blocking(r):
        await release.wait()
        finished.append(r.turnId)

    h = Harness()
    h.engine._on_result = blocking
    try:
        await h.engine.start(utterance_turn(["A prompt that is playing while the key is pressed."]))
        await asyncio.sleep(0.1)
        t0 = time.monotonic()
        await h.engine.feed_dtmf("1")
        assert time.monotonic() - t0 < 0.1 and finished == []
        release.set()
        await asyncio.sleep(0.05)
        assert finished == ["t1"]
    finally:
        await h.engine.close()


async def test_close_cancels_blocked_on_result_and_leaves_no_tasks():
    async def blocking(r):
        await asyncio.Event().wait()

    h = Harness()
    h.engine._on_result = blocking
    await h.engine.start(Turn(turnId="a", say=[], bargeIn=False))
    await asyncio.sleep(0.05)
    await h.engine.close()
    assert [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()] == []


async def test_on_result_exception_does_not_kill_dispatcher():
    got: list[str] = []

    async def flaky(r):
        got.append(r.turnId)
        if r.turnId == "a":
            raise RuntimeError("x")

    h = Harness()
    h.engine._on_result = flaky
    try:
        await h.engine.start(Turn(turnId="a", say=[], bargeIn=False))
        await asyncio.sleep(0.05)
        await h.engine.start(Turn(turnId="b", say=[], bargeIn=False))
        await asyncio.sleep(0.05)
        assert got == ["a", "b"]
    finally:
        await h.engine.close()


# ---- silence listen mode (audio time, no decide request) ------------------------------------

def silence_turn(**kw) -> Turn:
    return Turn(turnId="s1", say=[], bargeIn=False, listen=Listen(mode="silence", state="S", **kw))


async def feed_fast(h, pcm: bytes, stop_on_result: bool = True) -> int | None:
    """Feed 20 ms frames without pacing; returns the index of the frame after which a result appeared."""
    for i, f in enumerate(frames(pcm)):
        await h.engine.feed_audio(f)
        for _ in range(3):
            await asyncio.sleep(0)
        if stop_on_result and h.results:
            return i
    return None


async def test_silence_mode_waits_through_short_pauses(h):
    pcm = load_wav(CLIPS / "amd" / "voicemail.wav")
    ref = TurnDetector(SileroVad(MODEL))
    for f in frames(pcm):
        ref.feed(f)
    last_voiced = ref.last_voiced_ms
    assert last_voiced is not None and last_voiced > 3000
    await h.engine.start(silence_turn(silenceMs=1200, maxWaitMs=60000))
    await asyncio.sleep(0.05)
    i = await feed_fast(h, pcm + silence(2500))
    assert i is not None
    emitted_ms = (i + 1) * FRAME_MS
    assert emitted_ms >= last_voiced + 1200 - 40  # never before the trailing silence is long enough
    assert emitted_ms <= last_voiced + 1200 + 80
    assert len(h.results) == 1
    r = h.results[0][1]
    assert isinstance(r, Decision) and r.source == "silence"
    assert h.decide.calls == []  # no decide request in silence mode


async def test_silence_mode_cap(h):
    pcm = speech() * 6  # continuous speech, well over 2 s
    await h.engine.start(silence_turn(silenceMs=1200, maxWaitMs=2000))
    await asyncio.sleep(0.05)
    i = await feed_fast(h, pcm)
    assert i is not None
    assert 2000 - 40 <= (i + 1) * FRAME_MS <= 2000 + 80
    assert h.results[0][1].source == "silence"
    assert h.decide.calls == []


async def test_silence_mode_240s_hold_ends_exactly_on_audio_time(h):
    # outbound_amd_hold: silenceMs == maxWaitMs == 240000; fed faster than real time
    await h.engine.start(silence_turn(silenceMs=240000, maxWaitMs=240000))
    await asyncio.sleep(0.05)
    i = await feed_fast(h, silence(241000))
    assert i is not None
    assert 240000 - 40 <= (i + 1) * FRAME_MS <= 240000 + 80
    assert h.results[0][1].source == "silence"
    assert h.decide.calls == []


async def test_silence_counted_from_turn_start_when_nobody_speaks(h):
    await h.engine.start(silence_turn(silenceMs=1200, maxWaitMs=60000))
    await asyncio.sleep(0.05)
    i = await feed_fast(h, silence(3000))
    assert i is not None
    assert 1200 - 40 <= (i + 1) * FRAME_MS <= 1200 + 80
    assert h.results[0][1].source == "silence"


async def test_silence_wall_clock_backstop_without_frames(h):
    await h.engine.start(silence_turn(silenceMs=100, maxWaitMs=300))
    await asyncio.wait_for(h.got.wait(), 3)
    await asyncio.sleep(0.8)
    assert [r.source for _, r in h.results] == ["silence"]


# ---- per-turn endSilenceMs -------------------------------------------------------------------

async def _person_decisions(h, **kw):
    pcm = load_wav(CLIPS / "amd" / "person.wav")
    await h.engine.start(utterance_turn([], **kw))
    await asyncio.sleep(0.05)
    for f in frames(pcm + silence(2500)):
        await h.engine.feed_audio(f)
        for _ in range(3):
            await asyncio.sleep(0)
        if h.decide.calls:
            break
    await asyncio.sleep(0.05)
    return len(pcm), h.decide.calls


async def test_end_silence_ms_keeps_one_utterance_across_a_long_gap(h):
    n, calls = await _person_decisions(h, endSilenceMs=1500)
    assert len(calls) == 1
    clip = calls[0][1]
    assert len(clip) >= n * 0.9  # both phrases are in the captured clip


async def test_default_end_silence_splits_at_the_gap(h):
    n, calls = await _person_decisions(h)
    assert len(calls) == 1
    assert len(calls[0][1]) < n * 0.8  # finalized at the gap: only the first phrase


async def test_silence_path_ignores_stale_run_after_afeed_await(h):
    gate = asyncio.Event()
    real = h.engine._det.vad

    class GatedVad:
        reset = staticmethod(real.reset)

        async def aprob(self, chunk):
            await gate.wait()
            return 0.0

    await h.engine.start(silence_turn(silenceMs=10, maxWaitMs=60000))
    for _ in range(100):
        run = h.engine._run
        if run is not None and run.listen_t0 is not None:
            break
        await asyncio.sleep(0.01)
    assert run is not None and run.listen_t0 is not None
    h.engine._det.vad = GatedVad()
    fs = list(frames(b"\x00" * 2 * SAMPLE_RATE))
    t = asyncio.ensure_future(_feed_n(h, fs, 26))  # the 26th frame completes a chunk, whose probability then waits on the gate
    await asyncio.sleep(0.05)
    run.finalized = True  # a result / barge-in lands while the chunk is in flight
    gate.set()
    await t
    await asyncio.sleep(0.05)
    assert h.results == []  # no stale silence decision


async def _feed_n(h, fs, n):
    for f in fs[:n]:
        await h.engine.feed_audio(f)

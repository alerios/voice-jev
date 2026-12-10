"""In-process turn engine (design section 5.3): paced TTS playback, VAD barge-in, capture, DTMF, decide."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .audio import FRAME_BYTES, FRAME_MS, SAMPLE_RATE, frames
from .decide import DecideResult
from .playout import PlayoutClock
from .vad import SpeechContinues, SpeechEnd, SpeechStart, TurnDetector

log = logging.getLogger(__name__)

BYTES_PER_MS = FRAME_BYTES // FRAME_MS  # 16


class Action(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Listen(BaseModel):
    """`windowMs` counts the whole captured clip, pre-roll included: the clip is exactly windowMs long and
    starts up to 300 ms before the confirmed speech start, so the window runs from the first sound (which
    lies inside the pre-roll) rather than from the later SpeechStart confirmation."""

    mode: Literal["utterance", "window", "silence"] = "utterance"
    windowMs: int = 3000
    endSilenceMs: int | None = None  # utterance mode: trailing silence that ends the utterance (None = detector default)
    silenceMs: int = 1200  # silence mode: no voiced chunk for this long ends the turn (no decide request)
    maxWaitMs: int = 20000  # silence mode: hard cap
    noInputTimeoutMs: int = 6000
    maxUtteranceMs: int = 12000
    state: str = ""
    questions: dict = Field(default_factory=dict)
    dtmfMap: dict[str, list[str]] = Field(default_factory=dict)


class Turn(BaseModel):
    turnId: str
    say: list[str] = Field(default_factory=list)
    bargeIn: bool = False
    listen: Listen | None = None
    action: Action | None = None


class Decision(BaseModel):
    type: Literal["decision"] = "decision"
    turnId: str
    source: Literal["voice", "dtmf", "noInput", "error", "silence"]
    answers: dict = Field(default_factory=dict)
    bargedIn: bool = False
    timing: dict[str, int] = Field(default_factory=lambda: {"speechEndToDecisionMs": 0, "engineMs": 0})
    usage: dict[str, float] = Field(default_factory=lambda: {"decisionEstUsd": 0.0, "ttsChars": 0})
    error: str | None = None


class TurnEnded(BaseModel):
    type: Literal["turnEnded"] = "turnEnded"
    turnId: str
    action: Action | None = None


class MediaPort(Protocol):
    async def send_audio(self, frame: bytes) -> None: ...
    async def kill_audio(self) -> None: ...
    async def send_text(self, obj: dict) -> None: ...


class Pacer:
    """Sends 20 ms frames in real time, never more than `lead_ms` of audio ahead of the wall clock.
    Pacing is driven by the process-wide PlayoutClock; sends of one pacer run one at a time in a task the
    clock starts only when the previous one finished."""

    def __init__(self, send: Callable[[bytes], Awaitable[None]], lead_ms: int = 200,
                 on_late: Callable[[float], None] | None = None, late_ms: int = 40,
                 clock: PlayoutClock | None = None):
        self._send = send
        self._on_late = on_late  # called with the lateness in seconds when a frame went out > late_ms late
        self._late = late_ms / 1000
        self._lead = lead_ms / 1000
        self._step = FRAME_MS / 1000
        self._clock = clock
        self._queue: deque[memoryview | bytes] = deque()
        self._sender: asyncio.Task[None] | None = None
        self._play_end = 0.0  # loop time at which everything sent so far has finished playing
        self._anchor = 0.0  # earliest time the head frame could have gone out (see _send_due)
        self._wake = asyncio.Event()  # set by stop()
        self._idle = asyncio.Event()  # set while nothing is queued or being sent
        self._idle.set()

    def play(self, pcm: bytes) -> None:
        if not self._queue and not self._sending():
            self._anchor = asyncio.get_running_loop().time()  # fresh start: nothing was due before now
        self._queue.extend(frames(pcm))
        self._wake.clear()
        self._idle.clear()
        if self._clock is None:
            self._clock = PlayoutClock.default()
        self._clock.register(self)

    def _sending(self) -> bool:
        return self._sender is not None and not self._sender.done()

    def _ready(self, now: float) -> bool:
        """The head frame may go out: it is within `lead` of the audio already sent (or the clock restarts)."""
        return self._play_end < now or self._play_end + self._step - self._lead <= now

    def _tick(self, now: float) -> None:
        """Called by the clock for a registered pacer."""
        if not self._queue:
            if not self._sending():
                self._finish()
            return
        if not self._sending() and self._ready(now):
            loop = asyncio.get_running_loop()
            self._sender = asyncio.Task(self._send_due(), loop=loop, name="playout-send", eager_start=True)

    def _finish(self) -> None:
        if self._clock is not None:
            self._clock.unregister(self)
        self._idle.set()

    async def _send_due(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._queue:
                now = loop.time()
                # due time of this frame; `_anchor` is the earliest it could have gone out (start of play,
                # or the end of the previous send inside a burst), so the initial lead window is not "late"
                due = max(self._play_end + self._step - self._lead, self._anchor)
                if self._play_end < now:
                    self._play_end = now  # underrun: restart the playout clock
                if self._play_end + self._step - self._lead - now > 0:
                    break
                frame = self._queue.popleft()
                self._play_end += self._step
                await self._send(bytes(frame))
                done = loop.time()
                if self._on_late is not None and done - due > self._late:
                    self._on_late(done - due)
                if self._play_end + self._step - self._lead <= self._anchor + self._step:
                    self._anchor = done  # still inside the lead burst: the next frame is due once this one is out
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a failing send (closed socket) or callback: drop the audio, stop this pacer
            log.warning("playout send failed (%s); stopping this pacer", type(e).__name__)
            self._queue.clear()
            self._play_end = 0.0
            self._wake.set()
        finally:
            if not self._queue:
                self._finish()

    def stop(self) -> None:
        self._queue.clear()
        sender, self._sender = self._sender, None  # a cancelling sender must not count as "sending"
        if sender is not None and not sender.done() and sender is not asyncio.current_task():
            sender.cancel()
        self._play_end = 0.0
        self._wake.set()
        self._finish()

    async def aclose(self) -> None:
        sender = self._sender
        self.stop()
        if sender is not None and sender is not asyncio.current_task():
            await asyncio.gather(sender, return_exceptions=True)

    async def drained(self) -> None:
        """Returns when everything queued has been sent and played out, or when stop() is called."""
        loop = asyncio.get_running_loop()
        while not self._wake.is_set():
            if not self._idle.is_set():
                waiters = {asyncio.ensure_future(self._idle.wait()), asyncio.ensure_future(self._wake.wait())}
                try:
                    await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for w in waiters:
                        w.cancel()
                continue
            rem = self._play_end - loop.time()
            if rem <= 0:
                return
            try:
                await asyncio.wait_for(self._wake.wait(), rem)
            except TimeoutError:
                return


class EnginePlayout:
    """Same surface as Pacer, but the engine paces the audio: each prompt goes out whole (binary messages of at
    most 256 KiB) followed by a `{"type":"mark"}`; `drained()` waits for that mark's `played`/`cleared` event.
    One mark per prompt, so far fewer than the engine's 32 outstanding marks per stream. Sends run one at a
    time in a task that exists only while something is queued."""

    CHUNK = 262144

    BYTES_PER_S = SAMPLE_RATE * 2  # 8 kHz mono L16 = 16000

    def __init__(self, send_audio: Callable[[bytes], Awaitable[None]],
                 send_text: Callable[[dict], Awaitable[None]],
                 on_timeout: Callable[[], None] | None = None, grace_s: float = 5.0):
        self._send_audio, self._send_text = send_audio, send_text
        self._on_timeout = on_timeout
        self._grace = grace_s
        self._end: dict[str, float] = {}  # sent mark -> loop time its audio should have finished playing
        self._play_end = 0.0  # same, for everything sent so far
        self._last_name: str | None = None
        self._n = 0
        self._pending: dict[str, asyncio.Event] = {}  # mark name -> resolved on played/cleared/close
        self._last: asyncio.Event | None = None
        self._queue: deque[tuple[bytes, str]] = deque()
        self._sender: asyncio.Task[None] | None = None
        self._inflight: str | None = None  # prompt being sent: its mark is not in the engine yet

    def play(self, pcm: bytes) -> None:
        self._n += 1
        name = f"p{self._n}"
        ev = asyncio.Event()
        self._pending[name] = ev
        self._last = ev
        self._last_name = name
        self._queue.append((pcm, name))
        if self._sender is None or self._sender.done():
            self._sender = asyncio.get_running_loop().create_task(self._run(), name="engine-playout-send")

    async def _run(self) -> None:
        try:
            while self._queue:
                pcm, name = self._queue.popleft()
                self._inflight = name
                view = memoryview(pcm)
                for i in range(0, len(view), self.CHUNK):
                    await self._send_audio(bytes(view[i : i + self.CHUNK]))
                await self._send_text({"type": "mark", "name": name})
                self._inflight = None
                now = asyncio.get_running_loop().time()
                self._play_end = max(now, self._play_end) + len(pcm) / self.BYTES_PER_S
                self._end[name] = self._play_end
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a failing send (closed socket): nothing more will be marked
            log.warning("engine playout send failed (%s)", type(e).__name__)
            self._resolve_all()

    def on_mark(self, name: str, state: str) -> None:
        ev = self._pending.pop(name, None)
        self._end.pop(name, None)
        if ev is not None:
            ev.set()
        if not self._pending:
            self._play_end = 0.0

    def _resolve_all(self) -> None:
        self._queue.clear()
        self._inflight = None
        self._end.clear()
        self._play_end = 0.0
        pending, self._pending = self._pending, {}
        for ev in pending.values():
            ev.set()

    def stop(self) -> None:
        """The turn code sends killAudio itself; marks already sent come back `cleared` (drained() waits for
        them, bounded). A prompt not (fully) sent has no mark in the engine, so it is resolved here. The retire
        path (stop + aclose) resolves everything locally."""
        unsent = [n for _, n in self._queue]
        self._queue.clear()
        if self._inflight is not None:
            unsent.append(self._inflight)
            self._inflight = None
        for name in unsent:
            self._end.pop(name, None)
            ev = self._pending.pop(name, None)
            if ev is not None:
                ev.set()
        sender, self._sender = self._sender, None
        if sender is not None and not sender.done() and sender is not asyncio.current_task():
            sender.cancel()

    def closed(self) -> None:
        """The stream is gone: no more events will come."""
        sender, self._sender = self._sender, None
        if sender is not None and not sender.done() and sender is not asyncio.current_task():
            sender.cancel()
        self._resolve_all()

    async def aclose(self) -> None:
        sender = self._sender
        self.closed()
        if sender is not None and sender is not asyncio.current_task():
            await asyncio.gather(sender, return_exceptions=True)

    async def drained(self) -> None:
        """Returns when the latest mark was played or cleared (or the stream closed); at once when idle.
        Bounded: if the mark is not answered within its audio's expected play time + grace (the engine
        rejected or lost it), everything outstanding is resolved, a warning logged and the timeout counted."""
        loop = asyncio.get_running_loop()
        while self._last is not None and not self._last.is_set():
            end = self._end.get(self._last_name or "")
            if end is None:
                wait = 0.05  # still being sent
            else:
                wait = end + self._grace - loop.time()
                if wait <= 0:
                    log.warning("engine playout: mark not answered in time; resolving outstanding marks")
                    if self._on_timeout is not None:
                        self._on_timeout()
                    self._resolve_all()
                    return
            try:
                await asyncio.wait_for(self._last.wait(), wait)
            except TimeoutError:
                pass


class _Run:
    """State of one active turn."""

    def __init__(self, turn: Turn):
        self.turn = turn
        self.tasks: set[asyncio.Future] = set()
        self.speak_task: asyncio.Task | None = None
        self.noinput_task: asyncio.Task | None = None
        self.decide_task: asyncio.Task | None = None
        self.playing = bool(turn.say)
        self.cap: bytearray | None = None  # captured caller audio, from the onset (pre-roll included)
        self.pending = False  # capture started during playback, barge-in not yet confirmed
        self.barged = False
        self.finalized = False  # capture closed or DTMF decided: no more audio is used
        self.finished = False  # a result was reported (or is being reported)
        self.retired = False  # replaced or closed: a queued result for this run is stale
        self.watchdog: asyncio.Task | None = None  # engine-VAD: fires if a speechStart never gets its speechEnd
        self.last_voiced: float | None = None  # engine-VAD silence mode: loop time of the last voiced event
        self.listen_t0: float | None = None  # silence mode: detector audio time when listening began
        self.tts_chars = sum(len(s) for s in turn.say)


class TurnEngine:
    """Contract for `on_result`: it may block (it is awaited by one dispatcher task, never by the
    audio path, so feed_audio/feed_dtmf do not wait for it); it is called sequentially in emission
    order; it is never cancelled by start() (only by close()); an exception is logged and does not
    stop later deliveries; a stale result (turn replaced or engine closed) is never delivered. It may
    itself call start()."""

    def __init__(
        self,
        media: MediaPort,
        tts,
        decide,
        detector: TurnDetector,
        voice: str,
        on_result: Callable[[Decision | TurnEnded], Awaitable[None]],
        *,
        barge_in_min_ms: int = 250,
        lead_ms: int = 200,
        metrics=None,
        engine_vad: bool = False,
        vad_trailing_ms: int | None = None,
    ):
        self._media, self._tts, self._decide, self._det = media, tts, decide, detector
        self._voice, self._on_result = voice, on_result
        self._barge_ms = barge_in_min_ms
        self._metrics = metrics
        self.engine_vad = engine_vad  # the engine does the VAD: on_vad_event/on_utterance instead of feed_audio
        self._vad_trailing_ms = vad_trailing_ms
        self._pacer: Pacer | EnginePlayout = Pacer(
            media.send_audio, lead_ms,
            on_late=(lambda _l: metrics.inc("voiceapp_media_frames_late_total")) if metrics is not None else None,
        )
        self._run: _Run | None = None
        self._closed = False
        self._results: asyncio.Queue[tuple[_Run, Decision | TurnEnded]] = asyncio.Queue()
        self._dispatcher: asyncio.Task[None] | None = None

    def use_engine_playout(self) -> None:
        """The engine offered marks on this call: it paces the audio, we wait on its mark events. Only
        before the first turn (the Pacer has nothing in flight then)."""
        if not isinstance(self._pacer, EnginePlayout):
            self._pacer = EnginePlayout(
                self._media.send_audio, self._media.send_text,
                on_timeout=(lambda: self._metrics.inc("voiceapp_playout_mark_timeouts_total"))
                if self._metrics is not None else None)

    def on_mark(self, name: str, state: str) -> None:
        if isinstance(self._pacer, EnginePlayout):
            self._pacer.on_mark(name, state)

    def on_media_closed(self) -> None:
        """The media stream is gone: nothing waiting on playout may hang."""
        if isinstance(self._pacer, EnginePlayout):
            self._pacer.closed()

    # ---- lifecycle -------------------------------------------------------------------------

    async def start(self, turn: Turn) -> None:
        """Begin a turn, replacing any active one: stops playback, cancels its decide, drops its result."""
        if self._closed:
            return
        await self._retire(kill=True)
        run = _Run(turn)
        self._run = run
        if self.engine_vad:
            await self._vad_turn_start(run)
            if self._run is not run:
                return
        else:
            self._det.reset()
            self._det.end_silence_ms = (turn.listen.endSilenceMs if turn.listen and turn.listen.endSilenceMs
                                        else self._det.default_end_silence_ms)
        run.speak_task = self._spawn(run, self._speak(run))

    async def close(self) -> None:
        self._closed = True
        await self._retire(kill=False)
        d, self._dispatcher = self._dispatcher, None
        if d is not None and not d.done():
            d.cancel()
            if d is not asyncio.current_task():
                await asyncio.gather(d, return_exceptions=True)

    async def _retire(self, kill: bool) -> None:
        run, self._run = self._run, None
        if run is None:
            await self._pacer.aclose()
            return
        was_playing = run.playing
        run.playing = False
        run.finished = True  # nothing from this turn may be reported any more
        run.retired = True
        me = asyncio.current_task()
        pending = [t for t in run.tasks if t is not me and not t.done()]
        for t in pending:
            t.cancel()
        self._pacer.stop()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._pacer.aclose()
        if kill and was_playing:
            await self._kill()

    def _spawn(self, run: _Run, coro) -> asyncio.Task:
        t = asyncio.get_running_loop().create_task(coro)
        run.tasks.add(t)
        t.add_done_callback(run.tasks.discard)
        return t

    def _emit(self, run: _Run, result: Decision | TurnEnded) -> None:
        if self._closed or self._run is not run or run.finished:
            return  # stale: the turn was replaced or the engine closed
        run.finished = True
        if self._metrics is not None and isinstance(result, Decision):
            self._metrics.inc("voiceapp_decisions_total", result.source)
        self._results.put_nowait((run, result))
        if self._dispatcher is None or self._dispatcher.done():
            self._dispatcher = asyncio.get_running_loop().create_task(self._dispatch())

    async def _dispatch(self) -> None:
        while True:
            run, result = await self._results.get()
            if self._closed or (run.retired and self._run is not run):
                continue  # replaced before delivery
            try:
                await self._on_result(result)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("on_result failed for turn %s", run.turn.turnId)

    async def _vad_send(self, obj: dict) -> None:
        try:
            await self._media.send_text(obj)
        except Exception:
            log.exception("vad control send failed")

    async def _vad_turn_start(self, run: _Run) -> None:
        """Reset and re-arm the engine VAD with this turn's parameters (no listen: just reset and disarm)."""
        listen = run.turn.listen
        if listen is None:
            await self._vad_send({"type": "vad", "reset": True, "armed": False})
            return
        if listen.mode == "window":
            end, mx = 0, listen.windowMs
        elif listen.mode == "utterance":
            end, mx = listen.endSilenceMs or self._det.default_end_silence_ms, listen.maxUtteranceMs
        else:
            end, mx = self._det.default_end_silence_ms, listen.maxUtteranceMs
        trailing = end if self._vad_trailing_ms is None else min(self._vad_trailing_ms, end)  # engine: T <= E
        await self._vad_send({"type": "vad", "reset": True, "armed": True, "endSilenceMs": end,
                              "maxUtteranceMs": mx, "trailingMs": trailing})

    async def _vad_disarm(self) -> None:
        """Engine-VAD mode: the turn has its answer (or gave up); stop the engine segmenting until the next turn."""
        if self.engine_vad:
            await self._vad_send({"type": "vad", "armed": False})

    async def _kill(self) -> None:
        try:
            await self._media.kill_audio()
        except Exception:
            log.exception("kill_audio failed")

    # ---- speaking --------------------------------------------------------------------------

    async def _speak(self, run: _Run) -> None:
        turn = run.turn
        tts_error: str | None = None
        nxt: asyncio.Future | None = None
        sent = False  # some audio of this turn went to the media port
        try:
            if turn.say:
                nxt = asyncio.ensure_future(self._tts.synth(turn.say[0], self._voice))
            for i in range(len(turn.say)):
                assert nxt is not None
                pcm = await nxt
                nxt = asyncio.ensure_future(self._tts.synth(turn.say[i + 1], self._voice)) if i + 1 < len(turn.say) else None
                if self._run is not run:
                    return
                self._pacer.play(pcm)
                sent = True
            await self._pacer.drained()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # TTS failure: do not hang the turn
            log.warning("TTS failed for turn %s: %s", turn.turnId, e)
            tts_error = f"tts_error:{type(e).__name__}"
            self._pacer.stop()
            if sent and isinstance(self._pacer, EnginePlayout) and self._run is run:
                await self._kill()  # earlier prompts are whole in the engine: do not let them play on
        finally:
            if nxt is not None:
                if not nxt.done():
                    nxt.cancel()
                elif not nxt.cancelled():
                    nxt.exception()  # retrieve, so an unused prefetch failure is not logged as unretrieved
        if self._run is not run or run.finished:
            return
        run.playing = False
        if turn.listen is None:
            self._emit(run, TurnEnded(turnId=turn.turnId, action=turn.action))
        elif tts_error is not None:
            run.finalized = True
            await self._vad_disarm()
            self._emit(run, self._decision(run, "error", error=tts_error))
        elif turn.listen.mode == "silence" and self.engine_vad:
            run.listen_t0 = asyncio.get_running_loop().time()
            run.noinput_task = self._spawn(run, self._silence_watch(run))
        elif turn.listen.mode == "silence":
            run.listen_t0 = self._det.t_ms
            # wall-clock backstop for when caller frames stop arriving (DTX, dropped RTP)
            run.noinput_task = self._spawn(run, self._silence_backstop(run))
        elif run.cap is not None:
            run.pending = False  # the caller was already speaking when the prompt ended
        else:
            run.noinput_task = self._spawn(run, self._noinput(run))

    async def _silence_watch(self, run: _Run) -> None:
        """Engine-VAD silence mode on the app's clock, polled every 50 ms: ends silenceMs after the later of
        the listen start and the last voiced event, or at maxWaitMs."""
        loop = asyncio.get_running_loop()
        listen = run.turn.listen
        t0 = run.listen_t0
        while True:
            await asyncio.sleep(0.05)
            if run.finished or run.finalized:
                return
            now = loop.time()
            ref = t0 if run.last_voiced is None else max(t0, run.last_voiced)
            if now - ref >= listen.silenceMs / 1000 or now - t0 >= listen.maxWaitMs / 1000:
                run.finalized = True
                await self._vad_disarm()
                self._emit(run, self._decision(run, "silence"))
                return

    async def _silence_backstop(self, run: _Run) -> None:
        await asyncio.sleep(run.turn.listen.maxWaitMs / 1000 + 0.5)
        run.finalized = True
        self._emit(run, self._decision(run, "silence"))

    async def _noinput(self, run: _Run) -> None:
        await asyncio.sleep(run.turn.listen.noInputTimeoutMs / 1000)
        if run.cap is None:
            if self.engine_vad:
                run.finalized = True  # no speech event may start a capture while the disarm is in flight
                await self._vad_disarm()
            self._emit(run, self._decision(run, "noInput"))

    # ---- caller audio ----------------------------------------------------------------------

    async def on_vad_event(self, ev: dict) -> None:
        """Engine-VAD mode: a `{"event":"vad",...}` text event from the media socket."""
        run = self._run
        if self._closed or run is None or run.turn.listen is None or run.finished or run.finalized:
            return
        typ = ev.get("type")
        if run.turn.listen.mode == "silence":
            if typ in ("speechStart", "speaking"):
                run.last_voiced = asyncio.get_running_loop().time()
            return
        if typ == "speechStart":
            # the engine has one open segment: a start always (re)starts it, replacing stale capture state
            run.cap = bytearray()  # marker: speech began (the clip arrives with speechEnd)
            run.pending = run.playing
            if run.noinput_task is not None:
                run.noinput_task.cancel()
            self._arm_speech_watchdog(run)
        elif typ == "speechEnd":
            self._cancel_watchdog(run)
        elif typ == "speaking":
            ms = ev.get("ms")
            if (run.pending and run.playing and run.turn.bargeIn and isinstance(ms, (int, float))
                    and ms >= self._barge_ms):
                await self._barge(run)

    def _arm_speech_watchdog(self, run: _Run) -> None:
        """A speechStart must get its speechEnd within M + E + 1 s (the engine dropped the segment otherwise)."""
        self._cancel_watchdog(run)
        listen = run.turn.listen
        if listen.mode == "window":
            m, e = listen.windowMs, 0
        else:
            m, e = listen.maxUtteranceMs, listen.endSilenceMs or self._det.default_end_silence_ms
        run.watchdog = self._spawn(run, self._speech_watchdog(run, (m + e + 1000) / 1000))

    @staticmethod
    def _cancel_watchdog(run: _Run) -> None:
        if run.watchdog is not None:
            run.watchdog.cancel()
            run.watchdog = None

    async def _speech_watchdog(self, run: _Run, delay_s: float) -> None:
        await asyncio.sleep(delay_s)
        run.watchdog = None
        log.warning("engine VAD: speechStart without speechEnd for %.1fs, resetting capture turn=%s",
                    delay_s, run.turn.turnId)
        self.on_clip_dropped()

    def on_clip_dropped(self) -> None:
        """Engine-VAD mode: the app dropped a clip (wrong length or no matching speechEnd). Forget the capture
        so the turn keeps listening, and re-arm the no-input timer if nothing is captured and we are listening."""
        run = self._run
        if self._closed or run is None or run.turn.listen is None or run.finished or run.finalized:
            return
        if run.turn.listen.mode == "silence":
            return
        run.cap, run.pending = None, False
        self._cancel_watchdog(run)
        if not run.playing:
            if run.noinput_task is not None:
                run.noinput_task.cancel()
            run.noinput_task = self._spawn(run, self._noinput(run))

    async def on_utterance(self, pcm: bytes) -> None:
        """Engine-VAD mode: the binary clip that follows a speechEnd."""
        run = self._run
        if self._closed or run is None or run.turn.listen is None or run.finished or run.finalized:
            return
        if run.turn.listen.mode == "silence" or run.cap is None:
            return  # no clip is used in silence mode; a clip without a speechStart in this turn is stale
        if run.pending:
            run.cap, run.pending = None, False  # talk over a prompt that did not barge in: not an answer
            return  # the engine stays armed
        run.finalized = True
        await self._vad_disarm()
        if self._run is not run or self._closed or run.finished:
            return  # the turn was replaced or closed while the disarm was in flight: no decide on it
        self._finalize(run, pcm)

    async def feed_audio(self, frame: bytes) -> None:
        run = self._run
        if self._closed or run is None or run.turn.listen is None or run.finished or run.finalized:
            return
        if run.turn.listen.mode == "silence":
            await self._det.afeed(frame)
            if self._run is not run or run.finished or run.finalized:
                return  # a reset, result or barge-in may have intervened while awaiting
            self._check_silence(run)
            return
        was_capturing = run.cap is not None
        if was_capturing:
            run.cap += frame
        for ev in await self._det.afeed(frame):
            if run.finalized or run.finished or self._run is not run:
                return
            await self._on_event(run, ev)
        if self._run is not run or run.finished or run.finalized:
            return  # a barge-in kill or a result may have intervened while awaiting
        cap = run.cap
        if cap is None or run.pending or run.finalized:
            return
        listen = run.turn.listen
        limit = (listen.windowMs if listen.mode == "window" else listen.maxUtteranceMs) * BYTES_PER_MS
        if len(cap) >= limit:
            self._finalize(run, bytes(cap[:limit]))

    def _check_silence(self, run: _Run) -> None:
        """Silence mode, on audio time: end once silenceMs passed since the last voiced chunk (or since
        listening began), or at maxWaitMs. Not before the prompt (if any) has finished playing."""
        t0 = run.listen_t0
        if t0 is None or run.finished:
            return
        listen = run.turn.listen
        now = self._det.t_ms
        last = self._det.last_voiced_ms
        ref = t0 if last is None else max(t0, last)
        if now - ref >= listen.silenceMs or now - t0 >= listen.maxWaitMs:
            run.finalized = True
            self._emit(run, self._decision(run, "silence"))

    async def _on_event(self, run: _Run, ev) -> None:
        listen = run.turn.listen
        if isinstance(ev, SpeechStart):
            if run.cap is not None:
                return
            run.cap = bytearray(ev.pre_roll)  # keeps the onset
            run.pending = run.playing
            if run.noinput_task is not None:
                run.noinput_task.cancel()
        elif isinstance(ev, SpeechContinues):
            if run.pending and run.playing and run.turn.bargeIn and ev.ms >= self._barge_ms:
                await self._barge(run)
        elif isinstance(ev, SpeechEnd):
            if run.cap is None:
                return
            if run.pending:
                run.cap, run.pending = None, False  # talk over a prompt that did not barge in: not an answer
            elif listen.mode == "utterance":
                self._finalize(run, bytes(run.cap))

    async def _barge(self, run: _Run) -> None:
        run.pending = False
        run.barged = True
        run.playing = False
        if run.speak_task is not None:
            run.speak_task.cancel()
        self._pacer.stop()
        await self._kill()

    def _finalize(self, run: _Run, pcm: bytes) -> None:
        run.finalized = True
        self._cancel_watchdog(run)
        t_end = time.monotonic()
        run.decide_task = self._spawn(run, self._decide_turn(run, pcm, t_end))

    async def _decide_turn(self, run: _Run, pcm: bytes, t_end: float) -> None:
        listen = run.turn.listen
        try:
            res = await self._decide.decide(pcm, listen.state, listen.questions)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("decide raised for turn %s", run.turn.turnId)
            res = DecideResult(ok=False, error=f"decide_error:{type(e).__name__}")
        ms = int((time.monotonic() - t_end) * 1000)
        if self._metrics is not None:
            self._metrics.observe("voiceapp_decide_ms", ms)
        if res.ok:
            d = self._decision(run, "voice", answers=res.answers, total_ms=ms, engine_ms=res.latency_ms, usd=res.est_usd)
        else:
            d = self._decision(run, "error", total_ms=ms, engine_ms=res.latency_ms, error=res.error or "error")
        self._emit(run, d)

    def _decision(self, run: _Run, source: str, *, answers: dict | None = None, total_ms: int = 0,
                  engine_ms: int = 0, usd: float = 0.0, error: str | None = None) -> Decision:
        return Decision(
            turnId=run.turn.turnId, source=source, answers=answers or {}, bargedIn=run.barged,
            timing={"speechEndToDecisionMs": total_ms, "engineMs": engine_ms},
            usage={"decisionEstUsd": usd, "ttsChars": run.tts_chars}, error=error,
        )

    # ---- DTMF ------------------------------------------------------------------------------

    async def feed_dtmf(self, digit: str) -> None:
        run = self._run
        if self._closed or run is None or run.turn.listen is None or run.finished:
            return
        entry = run.turn.listen.dtmfMap.get(digit)
        if not entry or len(entry) < 2:
            return
        q, opt = entry[0], entry[1]
        run.finalized = True
        interrupted = run.playing
        me = asyncio.current_task()
        for t in list(run.tasks):
            if t is not me:
                t.cancel()
        if interrupted:
            run.playing = False
            self._pacer.stop()
            await self._kill()
        run.barged = run.barged or interrupted
        await self._vad_disarm()
        self._emit(run, self._decision(
            run, "dtmf", answers={q: {"type": "choice", "choice": opt, "confidence": 1.0}}))

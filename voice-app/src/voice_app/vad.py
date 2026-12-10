"""Silero VAD (ONNX) and a turn detector built on 20 ms frames."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import FRAME_BYTES, FRAME_MS, SAMPLE_RATE, to_int16

CHUNK = SAMPLE_RATE * 32 // 1000  # 256 samples per VAD step at 8 kHz (Silero v5 8 kHz window), 32 ms
CONTEXT = CHUNK // 8  # 32: Silero v5 needs the previous 32 samples prepended at 8 kHz (as in the official OnnxWrapper)
CHUNK_MS = CHUNK * 1000 / SAMPLE_RATE  # 32 ms


class SileroVad:
    @staticmethod
    def load_session(model_path: Path) -> ort.InferenceSession:
        """The (stateless, thread-safe) ONNX session; load once and share it across calls."""
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])

    def __init__(self, model_path: Path | None = None, session: ort.InferenceSession | None = None):
        """All recurrent state lives in this instance, so give each call its own SileroVad built on a shared `session`."""
        if session is None:
            if model_path is None:
                raise ValueError("model_path or session required")
            session = self.load_session(model_path)
        self._sess = session
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def prob(self, chunk: np.ndarray) -> float:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size != CHUNK:
            raise ValueError(f"expected {CHUNK} samples, got {x.size}")
        inp = np.concatenate([self._context, x])[None, :]
        out, self._state = self._sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
        self._context = x[-CONTEXT:]
        return float(out[0][0])

    async def aprob(self, chunk: np.ndarray) -> float:
        return self.prob(chunk)


class SlotReleased(Exception):
    """The VAD slot was released (call ending) while its chunk was pending. Re-exported by vad_batch."""


@dataclass(frozen=True)
class SpeechStart:
    at_ms: float
    pre_roll: bytes


@dataclass(frozen=True)
class SpeechContinues:
    ms: float


@dataclass(frozen=True)
class SpeechEnd:
    at_ms: float


VadEvent = SpeechStart | SpeechContinues | SpeechEnd


class TurnDetector:
    def __init__(
        self,
        vad,
        start_ms: int = 200,
        end_silence_ms: int = 600,
        pre_roll_ms: int = 300,
        threshold: float = 0.5,
    ):
        self.vad = vad
        self.start_ms = start_ms
        self.default_end_silence_ms = end_silence_ms
        self.end_silence_ms = end_silence_ms  # per-turn override: the engine sets it on turn start
        self.threshold = threshold
        self._pre_roll_bytes = pre_roll_ms * SAMPLE_RATE // 1000 * 2
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self._epoch = getattr(self, "_epoch", 0) + 1  # an afeed awaiting a probability drops its stale result
        self._buf = np.empty(CHUNK + FRAME_BYTES // 2, dtype=np.int16)  # leftover (< CHUNK) + one frame
        self._fill = 0
        self._ring = bytearray(self._pre_roll_bytes)  # zero-padded so pre_roll is always full length
        self._t = 0.0  # ms of audio consumed by the VAD
        self.last_voiced_ms: float | None = None  # audio time at the end of the last voiced chunk
        self._in_speech = False
        self._voiced_run = 0.0
        self._silence_run = 0.0
        self._speech_ms = 0.0

    @property
    def t_ms(self) -> float:
        """Audio time (ms) consumed by the VAD since the last reset."""
        return self._t

    def _ingest(self, frame: bytes) -> None:
        self._ring += frame
        del self._ring[: len(self._ring) - self._pre_roll_bytes]
        x = to_int16(frame)
        need = self._fill + x.size
        if need > self._buf.size:  # frames larger than one 20 ms frame: grow once
            self._buf = np.concatenate([self._buf[: self._fill], np.empty(need - self._fill, dtype=np.int16)])
        self._buf[self._fill : need] = x
        self._fill = need

    def _next_chunk(self) -> np.ndarray | None:
        if self._fill < CHUNK:
            return None
        chunk = self._buf[:CHUNK].astype(np.float32) / 32768.0
        self._buf[: self._fill - CHUNK] = self._buf[CHUNK : self._fill]
        self._fill -= CHUNK
        self._t += CHUNK_MS
        return chunk

    def _after(self, prob: float) -> list[VadEvent]:
        voiced = prob >= self.threshold
        if voiced:
            self.last_voiced_ms = self._t
        return self._step(voiced)

    def feed(self, frame: bytes) -> list[VadEvent]:
        events: list[VadEvent] = []
        self._ingest(frame)
        while (chunk := self._next_chunk()) is not None:
            events += self._after(self.vad.prob(chunk))
        return events

    async def afeed(self, frame: bytes) -> list[VadEvent]:
        events: list[VadEvent] = []
        epoch = self._epoch
        self._ingest(frame)
        while (chunk := self._next_chunk()) is not None:
            try:
                p = await self.vad.aprob(chunk)
            except SlotReleased:
                return []  # the call is ending
            if epoch != self._epoch:
                return events  # reset while the chunk was in flight: the result belongs to the old turn
            events += self._after(p)
        return events

    def _step(self, voiced: bool) -> list[VadEvent]:
        if not self._in_speech:
            self._voiced_run = self._voiced_run + CHUNK_MS if voiced else 0.0
            if self._voiced_run >= self.start_ms:
                self._in_speech = True
                self._silence_run = 0.0
                self._speech_ms = self._voiced_run
                return [SpeechStart(self._t - self._voiced_run, bytes(self._ring))]
            return []
        if voiced:
            self._silence_run = 0.0
            self._speech_ms += CHUNK_MS
            return [SpeechContinues(self._speech_ms)]
        self._silence_run += CHUNK_MS
        if self._silence_run >= self.end_silence_ms:
            self._in_speech = False
            self._voiced_run = 0.0
            return [SpeechEnd(self._t)]
        return []

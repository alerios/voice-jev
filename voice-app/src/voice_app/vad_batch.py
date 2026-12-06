"""One batched Silero ONNX run per tick for every call in the process."""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort

from .audio import SAMPLE_RATE
from .metrics import Metrics
from .vad import CHUNK, CONTEXT

log = logging.getLogger("voice_app.vad")

_INIT_CAP = 64


class SlotReleased(Exception):
    """The slot was released (call ending) while its chunk was pending."""


class _Req:
    __slots__ = ("slot", "chunk", "fut", "gen")

    def __init__(self, slot: "VadSlot", chunk: np.ndarray, fut: asyncio.Future, gen: int):
        self.slot, self.chunk, self.fut, self.gen = slot, chunk, fut, gen


class VadSlot:
    """One call's VAD stream. Its recurrent state is a row in the batcher's arrays."""

    def __init__(self, batcher: "VadBatcher", row: int):
        self._b = batcher
        self.row = row
        self.generation = 0
        self.released = False
        self.pending: _Req | None = None

    async def aprob(self, chunk: np.ndarray) -> float:
        return await self._b._submit(self, chunk)

    def reset(self) -> None:
        self._b._reset_slot(self)

    def release(self) -> None:
        self._b._release_slot(self)


class VadBatcher:
    def __init__(self, session: ort.InferenceSession, tick_ms: float = 32.0, max_batch: int = 256,
                 metrics: Metrics | None = None):
        self._sess = session
        self._tick_s = tick_ms / 1000
        self._max_batch = max_batch
        self._metrics = metrics
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._cap = _INIT_CAP
        self._state = np.zeros((2, self._cap, 128), dtype=np.float32)
        self._ctx = np.zeros((self._cap, CONTEXT), dtype=np.float32)
        self._free: list[int] = list(range(self._cap - 1, -1, -1))
        self._pending: list[_Req] = []
        self._wake = asyncio.Event()
        self._full = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._live = 0

    @property
    def live_slots(self) -> int:
        return self._live

    async def start(self) -> None:
        if self._task is not None:
            return
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vad")
        self._task = asyncio.get_running_loop().create_task(self._run(), name="vad-batcher")

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        for r in self._pending:
            if not r.fut.done():
                r.fut.cancel()
        self._pending.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def slot(self) -> VadSlot:
        if not self._free:
            self._grow()
        row = self._free.pop()
        self._state[:, row] = 0
        self._ctx[row] = 0
        self._live += 1
        return VadSlot(self, row)

    # ---- slot operations -------------------------------------------------------------------

    def _grow(self) -> None:
        old = self._cap
        self._cap = old * 2
        state = np.zeros((2, self._cap, 128), dtype=np.float32)
        state[:, :old] = self._state
        ctx = np.zeros((self._cap, CONTEXT), dtype=np.float32)
        ctx[:old] = self._ctx
        self._state, self._ctx = state, ctx
        self._free.extend(range(self._cap - 1, old - 1, -1))

    def _reset_slot(self, s: VadSlot) -> None:
        if s.released:
            return
        self._state[:, s.row] = 0
        self._ctx[s.row] = 0
        s.generation += 1

    def _release_slot(self, s: VadSlot) -> None:
        if s.released:
            return
        s.released = True
        s.generation += 1
        if s.pending is not None and not s.pending.fut.done():
            s.pending.fut.set_exception(SlotReleased())
        s.pending = None
        self._free.append(s.row)
        self._live -= 1

    async def _submit(self, s: VadSlot, chunk: np.ndarray) -> float:
        if s.released:
            raise RuntimeError("VAD slot released")
        if s.pending is not None:
            raise RuntimeError("VAD slot already has a chunk in flight")
        x = np.array(chunk, dtype=np.float32).reshape(-1)  # own copy
        if x.size != CHUNK:
            raise ValueError(f"expected {CHUNK} samples, got {x.size}")
        fut = asyncio.get_running_loop().create_future()
        req = _Req(s, x, fut, s.generation)
        s.pending = req
        self._pending.append(req)
        self._wake.set()
        if len(self._pending) >= self._max_batch:
            self._full.set()
        try:
            return await fut
        finally:
            if s.pending is req:
                s.pending = None

    # ---- tick loop -------------------------------------------------------------------------

    async def _run(self) -> None:
        """Fixed-period ticks on a monotonic schedule (no drift); a full batch fires at once. The schedule is
        re-anchored only after an idle gap, and an overrunning run skips to the next future deadline."""
        loop = asyncio.get_running_loop()
        deadline: float | None = None
        while True:
            if not self._pending:
                self._wake.clear()
                deadline = None
                await self._wake.wait()
            now = loop.time()
            if deadline is None:
                deadline = now + self._tick_s
            if len(self._pending) < self._max_batch:
                try:
                    await asyncio.wait_for(self._full.wait(), max(0.0, deadline - now))
                except asyncio.TimeoutError:
                    pass
            self._full.clear()
            batch = self._pending[: self._max_batch]
            del self._pending[: self._max_batch]
            batch = [r for r in batch if not r.fut.done() and not r.slot.released]
            if batch:
                try:
                    await self._process(loop, batch)
                except asyncio.CancelledError:
                    raise
                except Exception:  # never let the tick task die
                    log.exception("VAD batch failed")
                    self._fail(batch)
            deadline += self._tick_s
            now = loop.time()
            if deadline <= now:
                deadline += self._tick_s * (int((now - deadline) / self._tick_s) + 1)

    def _fail(self, batch: list[_Req]) -> None:
        if self._metrics is not None:
            self._metrics.inc("voiceapp_vad_errors_total")
        for r in batch:
            if not r.fut.done():
                r.fut.set_result(0.0)

    async def _process(self, loop: asyncio.AbstractEventLoop, batch: list[_Req]) -> None:
        rows = np.fromiter((r.slot.row for r in batch), dtype=np.intp, count=len(batch))
        chunks = np.stack([r.chunk for r in batch])
        inp = np.concatenate([self._ctx[rows], chunks], axis=1)
        state = np.ascontiguousarray(self._state[:, rows])
        if self._metrics is not None:
            self._metrics.inc("voiceapp_vad_batches_total")
            self._metrics.inc("voiceapp_vad_chunks_total", n=len(batch))
        try:
            out, new_state = await loop.run_in_executor(
                self._pool, lambda: self._sess.run(None, {"input": inp, "state": state, "sr": self._sr}))
        except Exception:
            log.exception("VAD ONNX run failed")
            self._fail(batch)
            return
        probs = np.asarray(out).reshape(-1)
        # write back only for slots that were neither reset nor released while the run was in flight
        keep = np.fromiter((r.gen == r.slot.generation and not r.slot.released for r in batch),
                           dtype=bool, count=len(batch))
        if keep.any():
            self._state[:, rows[keep]] = new_state[:, keep]
            self._ctx[rows[keep]] = chunks[keep][:, -CONTEXT:]
        for r, p in zip(batch, probs):
            if not r.fut.done():
                r.fut.set_result(float(p))

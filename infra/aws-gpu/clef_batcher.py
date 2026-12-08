"""Batching and HTTP layer for clef_server.py. No torch import: it runs on CPU with a fake model in tests.

Two modes (env CLEF_MODE, read by clef_server.py):
  lock  : today's behaviour. One request at a time behind a threading.Lock, batch of one.
  batch : requests are encoded in a thread pool, queued, collected by an asyncio task for up to
          CLEF_BATCH_WAIT_MS or CLEF_BATCH_MAX requests, and scored in ONE padded forward pass on a
          single dedicated GPU thread. The event loop only awaits futures, so it never blocks on a batch.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

log = logging.getLogger("clef")


class QueueFull(Exception):
    """The batcher queue is at CLEF_QUEUE_MAX; the HTTP layer answers 503."""


@dataclass
class Outcome:
    result: Any
    batch_size: int
    run_ms: int      # wall time of the whole batch run (every row of a batch shares it)
    queue_ms: int    # time this request waited before its batch started


@dataclass
class _Pending:
    item: Any
    future: asyncio.Future
    t_enq: float


@dataclass
class Stats:
    batches: int = 0
    items: int = 0
    errors: int = 0
    isolated_retries: int = 0
    sizes: dict[int, int] = field(default_factory=dict)
    run_ms_total: float = 0.0

    def snapshot(self, queue_depth: int) -> dict:
        return {
            "batches": self.batches, "items": self.items, "errors": self.errors,
            "isolated_retries": self.isolated_retries, "queue_depth": queue_depth,
            "mean_batch": round(self.items / self.batches, 3) if self.batches else 0.0,
            "mean_run_ms": round(self.run_ms_total / self.batches, 2) if self.batches else 0.0,
            "size_histogram": {str(k): v for k, v in sorted(self.sizes.items())},
        }


class MicroBatcher:
    """Collect up to `max_batch` items or until `wait_ms` after the FIRST queued item, then run them together.

    `run_batch(items) -> list` is a plain (blocking) function run on a dedicated single thread; it returns one
    entry per item: a result, or an Exception instance for that item only (error isolation). If it raises for the
    whole batch, every item is retried alone so one poisoned request cannot fail its neighbours.
    While a batch runs the queue keeps filling; the next window's deadline is counted from its first item's
    arrival, so a backlog is dispatched at once with up to `max_batch` rows.
    """

    def __init__(self, run_batch: Callable[[Sequence[Any]], Sequence[Any]], *, max_batch: int = 8,
                 wait_ms: float = 15.0, queue_max: int = 256,
                 executor: concurrent.futures.Executor | None = None):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self._run_batch = run_batch
        self.max_batch = max_batch
        self.wait_s = max(0.0, wait_ms) / 1000.0
        self.queue_max = queue_max
        self._own_exec = executor is None
        self._exec = executor or concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="clef-gpu")
        self._q: asyncio.Queue[_Pending] | None = None
        self._task: asyncio.Task | None = None
        self.stats = Stats()

    async def start(self) -> None:
        self._q = asyncio.Queue()
        self._task = asyncio.get_running_loop().create_task(self._collector(), name="clef-collector")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._q is not None:  # fail whatever is still queued instead of hanging its caller
            while not self._q.empty():
                p = self._q.get_nowait()
                if not p.future.done():
                    p.future.set_exception(RuntimeError("batcher stopped"))
        if self._own_exec:
            self._exec.shutdown(wait=False, cancel_futures=True)

    @property
    def queue_depth(self) -> int:
        return self._q.qsize() if self._q else 0

    async def submit(self, item: Any) -> Outcome:
        if self._q is None:
            raise RuntimeError("batcher not started")
        if self._q.qsize() >= self.queue_max:
            raise QueueFull(f"queue is full ({self.queue_max})")
        fut = asyncio.get_running_loop().create_future()
        self._q.put_nowait(_Pending(item, fut, time.monotonic()))
        return await fut

    async def _collector(self) -> None:
        assert self._q is not None
        while True:
            first = await self._q.get()
            batch = [first]
            deadline = first.t_enq + self.wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                try:
                    if remaining > 0:
                        batch.append(await asyncio.wait_for(self._q.get(), remaining))
                    else:
                        batch.append(self._q.get_nowait())
                except (asyncio.TimeoutError, asyncio.QueueEmpty):
                    break
            live = [p for p in batch if not p.future.done()]  # a caller that went away is not scored
            if live:
                try:
                    await self._dispatch(live)
                except asyncio.CancelledError:
                    for p in live:
                        if not p.future.done():
                            p.future.set_exception(RuntimeError("batcher stopped"))
                    raise

    def _timed(self, items: list[Any]) -> tuple[list[Any], int]:
        t0 = time.perf_counter()
        outs = list(self._run_batch(items))
        return outs, int((time.perf_counter() - t0) * 1000)

    async def _dispatch(self, live: list[_Pending]) -> None:
        loop = asyncio.get_running_loop()
        items = [p.item for p in live]
        t_start = time.monotonic()
        try:
            outs, run_ms = await loop.run_in_executor(self._exec, self._timed, items)
            if len(outs) != len(items):
                raise RuntimeError(f"run_batch returned {len(outs)} results for {len(items)} items")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("batch of %d failed (%s: %s); retrying each alone", len(items), type(e).__name__, e)
            outs, run_ms = [], 0
            for it in items:
                self.stats.isolated_retries += 1
                try:
                    o, ms = await loop.run_in_executor(self._exec, self._timed, [it])
                    outs.append(o[0] if len(o) == 1 else RuntimeError("bad single result"))
                    run_ms += ms
                except asyncio.CancelledError:
                    raise
                except Exception as e2:  # noqa: BLE001 - this one request is the poisoned one
                    outs.append(e2)
        self.stats.batches += 1
        self.stats.items += len(items)
        self.stats.sizes[len(items)] = self.stats.sizes.get(len(items), 0) + 1
        self.stats.run_ms_total += run_ms
        for p, o in zip(live, outs):
            if p.future.done():
                continue
            if isinstance(o, BaseException):
                self.stats.errors += 1
                p.future.set_exception(o)
            else:
                p.future.set_result(Outcome(o, len(items), run_ms, int((t_start - p.t_enq) * 1000)))


# ---------------------------------------------------------------- batched readout

def plan_chunks(lengths: Sequence[int], max_batch: int, token_budget: int = 0) -> list[list[int]]:
    """Indices grouped by ascending length into chunks of at most `max_batch` rows whose padded size
    (rows x longest row) stays within `token_budget` (0 = no budget). A single row is always allowed."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    chunks: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        padded = (len(cur) + 1) * lengths[i]  # ascending, so the new row is the longest
        if cur and (len(cur) >= max_batch or (token_budget and padded > token_budget)):
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class EncodedItem:
    """What the HTTP layer hands the batcher: the request body plus its tokenised record."""
    request: dict
    encoded: Any  # joint_schema_model.EncodedRecord


def score_rows(jsm: Any, model: Any, pad_token_id: int, device: Any, items: Sequence[EncodedItem], *,
               max_batch: int, token_budget: int = 0) -> list[Any]:
    """One padded forward pass per chunk, then each row's per-option readout. Returns, aligned with `items`,
    a System One result dict (same as `jsm.systemone`) or the Exception for that row only.

    Mirrors `jsm.systemone` exactly except for the forward: `ClefModel.forward` scores each record alone,
    here the records are right-padded by `jsm.collate_records` and go through `_forward_unpadded` together.
    The head already reads every row up to its own `attention_mask` length, so each row sees only its tokens.
    """
    out: list[Any] = [None] * len(items)

    def one(i: int, rec_logits: Sequence[Any]) -> Any:
        enc, req = items[i].encoded, items[i].request
        questions = req["questions"]
        answers = {
            q.question_id: jsm.systemone_answer(questions[q.question_id],
                                                dict(zip(q.option_ids, lg.float().softmax(-1).tolist())))
            for q, lg in zip(enc.questions, rec_logits)
        }
        return {"model": req["model"], "answers": answers,
                "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}

    def run(chunk: list[int]) -> None:
        try:
            batch = jsm.collate_records([items[i].encoded for i in chunk], pad_token_id, device)
            logits = model._forward_unpadded(batch)
            if len(logits) != len(chunk):
                raise RuntimeError(f"model returned {len(logits)} rows for {len(chunk)} records")
            results = [one(i, lg) for i, lg in zip(chunk, logits)]
        except Exception as e:  # noqa: BLE001
            if len(chunk) == 1:
                out[chunk[0]] = e
                return
            log.warning("chunk of %d failed (%s: %s); scoring each row alone", len(chunk), type(e).__name__, e)
            for i in chunk:
                run([i])
            return
        for i, r in zip(chunk, results):
            out[i] = r

    for chunk in plan_chunks([len(it.encoded.input_ids) for it in items], max_batch, token_budget):
        run(chunk)
    return out


# ---------------------------------------------------------------- HTTP layer

def finalize_result(result: dict, gpu_ms: int) -> dict:
    """The helper reports score as an expected level index (0..n-1); System One uses 0..1."""
    for answer in result.get("answers", {}).values():
        if answer.get("type") == "score" and len(answer.get("legend", {})) > 1:
            answer["score"] = round(answer["score"] / (len(answer["legend"]) - 1), 4)
    result["gpu_ms"] = [gpu_ms]
    return result


def build_app(*, mode: str, model_name: str, gpu_name: Callable[[], str],
              timed_single: Callable[[dict], tuple[dict, int]] | None = None,
              prepare: Callable[[dict], Any] | None = None,
              run_batch: Callable[[Sequence[Any]], Sequence[Any]] | None = None,
              max_batch: int = 8, wait_ms: float = 15.0, queue_max: int = 256,
              prepare_workers: int = 4) -> FastAPI:
    """`lock`: `timed_single(body) -> (result, gpu_ms)` runs under a threading.Lock (today's server).
    `batch`: `prepare(body) -> item` (CPU, thread pool; ValueError = bad request, answered 400),
    `run_batch(items) -> [result | Exception]` on the single GPU thread."""
    if mode not in ("lock", "batch"):
        raise ValueError(f"CLEF_MODE must be lock or batch, got {mode!r}")
    batcher: MicroBatcher | None = None
    prep_pool: concurrent.futures.Executor | None = None

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if mode == "batch":
            assert prepare and run_batch
            await batcher.start()
        yield
        if mode == "batch":
            await batcher.stop()
            prep_pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)
    if mode == "batch":
        batcher = MicroBatcher(run_batch, max_batch=max_batch, wait_ms=wait_ms, queue_max=queue_max)
        prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=prepare_workers, thread_name_prefix="clef-prep")
    lock = threading.Lock()

    @app.get("/healthz")
    def healthz():
        info = {"ok": True, "model": model_name, "gpu": gpu_name(), "mode": mode}
        if mode == "batch":
            info |= {"batch_max": max_batch, "batch_wait_ms": wait_ms}
        return info

    @app.get("/stats")
    def stats():
        return batcher.stats.snapshot(batcher.queue_depth) | {"mode": mode} if batcher else {"mode": mode}

    if mode == "lock":
        assert timed_single
        @app.post("/v1/systemone")
        def system_one(body: dict):  # sync def: FastAPI runs it in its thread pool, the lock serialises it
            with lock:
                result, gpu_ms = timed_single({**body, "model": model_name})
            return finalize_result(result, gpu_ms)
    else:
        @app.post("/v1/systemone")
        async def system_one(body: dict):
            loop = asyncio.get_running_loop()
            try:
                item = await loop.run_in_executor(prep_pool, prepare, {**body, "model": model_name})
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            try:
                out = await batcher.submit(item)
            except QueueFull as e:
                return JSONResponse({"detail": str(e)}, status_code=503, headers={"Retry-After": "1"})
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            except Exception as e:  # noqa: BLE001 - this request's scoring failed; its neighbours are unaffected
                log.exception("scoring failed")
                raise HTTPException(500, f"{type(e).__name__}: {e}") from e
            result = finalize_result(out.result, out.run_ms)
            result["batch"] = {"size": out.batch_size, "queue_ms": out.queue_ms}
            return result

    return app

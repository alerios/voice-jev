"""Batching collector, per-row readout and HTTP layer, all with a fake model (CPU, no torch)."""
import asyncio
import math
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from clef_batcher import (EncodedItem, MicroBatcher, QueueFull, build_app, finalize_result, plan_chunks, score_rows)


# ------------------------------------------------------------------ collector

class Recorder:
    """run_batch that records batch sizes; `delay` blocks the (GPU) thread, `fail` makes chosen items raise."""

    def __init__(self, delay=0.0, fail=(), fail_whole=()):
        self.batches, self.delay, self.fail, self.fail_whole = [], delay, set(fail), set(fail_whole)
        self.threads = set()

    def __call__(self, items):
        self.threads.add(threading.current_thread().name)
        self.batches.append(list(items))
        time.sleep(self.delay)
        if self.fail_whole & set(items) and len(items) > 1:
            raise RuntimeError("whole batch failed")
        return [ValueError(f"bad {i}") if i in self.fail else ("ok", i) for i in items]


async def started(run, **kw):
    b = MicroBatcher(run, **kw)
    await b.start()
    return b


async def test_single_request_waits_for_window_then_runs_alone():
    run = Recorder()
    b = await started(run, max_batch=8, wait_ms=40)
    t0 = time.monotonic()
    out = await b.submit(1)
    assert 0.03 <= time.monotonic() - t0 < 0.5
    assert out.result == ("ok", 1) and out.batch_size == 1 and run.batches == [[1]]
    await b.stop()


async def test_collects_concurrent_requests_into_one_batch():
    run = Recorder()
    b = await started(run, max_batch=8, wait_ms=60)
    outs = await asyncio.gather(*(b.submit(i) for i in range(5)))
    assert [o.result for o in outs] == [("ok", i) for i in range(5)]
    assert run.batches == [[0, 1, 2, 3, 4]] and all(o.batch_size == 5 for o in outs)
    await b.stop()


async def test_max_size_closes_batch_before_the_window():
    run = Recorder()
    b = await started(run, max_batch=3, wait_ms=5000)
    t0 = time.monotonic()
    outs = await asyncio.gather(*(b.submit(i) for i in range(6)))
    assert time.monotonic() - t0 < 1.0  # never waited the 5 s window
    assert [len(x) for x in run.batches] == [3, 3] and len(outs) == 6
    await b.stop()


async def test_window_counts_from_first_arrival_not_last():
    run = Recorder()
    b = await started(run, max_batch=8, wait_ms=80)
    first = asyncio.create_task(b.submit("a"))
    await asyncio.sleep(0.05)
    late = asyncio.create_task(b.submit("b"))     # arrives inside the window: joins
    await asyncio.sleep(0.1)
    after = asyncio.create_task(b.submit("c"))    # arrives after the window closed: next batch
    await asyncio.gather(first, late, after)
    assert run.batches == [["a", "b"], ["c"]]
    await b.stop()


async def test_backlog_during_a_run_is_dispatched_without_waiting_again():
    run = Recorder(delay=0.15)
    b = await started(run, max_batch=4, wait_ms=20)
    t = asyncio.create_task(b.submit(0))
    await asyncio.sleep(0.05)  # batch [0] is running on the GPU thread
    rest = [asyncio.create_task(b.submit(i)) for i in range(1, 4)]
    t0 = time.monotonic()
    await asyncio.gather(t, *rest)
    # second batch holds the three backlog items and starts the moment the first one ends
    assert run.batches == [[0], [1, 2, 3]]
    assert time.monotonic() - t0 < 0.15 + 0.15 + 0.1
    await b.stop()


async def test_error_isolation_per_row():
    run = Recorder(fail={2})
    b = await started(run, max_batch=8, wait_ms=40)
    res = await asyncio.gather(*(b.submit(i) for i in range(4)), return_exceptions=True)
    assert isinstance(res[2], ValueError) and str(res[2]) == "bad 2"
    assert [r.result for i, r in enumerate(res) if i != 2] == [("ok", 0), ("ok", 1), ("ok", 3)]
    assert run.batches == [[0, 1, 2, 3]] and b.stats.errors == 1
    await b.stop()


async def test_whole_batch_failure_retries_each_alone():
    run = Recorder(fail_whole={1})
    b = await started(run, max_batch=8, wait_ms=40)
    res = await asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True)
    assert [r.result for r in res] == [("ok", 0), ("ok", 1), ("ok", 2)]
    assert [len(x) for x in run.batches] == [3, 1, 1, 1] and b.stats.isolated_retries == 3
    await b.stop()


async def test_whole_batch_failure_poisoned_single_only_fails_itself():
    class R(Recorder):
        def __call__(self, items):
            self.batches.append(list(items))
            if 1 in items:
                raise RuntimeError("boom")
            return [("ok", i) for i in items]
    b = await started(R(), max_batch=8, wait_ms=40)
    res = await asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True)
    assert isinstance(res[1], RuntimeError) and res[0].result == ("ok", 0) and res[2].result == ("ok", 2)
    await b.stop()


async def test_wrong_result_count_is_an_error_not_a_hang():
    b = await started(lambda items: [("ok", items[0])], max_batch=8, wait_ms=40)
    res = await asyncio.wait_for(asyncio.gather(*(b.submit(i) for i in range(3)), return_exceptions=True), 3)
    assert all(not isinstance(r, BaseException) or isinstance(r, Exception) for r in res)
    await b.stop()


async def test_event_loop_is_never_blocked_by_a_slow_batch():
    run = Recorder(delay=0.4)
    b = await started(run, max_batch=4, wait_ms=10)
    job = asyncio.create_task(b.submit(1))
    ticks, gaps, last = 0, [], time.monotonic()
    while not job.done():
        await asyncio.sleep(0.01)
        now = time.monotonic()
        gaps.append(now - last)
        last, ticks = now, ticks + 1
    assert ticks > 15 and max(gaps) < 0.15  # a blocked loop would show one ~0.4 s gap
    assert run.threads == {"clef-gpu_0"}     # all runs on the one dedicated GPU thread
    await b.stop()


async def test_queue_full_rejects_immediately():
    run = Recorder(delay=0.3)
    b = await started(run, max_batch=1, wait_ms=0, queue_max=2)
    tasks = [asyncio.create_task(b.submit(0))]
    await asyncio.sleep(0.05)  # 0 is running on the GPU thread
    tasks += [asyncio.create_task(b.submit(i)) for i in (1, 2)]
    await asyncio.sleep(0.05)  # 1 and 2 queued
    with pytest.raises(QueueFull):
        await b.submit(99)
    await asyncio.gather(*tasks)
    await b.stop()


async def test_cancelled_caller_is_not_scored():
    run = Recorder()
    b = await started(run, max_batch=8, wait_ms=60)
    gone = asyncio.create_task(b.submit("gone"))
    keep = asyncio.create_task(b.submit("keep"))
    await asyncio.sleep(0.01)
    gone.cancel()
    out = await keep
    assert out.result == ("ok", "keep") and run.batches == [["keep"]]
    await b.stop()


async def test_wait_zero_takes_only_what_is_queued():
    run = Recorder()
    b = await started(run, max_batch=8, wait_ms=0)
    outs = await asyncio.gather(b.submit(1), b.submit(2))
    assert {o.batch_size for o in outs} <= {1, 2} and sum(len(x) for x in run.batches) == 2
    await b.stop()


async def test_stats_histogram():
    b = await started(Recorder(), max_batch=2, wait_ms=30)
    await asyncio.gather(*(b.submit(i) for i in range(5)))
    snap = b.stats.snapshot(b.queue_depth)
    assert snap["items"] == 5 and snap["batches"] == 3 and snap["size_histogram"] == {"1": 1, "2": 2}
    await b.stop()


# ------------------------------------------------------------------ chunk planning

def test_plan_chunks_sorts_by_length_and_caps_rows():
    assert plan_chunks([300, 100, 200, 400, 150], max_batch=2) == [[1, 4], [2, 0], [3]]


def test_plan_chunks_token_budget_keeps_single_row_always():
    assert plan_chunks([100, 100, 100], max_batch=8, token_budget=250) == [[0, 1], [2]]
    assert plan_chunks([5000], max_batch=8, token_budget=10) == [[0]]


def test_plan_chunks_empty():
    assert plan_chunks([], 4) == []


# ------------------------------------------------------------------ batched readout with a fake model

class T:
    """The few tensor methods the readout uses."""
    def __init__(self, v): self.v = list(v)
    def float(self): return self
    def softmax(self, _dim):
        m = max(self.v)
        e = [math.exp(x - m) for x in self.v]
        return T([x / sum(e) for x in e])
    def tolist(self): return self.v


def fake_jsm():
    def systemone_answer(q, probs):
        if q["type"] == "noul":
            return {"type": "noul", "noul": round(probs["true"], 4)}
        opts = list(q["criteria"])
        c = max(opts, key=probs.__getitem__)
        return {"type": "choice", "choice": c, "confidence": round(probs[c], 4),
                "probabilities": {o: round(probs[o], 4) for o in opts}}
    return SimpleNamespace(
        collate_records=lambda recs, pad, dev: {"records": recs, "pad": pad},
        systemone_answer=systemone_answer)


def enc(n_tokens, qids, opts):
    qs = tuple(SimpleNamespace(question_id=q, option_ids=tuple(opts)) for q in qids)
    return SimpleNamespace(input_ids=(0,) * n_tokens, questions=qs)


def item(n_tokens, bias):
    req = {"model": "clef-omni", "questions": {"who": {"type": "choice", "criteria": {"a": "", "b": ""}}}}
    e = enc(n_tokens, ["who"], ["a", "b"])
    e.bias = bias
    return EncodedItem(req, e)


class FakeModel:
    def __init__(self, fail_when=lambda recs: False):
        self.calls, self.fail_when = [], fail_when

    def _forward_unpadded(self, batch):
        recs = batch["records"]
        self.calls.append([len(r.input_ids) for r in recs])
        if self.fail_when(recs):
            raise RuntimeError("CUDA out of memory")
        return [[T([r.bias, 0.0])] for r in recs]


def test_score_rows_one_forward_per_chunk_and_rows_stay_aligned():
    model = FakeModel()
    items = [item(30, 5.0), item(10, -5.0), item(20, 0.0)]
    out = score_rows(fake_jsm(), model, 0, "cpu", items, max_batch=8)
    assert model.calls == [[10, 20, 30]]
    assert [o["answers"]["who"]["choice"] for o in out] == ["a", "b", "a"]
    assert out[0]["usage"] == {"input_tokens": 30, "output_tokens": 0} and out[0]["model"] == "clef-omni"
    assert out[2]["answers"]["who"]["probabilities"] == {"a": 0.5, "b": 0.5}


def test_score_rows_splits_over_max_batch():
    model = FakeModel()
    out = score_rows(fake_jsm(), model, 0, "cpu", [item(10 + i, 1.0) for i in range(5)], max_batch=2)
    assert [len(c) for c in model.calls] == [2, 2, 1] and all(isinstance(o, dict) for o in out)


def test_score_rows_chunk_failure_falls_back_to_rows_and_isolates_the_bad_one():
    bad = item(11, 1.0)
    model = FakeModel(fail_when=lambda recs: len(recs) > 1 or recs[0] is bad.encoded)
    out = score_rows(fake_jsm(), model, 0, "cpu", [item(10, 1.0), bad, item(12, 1.0)], max_batch=8)
    assert isinstance(out[1], RuntimeError) and isinstance(out[0], dict) and isinstance(out[2], dict)


# ------------------------------------------------------------------ HTTP layer

def result_for(request):
    return {"model": request["model"], "answers": {
        "f": {"type": "score", "score": 1.5, "confidence": 0.5, "legend": {"0": "a", "1": "b", "2": "c"},
              "probabilities": {"0": 0.25, "1": 0.25, "2": 0.5}},
        "n": {"type": "noul", "noul": 0.1}}, "usage": {"input_tokens": 7, "output_tokens": 0}}


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def lifespan(app):
    cm = app.router.lifespan_context(app)
    await cm.__aenter__()
    return cm


def test_finalize_rescales_scores_and_adds_gpu_ms():
    r = finalize_result(result_for({"model": "m"}), 12)
    assert r["answers"]["f"]["score"] == 0.75 and r["gpu_ms"] == [12] and r["answers"]["n"]["noul"] == 0.1


async def test_lock_mode_same_shape_and_serialises():
    active, peak, lock_guard = 0, 0, threading.Lock()

    def single(req):
        nonlocal active, peak
        with lock_guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock_guard:
            active -= 1
        return result_for(req), 5

    app = build_app(mode="lock", model_name="clef-omni", gpu_name=lambda: "fake", timed_single=single)
    cm = await lifespan(app)
    async with client(app) as c:
        rs = await asyncio.gather(*(c.post("/v1/systemone", json={"state": "s", "questions": {}}) for _ in range(4)))
        h = (await c.get("/healthz")).json()
    await cm.__aexit__(None, None, None)
    assert peak == 1 and all(r.status_code == 200 for r in rs)
    assert rs[0].json() == {**result_for({"model": "clef-omni"}), "gpu_ms": [5]} | {
        "answers": finalize_result(result_for({"model": "clef-omni"}), 5)["answers"]}
    assert h == {"ok": True, "model": "clef-omni", "gpu": "fake", "mode": "lock"}


async def test_batch_mode_end_to_end_with_per_request_errors():
    def prepare(body):
        if body["state"] == "bad":
            raise ValueError("criteria must not be empty")
        return body

    def run_batch(items):
        time.sleep(0.02)
        return [RuntimeError("scoring failed") if it["state"] == "boom" else result_for(it) for it in items]

    app = build_app(mode="batch", model_name="clef-omni", gpu_name=lambda: "fake", prepare=prepare,
                    run_batch=run_batch, max_batch=8, wait_ms=60)
    cm = await lifespan(app)
    async with client(app) as c:
        post = lambda s: c.post("/v1/systemone", json={"state": s, "questions": {"x": {}}})  # noqa: E731
        ok1, ok2, bad, boom = await asyncio.gather(post("a"), post("b"), post("bad"), post("boom"))
        stats = (await c.get("/stats")).json()
        health = (await c.get("/healthz")).json()
    await cm.__aexit__(None, None, None)
    assert ok1.status_code == ok2.status_code == 200
    body = ok1.json()
    assert body["answers"]["f"]["score"] == 0.75 and body["gpu_ms"] == [body["gpu_ms"][0]] and body["model"] == "clef-omni"
    assert body["batch"]["size"] == 3  # a, b and boom shared one forward; bad never reached it
    assert bad.status_code == 400 and "criteria" in bad.json()["detail"]
    assert boom.status_code == 500 and "scoring failed" in boom.json()["detail"]
    assert stats["mode"] == "batch" and stats["items"] == 3 and health["batch_max"] == 8


async def test_batch_mode_queue_full_is_503_with_retry_after():
    gate = threading.Event()

    def run_batch(items):
        gate.wait(2)
        return [result_for(i) for i in items]

    app = build_app(mode="batch", model_name="m", gpu_name=lambda: "f", prepare=lambda b: b, run_batch=run_batch,
                    max_batch=1, wait_ms=0, queue_max=1)
    cm = await lifespan(app)
    async with client(app) as c:
        t1 = asyncio.create_task(c.post("/v1/systemone", json={"state": "1", "questions": {}}))
        await asyncio.sleep(0.1)
        t2 = asyncio.create_task(c.post("/v1/systemone", json={"state": "2", "questions": {}}))
        await asyncio.sleep(0.1)
        r3 = await c.post("/v1/systemone", json={"state": "3", "questions": {}})
        gate.set()
        await asyncio.gather(t1, t2)
    await cm.__aexit__(None, None, None)
    assert r3.status_code == 503 and r3.headers["retry-after"] == "1"


async def test_http_loop_stays_responsive_during_a_slow_batch():
    def run_batch(items):
        time.sleep(0.5)
        return [result_for(i) for i in items]

    app = build_app(mode="batch", model_name="m", gpu_name=lambda: "f", prepare=lambda b: b, run_batch=run_batch,
                    max_batch=4, wait_ms=10)
    cm = await lifespan(app)
    async with client(app) as c:
        slow = asyncio.create_task(c.post("/v1/systemone", json={"state": "s", "questions": {}}))
        await asyncio.sleep(0.15)  # the forward is running now
        t0 = time.monotonic()
        h = await c.get("/healthz")
        assert h.status_code == 200 and time.monotonic() - t0 < 0.2
        await slow
    await cm.__aexit__(None, None, None)


def test_bad_mode_is_refused():
    with pytest.raises(ValueError):
        build_app(mode="turbo", model_name="m", gpu_name=lambda: "f")

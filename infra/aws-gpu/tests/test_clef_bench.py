"""Bench: real workload bodies, summary maths, open/closed loops, find-max ladder; all against a fake server."""
import asyncio
import json
from pathlib import Path

import pytest

import clef_bench as cb
from fakeserver import Fake, client_for

REPO = cb.REPO


# ------------------------------------------------------------------ workload (real clips, real engine code)

def test_default_workload_is_confirm_on_confirm_clips_and_amd_on_amd_clips():
    cases = cb.build_workload(REPO)
    assert {c.name for c in cases if c.qset == "confirm"} == {f"confirm:confirm/{n}.wav" for n in ("angry-wants-human", "different-day", "yes-book-it")}
    assert len([c for c in cases if c.qset == "amd"]) == 4 and len(cases) == 7


def test_cross_workload_is_every_clip_times_every_set():
    assert len(cb.build_workload(REPO, cross=True)) == 7 * 4


def test_confirm_body_is_what_voice_app_sends():
    c = next(c for c in cb.build_workload(REPO) if c.qset == "confirm")
    b = c.body
    assert b["model"] == "clef-omni" and b["audio"][0].startswith("data:audio/wav;base64,")
    assert b["state"] == "Agent asked: 'So Friday at 2pm. Shall I book it?'"
    q = b["questions"]
    assert list(q) == ["confirm", "wants_human", "frustration"]
    assert q["confirm"]["criteria"] == {"yes": "Agrees to book the offered slot", "no": "Declines the offered slot",
                                        "change": "Wants a different time or day", "other": cb.OTHER}
    assert q["wants_human"]["type"] == "noul" and q["frustration"]["criteria"] == ["calm", "mild", "high", "angry"]


def test_amd_body_has_no_extras_and_the_outbound_state():
    b = next(c for c in cb.build_workload(REPO) if c.qset == "amd").body
    assert list(b["questions"]) == ["who"] and set(b["questions"]["who"]["criteria"]) == {"person", "machine", "screener", "other"}
    assert b["state"].startswith("Outbound call: we placed this call")


def test_audio_is_16k_mono_wav():
    import base64, io, wave
    b = next(c for c in cb.build_workload(REPO) if c.clip == "amd/voicemail.wav" and c.qset == "amd").body
    w = wave.open(io.BytesIO(base64.b64decode(b["audio"][0].split(",", 1)[1])))
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    assert abs(w.getnframes() / 16000 - 9.0) < 0.01


def test_other_text_matches_voice_app_runner():
    src = (REPO / "voice-app/src/voice_app/runtime/runner.py").read_text()
    assert f'OTHER = "{cb.OTHER}"' in src
    src = (REPO / "voice-app/src/voice_app/runtime/runner.py").read_text()
    assert '"Is the caller asking to speak to a human agent?"' in src and '["calm", "mild", "high", "angry"]' in src


# ------------------------------------------------------------------ maths

def S(lat, ok=True, status=200, gpu=None, batch=None):
    return cb.Sample(0.0, lat, ok, status, gpu, batch)


def test_percentiles_nearest_rank():
    v = sorted(float(i) for i in range(1, 101))
    assert (cb.pct(v, 50), cb.pct(v, 95), cb.pct(v, 99), cb.pct(v, 100)) == (50, 95, 99, 100)
    assert cb.pct([7.0], 95) == 7.0


def test_summary_counts_errors_and_decisions_per_second():
    s = cb.summarize([S(10), S(20), S(30, False, 503), S(40, gpu=5, batch=4)], seconds=2.0, concurrency=4, p95_limit_ms=300)
    assert (s.ok, s.errors, s.error_kinds) == (3, 1, {"503": 1}) and s.decisions_per_s == 1.5
    assert s.mean_gpu_ms == 5 and s.mean_batch == 4 and s.passed is False  # 1/4 errors > 1%


def test_pass_requires_p95_errors_and_achieved_rate():
    fast = [S(100) for _ in range(100)]
    assert cb.summarize(fast, 10.0, offered=10.0, p95_limit_ms=300).passed is True
    assert cb.summarize([S(400) for _ in range(100)], 10.0, offered=10.0, p95_limit_ms=300).passed is False
    assert cb.summarize(fast, 10.0, offered=20.0, p95_limit_ms=300).passed is False  # only reached 10 of 20/s


# ------------------------------------------------------------------ loops against the fake server

CASES = [cb.Case("x.wav", "confirm", {"model": "clef-omni", "state": "s", "audio": ["data:audio/wav;base64,AAAA" + "A" * 80],
                                      "questions": {"q": {"type": "choice", "instructions": "i", "criteria": {"a": "a", "b": "b"}}}})]


async def test_closed_loop_runs_concurrency_requests_and_splits_urls():
    a, b = Fake(service_s=0.0), Fake(service_s=0.0)
    async with client_for(a=a, b=b) as c:
        samples, secs = await cb.run_closed(cb.make_post(c, 5), ["http://a", "http://b"], CASES, concurrency=4, duration=0.4, warmup=0.1)
    assert len(samples) > 20 and all(s.ok for s in samples) and secs == 0.4
    assert abs(a.calls - b.calls) <= 4  # round-robin per request


async def test_open_loop_rate_and_latency_from_schedule():
    f = Fake(service_s=0.0)
    async with client_for(a=f) as c:
        samples, _ = await cb.run_open(cb.make_post(c, 5), ["http://a"], CASES, rate=100, duration=1.0, warmup=0.2, poisson=False)
    assert 80 <= len(samples) <= 105 and all(s.ok for s in samples)


async def test_open_loop_over_capacity_shows_queueing_delay_and_fails_p95():
    f = Fake(service_s=0.05)  # 20/s capacity, locked
    async with client_for(a=f) as c:
        post = cb.make_post(c, 20)
        ok, _ = await cb.run_open(post, ["http://a"], CASES, rate=8, duration=1.5, warmup=0.3, poisson=False)
        over, _ = await cb.run_open(post, ["http://a"], CASES, rate=60, duration=1.5, warmup=0.3, poisson=False)
    assert cb.summarize(ok, 1.5, offered=8, p95_limit_ms=300).passed is True
    assert cb.summarize(over, 1.5, offered=60, p95_limit_ms=300).passed is False


async def test_errors_are_counted_not_raised():
    f = Fake(fail_after=3)
    async with client_for(a=f) as c:
        samples, _ = await cb.run_closed(cb.make_post(c, 5), ["http://a"], CASES, concurrency=2, duration=0.3, warmup=0.0)
    s = cb.summarize(samples, 0.3, concurrency=2)
    assert s.errors > 0 and "500" in s.error_kinds


async def test_max_inflight_drops_are_errors():
    f = Fake(service_s=0.2)
    async with client_for(a=f) as c:
        samples, _ = await cb.run_open(cb.make_post(c, 20), ["http://a"], CASES, rate=100, duration=0.5, warmup=0.0, max_inflight=3, poisson=False)
    assert any(s.status == "dropped_max_inflight" for s in samples)


# ------------------------------------------------------------------ find-max ladder (synthetic steps)

def synthetic(capacity):
    seen = []

    async def step(rate):
        seen.append(rate)
        passed = rate <= capacity
        return cb.Summary(rate, None, 1, 1, 1, 0, {}, rate, 1, 1 if passed else 999, 1, 1, None, None, passed)
    return step, seen


@pytest.mark.parametrize("cap", [5, 30, 77, 140])
async def test_find_max_converges_near_capacity(cap):
    step, seen = synthetic(cap)
    best, steps = await cb.find_max_rate(step, start=4, factor=1.5, bisect=4)
    assert best <= cap and best >= cap * 0.8, (best, seen)
    assert len(steps) == len(seen) < 20


async def test_find_max_when_even_start_fails():
    step, _ = synthetic(0.1)
    best, steps = await cb.find_max_rate(step, start=4)
    assert best == 0.0 and len(steps) >= 1


async def test_find_max_stops_at_max_rate():
    step, seen = synthetic(10**6)
    best, _ = await cb.find_max_rate(step, start=4, factor=2, max_rate=50)
    assert best == 32 and max(seen) <= 50


def test_cli_find_max_end_to_end_with_fake_server(tmp_path, monkeypatch):
    f = Fake(service_s=0.02)  # 50/s
    monkeypatch.setattr(cb, "_client", lambda args: client_for(a=f))
    monkeypatch.setattr(cb, "build_workload", lambda repo, sets, cross=False: CASES)
    out = tmp_path / "r.json"
    rc = cb.main(["find-max", "--urls", "http://a", "--duration", "1.2", "--warmup", "0.2", "--start", "10",
                  "--factor", "2", "--bisect", "1", "--out", str(out)])
    r = json.loads(out.read_text())
    assert rc == 0 and 10 <= r["max_rate"] <= 60 and r["steps"][0]["rate"] == 10


def test_cli_run_closed(tmp_path, monkeypatch, capsys):
    f = Fake()
    monkeypatch.setattr(cb, "_client", lambda args: client_for(a=f))
    monkeypatch.setattr(cb, "build_workload", lambda repo, sets, cross=False: CASES)
    rc = cb.main(["run", "--urls", "http://a", "--mode", "closed", "--concurrency", "3", "--duration", "0.4", "--warmup", "0.1"])
    assert rc == 0 and "dec/s" in capsys.readouterr().out


async def test_requests_pending_after_grace_are_errors_not_dropped():
    f = Fake(service_s=1.0)
    async with client_for(a=f) as c:
        samples, _ = await cb.run_open(cb.make_post(c, 20), ["http://a"], CASES, rate=20, duration=0.3, warmup=0.0,
                                       poisson=False, grace=0.05)
    assert samples and all(s.status == "cancelled_after_grace" and not s.ok for s in samples)

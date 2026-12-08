#!/usr/bin/env python3
"""Load generator for the Clef System One server(s): decisions/s at a latency target, with the real workload.

The request bodies are what the Decision Engine's http_generic provider posts for the questions voice-app asks
(confirm turn with the wants_human/frustration extras, and the AMD `who` turn) on the real clips in data/clips.
They are built with the engine's own decode/resample/request code, so run this with the engine's environment:

  cd engine && uv run python ../infra/aws-gpu/clef_bench.py --help

Examples (URLs come from tunnel.sh, or the box's private IP from the load rig):
  clef_bench.py run  --urls http://localhost:9100 --mode closed --concurrency 8 --duration 60
  clef_bench.py run  --urls http://192.0.2.10:8000,http://192.0.2.10:8001 --mode open --rate 12 --duration 60
  clef_bench.py find-max --urls http://localhost:9100 --p95-ms 300

Replica URLs are used round-robin per request. Latency in open-loop mode is counted from the scheduled
arrival time, so a saturated server shows queueing delay instead of hiding it (no coordinated omission).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import itertools
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Awaitable, Callable

import httpx
import yaml

REPO = Path(__file__).resolve().parents[2]
OTHER = "Anything else, unclear, silence or noise"  # voice-app runtime/runner.py OTHER (a test keeps them equal)
MODEL = "clef-omni"


# ------------------------------------------------------------------ workload

@dataclass(frozen=True)
class Case:
    clip: str       # e.g. confirm/yes-book-it.wav
    qset: str       # confirm | amd | engine-confirm | engine-amd
    body: dict

    @property
    def name(self) -> str:
        return f"{self.qset}:{self.clip}"


def voice_app_listen(repo: Path, dialogue: str, node_id: str) -> tuple[str, dict]:
    """(state, questions) exactly as voice-app's Runner.build_questions / listen state produce them."""
    d = yaml.safe_load((repo / "voice-app/src/voice_app/dialogues" / f"{dialogue}.yaml").read_text())
    slot = d.get("slot", "")

    def fmt(s: str) -> str:
        return s.replace("{slot}", slot)

    node = d["nodes"][node_id]
    listen = node["listen"]
    q = listen["question"]
    criteria = {k: fmt(v) for k, v in q["options"].items()}
    criteria["other"] = OTHER
    questions = {q["id"]: {"type": "choice", "instructions": fmt(q["instructions"]), "criteria": criteria}}
    if listen.get("extras", True):
        questions |= {
            "wants_human": {"type": "noul", "instructions": "Is the caller asking to speak to a human agent?"},
            "frustration": {"type": "score", "instructions": "How frustrated does the caller sound?",
                            "criteria": ["calm", "mild", "high", "angry"]},
        }
    say = node.get("say") or []
    state = listen.get("state") or (f"Agent asked: '{' '.join(fmt(s) for s in say)}'" if say
                                    else "Call just connected; nothing has been said yet.")
    return state, questions


def question_sets(repo: Path) -> dict[str, tuple[str, dict, str]]:
    """name -> (state, questions, clip dir). The first two are what voice-app really sends."""
    sets = {}
    for name, (dialogue, node, clips) in {"confirm": ("confirm_only", "confirm", "confirm"),
                                          "amd": ("outbound_amd", "who", "amd")}.items():
        state, questions = voice_app_listen(repo, dialogue, node)
        sets[name] = (state, questions, clips)
    for name, (file, clips) in {"engine-confirm": ("in_confirm.yaml", "confirm"), "engine-amd": ("amd.yaml", "amd")}.items():
        y = yaml.safe_load((repo / "engine/questions" / file).read_text())
        sets[name] = (y.get("state", ""), y["questions"], clips)
    return sets


def build_body(wav: Path, questions: dict, state: str, model: str = MODEL) -> dict:
    """The body http_generic posts: engine decode (to 16 kHz mono) -> wav data URL + System One questions."""
    try:
        from decision_engine.audio import decode, to_wav
        from decision_engine.models import AudioIn, Question
        from decision_engine.providers.http_generic import build_request
    except ImportError as e:  # pragma: no cover
        raise SystemExit(f"{e}: run this with the engine environment (cd engine && uv run python ../infra/aws-gpu/{Path(__file__).name} ...)")
    import struct
    raw = wav.read_bytes()
    rate = struct.unpack_from("<I", raw, 24)[0]
    clip = decode(AudioIn(format="wav", sampleRate=rate, data=base64.b64encode(raw).decode()))
    qs = {k: Question(**v) for k, v in questions.items()}
    return build_request(model, to_wav(clip), qs, state)


def build_workload(repo: Path = REPO, sets: list[str] | None = None, cross: bool = False) -> list[Case]:
    """`cross` False: each question set on the clips of its own kind (confirm on confirm clips, AMD on AMD clips).
    `cross` True: every clip x every question set (parity)."""
    all_sets = question_sets(repo)
    names = sets or (list(all_sets) if cross else ["confirm", "amd"])
    unknown = [n for n in names if n not in all_sets]
    if unknown:
        raise SystemExit(f"unknown question set {unknown}; choose from {sorted(all_sets)}")
    clips = {p.relative_to(repo / "data/clips").as_posix(): p for p in sorted((repo / "data/clips").glob("*/*.wav"))}
    cases = []
    for n in names:
        state, questions, kind = all_sets[n]
        for rel, path in clips.items():
            if cross or rel.startswith(kind + "/"):
                cases.append(Case(rel, n, build_body(path, questions, state)))
    if not cases:
        raise SystemExit("no clips found under data/clips")
    return cases


# ------------------------------------------------------------------ load

@dataclass
class Sample:
    t0: float          # scheduled (open) or actual (closed) start
    latency_ms: float
    ok: bool
    status: int | str
    gpu_ms: float | None = None
    batch: int | None = None


def pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    return sorted_vals[min(len(sorted_vals) - 1, max(0, math.ceil(p / 100 * len(sorted_vals)) - 1))]


@dataclass
class Summary:
    offered_rps: float | None
    concurrency: int | None
    seconds: float
    sent: int
    ok: int
    errors: int
    error_kinds: dict
    decisions_per_s: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    mean_gpu_ms: float | None
    mean_batch: float | None
    passed: bool | None = None

    def line(self) -> str:
        off = f"offered {self.offered_rps:6.2f}/s" if self.offered_rps is not None else f"conc {self.concurrency:>4}"
        gpu = f" gpu {self.mean_gpu_ms:6.1f}ms" if self.mean_gpu_ms is not None else ""
        bat = f" batch {self.mean_batch:4.1f}" if self.mean_batch is not None else ""
        flag = {True: "  PASS", False: "  FAIL", None: ""}[self.passed]
        return (f"{off}  ok {self.ok:>5} err {self.errors:>3}  {self.decisions_per_s:7.2f} dec/s  "
                f"p50 {self.p50_ms:7.1f}  p95 {self.p95_ms:7.1f}  p99 {self.p99_ms:7.1f} ms{gpu}{bat}{flag}")


def summarize(samples: list[Sample], seconds: float, *, offered: float | None = None, concurrency: int | None = None,
              p95_limit_ms: float | None = None, max_err_rate: float = 0.01) -> Summary:
    oks = sorted(s.latency_ms for s in samples if s.ok)
    kinds: dict[str, int] = {}
    for s in samples:
        if not s.ok:
            kinds[str(s.status)] = kinds.get(str(s.status), 0) + 1
    gpus = [s.gpu_ms for s in samples if s.ok and s.gpu_ms is not None]
    bats = [s.batch for s in samples if s.ok and s.batch is not None]
    n_err = len(samples) - len(oks)
    out = Summary(offered, concurrency, seconds, len(samples), len(oks), n_err, kinds,
                  len(oks) / seconds if seconds > 0 else 0.0, pct(oks, 50), pct(oks, 95), pct(oks, 99),
                  oks[-1] if oks else float("nan"), sum(gpus) / len(gpus) if gpus else None,
                  sum(bats) / len(bats) if bats else None)
    if p95_limit_ms is not None:
        out.passed = bool(oks) and out.p95_ms <= p95_limit_ms and n_err <= max_err_rate * max(1, len(samples)) \
            and (offered is None or out.decisions_per_s >= 0.9 * offered)
    return out


PostFn = Callable[[str, dict], Awaitable[Sample]]


def make_post(client: httpx.AsyncClient, timeout_s: float) -> PostFn:
    async def post(url: str, body: dict) -> Sample:
        t0 = time.perf_counter()
        try:
            r = await client.post(url.rstrip("/") + "/v1/systemone", json=body, timeout=timeout_s)
        except httpx.HTTPError as e:
            return Sample(t0, (time.perf_counter() - t0) * 1000, False, type(e).__name__)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            return Sample(t0, ms, False, r.status_code)
        try:
            j = r.json()
            ok = isinstance(j.get("answers"), dict) and bool(j["answers"])
            gpu = (j.get("gpu_ms") or [None])[0]
            batch = (j.get("batch") or {}).get("size")
        except ValueError:
            return Sample(t0, ms, False, "bad_json")
        return Sample(t0, ms, ok, 200 if ok else "no_answers", gpu, batch)
    return post


def _picker(urls: list[str], cases: list[Case], seed: int):
    rng = random.Random(seed)
    order = itertools.cycle(rng.sample(range(len(cases)), len(cases)) if len(cases) > 1 else [0])
    u = itertools.cycle(urls)
    return lambda: (next(u), cases[next(order)].body)


async def run_closed(post: PostFn, urls: list[str], cases: list[Case], *, concurrency: int, duration: float,
                     warmup: float, seed: int = 1) -> tuple[list[Sample], float]:
    pick = _picker(urls, cases, seed)
    samples: list[Sample] = []
    t_start = time.perf_counter()
    t_meas, t_end = t_start + warmup, t_start + warmup + duration

    async def worker():
        while time.perf_counter() < t_end:
            url, body = pick()
            s = await post(url, body)
            if s.t0 >= t_meas:
                samples.append(s)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return samples, duration


async def run_open(post: PostFn, urls: list[str], cases: list[Case], *, rate: float, duration: float, warmup: float,
                   poisson: bool = True, max_inflight: int = 5000, seed: int = 1,
                   grace: float = 60.0) -> tuple[list[Sample], float]:
    pick = _picker(urls, cases, seed)
    rng = random.Random(seed + 1)
    samples: list[Sample] = []
    tasks: set[asyncio.Task] = set()
    sched_of: dict[asyncio.Task, float] = {}
    t_start = time.perf_counter()
    t_meas, t_end = t_start + warmup, t_start + warmup + duration

    async def one(sched: float, url: str, body: dict):
        s = await post(url, body)
        s.latency_ms = (time.perf_counter() - sched) * 1000  # from the scheduled arrival
        s.t0 = sched
        if sched >= t_meas:
            samples.append(s)

    nxt = t_start
    while nxt < t_end:
        delay = nxt - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if len(tasks) >= max_inflight:
            if nxt >= t_meas:
                samples.append(Sample(nxt, 0.0, False, "dropped_max_inflight"))
        else:
            url, body = pick()
            t = asyncio.create_task(one(nxt, url, body))
            tasks.add(t)
            sched_of[t] = nxt
            t.add_done_callback(tasks.discard)
        nxt += rng.expovariate(rate) if poisson else 1.0 / rate
    if tasks:
        await asyncio.wait(tasks, timeout=grace)
        now = time.perf_counter()
        for t in list(tasks):  # still pending after the grace: an error sample each, never silently dropped
            t.cancel()
            if sched_of[t] >= t_meas:
                samples.append(Sample(sched_of[t], (now - sched_of[t]) * 1000, False, "cancelled_after_grace"))
    return samples, duration


@dataclass
class Step:
    rate: float
    summary: Summary


async def find_max_rate(run_step: Callable[[float], Awaitable[Summary]], *, start: float = 4.0, factor: float = 1.5,
                        bisect: int = 3, max_rate: float = 2000.0,
                        log: Callable[[str], None] = lambda s: None) -> tuple[float, list[Step]]:
    """Open-loop ladder: raise the offered rate by `factor` until a step fails, then bisect between the last
    passing and the first failing rate. Returns (highest passing rate, every step run)."""
    steps: list[Step] = []
    good, bad, rate = 0.0, None, start
    while rate <= max_rate:
        s = await run_step(rate)
        steps.append(Step(rate, s))
        log(s.line())
        if s.passed:
            good = rate
            rate *= factor
        else:
            bad = rate
            break
    if bad is None:
        return good, steps
    for _ in range(bisect):
        if bad - good <= max(0.25, 0.03 * bad):
            break
        mid = round((good + bad) / 2, 2) if good else round(bad / 2, 2)
        s = await run_step(mid)
        steps.append(Step(mid, s))
        log(s.line())
        if s.passed:
            good = mid
        else:
            bad = mid
    return good, steps


# ------------------------------------------------------------------ CLI

def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--urls", required=True, help="comma-separated server base URLs (round-robin per request)")
    p.add_argument("--sets", default="confirm,amd", help="question sets: confirm, amd, engine-confirm, engine-amd")
    p.add_argument("--duration", type=float, default=60.0, help="measured seconds (after warmup)")
    p.add_argument("--warmup", type=float, default=10.0)
    p.add_argument("--timeout", type=float, default=30.0, help="per-request timeout, s")
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--out", type=Path, help="write JSON results here")
    p.add_argument("--p95-ms", type=float, default=300.0)


def _client(args) -> httpx.AsyncClient:
    return httpx.AsyncClient(limits=httpx.Limits(max_connections=2000, max_keepalive_connections=2000))


async def _cmd_run(args) -> int:
    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    cases = build_workload(args.repo, args.sets.split(","))
    print(f"{len(cases)} cases ({', '.join(sorted({c.qset for c in cases}))}) -> {len(urls)} url(s)", file=sys.stderr)
    async with _client(args) as client:
        post = make_post(client, args.timeout)
        if args.mode == "closed":
            samples, secs = await run_closed(post, urls, cases, concurrency=args.concurrency, duration=args.duration, warmup=args.warmup)
            s = summarize(samples, secs, concurrency=args.concurrency, p95_limit_ms=args.p95_ms)
        else:
            samples, secs = await run_open(post, urls, cases, rate=args.rate, duration=args.duration, warmup=args.warmup)
            s = summarize(samples, secs, offered=args.rate, p95_limit_ms=args.p95_ms)
    print(s.line())
    if args.out:
        args.out.write_text(json.dumps(asdict(s), indent=2))
    return 0 if s.errors == 0 else 1


async def _cmd_find_max(args) -> int:
    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    cases = build_workload(args.repo, args.sets.split(","))
    async with _client(args) as client:
        post = make_post(client, args.timeout)

        async def step(rate: float) -> Summary:
            samples, secs = await run_open(post, urls, cases, rate=rate, duration=args.duration, warmup=args.warmup)
            return summarize(samples, secs, offered=rate, p95_limit_ms=args.p95_ms)

        best, steps = await find_max_rate(step, start=args.start, factor=args.factor, bisect=args.bisect,
                                          max_rate=args.max_rate, log=lambda s: print(s, flush=True))
    print(f"\nmax offered rate with p95 <= {args.p95_ms:g} ms and <1% errors: {best:g} decisions/s")
    if args.out:
        args.out.write_text(json.dumps({"p95_limit_ms": args.p95_ms, "max_rate": best,
                                        "steps": [{"rate": s.rate, **asdict(s.summary)} for s in steps]}, indent=2))
    return 0 if best > 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one load level")
    _common(r)
    r.add_argument("--mode", choices=["closed", "open"], default="closed")
    r.add_argument("--concurrency", type=int, default=8, help="closed loop: simultaneous requests")
    r.add_argument("--rate", type=float, default=10.0, help="open loop: Poisson arrivals per second")
    f = sub.add_parser("find-max", help="highest open-loop rate whose p95 stays within the limit")
    _common(f)
    f.add_argument("--start", type=float, default=4.0)
    f.add_argument("--factor", type=float, default=1.5)
    f.add_argument("--bisect", type=int, default=3)
    f.add_argument("--max-rate", type=float, default=2000.0)
    f.set_defaults(duration=30.0, warmup=5.0)
    args = ap.parse_args(argv)
    return asyncio.run(_cmd_run(args) if args.cmd == "run" else _cmd_find_max(args))


if __name__ == "__main__":
    raise SystemExit(main())

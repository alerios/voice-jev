#!/usr/bin/env python3
"""Parity check: every clip x question set against a baseline server and a candidate server.

Fails (exit 1) when any probability, score or noul value differs by more than --tol (default 0.01), when the
answer shapes differ, or when the chosen option flips on a case that is not a near tie.

The baseline is asked one case at a time (or loaded from a file saved earlier with --save-baseline, so one box
can be the baseline in lock mode and the candidate after a reconfigure). The candidate is asked twice over: once one at a time, and then with
every case in flight at once (--rounds times, shuffled) so a batching server really forms mixed, padded
batches. Use --candidate-concurrent-only to skip the sequential pass.

  cd engine && uv run python ../infra/aws-gpu/clef_parity.py --baseline http://localhost:9100 --candidate http://localhost:9101
  # one box: save the lock-mode answers, reconfigure to batch, then compare
  clef_parity.py --baseline http://box:8000 --save-baseline lock.json
  clef_parity.py --baseline-file lock.json --candidate http://box:8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clef_bench import REPO, build_workload  # noqa: E402


@dataclass
class Diff:
    case: str
    path: str
    baseline: object
    candidate: object
    delta: float | None = None

    def line(self) -> str:
        d = f" (delta {self.delta:.4f})" if self.delta is not None else ""
        return f"{self.case} {self.path}: baseline {self.baseline} vs candidate {self.candidate}{d}"


def compare_answers(case: str, base: dict, cand: dict, tol: float) -> tuple[list[Diff], float]:
    """(failures, largest numeric delta seen). Numeric leaves under each answer are compared with `tol`;
    a different `choice` fails unless the baseline's top two probabilities were within `tol` (a near tie)."""
    fails: list[Diff] = []
    worst = 0.0
    if set(base) != set(cand):
        return [Diff(case, "answers", sorted(base), sorted(cand))], worst
    for qid in sorted(base):
        a, b = base[qid], cand[qid]
        if a.get("type") != b.get("type"):
            fails.append(Diff(case, f"{qid}.type", a.get("type"), b.get("type")))
            continue
        for key in ("noul", "score", "confidence"):
            if key in a or key in b:
                if not isinstance(a.get(key), (int, float)) or not isinstance(b.get(key), (int, float)):
                    fails.append(Diff(case, f"{qid}.{key}", a.get(key), b.get(key)))
                    continue
                d = abs(a[key] - b[key])
                worst = max(worst, d)
                if d > tol:
                    fails.append(Diff(case, f"{qid}.{key}", a[key], b[key], d))
        pa, pb = a.get("probabilities") or {}, b.get("probabilities") or {}
        if set(pa) != set(pb):
            fails.append(Diff(case, f"{qid}.probabilities", sorted(pa), sorted(pb)))
        for opt in sorted(set(pa) & set(pb)):
            d = abs(pa[opt] - pb[opt])
            worst = max(worst, d)
            if d > tol:
                fails.append(Diff(case, f"{qid}.probabilities[{opt}]", pa[opt], pb[opt], d))
        if a.get("type") == "choice" and a.get("choice") != b.get("choice"):
            top = sorted(pa.values(), reverse=True)
            if len(top) < 2 or top[0] - top[1] > tol:
                fails.append(Diff(case, f"{qid}.choice", a.get("choice"), b.get("choice")))
    return fails, worst


async def _ask(client: httpx.AsyncClient, url: str, body: dict, timeout: float) -> dict:
    r = await client.post(url.rstrip("/") + "/v1/systemone", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["answers"]


@dataclass
class Report:
    compared: int = 0
    worst: float = 0.0
    failures: list[Diff] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures and not self.errors and self.compared > 0


async def run_parity(cases, baseline: str | None, candidate: str | None, *, tol: float = 0.01, rounds: int = 3,
                     sequential: bool = True, timeout: float = 120.0, client: httpx.AsyncClient | None = None,
                     seed: int = 1, baseline_answers: dict | None = None,
                     base_out: dict | None = None) -> Report:
    """`baseline_answers` (case name -> answers) replaces asking the baseline URL; `candidate` None = only collect
    the baseline into `base_out`."""
    rep = Report()
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        base: dict[str, dict] = dict(baseline_answers or {})
        for c in cases:
            if baseline_answers is not None:
                if c.name not in base:
                    rep.errors.append(f"baseline file has no answers for {c.name}")
                continue
            try:
                base[c.name] = await _ask(client, baseline, c.body, timeout)
            except Exception as e:  # noqa: BLE001
                rep.errors.append(f"baseline {c.name}: {type(e).__name__}: {e}")
        if base_out is not None:
            base_out.update(base)
        if candidate is None:
            return rep

        def check(c, ans, how):
            if c.name not in base:
                return
            fails, worst = compare_answers(f"{c.name} [{how}]", base[c.name], ans, tol)
            rep.compared += 1
            rep.worst = max(rep.worst, worst)
            rep.failures += fails

        async def cand_one(c, how):
            try:
                check(c, await _ask(client, candidate, c.body, timeout), how)
            except Exception as e:  # noqa: BLE001
                rep.errors.append(f"candidate {c.name} [{how}]: {type(e).__name__}: {e}")

        if sequential:
            for c in cases:
                await cand_one(c, "sequential")
        rng = random.Random(seed)
        for r in range(rounds):
            order = list(cases)
            rng.shuffle(order)
            await asyncio.gather(*(cand_one(c, f"concurrent#{r + 1}") for c in order))
    finally:
        if own:
            await client.aclose()
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", help="base URL of the reference server (lock mode)")
    ap.add_argument("--baseline-file", type=Path, help="answers saved by --save-baseline instead of a live baseline")
    ap.add_argument("--save-baseline", type=Path, help="write the baseline answers here (no --candidate: just save)")
    ap.add_argument("--candidate", help="base URL of the server under test (batch mode / replica)")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=3, help="concurrent passes of all cases on the candidate")
    ap.add_argument("--candidate-concurrent-only", action="store_true")
    ap.add_argument("--sets", default="confirm,amd,engine-confirm,engine-amd")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if bool(a.baseline) == bool(a.baseline_file):
        ap.error("give exactly one of --baseline and --baseline-file")
    if not a.candidate and not a.save_baseline:
        ap.error("give --candidate, or --save-baseline to only record the baseline")
    cases = build_workload(a.repo, a.sets.split(","), cross=True)
    print(f"{len(cases)} cases (every clip x question set), tolerance {a.tol}", file=sys.stderr)
    saved: dict = {}
    loaded = json.loads(a.baseline_file.read_text()) if a.baseline_file else None
    rep = asyncio.run(run_parity(cases, a.baseline, a.candidate, tol=a.tol, rounds=a.rounds,
                                 sequential=not a.candidate_concurrent_only, timeout=a.timeout,
                                 baseline_answers=loaded, base_out=saved))
    if a.save_baseline and not rep.errors:
        a.save_baseline.write_text(json.dumps(saved, indent=1, sort_keys=True))
        print(f"saved {len(saved)} baseline answers to {a.save_baseline}", file=sys.stderr)
    if not a.candidate:
        for e in rep.errors:
            print("ERROR", e)
        return 0 if not rep.errors and saved else 1
    for e in rep.errors:
        print("ERROR", e)
    for f in rep.failures:
        print("FAIL ", f.line())
    print(f"{'PASS' if rep.ok else 'FAIL'}: {rep.compared} comparisons, largest difference {rep.worst:.4f} "
          f"(limit {a.tol}), {len(rep.failures)} over, {len(rep.errors)} errors")
    if a.out:
        a.out.write_text(json.dumps({"ok": rep.ok, "compared": rep.compared, "worst": rep.worst,
                                     "failures": [f.line() for f in rep.failures], "errors": rep.errors}, indent=2))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

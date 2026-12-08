#!/usr/bin/env python3
"""Run the smoke-benchmark matrix (6 clips, 12 questions) through one engine profile, in-process.

  cd engine && uv run python ../docs/bench/run_matrix.py --profile qwen-audio-jev-hf --out /tmp/run.json
  python3 docs/bench/summarize.py --add "Vendor name" /tmp/run.json

Writes [{clip, meta: {vendor_ms, total_ms}, answers}] as summarize.py --add expects. AMD clips ask questions/amd.yaml,
confirm clips ask questions/in_confirm.yaml. `--param key=value` overrides a profile param (for example
option_order=reversed); `--choice-only` asks only the choice questions (for order-sensitivity reruns).
A warm-up call is made first and not recorded (a cold Space can take a minute to wake).
HF_TOKEN etc. come from the repo-root .env (gitignored, never printed).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLIPS = [("screener", "amd"), ("voicemail-after-ringtone", "amd"), ("voicemail", "amd"),
         ("angry-wants-human", "confirm"), ("different-day", "confirm"), ("yes-book-it", "confirm")]
QUESTIONS = {"amd": ROOT / "engine/questions/amd.yaml", "confirm": ROOT / "engine/questions/in_confirm.yaml"}


def _coerce(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


async def run(profile_name: str, overrides: dict, choice_only: bool, pause: float, quota_waits: int,
              out_path: Path, quota_wait_s: float, warmup: bool, resume: bool) -> list[dict]:
    from decision_engine.models import DecideRequest
    from decision_engine.profiles import DEFAULT_PROFILES_PATH, load_profiles
    from decision_engine.providers import build_provider
    from decision_engine.providers.base import ProviderError
    from decision_engine.service import decide

    profile = load_profiles(DEFAULT_PROFILES_PATH)[profile_name]
    profile.params = {**profile.params, **overrides}
    provider = build_provider(profile.provider, profile.model, profile.params)

    def request(clip: str, kind: str) -> DecideRequest:
        spec = yaml.safe_load(QUESTIONS[kind].read_text())
        qs = {k: v for k, v in spec["questions"].items() if not choice_only or v["type"] == "choice"}
        wav = (ROOT / "data/clips" / kind / f"{clip}.wav").read_bytes()
        return DecideRequest(profile=profile_name, state=spec.get("state"), questions=qs,
                             audio={"format": "wav", "data": base64.b64encode(wav).decode()})

    async def attempt(clip: str, kind: str):
        """decide() with up to `quota_waits` waits of `quota_wait_s` on a quota (429) error; the time is of the good attempt only."""
        for n in range(quota_waits + 1):
            t0 = time.perf_counter()
            try:
                return await decide(request(clip, kind), profile, provider), int((time.perf_counter() - t0) * 1000), n
            except ProviderError as e:
                print(f"  {clip}: {e.code} ({e.status}): {str(e)[:120]}", flush=True)
                if e.code != "quota_exceeded" or n == quota_waits:
                    raise
                await asyncio.sleep(quota_wait_s)

    if warmup:
        await attempt("yes-book-it", "confirm")  # warm-up, not recorded
    out: list[dict] = json.loads(out_path.read_text()) if resume and out_path.exists() else []
    for clip, kind in CLIPS:
        if any(r["clip"] == clip for r in out):
            continue
        resp, total, waits = await attempt(clip, kind)
        out.append({"clip": clip, "meta": {"vendor_ms": resp.latencyMs["vendor"], "total_ms": total,
                                           "quota_waits": waits}, "answers": resp.answers})
        out_path.write_text(json.dumps(out, indent=1))  # partial results survive a later failure
        print(f"{clip:28s} vendor {resp.latencyMs['vendor']} ms total {total} ms quota_waits {waits}", flush=True)
        await asyncio.sleep(pause)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--choice-only", action="store_true")
    ap.add_argument("--quota-waits", type=int, default=0, help="times to wait --quota-wait-s and retry on a quota error")
    ap.add_argument("--quota-wait-s", type=float, default=60.0)
    ap.add_argument("--no-warmup", action="store_true", help="skip the unrecorded warm-up call (saves ZeroGPU quota)")
    ap.add_argument("--resume", action="store_true", help="keep the clips already in --out and run only the rest")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between clips")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    ov = {k: _coerce(v) for k, v in (p.split("=", 1) for p in a.param)}
    a.out.write_text(json.dumps(asyncio.run(run(a.profile, ov, a.choice_only, a.pause, a.quota_waits, a.out, a.quota_wait_s, not a.no_warmup, a.resume)), indent=1))

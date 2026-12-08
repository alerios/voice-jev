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


async def run(profile_name: str, overrides: dict, choice_only: bool, pause: float) -> list[dict]:
    from decision_engine.models import DecideRequest
    from decision_engine.profiles import DEFAULT_PROFILES_PATH, load_profiles
    from decision_engine.providers import build_provider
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

    await decide(request("yes-book-it", "confirm"), profile, provider)  # warm-up, not recorded
    out = []
    for clip, kind in CLIPS:
        t0 = time.perf_counter()
        resp = await decide(request(clip, kind), profile, provider)
        total = int((time.perf_counter() - t0) * 1000)
        out.append({"clip": clip, "meta": {"vendor_ms": resp.latencyMs["vendor"], "total_ms": total},
                    "answers": resp.answers})
        print(f"{clip:28s} vendor {resp.latencyMs['vendor']} ms total {total} ms", flush=True)
        await asyncio.sleep(pause)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--choice-only", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between clips")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    ov = {k: _coerce(v) for k, v in (p.split("=", 1) for p in a.param)}
    a.out.write_text(json.dumps(asyncio.run(run(a.profile, ov, a.choice_only, a.pause)), indent=1))

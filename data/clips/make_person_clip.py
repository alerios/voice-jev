#!/usr/bin/env python
"""Synthesize data/clips/amd/person.wav: "Hello?" + 1.0 s silence + "Yes, speaking." + 0.5 s silence.

Uses voice-app's Cloudflare TTS client (Deepgram aura-1); the key comes from the repo-root .env (never printed).
Output: 8 kHz mono 16-bit WAV. Run from voice-app so its virtualenv is used:

    cd voice-app && uv run python ../data/clips/make_person_clip.py
"""
from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path

import httpx
import numpy as np

from voice_app.audio import resample
from voice_app.config import Settings
from voice_app.tts import OUT_RATE, CloudflareTts

OUT = Path(__file__).resolve().parent / "amd" / "person.wav"
RATE = 8000


async def main() -> int:
    s = Settings.from_env()
    if not (s.cloudflare_account_id and s.cloudflare_api_token):
        print("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN missing from the repo-root .env", file=sys.stderr)
        return 1
    async with httpx.AsyncClient(timeout=30) as http:
        tts = CloudflareTts(s.cloudflare_account_id, s.cloudflare_api_token, "@cf/deepgram/aura-1", http)
        try:
            hello = await tts.synth("Hello?", "")
            speaking = await tts.synth("Yes, speaking.", "")
        except Exception as e:  # noqa: BLE001 - type and message are key-free by construction
            print(f"TTS failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    parts = [
        np.frombuffer(hello, dtype="<i2"), np.zeros(OUT_RATE, dtype="<i2"),
        np.frombuffer(speaking, dtype="<i2"), np.zeros(OUT_RATE // 2, dtype="<i2"),
    ]
    pcm = resample(np.concatenate(parts), OUT_RATE, RATE).astype("<i2")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    print(f"wrote {OUT} ({len(pcm) / RATE:.2f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

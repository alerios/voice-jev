#!/usr/bin/env python3
"""Record a terminal demo of the Decision Engine against a live decision vendor.

Two question sets, both from engine/questions/:
  1. amd.yaml        who or what answered an outbound call (one choice question)
  2. in_confirm.yaml an appointment-confirmation turn (choice + yes/no + score)

Clips live in data/clips/ and are committed, so redact personal data first:
  data/clips/amd/*.wav        answering-machine / screener recordings (spoken numbers silenced)
  data/clips/confirm/*.wav    synthetic callers made with Qwen3-TTS 0.6B CustomVoice (expressive
                              delivery); regenerated with espeak-ng only if missing

Needs: uv, jq, espeak-ng, ffmpeg, agg, the vendor keys in .env, and a
CastRecorder module (asciicast writer) on CAST_RECORDER_DIR.

Usage: CAST_RECORDER_DIR=/path/to/dir python3 docs/demo/record_demo.py [--profile clef-default]
Output: docs/demo/voice-jev-demo.{cast,gif,mp4}
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "engine"
OUT = Path(__file__).resolve().parent
CLIPS = REPO / "data" / "clips"
WORK = REPO / "data" / "demo"  # gitignored: server log, last raw output
PORT = 8088

CONFIRM_LINES = {
    "yes-book-it": "Yes, Friday at two works for me. Please book it.",
    "different-day": "Hmm, Friday is no good for me. Could we do Monday morning instead?",
    "angry-wants-human": "No! I have told you three times already. Put me through to a real person, now!",
}


def ensure_confirm_clips() -> None:
    (CLIPS / "confirm").mkdir(parents=True, exist_ok=True)
    for name, text in CONFIRM_LINES.items():
        wav = CLIPS / "confirm" / f"{name}.wav"
        if wav.exists():
            continue
        raw = WORK / f"{name}.raw.wav"
        subprocess.run(["espeak-ng", "-s", "165", "-w", str(raw), text], check=True)
        # 8 kHz mono, like a phone line
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ar", "8000", "-ac", "1", str(wav)],
                       check=True)
        raw.unlink()


def wait_healthy(timeout: float = 30) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1)
            return
        except OSError:
            time.sleep(0.3)
    raise SystemExit("engine did not become healthy")


def decide_cmd(profile: str, clip: Path, questions: str) -> str:
    rel = os.path.relpath(clip, ENGINE)
    return (f"uv run -q decide-smoke --url http://localhost:{PORT} --profile {profile} "
            f"--audio {rel} --questions questions/{questions} | tee ../data/demo/last.txt "
            "| sed '$d' | jq -r -f ../docs/demo/summary.jq; tail -1 ../data/demo/last.txt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="clef-default")
    args = ap.parse_args()

    sys.path.insert(0, os.environ.get("CAST_RECORDER_DIR", ""))
    from cast_recorder import CastRecorder  # noqa: E402

    WORK.mkdir(parents=True, exist_ok=True)
    ensure_confirm_clips()
    amd_clips = sorted((CLIPS / "amd").glob("*.wav"))
    if not amd_clips:
        raise SystemExit("put a few answering-machine clips in data/clips/amd/ first")

    log = WORK / "engine-server.log"
    server = subprocess.Popen(
        ["uv", "run", "uvicorn", "--factory", "decision_engine.api:app", "--port", str(PORT)],
        cwd=ENGINE, stdout=open(log, "w"), stderr=subprocess.STDOUT, env={**os.environ},
    )
    cast = OUT / "voice-jev-demo.cast"
    try:
        wait_healthy()
        rec = CastRecorder(str(cast), width=110, height=36, title=f"voice-jev Decision Engine, live ({args.profile})")

        rec.show_section("voice-jev: audio decisions with no STT and no LLM")
        rec.show_comment(f"Decision Engine (FastAPI) -> profile {args.profile}, live vendor calls")
        rec.pause(1.5)

        rec.show_section("1. Keys come from the gitignored .env (names only)")
        rec.run_command("git check-ignore .env && grep -o -E '^(CLOUDFLARE_ACCOUNT_ID|CLOUDFLARE_API_TOKEN|GEMINI_API_KEY|HUME_API_KEY|HF_TOKEN)=' .env",
                        cwd=str(REPO))
        rec.pause(1.0)

        rec.show_section("2. Engine is running")
        rec.run_command(f"curl -s localhost:{PORT}/healthz; echo")
        rec.run_command(f"curl -s localhost:{PORT}/v1/providers | jq -c '.[] | {{profile, provider, model}}'")
        rec.pause(1.0)

        rec.show_section("3. Answering-machine detection: who picked up?")
        rec.run_command("sed -n '/questions:/,$p' questions/amd.yaml", cwd=str(ENGINE))
        rec.pause(1.5)
        for clip in amd_clips:
            rec.show_comment(f"clip: {clip.name}")
            rec.run_command(decide_cmd(args.profile, clip, "amd.yaml"), cwd=str(ENGINE), timeout=60)
            rec.pause(1.2)

        rec.show_section("4. Appointment confirmation: choice + yes/no + score in one call")
        rec.run_command("sed -n '/^state:/,$p' questions/in_confirm.yaml", cwd=str(ENGINE))
        rec.pause(2.0)
        for name, text in CONFIRM_LINES.items():
            rec.show_comment(f'caller says: "{text}" (synthetic voice, Qwen3-TTS)')
            rec.run_command(decide_cmd(args.profile, CLIPS / "confirm" / f"{name}.wav", "in_confirm.yaml"),
                            cwd=str(ENGINE), timeout=60)
            rec.pause(1.5)

        rec.show_section("5. Server log: every decision was a real HTTP request")
        rec.run_command("grep -c 'POST /v1/decide HTTP/1.1\" 200' data/demo/engine-server.log", cwd=str(REPO))
        rec.pause(3.0)
        rec.close()
    finally:
        server.terminate()
        server.wait(timeout=10)

    gif, mp4 = OUT / "voice-jev-demo.gif", OUT / "voice-jev-demo.mp4"
    subprocess.run(["agg", "--font-size", "14", "--idle-time-limit", "3", str(cast), str(gif)], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(gif), "-movflags", "faststart",
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
    print(f"wrote {cast}\n      {gif}\n      {mp4}")


if __name__ == "__main__":
    main()

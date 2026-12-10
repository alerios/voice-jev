#!/usr/bin/env python
"""Play a call against a running voice-app exactly like the media engine does.

app socket (session:new) -> listen ack -> media socket (metadata text frame) -> prompt audio in,
real-time 20 ms clip frames (+ silence tail) and DTMF out -> close code -> verb:hook -> call log.

    uv run python scripts/fake_engine_call.py --app ws://localhost:8100/app \
        --clips ../data/clips/confirm/yes-book-it.wav [--clips ...] [--dtmf 2] [--dialogue confirm_only] [--direction outbound]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from voice_app.audio import FRAME_BYTES, FRAME_MS, SAMPLE_RATE, load_wav

# Paced TTS playback delivers a frame every 20 ms, so a gap of audio silence longer than this
# (seconds) means the next frames belong to a new prompt, not the same one.
PROMPT_GAP_S = 0.6
SILENCE_TAIL_MS = 1200
QUIET_BEFORE_CLIP_S = 0.8


# ---- pure helpers -------------------------------------------------------------------------------

def silence_frames(ms: int) -> list[bytes]:
    return [b"\x00" * FRAME_BYTES for _ in range(max(0, ms) // FRAME_MS)]


def clip_frames(pcm: bytes) -> list[bytes]:
    pcm = pcm + b"\x00" * (-len(pcm) % FRAME_BYTES)
    return [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


def group_prompts(arrivals: list[float], gap_s: float = PROMPT_GAP_S) -> list[dict]:
    """Group audio-frame arrival times into prompts: {start, frames, duration_s}."""
    out: list[dict] = []
    last = None
    for t in arrivals:
        if last is None or t - last > gap_s:
            out.append({"start": t, "frames": 0})
        out[-1]["frames"] += 1
        last = t
    for p in out:
        p["duration_s"] = p["frames"] * FRAME_MS / 1000
    return out


def parse_call_log(data: dict) -> dict:
    events = []
    for t in data.get("turns", []):
        timing = t.get("timing") or {}
        events.append({
            "turnId": t.get("turnId"), "source": t.get("source"), "answers": t.get("answers"),
            "speechEndToDecisionMs": timing.get("speechEndToDecisionMs"), "engineMs": timing.get("engineMs"),
            "ttsFirstAudio": timing.get("ttsFirstAudio", (t.get("usage") or {}).get("ttsFirstAudio")),
            "outcome": t.get("outcome"), "error": t.get("error"),
        })
    return {"reason": data.get("reason"), "events": events}


# ---- driver -------------------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> dict:
    call_sid = f"fake-{uuid.uuid4().hex[:10]}"
    result: dict = {"call_sid": call_sid, "prompts": [], "kill_audio": 0, "close_code": None}
    async with connect(args.app, subprotocols=["ws.jambonz.org"], max_size=None) as app:
        metadata = {"dialogue": args.dialogue} if args.dialogue else {}
        await app.send(json.dumps({
            "type": "session:new", "msgid": str(uuid.uuid4()), "call_sid": call_sid,
            "data": {"call_sid": call_sid, "from": "+15550001111", "to": "+15550002222", "metadata": metadata,
                     "direction": args.direction},
        }))
        ack = json.loads(await asyncio.wait_for(app.recv(), 10))
        listen = next(a for a in ack["data"] if a.get("verb") == "listen")
        print(f"ack: verb=listen sampleRate={listen.get('sampleRate')} passDtmf={listen.get('passDtmf')}")
        arrivals: list[float] = []
        t0 = time.monotonic()
        mark = {"turn_start": t0, "speech_end": [], "first_audio": asyncio.Event()}
        async with connect(listen["url"], max_size=None) as media:
            await media.send(json.dumps({
                "callSid": call_sid, "from": "+15550001111", "to": "+15550002222",
                "callId": call_sid, "sampleRate": SAMPLE_RATE, "direction": args.direction,
            }))
            t0 = mark["turn_start"] = time.monotonic()

            async def receiver() -> None:
                try:
                    async for m in media:
                        if isinstance(m, bytes):
                            arrivals.append(time.monotonic())
                            mark["first_audio"].set()
                        else:
                            print(f"  server text frame: {m}")
                            if '"killAudio"' in m:
                                result["kill_audio"] += 1
                except ConnectionClosed:
                    pass

            rx = asyncio.create_task(receiver())

            async def quiet_wait(timeout: float) -> bool:
                """Wait until audio arrived since now and then went quiet; False on close/timeout."""
                n0, end = len(arrivals), time.monotonic() + timeout
                while time.monotonic() < end and not rx.done():
                    if len(arrivals) > n0 and time.monotonic() - arrivals[-1] > QUIET_BEFORE_CLIP_S:
                        return True
                    await asyncio.sleep(0.05)
                return False

            async def stream(frames: list[bytes]) -> None:
                step, start = FRAME_MS / 1000, time.monotonic()
                for i, f in enumerate(frames):
                    if rx.done():
                        return
                    await media.send(f)
                    await asyncio.sleep(max(0.0, start + (i + 1) * step - time.monotonic()))

            async def dtmf() -> None:
                await mark["first_audio"].wait()
                for d in args.dtmf or "":
                    await media.send(json.dumps({"event": "dtmf", "dtmf": d, "duration": 100}))
                    print(f"  sent dtmf {d}")
                    await asyncio.sleep(0.2)

            dtask = asyncio.create_task(dtmf()) if args.dtmf else None
            for i, clip in enumerate(args.clips or []):
                # outbound: the callee speaks first, so the first clip goes out at once (no prompt to wait for)
                if not (args.direction == "outbound" and i == 0) and not await quiet_wait(args.prompt_timeout):
                    break
                pcm = load_wav(clip)
                print(f"  sending clip {Path(clip).name} ({len(pcm) / (SAMPLE_RATE * 2):.2f}s)")
                await stream(clip_frames(pcm))
                mark["speech_end"].append(time.monotonic())
                await stream(silence_frames(SILENCE_TAIL_MS))
            try:
                await asyncio.wait_for(rx, args.tail_timeout)
            except asyncio.TimeoutError:
                print("  server did not close the media socket in time")
                rx.cancel()
            if dtask:
                dtask.cancel()
            result["close_code"] = media.close_code
        prompts = group_prompts(arrivals)
        # time to first audio: first prompt from media start, later ones from the previous clip's speech end
        starts = [mark["turn_start"]] + mark["speech_end"]
        for i, p in enumerate(prompts):
            ref = starts[i] if i < len(starts) else prompts[i - 1]["start"]
            p["ttfa_s"] = round(p["start"] - ref, 3)
        result["prompts"] = prompts
        print(f"media closed: code={result['close_code']}")
        await app.send(json.dumps({"type": "verb:hook", "msgid": str(uuid.uuid4()), "call_sid": call_sid,
                                   "hook": "voicejev", "data": {}}))
        try:
            print("hook ack:", await asyncio.wait_for(app.recv(), 5))
            await app.send(json.dumps({"type": "call:status", "msgid": str(uuid.uuid4()), "call_sid": call_sid,
                                       "data": {"call_status": "completed"}}))
        except Exception as e:  # noqa: BLE001
            print("hook ack missing:", e)
    for i, p in enumerate(result["prompts"]):
        print(f"prompt {i}: {p['duration_s']:.2f}s ({p['frames']} frames), time-to-first-audio {p['ttfa_s']}s")
    await asyncio.sleep(0.5)
    path = Path(args.calls_dir) / f"{call_sid}.json"
    if path.exists():
        log = parse_call_log(json.loads(path.read_text()))
        result["log"] = log
        for e in log["events"]:
            print(f"decision turn={e['turnId']} source={e['source']} answers={json.dumps(e['answers'])} "
                  f"speechEndToDecisionMs={e['speechEndToDecisionMs']} engineMs={e['engineMs']} "
                  f"ttsFirstAudio={e['ttsFirstAudio']} outcome={e['outcome']} error={e['error']}")
        print(f"final reason: {log['reason']}")
    else:
        print(f"call log not found at {path}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default="ws://localhost:8100/app")
    ap.add_argument("--clips", action="append", default=[], help="wav clip, one per turn (repeatable)")
    ap.add_argument("--dtmf", default="", help="digits sent once the first prompt audio begins")
    ap.add_argument("--dialogue", default="")
    ap.add_argument("--direction", choices=["inbound", "outbound"], default="inbound",
                    help="outbound: callee answers first, stream the first clip at once (no prompt wait)")
    ap.add_argument("--calls-dir", default="calls")
    ap.add_argument("--prompt-timeout", type=float, default=30.0)
    ap.add_argument("--tail-timeout", type=float, default=30.0)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

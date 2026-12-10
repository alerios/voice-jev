import importlib.util
from pathlib import Path

from voice_app.audio import FRAME_BYTES, SAMPLE_RATE

spec = importlib.util.spec_from_file_location(
    "fake_engine_call", Path(__file__).resolve().parents[1] / "scripts" / "fake_engine_call.py")
fec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fec)


def test_silence_frames_count_and_size():
    fs = fec.silence_frames(1200)
    assert len(fs) == 60 and all(len(f) == FRAME_BYTES for f in fs)


def test_clip_frames_pads_last():
    fs = fec.clip_frames(b"\x01" * (FRAME_BYTES + 60))
    assert len(fs) == 2 and all(len(f) == FRAME_BYTES for f in fs)


def test_group_prompts_splits_on_gap():
    arr = [0.0, 0.02, 0.04, 2.0, 2.02]
    ps = fec.group_prompts(arr)
    assert [p["frames"] for p in ps] == [3, 2]
    assert ps[0]["duration_s"] == 0.06 and ps[1]["start"] == 2.0


def test_parse_call_log():
    out = fec.parse_call_log({"reason": "booked", "turns": [
        {"turnId": "t1", "source": "audio", "answers": {"confirm": {"choice": "yes"}},
         "timing": {"speechEndToDecisionMs": 900, "engineMs": 700}, "outcome": "answered"}]})
    assert out["reason"] == "booked" and out["events"][0]["speechEndToDecisionMs"] == 900
    assert out["events"][0]["ttsFirstAudio"] is None


def test_outbound_direction_streams_immediately(tmp_path):
    import argparse
    import asyncio
    import json
    import wave

    from websockets.asyncio.server import serve

    wav = tmp_path / "c.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"\x01\x00" * (SAMPLE_RATE // 5))  # 0.2 s
    seen: dict = {"binary": 0, "meta": None, "session": None}

    async def media_handler(ws):
        async for m in ws:  # the server never sends prompt audio
            if isinstance(m, bytes):
                seen["binary"] += 1
            elif seen["meta"] is None:
                seen["meta"] = json.loads(m)
        # client closes when done

    async def go():
        async with serve(media_handler, "127.0.0.1", 0) as media_srv:
            mport = media_srv.sockets[0].getsockname()[1]

            async def app_handler(ws):
                async for m in ws:
                    msg = json.loads(m)
                    if msg["type"] == "session:new":
                        seen["session"] = msg
                        await ws.send(json.dumps({"type": "ack", "data": [
                            {"verb": "listen", "url": f"ws://127.0.0.1:{mport}", "sampleRate": SAMPLE_RATE}]}))

            async with serve(app_handler, "127.0.0.1", 0, subprotocols=["ws.jambonz.org"]) as app_srv:
                aport = app_srv.sockets[0].getsockname()[1]
                args = argparse.Namespace(
                    app=f"ws://127.0.0.1:{aport}", clips=[str(wav)], dtmf="", dialogue="",
                    calls_dir=str(tmp_path), prompt_timeout=0.3, tail_timeout=0.3, direction="outbound")
                await fec.run(args)

    asyncio.run(go())
    assert seen["session"]["data"]["direction"] == "outbound"
    assert seen["meta"]["direction"] == "outbound"
    assert seen["binary"] >= 10  # clip frames were sent although no prompt audio ever arrived

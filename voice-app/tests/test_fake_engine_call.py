import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fake_engine_call", Path(__file__).resolve().parents[1] / "scripts" / "fake_engine_call.py")
fec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fec)


def test_silence_frames_count_and_size():
    fs = fec.silence_frames(1200)
    assert len(fs) == 60 and all(len(f) == 640 for f in fs)


def test_clip_frames_pads_last():
    fs = fec.clip_frames(b"\x01" * 700)
    assert len(fs) == 2 and all(len(f) == 640 for f in fs)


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

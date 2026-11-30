from pathlib import Path

import numpy as np
import pytest

from voice_app.audio import FRAME_BYTES, frames, load_wav_16k, rms_dbfs
from voice_app.vad import SileroVad, SpeechEnd, SpeechStart, TurnDetector

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "silero_vad.onnx"
CLIPS = ROOT.parent / "data" / "clips"

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason=f"{MODEL} missing; run `bash scripts/fetch_models.sh`"
)


def run(pcm: bytes, det: TurnDetector):
    events = []
    for i, f in enumerate(frames(pcm)):
        events += [(i, e) for e in det.feed(f)]
    return events


def make_det(**kw):
    return TurnDetector(SileroVad(MODEL), **kw)


def test_clip_speech_starts_and_ends():
    speech = load_wav_16k(CLIPS / "confirm" / "yes-book-it.wav")
    pcm = speech + b"\x00" * (16000 * 2)  # 1 s silence
    ev = [e for _, e in run(pcm, make_det())]
    assert [type(e) for e in ev if not hasattr(e, "ms")] == [SpeechStart, SpeechEnd]
    end = next(e for e in ev if isinstance(e, SpeechEnd))
    voiced = [i for i, f in enumerate(frames(speech)) if rms_dbfs(f) > -60]  # tail decays to -60 dBFS; Silero holds ~0.9 until then
    last_voiced_ms = (voiced[-1] + 1) * 20
    assert abs((end.at_ms - last_voiced_ms) - 600) <= 60


def test_silence_never_starts():
    ev = run(b"\x00" * (16000 * 2 * 3), make_det())
    assert ev == []


def test_short_click_below_min_speech_is_ignored():
    t = np.arange(1600) / 16000
    tone = (0.8 * 32767 * np.sin(2 * np.pi * 1000 * t)).astype("<i2").tobytes()
    ev = run(tone + b"\x00" * (16000 * 2), make_det())
    assert not any(isinstance(e, SpeechStart) for _, e in ev)


def test_pre_roll_is_300ms():
    pcm = load_wav_16k(CLIPS / "confirm" / "yes-book-it.wav") + b"\x00" * 32000
    start = next(e for _, e in run(pcm, make_det()) if isinstance(e, SpeechStart))
    assert len(start.pre_roll) == 9600


def test_reset_clears_state():
    vad = SileroVad(MODEL)
    pcm = np.frombuffer(load_wav_16k(CLIPS / "confirm" / "yes-book-it.wav"), "<i2")
    chunk = (pcm[16000:16512] / 32768).astype(np.float32)
    a = vad.prob(chunk)
    vad.prob(chunk)
    vad.reset()
    assert vad.prob(chunk) == pytest.approx(a)

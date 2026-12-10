from pathlib import Path

import numpy as np

from voice_app import audio
from voice_app.audio import FRAME_BYTES, SAMPLE_RATE

CLIP = Path(__file__).resolve().parents[2] / "data/clips/confirm/yes-book-it.wav"


def test_frames_are_320_bytes_and_padded():
    pcm = b"\x01\x00" * 250  # 500 bytes -> 320 + 180
    out = list(audio.frames(pcm))
    assert SAMPLE_RATE == 8000
    assert FRAME_BYTES == 320
    assert len(out) == 2
    assert all(len(f) == FRAME_BYTES for f in out)
    assert out[1][:180] == pcm[FRAME_BYTES:]
    assert out[1][180:] == b"\x00" * 140


def test_resample_24k_to_8k_length():
    x = np.zeros(2400, dtype=np.int16)
    assert len(audio.resample(x, 24000, SAMPLE_RATE)) == 800


def test_load_clip_is_8k_mono():
    import wave

    with wave.open(str(CLIP)) as w:
        src_frames, src_rate = w.getnframes(), w.getframerate()
    pcm = audio.load_wav(CLIP)
    assert len(pcm) > 0 and len(pcm) % 2 == 0
    assert abs(len(pcm) // 2 - src_frames * SAMPLE_RATE / src_rate) <= 1  # resampled to SAMPLE_RATE


def test_rms_dbfs():
    assert audio.rms_dbfs(b"\x00\x00" * 320) < -90
    full = np.full(320, 32767, dtype="<i2").tobytes()
    assert audio.rms_dbfs(full) > -1

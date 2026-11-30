from pathlib import Path

import numpy as np

from voice_app import audio
from voice_app.config import Settings

CLIP = Path(__file__).resolve().parents[2] / "data/clips/confirm/yes-book-it.wav"


def test_frames_are_640_bytes_and_padded():
    pcm = b"\x01\x00" * 500  # 1000 bytes -> 640 + 360
    out = list(audio.frames(pcm))
    assert audio.FRAME_BYTES == 640
    assert len(out) == 2
    assert all(len(f) == 640 for f in out)
    assert out[1][:360] == pcm[640:]
    assert out[1][360:] == b"\x00" * 280


def test_resample_24k_to_16k_length():
    x = np.zeros(2400, dtype=np.int16)
    assert len(audio.resample(x, 24000, 16000)) == 1600


def test_load_clip_is_16k_mono():
    pcm = audio.load_wav_16k(CLIP)
    assert len(pcm) > 0 and len(pcm) % 2 == 0


def test_rms_dbfs():
    assert audio.rms_dbfs(b"\x00\x00" * 320) < -90
    full = np.full(320, 32767, dtype="<i2").tobytes()
    assert audio.rms_dbfs(full) > -1


def test_settings_defaults(monkeypatch):
    for k in ("DECISION_PROFILE", "DIALOGUE", "PORT"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env(load_dotenv_file=False)
    assert s.decision_profile == "gemini-default"
    assert s.dialogue == "u2_inbound"
    assert s.port == 8100

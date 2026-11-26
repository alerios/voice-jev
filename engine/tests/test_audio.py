import base64
import io
import wave

import numpy as np

from decision_engine.audio import Clip, decode, pad_to, to_wav
from decision_engine.models import AudioIn


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _wav_bytes(samples: np.ndarray, rate: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def test_mulaw_8k_to_16k():
    clip = decode(AudioIn(format="mulaw", sampleRate=8000, data=_b64(b"\xff" * 8000)))
    assert clip.rate == 16000
    assert len(clip.samples) == 16000
    assert np.all(clip.samples == 0)


def test_mulaw_decodes_loud_values():
    # 0x00 is the most negative mu-law code (-32124), 0x80 the most positive (+32124)
    clip = decode(AudioIn(format="mulaw", sampleRate=16000, data=_b64(b"\x00\x80")))
    assert clip.samples[0] == -32124 and clip.samples[1] == 32124


def test_pcm_8k_sine_duration():
    t = np.arange(4000) / 8000
    pcm = (np.sin(2 * np.pi * 440 * t) * 10000).astype("<i2")
    clip = decode(AudioIn(format="pcm_s16le", sampleRate=8000, data=_b64(pcm.tobytes())))
    assert clip.rate == 16000
    assert clip.seconds == 0.5


def test_wav_stereo_44k_to_mono_16k():
    stereo = np.zeros(44100 * 2, dtype=np.int16)
    clip = decode(AudioIn(format="wav", data=_b64(_wav_bytes(stereo, 44100, 2))))
    assert len(clip.samples) == 16000


def test_to_wav_roundtrip():
    data = to_wav(Clip(np.zeros(1600, dtype=np.int16)))
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
        assert w.getnframes() == 1600


def test_pad_to():
    clip = pad_to(Clip(np.ones(4800, dtype=np.int16)), 1.0)
    assert clip.seconds == 1.0
    assert np.all(clip.samples[4800:] == 0)
    assert pad_to(clip, 0.5) is clip

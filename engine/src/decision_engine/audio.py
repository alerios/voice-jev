"""Audio decode and normalisation: everything becomes 16 kHz mono int16."""
from __future__ import annotations

import base64
import io
import wave
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from .models import AudioIn

TARGET_RATE = 16000


@dataclass(frozen=True)
class Clip:
    samples: np.ndarray  # int16, mono
    rate: int = TARGET_RATE

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.rate


def _mulaw_table() -> np.ndarray:
    """ITU-T G.711 mu-law to linear int16 lookup table."""
    codes = ~np.arange(256, dtype=np.int32) & 0xFF
    sign = codes & 0x80
    exponent = (codes >> 4) & 0x07
    mantissa = codes & 0x0F
    magnitude = ((mantissa << 3) + 0x84) << exponent
    linear = magnitude - 0x84
    return np.where(sign != 0, -linear, linear).astype(np.int16)


_MULAW = _mulaw_table()


def _resample(x: np.ndarray, rate: int) -> np.ndarray:
    if rate == TARGET_RATE:
        return x.astype(np.int16)
    g = gcd(TARGET_RATE, rate)
    y = resample_poly(x.astype(np.float64), TARGET_RATE // g, rate // g)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def decode(audio: AudioIn) -> Clip:
    raw = base64.b64decode(audio.data, validate=True)
    if audio.format == "mulaw":
        x, rate = _MULAW[np.frombuffer(raw, dtype=np.uint8)], audio.sampleRate
    elif audio.format == "pcm_s16le":
        x, rate = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2"), audio.sampleRate
    else:
        with wave.open(io.BytesIO(raw)) as w:
            if w.getsampwidth() != 2:
                raise ValueError("only 16-bit PCM WAV is supported")
            channels, rate = w.getnchannels(), w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1)
    return Clip(_resample(np.asarray(x), rate))


def to_wav(clip: Clip) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(clip.rate)
        w.writeframes(clip.samples.astype("<i2").tobytes())
    return buf.getvalue()


def pad_to(clip: Clip, min_seconds: float) -> Clip:
    need = int(round(min_seconds * clip.rate)) - len(clip.samples)
    if need <= 0:
        return clip
    return Clip(np.concatenate([clip.samples, np.zeros(need, dtype=np.int16)]), clip.rate)

"""8 kHz mono s16le helpers. Phone audio is 8 kHz, so the whole app runs at that rate: no per-frame resampling
between the media engine and voice-app. The rate is a module constant, not a setting."""
from __future__ import annotations

import math
import wave
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 8000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2  # 160 samples * 2 bytes = 320


def frames(pcm: bytes) -> Iterator[memoryview | bytes]:
    """FRAME_BYTES-sized frames as zero-copy slices of `pcm`; only a short last frame is copied (zero padded)."""
    view = memoryview(pcm)
    for i in range(0, len(view), FRAME_BYTES):
        f = view[i : i + FRAME_BYTES]
        yield f if len(f) == FRAME_BYTES else bytes(f) + b"\x00" * (FRAME_BYTES - len(f))


def to_int16(b: bytes) -> np.ndarray:
    return np.frombuffer(b[: len(b) - len(b) % 2], dtype="<i2")


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x
    r = Fraction(dst, src)
    y = resample_poly(x.astype(np.float32), r.numerator, r.denominator)
    return np.clip(np.rint(y), -32768, 32767).astype(np.int16)


def load_wav(path: str | Path) -> bytes:
    """Read a WAV file as mono s16le at SAMPLE_RATE (resampled when the file has another rate)."""
    with wave.open(str(path), "rb") as w:
        ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) * 256
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 65536
    else:
        raise ValueError(f"unsupported sample width {width}")
    if ch > 1:
        x = x[: len(x) - len(x) % ch].reshape(-1, ch).mean(axis=1)
    return resample(np.clip(np.rint(x), -32768, 32767).astype(np.int16), rate, SAMPLE_RATE).astype("<i2").tobytes()


def rms_dbfs(frame: bytes) -> float:
    x = to_int16(frame).astype(np.float64)
    if x.size == 0:
        return -120.0
    rms = math.sqrt(float(np.mean(x * x)))
    return max(-120.0, 20 * math.log10(rms / 32768.0)) if rms > 0 else -120.0

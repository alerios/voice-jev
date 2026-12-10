"""Telephony input: an 8 kHz L16 clip declared `sampleRate: 8000` is upsampled to 16 kHz before any provider sees it."""
import asyncio
import base64
import io
import wave

import numpy as np

from decision_engine.models import DecideRequest
from decision_engine.profiles import Profile
from decision_engine.providers.base import Capabilities, CostModel, ProviderResult
from decision_engine.service import decide
from tests.test_models import SPEC_EXAMPLE


class CapturingProvider:
    name = "capture"
    capabilities = Capabilities(native_types=frozenset({"choice", "noul", "score"}), max_questions=10, min_seconds=0.0,
                                max_seconds=30.0, accepts_state=True, self_hosted=True, data_leaves_network=False)
    cost = CostModel()

    def __init__(self):
        self.wavs: list[bytes] = []
        self.seconds: list[float] = []

    async def decide(self, wav, seconds, questions, state):
        self.wavs.append(wav)
        self.seconds.append(seconds)
        return ProviderResult(answers={}, model="capture", vendor_ms=0)


def test_8khz_l16_clip_reaches_the_provider_as_16khz():
    n = 12000  # 1.5 s at 8 kHz
    tone = (np.sin(2 * np.pi * 440 * np.arange(n) / 8000) * 10000).astype("<i2")
    body = {**SPEC_EXAMPLE, "audio": {"format": "pcm_s16le", "sampleRate": 8000,
                                      "data": base64.b64encode(tone.tobytes()).decode()}}
    provider = CapturingProvider()
    asyncio.run(decide(DecideRequest.model_validate(body), Profile(name="p", provider="mock"), provider))

    with wave.open(io.BytesIO(provider.wavs[0])) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
        assert w.getnframes() == 24000  # 1.5 s at 16 kHz: upsampled, same duration
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    assert provider.seconds[0] == 1.5
    # the tone survives the upsampling (same amplitude, 440 Hz peak at the new rate)
    assert 0.9 * 10000 / np.sqrt(2) < np.sqrt(np.mean(x[2000:-2000] ** 2)) < 1.1 * 10000 / np.sqrt(2)
    peak_hz = np.argmax(np.abs(np.fft.rfft(x))) * 16000 / len(x)
    assert abs(peak_hz - 440) < 2

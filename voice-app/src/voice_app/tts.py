"""TTS clients: Gemini, a mock tone generator, and a (voice, text) cache. Output is 16 kHz s16le mono."""
from __future__ import annotations

import base64
from typing import Protocol

import httpx
import numpy as np

from voice_app.audio import resample, to_int16
from voice_app.config import Settings

BASE = "https://generativelanguage.googleapis.com/v1beta/models"
OUT_RATE = 16000
GEMINI_RATE = 24000


class TtsClient(Protocol):
    async def synth(self, text: str, voice: str) -> bytes: ...


class GeminiTts:
    def __init__(self, api_key: str, model: str, http: httpx.AsyncClient):
        self._key, self._model, self._http = api_key, model, http

    async def synth(self, text: str, voice: str) -> bytes:
        body = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        }
        r = await self._http.post(
            f"{BASE}/{self._model}:generateContent", json=body, headers={"x-goog-api-key": self._key}
        )
        if r.status_code != 200:
            raise RuntimeError(f"Gemini TTS failed: HTTP {r.status_code}")
        data = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
        pcm = to_int16(base64.b64decode(data))
        return resample(pcm, GEMINI_RATE, OUT_RATE).astype("<i2").tobytes()


class MockTts:
    def __init__(self, ms_per_char: int = 60):
        self._ms = ms_per_char

    async def synth(self, text: str, voice: str) -> bytes:
        n = OUT_RATE * self._ms * len(text) // 1000
        t = np.arange(n) / OUT_RATE
        return (np.sin(2 * np.pi * 440 * t) * 3000).astype("<i2").tobytes()


class CachedTts:
    def __init__(self, inner: TtsClient):
        self._inner = inner
        self._cache: dict[tuple[str, str], bytes] = {}

    async def synth(self, text: str, voice: str) -> bytes:
        k = (voice, text)
        if k not in self._cache:
            self._cache[k] = await self._inner.synth(text, voice)
        return self._cache[k]


def make_tts(settings: Settings) -> TtsClient:
    if settings.tts_provider == "mock":
        return CachedTts(MockTts())
    http = httpx.AsyncClient(timeout=30)
    return CachedTts(GeminiTts(settings.gemini_api_key, settings.tts_model, http))

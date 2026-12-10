"""TTS clients: Gemini, Cloudflare Workers AI (Deepgram Aura), a mock tone generator, and a (voice, text) cache. Output is s16le mono at SAMPLE_RATE (8 kHz)."""
from __future__ import annotations

import asyncio
import base64
import logging
import struct
from typing import Protocol

import httpx
import numpy as np

from voice_app.audio import SAMPLE_RATE, resample, to_int16
from voice_app.config import CLOUDFLARE_DEFAULT_VOICE, Settings

log = logging.getLogger(__name__)
BASE = "https://generativelanguage.googleapis.com/v1beta/models"
OUT_RATE = SAMPLE_RATE
GEMINI_RATE = 24000


class TtsClient(Protocol):
    async def synth(self, text: str, voice: str) -> bytes: ...


class GeminiTts:
    def __init__(self, api_key: str, model: str, http: httpx.AsyncClient):
        self._key, self._model, self._http = api_key, model, http

    async def _post(self, text: str, voice: str) -> httpx.Response:
        body = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        }
        return await self._http.post(
            f"{BASE}/{self._model}:generateContent", json=body, headers={"x-goog-api-key": self._key}
        )

    @staticmethod
    def _text_only_400(r: httpx.Response) -> bool:
        """Short texts sometimes make the preview model answer with text: HTTP 400 'should only be used for TTS'."""
        if r.status_code != 400:
            return False
        try:
            msg = str(r.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            return False
        return "should only be used for tts" in msg.lower()

    async def synth(self, text: str, voice: str) -> bytes:
        r = await self._post(text, voice)
        if self._text_only_400(r):
            r = await self._post(f"Say clearly: {text}", voice)  # style instruction, not spoken aloud
        if r.status_code != 200:
            raise RuntimeError(f"Gemini TTS failed: HTTP {r.status_code}")
        j = r.json()
        try:
            data = j["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
            raw = base64.b64decode(data)
        except (KeyError, IndexError, TypeError, ValueError):
            reason = None
            if isinstance(j, dict):
                reason = (j.get("promptFeedback") or {}).get("blockReason")
                if not reason:
                    try:
                        reason = j["candidates"][0].get("finishReason")
                    except (KeyError, IndexError, TypeError, AttributeError):
                        pass
            raise RuntimeError(f"Gemini TTS returned no audio (blockReason={reason})") from None
        pcm = to_int16(raw[: len(raw) - len(raw) % 2])
        return resample(pcm, GEMINI_RATE, OUT_RATE).astype("<i2").tobytes()


_BOGUS_SIZES = (0, 0x7FFFFFFF, 0xFFFFFFFF)


def _wav_pcm(raw: bytes) -> tuple[bytes, int]:
    """(pcm bytes, sample rate) from a mono s16le WAV. Key-free, body-free errors.

    Aura streams with bogus data sizes (0x7fffffff), in which case everything after the header is PCM; a plausible
    declared size clamps the PCM so trailing chunks (LIST) are not read as audio."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise RuntimeError("Cloudflare TTS response is not a WAV")
    pos, rate = 12, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = pos + 8
        if cid == b"fmt " and body + 16 <= len(raw):
            fmt, ch, rate, _, _, bits = struct.unpack("<HHIIHH", raw[body : body + 16])
            if (fmt, ch, bits) != (1, 1, 16):
                raise RuntimeError(f"Cloudflare TTS unsupported WAV format (fmt={fmt}, channels={ch}, bits={bits})")
        elif cid == b"data":
            if not rate:
                break
            rest = raw[body:]
            pcm = rest[:size] if size not in _BOGUS_SIZES and size <= len(rest) else rest
            pcm = pcm[: len(pcm) - len(pcm) % 2]
            if not pcm:
                raise RuntimeError("Cloudflare TTS returned no audio")
            return pcm, rate
        pos = body + size + (size & 1)
    raise RuntimeError("Cloudflare TTS response is not a WAV")


class CloudflareTts:
    """Workers AI `@cf/deepgram/aura-1`: JSON request, WAV (linear16) response. Token only in the Authorization header."""

    def __init__(self, account_id: str, api_token: str, model: str, http: httpx.AsyncClient):
        self._acct, self._token, self._model, self._http = account_id, api_token, model, http

    async def synth(self, text: str, voice: str) -> bytes:
        if not voice or voice.lower() == "kore":  # Gemini's default voice name is not an Aura speaker
            voice = CLOUDFLARE_DEFAULT_VOICE
        body = {"text": text, "speaker": voice, "encoding": "linear16", "container": "wav", "sample_rate": OUT_RATE}
        r = await self._http.post(
            f"https://api.cloudflare.com/client/v4/accounts/{self._acct}/ai/run/{self._model}",
            json=body, headers={"Authorization": f"Bearer {self._token}"},
        )
        if r.status_code != 200:
            raise RuntimeError(f"Cloudflare TTS failed: HTTP {r.status_code}")
        raw, rate = _wav_pcm(r.content)
        pcm = to_int16(raw)
        return resample(pcm, rate, OUT_RATE).astype("<i2").tobytes()


class MockTts:
    def __init__(self, ms_per_char: int = 60):
        self._ms = ms_per_char

    async def synth(self, text: str, voice: str) -> bytes:
        n = OUT_RATE * self._ms * len(text) // 1000
        t = np.arange(n) / OUT_RATE
        return (np.sin(2 * np.pi * 440 * t) * 3000).astype("<i2").tobytes()


class CachedTts:
    def __init__(self, inner: TtsClient, metrics=None):
        self._inner = inner
        self.metrics = metrics
        self._cache: dict[tuple[str, str], bytes] = {}
        self._inflight: dict[tuple[str, str], asyncio.Task[bytes]] = {}

    async def synth(self, text: str, voice: str) -> bytes:
        k = (voice, text)
        if self.metrics is not None:
            self.metrics.inc("voiceapp_tts_requests_total")
        if k in self._cache:
            if self.metrics is not None:
                self.metrics.inc("voiceapp_tts_cache_hits_total")
            return self._cache[k]
        task = self._inflight.get(k)
        if task is None:
            task = asyncio.ensure_future(self._inner.synth(text, voice))
            self._inflight[k] = task
            task.add_done_callback(lambda t, k=k: self._done(k, t))
        return await asyncio.shield(task)

    def _done(self, k: tuple[str, str], t: asyncio.Task[bytes]) -> None:
        self._inflight.pop(k, None)
        if not t.cancelled() and t.exception() is None:
            self._cache[k] = t.result()


async def warm(tts, voice: str, prompts: list[str], concurrency: int = 3) -> tuple[int, int]:
    """Synthesize each prompt once with bounded concurrency. Failures are logged (type only) and skipped."""
    sem = asyncio.Semaphore(concurrency)
    results = {"ok": 0, "failed": 0}

    async def one(text: str) -> None:
        async with sem:
            try:
                await tts.synth(text, voice)
                results["ok"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as e:
                results["failed"] += 1
                log.warning("TTS warm-up failed for a prompt: %s", type(e).__name__)

    await asyncio.gather(*(one(p) for p in prompts))
    return results["ok"], results["failed"]


def make_tts(settings: Settings, http: httpx.AsyncClient | None = None) -> TtsClient:
    """Pass `http` to own and close the client yourself; otherwise one is created and never closed."""
    if settings.tts_provider == "mock":
        return CachedTts(MockTts())
    http = http or httpx.AsyncClient(timeout=settings.tts_timeout_s if settings.tts_provider == "cloudflare" else 30)
    if settings.tts_provider == "cloudflare":
        return CachedTts(CloudflareTts(settings.cloudflare_account_id, settings.cloudflare_api_token, settings.tts_model, http))
    return CachedTts(GeminiTts(settings.gemini_api_key, settings.tts_model, http))

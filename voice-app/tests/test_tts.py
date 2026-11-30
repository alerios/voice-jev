import base64
import json
import logging

import httpx
import numpy as np
import respx

from voice_app.config import Settings
from voice_app.tts import CachedTts, GeminiTts, MockTts, make_tts

KEY = "sekret-key-123"
MODEL = "gemini-x-tts"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def _resp(pcm: bytes):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [
        {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}]})


@respx.mock
async def test_gemini_request_shape():
    route = respx.post(URL).mock(return_value=_resp(b"\x00\x00" * 240))
    async with httpx.AsyncClient() as http:
        await GeminiTts(KEY, MODEL, http).synth("hola", "Kore")
    req = route.calls.last.request
    assert req.headers["x-goog-api-key"] == KEY
    assert json.loads(req.content) == {
        "contents": [{"parts": [{"text": "hola"}]}],
        "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}},
    }


@respx.mock
async def test_gemini_24k_is_resampled_to_16k():
    respx.post(URL).mock(return_value=_resp(b"\x00\x00" * 12000))  # 0.5 s @ 24k
    async with httpx.AsyncClient() as http:
        out = await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
    assert len(out) == 16000


async def test_cache_calls_inner_once():
    class Inner:
        n = 0

        async def synth(self, text, voice):
            self.n += 1
            return b"ab"

    inner = Inner()
    c = CachedTts(inner)
    assert await c.synth("a", "v") == await c.synth("a", "v") == b"ab"
    await c.synth("a", "w")
    assert inner.n == 2


@respx.mock
async def test_key_not_in_logs(caplog):
    caplog.set_level(logging.DEBUG)
    respx.post(URL).mock(return_value=httpx.Response(500, text="boom"))
    async with httpx.AsyncClient() as http:
        try:
            await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
        except Exception as e:
            assert KEY not in str(e)
    assert KEY not in caplog.text


async def test_mock_tone_and_factory():
    pcm = await MockTts(ms_per_char=10).synth("abcde", "v")
    assert len(pcm) == 16000 * 50 // 1000 * 2
    assert np.abs(np.frombuffer(pcm, "<i2")).max() > 0
    assert isinstance(make_tts(Settings(tts_provider="mock")), CachedTts)

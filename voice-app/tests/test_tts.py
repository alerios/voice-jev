import base64
import asyncio
import json
import logging

import httpx
import numpy as np
import pytest
import respx

from voice_app.audio import SAMPLE_RATE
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
async def test_gemini_24k_is_resampled_to_8k():
    respx.post(URL).mock(return_value=_resp(b"\x00\x00" * 12000))  # 0.5 s @ 24k
    async with httpx.AsyncClient() as http:
        out = await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
    assert len(out) == SAMPLE_RATE  # 0.5 s of s16le at SAMPLE_RATE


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
        with pytest.raises(RuntimeError) as ei:
            await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
    assert KEY not in str(ei.value)
    assert KEY not in caplog.text


async def test_mock_tone_and_factory():
    pcm = await MockTts(ms_per_char=10).synth("abcde", "v")
    assert len(pcm) == SAMPLE_RATE * 50 // 1000 * 2
    assert np.abs(np.frombuffer(pcm, "<i2")).max() > 0
    assert isinstance(make_tts(Settings(tts_provider="mock")), CachedTts)


@respx.mock
@pytest.mark.parametrize("body,expect", [
    ({"candidates": []}, "blockReason=None"),
    ({"promptFeedback": {"blockReason": "SAFETY"}}, "blockReason=SAFETY"),
    ({"candidates": [{"finishReason": "OTHER", "content": {"parts": []}}]}, "blockReason=OTHER"),
])
async def test_no_audio_raises_runtime_error(body, expect):
    respx.post(URL).mock(return_value=httpx.Response(200, json=body))
    async with httpx.AsyncClient() as http:
        with pytest.raises(RuntimeError, match="no audio") as ei:
            await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
    assert expect in str(ei.value) and KEY not in str(ei.value)


@respx.mock
async def test_odd_byte_pcm_is_trimmed():
    respx.post(URL).mock(return_value=_resp(b"\x00\x00" * 240 + b"\x01"))
    async with httpx.AsyncClient() as http:
        out = await GeminiTts(KEY, MODEL, http).synth("x", "Kore")
    assert len(out) == 160  # 240 samples @24k = 10 ms = 80 samples @8k; the odd byte is dropped


async def test_cache_concurrent_calls_inner_once():
    class Inner:
        n = 0

        async def synth(self, text, voice):
            self.n += 1
            await asyncio.sleep(0.01)
            return b"ab"

    inner = Inner()
    c = CachedTts(inner)
    res = await asyncio.gather(*[c.synth("a", "v") for _ in range(5)])
    assert res == [b"ab"] * 5 and inner.n == 1


async def test_cache_failure_not_cached():
    class Inner:
        n = 0

        async def synth(self, text, voice):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("boom")
            return b"ok"

    inner = Inner()
    c = CachedTts(inner)
    with pytest.raises(RuntimeError):
        await c.synth("a", "v")
    assert await c.synth("a", "v") == b"ok" and inner.n == 2


_TEXT_ONLY = {"error": {"code": 400, "message": "Model tried to generate text, but it should only be used for TTS.",
                        "status": "INVALID_ARGUMENT"}}


def _text(call) -> str:
    return json.loads(call.request.content)["contents"][0]["parts"][0]["text"]


@respx.mock
async def test_gemini_text_only_400_retries_once_with_prefix():
    route = respx.post(URL).mock(side_effect=[httpx.Response(400, json=_TEXT_ONLY), _resp(b"\x00\x00" * 240)])
    async with httpx.AsyncClient() as http:
        pcm = await GeminiTts(KEY, MODEL, http).synth("Sorry, I didn't catch that.", "Kore")
    assert len(pcm) > 0 and route.call_count == 2
    assert _text(route.calls[0]) == "Sorry, I didn't catch that."
    assert _text(route.calls[1]).startswith("Say clearly: ")


@respx.mock
async def test_gemini_other_400_does_not_retry():
    route = respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {"message": "API key not valid"}}))
    async with httpx.AsyncClient() as http:
        with pytest.raises(RuntimeError, match="HTTP 400"):
            await GeminiTts(KEY, MODEL, http).synth("hi", "Kore")
    assert route.call_count == 1


@respx.mock
async def test_gemini_two_text_only_400s_raise_key_free():
    route = respx.post(URL).mock(return_value=httpx.Response(400, json=_TEXT_ONLY))
    async with httpx.AsyncClient() as http:
        with pytest.raises(RuntimeError) as ei:
            await GeminiTts(KEY, MODEL, http).synth("hi", "Kore")
    assert route.call_count == 2 and KEY not in str(ei.value)


# ---- Cloudflare Workers AI (Deepgram Aura) ----
import struct

from voice_app.tts import CloudflareTts

CF_ACCT, CF_TOKEN, CF_MODEL = "acct123", "cf-sekret-token", "@cf/deepgram/aura-1"
CF_URL = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCT}/ai/run/{CF_MODEL}"


def _wav(pcm: bytes, rate: int = SAMPLE_RATE, bogus_sizes: bool = True) -> bytes:
    size = 0x7FFFFFFF if bogus_sizes else len(pcm)
    hdr = (b"RIFF" + struct.pack("<I", size) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
           + b"data" + struct.pack("<I", size))
    return hdr + pcm


@respx.mock
async def test_cloudflare_request_shape():
    route = respx.post(CF_URL).mock(return_value=httpx.Response(200, content=_wav(b"\x01\x00" * 160)))
    async with httpx.AsyncClient() as http:
        await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("hola", "luna")
    req = route.calls.last.request
    assert req.headers["authorization"] == f"Bearer {CF_TOKEN}"
    assert CF_TOKEN not in str(req.url)
    assert json.loads(req.content) == {"text": "hola", "speaker": "luna", "encoding": "linear16",
                                       "container": "wav", "sample_rate": 8000}


@respx.mock
async def test_cloudflare_wav_with_streaming_header_parsed():
    pcm = (np.arange(8000) % 100).astype("<i2").tobytes()
    respx.post(CF_URL).mock(return_value=httpx.Response(200, content=_wav(pcm)))
    async with httpx.AsyncClient() as http:
        out = await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", "asteria")
    assert out == pcm


@respx.mock
async def test_cloudflare_other_rate_resampled_and_odd_byte_trimmed():
    respx.post(CF_URL).mock(return_value=httpx.Response(200, content=_wav(b"\x00\x00" * 12000 + b"\x07", rate=24000)))
    async with httpx.AsyncClient() as http:
        out = await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", "asteria")
    assert len(out) == SAMPLE_RATE  # 0.5 s of s16le at SAMPLE_RATE


@respx.mock
@pytest.mark.parametrize("voice", ["Kore", "", "kore"])
async def test_cloudflare_gemini_default_voice_not_sent(voice):
    route = respx.post(CF_URL).mock(return_value=httpx.Response(200, content=_wav(b"\x00\x00" * 160)))
    async with httpx.AsyncClient() as http:
        await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", voice)
    assert json.loads(route.calls.last.request.content)["speaker"] == "asteria"


@respx.mock
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_cloudflare_errors_are_key_free(status, caplog):
    caplog.set_level(logging.DEBUG)
    respx.post(CF_URL).mock(return_value=httpx.Response(status, text=f"bad {CF_TOKEN}"))
    async with httpx.AsyncClient() as http:
        with pytest.raises(RuntimeError) as ei:
            await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", "asteria")
    assert str(status) in str(ei.value)
    assert CF_TOKEN not in str(ei.value) and CF_TOKEN not in caplog.text and CF_ACCT not in str(ei.value)


@respx.mock
async def test_cloudflare_non_audio_body_is_error():
    respx.post(CF_URL).mock(return_value=httpx.Response(200, content=b'{"success":false}'))
    async with httpx.AsyncClient() as http:
        with pytest.raises(RuntimeError, match="not a WAV"):
            await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", "asteria")


def test_cloudflare_settings_and_factory(monkeypatch):
    for k in ("TTS_PROVIDER", "TTS_MODEL", "TTS_VOICE", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TTS_PROVIDER", "cloudflare")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", CF_ACCT)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", CF_TOKEN)
    s = Settings.from_env(load_dotenv_file=False)
    assert (s.tts_model, s.tts_voice) == (CF_MODEL, "asteria")
    assert CF_TOKEN not in repr(s) and CF_ACCT not in repr(s)
    t = make_tts(s)
    assert isinstance(t, CachedTts) and isinstance(t._inner, CloudflareTts)
    monkeypatch.setenv("TTS_VOICE", "Kore")
    assert Settings.from_env(load_dotenv_file=False).tts_voice == "asteria"
    monkeypatch.setenv("TTS_VOICE", "luna")
    assert Settings.from_env(load_dotenv_file=False).tts_voice == "luna"
    monkeypatch.setenv("TTS_PROVIDER", "gemini")
    monkeypatch.delenv("TTS_VOICE")
    g = Settings.from_env(load_dotenv_file=False)
    assert (g.tts_model, g.tts_voice) == ("gemini-2.5-flash-preview-tts", "Kore")


def _fmt(fmt=1, ch=1, rate=SAMPLE_RATE, bits=16):
    return b"fmt " + struct.pack("<IHHIIHH", 16, fmt, ch, rate, rate * ch * bits // 8, ch * bits // 8, bits)


def _riff(*chunks: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", 0x7FFFFFFF) + b"WAVE" + b"".join(chunks)


def _data(pcm: bytes, size: int | None = None) -> bytes:
    return b"data" + struct.pack("<I", len(pcm) if size is None else size) + pcm


async def _cf(body: bytes) -> bytes:
    respx.post(CF_URL).mock(return_value=httpx.Response(200, content=body))
    async with httpx.AsyncClient() as http:
        return await CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http).synth("x", "asteria")


PCM = (np.arange(400) % 50 + 1).astype("<i2").tobytes()


@respx.mock
@pytest.mark.parametrize("size", [0, 0x7FFFFFFF, 0xFFFFFFFF])
async def test_cloudflare_bogus_data_sizes_take_everything(size):
    assert await _cf(_riff(_fmt(), _data(PCM, size))) == PCM


@respx.mock
async def test_cloudflare_valid_size_clamps_trailing_list_chunk():
    assert await _cf(_riff(_fmt(), _data(PCM), b"LIST" + struct.pack("<I", 8) + b"INFOnoise")) == PCM


@respx.mock
async def test_cloudflare_list_chunk_before_data():
    assert await _cf(_riff(_fmt(), b"LIST" + struct.pack("<I", 5) + b"abcde\x00", _data(PCM))) == PCM


@respx.mock
async def test_cloudflare_truncated_data_chunk_taken_and_even():
    out = await _cf(_riff(_fmt(), _data(PCM + b"\x09", size=len(PCM) + 1000)))
    assert out == PCM


@respx.mock
@pytest.mark.parametrize("kw,msg", [
    ({"ch": 2}, "fmt=1, channels=2, bits=16"),
    ({"bits": 8}, "fmt=1, channels=1, bits=8"),
    ({"fmt": 3}, "fmt=3, channels=1, bits=16"),
])
async def test_cloudflare_unsupported_format(kw, msg):
    with pytest.raises(RuntimeError, match="unsupported WAV format") as ei:
        await _cf(_riff(_fmt(**kw), _data(PCM)))
    assert msg in str(ei.value)


@respx.mock
@pytest.mark.parametrize("body", [b"ID3\x03\x00secretbodytext", b'{"errors":[{"message":"secretbodytext"}]}', b"", b"RIFF"])
async def test_cloudflare_not_a_wav_does_not_echo_body(body):
    with pytest.raises(RuntimeError, match="not a WAV") as ei:
        await _cf(body)
    assert "secretbodytext" not in str(ei.value) and CF_TOKEN not in str(ei.value)


@respx.mock
async def test_cloudflare_empty_data_chunk_is_no_audio():
    with pytest.raises(RuntimeError, match="returned no audio"):
        await _cf(_riff(_fmt(), _data(b"", 0)))


@respx.mock
async def test_cloudflare_missing_data_chunk_is_not_a_wav():
    with pytest.raises(RuntimeError, match="not a WAV"):
        await _cf(_riff(_fmt()))


async def test_make_tts_cloudflare_uses_timeout():
    s = Settings(tts_provider="cloudflare", cloudflare_account_id=CF_ACCT, cloudflare_api_token=CF_TOKEN,
                 tts_model=CF_MODEL, tts_timeout_s=3.0)
    t = make_tts(s)
    assert t._inner._http.timeout.read == 3.0
    await t._inner._http.aclose()


@respx.mock
async def test_cloudflare_warm_is_non_fatal(caplog):
    from voice_app.tts import warm
    respx.post(CF_URL).mock(return_value=httpx.Response(500, text="x"))
    async with httpx.AsyncClient() as http:
        t = CachedTts(CloudflareTts(CF_ACCT, CF_TOKEN, CF_MODEL, http))
        assert await warm(t, "asteria", ["a", "b"]) == (0, 2)
    assert CF_TOKEN not in caplog.text

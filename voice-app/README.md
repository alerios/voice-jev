# voice-app

Direct app for the AI-Native Media Engine (U2 inbound dialogue). It speaks the jambonz app-socket protocol
(`/app`), serves the `listen` media websocket (`/media/{token}`), plays TTS prompts (Gemini), detects turns with
Silero VAD, sends the caller audio to the Decision Engine and runs a scripted dialogue (`src/voice_app/dialogues/`).
No STT and no LLM in this service.

## Run

```bash
# Decision Engine (profile gemini-default in engine/profiles.yaml)
cd engine && uv run uvicorn --factory decision_engine.api:app --port 8088

# voice-app (GEMINI_API_KEY is read from the repo-root .env, never commit it)
cd voice-app
TTS_PROVIDER=gemini DECISION_PROFILE=gemini-default DIALOGUE=confirm_only PUBLIC_WS_BASE=ws://localhost:8100 \
  uv run uvicorn --factory voice_app.app:create_app --port 8100
```

Settings: `DECISION_PROFILE`, `DECISION_ENGINE_URL`, `TTS_PROVIDER` (gemini|mock), `TTS_VOICE`, `DIALOGUE`,
`PUBLIC_WS_BASE`, `CALLS_DIR` (per-call JSON logs, default `calls/`, gitignored).

## Commands

```bash
uv run pytest                                   # unit and protocol tests
uv run python scripts/fake_engine_call.py --app ws://localhost:8100/app \
  --clips ../data/clips/confirm/yes-book-it.wav [--clips ...] [--dtmf 2] [--dialogue confirm_only] [--calls-dir calls]
```

`fake_engine_call.py` plays a call the way the media engine does (app socket, listen ack, media socket, real-time
20 ms frames, DTMF) and prints each prompt's duration, the decision events from the call log and the close code.

## Live check results (2026-11-30, Gemini decision + Gemini TTS, dialogue `confirm_only`)

TTS first audio is given two ways. "From turn start" is time from the media socket connect (first prompt) to its first
audio frame. "From clip end" is time from the last speech frame of the caller's clip to the first frame of the reply,
so it includes the VAD silence, the decision and the TTS.

| Clip | Close | Decision answers | Speech end to decision | Engine | First audio from turn start (prompt 1) | First audio from clip end (reply) | Final reason |
|---|---|---|---|---|---|---|---|
| yes-book-it | 1000 | confirm=yes (p=0.994) | 943 ms | 924 ms | 3.28 s (uncached) | 4.09 s | booked |
| angry-wants-human | 1000 | wants_human noul=0.938 (confirm=no 0.61) | 836 ms | 821 ms | 0.001 s (cached) | 4.40 s | transfer |
| different-day | 1000 | confirm=change (p=0.761) | 805-908 ms | 777-893 ms | 0.001 s (cached) | 1.9-2.2 s | transfer (see notes) |

Acceptance 2026-11-30: yes-book-it PASS; angry-wants-human PASS; different-day FAIL (decision `change` p=0.76 is below the 0.80 threshold, so the dialogue re-asked, and the re-ask TTS call returned HTTP 400, ending in transfer instead of asking for another time); first TTS audio within 1.5 s: FAIL for uncached prompts (about 3 s, Gemini TTS is not streamed); met only for cached prompts.

Notes:
- The decision engine classified the clips as intended (yes, wants_human, change), but only the first two led to the
  expected call outcome. Speech end to decision is about 0.8-0.9 s.
- Gemini TTS (`generateContent`) is not streamed, so the whole utterance is synthesised (about 3 s) before the first
  frame. Cached prompts start at once.
- different-day: the re-ask text "Sorry, I didn't catch that." made Gemini TTS return HTTP 400 ("Model tried to
  generate text, but it should only be used for TTS"), reproduced on both attempts; the call fell back to transfer.
  Afterwards the free-tier TTS quota (10 requests/day) was exhausted (HTTP 429).
- `GeminiTts` now retries such a 400 once with a `Say clearly: ` prefix. This retry is UNVERIFIED live (quota exhausted).

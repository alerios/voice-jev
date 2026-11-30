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

| Clip | Close | Decision answers | speech end to decision | engine | TTS first audio, uncached | TTS first audio, cached | Final reason |
|---|---|---|---|---|---|---|---|
| yes-book-it | 1000 | confirm=yes (p=0.994) | 943 ms | 924 ms | 3.28 s (prompt 1, from call start); 4.09 s (reply, from clip end) | - | booked |
| angry-wants-human | 1000 | wants_human noul=0.938 (confirm=no 0.61) | 836 ms | 821 ms | 4.40 s (reply, from clip end) | 0.001 s (prompt 1) | transfer |
| different-day | 1000 | confirm=change (p=0.761) | 805-908 ms | 777-893 ms | - | 0.001 s (prompt 1); 1.9-2.2 s (reply, from clip end) | transfer (see notes) |

Notes:
- Decisions are right for all three clips. Speech end to decision is about 0.8-0.9 s.
- The 1.5 s first-audio target is NOT met when the prompt is not cached: Gemini TTS (`generateContent`) is not
  streamed, so the whole utterance is synthesised (about 3 s) before the first frame. Cached prompts start at once.
  Reply latency from the end of the caller's clip is decision (about 0.9 s) plus TTS (up to about 3 s) plus VAD silence.
- different-day: `change` scored p=0.76, below the confidence threshold, so the dialogue re-asked ("Sorry, I
  didn't catch that. ...") and Gemini TTS returned HTTP 400 for the short text "Sorry, I didn't catch that."
  ("Model tried to generate text, but it should only be used for TTS"), so the call fell back to transfer. Reproduced
  on both attempts. Afterwards the free-tier TTS quota (10 requests/day) was exhausted (HTTP 429).

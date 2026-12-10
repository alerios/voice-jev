# voice-app

Direct app for the AI-Native Media Engine (U2 inbound dialogue). It is a call app: it speaks media-engine's call-app API
on its app socket (`/app`), serves the `listen` media websocket (`/media/{token}`), plays TTS prompts (Gemini), detects turns with
Silero VAD, sends the caller audio to the Decision Engine and runs a scripted dialogue (`src/voice_app/dialogues/`).
No STT and no LLM in this service.

## Run

```bash
# Decision Engine (profile gemini-default in engine/profiles.yaml)
cd engine && uv run uvicorn --factory decision_engine.api:app --port 8088

# voice-app (GEMINI_API_KEY is read from the repo-root .env, never commit it)
cd voice-app
bash scripts/fetch_models.sh   # required once: Silero VAD model (tests and app fail without it)
TTS_PROVIDER=gemini DECISION_PROFILE=gemini-default DIALOGUE=confirm_only PUBLIC_WS_BASE=ws://localhost:8100 \
  uv run uvicorn --factory voice_app.app:create_app --host 127.0.0.1 --port 8100 --ws-max-size 1048576
```

### Multi-process mode (W workers)

```bash
cd voice-app && uv run python -m voice_app.serve   # same env / .env as above
```

`python -m voice_app.serve` starts `WORKERS` processes (default: number of cores). Every worker serves the whole app on
`PORT` (8100), shared through `SO_REUSEPORT` so the kernel spreads `/app` connections; worker k also serves the same app
on its own media port `MEDIA_PORT_BASE + k` (default 8200+k), and puts that port in the `listen` URL it returns, so a
call's `/media/{token}` socket reaches the worker that owns its `/app` session. `PUBLIC_WS_BASE` keeps its scheme and host;
only the port is replaced per worker. `BIND_HOST` (default `127.0.0.1`) is the address all ports bind to. `TTS_WARM=1`
warms every worker, staggered 2 s apart (`TTS_WARM_DELAY_S` is set by the launcher to `k * 2`).

Each process runs one batched VAD (`vad_batch.py`): a dedicated thread does one Silero ONNX run per 32 ms tick over all
calls (`voiceapp_vad_batches_total`, `voiceapp_vad_chunks_total`, `voiceapp_vad_errors_total`), and one 20 ms playout
clock (`playout.py`) paces every call's TTS audio.

`/metrics` is per process: scrape each worker on `8200+k` (the shared 8100 answers from a random worker). If any worker
exits the launcher stops the others and exits 1; SIGTERM/SIGINT stops all workers and exits 0. The single-process
`uvicorn --factory voice_app.app:create_app --port 8100` command above still works unchanged.

Settings: `DECISION_PROFILE`, `DECISION_ENGINE_URL`, `TTS_PROVIDER` (gemini|cloudflare|mock), `TTS_VOICE`, `DIALOGUE`,
`DIALOGUE_OUTBOUND` (dialogue for calls whose session:new has `direction: "outbound"`, default `outbound_amd`; `outbound_amd_hold` is the AMD-only load-test variant: one decision per call, then a person is held 240 s
with no decisions),
`PUBLIC_WS_BASE`, `CALLS_DIR` (per-call JSON logs, default `calls/`, gitignored), `TTS_TIMEOUT_S` (TTS HTTP timeout,
default 8). The app also closes with 1009 any media frame over 1 MiB or /app message over 256 KiB; keep
`--ws-max-size 1048576` (1 MiB) on uvicorn so oversized frames are rejected before buffering. With engine VAD each
utterance arrives as one binary message (16 KB per second of audio, up to 480 KB for 30 s), so a smaller limit
(for example 64 KiB) closes the call on any answer longer than about 2 s. `python -m voice_app.serve` sets 1 MiB itself.

Load readiness:
- `TTS_WARM=1` synthesizes every static dialogue prompt (no `{slot}` placeholder, plus the runner's fixed re-prompt,
  transfer and goodbye lines) once at start-up, in a background task (3 in flight). `/healthz` is up immediately;
  failures are logged without detail and are non-fatal. `voiceapp_tts_warm_done` is 1 when finished (or when warm-up is off).
- Transfer webhook (optional, off unless `TRANSFER_WEBHOOK_URL` and `TRANSFER_WEBHOOK_TOKEN` are both set): on a dialogue
  transfer, POST the URL template (`{id}` is replaced by the URL-quoted value of the `TRANSFER_WEBHOOK_ID_HEADER` header,
  default `X-Anchor-Id`, read case-insensitively from `session:new` `data.sip.headers`) with `TRANSFER_WEBHOOK_BODY`
  (default `{"reason":"{reason}"}`, `{reason}` JSON-escaped; the template must parse as
  JSON once substituted, checked at start-up) and `Authorization: Bearer <token>`, then keep the stream open until the call
  ends. No id header, no URL or no token: hang up, as before. A refused POST (non-202) or one that never left (connect
  error) falls back to `hangup`; an ambiguous outcome (a 5 s timeout or a read/protocol error after sending) is retried
  twice with the same `Idempotency-Key`, a 5xx on the retry counts as refused (hang-up fallback), and if it stays
  ambiguous (or the retry gets a 409) the stream is kept open for at most `TRANSFER_WEBHOOK_UNKNOWN_MAX_WAIT_S` (default
  60 s), then falls back to hangup; an accepted transfer waits for the call end under `TRANSFER_WEBHOOK_MAX_WAIT_S`
  (default 3600 s; the call then ends as `transfer_timeout`). Trust: the id comes from `session:new` `sip.headers`, so the
  app must sit behind an engine that only forwards that header from trusted sources. The token is never logged; use an
  `https://` URL (an `http://` URL to a non-loopback host logs a start-up warning: the token would travel in clear).
- OpenAPI: `voice-app/docs/api/openapi.json` documents the HTTP routes (`/healthz`, `/metrics`); the websocket
  endpoints are not part of OpenAPI. Regeneration command in `AGENTS.md`.
- `DECIDE_MAX_INFLIGHT` (default 10) caps concurrent decision-engine requests; the wait counts toward the turn's
  `speechEndToDecisionMs`. One shared HTTP client is used.
- `GET /metrics` (Prometheus text): `voiceapp_active_calls`, `voiceapp_calls_total{reason}`,
  `voiceapp_decisions_total{source}`, `voiceapp_decide_ms` histogram (le 100/250/500/1000/2000/+Inf),
  `voiceapp_tts_requests_total`, `voiceapp_tts_cache_hits_total`, `voiceapp_media_frames_late_total` (frames sent
  more than 40 ms late), `voiceapp_tts_warm_done`. Labels are enums only (unknown values become `other`).
- The call log has `first_prompt_ms` (media socket connect to the first audio frame sent) and `engineCallId` (the
  engine's `session:new` `data.call_id`, empty if absent).

### Audio rate: 8 kHz end to end

voice-app works at 8 kHz mono L16 (`voice_app.audio.SAMPLE_RATE = 8000`, a module constant, not a setting). Phone audio is
8 kHz, so the `listen` verb asks the media engine for `sampleRate: 8000` (and `bidirectionalAudio.sampleRate: 8000`) and
no frame is resampled on the way in or out. A frame is 20 ms = 320 bytes; a second of audio is 16 KB. Silero VAD runs
natively at 8 kHz (256-sample chunks of 32 ms, 32-sample context, `sr` 8000), both in the engine and in voice-app's
Python fallback. TTS output is brought to 8 kHz once per synthesis: Cloudflare Aura is asked for `sample_rate` 8000,
Gemini's 24 kHz output is resampled, the mock generates 8 kHz. Clips go to the Decision Engine as `sampleRate: 8000`;
the engine upsamples them to 16 kHz once, before any vendor sees them. This needs a media engine that accepts engine VAD
at 8 kHz.

### Engine VAD and playout

Negotiated per call from the `capabilities` object in the engine's first media-socket text frame (call metadata):

- `capabilities.vad: true`: the engine runs the VAD. voice-app re-arms it per turn with a `{"type":"vad",...}` text
  message (`reset`, `armed`, `endSilenceMs`, `maxUtteranceMs`, `trailingMs`), reacts to its `{"event":"vad"}` speech
  events (`speechStart`, `speaking` for barge-in, `speechEnd`) and receives exactly one binary clip per utterance,
  right after the `speechEnd` whose `bytes` equals its length (anything else is counted as a bad frame and dropped).
  The engine is disarmed (`{"type":"vad","armed":false}`) once a turn has its answer (voice, DTMF or no-input). No
  Python VAD slot is used for that call.
- `capabilities.marks: true`: each prompt goes out whole (binary messages of at most 256 KiB) followed by a
  `{"type":"mark"}`; the engine paces it and answers `played` or `cleared` (after a `killAudio`). A mark not answered
  within the prompt's play time + 5 s is resolved locally and counted.
- Either capability absent or false: the Python path is used for it (batched Silero VAD per 20 ms frame, and the
  20 ms `Pacer` for playout), as before.

The `listen` verb always asks for engine VAD (`vad: {enabled: true, progressMs}`) and a 60 s playout buffer
(`bidirectionalAudio.maxBufferMs: 60000`).
Settings: `VAD_TRAILING_MS` (trailing silence kept at the end of each clip; unset = the engine keeps all of it, and every
turn sends `trailingMs` = that turn's `endSilenceMs`), `ENGINE_VAD_PROGRESS_MS` (interval of `speaking` events,
default 64). Metrics: `voiceapp_engine_vad_calls_total` (calls that negotiated engine VAD), `voiceapp_utterances_total`
(clips accepted), `voiceapp_playout_mark_timeouts_total` (marks resolved by the timeout). Engine VAD clips need the
1 MiB websocket limit above.

## Dialogue YAML

Dialogues live in `src/voice_app/dialogues/` (`u2_inbound`, `confirm_only`, `outbound_amd`, `outbound_amd_hold`). Listen keys per node:

- `mode`: `utterance` (default), `window` (`windowMs`) or `silence`.
- `extras` (default `true`): `false` sends only the node's own question (no `wants_human` / `frustration`) and never
  transfers on `wants_human`.
- `reprompt` (default `true`): `false` skips the single re-prompt, so low confidence / no input go straight to
  `onLowConfidence` / `onNoInput` (both required then). Not allowed on silence nodes.
- `noInputMs` (default 6000), `maxUtteranceMs` (default 12000), `endSilenceMs` (trailing silence that ends an utterance;
  default is the detector's 600 ms): per-node timing overrides, each > 0. Not allowed on silence nodes.
- `mode: silence` with `silenceMs` (default 1200) and `maxWaitMs` (default 20000, >= `silenceMs`): wait until the far end
  has been quiet for `silenceMs` (or `maxWaitMs` passed), with no decide request, then go to `next`. The node needs
  `next` and cannot have a question, options, dtmf, thresholds, fallbacks or the utterance timing keys. `silenceMs` and
  `maxWaitMs` are rejected on other modes.

## Commands

```bash
bash scripts/fetch_models.sh                    # required setup step; pytest fails loudly without the model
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
| different-day | 1000 | confirm=change (p=0.761) | 805-908 ms | 777-893 ms | 0.001 s (cached) | 1.9-2.2 s | transfer (see notes; expected reason either way, but wrong path) |

Acceptance 2026-11-30: yes-book-it PASS; angry-wants-human PASS; different-day FAIL (decision `change` p=0.76 is below the 0.80 threshold, so the dialogue re-asked instead of acting on `change`, and the re-ask TTS call returned HTTP 400, so the call ended in transfer via the failure path. In `confirm_only` a confident `change` goes to the `transfer` node anyway, so the final reason `transfer` is expected; the shortfall is the path, not the reason); first TTS audio within 1.5 s: FAIL for uncached prompts (about 3 s, Gemini TTS is not streamed); met only for cached prompts.

Notes:
- The decision engine classified the clips as intended (yes, wants_human, change), but only the first two led to the
  expected call outcome. Speech end to decision is about 0.8-0.9 s.
- Gemini TTS (`generateContent`) is not streamed, so the whole utterance is synthesised (about 3 s) before the first
  frame. Cached prompts start at once.
- different-day: the re-ask text "Sorry, I didn't catch that." made Gemini TTS return HTTP 400 ("Model tried to
  generate text, but it should only be used for TTS"), reproduced on both attempts; the call fell back to transfer.
  Afterwards the free-tier TTS quota (10 requests/day) was exhausted (HTTP 429).
- `GeminiTts` now retries such a 400 once with a `Say clearly: ` prefix. This retry is UNVERIFIED live (quota exhausted).

## Real call through the media engine

Status: scripted SIPp calls verified; softphone, PSTN and real Gemini TTS NOT RUN. The softphone and PSTN acceptance
list lives in the media-engine repo, sibling path `../media-engine/docs/runbooks/first-real-call.md`, and is the
source of truth.

Wiring:

- Engine: `APP_ROUTES={"*":"ws://<host>:8100/app"}`.
- voice-app: `PUBLIC_WS_BASE=ws://<host>:8100`, `DIALOGUE=u2_inbound`, `TTS_WARM=1`, and `--host 0.0.0.0` when the
  engine is on another host:

```bash
cd voice-app
TTS_PROVIDER=gemini DECISION_PROFILE=gemini-default DIALOGUE=u2_inbound TTS_WARM=1 \
  PUBLIC_WS_BASE=ws://<host>:8100 \
  uv run uvicorn --factory voice_app.app:create_app --host 0.0.0.0 --port 8100 --ws-max-size 1048576
```

TTS providers:
- `gemini` (default): `TTS_MODEL=gemini-2.5-flash-preview-tts`, `TTS_VOICE=Kore`, key `GEMINI_API_KEY`.
- `cloudflare`: Workers AI Deepgram Aura. Env `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` (Authorization header only).
  `TTS_MODEL` defaults to `@cf/deepgram/aura-1`, `TTS_VOICE` is the Aura `speaker` (`asteria` default, `luna`, ...). When the
  provider is cloudflare and `TTS_VOICE` is unset or the Gemini default `Kore`, `asteria` is used (`Kore` is never sent).
  Request: `{"text","speaker","encoding":"linear16","container":"wav","sample_rate":8000}`; the response is a WAV with
  streaming-style (bogus) size fields, parsed without a decoder. Observed live: about 0.5-0.9 s for 30-55 characters.
  Quota: the Workers AI free allocation is 10,000 neurons/day; per-request neuron cost unknown (one observation: 16.36
  neurons for a 12-character request, header `cf-ai-neurons`). Aura input limit is about 2000 characters; longer text yields
  a 4xx that surfaces as `Cloudflare TTS failed: HTTP <status>`.
- `mock`: sine tone, no network.

TTS quota warning (Gemini): real Gemini TTS needs a paid or quota-raised key. `TTS_WARM=1` costs one synth request per static
prompt on every process start (10 for `u2_inbound`, more if the 400 retry fires), and the free tier allows 10 requests/day,
so one warm-up alone uses the whole free quota. Use `TTS_PROVIDER=mock` or leave `TTS_WARM` off on a free key.

Security: binding 0.0.0.0 exposes voice-app. `/app` and `/media` have no authentication beyond the single-use media
token, so firewall or security-group port 8100 to the engine's address only. Do not expose it to the internet.

### Verified with the engine

Scripted SIPp stand-in, not a real phone: media-engine commit `dd5fe3d` (`tests/e2e`), run with
`DECISION_PROFILE=gemini-default TTS_PROVIDER=mock`, dialogue `confirm_only`:

| Clip | Outcome | Decision |
|---|---|---|
| yes-book-it | booked | confirm=yes (p=0.906), 1050 ms |
| angry-wants-human | transfer | wants_human (0.914), 1325 ms |

The deterministic profiles `mock-confirm-yes` and `mock-confirm-human` are for engine and load tests. They key on the
`confirm` question id, so they only fit the `confirm_only` dialogue.

### NOT RUN

- Softphone real call: needs a human.
- PSTN real call: needs a SIP trunk and cloud resources.
- Real Gemini TTS pass through the engine: the Gemini TTS free-tier quota is 10 requests/day (HTTP 429 seen on 2026-11-30).

### Known gotchas

- TTS first-audio latency is about 3 s when uncached (not streamed); `TTS_WARM=1` fixes it but needs a paid key (see the quota warning above).
- The 400 "Model tried to generate text" retry (`Say clearly: ` prefix) is unverified live.
- A `confirm=change` decision at p=0.76 is below the 0.80 threshold, so the dialogue re-asks (then transfers on a second miss).

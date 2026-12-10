# AGENTS.md

Guidance for coding agents working in this repository. Humans: start with [README.md](README.md).

## What this is

voice-jev drives phone conversations with **audio decision models** (Jev-style): audio plus closed
questions go in, a probability per option comes out. There is deliberately **no speech-to-text, no LLM
and no realtime speech model** anywhere. Do not add one, even as a fallback.

Only the Decision Engine (`engine/`) is built. The bench, media-bridge vendor and dialogue runtime are planned.

## Layout

| Path | What lives there |
|---|---|
| `engine/src/decision_engine/` | FastAPI service: `api.py` (routes), `service.py` (pipeline), `models.py` (contract), `audio.py`, `normalize.py`, `emulate.py`, `profiles.py`, `cli.py` |
| `engine/src/decision_engine/providers/` | One module per vendor + `__init__.py` registry; `base.py` holds the provider interface; `http.py` the shared HTTP helpers |
| `engine/profiles.yaml` | Profile name → provider kind, model, params. Callers only ever use profile names |
| `engine/questions/` | Example question sets (`amd.yaml`, `in_confirm.yaml`) |
| `engine/tests/` | Unit tests; every vendor is mocked |
| `data/clips/` | The six benchmark clips (committed; personal data silenced) |
| `docs/bench/` | Benchmark results (CSV, summary) and the scripts that draw the charts |
| `docs/demo/` | Recorded terminal demo and `record_demo.py` |
| `infra/aws-gpu/` | Disposable GPU box for self-hosted models, with automatic off-switches. Clef density spike tools: `clef_server.py` (lock/batch), `clef_batcher.py`, `clef_bench.py`, `clef_parity.py`; tests in `infra/aws-gpu/tests` |

## Commands

Python 3.12, managed with `uv`. Run from `engine/`:

```bash
uv sync                                   # install
uv run pytest -q                          # all tests; must stay green, no network or keys needed
uv run uvicorn --factory decision_engine.api:app --port 8088
uv run decide-smoke --profile mock-default --audio ../data/clips/amd/voicemail.wav --questions questions/amd.yaml
```

GPU-box tooling tests (CPU, fakes): `cd engine && uv run pytest -q -c ../infra/aws-gpu/pytest.ini ../infra/aws-gpu/tests`.

Live vendor calls need keys in the repo-root `.env` (copy `.env.example`). Use `mock-default` when you don't need a real vendor.
Deterministic outcomes for scripted/load tests: profile `mock-confirm-yes` (confirm=yes, no human) or `mock-confirm-human` (wants_human 0.95, confirm=other).

## voice-app

`voice-app/` is the FastAPI service the AI-Native Media Engine calls directly (call-app protocol (jambonz-compatible) socket `/app`, media
stream `/media/{token}`, port 8100; with the launcher, worker k also on 8200+k). It runs the dialogue YAML against the Decision Engine. Same rules: no STT, no LLM.
Run from `voice-app/`:

```bash
uv sync
bash scripts/fetch_models.sh              # REQUIRED once: downloads models/silero_vad.onnx (gitignored)
uv run pytest -q                          # no keys needed; FAILS if the model is missing
                                          # (VOICE_APP_ALLOW_NO_MODEL=1 skips the 40 model tests instead)
uv run uvicorn --factory voice_app.app:create_app --host 127.0.0.1 --port 8100 --ws-max-size 1048576
```

Density (several calls per host): `uv run python -m voice_app.serve` starts `WORKERS` processes (default cpu count). All share
`PORT` 8100 via `SO_REUSEPORT`; worker k also serves `/media` and its own `/metrics` on `MEDIA_PORT_BASE+k` (8200+k) and
returns that port in the `listen` URL, so `/app` and `/media` of a call meet in one process. `BIND_HOST` defaults to
127.0.0.1; TTS warm-up is staggered k*2 s. Per process there is one `VadBatcher` (`vad_batch.py`: one batched Silero run per
32 ms tick over all calls, on a dedicated thread; `voiceapp_vad_*` metrics) and one 20 ms `PlayoutClock` (`playout.py`).
Single-process `uvicorn` stays supported.
Engine VAD and playout (Plan 2b) are negotiated per call from the engine's first-frame `capabilities`: `vad` = engine speech
events + one binary clip per utterance (no Python VadSlot); `marks` = whole prompts sent with a `{"type":"mark"}`, paced by the
engine; otherwise the Python VAD/`Pacer` path. Settings `VAD_TRAILING_MS` (unset = keep all trailing silence),
`ENGINE_VAD_PROGRESS_MS` (default 64); metrics `voiceapp_engine_vad_calls_total`, `voiceapp_utterances_total`,
`voiceapp_playout_mark_timeouts_total`. Details in `voice-app/README.md`. Test helpers must follow the `listen` URL, never hard-code a media port.

**Audio rate:** voice-app runs at **8 kHz mono L16 end to end** (`voice_app.audio.SAMPLE_RATE`, a module constant, not a setting). Phone audio is 8 kHz, so the media engine hands over caller frames as they are and prompts go back as they are: nothing is resampled per frame. Silero VAD (voice-app's fallback and the engine's) runs natively at 8 kHz (256-sample chunk, 32-sample context). Only the TTS output is resampled, once per synthesis (and cached), and the Decision Engine upsamples each clip to 16 kHz for the vendors. Frame sizes derive from the constant (20 ms = 320 bytes).

Regenerate `voice-app/docs/api/openapi.json` after changing routes (`tests/test_openapi.py` fails on drift):

```bash
cd voice-app && uv run python -c "import json; from voice_app.app import create_app; from voice_app.config import Settings; open('docs/api/openapi.json','w').write(json.dumps(create_app(Settings(tts_provider='mock')).openapi(), indent=2, sort_keys=True) + '\n')"
```

Settings come from env / repo-root `.env`: `DECISION_PROFILE`, `DECISION_ENGINE_URL`, `TTS_PROVIDER` (`gemini`|`cloudflare`|`mock`; cloudflare = Workers AI Deepgram Aura, needs `CLOUDFLARE_ACCOUNT_ID`/`CLOUDFLARE_API_TOKEN`),
`TTS_MODEL`, `TTS_VOICE`, `PUBLIC_WS_BASE`, `DIALOGUE`, `DIALOGUE_OUTBOUND` (dialogue for `direction: "outbound"` sessions, default `outbound_amd`). Thresholds live only in the runner, never in the engine.

## How the engine is put together

- **One endpoint, `POST /v1/decide`.** The contract is the System One question shape (`noul`, `choice`, `score`
  questions keyed by id) plus `audio`, `state` (context text) and `profile`. Don't add a second decision endpoint.
- **No thresholds in the engine.** It returns probabilities; callers decide.
- **Pipeline order** (`service.decide`): decode to 16 kHz mono (an 8 kHz clip from voice-app is upsampled here, once; `tests/test_pipeline_8khz.py`) → clip length (pad short clips or 422; too long is 422)
  → question capability checks (422, never silent) → type emulation → split into chunks if the vendor caps questions
  per call → adapter-specific `validate` on every chunk → parallel vendor calls → normalisation.
- **Adapters only translate wire formats.** Anything a vendor lacks (for example `noul`/`score` for a choice-only
  model) is handled by the shared `emulate.py`, never inside an adapter.
- **Errors:** unknown profile 404; `unsupported` / `bad_audio` 422; provider failures 502 with
  `{code, vendor, retryable}`. Retries only on 429/500/503, bounded (see `providers/http.py`).
- **Malformed vendor answers become `{"type": "refusal"}`**, not exceptions.

### Adding a vendor

One `providers/<name>.py` (`build_request` / `parse_response` plus a provider class with `name`, `capabilities`,
`cost`, `async decide`), one entry in `providers/__init__.py`, one profile in `profiles.yaml`, and tests in
`engine/tests/` that mock the HTTP layer (`respx`) or inject a fake client. Nothing else should change. If the vendor
speaks System One over HTTP, use the `http_generic` provider with a profile instead of writing an adapter.
`http_generic` takes several URLs (`params.urls` > `HTTP_GENERIC_URLS` > `params.url` > `HTTP_GENERIC_URL`), picks the
least in-flight, fails over on connect errors (`connect_timeout_s`, default 3.0). Profile `clef-omni-rig` uses it.
For several engine workers run uvicorn with `--workers $DE_WORKERS` (see `engine/README.md`).

## Rules

- **Tests first.** Write the failing test, watch it fail, then implement. Run the whole suite before committing.
- **Never commit secrets.** Keys live only in `.env` (gitignored); `.env.example` holds empty placeholders.
  Never put a key in code, tests, scripts or command output. `infra/aws-gpu/config.env` and `.state` are gitignored too.
- **Audio data:** only commit clips that are public, synthetic or consented, with personal data (names, phone
  numbers) silenced. Check with a local transcription; never upload audio to a third-party service to find out.
- **Data residency:** don't send clips to endpoints outside the vendors already configured without the owner's
  explicit approval. The DuplexJev adapter deliberately supports only the Hugging Face Space.
- **Cloud spend:** anything started with `infra/aws-gpu/up.sh` must be torn down with `./down.sh` when the test ends.
  Keep its three off-switches (on-box TTL with terminate-on-shutdown, idle alarm, 24 h EventBridge rule); never remove them.
- **Benchmark claims:** six clips is a smoke test. Don't describe results as a benchmark ranking, and keep the
  caveats next to any number you publish. Regenerate images with `docs/bench/make_chart.py` and `make_table.py`.
- **Commits:** Conventional Commits (`feat(engine): …`, `fix(engine): …`, `docs: …`, `infra: …`, `data: …`, `chore: …`).

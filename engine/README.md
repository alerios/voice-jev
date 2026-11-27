# Decision Engine

Vendor-neutral audio decision service for the voice + Jev PoC.
One endpoint, `POST /v1/decide`: audio + System One questions in, calibrated
probabilities out. No thresholds, no STT, no LLM.

## Run

```bash
cd engine
uv sync
cp ../.env.example ../.env   # then fill in the keys you have (never commit .env)
uv run uvicorn --factory decision_engine.api:app --port 8088
```

Routes: `POST /v1/decide`, `GET /v1/providers`, `GET /healthz`.

## Smoke test

```bash
uv run decide-smoke --profile mock-default \
  --audio path/to/clip.wav \
  --questions questions/amd.yaml
# against a running engine: add --url http://localhost:8088
```

## Profiles and providers

`profiles.yaml` maps a profile name to a provider kind, model and params.

| Provider | Env vars | Notes |
|---|---|---|
| `mock` | — | deterministic; `fixed`, `latency_ms`, `max_questions`, `min_seconds` params |
| `gemini_decision` | `GEMINI_API_KEY` | field names to confirm on first real call (spike S4) |
| `clef_omni` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Workers AI |
| `hume_audio` | `HUME_API_KEY` | ≤ 20 questions, option names ≤ 50 chars, clip ≥ 1 s |
| `duplexjev` | `HF_TOKEN` (optional, raises the free GPU quota) | Hugging Face Space `BitKnight/DuplexJev`; choice-only (noul/score emulated), ≤ 16 questions, ≤ 26 options, no pipe, semicolon, middle dot or newline in question or option text; no state; CC BY-NC weights, evaluation only |
| `http_generic` | `HTTP_GENERIC_URL` (+ optional `api_key_env`) | System One passthrough for localhost / future Bedrock |

Adding a vendor: one `providers/<name>.py` (with `build_request` / `parse_response`),
one entry in `providers/__init__.py`, one profile.

## Errors

| Status | `error.code` | Meaning |
|---|---|---|
| 404 | `unknown_profile` | profile not in `profiles.yaml` |
| 422 | `unsupported` / `bad_audio` | capability check failed / audio not decodable |
| 502 | vendor code, `missing_key`, `network` | provider failed; `retryable` says whether a retry may help |

## Test

```bash
uv run pytest -q
```

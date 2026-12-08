# Decision Engine

A vendor-neutral audio decision service. Send a short audio clip and a set of
closed questions; get back a calibrated probability for every option.

- **One endpoint:** `POST /v1/decide`.
- **No speech-to-text, no LLM, no thresholds.** The caller decides what to do with the probabilities.
- **Swappable vendors:** every decision model sits behind the same contract, selected by a named profile.

## Run

```bash
cd engine
uv sync
cp ../.env.example ../.env   # fill in only the keys you have; never commit .env
uv run uvicorn --factory decision_engine.api:app --port 8088
# several workers (the engine keeps no cross-request state):
uv run uvicorn --factory decision_engine.api:app --workers $DE_WORKERS --host 0.0.0.0 --port 8088
```

`http_generic` can spread requests over several servers: set `HTTP_GENERIC_URLS` (comma-separated) or
`params.urls`; each worker picks the URL with the fewest in-flight requests (ties round-robin) and
skips a URL for 5 s after a connect failure, retrying once on the next URL. Profile `clef-omni-rig` uses it.

```bash
export HTTP_GENERIC_URLS=http://rig1:9100/v1/systemone,http://rig2:9100/v1/systemone
```

| Route | Purpose |
|---|---|
| `POST /v1/decide` | Decide on one clip |
| `GET /v1/providers` | Profiles, their provider, model and capabilities |
| `GET /healthz` | Liveness |

## The contract

The request follows the **System One** question shape (a map of typed
questions keyed by id), plus the audio.

```json
POST /v1/decide
{
  "profile": "clef-default",
  "state": "Outbound call just connected; classify who or what answered.",
  "audio": {"format": "wav", "data": "<base64>"},
  "questions": {
    "who": {
      "type": "choice",
      "instructions": "Who or what answered this outbound phone call?",
      "criteria": {
        "person":   "A live human answering and speaking naturally",
        "machine":  "A voicemail greeting or answering machine, possibly ending in a beep",
        "screener": "An automated assistant asking the caller to state their name or reason for calling",
        "other":    "Anything else, unclear, silence or noise"
      }
    }
  }
}
```

```json
200 OK
{
  "answers": {
    "who": {"type": "choice", "choice": "machine", "confidence": 0.92,
            "probabilities": {"person": 0.03, "machine": 0.92, "screener": 0.02, "other": 0.03}}
  },
  "provider": "clef_omni",
  "model": "clef-omni",
  "latencyMs": {"total": 640, "vendor": 619, "normalize": 0},
  "usage": {"audioSeconds": 3.0, "inputTokens": 340, "estUsd": 0.00005},
  "requestId": "…"
}
```

**Question types**

| Type | Criteria | Answer |
|---|---|---|
| `noul` | none (yes/no) | `noul` = probability of yes, `confidence` |
| `choice` | map `option id → description`, at least 2 | `choice`, `confidence`, `probabilities` over the option ids |
| `score` | ordered list of level labels, at least 2 | `score` in 0–1, `confidence`, `legend`, `probabilities` over level indexes |

A vendor that cannot answer returns `{"type": "refusal"}` for that question.
Give every `choice` question an explicit "other" option: probabilities always
sum to 1, so without one an off-topic answer is forced onto a real option.

**Audio:** `pcm_s16le`, `wav` or `mulaw` (G.711 µ-law, `sampleRate` defaults to
8000). The engine always sends vendors 16 kHz mono WAV. Clips shorter than a
vendor's minimum are padded with silence by default (`pad_short` in the profile).

## How a decision runs

```mermaid
flowchart LR
  R[POST /v1/decide] --> D[decode to 16 kHz mono]
  D --> C[capability checks<br/>clip length, options, levels]
  C --> E[type emulation<br/>noul/score → choice if needed]
  E --> F[fan-out by max questions]
  F --> V1[provider call]
  F --> V2[provider call]
  V1 --> N[normalise answers]
  V2 --> N
  N --> O[answers + latency + usage]
```

- Capability checks fail loudly with `422 unsupported` and the reason before any vendor call.
- Type emulation lives in one shared layer, so adapters only translate wire formats.
- Retries happen only on 429, 500 and 503, bounded to 3 attempts and about 2 s of waiting.

## Profiles and providers

`profiles.yaml` maps a profile name to a provider kind, model and params.
Callers only ever reference profile names.

| Provider | Env vars | Notes |
|---|---|---|
| `mock` | none | Deterministic per clip; `fixed`, compact `fixed_choice`/`fixed_noul`/`fixed_score` (peak 0.95; profiles `mock-confirm-yes`, `mock-confirm-human`), `latency_ms`, `max_questions`, `min_seconds` params |
| `gemini_decision` | `GEMINI_API_KEY` | Google Gemini Decision API; verified live. Gemini returns its own `score` for score questions, which can differ from the expected value of its probabilities |
| `clef_omni` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Cloudflare Workers AI `@cf/cloudflare/clef-omni`; verified live |
| `hume_audio` | `HUME_API_KEY` | Hume Audio Decisions; ≤ 20 questions, option names ≤ 50 chars, clip ≥ 1 s |
| `duplexjev` | `HF_TOKEN` (optional, raises the free GPU quota) | DuplexJev through the public Hugging Face Space `BitKnight/DuplexJev`; choice-only (noul/score emulated), ≤ 16 questions, ≤ 26 options, no pipe, semicolon, middle dot or newline in option text; no context text. Weights are CC BY-NC: evaluation only |
| `qwen_audio_jev` | `HF_TOKEN` (raises the free ZeroGPU quota of the full model's Space) | Qwen-Audio-3.1-Jev (`qwen-audio-jev-hf`, `/decide`, ~35B MoE on ZeroGPU) and Jev-Tiny (`qwen-audio-jev-tiny-hf`, `/decide_tiny`, ~0.9B on the Space's CPU) through the `FunAudioLLM/qwen-audio-jev` Gradio Space; `params.space` takes another Space id or URL (HF_TOKEN is sent only to a Hugging Face Space over HTTPS, never to other hosts or plain HTTP, and never a saved login token) and `params.api_name` another endpoint. Choice, noul and score are all native (one call per question); `params.option_order: reversed` reverses the choice candidates, as Tiny's answers depend on their order; no context text. Weights are CC BY-NC-SA 4.0: evaluation only |
| `http_generic` | `HTTP_GENERIC_URL`, optional `api_key_env` | System One passthrough to any self-hosted server (for example a model on your own GPU) |

**Adding a vendor:** one `providers/<name>.py`, one entry in
`providers/__init__.py`, one profile. Nothing else changes.

## Smoke test

```bash
uv run decide-smoke --profile mock-default \
  --audio path/to/clip.wav \
  --questions questions/amd.yaml
# against a running engine, add: --url http://localhost:8088
```

It prints the answers and one summary line:
`provider= model= total_ms= vendor_ms= est_usd=`.

Example question sets live in `questions/`: answering-machine detection
(`amd.yaml`) and an appointment-confirmation turn (`in_confirm.yaml`).

## Errors

| Status | `error.code` | Meaning |
|---|---|---|
| 404 | `unknown_profile` | Profile not in `profiles.yaml` |
| 422 | `unsupported`, `bad_audio` | A capability check failed, or the audio could not be decoded |
| 502 | vendor code, `missing_key`, `network`, `timeout`, `bad_response`, `quota_exceeded` | The provider failed; `retryable` says whether a retry may help |

## Test

```bash
uv run pytest -q
```

Unit tests mock every vendor; no network or keys are needed.

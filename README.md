# voice-jev

**Phone conversations driven by audio decision models instead of a realtime speech LLM.**

Realtime speech-to-speech models sound natural, but they cost too much to run on
every call minute, and most of what a scripted phone flow needs is a closed
decision: *did a person or a machine answer? did the caller confirm, decline or
ask for something else? do they want a human?*

voice-jev answers those questions with **Jev-style audio decision models**. They
hear the caller's audio and return a calibrated probability per option in a
single forward pass:

- no speech-to-text step;
- no LLM generating text;
- prompts are spoken by an external text-to-speech service.

The dialogue itself is a small, deterministic state machine. Each listening turn
asks the decision model a few closed questions and branches on the answer.

## Status

| Part | State |
|---|---|
| [Decision Engine](engine/) | **Working.** `POST /v1/decide`, six providers, 88 unit tests, verified live against Gemini Decision 1, Cloudflare Clef-omni and DuplexJev |
| Bench (accuracy, calibration, latency, cost per provider) | Planned |
| Media bridge vendor (streams call audio, voice activity detection, barge-in, TTS playback) | Planned |
| Dialogue runtime (state machine, question sets per turn, call logs) | Planned |

## Demo

![Decision Engine demo: answering-machine detection and an appointment-confirmation turn, live against Cloudflare Clef-omni](docs/demo/voice-jev-demo.gif)

Live calls to Cloudflare Clef-omni through the engine's HTTP API:
- **Answering-machine detection** (`engine/questions/amd.yaml`) on three phone recordings.
- **Appointment confirmation** (`engine/questions/in_confirm.yaml`) on three synthetic caller replies (Qwen3-TTS with expressive delivery: warm, hesitant, angry), asking one multiple-choice, one yes/no and one score question in a single call.

Full video: [docs/demo/voice-jev-demo.mp4](docs/demo/voice-jev-demo.mp4). Re-record with
[docs/demo/record_demo.py](docs/demo/record_demo.py). The clips are in [data/clips/](data/clips/); spoken personal data (a phone number in one voicemail greeting) is silenced.

## Architecture

```mermaid
flowchart LR
  caller((Caller)) <-->|call audio| gw[Telephony / media gateway]
  gw <-->|PCM over WebSocket| br[Media bridge<br/>decider vendor<br/>VAD · barge-in · playback]
  br -->|end of turn: clip + questions| rt[Dialogue runtime<br/>state machine]
  rt -->|POST /v1/decide| en[Decision Engine]
  en --> p1[Cloud decision APIs<br/>Gemini Decision · Clef-omni · Hume]
  en --> p2[Hugging Face Spaces<br/>DuplexJev]
  en --> p3[Self-hosted models<br/>via http_generic]
  rt -->|next prompt text| br
  br -->|text| tts[External TTS]
  tts -->|audio| br
  bench[Bench] -->|POST /v1/decide| en
```

- **Decision Engine** (Python, FastAPI). The only component that knows any vendor. One endpoint for every consumer, profiles to switch vendors, shared type emulation and normalisation. See [engine/README.md](engine/README.md).
- **Media bridge** (planned). A vendor plug-in for a realtime media bridge that sits between the telephony gateway and the AI side. It replaces the speech-to-speech model:
  - detects the end of the caller's turn with voice activity detection;
  - hands the clip to the runtime;
  - plays the next prompt through the external TTS;
  - stops playback when the caller barges in.
- **Dialogue runtime** (planned). Owns the conversation:
  - keeps each call's state;
  - asks the questions that belong to the current turn;
  - applies thresholds to the probabilities;
  - chooses the next prompt;
  - writes a log for every call.
- **Bench** (planned). Runs the same question sets the runtime sends against every provider. It reports accuracy, coverage at a target precision, calibration, latency and cost.

### One listening turn

```mermaid
sequenceDiagram
  participant C as Caller
  participant B as Media bridge
  participant R as Runtime
  participant E as Decision Engine
  participant V as Decision model
  participant T as TTS
  C->>B: speech
  B->>B: VAD detects end of turn
  B->>R: turn ended (clip)
  R->>E: POST /v1/decide (clip + questions for this turn)
  E->>V: vendor request (16 kHz WAV)
  V-->>E: probabilities
  E-->>R: normalised answers
  R->>R: thresholds → branch
  R->>B: say(next prompt)
  B->>T: text
  T-->>B: audio
  B-->>C: prompt audio (killed on barge-in)
```

## Decision models

| Model | How the engine reaches it | Licence |
|---|---|---|
| Google Gemini Decision 1 | Cloud API (`gemini_decision`) | Google API terms |
| Cloudflare Clef-omni | Workers AI API (`clef_omni`) | Cloudflare terms; open weights Apache-2.0 |
| Hume Audio Decisions | Cloud API (`hume_audio`) | Hume terms |
| DuplexJev | Hugging Face Space (`duplexjev`) | CC BY-NC 4.0: evaluation only |
| shlv/AudioJev | Self-hosted, System One server (`http_generic`) | Qwen Research: evaluation only |
| Decagon Decibel-30B-A3B | Self-hosted behind a System One wrapper (`http_generic`) | Apache-2.0 |

DuplexJev runs on a free shared GPU through its Hugging Face Space. AudioJev and
Decibel need an NVIDIA GPU: about 10 GB for AudioJev, one 80 GB card for Decibel.
Adding any other model takes one adapter file, one registry entry and one profile.

## Quick start

```bash
cd engine
uv sync
cp ../.env.example ../.env          # add the keys you have
uv run pytest -q                    # no keys or network needed
uv run decide-smoke --profile mock-default \
  --audio path/to/clip.wav --questions questions/amd.yaml
```

## Repository layout

```
engine/          Decision Engine: API, providers, profiles.yaml, questions/, tests
docs/demo/       recorded demo (cast, GIF, MP4) and the script that records it
.env.example     vendor keys as placeholders (copy to .env, which is gitignored)
```

## Secrets

Vendor keys live only in a local `.env`, which is gitignored. Commit
`.env.example` with empty placeholders, never real values.

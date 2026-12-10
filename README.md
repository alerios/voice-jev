<p align="center">
  <img src="docs/assets/banner.svg" alt="voice-jev: caller audio goes to an audio decision model, which returns a probability per option" width="860">
</p>

<p align="center">
  <b>Phone conversations driven by audio decision models instead of a realtime speech LLM.</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/uv-managed-de5fe9?logo=uv&logoColor=white">
  <img alt="7 decision providers" src="https://img.shields.io/badge/decision%20providers-7-b4531a">
  <a href="https://alerios.github.io/rust-media-engine/demo/"><img alt="Phone-call demo" src="https://img.shields.io/badge/demo-phone%20calls-0b7285"></a>
</p>

<p align="center">
  <a href="#results-accuracy-vs-speed">Benchmark</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#phone-calls">Phone calls</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/alerios/rust-media-engine">media-engine</a>
</p>

---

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
| [Decision Engine](engine/) | **Working.** `POST /v1/decide`, seven providers, 143 unit tests, verified live against Gemini Decision 1, Cloudflare Clef-omni (API and self-hosted), DuplexJev, Decagon Decibel, shlv/AudioJev, Qwen-Audio-3.1-Jev-Tiny and the full Qwen-Audio-3.1-Jev (verified self-hosted, its own Space app on AWS, after its free Space quota ran out) |
| [Smoke benchmark](docs/bench/) | **Done:** 7 models (9 setups) × 6 phone clips (below). Full bench (calibration, coverage, cost per provider) planned |
| [Disposable AWS GPU](infra/aws-gpu/) | **Working.** Self-hosts Decibel, Clef-omni, AudioJev or Qwen-Audio-3.1-Jev on one GPU with three automatic off-switches |
| [voice-app](voice-app/) | **Working.** The call app: speaks media-engine's call-app API, detects turns with Silero VAD, handles barge-in, plays TTS prompts (Gemini or Cloudflare), runs scripted dialogues and writes a log per call |
| Phone calls end to end | **Working** with [media-engine](https://github.com/alerios/rust-media-engine): three recorded calls with a real Gemini decision and Cloudflare TTS ([demo](https://alerios.github.io/rust-media-engine/demo/)) |

## Results: accuracy vs speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/accuracy-vs-speed-dark.svg">
  <img alt="Scatter of accuracy score against median time per clip for seven audio decision models" src="docs/bench/accuracy-vs-speed.svg">
</picture>

Seven audio decision models (nine setups: Clef-omni both as Cloudflare’s API and self-hosted, Qwen-Audio-3.1-Jev on a GPU box, Jev-Tiny both on a Hugging Face Space and on this laptop’s CPU), the same 12 closed questions on 6 phone clips (8 kHz):

- **Answering-machine detection:** who picked up an outbound call (person, machine, call-screening assistant, other), on three real recordings.
- **Inbound appointment turn:** did the caller confirm, decline or ask to change, do they want a human, and how frustrated are they, on three synthetic callers (warm, hesitant, angry).

| Model | Reached through | Correct | Accuracy score | Median time per clip |
|---|---|---:|---:|---:|
| DuplexJev-32B-Para | free trial API (mainland China) | 12 / 12 | 99% | 2.36 s |
| Cloudflare Clef-omni | Workers AI API | 12 / 12 | 95% | 0.99 s |
| Cloudflare Clef-omni (open weights) | self-hosted, AWS g7e.4xlarge | 12 / 12 | 95% | 1.13 s |
| Google Gemini Decision 1 | Gemini API | 12 / 12 | 94% | 1.11 s |
| Decagon Decibel-30B-A3B | self-hosted, AWS g7e.4xlarge | 11 / 12 | 87% | 3.48 s |
| shlv/AudioJev-3B | self-hosted, AWS g7e.4xlarge | 10 / 12 | 81% | 0.59 s |
| Qwen-Audio-3.1-Jev (~35B MoE, full) | self-hosted, AWS g7e.4xlarge, timed on the box itself | 10 / 12 | 81% | 0.84 s |
| Qwen-Audio-3.1-Jev-Tiny | Hugging Face Space (CPU), times include queueing | 6 / 12 | 52% | 4.12 s |
| Qwen-Audio-3.1-Jev-Tiny | local CPU (this laptop, SDK), questions one after another | 6 / 12 | 52% | 13.2 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/per-clip-dark.svg">
  <img alt="Per-clip table: each setup's answer, probability on the right answer and time for each of the six clips" src="docs/bench/per-clip.svg">
</picture>

- **Accuracy score** is the probability the model put on the right answer, averaged over the 12 questions, so a hesitant right answer counts for less than a confident one. For yes/no and frustration questions, the right side of 0.5 (calm or mild against high or angry) counts as right.
- **Time** is end to end from the test laptop, so it includes the network. Decibel ran on the publisher’s plain Transformers path, not their optimised runtime (121 ms on an H200), through an SSM tunnel.
- **Self-hosting Clef-omni gave the same answers as Cloudflare’s API** (probabilities within 0.01), with about 0.18 s of GPU time per clip for all its questions together.
- **Qwen-Audio-3.1-Jev (full, ~35B MoE)** ran on one AWS g7e.4xlarge (the model’s own Space app at a pinned revision, `infra/aws-gpu` with `MODEL=qwen-audio-jev`), because the free ZeroGPU quota of the Hugging Face Space ran out. **Its time is not comparable with the other rows:** the engine and the clips ran on the same box, so there is no network and no queueing (the 12 questions of a clip are served one after another, and the time is per clip). It is right on every choice question (6 of 6, both candidate orders), on both wants-human questions and on the angry caller’s mood; its two misses are the same as Jev-Tiny’s mood miss, calling both calm callers (“different day” and “yes”) angry (0.58 and 0.67 on angry). Reversing the candidates kept the top answer on all six choice questions; the probability on the right answer moved by at most 0.12 (voicemail after a ringtone 0.99 to 0.87).
- **Jev-Tiny** gave the same answers on the Space and on local CPU (probabilities within about 0.1): it is right on both voicemails, the “yes” caller’s booking answer and the angry caller, but took the call screener for a machine, read both calm callers as wanting a human (0.88 to 0.98) and as angry, and read “Friday is no good… Monday instead?” as “no”. Local CPU time is a warm resident model, questions one after another, on a busy laptop (load average above 10); the model load took about 30 s.
- **Candidate order matters for Jev-Tiny:** with the choice candidates reversed, the top answer was the same on all six choice questions (4 of 6 right either way), but the probability on the right answer moved by up to 0.29 (angry caller 0.92 to 0.63, call screener 0.28 to 0.43, “different day” 0.05 to 0.21). Per-question rows: [results-2026-12-08-order.csv](docs/bench/results-2026-12-08-order.csv) (its `ms` column is not comparable across orders: reversed rows come from choice-only runs).
- **Misses:** Decibel read “Friday is no good, could we do Monday?” as declining (0.60) rather than changing (0.40). AudioJev answered “wants a human” with about 1.00 for every caller.
- **Six clips is a smoke test, not a benchmark.** Per-question results are in [docs/bench/results-2026-11-27.csv](docs/bench/results-2026-11-27.csv) (the Jev-Tiny and Qwen Jev rows were added on 2026-12-08; raw runs in `docs/bench/raw-2026-12-08/`); `docs/bench/run_matrix.py` runs the matrix through an engine profile and `summarize.py` rebuilds the scores; `make_chart.py` and `make_table.py` redraw both images.

## Demo

![Decision Engine demo: answering-machine detection and an appointment-confirmation turn, live against Cloudflare Clef-omni](docs/demo/voice-jev-demo.gif)

Live calls to Cloudflare Clef-omni through the engine's HTTP API:
- **Answering-machine detection** (`engine/questions/amd.yaml`) on three phone recordings (voicemail, voicemail after a ringtone, call screener) plus a synthetic "person answers" clip.
- **Appointment confirmation** (`engine/questions/in_confirm.yaml`) on three synthetic caller replies (Qwen3-TTS with expressive delivery: warm, hesitant, angry), asking one multiple-choice, one yes/no and one score question in a single call.

Full video: [docs/demo/voice-jev-demo.mp4](docs/demo/voice-jev-demo.mp4). Re-record with
[docs/demo/record_demo.py](docs/demo/record_demo.py). The clips are in [data/clips/](data/clips/); spoken personal data (a phone number in one voicemail greeting) is silenced.

## Phone calls

voice-app answers real SIP calls through [media-engine](https://github.com/alerios/rust-media-engine), an open-source SIP
media server in Rust. The [phone-call demo](https://alerios.github.io/rust-media-engine/demo/) has three recorded calls to the
booking assistant: each caller hears *"So Friday at 2pm. Shall I book it?"*, Gemini decides from the audio, and the call
is booked or transferred to a person. It shows the call videos, stereo audio, decision probabilities and SIP ladders.

### Recorded calls

Each video is rendered from the call's packet capture: the caller and bot waveforms, a spectrogram of both sides, and
the SIP, audio and decision events as they happened. Click a frame to play the call with sound (the caller is a SIPp
stand-in playing a recorded clip; the decision and the bot's voice are real vendor calls).

**Inbound: appointment confirmation** (Gemini decision, Cloudflare TTS)

| “Yes, book it” → booked | Angry, wants a human → transfer | “Friday is no good…” → transfer |
|---|---|---|
| [![yes-book-it: decision yes p=0.91, booked](docs/demo/call-frames/yes-book-it.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_yes-book-it.mp4) | [![angry-wants-human: transferred to a person](docs/demo/call-frames/angry-wants-human.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_angry-wants-human.mp4) | [![different-day: wants another day, transferred](docs/demo/call-frames/different-day.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_different-day.mp4) |

All three back to back: [demo_all_calls.mp4](https://alerios.github.io/rust-media-engine/demo/media/demo_all_calls.mp4) (43 s).

**Outbound: answering-machine detection** (Gemini decision; media-engine places the call with `POST /v1/calls`)

The decision listens only to the called party's audio, so these calls use mock TTS: every bot line is a 440 Hz tone
as long as the line would be (the solid orange blocks). The called party is a SIPp callee playing a real recording.

| Person → booked | Voicemail → message left | Voicemail after a ringtone → message left | Call screener → screened |
|---|---|---|---|
| [![person_yes: who=person p=0.93, then yes p=0.99, booked](docs/demo/call-frames/amd_person_yes.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_amd_person_yes.mp4) | [![voicemail: who=machine p=0.82, voicemail left](docs/demo/call-frames/amd_voicemail.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_amd_voicemail.mp4) | [![voicemail after ringtone: who=machine p=0.79](docs/demo/call-frames/amd_voicemail-after-ringtone.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_amd_voicemail-after-ringtone.mp4) | [![screener: who=screener p=0.97, then 0.86, screened](docs/demo/call-frames/amd_screener.jpg)](https://alerios.github.io/rust-media-engine/demo/media/demo_amd_screener.mp4) |
| who = person 0.93, then confirm = yes 0.99 | who = machine 0.82 | who = machine 0.79 | who = screener 0.97, again 0.86 after the bot names itself |

All four back to back: [demo_amd_all_calls.mp4](https://alerios.github.io/rust-media-engine/demo/media/demo_amd_all_calls.mp4) (75 s). The load results for the same
dialogue (2,000 concurrent calls on one engine server) are on the [demo page](https://alerios.github.io/rust-media-engine/demo/#scale).

## Architecture

```mermaid
flowchart LR
  caller((Caller)) <-->|SIP · RTP| me[media-engine<br/>SIP media server]
  me <-->|call-app protocol + L16 audio<br/>WebSocket| va[voice-app<br/>VAD · barge-in · dialogue]
  va -->|end of turn: clip + questions| en[Decision Engine]
  en --> p1[Cloud decision APIs<br/>Gemini Decision 1 · Clef-omni]
  en --> p2[Hugging Face Space<br/>DuplexJev]
  en --> p3[Self-hosted on an AWS GPU<br/>Decibel · Clef-omni, via http_generic]
  va -->|next prompt text| tts[External TTS]
  tts -->|audio| va
  bench[Bench] -->|POST /v1/decide| en
```

<p align="center">
  <img src="docs/assets/voice-jev-isometric.svg" alt="Isometric diagram of voice-jev: voice-app (call socket, media socket, dialogue runner, TurnEngine, fallback VAD, TTS cache, workers) calling the Decision Engine (FastAPI endpoint, pipeline, profiles, providers), with media-engine, TTS vendors and model providers outside" width="860">
</p>

Inside voice-app and the Decision Engine. Dashed blocks are outside voice-jev; the moving lines show which way each flow goes.
The self-hosted GPU side is drawn in [infra/aws-gpu](infra/aws-gpu/README.md). Both diagrams come from
media-engine's [`docs/assets/isometric/diagrams.py`](https://github.com/alerios/rust-media-engine/blob/main/docs/assets/isometric/diagrams.py).

- **Decision Engine** (Python, FastAPI). The only component that knows any vendor. One endpoint for every consumer, profiles to switch vendors, shared type emulation and normalisation. See [engine/README.md](engine/README.md).
- **voice-app** (Python). The call app, in place of a speech-to-speech model. See [voice-app/README.md](voice-app/README.md):
  - detects the end of the caller's turn with voice activity detection;
  - asks the Decision Engine the questions that belong to the current turn;
  - applies thresholds to the probabilities and chooses the next prompt;
  - plays prompts through the external TTS and stops them when the caller barges in;
  - writes a log for every call.
- **media-engine** ([separate repo](https://github.com/alerios/rust-media-engine), Rust). Answers the SIP call and streams its audio to voice-app.
- **Bench** (smoke test done, full bench planned). Runs the same question sets voice-app sends against every provider. It reports accuracy, coverage at a target precision, calibration, latency and cost.

### One listening turn

```mermaid
sequenceDiagram
  participant C as Caller
  participant B as media-engine
  participant R as voice-app
  participant E as Decision Engine
  participant V as Decision model
  participant T as TTS
  C->>B: speech (RTP)
  B->>R: audio (WebSocket, 8 kHz L16, no resampling)
  R->>R: VAD detects end of turn
  R->>E: POST /v1/decide (clip + questions for this turn)
  E->>V: vendor request (8 kHz clip upsampled to 16 kHz WAV)
  V-->>E: probabilities
  E-->>R: normalised answers
  R->>R: thresholds → branch
  R->>T: next prompt text
  T-->>R: audio
  R->>B: prompt audio (killAudio on barge-in)
  B-->>C: prompt audio (RTP)
```

## Decision models

| Model | How the engine reaches it | Licence |
|---|---|---|
| Google Gemini Decision 1 | Cloud API (`gemini_decision`) | Google API terms |
| Cloudflare Clef-omni | Workers AI API (`clef_omni`) | Cloudflare terms; open weights Apache-2.0 |
| DuplexJev | Hugging Face Space (`duplexjev`); its trial API was used once for the benchmark | CC BY-NC 4.0: evaluation only |
| Qwen-Audio-3.1-Jev and Jev-Tiny (FunAudioLLM) | Hugging Face Space `FunAudioLLM/qwen-audio-jev` (`qwen_audio_jev`, profiles `qwen-audio-jev-hf` and `qwen-audio-jev-tiny-hf`); the full model self-hosted on one AWS GPU by running that Space app (`MODEL=qwen-audio-jev`, `space` param pointing at it); Tiny also runs locally on a CPU through its SDK | CC BY-NC-SA 4.0: evaluation only |
| shlv/AudioJev | Self-hosted, its own `/v1/systemone` server (called directly: its request shape differs from `http_generic`) | Qwen Research: evaluation only |
| Decagon Decibel-30B-A3B | Self-hosted behind a System One wrapper (`http_generic`) | Apache-2.0 |

DuplexJev runs on a free shared GPU through its Hugging Face Space (a free account's ZeroGPU quota is small and can run out mid-run; Qwen-Audio-3.1-Jev's did, so it was self-hosted, about 67 GB of GPU memory); Jev-Tiny runs on CPU. AudioJev and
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

## Transfer webhook

When the dialogue ends in a transfer, voice-app can call a webhook so another system moves the call on, instead of hanging
up. It is off unless `TRANSFER_WEBHOOK_URL` and `TRANSFER_WEBHOOK_TOKEN` are set (see `.env.example`); unset keeps the old
behaviour. The token is a secret: gitignored `.env` only, never logged.

Flow: `TRANSFER_WEBHOOK_URL` is a template containing `{id}`, filled with the URL-quoted value of the
`TRANSFER_WEBHOOK_ID_HEADER` header (default `X-Anchor-Id`) from `session:new` `sip.headers`. A transfer POSTs
`TRANSFER_WEBHOOK_BODY` (default `{"reason":"{reason}"}`) with a bearer token and an
`Idempotency-Key`. On 202 it keeps the media stream open (incoming audio ignored) until the call ends; a safety cap
bounds that wait. A non-202 answer or a connect failure falls back to `hangup`; see `voice-app/README.md` for the retry and
unknown-outcome rules.

```mermaid
sequenceDiagram
  participant C as Caller
  participant E as Media engine
  participant V as voice-app (call app)
  participant W as Transfer webhook
  C->>E: speech
  E->>V: media stream
  V->>W: POST TRANSFER_WEBHOOK_URL (Idempotency-Key, bearer token)
  W-->>V: 202
  W->>E: move the call on, end the call app's leg
  E->>V: call:status completed
```

## Repository layout

```
engine/          Decision Engine: API, providers, profiles.yaml, questions/, tests
voice-app/       call app for media-engine: VAD, turns, dialogues, TTS, call logs
docs/demo/       recorded demo (cast, GIF, MP4) and the script that records it
docs/bench/      smoke-benchmark results (CSV, summary) and the chart script
data/clips/      the test clips, origins in data/clips/README.md (spoken personal data silenced)
infra/aws-gpu/   disposable GPU box for self-hosted models, with automatic off-switches
.env.example     vendor keys as placeholders (copy to .env, which is gitignored)
```

## Secrets

Vendor keys live only in a local `.env`, which is gitignored. Commit
`.env.example` with empty placeholders, never real values.

## License

Apache License 2.0. See [LICENSE](LICENSE).

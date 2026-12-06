# Test clips

All clips are 8 kHz mono 16-bit WAV (phone quality).

| Clip | Origin |
|---|---|
| `amd/voicemail.wav` | Real recording of a voicemail greeting; spoken personal data (a phone number) silenced |
| `amd/voicemail-after-ringtone.wav` | Real recording of a voicemail greeting after a ringtone; spoken personal data silenced |
| `amd/screener.wav` | Real recording of a call-screening announcement; spoken personal data silenced |
| `amd/person.wav` | Synthetic: "Hello?", 1.0 s silence, "Yes, speaking.", 0.5 s silence (Cloudflare Workers AI, Deepgram aura-1) |
| `confirm/yes-book-it.wav` | Synthetic caller reply (Qwen3-TTS, expressive delivery: warm) |
| `confirm/different-day.wav` | Synthetic caller reply (Qwen3-TTS, expressive delivery: hesitant) |
| `confirm/angry-wants-human.wav` | Synthetic caller reply (Qwen3-TTS, expressive delivery: angry) |

## Regenerating `amd/person.wav`

Needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in the repo-root `.env` (gitignored; never printed):

```
cd voice-app && uv run python ../data/clips/make_person_clip.py
```

# Models

`silero_vad.onnx` is Silero VAD (MIT licence, https://github.com/snakers4/silero-vad).
It is not committed; run `bash scripts/fetch_models.sh` from `voice-app/` before running the tests or the app
(the test suite fails loudly without it; `VOICE_APP_ALLOW_NO_MODEL=1` skips the model-dependent tests).
The script pins the SHA-256 below on its first run and verifies it afterwards.

SHA256: f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31

"""Model guard: the VAD-dependent tests need models/silero_vad.onnx. A missing model FAILS the run
loudly (silent skipping hid 40 tests). Set VOICE_APP_ALLOW_NO_MODEL=1 to skip them instead (no network)."""
import os
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parents[1] / "models" / "silero_vad.onnx"
NEEDS_MODEL = {"test_vad.py", "test_turns.py", "test_app_protocol.py", "test_transfer_webhook.py", "test_ws_max_size.py"}
MESSAGE = (
    f"{MODEL} is missing. Run `bash scripts/fetch_models.sh` from voice-app/ "
    "(or set VOICE_APP_ALLOW_NO_MODEL=1 to skip the model-dependent tests)."
)


def allow_no_model() -> bool:
    return os.environ.get("VOICE_APP_ALLOW_NO_MODEL") == "1"


def pytest_sessionstart(session):
    if not MODEL.exists() and not allow_no_model():
        pytest.exit(MESSAGE, returncode=2)


def pytest_collection_modifyitems(config, items):
    if MODEL.exists() or not allow_no_model():
        return
    skip = pytest.mark.skip(reason=MESSAGE)
    for item in items:
        if Path(str(item.fspath)).name in NEEDS_MODEL:
            item.add_marker(skip)

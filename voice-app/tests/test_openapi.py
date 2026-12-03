"""The committed OpenAPI document matches the app (regenerate: see AGENTS.md)."""
import json
from pathlib import Path

from voice_app.app import create_app
from voice_app.config import Settings

DOC = Path(__file__).resolve().parents[1] / "docs" / "api" / "openapi.json"


def spec() -> dict:
    return create_app(Settings(tts_provider="mock")).openapi()


def test_committed_openapi_matches_app():
    assert json.loads(DOC.read_text()) == spec()


def test_healthz_and_metrics_documented():
    paths = spec()["paths"]
    assert "get" in paths["/healthz"]
    assert "get" in paths["/metrics"]

import pytest

from voice_app.config import Settings

KEYS = ["DIALOGUE_OUTBOUND", "DECISION_PROFILE", "DECISION_ENGINE_URL", "TTS_PROVIDER", "TTS_MODEL",
        "TTS_VOICE", "PUBLIC_WS_BASE", "DIALOGUE", "PORT"]


@pytest.fixture
def clean(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_settings_defaults(clean):
    s = Settings.from_env(load_dotenv_file=False)
    assert s.decision_profile == "gemini-default"
    assert s.dialogue == "u2_inbound"
    assert s.dialogue_outbound == "outbound_amd"
    assert s.port == 8100
    assert s.decision_engine_url == "http://localhost:8088"
    assert s.tts_provider == "gemini"
    assert s.tts_model and s.tts_voice
    assert s.public_ws_base == "ws://localhost:8100"


def test_blank_env_values_fall_back_to_defaults(clean):
    for k in KEYS:
        clean.setenv(k, "")
    s = Settings.from_env(load_dotenv_file=False)
    d = Settings()
    assert (s.decision_profile, s.decision_engine_url, s.tts_provider, s.tts_model,
            s.tts_voice, s.public_ws_base, s.dialogue, s.port) == (
        d.decision_profile, d.decision_engine_url, d.tts_provider, d.tts_model,
        d.tts_voice, d.public_ws_base, d.dialogue, d.port)


def test_overrides_and_trailing_slash(clean):
    clean.setenv("PORT", "9000")
    clean.setenv("PUBLIC_WS_BASE", "wss://x.example/")
    s = Settings.from_env(load_dotenv_file=False)
    assert s.port == 9000 and s.public_ws_base == "wss://x.example"


def test_create_app_without_settings_reads_env(monkeypatch):
    monkeypatch.setattr("voice_app.config.load_dotenv", lambda *a, **k: False)  # never read a developer's .env
    from voice_app.app import create_app
    monkeypatch.setenv("DIALOGUE", "confirm_only")
    monkeypatch.setenv("DECISION_PROFILE", "profile-a")
    app = create_app()  # factory mode: settings default to Settings.from_env()
    assert app.state.settings.dialogue == "confirm_only"
    assert app.state.settings.decision_profile == "profile-a"
    # lazy: env changed after import is picked up by the next call
    monkeypatch.setenv("DIALOGUE", "u2_inbound")
    monkeypatch.setenv("DECISION_PROFILE", "profile-b")
    app2 = create_app()
    assert app2.state.settings.dialogue == "u2_inbound"
    assert app2.state.settings.decision_profile == "profile-b"


def test_tts_timeout_default_and_override(clean):
    assert Settings().tts_timeout_s == 8.0
    assert Settings.from_env(load_dotenv_file=False).tts_timeout_s == 8.0
    clean.setenv("TTS_TIMEOUT_S", "3.5")
    assert Settings.from_env(load_dotenv_file=False).tts_timeout_s == 3.5


def test_dialogue_outbound_env(clean):
    clean.setenv("DIALOGUE_OUTBOUND", "confirm_only")
    assert Settings.from_env(load_dotenv_file=False).dialogue_outbound == "confirm_only"

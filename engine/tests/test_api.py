import base64

import pytest
import yaml
from fastapi.testclient import TestClient

from decision_engine.api import create_app
from tests.test_models import SPEC_EXAMPLE

PCM_1S = base64.b64encode(b"\x00\x00" * 8000).decode()
PCM_02S = base64.b64encode(b"\x00\x00" * 1600).decode()


def _req(**over):
    body = {**SPEC_EXAMPLE, "profile": "mock-default",
            "audio": {"format": "pcm_s16le", "sampleRate": 8000, "data": PCM_1S}}
    body.update(over)
    return body


@pytest.fixture
def client(tmp_path):
    profiles = {
        "mock-default": {"provider": "mock", "params": {"latency_ms": 0}},
        "mock-fanout": {"provider": "mock", "params": {"latency_ms": 0, "max_questions": 1}},
        "mock-strict": {"provider": "mock", "pad_short": False, "params": {"latency_ms": 0, "min_seconds": 1.0}},
        "mock-padded": {"provider": "mock", "params": {"latency_ms": 0, "min_seconds": 1.0}},
        "mock-extras-off": {"provider": "mock", "extras": "off",
                            "params": {"latency_ms": 0, "max_questions": 1, "extras": ["wants_human", "frustration"]}},
    }
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump(profiles))
    return TestClient(create_app(path))


def test_decide_spec_example(client):
    r = client.post("/v1/decide", json=_req())
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["answers"]) == {"intent", "wants_human", "frustration"}
    assert sum(body["answers"]["intent"]["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert body["provider"] == "mock" and body["requestId"]
    assert body["usage"]["audioSeconds"] == pytest.approx(1.0)
    assert set(body["latencyMs"]) == {"total", "vendor", "normalize"}


def test_unknown_profile_404(client):
    r = client.post("/v1/decide", json=_req(profile="nope"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_profile"


def test_providers_lists_profiles(client):
    r = client.get("/v1/providers")
    names = {p["profile"] for p in r.json()}
    assert "mock-default" in names
    assert client.get("/healthz").json() == {"ok": True}


def test_fanout_merges(client):
    r = client.post("/v1/decide", json=_req(profile="mock-fanout"))
    assert r.status_code == 200
    assert all(a["type"] != "refusal" for a in r.json()["answers"].values())


def test_extras_off_drops_extras_on_fanout(client):
    r = client.post("/v1/decide", json=_req(profile="mock-extras-off"))
    assert r.status_code == 200
    assert set(r.json()["answers"]) == {"intent"}


def test_short_clip_rejected_when_pad_off(client):
    r = client.post("/v1/decide", json=_req(profile="mock-strict",
                                            audio={"format": "pcm_s16le", "sampleRate": 8000, "data": PCM_02S}))
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported"


def test_short_clip_padded_by_default(client):
    r = client.post("/v1/decide", json=_req(profile="mock-padded",
                                            audio={"format": "pcm_s16le", "sampleRate": 8000, "data": PCM_02S}))
    assert r.status_code == 200
    assert r.json()["usage"]["audioSeconds"] == pytest.approx(1.0)


def test_bad_audio_is_422(client):
    r = client.post("/v1/decide", json=_req(audio={"format": "wav", "data": "bm90IGEgd2F2"}))
    assert r.status_code == 422 and r.json()["error"]["code"] == "bad_audio"


def test_provider_error_is_502(client, tmp_path):
    path = tmp_path / "p2.yaml"
    path.write_text(yaml.safe_dump({"gen": {"provider": "http_generic", "params": {"url": "http://127.0.0.1:9/x"}}}))
    r = TestClient(create_app(path)).post("/v1/decide", json=_req(profile="gen"))
    assert r.status_code == 502
    assert r.json()["error"] == {"code": "network", "vendor": "http_generic", "retryable": True}


def _confirm_body(profile):
    return {"profile": profile, "audio": {"format": "pcm_s16le", "sampleRate": 8000, "data": PCM_1S},
            "questions": {
                "confirm": {"type": "choice", "instructions": "Answer?",
                            "criteria": {"yes": "agrees", "no": "declines", "change": "other time", "other": "none"}},
                "wants_human": {"type": "noul", "instructions": "Human?"},
                "frustration": {"type": "score", "instructions": "Frustrated?",
                                "criteria": ["calm", "mild", "high", "angry"]}}}


@pytest.mark.parametrize("profile,choice,noul,score_peak", [
    ("mock-confirm-yes", "yes", 0.05, "0"),
    ("mock-confirm-human", "other", 0.95, "3"),
])
def test_shipped_confirm_profiles_are_deterministic(profile, choice, noul, score_peak):
    from decision_engine.profiles import DEFAULT_PROFILES_PATH
    c = TestClient(create_app(DEFAULT_PROFILES_PATH))
    body = c.post("/v1/decide", json=_confirm_body(profile)).json()
    a = body["answers"]
    assert a["confirm"]["choice"] == choice and a["confirm"]["probabilities"][choice] == pytest.approx(0.95)
    assert a["wants_human"]["noul"] == pytest.approx(noul)
    assert max(a["frustration"]["probabilities"], key=a["frustration"]["probabilities"].get) == score_peak

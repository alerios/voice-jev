import json
import wave
from pathlib import Path

from decision_engine.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _silent_wav(path: Path, seconds: float = 1.0) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * int(8000 * seconds))
    return path


def test_cli_mock_runs(tmp_path, capsys):
    wav = _silent_wav(tmp_path / "s.wav")
    code = main(["--profile", "mock-default", "--audio", str(wav), "--questions", str(ROOT / "questions/amd.yaml")])
    out = capsys.readouterr().out
    assert code == 0
    payload = json.loads(out[: out.rindex("}") + 1])
    assert "who" in payload
    assert "provider=mock" in out


def test_cli_reports_error_status(tmp_path, capsys):
    wav = _silent_wav(tmp_path / "s.wav")
    code = main(["--profile", "nope", "--audio", str(wav), "--questions", str(ROOT / "questions/amd.yaml")])
    assert code == 1
    assert "unknown_profile" in capsys.readouterr().out

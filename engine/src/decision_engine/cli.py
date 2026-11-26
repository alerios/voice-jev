"""decide-smoke: send one WAV + a question file to the engine and print the answers."""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import httpx
import yaml


def build_body(profile: str, audio: Path, questions_file: Path, state: str | None) -> dict:
    spec = yaml.safe_load(questions_file.read_text())
    return {
        "profile": profile,
        "state": state if state is not None else spec.get("state"),
        "audio": {"format": "wav", "data": base64.b64encode(audio.read_bytes()).decode()},
        "questions": spec["questions"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="decide-smoke", description=__doc__)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--audio", required=True, type=Path, help="WAV file (16-bit PCM)")
    ap.add_argument("--questions", required=True, type=Path, help="YAML with 'questions' (and optional 'state')")
    ap.add_argument("--state", help="overrides the state in the questions file")
    ap.add_argument("--url", help="running engine base URL; default runs in-process")
    args = ap.parse_args(argv)

    body = build_body(args.profile, args.audio, args.questions, args.state)
    if args.url:
        resp = httpx.post(args.url.rstrip("/") + "/v1/decide", json=body, timeout=30)
    else:
        from fastapi.testclient import TestClient

        from .api import create_app

        resp = TestClient(create_app()).post("/v1/decide", json=body)

    data = resp.json()
    if resp.status_code != 200:
        print(json.dumps(data, indent=2))
        print(f"status={resp.status_code}")
        return 1
    print(json.dumps(data["answers"], indent=2))
    print(f"provider={data['provider']} model={data['model']} total_ms={data['latencyMs']['total']} "
          f"vendor_ms={data['latencyMs']['vendor']} est_usd={data['usage']['estUsd']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

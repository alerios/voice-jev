"""Client for the decision engine's POST /v1/decide. Never raises."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import httpx


@dataclass
class DecideResult:
    ok: bool
    answers: dict = field(default_factory=dict)
    latency_ms: int = 0
    est_usd: float = 0.0
    error: str | None = None


class DecideClient:
    def __init__(self, base_url: str, profile: str, timeout_s: float = 4.0):
        self.base_url = base_url.rstrip("/")
        self.profile = profile
        self.timeout_s = timeout_s

    async def decide(self, pcm16k: bytes, state: str, questions: dict) -> DecideResult:
        body = {
            "profile": self.profile,
            "state": state,
            "audio": {
                "format": "pcm_s16le",
                "sampleRate": 16000,
                "data": base64.b64encode(pcm16k).decode("ascii"),
            },
            "questions": questions,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as c:
                resp = await c.post(f"{self.base_url}/v1/decide", json=body)
        except httpx.TimeoutException:
            return DecideResult(ok=False, error="timeout")
        except httpx.HTTPError as e:
            return DecideResult(ok=False, error=f"connection_error:{type(e).__name__}")
        try:
            data = resp.json()
        except ValueError:
            data = None
        if resp.status_code != 200 or not isinstance(data, dict):
            code = None
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                code = data["error"].get("code")
            return DecideResult(ok=False, error=str(code or f"http_{resp.status_code}"))
        lat = data.get("latencyMs") or {}
        usage = data.get("usage") or {}
        return DecideResult(
            ok=True,
            answers=data.get("answers") or {},
            latency_ms=int(lat.get("total") or 0),
            est_usd=float(usage.get("estUsd") or 0.0),
        )

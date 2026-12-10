"""Client for the decision engine's POST /v1/decide. Never raises."""
from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass, field

import httpx

from .audio import SAMPLE_RATE

log = logging.getLogger(__name__)


@dataclass
class DecideResult:
    ok: bool
    answers: dict = field(default_factory=dict)
    latency_ms: int = 0
    est_usd: float = 0.0
    error: str | None = None


class DecideClient:
    def __init__(self, base_url: str, profile: str, timeout_s: float = 4.0, max_inflight: int = 10,
                 http: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self.profile = profile
        self.timeout_s = timeout_s
        self.max_inflight = max(1, max_inflight)
        self._http = http  # shared client owned by the caller; None = one short-lived client per call
        self._waiting = 0
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()  # created lazily in the running loop
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self.max_inflight), loop
        return self._sem

    async def decide(self, pcm: bytes, state: str, questions: dict) -> DecideResult:
        body = {
            "profile": self.profile,
            "state": state,
            "audio": {
                "format": "pcm_s16le",
                "sampleRate": SAMPLE_RATE,
                "data": base64.b64encode(pcm).decode("ascii"),
            },
            "questions": questions,
        }
        try:
            self._waiting += 1
            if self._waiting > 2 * self.max_inflight:
                log.warning("decide queue is deep: %d waiting (max inflight %d)", self._waiting, self.max_inflight)
            try:
                await self._semaphore().acquire()
            finally:
                self._waiting -= 1
            try:  # queueing above counts toward the turn's speechEndToDecisionMs
                if self._http is not None:
                    resp = await self._http.post(f"{self.base_url}/v1/decide", json=body, timeout=self.timeout_s)
                else:
                    async with httpx.AsyncClient(timeout=self.timeout_s) as c:
                        resp = await c.post(f"{self.base_url}/v1/decide", json=body)
            finally:
                self._semaphore().release()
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

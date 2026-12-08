"""System One passthrough for localhost / Jev-compatible decision servers.

This is the swap-test template: a future Bedrock or on-prem decider that
speaks System One needs only a profile pointing here.
"""
from __future__ import annotations

import logging
import os
import time
from urllib.parse import urlsplit

import httpx

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult
from .http import input_tokens_from, json_body, post_with_retry, questions_json, require_env, wav_data_url

log = logging.getLogger(__name__)


def build_request(model: str, wav: bytes, questions: dict[str, Question], state: str | None) -> dict:
    body = {"model": model, "audio": [wav_data_url(wav)], "questions": questions_json(questions)}
    if state:
        body["state"] = state
    return body


def parse_response(data: dict, model: str, vendor_ms: int) -> ProviderResult:
    inner = data.get("result", data) if isinstance(data.get("result"), dict) else data
    answers = inner.get("answers")
    if not isinstance(answers, dict):
        raise ProviderError("bad_response", 502, False, "http_generic", "response has no answers map")
    return ProviderResult(answers=answers, model=inner.get("model", model), vendor_ms=vendor_ms,
                          input_tokens=input_tokens_from(inner.get("usage")))


class UrlPool:
    """Least in-flight URL first, ties round-robin; a URL marked down is skipped for `down_s`
    (unless every URL is down). Used from one asyncio loop per process, so no locks."""

    def __init__(self, urls: list[str], down_s: float = 5.0):
        self.urls = list(urls)
        self.down_s = down_s
        self.inflight = {u: 0 for u in self.urls}
        self._down_until: dict[str, float] = {}
        self._rr = 0

    def acquire(self) -> str:
        now = time.monotonic()
        live = [u for u in self.urls if self._down_until.get(u, 0.0) <= now]
        candidates = live or self.urls
        low = min(self.inflight[u] for u in candidates)
        n = len(self.urls)
        for i in range(n):  # first least-loaded candidate at or after the round-robin cursor
            idx = (self._rr + i) % n
            u = self.urls[idx]
            if u in candidates and self.inflight[u] == low:
                self._rr = (idx + 1) % n
                self.inflight[u] += 1
                return u
        raise AssertionError("unreachable")

    def release(self, url: str) -> None:
        if self.inflight.get(url, 0) > 0:
            self.inflight[url] -= 1

    def mark_down(self, url: str) -> None:
        self._down_until[url] = time.monotonic() + self.down_s


def _is_connect_failure(e: ProviderError) -> bool:
    return isinstance(e.__cause__, (httpx.ConnectError, httpx.ConnectTimeout))


class HttpGenericProvider:
    name = "http_generic"

    def __init__(self, model: str | None, params: dict):
        self.model = model or "generic"
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset(params.get("native_types", ["noul", "choice", "score"])),
            max_questions=int(params.get("max_questions", 64)),
            min_seconds=float(params.get("min_seconds", 0.0)),
            max_seconds=float(params.get("max_seconds", 300.0)),
            accepts_state=True,
            self_hosted=True,
            data_leaves_network=False,
            max_options=params.get("max_options"),
            max_levels=params.get("max_levels"),
        )
        self.cost = CostModel(float(params.get("usd_per_m_input_tokens", 0.0)))
        self._url_pool: UrlPool | None = None
        self._pool_key: tuple[str, ...] = ()

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(float(self.params.get("timeout_s", 10)),
                             connect=float(self.params.get("connect_timeout_s", 3.0)))

    def _urls(self) -> list[str]:
        """params.urls, env HTTP_GENERIC_URLS (comma-separated), params.url, env HTTP_GENERIC_URL."""
        urls = self.params.get("urls")
        if not urls and os.environ.get("HTTP_GENERIC_URLS"):
            urls = os.environ["HTTP_GENERIC_URLS"].split(",")
        if not urls:
            urls = [self.params.get("url") or os.environ.get("HTTP_GENERIC_URL")]
        return [u.strip() for u in urls if u and u.strip()]

    def _pool(self) -> UrlPool:
        urls = self._urls()
        if not urls:
            raise ProviderError("missing_url", 500, False, self.name,
                                "set params.urls/url, HTTP_GENERIC_URLS or HTTP_GENERIC_URL")
        if self._url_pool is None or self._pool_key != tuple(urls):
            self._url_pool, self._pool_key = UrlPool(urls, float(self.params.get("down_s", 5.0))), tuple(urls)
        return self._url_pool

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        pool = self._pool()
        headers = {}
        if self.params.get("api_key_env"):
            headers["Authorization"] = f"Bearer {require_env(self.params['api_key_env'], self.name)}"
        body = build_request(self.model, wav, questions, state)
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout()) as client:
            resp = None
            attempts = 2 if len(set(pool.urls)) > 1 else 1  # a single URL is never retried on connect failure
            for attempt in range(attempts):  # a connect failure marks the URL down and retries once on the next
                url = pool.acquire()
                try:
                    resp = await post_with_retry(client, url, vendor=self.name, headers=headers, json=body)
                    break
                except ProviderError as e:
                    if not _is_connect_failure(e):
                        raise
                    pool.mark_down(url)
                    last = attempt == attempts - 1
                    parts = urlsplit(url)
                    log.warning("http_generic: connect failure to %s:%s%s", parts.hostname, parts.port,
                                "" if last else ", failing over")
                    if last:
                        raise
                finally:
                    pool.release(url)
        return parse_response(json_body(resp, self.name), self.model, int((time.perf_counter() - t0) * 1000))

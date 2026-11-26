"""System One passthrough for localhost / Jev-compatible decision servers.

This is the swap-test template: a future Bedrock or on-prem decider that
speaks System One needs only a profile pointing here.
"""
from __future__ import annotations

import os
import time

import httpx

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult
from .http import input_tokens_from, json_body, post_with_retry, questions_json, require_env, wav_data_url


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

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        url = self.params.get("url") or os.environ.get("HTTP_GENERIC_URL")
        if not url:
            raise ProviderError("missing_url", 500, False, self.name, "set params.url or HTTP_GENERIC_URL")
        headers = {}
        if self.params.get("api_key_env"):
            headers["Authorization"] = f"Bearer {require_env(self.params['api_key_env'], self.name)}"
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=float(self.params.get("timeout_s", 10))) as client:
            resp = await post_with_retry(client, url, vendor=self.name, headers=headers,
                                         json=build_request(self.model, wav, questions, state))
        return parse_response(json_body(resp, self.name), self.model, int((time.perf_counter() - t0) * 1000))

"""Google Gemini Decision 1 (Decisions API).

Field names follow the vendor's public docs; they were read through a
summariser, so spike S4 confirms them on a real call. All wire mapping is
in build_request / parse_response.
"""
from __future__ import annotations

import base64
import time

import httpx

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult
from .http import input_tokens_from, json_body, post_with_retry, questions_json, require_env

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
VENDOR = "gemini_decision"


def build_request(model: str, wav: bytes, questions: dict[str, Question], state: str | None) -> dict:
    blocks: list[dict] = []
    if state:
        blocks.append({"type": "text", "text": state})
    blocks.append({"type": "audio", "data": base64.b64encode(wav).decode(), "mime_type": "audio/wav"})
    return {"model": model, "input": blocks, "questions": questions_json(questions)}


def parse_response(data: dict, model: str, vendor_ms: int) -> ProviderResult:
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise ProviderError("bad_response", 502, False, VENDOR, "response has no answers map")
    return ProviderResult(answers=answers, model=data.get("model", model), vendor_ms=vendor_ms,
                          input_tokens=input_tokens_from(data.get("usage")))


class GeminiDecisionProvider:
    name = VENDOR

    def __init__(self, model: str | None, params: dict):
        self.model = model or "gemini-decision-1"
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset({"noul", "choice", "score"}), max_questions=1000,
            min_seconds=float(params.get("min_seconds", 0.1)), max_seconds=600.0,
            accepts_state=True, self_hosted=False, data_leaves_network=True,
            max_options=255, max_levels=255,
        )
        self.cost = CostModel(usd_per_m_input_tokens=0.10)

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        key = require_env("GEMINI_API_KEY", VENDOR)
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=float(self.params.get("timeout_s", 10))) as client:
            resp = await post_with_retry(client, self.params.get("url", URL), vendor=VENDOR,
                                         headers={"x-goog-api-key": key},
                                         json=build_request(self.model, wav, questions, state))
        return parse_response(json_body(resp, VENDOR), self.model, int((time.perf_counter() - t0) * 1000))

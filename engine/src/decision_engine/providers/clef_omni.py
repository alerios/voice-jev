"""Cloudflare Workers AI @cf/cloudflare/clef-omni (System One + audio data URLs)."""
from __future__ import annotations

import time

import httpx

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult
from .http import input_tokens_from, json_body, post_with_retry, questions_json, require_env, wav_data_url

URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/clef-omni"
VENDOR = "clef_omni"


def build_request(model: str, wav: bytes, questions: dict[str, Question], state: str | None) -> dict:
    body = {"model": model, "audio": [wav_data_url(wav)], "questions": questions_json(questions)}
    if state:
        body["state"] = state
    return body


def parse_response(data: dict, model: str, vendor_ms: int) -> ProviderResult:
    result = data.get("result") if isinstance(data.get("result"), dict) else data
    answers = result.get("answers")
    if not isinstance(answers, dict):
        raise ProviderError("bad_response", 502, False, VENDOR, "response has no answers map")
    return ProviderResult(answers=answers, model=model, vendor_ms=vendor_ms,
                          input_tokens=input_tokens_from(result.get("usage")))


class ClefOmniProvider:
    name = VENDOR

    def __init__(self, model: str | None, params: dict):
        self.model = model or "clef-omni"
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset({"noul", "choice", "score"}), max_questions=64,
            min_seconds=float(params.get("min_seconds", 0.1)), max_seconds=300.0,
            accepts_state=True, self_hosted=False, data_leaves_network=True,
            max_options=255, max_levels=10,
        )
        self.cost = CostModel(usd_per_m_input_tokens=0.15, audio_tokens_per_second=13)

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        account = require_env("CLOUDFLARE_ACCOUNT_ID", VENDOR)
        token = require_env("CLOUDFLARE_API_TOKEN", VENDOR)
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=float(self.params.get("timeout_s", 10))) as client:
            resp = await post_with_retry(client, URL.format(account=account), vendor=VENDOR,
                                         headers={"Authorization": f"Bearer {token}"},
                                         json=build_request(self.model, wav, questions, state))
        return parse_response(json_body(resp, VENDOR), self.model, int((time.perf_counter() - t0) * 1000))

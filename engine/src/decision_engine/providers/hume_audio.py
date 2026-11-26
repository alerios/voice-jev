"""Hume Audio Decisions (multipart: request JSON + one WAV file)."""
from __future__ import annotations

import json
import time

import httpx

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult, UnsupportedError
from .http import input_tokens_from, json_body, post_with_retry, require_env

URL = "https://api.cloud.hume.ai/v0/decisions/file"
VENDOR = "hume_audio"
MAX_QUESTIONS, MAX_OPTIONS, MAX_NAME, MAX_DESC, MAX_INSTR, MAX_CONTEXT = 20, 20, 50, 100, 500, 1000


def build_request(questions: dict[str, Question], state: str | None) -> dict:
    if len(questions) > MAX_QUESTIONS:
        raise UnsupportedError(f"hume accepts at most {MAX_QUESTIONS} questions")
    out: dict[str, dict] = {}
    for qid, q in questions.items():
        if len(q.instructions) > MAX_INSTR:
            raise UnsupportedError(f"question {qid}: instructions longer than {MAX_INSTR} chars")
        item: dict = {"type": q.type, "instructions": q.instructions}
        if q.type == "choice":
            if len(q.criteria) > MAX_OPTIONS:
                raise UnsupportedError(f"question {qid}: hume accepts at most {MAX_OPTIONS} options")
            for name in q.criteria:
                if len(name) > MAX_NAME:
                    raise UnsupportedError(f"question {qid}: option name {name[:20]!r}... longer than {MAX_NAME} chars")
            item["criteria"] = [{"name": n, "description": d[:MAX_DESC]} for n, d in q.criteria.items()]
        elif q.criteria is not None:
            item["criteria"] = q.criteria
        out[qid] = item
    req: dict = {"questions": out}
    if state:
        req["context"] = state[:MAX_CONTEXT]
    return req


def parse_response(data: dict, model: str, vendor_ms: int) -> ProviderResult:
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise ProviderError("bad_response", 502, False, VENDOR, "response has no answers map")
    return ProviderResult(answers=answers, model=model, vendor_ms=vendor_ms,
                          input_tokens=input_tokens_from(data.get("received")),
                          extra={"run_id": data.get("run_id")})


class HumeAudioProvider:
    name = VENDOR

    def __init__(self, model: str | None, params: dict):
        self.model = model or "hume-audio-decisions"
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset({"noul", "choice", "score"}), max_questions=MAX_QUESTIONS,
            min_seconds=1.0, max_seconds=300.0, accepts_state=True, self_hosted=False,
            data_leaves_network=True, max_option_name=MAX_NAME, max_options=MAX_OPTIONS, max_levels=10,
        )
        self.cost = CostModel()  # price not published; see spike S4

    def validate(self, questions: dict[str, Question]) -> None:
        build_request(questions, None)

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        request = build_request(questions, state)  # validates before any key or network use
        key = require_env("HUME_API_KEY", VENDOR)
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=float(self.params.get("timeout_s", 15))) as client:
            resp = await post_with_retry(client, self.params.get("url", URL), vendor=VENDOR,
                                         headers={"X-Hume-Api-Key": key},
                                         files={"request": (None, json.dumps(request), "application/json"),
                                                "file": ("clip.wav", wav, "audio/wav")})
        return parse_response(json_body(resp, VENDOR), self.model, int((time.perf_counter() - t0) * 1000))

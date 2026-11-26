"""Deterministic provider for tests, load and offline demos."""
from __future__ import annotations

import asyncio
import hashlib

from ..models import Question
from .base import Capabilities, CostModel, ProviderResult


class MockProvider:
    name = "mock"

    def __init__(self, model: str | None, params: dict):
        self.model = model or "mock"
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset({"noul", "choice", "score"}),
            max_questions=int(params.get("max_questions", 64)),
            min_seconds=float(params.get("min_seconds", 0.0)),
            max_seconds=float(params.get("max_seconds", 600.0)),
            accepts_state=True,
            self_hosted=True,
            data_leaves_network=False,
        )
        self.cost = CostModel()

    def _peaked(self, options: list[str], idx: int) -> dict[str, float]:
        rest = 0.15 / (len(options) - 1)
        return {o: 0.85 if i == idx else rest for i, o in enumerate(options)}

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        latency = int(self.params.get("latency_ms", 5))
        if latency:
            await asyncio.sleep(latency / 1000)
        fixed = self.params.get("fixed")
        if isinstance(fixed, dict):
            return ProviderResult(answers={k: v for k, v in fixed.items() if k in questions}, model=self.model,
                                  vendor_ms=latency)
        seed = int.from_bytes(hashlib.sha256(wav).digest()[:4], "big")
        answers: dict[str, dict] = {}
        for qid, q in questions.items():
            if q.type == "noul":
                answers[qid] = {"type": "noul", "noul": 0.1}
            elif q.type == "choice":
                answers[qid] = {"type": "choice", "probabilities": self._peaked(q.options, seed % len(q.options))}
            else:
                answers[qid] = {"type": "score",
                                "probabilities": {str(i): p for i, p in enumerate(self._peaked(q.options, 0).values())}}
        return ProviderResult(answers=answers, model=self.model, vendor_ms=latency)

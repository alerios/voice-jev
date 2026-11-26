"""Provider interface shared by every decision vendor adapter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..models import Question


@dataclass(frozen=True)
class Capabilities:
    native_types: frozenset[str]
    max_questions: int
    min_seconds: float
    max_seconds: float
    accepts_state: bool
    self_hosted: bool
    data_leaves_network: bool
    max_option_name: int | None = None
    max_options: int | None = None
    max_levels: int | None = None

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["native_types"] = sorted(self.native_types)
        return d


@dataclass(frozen=True)
class CostModel:
    usd_per_m_input_tokens: float = 0.0
    audio_tokens_per_second: float = 0.0

    def estimate(self, input_tokens: int | None, audio_seconds: float) -> float:
        tokens = input_tokens if input_tokens is not None else audio_seconds * self.audio_tokens_per_second
        return tokens * self.usd_per_m_input_tokens / 1_000_000


@dataclass
class ProviderResult:
    answers: dict[str, dict]
    model: str
    vendor_ms: int
    input_tokens: int | None = None
    extra: dict = field(default_factory=dict)


class ProviderError(Exception):
    def __init__(self, code: str, status: int, retryable: bool, vendor: str, message: str = ""):
        super().__init__(message or code)
        self.code, self.status, self.retryable, self.vendor = code, status, retryable, vendor


class UnsupportedError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class DecisionProvider(Protocol):
    name: str
    capabilities: Capabilities
    cost: CostModel

    async def decide(
        self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None
    ) -> ProviderResult: ...

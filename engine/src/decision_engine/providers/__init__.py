"""Provider registry. A new vendor = one module here + one entry + one profile."""
from __future__ import annotations

from .base import DecisionProvider
from .mock import MockProvider

REGISTRY: dict[str, type] = {
    "mock": MockProvider,
}


def build_provider(kind: str, model: str | None, params: dict) -> DecisionProvider:
    if kind not in REGISTRY:
        raise KeyError(f"unknown provider kind: {kind}")
    return REGISTRY[kind](model, params)

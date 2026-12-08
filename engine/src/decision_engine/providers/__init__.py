"""Provider registry. A new vendor = one module here + one entry + one profile."""
from __future__ import annotations

from .base import DecisionProvider
from .clef_omni import ClefOmniProvider
from .duplexjev import DuplexJevProvider
from .gemini_decision import GeminiDecisionProvider
from .http_generic import HttpGenericProvider
from .hume_audio import HumeAudioProvider
from .mock import MockProvider
from .qwen_audio_jev import QwenAudioJevProvider

REGISTRY: dict[str, type] = {
    "mock": MockProvider,
    "http_generic": HttpGenericProvider,
    "gemini_decision": GeminiDecisionProvider,
    "clef_omni": ClefOmniProvider,
    "hume_audio": HumeAudioProvider,
    "duplexjev": DuplexJevProvider,
    "qwen_audio_jev": QwenAudioJevProvider,
}


def build_provider(kind: str, model: str | None, params: dict) -> DecisionProvider:
    if kind not in REGISTRY:
        raise KeyError(f"unknown provider kind: {kind}")
    return REGISTRY[kind](model, params)

"""profiles.yaml: profile name -> provider, model and parameters."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[2] / "profiles.yaml"


class Profile(BaseModel):
    name: str
    provider: str
    model: str | None = None
    params: dict = Field(default_factory=dict)
    extras: Literal["on", "off"] = "on"
    pad_short: bool = True


def load_profiles(path: Path) -> dict[str, Profile]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return {name: Profile(name=name, **cfg) for name, cfg in data.items()}


def default_profile_name() -> str:
    return os.environ.get("DECISION_DEFAULT_PROFILE", "mock-default")

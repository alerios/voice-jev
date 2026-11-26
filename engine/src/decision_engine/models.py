"""Wire contract for POST /v1/decide (System One shape plus audio)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

QuestionType = Literal["noul", "choice", "score"]


class AudioIn(BaseModel):
    format: Literal["pcm_s16le", "wav", "mulaw"]
    sampleRate: int = Field(8000, gt=0)
    data: str  # base64


class Question(BaseModel):
    type: QuestionType
    instructions: str = Field(min_length=1)
    criteria: dict[str, str] | list[str] | None = None

    @model_validator(mode="after")
    def _check_criteria(self) -> "Question":
        if self.type == "choice":
            if not isinstance(self.criteria, dict) or len(self.criteria) < 2:
                raise ValueError("choice criteria must be a map with at least 2 options")
        elif self.type == "score":
            if not isinstance(self.criteria, list) or len(self.criteria) < 2:
                raise ValueError("score criteria must be a list with at least 2 levels")
        return self

    @property
    def options(self) -> list[str]:
        """Option ids (choice) or level labels (score); empty for noul."""
        if isinstance(self.criteria, dict):
            return list(self.criteria)
        if isinstance(self.criteria, list):
            return list(self.criteria)
        return []


class DecideRequest(BaseModel):
    profile: str | None = None
    state: str | None = None
    audio: AudioIn
    preprocess: Literal["none"] = "none"
    questions: dict[str, Question] = Field(min_length=1)


Answer = dict[str, Any]


class DecideResponse(BaseModel):
    answers: dict[str, Answer]
    provider: str
    model: str
    latencyMs: dict[str, int]
    usage: dict[str, float | int | None]
    requestId: str

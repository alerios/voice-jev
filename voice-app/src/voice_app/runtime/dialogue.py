"""Declarative dialogue YAML: loading and validation (design section 5.4)."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

ACTIONS = {"end_call", "transfer_call"}
EFFECTS = {"book", "cancel"}
RESERVED = {"other", "wants_human", "frustration"}


class DialogueError(ValueError):
    pass


class Question(BaseModel):
    id: str
    type: str = "choice"
    instructions: str
    options: dict[str, str]


class ListenSpec(BaseModel):
    mode: str = "utterance"
    windowMs: int = 3000
    question: Question
    dtmf: dict[str, str] = Field(default_factory=dict)


class Option(BaseModel):
    next: str
    threshold: float | None = None
    effect: str | None = None  # book | cancel: a backend call on this answer
    slot: int | None = None  # 1..3: remember the offered slot the caller picked
    ack: str | None = None  # spoken before the next node's prompt


class Node(BaseModel):
    say: list[str] = Field(default_factory=list)
    bargeIn: bool = True
    listen: ListenSpec | None = None
    options: dict[str, Option] = Field(default_factory=dict)
    threshold: float | None = None
    next: str | None = None  # say-only nodes
    action: str | None = None
    reason: str = "completed"
    prefetch: str | None = None  # "slots": fetch offered slots from the backend before speaking


class Dialogue(BaseModel):
    name: str = ""
    start: str
    slot: str | None = None  # fixed slot (confirm-only dialogue)
    nodes: dict[str, Node]


def _validate(d: Dialogue) -> None:
    if d.start not in d.nodes:
        raise DialogueError(f"start node '{d.start}' is not defined")
    for nid, n in d.nodes.items():
        where = f"node '{nid}'"
        if n.action is not None and n.action not in ACTIONS:
            raise DialogueError(f"{where}: bad action '{n.action}' (allowed: {sorted(ACTIONS)})")
        if n.next is not None and n.next not in d.nodes:
            raise DialogueError(f"{where}: unknown next node '{n.next}'")
        if n.listen is None:
            if n.options:
                raise DialogueError(f"{where}: options without a listen block")
            if n.action is None and n.next is None:
                raise DialogueError(f"{where}: needs a listen block, an action or a next node")
            continue
        if n.action is not None:
            raise DialogueError(f"{where}: a listening node cannot have an action")
        opts = n.listen.question.options
        if not opts:
            raise DialogueError(f"{where}: missing option list for question '{n.listen.question.id}'")
        if n.listen.question.type != "choice":
            raise DialogueError(f"{where}: only choice questions are supported")
        for o in opts:
            if o in RESERVED:
                raise DialogueError(f"{where}: option '{o}' is added implicitly, do not declare it")
            if o not in n.options:
                raise DialogueError(f"{where}: missing option handler for '{o}' (needs next)")
        for o, spec in n.options.items():
            if o not in opts:
                raise DialogueError(f"{where}: handler for '{o}' which is not a declared option")
            if spec.next not in d.nodes:
                raise DialogueError(f"{where}: option '{o}' has unknown next node '{spec.next}'")
            if spec.effect is not None and spec.effect not in EFFECTS:
                raise DialogueError(f"{where}: option '{o}' has bad action '{spec.effect}'")
            if spec.slot is not None and spec.slot not in (1, 2, 3):
                raise DialogueError(f"{where}: option '{o}' slot must be 1..3")
        for digit, o in n.listen.dtmf.items():
            if o not in opts:
                raise DialogueError(f"{where}: dtmf '{digit}' maps to missing option '{o}'")


def load(name: str) -> Dialogue:
    """`name` is a bundled dialogue ('u2_inbound') or a path to a YAML file."""
    path = Path(name)
    if not path.suffix:
        path = Path(__file__).resolve().parent.parent / "dialogues" / f"{name}.yaml"
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as e:
        raise DialogueError(f"cannot read dialogue {name}: {e}") from e
    except yaml.YAMLError as e:
        raise DialogueError(f"invalid YAML in {name}: {e}") from e
    try:
        d = Dialogue.model_validate({"name": path.stem, **(raw or {})})
    except ValidationError as e:
        raise DialogueError(f"invalid dialogue {name}: {e}") from e
    _validate(d)
    return d

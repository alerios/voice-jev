"""Declarative dialogue YAML: loading and validation (design section 5.4)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ACTIONS = {"end_call", "transfer_call"}
EFFECTS = {"book", "cancel"}
FALLBACK_LITERALS = {"transfer", "end"}
RESERVED_QUESTION_IDS = {"wants_human", "frustration"}
RESERVED = {"other", "wants_human", "frustration"}


class DialogueError(ValueError):
    pass


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    type: str = "choice"
    instructions: str
    options: dict[str, str]


class ListenSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["utterance", "window", "silence"] = "utterance"
    windowMs: int = 3000
    question: Question | None = None  # required unless mode is "silence"
    dtmf: dict[str, str] = Field(default_factory=dict)
    extras: bool = True  # False: no wants_human / frustration questions and no wants_human transfer
    reprompt: bool = True  # False: low confidence / no input go straight to onLowConfidence / onNoInput
    noInputMs: int | None = None  # overrides Listen.noInputTimeoutMs
    maxUtteranceMs: int | None = None
    endSilenceMs: int | None = None  # trailing silence that ends an utterance (None = 600 ms detector default)
    silenceMs: int = 1200  # silence mode only
    maxWaitMs: int = 20000  # silence mode only
    state: str | None = None  # decide state for this node (replaces the generated "Agent asked" text)


class Option(BaseModel):
    model_config = ConfigDict(extra="forbid")

    next: str
    threshold: float | None = None
    effect: str | None = None  # book | cancel: a backend call on this answer
    slot: int | None = None  # 1..3: remember the offered slot the caller picked
    ack: str | None = None  # spoken before the next node's prompt


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")

    say: list[str] = Field(default_factory=list)
    bargeIn: bool = True
    listen: ListenSpec | None = None
    options: dict[str, Option] = Field(default_factory=dict)
    threshold: float | None = None
    next: str | None = None  # say-only nodes
    action: str | None = None
    reason: str = "completed"
    onLowConfidence: str | None = None  # node id | "transfer" | "end": replaces the step after the one re-prompt
    onNoInput: str | None = None
    onError: str | None = None
    prefetch: str | None = None  # "slots": fetch offered slots from the backend before speaking


class Dialogue(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
        for fld in ("onLowConfidence", "onNoInput", "onError"):
            v = getattr(n, fld)
            if v is not None and v not in FALLBACK_LITERALS and v not in d.nodes:
                raise DialogueError(f"{where}: {fld} references unknown node '{v}'")
        if n.listen is None:
            if n.options:
                raise DialogueError(f"{where}: options without a listen block")
            if n.action is None and n.next is None:
                raise DialogueError(f"{where}: needs a listen block, an action or a next node")
            continue
        if n.action is not None:
            raise DialogueError(f"{where}: a listening node cannot have an action")
        ls = n.listen
        for fld in ("noInputMs", "maxUtteranceMs", "endSilenceMs"):
            v = getattr(ls, fld)
            if v is not None and v <= 0:
                raise DialogueError(f"{where}: {fld} must be > 0")
        if n.listen.mode == "silence":
            unused = [f for f, v in (
                ("dtmf", ls.dtmf), ("onLowConfidence", n.onLowConfidence), ("onNoInput", n.onNoInput),
                ("onError", n.onError), ("threshold", n.threshold), ("noInputMs", ls.noInputMs),
                ("maxUtteranceMs", ls.maxUtteranceMs), ("endSilenceMs", ls.endSilenceMs)) if v]
            if "reprompt" in ls.model_fields_set:
                unused.append("reprompt")
            if unused:
                raise DialogueError(f"{where}: a silence-mode node cannot use {', '.join(unused)}")
            if ls.silenceMs <= 0 or ls.maxWaitMs < ls.silenceMs:
                raise DialogueError(f"{where}: needs silenceMs > 0 and maxWaitMs >= silenceMs")
            if n.listen.question is not None:
                raise DialogueError(f"{where}: a silence-mode node cannot have a question")
            if n.options:
                raise DialogueError(f"{where}: a silence-mode node cannot have options")
            if n.next is None:
                raise DialogueError(f"{where}: a silence-mode node needs a next node")
            continue
        silence_only = sorted({"silenceMs", "maxWaitMs"} & ls.model_fields_set)
        if silence_only:
            raise DialogueError(f"{where}: {', '.join(silence_only)} only apply to mode: silence")
        if not ls.reprompt and (n.onLowConfidence is None or n.onNoInput is None):
            raise DialogueError(f"{where}: reprompt false needs both onLowConfidence and onNoInput")
        if n.listen.question is None:
            raise DialogueError(f"{where}: a listening node needs a question")
        if n.listen.question.id in RESERVED_QUESTION_IDS:
            raise DialogueError(f"{where}: question id '{n.listen.question.id}' is reserved")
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
            if spec.slot is not None and n.prefetch != "slots":
                raise DialogueError(f"{where}: option '{o}' uses slot but the node has no 'prefetch: slots'")
        for digit, o in n.listen.dtmf.items():
            if o not in opts:
                raise DialogueError(f"{where}: dtmf '{digit}' maps to missing option '{o}'")


def _check_say_only_cycles(d: Dialogue) -> None:
    for start in d.nodes:
        seen, cur = set(), start
        while cur is not None and d.nodes[cur].listen is None and d.nodes[cur].action is None:
            if cur in seen:
                raise DialogueError(f"say-only nodes form a cycle through '{cur}'")
            seen.add(cur)
            cur = d.nodes[cur].next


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
    _check_say_only_cycles(d)
    return d

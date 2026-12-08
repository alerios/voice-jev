"""Dialogue runner: drives Turns from a Dialogue, applying thresholds (the only place they live)."""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable

from ..turns import Action, Decision, Listen, Turn, TurnEnded
from .dialogue import Dialogue, Node

log = logging.getLogger(__name__)

OTHER = "Anything else, unclear, silence or noise"
TRANSFER_SAY = "Transferring you to an agent now."
WANTS_HUMAN_THRESHOLD = 0.8
DEFAULT_PROMPT_REPEAT = "Sorry, I didn't catch that."
NO_INPUT_REPEAT = "Sorry, I didn't hear anything."


class Runner:
    """`on_result` is awaited by a single dispatcher (sequential, may block); the runner keeps no
    assumption beyond that. Results for a turn that is no longer current are ignored."""

    def __init__(
        self,
        dialogue: Dialogue,
        backends,
        log_,
        send_turn: Callable[[Turn], None],
        end_call: Callable[[str], Awaitable[None]],
        threshold: float = 0.80,
        caller: str = "",
    ):
        self.dialogue, self.backends, self.log = dialogue, backends, log_
        self._send, self._end = send_turn, end_call
        self.threshold = threshold
        self.caller = caller
        self.ctx: dict[str, str] = {}
        self._seq = 0
        self._turn: Turn | None = None
        self._node_id = ""
        self._low = 0
        self._noinput = 0
        self._booked = False
        self._finished = False
        self.transfer_reason: str | None = None
        self._failed = False
        self._slots: list[str] = []
        self._pending_ack: list[str] = []

    # ---- public --------------------------------------------------------------------------------

    async def start(self) -> None:
        try:
            await self._start()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._fail("start", e)

    async def _start(self) -> None:
        appt = self.backends.current(self.caller)
        self.ctx.update(date=appt.get("date", ""), provider=appt.get("provider", ""), appt_id=appt.get("id", ""))
        if self.dialogue.slot:
            self.ctx["slot"] = self.dialogue.slot
        self._enter(self.dialogue.start)

    async def on_result(self, result: Decision | TurnEnded) -> None:
        try:
            await self._on_result(result)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._fail("on_result", e)

    def _fail(self, where: str, e: Exception) -> None:
        """Last resort: never leave the caller in silence. Logs the exception type only, transfers once."""
        if self._finished or self._failed:
            return
        self._failed = True
        log.error("runner %s failed: %s", where, type(e).__name__)
        try:
            self.log.turn(turnId=self._turn.turnId if self._turn else "-", node=self._node_id,
                          outcome="runner_error", error=f"{where}: {type(e).__name__}")
            self._transfer()
        except Exception:
            log.error("runner could not transfer after %s failure", where)

    async def _on_result(self, result: Decision | TurnEnded) -> None:
        if self._finished or self._turn is None or result.turnId != self._turn.turnId:
            return  # stale (or duplicate: a handled turn is always replaced)
        node = self.dialogue.nodes[self._node_id]
        if isinstance(result, TurnEnded):
            await self._ended(node, result)
            return
        self._turn_log(node, result)
        if result.source == "silence":
            self._enter(node.next)
        elif result.source == "noInput":
            self._no_input()
        elif result.source == "error":
            self._low_confidence(node, "error")
        else:
            self._decide(node, result)

    def build_questions(self, node: Node) -> dict:
        q = node.listen.question
        if q is None:
            return {}
        criteria = {k: self._fmt(v) for k, v in q.options.items()}
        criteria["other"] = OTHER
        out = {q.id: {"type": "choice", "instructions": self._fmt(q.instructions), "criteria": criteria}}
        if not node.listen.extras:
            return out
        return out | {
            "wants_human": {"type": "noul", "instructions": "Is the caller asking to speak to a human agent?"},
            "frustration": {
                "type": "score",
                "instructions": "How frustrated does the caller sound?",
                "criteria": ["calm", "mild", "high", "angry"],
            },
        }

    # ---- decisions -----------------------------------------------------------------------------

    def _decide(self, node: Node, d: Decision) -> None:
        wh = d.answers.get("wants_human") if node.listen.extras else None
        if isinstance(wh, dict) and float(wh.get("noul") or 0.0) > WANTS_HUMAN_THRESHOLD:
            self._transfer()
            return
        qid = node.listen.question.id
        ans = d.answers.get(qid)
        if not isinstance(ans, dict) or ans.get("type") == "refusal" or not ans.get("choice"):
            self._low_confidence(node)
            return
        opt = ans["choice"]
        if opt == "other" or opt not in node.options:
            self._low_confidence(node)
            return
        spec = node.options[opt]
        probs = ans.get("probabilities") or {}
        p = float(probs.get(opt, ans.get("confidence", 0.0)))
        thr = spec.threshold if spec.threshold is not None else (
            node.threshold if node.threshold is not None else self.threshold)
        if p < thr:
            self._low_confidence(node)
            return
        self._apply(opt, spec)

    def _apply(self, opt: str, spec) -> None:
        self._low = 0
        self._noinput = 0
        if spec.slot:
            self.ctx["slot"] = self._slots[spec.slot - 1]
        if opt == "morning" or opt == "afternoon" or opt == "any":
            self.ctx["pref"] = opt
        if spec.effect == "book":
            key = f"{self.log.call_sid}:{self._turn.turnId}"
            try:
                self.backends.book(self.ctx["slot"], key)
            except Exception as e:
                self._backend_error("book", e)
                return
            self._booked = True
            self.log.turn(turnId=self._turn.turnId, node=self._node_id, outcome="booked", slot=self.ctx["slot"])
        elif spec.effect == "cancel":
            key = f"{self.log.call_sid}:{self._turn.turnId}"
            try:
                self.backends.cancel(self.ctx["appt_id"], key)
            except Exception as e:
                self._backend_error("cancel", e)
                return
            self.log.turn(turnId=self._turn.turnId, node=self._node_id, outcome="cancelled")
        ack = [self._fmt(spec.ack)] if spec.ack else []
        self._enter(spec.next, prefix=ack)

    def _low_confidence(self, node: Node, kind: str = "low") -> None:
        self._low += 1
        if self._low == 1 and node.listen.reprompt:
            self._enter(self._node_id, prefix=[DEFAULT_PROMPT_REPEAT], keep_counters=True)
            return
        override = node.onError if kind == "error" and node.onError else node.onLowConfidence
        self._fallback(override, default_transfer=True)

    def _no_input(self) -> None:
        node = self.dialogue.nodes[self._node_id]
        self._noinput += 1
        if self._noinput == 1 and node.listen.reprompt:
            self._enter(self._node_id, prefix=[NO_INPUT_REPEAT], keep_counters=True)
        else:
            self._fallback(node.onNoInput, default_transfer=False)

    def _fallback(self, override: str | None, default_transfer: bool) -> None:
        if override is None:
            override = "transfer" if default_transfer else "end"
            end_reason = "no_input"
        else:
            end_reason = "completed"
        if override == "transfer":
            self._transfer()
        elif override == "end":
            self._terminal(["Goodbye."], "end_call", end_reason)
        else:
            self._enter(override)

    async def abort(self, reason: str) -> None:
        """Hang-up / media loss: close the log with `reason` and drop all pending state. Idempotent, and a
        no-op after the call ended. Later results are ignored. Does not call end_call (the caller is gone)."""
        if self._finished:
            return
        self._finished = True
        self._turn = None
        self.log.close(reason)

    def _backend_error(self, op: str, e: Exception) -> None:
        log.exception("backend %s failed", op)
        self.log.turn(turnId=self._turn.turnId, node=self._node_id, outcome="backend_error", error=f"{op}: {e}")
        self._terminal(["Sorry, something went wrong on our side.", TRANSFER_SAY], "transfer_call", "transfer")

    def _transfer(self) -> None:
        self._terminal([TRANSFER_SAY], "transfer_call", "transfer")

    def _terminal(self, say: list[str], action: str, reason: str) -> None:
        self._new_turn(Turn(turnId=self._next_id(), say=say, action=Action(name=action, arguments={"reason": reason})))

    async def _ended(self, node: Node, r: TurnEnded) -> None:
        if r.action is not None:
            reason = "transfer" if r.action.name == "transfer_call" else r.action.arguments.get("reason", "completed")
            if reason == "completed" and self._booked:
                reason = "booked"
            self._finished = True
            self.log.close(reason)
            self.transfer_reason = str(r.action.arguments.get("reason") or "transfer") if reason == "transfer" else None
            await self._end(reason)
        elif node.next:
            self._enter(node.next)

    # ---- turn construction ---------------------------------------------------------------------

    def _enter(self, node_id: str, prefix: list[str] | None = None, keep_counters: bool = False) -> None:
        if not keep_counters:
            self._low = self._noinput = 0
        self._node_id = node_id
        node = self.dialogue.nodes[node_id]
        if node.prefetch == "slots":
            self._slots = self.backends.slots(self.ctx.get("pref", "any"))
            for i, s in enumerate(self._slots, 1):
                self.ctx[f"slot{i}"] = s
        say = (prefix or []) + [self._fmt(s) for s in node.say]
        turn = Turn(turnId=self._next_id(), say=say, bargeIn=node.bargeIn)
        if node.listen:
            spec = node.listen
            extra = {}
            if spec.noInputMs is not None:
                extra["noInputTimeoutMs"] = spec.noInputMs
            if spec.endSilenceMs is not None:
                extra["endSilenceMs"] = spec.endSilenceMs
            if spec.maxUtteranceMs is not None:
                extra["maxUtteranceMs"] = spec.maxUtteranceMs
            state = spec.state or (f"Agent asked: '{' '.join(self._fmt(s) for s in node.say)}'" if node.say
                                   else "Call just connected; nothing has been said yet.")
            turn.listen = Listen(
                mode=spec.mode,
                windowMs=spec.windowMs,
                silenceMs=spec.silenceMs,
                maxWaitMs=spec.maxWaitMs,
                state=state,
                questions=self.build_questions(node),
                dtmfMap={k: [spec.question.id, o] for k, o in spec.dtmf.items()} if spec.question else {},
                **extra,
            )
        elif node.action:
            turn.action = Action(name=node.action, arguments={"reason": node.reason})
        self._new_turn(turn)

    def _new_turn(self, turn: Turn) -> None:
        self._turn = turn
        self._send(turn)

    def _next_id(self) -> str:
        self._seq += 1
        return f"t-{self._seq:02d}"

    def _fmt(self, s: str) -> str:
        class _D(dict):
            def __missing__(self, k):
                return "{" + k + "}"
        return s.format_map(_D(self.ctx))

    def _turn_log(self, node: Node, d: Decision) -> None:
        self.log.turn(
            turnId=d.turnId, node=self._node_id, prompt=" ".join(self._turn.say), source=d.source,
            answers=d.answers, bargedIn=d.bargedIn, timing=d.timing, usage=d.usage, error=d.error,
            outcome=d.source if d.source in ("noInput", "error") else "answered",
        )


_PLACEHOLDER = re.compile(r"\{[^}]*\}")
# fixed strings the runner itself says (as separate TTS calls: prefixes and terminal turns)
FIXED_PROMPTS = (TRANSFER_SAY, DEFAULT_PROMPT_REPEAT, NO_INPUT_REPEAT, "Goodbye.", "Sorry, something went wrong on our side.")


def static_prompts(dialogue: Dialogue) -> list[str]:
    """Every string the runner can say for `dialogue` that is fixed up front (no {placeholder}, or only {slot}
    when the dialogue has a fixed slot), formatted, deduplicated, in order."""
    out: list[str] = []
    cands = list(FIXED_PROMPTS)
    for n in dialogue.nodes.values():
        cands += n.say
        cands += [o.ack for o in n.options.values() if o.ack]
    for s in cands:
        if not s:
            continue
        holes = set(_PLACEHOLDER.findall(s))
        if holes and not (dialogue.slot and holes == {"{slot}"}):
            continue  # any other placeholder: only known at call time
        text = s.format_map({"slot": dialogue.slot}) if holes else s
        if text not in out:
            out.append(text)
    return out

"""Dialogue runner driven by fake Decision objects (no network, no audio)."""
import json

import pytest

from voice_app.runtime import dialogue as dlg
from voice_app.runtime.backends import Appointments
from voice_app.runtime.calllog import CallLog
from voice_app.runtime.runner import Runner
from voice_app.turns import Decision, TurnEnded


def choice(qid, opt, p=0.95, extra=None):
    a = {qid: {"type": "choice", "choice": opt, "confidence": p, "probabilities": {opt: p, "other": 1 - p}}}
    a["wants_human"] = {"type": "noul", "noul": 0.02, "confidence": 0.98}
    a["frustration"] = {"type": "score", "score": 0.0, "confidence": 0.9}
    if extra:
        a.update(extra)
    return a


class Harness:
    def __init__(self, tmp_path, name="u2_inbound"):
        self.turns, self.ended = [], []
        self.backends = Appointments()
        self.log = CallLog(str(tmp_path), "CA1")
        self.runner = Runner(dlg.load(name), self.backends, self.log, self.turns.append, self._end)

    async def _end(self, reason):
        self.ended.append(reason)

    @property
    def turn(self):
        return self.turns[-1]

    async def say(self, opt, p=0.95, qid=None, **kw):
        t = self.turn
        qid = qid or next(k for k in t.listen.questions if k not in ("wants_human", "frustration"))
        await self.runner.on_result(Decision(turnId=t.turnId, source="voice", answers=choice(qid, opt, p, **kw)))

    async def raw(self, **kw):
        await self.runner.on_result(Decision(turnId=self.turn.turnId, **kw))


async def test_schedule_path_books_once(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("schedule_new")
    await h.say("morning")
    await h.say("slot_2")
    await h.say("yes")
    assert len(h.backends.booked) == 1
    slot, key = h.backends.booked[0]
    assert slot == h.backends.slots("morning")[1] and key
    await h.say("no")  # anything else? no
    assert h.turn.action.name == "end_call"
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["booked"]
    data = json.loads((tmp_path / "CA1.json").read_text())
    assert data["reason"] == "booked"
    assert "booked" in [t["outcome"] for t in data["turns"]]


async def test_duplicate_decision_books_once(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("schedule_new")
    await h.say("morning")
    await h.say("slot_1")
    d = Decision(turnId=h.turn.turnId, source="voice", answers=choice("confirm", "yes"))
    await h.runner.on_result(d)
    await h.runner.on_result(d)
    assert len(h.backends.booked) == 1


async def test_stale_turn_ignored(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    n = len(h.turns)
    await h.runner.on_result(Decision(turnId="nope", source="voice", answers=choice("intent", "cancel")))
    assert len(h.turns) == n and not h.ended


async def test_wants_human_transfers(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("schedule_new", extra={"wants_human": {"type": "noul", "noul": 0.93, "confidence": 0.9}})
    assert h.turn.say == ["Transferring you to an agent now."]
    assert h.turn.action.name == "transfer_call"
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["transfer"]


async def test_low_confidence_reprompts_once_then_transfers(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    first = h.turn
    await h.say("schedule_new", p=0.5)
    assert h.turn.turnId != first.turnId and h.turn.listen is not None
    assert h.turn.say[-len(first.say):] == first.say
    await h.say("schedule_new", p=0.5)
    assert h.turn.action.name == "transfer_call"
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["transfer"]


async def test_other_choice_counts_as_low_confidence(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("other", p=0.99)
    await h.say("other", p=0.99)
    assert h.turn.action.name == "transfer_call"


async def test_engine_error_reprompts_once_then_transfers(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.raw(source="error", error="timeout")
    assert h.turn.listen is not None and h.turn.action is None
    await h.raw(source="error", error="502")
    assert h.turn.action.name == "transfer_call"
    data = json.loads((tmp_path / "CA1.json").read_text())
    assert data["turns"][0]["error"] == "timeout"


async def test_no_input_reprompts_once_then_ends(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.raw(source="noInput")
    assert h.turn.listen is not None
    await h.raw(source="noInput")
    assert h.turn.action.name == "end_call"
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["no_input"]


async def test_other_is_added_to_every_choice(tmp_path):
    h = Harness(tmp_path)
    d = h.runner.dialogue
    await h.runner.start()
    for node in d.nodes.values():
        if node.listen:
            h.runner.dialogue  # noqa
            q = h.runner.build_questions(node)
            qid = node.listen.question.id
            assert q[qid]["criteria"]["other"] == "Anything else, unclear, silence or noise"
            assert q["wants_human"]["type"] == "noul"
            assert q["frustration"] == {"type": "score", "instructions": q["frustration"]["instructions"],
                                        "criteria": ["calm", "mild", "high", "angry"]}


async def test_slot_template_filled_from_backend(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("schedule_new")
    await h.say("afternoon")
    s = h.backends.slots("afternoon")
    assert h.turn.say == [f"I have {s[0]}, {s[1]} or {s[2]}. Which works?"]
    await h.say("slot_3")
    assert h.turn.say == [f"So {s[2]}. Shall I book it?"]


async def test_cancel_path_and_agent_request(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    await h.say("cancel")
    await h.say("yes")
    await h.say("yes")
    assert len(h.backends.cancelled) == 1
    await h.say("talk_to_agent")
    assert h.turn.action.name == "transfer_call"


async def test_confirm_only_yes_books(tmp_path):
    h = Harness(tmp_path, "confirm_only")
    await h.runner.start()
    assert h.turn.say == ["So Friday at 2pm. Shall I book it?"]
    await h.say("yes")
    assert h.backends.booked[0][0] == "Friday at 2pm"
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["booked"]


def test_malformed_dialogues_rejected(tmp_path):
    base = """
start: a
nodes:
  a:
    say: ["Hi"]
    listen:
      mode: utterance
      question: {id: q, type: choice, instructions: "x", options: {"yes": "y"}}
    options: {"yes": {next: %s}}
  b: {say: ["Bye"], action: %s}
"""
    def load(text):
        p = tmp_path / "d.yaml"
        p.write_text(text)
        return dlg.load(str(p))

    load(base % ("b", "end_call"))
    with pytest.raises(dlg.DialogueError, match="unknown next"):
        load(base % ("zzz", "end_call"))
    with pytest.raises(dlg.DialogueError, match="bad action"):
        load(base % ("b", "explode"))
    with pytest.raises(dlg.DialogueError, match="missing option"):
        load((base % ("b", "end_call")).replace("options: {\"yes\": {next: b}}", "options: {\"no\": {next: b}}"))
    with pytest.raises(dlg.DialogueError, match="start"):
        load((base % ("b", "end_call")).replace("start: a", "start: q"))

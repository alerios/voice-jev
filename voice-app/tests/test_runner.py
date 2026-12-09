"""Dialogue runner driven by fake Decision objects (no network, no audio)."""
import json

import pytest

from voice_app.runtime import dialogue as dlg
from voice_app.runtime.backends import Appointments
from voice_app.runtime.calllog import CallLog
from voice_app.runtime.runner import Runner, static_prompts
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


# Exact normalised /v1/decide answers (captured from the engine service) for the deterministic mock profiles.
_LOW = 0.01666666666666668
MOCK_CONFIRM_YES = {
    "confirm": {"type": "choice", "choice": "yes", "confidence": 0.95,
                "probabilities": {"yes": 0.95, "no": _LOW, "change": _LOW, "other": _LOW}},
    "wants_human": {"type": "noul", "noul": 0.05, "confidence": 0.95},
    "frustration": {"type": "score", "score": 0.0333, "confidence": 0.95,
                    "probabilities": {"0": 0.95, "1": _LOW, "2": _LOW, "3": _LOW}},
}
MOCK_CONFIRM_HUMAN = {
    "confirm": {"type": "choice", "choice": "other", "confidence": 0.95,
                "probabilities": {"yes": _LOW, "no": _LOW, "change": _LOW, "other": 0.95}},
    "wants_human": {"type": "noul", "noul": 0.95, "confidence": 0.95},
    "frustration": {"type": "score", "score": 0.9667, "confidence": 0.95,
                    "probabilities": {"0": _LOW, "1": _LOW, "2": _LOW, "3": 0.95}},
}


@pytest.mark.parametrize("answers,reason,action", [
    (MOCK_CONFIRM_YES, "booked", "end_call"),
    (MOCK_CONFIRM_HUMAN, "transfer", "transfer_call"),
])
async def test_confirm_only_with_mock_profile_answers(tmp_path, answers, reason, action):
    h = Harness(tmp_path, "confirm_only")
    await h.runner.start()
    await h.runner.on_result(Decision(turnId=h.turn.turnId, source="voice", answers=answers))
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.turn.action.name == action and h.ended == [reason]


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


# ---- review fixes ---------------------------------------------------------------------------

async def test_backend_failure_on_book_transfers(tmp_path):
    h = Harness(tmp_path)

    def boom(slot, key):
        raise RuntimeError("db down")

    h.backends.book = boom
    await h.runner.start()
    await h.say("schedule_new")
    await h.say("morning")
    await h.say("slot_1")
    await h.say("yes")
    assert h.turn.action.name == "transfer_call" and h.turn.say[-1] == "Transferring you to an agent now."
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["transfer"]
    data = json.loads((tmp_path / "CA1.json").read_text())
    assert data["reason"] == "transfer"
    assert "backend_error" in [t.get("outcome") for t in data["turns"]]


async def test_backend_failure_on_cancel_transfers(tmp_path):
    h = Harness(tmp_path)
    h.backends.cancel = lambda *a: (_ for _ in ()).throw(RuntimeError("x"))
    await h.runner.start()
    await h.say("cancel")
    await h.say("yes")
    await h.say("yes")
    assert h.turn.action.name == "transfer_call"


OVR = """
start: a
nodes:
  a:
    say: ["Hi"]
    onLowConfidence: %s
    onNoInput: %s
    onError: %s
    listen:
      mode: utterance
      question: {id: q, type: choice, instructions: "x", options: {"yes": "y"}}
    options: {"yes": {next: end1}}
  alt: {say: ["Alt"], action: end_call, reason: alt}
  end1: {say: ["Bye"], action: end_call}
"""


def _ovr(tmp_path, low="null", noin="null", err="null"):
    p = tmp_path / "o.yaml"
    p.write_text(OVR % (low, noin, err))
    h = Harness(tmp_path)
    h.runner = Runner(dlg.load(str(p)), h.backends, h.log, h.turns.append, h._end)
    return h


async def test_on_low_confidence_override_goes_to_node(tmp_path):
    h = _ovr(tmp_path, low="alt")
    await h.runner.start()
    await h.say("yes", p=0.1, qid="q")
    await h.say("yes", p=0.1, qid="q")
    assert h.turn.say == ["Alt"]


async def test_on_no_input_override_transfer(tmp_path):
    h = _ovr(tmp_path, noin="transfer")
    await h.runner.start()
    await h.raw(source="noInput")
    await h.raw(source="noInput")
    assert h.turn.action.name == "transfer_call"


async def test_on_error_override_end(tmp_path):
    h = _ovr(tmp_path, err="end", low="alt")
    await h.runner.start()
    await h.raw(source="error")
    await h.raw(source="error")
    assert h.turn.action.name == "end_call" and h.turn.say == ["Goodbye."]


def test_override_unknown_node_and_typos_rejected(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text(OVR % ("nowhere", "null", "null"))
    with pytest.raises(dlg.DialogueError, match="unknown node"):
        dlg.load(str(p))
    p.write_text((OVR % ("null", "null", "null")).replace("onNoInput", "onNoInptu"))
    with pytest.raises(dlg.DialogueError):
        dlg.load(str(p))


def test_reserved_question_id_rejected(tmp_path):
    for qid in ("wants_human", "frustration"):
        p = tmp_path / "r.yaml"
        p.write_text((OVR % ("null", "null", "null")).replace("id: q,", f"id: {qid},"))
        with pytest.raises(dlg.DialogueError, match="reserved"):
            dlg.load(str(p))


def test_say_only_cycle_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text('start: a\nnodes:\n  a: {say: ["x"], next: b}\n  b: {say: ["y"], next: a}\n')
    with pytest.raises(dlg.DialogueError, match="cycle"):
        dlg.load(str(p))


def test_call_sid_sanitized(tmp_path):
    for sid in ("../../etc/passwd", "a/b\\c", ".."):
        lg = CallLog(str(tmp_path / "calls"), sid)
        lg.close("x")
        files = list((tmp_path / "calls").glob("*.json"))
        assert all(f.parent == tmp_path / "calls" for f in files)
        assert ".." not in lg._path.name and "/" not in lg._path.name
    assert CallLog(str(tmp_path), "CA-1.x_y")._path.name == "CA-1.x_y.json"


async def test_abort_closes_log_and_is_idempotent(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    t = h.turn
    await h.runner.abort("hangup")
    await h.runner.abort("media_closed")
    await h.say("schedule_new")  # ignored after abort
    assert h.turn is t and not h.ended
    assert json.loads((tmp_path / "CA1.json").read_text())["reason"] == "hangup"
    h2 = Harness(tmp_path / "b", "confirm_only")
    await h2.runner.start()
    await h2.say("no")
    await h2.runner.on_result(TurnEnded(turnId=h2.turn.turnId, action=h2.turn.action))
    await h2.runner.abort("hangup")  # after the call ended: no-op
    assert json.loads((tmp_path / "b" / "CA1.json").read_text())["reason"] == "completed"


async def test_start_failure_transfers_once(tmp_path):
    h = Harness(tmp_path)

    def boom(caller):
        raise RuntimeError("secret-detail")

    h.backends.current = boom
    await h.runner.start()
    assert len(h.turns) == 1 and h.turn.action.name == "transfer_call"
    assert h.turn.say == ["Transferring you to an agent now."]
    await h.runner.start()  # a second failure must not transfer again
    assert len(h.turns) == 1
    data = json.loads((tmp_path / "CA1.json").read_text())
    err = [t for t in data["turns"] if t.get("outcome") == "runner_error"]
    assert len(err) == 1 and err[0]["error"] == "start: RuntimeError" and "secret" not in json.dumps(data)


async def test_on_result_exception_transfers_once(tmp_path, caplog):
    h = Harness(tmp_path)
    await h.runner.start()
    # malformed engine answer: float(...) raises
    bad = choice("confirm", "yes")
    bad["wants_human"] = {"type": "noul", "noul": {"x": 1}}
    n = len(h.turns)
    await h.raw(source="voice", answers=bad)
    assert len(h.turns) == n + 1 and h.turn.action.name == "transfer_call"
    await h.raw(source="voice", answers=bad)  # stale/duplicate: still exactly one transfer
    assert len(h.turns) == n + 1
    data = json.loads((tmp_path / "CA1.json").read_text())
    assert [t["error"] for t in data["turns"] if t.get("outcome") == "runner_error"] == ["on_result: TypeError"]
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["transfer"]


async def test_backend_raising_in_enter_transfers(tmp_path):
    h = Harness(tmp_path)

    def boom(pref):
        raise RuntimeError("db")

    h.backends.slots = boom
    await h.runner.start()
    await h.say("schedule_new")
    await h.say("morning")  # entering slot_pick prefetches slots -> raises
    assert h.turn.action.name == "transfer_call"
    assert [t.get("outcome") for t in json.loads((tmp_path / "CA1.json").read_text())["turns"]].count("runner_error") == 1


def test_slot_option_without_prefetch_rejected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("""
start: a
nodes:
  a:
    say: ["x"]
    listen:
      question: {id: q, type: choice, instructions: "x", options: {"yes": "y"}}
    options: {"yes": {next: b, slot: 1}}
  b: {say: ["Bye"], action: end_call}
""")
    with pytest.raises(dlg.DialogueError, match="prefetch"):
        dlg.load(str(p))


SILENCE_NODES = """
start: wait
nodes:
  wait:
    listen: {mode: silence, silenceMs: 900, maxWaitMs: 5000}
    next: ask
  ask:
    say: ["Is this a person?"]
    listen:
      mode: utterance
      extras: %s
      reprompt: %s
      noInputMs: 4000
      maxUtteranceMs: 8000
      question: {id: kind, type: choice, instructions: "who", options: {person: "a person"}}
    options: {person: {next: done}}
    onLowConfidence: lowc
    onNoInput: noin
  lowc: {say: ["lc"], action: end_call}
  noin: {say: ["ni"], action: end_call}
  done: {say: ["ok"], action: end_call}
"""


def amd_harness(tmp_path, extras="true", reprompt="true"):
    p = tmp_path / "amd.yaml"
    p.write_text(SILENCE_NODES % (extras, reprompt))
    return Harness(tmp_path, str(p))


async def test_extras_false_sends_only_the_node_question(tmp_path):
    h = amd_harness(tmp_path, extras="false")
    await h.runner.start()
    await h.raw(source="silence")
    assert list(h.turn.listen.questions) == ["kind"]
    answers = choice("kind", "person")
    answers["wants_human"] = {"type": "noul", "noul": 0.99, "confidence": 0.99}
    await h.runner.on_result(Decision(turnId=h.turn.turnId, source="voice", answers=answers))
    assert h.turn.say == ["ok"]  # no transfer


async def test_extras_default_keeps_wants_human(tmp_path):
    h = amd_harness(tmp_path)
    await h.runner.start()
    await h.raw(source="silence")
    assert set(h.turn.listen.questions) == {"kind", "wants_human", "frustration"}


async def test_reprompt_false_goes_straight_to_fallback(tmp_path):
    from voice_app.runtime.runner import DEFAULT_PROMPT_REPEAT, NO_INPUT_REPEAT
    h = amd_harness(tmp_path, reprompt="false")
    await h.runner.start()
    await h.raw(source="silence")
    await h.say("person", p=0.1)
    assert h.turn.say == ["lc"]
    h = amd_harness(tmp_path, reprompt="false")
    await h.runner.start()
    await h.raw(source="silence")
    await h.raw(source="noInput")
    assert h.turn.say == ["ni"]
    for t in h.turns:
        assert DEFAULT_PROMPT_REPEAT not in t.say and NO_INPUT_REPEAT not in t.say


async def test_listen_first_state_text_and_overrides(tmp_path):
    h = amd_harness(tmp_path)
    await h.runner.start()
    L = h.turn.listen
    assert L.mode == "silence" and L.state == "Call just connected; nothing has been said yet."
    assert (L.silenceMs, L.maxWaitMs) == (900, 5000)
    await h.raw(source="silence")
    assert (h.turn.listen.noInputTimeoutMs, h.turn.listen.maxUtteranceMs) == (4000, 8000)
    assert h.turn.listen.mode == "utterance" and h.turn.listen.state == "Agent asked: 'Is this a person?'"


def test_silence_validation(tmp_path):
    def load(text):
        p = tmp_path / "s.yaml"
        p.write_text(text)
        return dlg.load(str(p))

    ok = """
start: w
nodes:
  w:
    listen: {mode: silence%s}
    %s
  b: {say: ["Bye"], action: end_call}
"""
    load(ok % ("", "next: b"))
    with pytest.raises(dlg.DialogueError, match="needs a next"):
        load(ok % ("", "say: []"))
    q = ", question: {id: q, type: choice, instructions: x, options: {a: a}}"
    with pytest.raises(dlg.DialogueError, match="cannot have a question"):
        load(ok % (q, "next: b"))
    with pytest.raises(dlg.DialogueError, match="needs a question"):
        load(ok.replace("mode: silence", "mode: utterance") % ("", "next: b"))


async def test_wants_human_transfers_when_extras_true(tmp_path):
    h = amd_harness(tmp_path)
    await h.runner.start()
    await h.raw(source="silence")
    answers = choice("kind", "person")
    answers["wants_human"] = {"type": "noul", "noul": 0.99, "confidence": 0.99}
    await h.runner.on_result(Decision(turnId=h.turn.turnId, source="voice", answers=answers))
    assert h.turn.action.name == "transfer_call"


def test_reprompt_false_requires_fallbacks_and_silence_rules(tmp_path):
    def load(text):
        p = tmp_path / "v.yaml"
        p.write_text(text)
        return dlg.load(str(p))

    node = """
start: a
nodes:
  a:
    say: ["Hi"]
    listen:
      reprompt: false
      question: {id: q, type: choice, instructions: x, options: {"yes": y}}
    options: {"yes": {next: b}}
    %s
  b: {say: ["Bye"], action: end_call}
"""
    load(node % "onLowConfidence: end\n    onNoInput: end")
    for partial in ("onLowConfidence: end", "onNoInput: end", "reason: completed"):
        with pytest.raises(dlg.DialogueError, match="reprompt false needs"):
            load(node % partial)

    sil = """
start: w
nodes:
  w:
    listen: {mode: silence%s}
    next: b
    %s
  b: {say: ["Bye"], action: end_call}
"""
    for bad in (", silenceMs: 0", ", silenceMs: 3000, maxWaitMs: 2000", ", noInputMs: 5"):
        with pytest.raises(dlg.DialogueError):
            load(sil % (bad, ""))
    for extra in ("onNoInput: end", "onError: end", "threshold: 0.5", "onLowConfidence: end"):
        with pytest.raises(dlg.DialogueError, match="cannot use"):
            load(sil % ("", extra))
    with pytest.raises(dlg.DialogueError, match="cannot use"):
        load(sil % (", maxUtteranceMs: 1000", ""))
    with pytest.raises(dlg.DialogueError, match="maxUtteranceMs must be"):
        load(node.replace("reprompt: false", "maxUtteranceMs: 0") % "")


async def _amd(tmp_path):
    h = Harness(tmp_path, "outbound_amd")
    await h.runner.start()
    return h


def _says(turn):
    return " ".join(turn.say) if isinstance(turn.say, list) else str(turn.say)


async def _screener_line(h):
    assert "This is the clinic, calling about your appointment." in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=None))


async def test_amd_person_then_yes_books(tmp_path):
    h = await _amd(tmp_path)
    await h.say("person", 0.9)
    assert "Shall I book it?" in _says(h.turn)
    await h.say("yes", 0.95)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["booked"]


async def test_amd_machine_leaves_voicemail(tmp_path):
    h = await _amd(tmp_path)
    await h.say("machine", 0.9)
    assert h.turn.listen.mode == "silence"
    await h.raw(source="silence")
    assert "Please call us back to confirm" in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["voicemail_left"]


async def test_amd_screener_then_screened(tmp_path):
    h = await _amd(tmp_path)
    await h.say("screener", 0.9)
    await _screener_line(h)
    assert "who2" in h.turn.listen.questions
    await h.raw(source="noInput")
    assert "Thank you, goodbye." in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["screened"]


async def test_amd_screener_then_person(tmp_path):
    h = await _amd(tmp_path)
    await h.say("screener", 0.9)
    await _screener_line(h)
    await h.say("person", 0.9, qid="who2")
    assert "Shall I book it?" in _says(h.turn)


async def test_amd_low_confidence_unknown(tmp_path):
    h = await _amd(tmp_path)
    await h.say("person", 0.5)
    assert h.turn.action.name == "end_call"
    assert not _says(h.turn).strip()
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["unknown_answer"]


def test_end_silence_ms_validation(tmp_path):
    def load(text):
        p = tmp_path / "e.yaml"
        p.write_text(text)
        return dlg.load(str(p))

    node = """
start: a
nodes:
  a:
    say: ["Hi"]
    listen:
      endSilenceMs: %s
      question: {id: q, type: choice, instructions: x, options: {"yes": y}}
    options: {"yes": {next: b}}
  b: {say: ["Bye"], action: end_call}
"""
    load(node % 1500)
    for bad in (0, -5):
        with pytest.raises(dlg.DialogueError, match="endSilenceMs"):
            load(node % bad)
    sil = """
start: w
nodes:
  w:
    listen: {mode: silence, endSilenceMs: 1500}
    next: b
  b: {say: ["Bye"], action: end_call}
"""
    with pytest.raises(dlg.DialogueError, match="cannot use"):
        load(sil)


def test_outbound_amd_who_nodes_wait_for_long_pauses():
    d = dlg.load("outbound_amd")
    for nid in ("who", "who2"):
        assert d.nodes[nid].listen.endSilenceMs == 1500
    assert all(n.listen.endSilenceMs is None for k, n in d.nodes.items()
               if n.listen and k not in ("who", "who2"))


def test_static_prompts_include_slot_lines_for_fixed_slot():
    p = static_prompts(dlg.load("outbound_amd"))
    assert "Hi, this is the clinic calling about your appointment. So Friday at 2pm. Shall I book it?" in p
    assert "Hi, this is the clinic calling about your appointment on Friday at 2pm. Please call us back to confirm. Thank you." in p
    assert "Done, you are booked for Friday at 2pm." in p
    assert not any("{" in s for s in p)


def test_static_prompts_skip_slot_lines_without_fixed_slot(tmp_path):
    p = tmp_path / "noslot.yaml"
    p.write_text(
        "start: a\nnodes:\n"
        "  a: {say: ['Offer {slot} now.'], next: b}\n"
        "  b: {say: ['Bye {slot} {date}.'], action: end_call}\n"
    )
    assert not any("{" in s or "slot" in s for s in static_prompts(dlg.load(str(p))))


async def test_listen_state_overrides_generated_state(tmp_path):
    h = await _amd(tmp_path)
    assert h.turn.listen.state == (
        "Outbound call: we placed this call and it was just answered. The agent has not spoken yet. "
        "Judge who or what is speaking: a live person, a voicemail or answering machine greeting, "
        "or a call screening assistant."
    )
    await h.say("screener", 0.9)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=None))  # screener_say finishes speaking
    assert h.turn.listen is not None
    assert h.turn.listen.state == h.runner.dialogue.nodes["who2"].listen.state


async def test_listen_state_defaults_to_generated_text(tmp_path):
    h = Harness(tmp_path)
    await h.runner.start()
    assert h.turn.listen.state == "Agent asked: 'How can I help with your appointment today?'"


def test_listen_state_must_be_a_string(tmp_path):
    p = tmp_path / "state.yaml"
    p.write_text(
        "start: a\nnodes:\n"
        "  a:\n    listen:\n      mode: silence\n      silenceMs: 1200\n      state: 3\n    next: b\n"
        "  b: {say: ['Bye'], action: end_call}\n"
    )
    with pytest.raises(dlg.DialogueError, match="valid string"):
        dlg.load(str(p))


async def test_amd_decide_error_on_who_ends_unknown(tmp_path):
    h = await _amd(tmp_path)
    await h.raw(source="error", error="timeout")
    t = h.turn
    assert t.action.name == "end_call" and t.listen is None
    assert not _says(t).strip()
    await h.runner.on_result(TurnEnded(turnId=t.turnId, action=t.action))
    assert h.ended == ["unknown_answer"]


async def test_amd_opener_low_confidence_twice_says_goodbye_not_transfer(tmp_path):
    h = await _amd(tmp_path)
    await h.say("person", 0.9)
    assert "Shall I book it?" in _says(h.turn)
    await h.say("yes", 0.3)
    assert h.turn.listen is not None  # one re-prompt
    await h.say("yes", 0.3)
    assert h.turn.action.name == "end_call"
    assert "Okay, goodbye." in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["completed"]


async def test_amd_opener_decide_error_twice_says_goodbye_not_transfer(tmp_path):
    h = await _amd(tmp_path)
    await h.say("person", 0.9)
    await h.raw(source="error", error="timeout")
    await h.raw(source="error", error="502")
    assert h.turn.action.name == "end_call" and "Okay, goodbye." in _says(h.turn)


async def test_amd_opener_keeps_wants_human_question(tmp_path):
    h = await _amd(tmp_path)
    await h.say("person", 0.9)
    assert "wants_human" in h.turn.listen.questions


def test_silence_only_fields_and_reprompt_messages(tmp_path):
    def load(text):
        p = tmp_path / "f.yaml"
        p.write_text(text)
        return dlg.load(str(p))

    utt = """
start: a
nodes:
  a:
    say: ["Hi"]
    listen:
      %s
      question: {id: q, type: choice, instructions: x, options: {"yes": y}}
    options: {"yes": {next: b}}
  b: {say: ["Bye"], action: end_call}
"""
    load(utt % "noInputMs: 5000")
    for key in ("maxWaitMs: 500", "silenceMs: 900"):
        with pytest.raises(dlg.DialogueError, match="only apply to mode: silence"):
            load(utt % key)
    sil = """
start: w
nodes:
  w:
    listen: {mode: silence, reprompt: false}
    next: b
  b: {say: ["Bye"], action: end_call}
"""
    with pytest.raises(dlg.DialogueError, match="silence-mode node cannot use reprompt"):
        load(sil)


async def _hold(tmp_path):
    h = Harness(tmp_path, "outbound_amd_hold")
    await h.runner.start()
    return h


def _decide_turns(h):
    # a decide request is made only for a turn that listens with a question
    return [t for t in h.turns if t.listen is not None and t.listen.mode != "silence"]


def test_outbound_amd_hold_loads_and_matches_amd_who():
    d, amd = dlg.load("outbound_amd_hold"), dlg.load("outbound_amd")
    assert d.start == "who"
    assert d.nodes["who"] == amd.nodes["who"].model_copy(update={"options": d.nodes["who"].options})
    assert d.nodes["who"].threshold == 0.6
    hold = d.nodes["agent_hold"].listen
    assert (hold.mode, hold.silenceMs, hold.maxWaitMs) == ("silence", 240000, 240000)
    assert "opener" not in d.nodes and "booked" not in d.nodes


async def test_amd_hold_person_holds_then_ends_with_one_decide(tmp_path):
    h = await _hold(tmp_path)
    await h.say("person", 0.9)
    assert _says(h.turn) == "Connecting you to an agent now."
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=None))
    assert h.turn.listen.mode == "silence" and h.turn.listen.silenceMs == 240000
    await h.raw(source="silence")  # the engine reports the 240 s of silence: no real wait
    assert "Thank you, goodbye." in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["agent_hold"]
    assert len(_decide_turns(h)) == 1


async def test_amd_hold_machine_leaves_voicemail_with_one_decide(tmp_path):
    h = await _hold(tmp_path)
    await h.say("machine", 0.9)
    await h.raw(source="silence")
    assert "Please call us back to confirm" in _says(h.turn)
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["voicemail_left"]
    assert len(_decide_turns(h)) == 1


async def test_amd_hold_screener_then_who2_person_holds(tmp_path):
    h = await _hold(tmp_path)
    await h.say("screener", 0.9)
    await _screener_line(h)
    assert "who2" in h.turn.listen.questions
    await h.say("person", 0.9, qid="who2")
    assert _says(h.turn) == "Connecting you to an agent now."


async def test_amd_hold_screener_then_screened(tmp_path):
    h = await _hold(tmp_path)
    await h.say("screener", 0.9)
    await _screener_line(h)
    await h.raw(source="noInput")
    await h.runner.on_result(TurnEnded(turnId=h.turn.turnId, action=h.turn.action))
    assert h.ended == ["screened"]

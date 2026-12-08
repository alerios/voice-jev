"""Parity script: tolerance, shape, choice flips, error handling, and that the candidate is hit concurrently."""
from types import SimpleNamespace

import pytest

import clef_bench as cb
import clef_parity as cp
from fakeserver import Fake, answers_for, client_for

BODY = {"model": "clef-omni", "state": "s", "audio": ["data:audio/wav;base64," + "QUJD" * 30],
        "questions": {"who": {"type": "choice", "instructions": "i", "criteria": {"a": "", "b": "", "c": ""}},
                      "h": {"type": "noul", "instructions": "i"},
                      "f": {"type": "score", "instructions": "i", "criteria": ["lo", "mid", "hi"]}}}
CASES = [cb.Case(f"clip{i}.wav", "set", {**BODY, "state": f"s{i}"}) for i in range(6)]


def test_identical_answers_pass_and_report_zero_delta():
    a = answers_for(BODY)
    fails, worst = cp.compare_answers("c", a, a, 0.01)
    assert fails == [] and worst == 0


def test_small_nudge_passes_large_nudge_fails():
    base = answers_for(BODY)
    assert cp.compare_answers("c", base, answers_for(BODY, nudge=0.003), 0.01)[0] == []
    fails, worst = cp.compare_answers("c", base, answers_for(BODY, nudge=0.05), 0.01)
    assert fails and worst > 0.01 and any("probabilities[" in f.path for f in fails)


def test_noul_and_score_values_are_compared():
    base = answers_for(BODY)
    cand = answers_for(BODY)
    cand["h"]["noul"] = round(base["h"]["noul"] + 0.02, 4)
    cand["f"]["score"] = round(base["f"]["score"] - 0.02, 4)
    paths = {f.path for f in cp.compare_answers("c", base, cand, 0.01)[0]}
    assert {"h.noul", "f.score"} <= paths


def test_choice_flip_fails_unless_near_tie():
    base = answers_for(BODY)
    flipped = answers_for(BODY, flip=True)
    assert any(f.path == "who.choice" for f in cp.compare_answers("c", base, flipped, 0.01)[0])
    fails, _ = cp.compare_answers("c", base, {**base, "who": {**base["who"], "choice": "zzz"}}, 0.01)
    assert any(f.path == "who.choice" for f in fails)
    tie = {"who": {"type": "choice", "choice": "a", "confidence": 0.5, "probabilities": {"a": 0.5, "b": 0.495}}}
    tie2 = {"who": {"type": "choice", "choice": "b", "confidence": 0.5, "probabilities": {"a": 0.495, "b": 0.5}}}
    assert cp.compare_answers("c", tie, tie2, 0.01)[0] == []


def test_shape_differences_fail():
    base = answers_for(BODY)
    assert cp.compare_answers("c", base, {k: v for k, v in base.items() if k != "h"}, 0.01)[0]
    bad = {**base, "who": {**base["who"], "probabilities": {"a": 1.0}}}
    assert cp.compare_answers("c", base, bad, 0.01)[0]
    assert cp.compare_answers("c", base, {**base, "h": {"type": "choice"}}, 0.01)[0]


async def test_run_parity_passes_for_equal_servers_and_hits_candidate_concurrently():
    base, cand = Fake(), Fake(service_s=0.02)
    async with client_for(b=base, c=cand) as client:
        rep = await cp.run_parity(CASES, "http://b", "http://c", rounds=2, client=client)
    assert rep.ok and rep.compared == 6 * 3 and rep.worst == 0
    assert cand.peak > 1 and base.peak == 1          # baseline one at a time, candidate with cases in flight together
    assert base.calls == 6 and cand.calls == 18


async def test_run_parity_fails_on_drift_and_names_the_case():
    base, cand = Fake(), Fake(nudge=0.05)
    async with client_for(b=base, c=cand) as client:
        rep = await cp.run_parity(CASES[:2], "http://b", "http://c", rounds=1, client=client)
    assert not rep.ok and any("clip0.wav" in f.case for f in rep.failures)


async def test_candidate_errors_are_reported_not_hidden():
    async with client_for(b=Fake(), c=Fake(fail_after=1)) as client:
        rep = await cp.run_parity(CASES[:3], "http://b", "http://c", rounds=1, client=client)
    assert not rep.ok and rep.errors


async def test_empty_run_is_not_a_pass():
    async with client_for(b=Fake(fail_after=0), c=Fake()) as client:
        rep = await cp.run_parity(CASES[:2], "http://b", "http://c", rounds=1, client=client)
    assert not rep.ok and rep.compared == 0


def test_cli_exit_codes(monkeypatch, tmp_path):
    import json
    base, cand = Fake(), Fake(nudge=0.05)
    monkeypatch.setattr(cp, "build_workload", lambda repo, sets, cross=False: CASES[:2])
    monkeypatch.setattr(cp, "httpx", SimpleNamespace(AsyncClient=lambda *a, **k: client_for(b=base, c=cand)))
    out = tmp_path / "p.json"
    assert cp.main(["--baseline", "http://b", "--candidate", "http://c", "--rounds", "1", "--out", str(out)]) == 1
    assert json.loads(out.read_text())["ok"] is False
    monkeypatch.setattr(cp, "httpx", SimpleNamespace(AsyncClient=lambda *a, **k: client_for(b=Fake(), c=Fake())))
    assert cp.main(["--baseline", "http://b", "--candidate", "http://c", "--rounds", "1"]) == 0


async def test_baseline_from_file_and_save_only_mode():
    saved = {}
    async with client_for(b=Fake()) as client:
        rep = await cp.run_parity(CASES[:3], "http://b", None, client=client, base_out=saved)
    assert rep.errors == [] and set(saved) == {c.name for c in CASES[:3]}
    async with client_for(c=Fake(), x=Fake()) as client:
        ok = await cp.run_parity(CASES[:3], None, "http://c", rounds=1, client=client, baseline_answers=saved)
        missing = await cp.run_parity(CASES[:4], None, "http://c", rounds=1, client=client, baseline_answers=saved)
    assert ok.ok and ok.compared == 6
    assert not missing.ok and any("no answers" in e for e in missing.errors)


def test_cli_save_then_compare_file(monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "build_workload", lambda repo, sets, cross=False: CASES[:2])
    monkeypatch.setattr(cp, "httpx", SimpleNamespace(AsyncClient=lambda *a, **k: client_for(b=Fake(), c=Fake())))
    f = tmp_path / "lock.json"
    assert cp.main(["--baseline", "http://b", "--save-baseline", str(f)]) == 0 and f.exists()
    assert cp.main(["--baseline-file", str(f), "--candidate", "http://c", "--rounds", "1"]) == 0
    monkeypatch.setattr(cp, "httpx", SimpleNamespace(AsyncClient=lambda *a, **k: client_for(c=Fake(nudge=0.05))))
    assert cp.main(["--baseline-file", str(f), "--candidate", "http://c", "--rounds", "1"]) == 1

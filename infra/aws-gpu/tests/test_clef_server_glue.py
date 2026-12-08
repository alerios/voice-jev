"""clef_server.py itself, imported with stub `torch` and `joint_schema_model` modules (no GPU, no weights):
checks the glue between the HTTP layer, request validation and the batched readout."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import httpx
import pytest

HERE = Path(__file__).resolve().parents[1]


class T:
    def __init__(self, v): self.v = list(v)
    def float(self): return self
    def softmax(self, _d):
        m = max(self.v); e = [math.exp(x - m) for x in self.v]; s = sum(e)
        return T([x / s for x in e])
    def tolist(self): return self.v


def stub_modules(calls):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(synchronize=lambda: None, get_device_name=lambda i: "Fake GPU")
    torch.inference_mode = lambda: (lambda f: f)

    jsm = types.ModuleType("joint_schema_model")
    jsm.QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}

    class Q:
        def __init__(self, qid, opts): self.question_id, self.option_ids = qid, tuple(opts)

    def options(q):
        if q["type"] == "noul":
            return ["true", "false"]
        return sorted(q["criteria"]) if q["type"] == "choice" else [str(i) for i in range(len(q["criteria"]))]

    def encode_record(tok, rec, max_length=64000, max_state_tokens=None, processor=None):
        n = 20 + len(rec["audio"][0]) // 10
        return types.SimpleNamespace(input_ids=(1,) * n, record_id="x", media=None,
                                     questions=tuple(Q(k, options(v)) for k, v in rec["questions"].items()))

    def systemone_answer(q, probs):
        if q["type"] == "noul":
            return {"type": "noul", "noul": round(probs["true"], 4)}
        if q["type"] == "choice":
            c = max(q["criteria"], key=probs.__getitem__)
            return {"type": "choice", "choice": c, "confidence": round(probs[c], 4),
                    "probabilities": {o: round(probs[o], 4) for o in q["criteria"]}}
        lv = [str(i) for i in range(len(q["criteria"]))]
        return {"type": "score", "score": round(sum(i * probs[l] for i, l in enumerate(lv)), 4), "confidence": 0.5,
                "legend": dict(zip(lv, q["criteria"])), "probabilities": {l: round(probs[l], 4) for l in lv}}

    class Model:
        def parameters(self): return iter([types.SimpleNamespace(device="cpu")])

        def _forward_unpadded(self, batch):
            calls.append(len(batch["records"]))
            return [[T([0.0] * len(q.option_ids))
                     for q in r.questions] for r in batch["records"]]

    jsm.load_release_model = lambda path, device="cuda": (Model(), types.SimpleNamespace(tokenizer=types.SimpleNamespace(pad_token_id=0)))
    jsm.encode_record = encode_record
    jsm.collate_records = lambda recs, pad, dev: {"records": recs}
    jsm.systemone_answer = systemone_answer
    jsm.systemone = lambda model, proc, req: _single(jsm, model, req)
    return torch, jsm


def _single(jsm, model, req):
    enc = jsm.encode_record(None, req)
    logits = model._forward_unpadded({"records": [enc]})[0]
    answers = {q.question_id: jsm.systemone_answer(req["questions"][q.question_id],
                                                   dict(zip(q.option_ids, lg.float().softmax(-1).tolist())))
               for q, lg in zip(enc.questions, logits)}
    return {"model": req["model"], "answers": answers, "usage": {"input_tokens": len(enc.input_ids), "output_tokens": 0}}


def load_server(monkeypatch, calls, **env):
    torch, jsm = stub_modules(calls)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "joint_schema_model", jsm)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("clef_server_under_test", HERE / "clef_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BODY = {"state": "s", "audio": ["data:audio/wav;base64," + "A" * 200],
        "questions": {"who": {"type": "choice", "instructions": "i", "criteria": {"a": "x", "b": "y"}},
                      "h": {"type": "noul", "instructions": "i"},
                      "f": {"type": "score", "instructions": "i", "criteria": ["lo", "mid", "hi"]}}}


async def with_client(app):
    cm = app.router.lifespan_context(app)
    await cm.__aenter__()
    return cm, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_default_mode_is_lock(monkeypatch):
    calls = []
    mod = load_server(monkeypatch, calls)
    assert mod.MODE == "lock"
    cm, c = await with_client(mod.app)
    r = await c.post("/v1/systemone", json=BODY)
    h = (await c.get("/healthz")).json()
    await c.aclose(); await cm.__aexit__(None, None, None)
    assert r.status_code == 200 and calls == [1] and "batch" not in r.json() and r.json()["gpu_ms"][0] >= 0
    assert r.json()["answers"]["f"]["score"] == 0.5 and h["mode"] == "lock" and h["gpu"] == "Fake GPU"


async def test_batch_mode_shares_one_forward_and_same_answers_as_lock(monkeypatch):
    import asyncio
    calls_lock, calls_batch = [], []
    lock = load_server(monkeypatch, calls_lock)
    cm, c = await with_client(lock.app)
    ref = (await c.post("/v1/systemone", json=BODY)).json()
    await c.aclose(); await cm.__aexit__(None, None, None)

    mod = load_server(monkeypatch, calls_batch, CLEF_MODE="batch", CLEF_BATCH_MAX="4", CLEF_BATCH_WAIT_MS="80")
    cm, c = await with_client(mod.app)
    rs = await asyncio.gather(*(c.post("/v1/systemone", json={**BODY, "audio": ["data:audio/wav;base64," + "A" * (200 + 10 * i)]})
                                for i in range(4)))
    bad = await c.post("/v1/systemone", json={**BODY, "questions": {"q": {"type": "choice", "instructions": "i", "criteria": {}}}})
    nostate = await c.post("/v1/systemone", json={"questions": BODY["questions"]})
    await c.aclose(); await cm.__aexit__(None, None, None)
    assert calls_batch == [4]  # one padded forward for the four concurrent requests
    for r in rs:
        j = r.json()
        assert r.status_code == 200 and j["answers"] == ref["answers"] and j["model"] == "clef-omni"
        assert set(j) == {"model", "answers", "usage", "gpu_ms", "batch"} and j["batch"]["size"] == 4
    assert bad.status_code == 400 and nostate.status_code == 400


async def test_bind_defaults_to_loopback(monkeypatch):
    mod = load_server(monkeypatch, [])
    import os
    assert os.environ.get("CLEF_BIND") is None
    src = (HERE / "clef_server.py").read_text()
    assert 'os.environ.get("CLEF_BIND", "127.0.0.1")' in src and 'os.environ.get("CLEF_PORT", "8000")' in src

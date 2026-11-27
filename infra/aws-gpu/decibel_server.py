"""System One wrapper around Decagon Decibel-30B-A3B-v0 (runs on the GPU host).

Follows the publisher's INFERENCE.md reference integration: one resident model,
batch one, FP32 candidate-only readout, requests serialised by a lock.
Choice questions only; the Decision Engine emulates noul/score as choice
(profile param native_types: [choice]).

Listens on 127.0.0.1 only. Reach it through an SSM port-forwarding tunnel.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from scipy.signal import resample_poly

MODEL_DIR = Path(os.environ.get("DECIBEL_DIR", "/opt/decibel/Decibel-30B-A3B-v0")).resolve()
DEVICE = "cuda:0"
MODEL_NAME = "decibel-30b-a3b-v0"
sys.path.insert(0, str(MODEL_DIR))
from decision_adapter import candidate_ids, install_decision_head, prompt_text  # noqa: E402
from load_model import load_model  # noqa: E402

config = json.loads((MODEL_DIR / "decision_config.json").read_text())
labels, token_ids = config["labels"], config["token_ids"]
model, processor = load_model(MODEL_DIR, device=DEVICE, verify_files=True)
processor.tokenizer.padding_side = "left"
assert candidate_ids(processor.tokenizer, config["maximum_options"]) == (labels, token_ids)

app = FastAPI()
lock = threading.Lock()


def wave_from_data_url(url: str) -> np.ndarray:
    raw = base64.b64decode(url.split(",", 1)[1] if url.startswith("data:") else url)
    wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if not 0 < len(wave) / rate <= 30.001:
        raise HTTPException(422, "audio must be non-empty and at most 30 s")
    wave = wave.mean(axis=1)
    if rate != 16000:
        d = math.gcd(rate, 16000)
        wave = resample_poly(wave, 16000 // d, rate // d)
    wave = np.asarray(wave, dtype=np.float32)
    if not np.isfinite(wave).all():
        raise HTTPException(422, "non-finite audio samples")
    return wave


def predict(question: str, options: list[dict], context, wave) -> dict[str, float]:
    n = len(options)
    ids = [o["id"] for o in options]
    row = {"input": {"instruction": question, "context": context,
                     "options": [{"id": o["id"], "text": o["description"]} for o in options]}}
    content = [{"type": "audio"}] if wave is not None else []
    content.append({"type": "text", "text": prompt_text(row, labels[:n])})
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    tok = processor.tokenizer
    prefix = tok.encode(text, add_special_tokens=False)
    for label, token_id in zip(labels[:n], token_ids[:n]):
        if tok.encode(text + label, add_special_tokens=False) != prefix + [token_id]:
            raise HTTPException(500, "candidate token boundary changed")
    kwargs = dict(text=text, return_tensors="pt", padding=False, truncation=False)
    if wave is not None:
        kwargs.update(audio=[wave], sampling_rate=16000)
    inputs = {k: v for k, v in dict(processor(**kwargs)).items() if isinstance(v, torch.Tensor) and v.numel()}
    if inputs["input_ids"].shape[-1] > 8192:
        raise HTTPException(422, "input exceeds 8,192 tokens; nothing was truncated")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    install_decision_head(model, token_ids[:n])
    model.rope_deltas = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        logits = model(**inputs, use_cache=False, return_dict=True).logits[0, -1].float()
        if logits.shape != (n,) or not torch.isfinite(logits).all():
            raise HTTPException(500, "invalid option logits")
        probs = logits.softmax(dim=-1).cpu().tolist()
    return dict(zip(ids, probs))


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_NAME, "gpu": torch.cuda.get_device_name(0)}


@app.post("/v1/systemone")
def systemone(body: dict):
    audio = body.get("audio") or []
    wave = wave_from_data_url(audio[0]) if audio else None
    context = body.get("state")
    answers, gpu_ms = {}, []
    for qid, q in (body.get("questions") or {}).items():
        if q.get("type") != "choice" or not isinstance(q.get("criteria"), dict):
            answers[qid] = {"type": "refusal"}
            continue
        options = [{"id": k, "description": v} for k, v in q["criteria"].items()]
        if not 2 <= len(options) <= config["maximum_options"]:
            raise HTTPException(422, f"question {qid}: 2-{config['maximum_options']} options required")
        with lock:  # the model mutates its head and rotary state per request
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            probs = predict(q["instructions"], options, context, wave)
            torch.cuda.synchronize()
            gpu_ms.append(int((time.perf_counter() - t0) * 1000))
        answers[qid] = {"type": "choice", "probabilities": probs}
    return {"answers": answers, "model": MODEL_NAME, "gpu_ms": gpu_ms}

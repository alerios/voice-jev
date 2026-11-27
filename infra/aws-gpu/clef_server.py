"""System One server around Cloudflare's open Clef-omni weights (runs on the GPU host).

Uses the model card's own loader and `systemone()` helper, which already take a System One
body with audio data URLs and a `state`, so the Decision Engine's http_generic provider talks to
it unchanged. Answers noul, choice and score natively. Requests are serialised by a lock.

Listens on 127.0.0.1 only. Reach it through an SSM port-forwarding tunnel.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import torch
from fastapi import FastAPI

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/models/clef-omni")
MODEL_NAME = "clef-omni"
sys.path.insert(0, MODEL_DIR)
from joint_schema_model import load_release_model, systemone  # noqa: E402

model, processor = load_release_model(MODEL_DIR, device="cuda")
app = FastAPI()
lock = threading.Lock()


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_NAME, "gpu": torch.cuda.get_device_name(0)}


@app.post("/v1/systemone")
def system_one(body: dict):
    with lock:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = systemone(model, processor, {**body, "model": MODEL_NAME})
        torch.cuda.synchronize()
        gpu_ms = int((time.perf_counter() - t0) * 1000)
    # The helper reports score as an expected level index (0..n-1); System One uses 0..1.
    for answer in result.get("answers", {}).values():
        if answer.get("type") == "score" and len(answer.get("legend", {})) > 1:
            answer["score"] = round(answer["score"] / (len(answer["legend"]) - 1), 4)
    result["gpu_ms"] = [gpu_ms]
    return result

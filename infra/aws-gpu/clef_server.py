"""System One server around Cloudflare's open Clef-omni weights (runs on the GPU host).

Uses the model card's own loader and `systemone()` helper, which already take a System One
body with audio data URLs and a `state`, so the Decision Engine's http_generic provider talks to
it unchanged. Answers noul, choice and score natively.

CLEF_MODE=lock (default): requests are serialised by a lock, batch of one (the original behaviour).
CLEF_MODE=batch: requests are collected for up to CLEF_BATCH_WAIT_MS (default 15) or CLEF_BATCH_MAX (default 8)
rows and scored in one padded forward pass; see clef_batcher.py. CLEF_BATCH_TOKEN_BUDGET (default 0 = off) caps
rows x longest-row tokens of one forward, CLEF_QUEUE_MAX (default 256) bounds the queue (503 when full).

Binds CLEF_BIND (default 127.0.0.1) port CLEF_PORT (default 8000) when started as `python server.py`; the unit
file passes --host/--port to uvicorn. Reach it through an SSM tunnel, or open it to a rig security group only.
"""
from __future__ import annotations

import os
import sys
import time

import torch

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/models/clef-omni")
MODEL_NAME = "clef-omni"
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_schema_model as jsm  # noqa: E402
from clef_batcher import EncodedItem, build_app, score_rows  # noqa: E402

MODE = os.environ.get("CLEF_MODE", "lock")
BATCH_MAX = int(os.environ.get("CLEF_BATCH_MAX", "8"))
BATCH_WAIT_MS = float(os.environ.get("CLEF_BATCH_WAIT_MS", "15"))
TOKEN_BUDGET = int(os.environ.get("CLEF_BATCH_TOKEN_BUDGET", "0"))
QUEUE_MAX = int(os.environ.get("CLEF_QUEUE_MAX", "256"))

model, processor = jsm.load_release_model(MODEL_DIR, device="cuda")


def timed_single(request: dict) -> tuple[dict, int]:
    """Lock mode: the helper's own single-request path, timed with a CUDA sync on both sides."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = jsm.systemone(model, processor, request)
    torch.cuda.synchronize()
    return result, int((time.perf_counter() - t0) * 1000)


def prepare(request: dict) -> EncodedItem:
    """Batch mode, CPU side: the same validation as `jsm.systemone`, then tokenise and extract audio features."""
    questions = request.get("questions")
    if "state" not in request:
        raise ValueError("model and state are required")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("at least one question is required")
    for qid, q in questions.items():
        if not isinstance(q, dict) or q.get("type") not in jsm.QUESTION_TYPES:
            raise ValueError(f"{qid}: type must be noul, choice, or score")
        if q["type"] != "noul" and not q.get("criteria"):
            raise ValueError(f"{qid}: criteria must not be empty")
    try:
        enc = jsm.encode_record(processor.tokenizer, request, processor=processor)
    except (KeyError, TypeError) as e:  # malformed question shape
        raise ValueError(f"bad request: {type(e).__name__}: {e}") from e
    return EncodedItem(request, enc)


@torch.inference_mode()
def run_batch(items):
    return score_rows(jsm, model, processor.tokenizer.pad_token_id, next(model.parameters()).device, items,
                      max_batch=BATCH_MAX, token_budget=TOKEN_BUDGET)


app = build_app(mode=MODE, model_name=MODEL_NAME, gpu_name=lambda: torch.cuda.get_device_name(0),
                timed_single=timed_single, prepare=prepare, run_batch=run_batch,
                max_batch=BATCH_MAX, wait_ms=BATCH_WAIT_MS, queue_max=QUEUE_MAX)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("CLEF_BIND", "127.0.0.1"), port=int(os.environ.get("CLEF_PORT", "8000")))

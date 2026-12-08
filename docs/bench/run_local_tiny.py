#!/usr/bin/env python3
"""Run the smoke matrix on Qwen-Audio-3.1-Jev-Tiny locally on CPU through the qwen_audio_jev SDK.

Needs a separate venv with the SDK (CPU torch) and this repo's engine installed (see README, "Run Tiny locally"):
  JEV_CHECKPOINT=/path/to/jev-tiny python docs/bench/run_local_tiny.py --out run.json [--reversed] [--choice-only]

One resident worker serves all requests (a discarded warm-up request pays the model load, so clip times are warm). The
questions of a clip run one after another on the CPU, so a clip's time is their sum. Output has the same shape as
run_matrix.py. Audio is upsampled 8 -> 16 kHz by the engine's own decoder.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CLIPS = [("screener", "amd"), ("voicemail-after-ringtone", "amd"), ("voicemail", "amd"),
         ("angry-wants-human", "confirm"), ("different-day", "confirm"), ("yes-book-it", "confirm")]
QUESTIONS = {"amd": ROOT / "engine/questions/amd.yaml", "confirm": ROOT / "engine/questions/in_confirm.yaml"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--checkpoint", default=os.environ.get("JEV_CHECKPOINT"))
    ap.add_argument("--reversed", action="store_true", help="reverse the choice candidates")
    ap.add_argument("--choice-only", action="store_true")
    a = ap.parse_args()

    from qwen_audio_jev import JevModel
    from qwen_audio_jev.hf_runner import normalize_request

    from decision_engine.audio import decode, to_wav
    from decision_engine.models import AudioIn, Question
    from decision_engine.normalize import normalize_answers

    work = Path(tempfile.mkdtemp(prefix="jev-local-"))
    model = JevModel(checkpoint=a.checkpoint, gpus=0, work_dir=str(work / "runs"))
    plan = []  # (clip, qid, Question, request)
    for clip, kind in CLIPS:
        spec = yaml.safe_load(QUESTIONS[kind].read_text())
        raw = (ROOT / "data/clips" / kind / f"{clip}.wav").read_bytes()
        wav16 = work / f"{clip}.wav"
        wav16.write_bytes(to_wav(decode(AudioIn(format="wav", data=base64.b64encode(raw).decode()))))
        for qid, qd in spec["questions"].items():
            q = Question(**qd)
            if a.choice_only and q.type != "choice":
                continue
            req = {"task": q.type, "question_id": qid, "question": q.instructions, "audio": [str(wav16)]}
            if q.type == "choice":
                items = list(q.criteria.items())
                req["criteria"] = dict(reversed(items) if a.reversed else items)
            elif q.type == "score":
                req["criteria"] = q.options
            plan.append((clip, qid, q, req))

    # The first request is a warm-up (it pays the one-off model load) and is discarded: clip times are warm times.
    t0 = time.perf_counter()
    gen = model._batch_responses([normalize_request(plan[0][3])] + [normalize_request(p[3]) for p in plan],
                                 model.preflight())
    next(gen)
    load_ms = int((time.perf_counter() - t0) * 1000)
    print(f"model load + first request: {load_ms} ms", flush=True)
    per_clip: dict[str, dict] = {c: {"answers": {}, "ms": 0, "q": {}} for c, _ in CLIPS}
    last = time.perf_counter()
    for (clip, qid, q, _), resp in zip(plan, gen):
        now = time.perf_counter()
        ms = int((now - last) * 1000)
        last = now
        per_clip[clip]["answers"][qid] = resp["answers"][qid]
        per_clip[clip]["q"][qid] = ms
        per_clip[clip]["ms"] += ms
    results = []
    for clip, kind in CLIPS:
        spec = yaml.safe_load(QUESTIONS[kind].read_text())
        qs = {k: Question(**v) for k, v in spec["questions"].items() if not a.choice_only or v["type"] == "choice"}
        results.append({"clip": clip, "meta": {"vendor_ms": per_clip[clip]["ms"], "per_question_ms": per_clip[clip]["q"],
                                               "first_request_includes_load": clip == CLIPS[0][0]},
                        "answers": normalize_answers(per_clip[clip]["answers"], qs)})
        print(f"{clip:28s} {per_clip[clip]['ms']} ms {per_clip[clip]['q']}", flush=True)
    a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

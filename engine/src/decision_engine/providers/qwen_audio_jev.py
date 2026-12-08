"""Qwen-Audio-3.1-Jev (full) and Qwen-Audio-3.1-Jev-Tiny through their Gradio Spaces.

One question per call: the Space's /decide (full) or /decide_tiny (Tiny, CPU) takes a mode and a question.
  choice  options_text = one "name=description" line per candidate; returns a probability per candidate name
  noul    a proposition; returns {"True": p, "False": 1-p}
  score   levels_text = one level per line; returns "N. level" labels (N = 0-based index)
All three heads are native, so nothing is emulated. Both models are CC BY-NC-SA 4.0 (evaluation only).
The Space may be an id ("FunAudioLLM/qwen-audio-jev") or a URL; `api_name` picks the endpoint.
`option_order: reversed` reverses the choice candidates (the model's answers depend on candidate order).
"""
from __future__ import annotations

import asyncio
import tempfile
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult, UnsupportedError
from .http import hf_token_for, is_hf_space

VENDOR = "qwen_audio_jev"
SPACE = "FunAudioLLM/qwen-audio-jev"
MAX_OPTIONS = 64
_QUOTA = ("quota", "exceeded your")


def _line(text: str, what: str, forbid: str = "") -> str:
    text = text.strip()
    if not text:
        raise UnsupportedError(f"{what} is empty")
    for bad in ("\n", "\r", *forbid):
        if bad in text:
            raise UnsupportedError(f"{what} contains {bad!r}, which the Space's line-based fields cannot carry")
    return text


def build_call(qid: str, q: Question, order: str = "original") -> dict:
    """The Space's named parameters for one question (without the audio)."""
    kw: dict = {"mode": q.type, "question": _line(q.instructions.replace("\n", " "), f"question {qid}")}
    if q.type == "choice":
        if len(q.options) > MAX_OPTIONS:
            raise UnsupportedError(f"question {qid}: {len(q.options)} options, the model allows {MAX_OPTIONS}")
        lines = [f"{_line(name, f'question {qid} option name', '=')}="
                 f"{_line(desc, f'question {qid} option {name}')}" for name, desc in q.criteria.items()]
        if order == "reversed":
            lines.reverse()
        kw["options_text"] = "\n".join(lines)
    elif q.type == "score":
        levels = [_line(str(lv), f"question {qid} level") for lv in q.options]
        kw["levels_text"] = "\n".join(levels)
        kw["score_values_text"] = ", ".join(str(i + 1) for i in range(len(levels)))
    else:
        kw["true_desc"], kw["false_desc"] = "", ""
    return kw


def _confidences(o) -> dict[str, float] | None:
    head = o[0] if isinstance(o, (list, tuple)) and o else None
    rows = head.get("confidences") if isinstance(head, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    probs: dict[str, float] = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("confidence"), (int, float)) or r.get("label") is None:
            return None
        probs[str(r["label"])] = float(r["confidence"])
    return probs


def parse_output(q: Question, o) -> dict:
    """Map the Space's result back to a System One answer; anything unreadable is a refusal."""
    probs = _confidences(o)
    if probs is None:
        return {"type": "refusal"}
    if q.type == "noul":
        true = next((v for k, v in probs.items() if k.strip().lower() == "true"), None)
        return {"type": "noul", "noul": true} if true is not None else {"type": "refusal"}
    if q.type == "score":
        probs = {(k.split(". ", 1)[1] if k.split(". ", 1)[0].isdigit() and ". " in k else k): v
                 for k, v in probs.items()}
        return {"type": "score", "probabilities": probs}
    top = max(probs, key=probs.get)
    return {"type": "choice", "choice": top, "probabilities": probs}


class QwenAudioJevProvider:
    name = VENDOR

    def __init__(self, model: str | None, params: dict):
        self.model = params.get("space") or model or SPACE  # a `space` param (id or URL, e.g. a self-hosted app) wins
        self.params = params
        self.api_name = params.get("api_name", "/decide")
        self.capabilities = Capabilities(
            native_types=frozenset({"choice", "noul", "score"}), max_questions=1,
            min_seconds=float(params.get("min_seconds", 0.3)), max_seconds=float(params.get("max_seconds", 30)),
            accepts_state=False, self_hosted=not is_hf_space(self.model), data_leaves_network=is_hf_space(self.model),
            max_options=MAX_OPTIONS,
        )
        self.cost = CostModel()  # free Space (ZeroGPU quota / CPU), no per-token price
        self.client_factory = self._connect
        self._client = None
        self._lock = threading.Lock()

    def _connect(self):
        from gradio_client import Client  # lazy: heavy, and only the Space-backed providers need it

        return Client(self.model, token=hf_token_for(self.model), verbose=False)  # HF_TOKEN only to Hugging Face, over HTTPS

    def _get_client(self):
        with self._lock:
            if self._client is None:
                self._client = self.client_factory()
            return self._client

    def validate(self, questions: dict[str, Question]) -> None:
        for qid, q in questions.items():
            build_call(qid, q)

    def _predict(self, wav: bytes, kw: dict):
        from gradio_client import handle_file

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(wav)
            f.flush()
            job = self._get_client().submit(api_name=self.api_name, audio_0=handle_file(f.name), **kw)
            try:
                return job.result(timeout=float(self.params.get("timeout_s", 120)))
            except FutureTimeout as e:
                job.cancel()
                raise ProviderError("timeout", 502, True, VENDOR, "Space did not answer in time") from e

    def _predict_with_retry(self, wav: bytes, kw: dict):
        attempts = int(self.params.get("max_attempts", 3))
        wait = float(self.params.get("retry_wait_s", 2))
        for attempt in range(1, attempts + 1):
            try:
                return self._predict(wav, kw)
            except ProviderError:
                raise
            except Exception as e:  # gradio AppError, httpx errors, Space restarts
                msg = str(e)
                if any(k in msg.lower() for k in _QUOTA):
                    raise ProviderError("quota_exceeded", 429, False, VENDOR, msg) from e
                if attempt == attempts:
                    raise ProviderError("vendor_error", 502, True, VENDOR, msg) from e
                with self._lock:
                    self._client = None  # reconnect: the Space may have restarted
                time.sleep(wait * attempt)

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        order = self.params.get("option_order", "original")
        calls = {qid: build_call(qid, q, order) for qid, q in questions.items()}
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(asyncio.to_thread(self._predict_with_retry, wav, kw) for kw in calls.values()))
        vendor_ms = int((time.perf_counter() - t0) * 1000)
        answers = {qid: parse_output(questions[qid], o) for qid, o in zip(calls, outs)}
        return ProviderResult(answers=answers, model=self.model, vendor_ms=vendor_ms)

"""DuplexJev through its public Hugging Face Space (gradio endpoint /decide).

The Space takes a question table as text, one line per question:
    id | question text | option; option; ...
and returns a table row per question: [id, answer, "NN%", "option NN% · option NN% · ..."].
DuplexJev is choice-only; noul/score are emulated by the shared layer.
The hosted trial API in mainland China is deliberately not supported.
"""
from __future__ import annotations

import asyncio
import re
import tempfile
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout

from ..models import Question
from .base import Capabilities, CostModel, ProviderError, ProviderResult, UnsupportedError
from .http import hf_token_for

VENDOR = "duplexjev"
SPACE = "BitKnight/DuplexJev"
MAX_OPTIONS = 26
LINE_BREAKERS = ("|", "\n", "\r")  # split the "id | question | options" line
OPTION_BREAKERS = LINE_BREAKERS + (";", "·")  # also split the option list or the result cell
_PCT = re.compile(r"^(.*\S)\s+(\d+(?:\.\d+)?)%$")
_GPU_MS = re.compile(r"\*\*(\d+)\s*ms\*\*")
_QUOTA = ("quota", "exceeded your")


def _clean(text: str, what: str, forbidden: tuple[str, ...] = LINE_BREAKERS) -> str:
    text = text.strip()
    for sep in forbidden:
        if sep in text:
            raise UnsupportedError(f"{what} contains {sep!r}, which the DuplexJev question table cannot carry")
    if not text:
        raise UnsupportedError(f"{what} is empty")
    return text


def build_table(questions: dict[str, Question], option_text: str = "description") -> tuple[str, dict[str, dict[str, str]]]:
    """Return the Space's question table and, per question, a map option text -> option id."""
    lines: list[str] = []
    back: dict[str, dict[str, str]] = {}
    for qid, q in questions.items():
        if q.type != "choice":
            raise UnsupportedError(f"question {qid}: DuplexJev is choice-only (got {q.type})")
        if len(q.options) > MAX_OPTIONS:
            raise UnsupportedError(f"question {qid}: {len(q.options)} options, DuplexJev allows {MAX_OPTIONS}")
        texts: dict[str, str] = {}
        for name, desc in q.criteria.items():
            label = _clean(desc if option_text == "description" else name, f"question {qid} option {name}",
                           OPTION_BREAKERS)
            if label in texts:
                raise UnsupportedError(f"question {qid}: two options share the text {label!r}")
            texts[label] = name
        sent_id = _clean(qid, "question id")
        if sent_id in back:
            raise UnsupportedError(f"question ids {qid!r} collide once trimmed")
        lines.append(f"{sent_id} | {_clean(q.instructions, f'question {qid}')} | {'; '.join(texts)}")
        back[sent_id] = texts
    return "\n".join(lines), back


def _pct(cell) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)%", str(cell))
    return float(m.group(1)) / 100 if m else None


def parse_table(df, back: dict[str, dict[str, str]]) -> dict[str, dict]:
    """Map the Space's result rows back to System One choice answers keyed by question id."""
    rows = df.get("data") if isinstance(df, dict) else None
    if not isinstance(rows, list):
        raise ProviderError("bad_response", 502, False, VENDOR, "Space returned no result table")
    answers: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        qid, answer = str(row[0]).strip(), str(row[1]).strip()
        texts = back.get(qid)
        if texts is None or answer not in texts:
            continue  # unknown row or answer -> normalisation turns the missing answer into a refusal
        top = _pct(row[2])
        if top is None:  # no readable confidence: keep the Space's pick, let normalisation one-hot it
            answers[qid] = {"type": "choice", "choice": texts[answer]}
            continue
        probs = {texts[answer]: top}
        for part in str(row[3] if len(row) > 3 else "").split("·"):
            m = _PCT.match(part.strip())
            if m and m.group(1) in texts:
                probs[texts[m.group(1)]] = float(m.group(2)) / 100
        answers[qid] = {"type": "choice", "choice": texts[answer], "probabilities": probs}
    return answers


class DuplexJevProvider:
    name = VENDOR

    def __init__(self, model: str | None, params: dict):
        self.model = model or params.get("space", SPACE)
        self.params = params
        self.capabilities = Capabilities(
            native_types=frozenset({"choice"}), max_questions=16,
            min_seconds=float(params.get("min_seconds", 0.3)), max_seconds=float(params.get("max_seconds", 30)),
            accepts_state=False, self_hosted=False, data_leaves_network=True,
            max_options=MAX_OPTIONS,
        )
        self.cost = CostModel()  # free Space (ZeroGPU quota), no per-token price
        self.client_factory = self._connect
        self._client = None
        self._lock = threading.Lock()

    def _connect(self):
        from gradio_client import Client  # imported lazily: heavy, and only this provider needs it

        return Client(self.model, token=hf_token_for(self.model), verbose=False)  # HF_TOKEN only to Hugging Face, over HTTPS

    def _get_client(self):
        with self._lock:
            if self._client is None:
                self._client = self.client_factory()
            return self._client

    def validate(self, questions: dict[str, Question]) -> None:
        build_table(questions, self.params.get("option_text", "description"))

    def _predict(self, wav: bytes, text: str):
        from gradio_client import handle_file

        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(wav)
            f.flush()
            job = self._get_client().submit(handle_file(f.name), self.params.get("lang", "en"), text,
                                            int(self.params.get("n_perm", 1)), api_name="/decide")
            try:
                return job.result(timeout=float(self.params.get("timeout_s", 30)))
            except FutureTimeout as e:
                job.cancel()
                raise ProviderError("timeout", 502, True, VENDOR, "Space did not answer in time") from e

    def _predict_with_retry(self, wav: bytes, text: str):
        attempts = int(self.params.get("max_attempts", 3))
        wait = float(self.params.get("retry_wait_s", 2))
        for attempt in range(1, attempts + 1):
            try:
                return self._predict(wav, text)
            except ProviderError:
                raise
            except Exception as e:  # gradio AppError, httpx errors, Space restarts
                msg = str(e)
                if any(k in msg.lower() for k in _QUOTA):
                    raise ProviderError("quota_exceeded", 429, False, VENDOR, msg) from e
                if attempt == attempts:
                    raise ProviderError("vendor_error", 502, True, VENDOR, msg) from e
                with self._lock:
                    self._client = None  # reconnect: the Space may have restarted or been rebuilt
                time.sleep(wait * attempt)

    async def decide(self, wav: bytes, seconds: float, questions: dict[str, Question], state: str | None) -> ProviderResult:
        text, back = build_table(questions, self.params.get("option_text", "description"))
        t0 = time.perf_counter()
        out = await asyncio.to_thread(self._predict_with_retry, wav, text)
        vendor_ms = int((time.perf_counter() - t0) * 1000)
        if not isinstance(out, (list, tuple)) or len(out) < 2:
            raise ProviderError("bad_response", 502, False, VENDOR, "Space returned an unexpected shape")
        summary, df = out[0], out[1]
        m = _GPU_MS.search(str(summary))
        return ProviderResult(answers=parse_table(df, back), model=self.model, vendor_ms=vendor_ms,
                              extra={"gpu_ms": int(m.group(1)) if m else None})

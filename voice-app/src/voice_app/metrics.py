"""Tiny in-process Prometheus registry (single asyncio loop, no locking). Labels are enums only: an unknown
label value is mapped to 'other', so cardinality is bounded and no call id or token can ever appear."""
from __future__ import annotations

BUCKETS = (100, 250, 500, 1000, 2000)
CALL_REASONS = (
    "booked", "transfer", "completed", "no_input", "media_timeout", "replaced",
    "call_completed", "app_closed", "media_closed", "shutdown", "transfer_timeout", "other",
)
DECISION_SOURCES = ("voice", "dtmf", "noInput", "error", "other")

# name -> (type, help, label name, allowed label values)
_SPEC = {
    "voiceapp_active_calls": ("gauge", "Calls currently registered", None, ()),
    "voiceapp_calls_total": ("counter", "Finished calls by end reason", "reason", CALL_REASONS),
    "voiceapp_decisions_total": ("counter", "Turn decisions by source", "source", DECISION_SOURCES),
    "voiceapp_decide_ms": ("histogram", "Speech end to decision in ms (includes decide queueing)", None, ()),
    "voiceapp_tts_requests_total": ("counter", "TTS synth requests", None, ()),
    "voiceapp_tts_cache_hits_total": ("counter", "TTS requests served from the cache", None, ()),
    "voiceapp_media_frames_late_total": ("counter", "Outbound frames sent more than 40 ms late", None, ()),
    "voiceapp_playout_mark_timeouts_total": ("counter", "Engine playout marks never answered (resolved by timeout)", None, ()),
    "voiceapp_vad_batches_total": ("counter", "Batched Silero ONNX runs", None, ()),
    "voiceapp_vad_chunks_total": ("counter", "32 ms chunks scored by the batched VAD", None, ()),
    "voiceapp_vad_errors_total": ("counter", "Batched VAD ONNX runs that failed (chunks scored 0.0)", None, ()),
    "voiceapp_engine_vad_calls_total": ("counter", "Calls whose engine offered VAD (engine VAD path used)", None, ()),
    "voiceapp_utterances_total": ("counter", "Utterances received from the engine VAD", None, ()),
    "voiceapp_tts_warm_done": ("gauge", "1 once TTS warm-up finished (or is disabled)", None, ()),
}


def _fmt(v: float) -> str:
    """Exact numbers: ints as ints (no exponent form), other floats via repr."""
    return str(int(v)) if v == int(v) else repr(float(v))


class Metrics:
    def __init__(self) -> None:
        self._v: dict[tuple[str, str | None], float] = {}
        for name, (typ, _h, _l, allowed) in _SPEC.items():
            if typ == "histogram":
                for b in (*BUCKETS, "+Inf"):
                    self._v[(name + "_bucket", str(b))] = 0
                self._v[(name + "_sum", None)] = 0
                self._v[(name + "_count", None)] = 0
            elif allowed:
                for a in allowed:
                    self._v[(name, a)] = 0
            else:
                self._v[(name, None)] = 0

    def inc(self, name: str, label: str | None = None, n: float = 1) -> None:
        _t, _h, lname, allowed = _SPEC[name]
        if lname is not None:
            label = label if label in allowed else "other"
        else:
            label = None
        self._v[(name, label)] += n

    def set(self, name: str, value: float) -> None:
        self._v[(name, None)] = value

    def observe(self, name: str, value: float) -> None:
        for b in BUCKETS:
            if value <= b:
                self._v[(name + "_bucket", str(b))] += 1
        self._v[(name + "_bucket", "+Inf")] += 1
        self._v[(name + "_sum", None)] += value
        self._v[(name + "_count", None)] += 1

    def render(self) -> str:
        out: list[str] = []
        for name, (typ, help_, lname, _a) in _SPEC.items():
            out += [f"# HELP {name} {help_}", f"# TYPE {name} {typ}"]
            for (n, label), v in self._v.items():
                if n == name and lname:
                    out.append(f'{n}{{{lname}="{label}"}} {_fmt(v)}')
                elif n == name:
                    out.append(f"{n} {_fmt(v)}")
                elif typ == "histogram" and n.startswith(name + "_"):
                    if n.endswith("_bucket"):
                        out.append(f'{n}{{le="{label}"}} {_fmt(v)}')
                    else:
                        out.append(f"{n} {_fmt(v)}")
        return "\n".join(out) + "\n"

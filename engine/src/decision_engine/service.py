"""The shared decision pipeline every provider goes through."""
from __future__ import annotations

import asyncio
import time
import uuid

from .audio import decode, pad_to, to_wav
from .emulate import chunks, to_native
from .models import DecideRequest, DecideResponse
from .normalize import normalize_answers
from .profiles import Profile
from .providers.base import DecisionProvider, UnsupportedError


class BadAudioError(Exception):
    pass


def check_questions(questions, caps) -> None:
    """Capability checks run before the call and fail loudly with 422."""
    for qid, q in questions.items():
        if q.type == "choice":
            if caps.max_options is not None and len(q.options) > caps.max_options:
                raise UnsupportedError(f"question {qid}: {len(q.options)} options, provider allows {caps.max_options}")
            if caps.max_option_name is not None:
                for name in q.options:
                    if len(name) > caps.max_option_name:
                        raise UnsupportedError(f"question {qid}: option name longer than {caps.max_option_name} chars")
        elif q.type == "score" and caps.max_levels is not None and len(q.options) > caps.max_levels:
            raise UnsupportedError(f"question {qid}: {len(q.options)} score levels, provider allows {caps.max_levels}")


async def decide(req: DecideRequest, profile: Profile, provider: DecisionProvider) -> DecideResponse:
    t0 = time.perf_counter()
    caps = provider.capabilities
    try:
        clip = decode(req.audio)
    except Exception as e:  # malformed base64 / wav header
        raise BadAudioError(str(e)) from e

    if clip.seconds < caps.min_seconds:
        if not profile.pad_short:
            raise UnsupportedError(f"clip is {clip.seconds:.2f}s; {provider.name} needs at least {caps.min_seconds}s")
        clip = pad_to(clip, caps.min_seconds)
    if clip.seconds > caps.max_seconds:
        raise UnsupportedError(f"clip is {clip.seconds:.2f}s; {provider.name} accepts at most {caps.max_seconds}s")

    questions = dict(req.questions)
    if profile.extras == "off" and len(questions) > caps.max_questions:
        extras = set(profile.params.get("extras", []))
        questions = {k: v for k, v in questions.items() if k not in extras} or questions

    check_questions(questions, caps)
    native, back = to_native(questions, caps.native_types)
    parts = chunks(native, caps.max_questions)
    validate = getattr(provider, "validate", None)
    if validate is not None:  # adapter-specific limits, checked for every chunk before any call
        for part in parts:
            validate(part)
    wav = to_wav(clip)
    state = req.state if caps.accepts_state else None
    results = await asyncio.gather(*(provider.decide(wav, clip.seconds, part, state) for part in parts))

    t_norm = time.perf_counter()
    raw: dict[str, dict] = {}
    for r in results:
        raw.update(r.answers)
    answers = normalize_answers(back(raw), questions)
    t_end = time.perf_counter()

    tokens = [r.input_tokens for r in results]
    input_tokens = sum(tokens) if all(t is not None for t in tokens) else None
    return DecideResponse(
        answers=answers,
        provider=provider.name,
        model=results[0].model,
        latencyMs={
            "total": int((t_end - t0) * 1000),
            "vendor": max(r.vendor_ms for r in results),
            "normalize": int((t_end - t_norm) * 1000),
        },
        usage={
            "audioSeconds": round(clip.seconds, 3),
            "inputTokens": input_tokens,
            "estUsd": sum(provider.cost.estimate(r.input_tokens, clip.seconds) for r in results),
        },
        requestId=str(uuid.uuid4()),
    )

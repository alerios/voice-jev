"""HTTP helpers shared by vendor adapters: bounded retries and error mapping."""
from __future__ import annotations

import asyncio
import base64
import os
import re
from urllib.parse import urlsplit

import httpx

from .base import ProviderError

RETRYABLE = {429, 500, 503}
MAX_RETRIES = 3


def is_hf_space(src: str) -> bool:
    """True for a Hugging Face Space id (`owner/name`) or an https URL on huggingface.co / *.hf.space."""
    if re.fullmatch(r"[\w.-]+/[\w.-]+", src):
        return True
    u = urlsplit(src)
    host = (u.hostname or "").lower()
    return u.scheme == "https" and (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.space"))


def hf_token_for(src: str) -> str | bool:
    """The `token` for gradio_client.Client(src): HF_TOKEN only for a Hugging Face Space over HTTPS, otherwise False.
    Never None: huggingface_hub reads a None token as "use the saved login token", so an unset HF_TOKEN or a
    non-Hugging Face host (a self-hosted app, plain HTTP) sends no token at all."""
    return (os.environ.get("HF_TOKEN") or False) if is_hf_space(src) else False


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    """Vendor's Retry-After, but never less than our own backoff (a 0 would spin)."""
    backoff = 0.25 * 2**attempt
    value = resp.headers.get("retry-after")
    if value:
        try:
            return max(backoff, float(value))
        except ValueError:
            pass
    return backoff


def _error_code(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return f"http_{resp.status_code}"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        code = err.get("code") or err.get("status")
        if code is not None:
            return str(code)
    if isinstance(body, dict) and isinstance(body.get("errors"), list) and body["errors"]:
        first = body["errors"][0]
        if isinstance(first, dict) and first.get("code") is not None:
            return str(first["code"])
    return f"http_{resp.status_code}"


async def post_with_retry(client: httpx.AsyncClient, url: str, *, vendor: str, budget_s: float = 2.0,
                          **kw) -> httpx.Response:
    waited, attempt = 0.0, 0
    while True:
        try:
            resp = await client.post(url, **kw)
        except httpx.TransportError as e:
            raise ProviderError("network", 502, True, vendor, str(e)) from e
        if resp.is_success:
            return resp
        if resp.status_code in RETRYABLE:
            wait = _retry_after(resp, attempt)
            if attempt < MAX_RETRIES and waited + wait <= budget_s:
                await asyncio.sleep(wait)
                waited += wait
                attempt += 1
                continue
        raise ProviderError(_error_code(resp), resp.status_code, resp.status_code in RETRYABLE, vendor,
                            resp.text[:500])


def require_env(name: str, vendor: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ProviderError("missing_key", 500, False, vendor, f"environment variable {name} is not set")
    return value


def wav_data_url(wav: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(wav).decode()


def questions_json(questions) -> dict:
    return {qid: q.model_dump(exclude_none=True) for qid, q in questions.items()}


def input_tokens_from(usage: dict | None) -> int | None:
    """Vendors name the prompt-token count differently; take the first one present."""
    if not isinstance(usage, dict):
        return None
    for key in ("input_tokens", "prompt_tokens", "total_input_tokens"):
        if isinstance(usage.get(key), (int, float)):
            return int(usage[key])
    return None


def json_body(resp: httpx.Response, vendor: str) -> dict:
    """Parse a 2xx body; anything that is not a JSON object is a vendor fault (502)."""
    try:
        data = resp.json()
    except ValueError as e:
        raise ProviderError("bad_response", 502, False, vendor, "response is not JSON") from e
    if not isinstance(data, dict):
        raise ProviderError("bad_response", 502, False, vendor, "response is not a JSON object")
    return data

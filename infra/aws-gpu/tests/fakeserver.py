"""A fake Clef System One server for bench/parity tests: deterministic answers derived from the request body."""
import asyncio
import hashlib
import time

import httpx
from fastapi import FastAPI


def _unit(seed: str, i: int) -> float:
    return int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def answers_for(body: dict, nudge: float = 0.0, flip: bool = False) -> dict:
    """Same shape as joint_schema_model.systemone (+ the server's score rescale)."""
    seed = body["audio"][0][-64:] + body.get("state", "")
    out = {}
    for qid, q in body["questions"].items():
        if q["type"] == "noul":
            out[qid] = {"type": "noul", "noul": round(min(1.0, _unit(seed + qid, 0) + nudge), 4)}
            continue
        opts = list(q["criteria"])
        raw = [0.1 + _unit(seed + qid, i) for i in range(len(opts))]
        raw[0] += nudge * sum(raw)
        tot = sum(raw)
        probs = {o: round(r / tot, 4) for o, r in zip(opts, raw)}
        if q["type"] == "choice":
            best = max(probs, key=probs.get)
            if flip:
                best = sorted(probs, key=probs.get)[0]
            out[qid] = {"type": "choice", "choice": best, "confidence": probs[best], "probabilities": probs}
        else:
            idx = {str(i): probs[o] for i, o in enumerate(opts)}
            out[qid] = {"type": "score", "score": round(sum(i * p for i, p in enumerate(idx.values())) / (len(opts) - 1), 4),
                        "confidence": max(idx.values()), "legend": {str(i): o for i, o in enumerate(opts)}, "probabilities": idx}
    return out


class Fake:
    """`service_s`: each request holds the single worker for this long (a locked batch-1 server)."""

    def __init__(self, service_s=0.0, nudge=0.0, flip=False, fail_after=None, status=200):
        self.service_s, self.nudge, self.flip, self.fail_after, self.status = service_s, nudge, flip, fail_after, status
        self.calls = 0
        self.inflight = self.peak = 0
        self._lock = asyncio.Lock()
        self.app = FastAPI()

        @self.app.post("/v1/systemone")
        async def systemone(body: dict):
            self.calls += 1
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
            try:
                if self.fail_after is not None and self.calls > self.fail_after:
                    return __import__("fastapi").responses.JSONResponse({"detail": "boom"}, status_code=500)
                if self.service_s:
                    async with self._lock:
                        await asyncio.sleep(self.service_s)
                return {"model": body["model"], "answers": answers_for(body, self.nudge, self.flip),
                        "usage": {"input_tokens": 1, "output_tokens": 0}, "gpu_ms": [int(self.service_s * 1000)]}
            finally:
                self.inflight -= 1


def client_for(**servers: Fake) -> httpx.AsyncClient:
    """One client routing by host name: client_for(a=Fake(), b=Fake()) serves http://a and http://b."""
    transports = {f"{n}": httpx.ASGITransport(app=f.app) for n, f in servers.items()}

    async def handler(request: httpx.Request) -> httpx.Response:
        return await transports[request.url.host].handle_async_request(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))

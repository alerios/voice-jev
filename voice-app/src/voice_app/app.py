"""FastAPI app: call-app socket (/app, jambonz-compatible), listen media endpoint (/media/{token}) and /healthz."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from fastapi import FastAPI, Response, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketState

from .audio import FRAME_BYTES, SAMPLE_RATE
from .config import Settings
from .decide import DecideClient
from .metrics import Metrics
from .runtime.backends import Appointments
from .runtime.calllog import CallLog
from .runtime.dialogue import Dialogue, DialogueError, load as load_dialogue
from .runtime.runner import Runner, static_prompts
from .tts import CachedTts, make_tts, warm
from .turns import Turn, TurnEngine
from .vad import SileroVad, TurnDetector
from .vad_batch import VadBatcher

log = logging.getLogger("voice_app.app")

MODEL = Path(__file__).resolve().parents[2] / "models" / "silero_vad.onnx"
SUBPROTOCOL = "ws.jambonz.org"
_DIALOGUE_NAME = re.compile(r"[A-Za-z0-9_]+")
MAX_MEDIA_BYTES = 1 << 20  # a 20 ms frame is 320 bytes; an engine-VAD utterance (30 s max) is 480 KB
MAX_APP_TEXT = 256 * 1024
TRANSFER_TIMEOUT_S = 5.0
TRANSFER_ATTEMPTS = 3  # the first POST plus up to 2 retries, only after an ambiguous outcome
TRANSFER_RETRY_DELAY_S = 0.5

# The POST never left this process: safe to treat as "not sent" and fall back to hangup.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
# The request may have reached the webhook (and the transfer may be running): outcome unknown.
_AMBIGUOUS = (asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError)


def transfer_webhook_in_clear(url: str) -> bool:
    """True when the webhook URL is http:// to a host that is not loopback: the bearer token would cross the network
    unencrypted."""
    try:
        u = urlsplit(url)
        host = u.hostname or ""
    except ValueError:
        return False
    if u.scheme.lower() != "http":
        return False
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True


def build_transfer_request(settings: Settings, sip_headers: dict, reason: str) -> tuple[str, bytes] | None:
    """(url, body) for the transfer webhook, or None when it is off (URL or token empty) or the id header is
    missing/blank (the call then hangs up). `{id}` is URL-quoted; `{reason}` is JSON-escaped."""
    if not settings.transfer_webhook_url or not settings.transfer_webhook_token:
        return None
    want = settings.transfer_webhook_id_header.lower()
    ident = next((v.strip() for k, v in sip_headers.items()
                  if isinstance(k, str) and k.lower() == want and isinstance(v, str) and v.strip()), None)
    if ident is None:
        return None
    url = settings.transfer_webhook_url.replace("{id}", quote(ident, safe=""))
    body = settings.transfer_webhook_body.replace("{reason}", json.dumps(reason)[1:-1])
    return url, body.encode()


@dataclass
class Deps:
    """Injection points for tests; anything left None is built from settings."""

    tts: Any = None
    decide: Any = None
    vad_session: Any = None
    vad_batcher: Any = None  # None = build one on the shared session


class RedactMediaToken(logging.Filter):
    """Uvicorn logs the request path; replace `/media/<token>` so tokens never reach the logs."""

    _RE = re.compile(r"/media/[^\s\"'?#]+")

    def _r(self, v):
        return self._RE.sub("/media/<redacted>", v) if isinstance(v, str) else v

    def filter(self, record: logging.LogRecord) -> bool:
        # keep the args shape: uvicorn's AccessFormatter unpacks exactly five values
        record.msg = self._r(record.msg)
        a = record.args
        if isinstance(a, tuple):
            record.args = tuple(self._r(x) for x in a)
        elif isinstance(a, dict):
            record.args = {k: self._r(x) for k, x in a.items()}
        return True


def install_log_redaction() -> None:
    for name in ("uvicorn.error", "uvicorn.access", "uvicorn"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, RedactMediaToken) for f in lg.filters):
            lg.addFilter(RedactMediaToken())


class WsMedia:
    """MediaPort over the engine's media websocket. Sends after the socket went away are dropped."""

    def __init__(self) -> None:
        self.ws: WebSocket | None = None
        self.closed = False
        self.connected_at: float | None = None
        self.on_first_audio = None  # called once with ms from media connect to the first frame sent
        self._first_sent = False

    async def send_audio(self, frame: bytes) -> None:
        if self.ws is not None and not self.closed:
            await self.ws.send_bytes(frame)
            if not self._first_sent:
                self._first_sent = True
                if self.on_first_audio is not None and self.connected_at is not None:
                    self.on_first_audio(int((time.monotonic() - self.connected_at) * 1000))

    async def kill_audio(self) -> None:
        if self.ws is not None and not self.closed:
            await self.ws.send_text('{"type":"killAudio"}')

    async def send_text(self, obj: dict) -> None:
        if self.ws is not None and not self.closed:
            await self.ws.send_text(json.dumps(obj, separators=(",", ":")))

    async def close(self, code: int = 1000) -> None:
        if self.ws is None or self.closed:
            return
        self.closed = True
        try:
            await self.ws.close(code=code)
        except Exception:
            pass


class CallContext:
    def __init__(self, call_sid: str, token: str, registry: "CallRegistry"):
        self.call_sid, self.token, self.registry = call_sid, token, registry
        self.media = WsMedia()
        self.log: CallLog | None = None
        self.runner: Runner | None = None
        self.engine: TurnEngine | None = None
        self.vad_slot = None  # this call's VadSlot; released once in finish()
        self.turns: asyncio.Queue[Turn] = asyncio.Queue()
        self.pump: asyncio.Task | None = None
        self.timer: asyncio.Task | None = None
        self.finished = False
        self.end_reason: str | None = None
        self.started = False
        self.bad_frames = 0
        self.engine_vad = False  # the engine offered VAD on this call (first metadata frame)
        self.expect_utterance: int | None = None  # bytes of the utterance that must follow a speechEnd
        self.settings: Settings | None = None  # set by session:new; read for the transfer webhook
        self.sip_headers: dict = {}  # session:new data.sip.headers
        self.transferred = False
        self.transfer_max_wait_s = 3600.0
        self.transfer_unknown_max_wait_s = 60.0
        self.transfer_task: asyncio.Task | None = None
        self._buf = bytearray()

    async def _pump(self) -> None:
        """Runs engine.start for each turn the runner emits, in order (send_turn is sync)."""
        while True:
            turn = await self.turns.get()
            try:
                await self.engine.start(turn)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("engine.start failed call=%s", self.call_sid)

    async def end_call(self, reason: str) -> None:
        """Called by the runner once the final turn's playback has drained (from the engine's dispatcher,
        which engine.close() would cancel, so the teardown runs in its own task)."""
        self.end_reason = reason  # set before closing the media socket so its finally cannot label the call
        if reason == "transfer" and self.settings is not None:
            reason_text = getattr(self.runner, "transfer_reason", None) or "transfer"
            req = build_transfer_request(self.settings, self.sip_headers, reason_text)
            if req is not None:
                self.transfer_task = self.registry.spawn(
                    self._transfer(req[0], req[1], self.settings.transfer_webhook_token), f"transfer:{self.call_sid}")
                return
        await self.media.close(1000)
        self.registry.spawn(self.finish(reason), f"finish:{self.call_sid}")

    async def _post_transfer(self, url: str, body: bytes, token: str) -> str:
        """POST the transfer; returns "accepted", "refused", "not_sent" or "unknown".

        A connect failure means the POST never left ("not_sent"). A timeout or a read/protocol error after
        sending is ambiguous: the webhook may have accepted it, so retry with the same Idempotency-Key (the
        webhook answers a replay of a request that landed with 202). So after an ambiguous attempt a non-202
        answer to the retry means THIS key did not land: a 5xx is refused (nothing is pending). A 409 is kept as
        "unknown": it can only come from a different transfer already pending (or a not-yet-stable call), so
        something is in progress and hanging up could cut it. Never logs the token."""
        key = str(uuid.uuid4())
        ambiguous = False
        for attempt in range(1, TRANSFER_ATTEMPTS + 1):
            if attempt > 1:
                await asyncio.sleep(TRANSFER_RETRY_DELAY_S)
            try:
                # both bounds on purpose: the httpx timeout is per phase (connect/read), wait_for caps the POST
                async with httpx.AsyncClient(timeout=TRANSFER_TIMEOUT_S) as http:
                    r = await asyncio.wait_for(http.post(
                        url, content=body,
                        headers={"Authorization": f"Bearer {token}", "Idempotency-Key": key,
                                 "Content-Type": "application/json"}), TRANSFER_TIMEOUT_S)
            except asyncio.CancelledError:
                raise
            except _NOT_SENT as e:
                if not ambiguous:
                    log.warning("call %s: transfer not sent (%s)", self.call_sid, type(e).__name__)
                    return "not_sent"
                log.warning("call %s: transfer retry %d not sent (%s)", self.call_sid, attempt, type(e).__name__)
                continue
            except _AMBIGUOUS as e:
                ambiguous = True
                log.warning("call %s: transfer outcome unknown on attempt %d (%s)",
                            self.call_sid, attempt, type(e).__name__)
                continue
            except Exception as e:
                log.warning("call %s: transfer failed (%s)", self.call_sid, type(e).__name__)
                return "unknown" if ambiguous else "refused"
            if r.status_code == 202:
                return "accepted"
            if ambiguous and r.status_code == 409:
                # not "our attempt landed" (that would replay as 202): another transfer is pending
                log.warning("call %s: transfer retry got 409: another transfer is pending", self.call_sid)
                return "unknown"
            log.warning("call %s: transfer refused status=%s", self.call_sid, r.status_code)
            return "refused"
        return "unknown" if ambiguous else "not_sent"

    async def _transfer(self, url: str, body: bytes, token: str) -> None:
        """POST the transfer webhook. Accepted, or outcome unknown (it may be in progress): keep the stream open
        until the call ends (BYE from the far side), under the safety cap; never hang up mid-transfer. Refused or
        never sent: fall back to closing media (the actionHook then answers hangup). Unknown: keep the stream
        only for the short unknown cap, then fall back the same way."""
        outcome = await self._post_transfer(url, body, token)
        if outcome in ("refused", "not_sent"):
            log.warning("call %s: transfer %s, hanging up", self.call_sid, outcome.replace("_", " "))
            await self.media.close(1000)
            return
        if outcome == "accepted":
            log.info("call %s: transfer accepted, waiting for the call to end", self.call_sid)
        else:
            log.warning("call %s: transfer outcome unknown, keeping the stream for up to %.0fs",
                        self.call_sid, self.transfer_unknown_max_wait_s)
            self.transferred = True
            await asyncio.sleep(self.transfer_unknown_max_wait_s)
            log.warning("call %s: transfer still unknown after %.0fs, hanging up",
                        self.call_sid, self.transfer_unknown_max_wait_s)
            self.transferred = False
            await self.media.close(1000)
            return
        self.transferred = True
        # safety cap: a lost BYE with both sockets still open would otherwise leak the call forever
        await asyncio.sleep(self.transfer_max_wait_s)
        log.warning("call %s: no call end %.0fs after transfer, finishing", self.call_sid, self.transfer_max_wait_s)
        self.end_reason = "transfer_timeout"
        await self.media.close(1000)
        await self.finish("transfer_timeout")

    async def finish(self, reason: str) -> None:
        if self.finished:
            return
        self.finished = True
        reason = self.end_reason or reason
        if self.registry.metrics is not None:
            self.registry.metrics.inc("voiceapp_calls_total", reason)
        self.registry.forget(self)
        me = asyncio.current_task()
        for t in (self.timer, self.pump, self.transfer_task):
            if t is not None and t is not me:
                t.cancel()
        if self.engine is not None:
            await self.engine.close()
        if self.runner is not None:
            await self.runner.abort(reason)  # no-op if the runner already closed the log itself
        elif self.log is not None:
            self.log.close(reason)
        if self.vad_slot is not None:
            self.vad_slot.release()
        await self.media.close(1000)

    async def on_vad_event(self, ev: dict) -> None:
        if ev.get("type") == "speechEnd":
            b = ev.get("bytes")
            self.expect_utterance = b if isinstance(b, int) and not isinstance(b, bool) and b >= 0 else None
        else:
            self.expect_utterance = None
        if not self.transferred:
            await self.engine.on_vad_event(ev)

    async def feed_media(self, data: bytes) -> None:
        """Re-chunk to exact FRAME_BYTES frames; counts frames of any other size. With engine VAD a binary
        message is an utterance: accepted only right after a speechEnd whose `bytes` equals its length."""
        if self.transferred:
            return  # transferred: the dialogue is over, just keep the stream open
        if self.engine_vad:
            expected, self.expect_utterance = self.expect_utterance, None
            if expected is None or expected != len(data):
                self.bad_frames += 1
                self.engine.on_clip_dropped()
                return
            if self.registry.metrics is not None:
                self.registry.metrics.inc("voiceapp_utterances_total")
            await self.engine.on_utterance(data)
            return
        if len(data) != FRAME_BYTES:
            self.bad_frames += 1
        self._buf += data
        n = len(self._buf) - len(self._buf) % FRAME_BYTES
        if n == 0:
            return
        with memoryview(self._buf) as view:
            chunks = [bytes(view[i : i + FRAME_BYTES]) for i in range(0, n, FRAME_BYTES)]  # one copy per frame
        del self._buf[:n]
        for frame in chunks:
            await self.engine.feed_audio(frame)


class CallRegistry:
    def __init__(self, metrics: Metrics | None = None) -> None:
        self.metrics = metrics
        self._by_sid: dict[str, CallContext] = {}
        self._by_token: dict[str, CallContext] = {}
        self._bg: set[asyncio.Task] = set()

    def spawn(self, coro, name: str = "bg") -> asyncio.Task:
        """Fire-and-forget with a kept reference; exceptions are logged, not lost."""
        t = asyncio.get_running_loop().create_task(coro, name=name)
        self._bg.add(t)
        t.add_done_callback(self._bg_done)
        return t

    def _bg_done(self, t: asyncio.Task) -> None:
        self._bg.discard(t)
        if not t.cancelled() and t.exception() is not None:
            log.error("background task %s failed", t.get_name(), exc_info=t.exception())

    async def shutdown(self) -> None:
        for ctx in self.all():
            await ctx.finish("shutdown")
        tasks = list(self._bg)
        finishing = [t for t in tasks if t.get_name().startswith("finish:")]
        if finishing:
            await asyncio.wait(finishing, timeout=2.0)  # let end_call teardowns write their log
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def add(self, ctx: CallContext) -> None:
        self._by_sid[ctx.call_sid] = ctx
        self._by_token[ctx.token] = ctx

    def get(self, call_sid: str) -> CallContext | None:
        return self._by_sid.get(call_sid)

    def take_token(self, token: str) -> CallContext | None:
        return self._by_token.pop(token, None)  # single use

    def forget(self, ctx: CallContext) -> None:
        if self._by_sid.get(ctx.call_sid) is ctx:
            del self._by_sid[ctx.call_sid]
        self._by_token.pop(ctx.token, None)

    def size(self) -> int:
        return len(self._by_sid)

    def all(self) -> list[CallContext]:
        return list(self._by_sid.values())


def create_app(settings: Settings | None = None, deps: Deps | None = None) -> FastAPI:
    settings = settings or Settings.from_env()  # `uvicorn --factory voice_app.app:create_app` reads the env
    deps = deps or Deps()
    install_log_redaction()
    if settings.transfer_webhook_token and transfer_webhook_in_clear(settings.transfer_webhook_url):
        log.warning("TRANSFER_WEBHOOK_URL is http:// to a non-loopback host: the bearer token is sent in clear; "
                    "use https://")
    metrics = Metrics()
    registry = CallRegistry(metrics)
    dialogues: dict[str, Dialogue] = {}

    def get_dialogue(name: str) -> Dialogue:
        if name not in dialogues:
            dialogues[name] = load_dialogue(name)
        return dialogues[name]

    get_dialogue(settings.dialogue)  # fail fast on a bad default
    get_dialogue(settings.dialogue_outbound)

    async def run_warm(tts) -> None:
        """Background: never blocks readiness, never raises. Calls arriving meanwhile share in-flight synths."""
        try:
            if settings.tts_warm_delay_s > 0:
                await asyncio.sleep(settings.tts_warm_delay_s)  # staggered across workers
            prompts = list(dict.fromkeys(
                static_prompts(get_dialogue(settings.dialogue)) + static_prompts(get_dialogue(settings.dialogue_outbound))
            ))
            ok, failed = await warm(tts, settings.tts_voice, prompts, concurrency=3)
            log.info("TTS warm-up done: %d ok, %d failed", ok, failed)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("TTS warm-up aborted: %s", type(e).__name__)
        metrics.set("voiceapp_tts_warm_done", 1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        http: httpx.AsyncClient | None = None
        decide_http: httpx.AsyncClient | None = None
        tts = deps.tts
        if tts is None:
            if settings.tts_provider != "mock":
                http = httpx.AsyncClient(timeout=settings.tts_timeout_s)
            tts = make_tts(settings, http)
        if isinstance(tts, CachedTts):
            tts.metrics = metrics
        decide = deps.decide
        if decide is None:
            n = max(1, settings.decide_max_inflight)
            decide_http = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=n + 5, max_keepalive_connections=n))
            decide = DecideClient(
                settings.decision_engine_url, settings.decision_profile,
                max_inflight=n, http=decide_http)
        warm_task: asyncio.Task | None = None
        if settings.tts_warm:
            metrics.set("voiceapp_tts_warm_done", 0)
            warm_task = asyncio.get_running_loop().create_task(run_warm(tts), name="tts-warm")
        else:
            metrics.set("voiceapp_tts_warm_done", 1)
        session = deps.vad_session or SileroVad.load_session(MODEL)  # ONE shared ONNX session
        batcher = deps.vad_batcher or VadBatcher(session, metrics=metrics)
        await batcher.start()
        app.state.tts, app.state.decide, app.state.vad_session = tts, decide, session
        app.state.vad_batcher = batcher
        try:
            yield
        finally:
            if warm_task is not None:
                warm_task.cancel()
                await asyncio.gather(warm_task, return_exceptions=True)
            await registry.shutdown()
            await batcher.aclose()
            for h in (http, decide_http):
                if h is not None:
                    await h.aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.registry = registry
    app.state.settings = settings
    app.state.metrics = metrics

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        metrics.set("voiceapp_active_calls", registry.size())
        return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    async def expire(ctx: CallContext) -> None:
        await asyncio.sleep(settings.media_connect_timeout_s)
        log.warning("call %s: media never connected, expiring", ctx.call_sid)
        await ctx.finish("media_timeout")

    def register(call_sid: str, data: dict, owner: set) -> CallContext:
        old = registry.get(call_sid)
        if old is not None:
            registry.spawn(old.finish("replaced"), f"finish:{call_sid}")
            registry.forget(old)
        token = secrets.token_urlsafe(24)
        ctx = CallContext(call_sid, token, registry)
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        name = meta.get("dialogue") or data.get("dialogue")
        dlg = None
        if isinstance(name, str) and name:
            try:
                if not _DIALOGUE_NAME.fullmatch(name):
                    raise DialogueError("bad dialogue name")
                dlg = get_dialogue(name)
            except DialogueError:
                log.warning("call %s: unknown dialogue requested, using default", call_sid)
        if dlg is None:
            outbound = data.get("direction") == "outbound"
            dlg = get_dialogue(settings.dialogue_outbound if outbound else settings.dialogue)
        engine_call_id = data.get("call_id") if isinstance(data.get("call_id"), str) else ""
        ctx.log = CallLog(settings.calls_dir, call_sid, engine_call_id)
        ctx.vad_slot = app.state.vad_batcher.slot()
        detector = TurnDetector(ctx.vad_slot)
        ctx.engine = TurnEngine(
            ctx.media, app.state.tts, app.state.decide, detector, settings.tts_voice,
            on_result=lambda r: ctx.runner.on_result(r), metrics=metrics,
            vad_trailing_ms=settings.vad_trailing_ms,
        )
        ctx.media.on_first_audio = lambda ms: ctx.log.set(first_prompt_ms=ms)
        caller = data.get("from") if isinstance(data.get("from"), str) else ""
        ctx.runner = Runner(
            dlg, Appointments(), ctx.log, send_turn=ctx.turns.put_nowait, end_call=ctx.end_call, caller=caller,
        )
        ctx.settings = settings
        ctx.sip_headers = _sip_headers(data)
        ctx.transfer_max_wait_s = settings.transfer_webhook_max_wait_s
        ctx.transfer_unknown_max_wait_s = settings.transfer_webhook_unknown_max_wait_s
        registry.add(ctx)
        owner.add(ctx)
        ctx.timer = asyncio.get_running_loop().create_task(expire(ctx))
        return ctx

    def listen_action(token: str) -> dict:
        vad: dict = {"enabled": True, "progressMs": settings.engine_vad_progress_ms}
        if settings.vad_trailing_ms is not None:  # else omitted: the engine keeps all of the ending silence
            vad["trailingMs"] = settings.vad_trailing_ms
        return {
            "verb": "listen",
            "url": f"{settings.public_ws_base}/media/{token}",
            "sampleRate": SAMPLE_RATE,
            "mixType": "mono",
            "bidirectionalAudio": {"enabled": True, "streaming": True, "sampleRate": SAMPLE_RATE, "maxBufferMs": 60000},
            "vad": vad,
            "passDtmf": True,
            "actionHook": "voicejev",
        }

    @app.websocket("/app")
    async def app_socket(ws: WebSocket) -> None:
        offered = ws.scope.get("subprotocols") or []
        await ws.accept(subprotocol=SUBPROTOCOL if SUBPROTOCOL in offered else None)
        owned: set[CallContext] = set()

        async def ack(msgid: Any, actions: list) -> None:
            await ws.send_text(json.dumps({"type": "ack", "msgid": msgid, "data": actions}))

        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                text = m.get("text")
                if text is None:
                    log.warning("app socket: binary frame ignored")
                    continue
                if len(text) > MAX_APP_TEXT:
                    log.warning("app socket: oversized message, closing")
                    await ws.close(code=1009)
                    break
                owned = {c for c in owned if not c.finished}
                try:
                    msg = json.loads(text)
                    if not isinstance(msg, dict):
                        raise ValueError
                except ValueError:
                    log.warning("app socket: malformed message ignored")
                    continue
                typ, sid = msg.get("type"), msg.get("call_sid")
                data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
                try:
                    if typ == "session:new" and isinstance(sid, str) and sid:
                        ctx = register(sid, data, owned)
                        await ack(msg.get("msgid"), [listen_action(ctx.token)])
                    elif typ == "verb:hook":
                        if msg.get("hook") == "voicejev":
                            await ack(msg.get("msgid"), [{"verb": "hangup"}])
                        else:
                            log.info("app socket: unknown hook %r acked empty", str(msg.get("hook"))[:40])
                            await ack(msg.get("msgid"), [])
                    elif typ == "call:status":
                        status = data.get("call_status") or data.get("callStatus")
                        ctx = registry.get(sid) if isinstance(sid, str) else None
                        if status == "completed" and ctx is not None and ctx in owned:
                            await ctx.finish("call_completed")
                    else:
                        log.info("app socket: ignoring message type %r", typ if isinstance(typ, str) else None)
                except WebSocketDisconnect:
                    raise
                except Exception:
                    log.exception("app socket: error handling %r", typ if isinstance(typ, str) else None)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            # call-api keeps the app socket open for the whole call, so a close means the call is gone and
            # its calls are abandoned. Caveat: a transient app-socket reconnect would also drop the call.
            for ctx in owned:
                await ctx.finish("app_closed")

    @app.websocket("/media/{token}")
    async def media_socket(ws: WebSocket, token: str) -> None:
        await ws.accept()
        ctx = registry.take_token(token)
        if ctx is None or ctx.finished:
            await ws.close(code=4404)
            return
        ctx.media.ws = ws
        ctx.media.connected_at = time.monotonic()
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if len(msg.get("bytes") or b"") > MAX_MEDIA_BYTES or len(msg.get("text") or "") > MAX_MEDIA_BYTES:
                    log.warning("media socket: oversized frame, closing call=%s", ctx.call_sid)
                    await ws.close(code=1009)
                    break
                try:
                    if msg.get("bytes") is not None:
                        if ctx.started and not ctx.finished:
                            await ctx.feed_media(msg["bytes"])
                    elif msg.get("text") is not None:
                        if ctx.finished:
                            break
                        if not ctx.started:  # first text frame is call metadata
                            ctx.started = True
                            if ctx.timer is not None:
                                ctx.timer.cancel()
                            caps = _json(msg["text"]).get("capabilities")
                            if isinstance(caps, dict) and caps.get("vad") is True:
                                ctx.engine_vad = True
                                ctx.engine.engine_vad = True
                                metrics.inc("voiceapp_engine_vad_calls_total")
                                if ctx.vad_slot is not None:  # the engine segments: no Python VAD row for this call
                                    ctx.vad_slot.release()
                                    ctx.vad_slot = None
                            if isinstance(caps, dict) and caps.get("marks") is True:
                                ctx.engine.use_engine_playout()
                            ctx.pump = asyncio.get_running_loop().create_task(ctx._pump())
                            await ctx.runner.start()
                        else:
                            ev = _json(msg["text"])
                            if ev.get("event") == "mark":  # not a vad event: must not disturb a pending clip
                                if isinstance(ev.get("name"), str) and isinstance(ev.get("state"), str):
                                    ctx.engine.on_mark(ev["name"], ev["state"])
                            elif ctx.engine_vad:
                                if ev.get("event") == "vad":
                                    await ctx.on_vad_event(ev)
                                else:
                                    ctx.expect_utterance = None
                            if ev.get("event") == "dtmf" and isinstance(ev.get("dtmf"), str):
                                await ctx.engine.feed_dtmf(ev["dtmf"])
                except Exception:
                    log.exception("media socket: error handling frame call=%s", ctx.call_sid)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            ctx.media.closed = True
            if ctx.engine is not None:
                ctx.engine.on_media_closed()
            await ctx.finish("media_closed")

    return app


def _sip_headers(data: dict) -> dict:
    sip = data.get("sip") if isinstance(data.get("sip"), dict) else {}
    return sip.get("headers") if isinstance(sip.get("headers"), dict) else {}


def _json(text: str) -> dict:
    try:
        v = json.loads(text)
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}

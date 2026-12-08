"""Launcher: W voice-app worker processes sharing the app port (SO_REUSEPORT), one media port each.

Worker k serves the whole app on PORT (shared, the kernel spreads /app connections) and on
MEDIA_PORT_BASE + k (that worker only). Its `listen` URLs name the media port, so a call's media socket lands on the
worker that owns the /app session. Run: `python -m voice_app.serve` (same env / .env as the single-process mode).
"""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import multiprocessing
import multiprocessing.connection
import os
import signal
import socket
import sys
import time
from urllib.parse import urlsplit

import uvicorn

from .config import Settings

WARM_STAGGER_S = 2.0
JOIN_TIMEOUT_S = 10.0
START_DELAY_S = float(os.environ.get("SERVE_START_DELAY_S") or 0)


def worker_public_ws_base(public_ws_base: str, media_port: int) -> str:
    """Same scheme and host, port replaced: ("ws://10.0.0.5:8100", 8203) -> "ws://10.0.0.5:8203"."""
    u = urlsplit(public_ws_base.rstrip("/"))
    host = u.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    return f"{u.scheme}://{host}:{media_port}"


def _listen(host: str, port: int, reuse_port: bool) -> socket.socket:
    s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if reuse_port:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        s.bind((host, port))
        s.listen(2048)
    except BaseException:
        s.close()
        raise
    return s


def make_media_socket(bind_host: str, media_port: int) -> socket.socket:
    """Per-worker media socket (SO_REUSEADDR only: a second bind on the same port fails)."""
    return _listen(bind_host, media_port, reuse_port=False)


def make_app_socket(bind_host: str, app_port: int) -> socket.socket:
    """App socket shared by all workers (SO_REUSEADDR + SO_REUSEPORT)."""
    return _listen(bind_host, app_port, reuse_port=True)


def make_sockets(bind_host: str, app_port: int, media_port: int) -> tuple[socket.socket, socket.socket]:
    media = make_media_socket(bind_host, media_port)
    try:
        return make_app_socket(bind_host, app_port), media
    except BaseException:
        media.close()
        raise


def _die_with_parent(parent_pid: int) -> None:
    """Linux: SIGTERM this worker when the launcher dies (even by SIGKILL), so no orphan keeps the shared app port."""
    import ctypes
    import ctypes.util

    PR_SET_PDEATHSIG = 1
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    except (OSError, AttributeError) as e:
        print(f"voice-app worker: warning: cannot arm die-with-launcher: {e}", file=sys.stderr, flush=True)
    if os.getppid() != parent_pid:  # the launcher died before prctl took effect
        os._exit(1)


class AppPortLastServer(uvicorn.Server):
    """uvicorn.Server whose SO_REUSEPORT app socket starts listening only after the app finished starting up.

    uvicorn runs the lifespan startup (ONNX session, dialogues) inside startup() before it creates its servers. The
    media socket is passed in and listens from then on, but a listening app socket would let the kernel hash /app
    connections into a worker that is still loading. So the app socket is created after super().startup() returned.
    """

    def __init__(self, config: uvicorn.Config, bind_host: str, app_port: int) -> None:
        super().__init__(config)
        self._bind_host, self._app_port = bind_host, app_port

    async def startup(self, sockets=None) -> None:
        # Relies on uvicorn internals (pinned <0.56 in pyproject): Server.startup(sockets=), .lifespan.state,
        # .server_state, .servers, .should_exit, config.http_protocol_class kwargs.
        await super().startup(sockets=sockets)  # lifespan startup (sys.exit on failure), then the media socket serves
        if self.should_exit:  # a signal arrived during startup: do not open the shared port for a dying worker
            return
        config = self.config
        proto = functools.partial(
            config.http_protocol_class, config=config, server_state=self.server_state,
            app_state=self.lifespan.state)
        app_sock = make_app_socket(self._bind_host, self._app_port)
        self.servers.append(await asyncio.get_running_loop().create_server(
            proto, sock=app_sock, backlog=config.backlog))


def _worker(k: int, settings: Settings, parent_pid: int) -> None:
    _die_with_parent(parent_pid)
    from .app import create_app

    media_port = settings.media_port_base + k
    try:
        media_sock = make_media_socket(settings.bind_host, media_port)
    except OSError as e:
        print(f"voice-app worker {k}: media port {media_port} in use or unusable: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
    settings = dataclasses.replace(
        settings,
        public_ws_base=worker_public_ws_base(settings.public_ws_base, media_port),
        tts_warm_delay_s=k * WARM_STAGGER_S,
    )
    # create_app installs the media-token redaction filter on the uvicorn loggers; uvicorn's default log config only
    # sets handlers/levels there, it does not remove filters.
    # ws_max_size: a 30 s engine-VAD utterance is 960 KB
    config = uvicorn.Config(
        create_app(settings), lifespan="on", ws_max_size=1 << 20,
        log_level=os.environ.get("LOG_LEVEL", "info").lower())
    server = AppPortLastServer(config, settings.bind_host, settings.port)
    try:
        server.run(sockets=[media_sock])
    except OSError as e:  # the shared app port could not be bound
        print(f"voice-app worker {k}: app port {settings.port} unusable: {e}", file=sys.stderr, flush=True)
        sys.exit(1)


def main() -> int:
    settings = Settings.from_env()
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(k, settings, os.getpid()), name=f"voice-app-{k}")
             for k in range(settings.workers)]
    stopping = False

    def on_signal(signum, frame):
        nonlocal stopping
        stopping = True
        for p in procs:
            if p.is_alive() and p.pid:
                try:
                    os.kill(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    for p in procs:
        if stopping:
            break
        p.start()
        if START_DELAY_S:  # test hook (SERVE_START_DELAY_S): widen the window in which a signal can arrive
            time.sleep(START_DELAY_S)
    if stopping:  # a signal arrived while starting: make sure every started worker is told
        for p in procs:
            if p.pid and p.is_alive():
                try:
                    os.kill(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
    print(f"voice-app launcher: {len(procs)} workers, app port {settings.port}, "
          f"media ports {settings.media_port_base}..{settings.media_port_base + len(procs) - 1}", flush=True)

    while not stopping and all(p.is_alive() for p in procs):
        multiprocessing.connection.wait([p.sentinel for p in procs], timeout=1.0)

    if not stopping:  # a worker died: never serve with a hole
        print("voice-app launcher: a worker exited, stopping the rest", file=sys.stderr, flush=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
    deadline = time.monotonic() + JOIN_TIMEOUT_S  # one cap for all workers, not per worker
    for p in procs:
        if p.pid:
            p.join(max(0.0, deadline - time.monotonic()))
    for p in procs:
        if p.is_alive():
            print(f"voice-app launcher: killing {p.name} (pid {p.pid}) after {JOIN_TIMEOUT_S:.0f} s",
                  file=sys.stderr, flush=True)
            p.kill()
            p.join()
    return 0 if stopping else 1


if __name__ == "__main__":
    sys.exit(main())

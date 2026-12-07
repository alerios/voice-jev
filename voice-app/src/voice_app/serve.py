"""Launcher: W voice-app worker processes sharing the app port (SO_REUSEPORT), one media port each.

Worker k serves the whole app on PORT (shared, the kernel spreads /app connections) and on
MEDIA_PORT_BASE + k (that worker only). Its `listen` URLs name the media port, so a call's media socket lands on the
worker that owns the /app session. Run: `python -m voice_app.serve` (same env / .env as the single-process mode).
"""
from __future__ import annotations

import dataclasses
import multiprocessing
import multiprocessing.connection
import os
import signal
import socket
import sys
from urllib.parse import urlsplit

from .config import Settings

WARM_STAGGER_S = 2.0
JOIN_TIMEOUT_S = 10.0


def worker_public_ws_base(public_ws_base: str, media_port: int) -> str:
    """Same scheme and host, port replaced: ("ws://10.0.0.5:8100", 8203) -> "ws://10.0.0.5:8203"."""
    u = urlsplit(public_ws_base.rstrip("/"))
    host = u.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    return f"{u.scheme}://{host}:{media_port}"


def make_sockets(bind_host: str, app_port: int, media_port: int) -> tuple[socket.socket, socket.socket]:
    """App socket (SO_REUSEADDR + SO_REUSEPORT, shared by all workers) and media socket (SO_REUSEADDR only)."""
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    app = socket.socket(family, socket.SOCK_STREAM)
    media = socket.socket(family, socket.SOCK_STREAM)
    try:
        for s, reuse_port, port in ((app, True, app_port), (media, False, media_port)):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if reuse_port:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            s.bind((bind_host, port))
            s.listen(2048)
            s.set_inheritable(True)
    except BaseException:
        app.close()
        media.close()
        raise
    return app, media


def _worker(k: int, settings: Settings) -> None:
    import uvicorn

    from .app import create_app

    media_port = settings.media_port_base + k
    settings = dataclasses.replace(
        settings,
        public_ws_base=worker_public_ws_base(settings.public_ws_base, media_port),
        tts_warm_delay_s=k * WARM_STAGGER_S,
    )
    app_sock, media_sock = make_sockets(settings.bind_host, settings.port, media_port)
    # create_app installs the media-token redaction filter on the uvicorn loggers; uvicorn's default log config only
    # sets handlers/levels there, it does not remove filters.
    config = uvicorn.Config(
        create_app(settings), lifespan="on", ws_max_size=65536,
        log_level=os.environ.get("LOG_LEVEL", "info").lower())
    uvicorn.Server(config).run(sockets=[app_sock, media_sock])


def main() -> int:
    settings = Settings.from_env()
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(k, settings), name=f"voice-app-{k}")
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
        p.start()
    print(f"voice-app launcher: {len(procs)} workers, app port {settings.port}, "
          f"media ports {settings.media_port_base}..{settings.media_port_base + len(procs) - 1}", flush=True)

    while not stopping and all(p.is_alive() for p in procs):
        multiprocessing.connection.wait([p.sentinel for p in procs], timeout=1.0)

    if not stopping:  # a worker died: never serve with a hole
        print("voice-app launcher: a worker exited, stopping the rest", file=sys.stderr, flush=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
    for p in procs:
        p.join(JOIN_TIMEOUT_S)
        if p.is_alive():
            p.kill()
            p.join()
    return 0 if stopping else 1


if __name__ == "__main__":
    sys.exit(main())

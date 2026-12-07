"""Launcher tests: the pure helpers, then real `python -m voice_app.serve` processes."""
import asyncio
import contextlib
import errno
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import websockets

from voice_app.config import Settings
from voice_app.serve import make_sockets, worker_public_ws_base

VOICE_APP = Path(__file__).resolve().parents[1]


def test_worker_public_ws_base_replaces_port():
    assert worker_public_ws_base("ws://10.0.0.5:8100", 8203) == "ws://10.0.0.5:8203"
    assert worker_public_ws_base("wss://app.example", 8201) == "wss://app.example:8201"
    assert worker_public_ws_base("ws://10.0.0.5:8100/", 8200) == "ws://10.0.0.5:8200"


def test_settings_from_env_new_fields(monkeypatch):
    for k, v in (("WORKERS", "3"), ("MEDIA_PORT_BASE", "9300"), ("BIND_HOST", "0.0.0.0"), ("TTS_WARM_DELAY_S", "1.5")):
        monkeypatch.setenv(k, v)
    s = Settings.from_env(load_dotenv_file=False)
    assert (s.workers, s.media_port_base, s.bind_host, s.tts_warm_delay_s) == (3, 9300, "0.0.0.0", 1.5)
    for k in ("WORKERS", "MEDIA_PORT_BASE", "BIND_HOST", "TTS_WARM_DELAY_S"):
        monkeypatch.delenv(k)
    d = Settings.from_env(load_dotenv_file=False)
    assert (d.workers, d.media_port_base, d.bind_host, d.tts_warm_delay_s) == (os.cpu_count() or 1, 8200, "127.0.0.1", 0.0)


def free_ports(n: int) -> list[int]:
    """n distinct free TCP ports (consecutive, since the launcher uses base + k)."""
    for _ in range(200):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        base = s.getsockname()[1]
        s.close()
        held = []
        try:
            for i in range(n):
                t = socket.socket()
                t.bind(("127.0.0.1", base + i))
                held.append(t)
        except OSError:
            continue
        finally:
            for t in held:
                t.close()
        if len(held) == n:
            return [base + i for i in range(n)]
    raise RuntimeError("no free port range")


def test_make_sockets_share_app_port():
    app_port, m1, m2 = free_ports(3)
    a1, b1 = make_sockets("127.0.0.1", app_port, m1)
    socks = [a1, b1]
    try:
        a2, b2 = make_sockets("127.0.0.1", app_port, m2)  # same app port, other media port: fine
        socks += [a2, b2]
        with pytest.raises(OSError) as ei:
            make_sockets("127.0.0.1", app_port, m1)  # media port is not shared
        assert ei.value.errno == errno.EADDRINUSE
    finally:
        for s in socks:
            s.close()


def healthz_ok(port: int) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy
    try:
        with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=1) as r:
            return r.status == 200
    except OSError:
        return False


def group_gone(pgid: int, timeout: float = 2.0) -> bool:
    """True once the process group is empty (the multiprocessing resource tracker may outlive the launcher briefly)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def is_gone(pid: int, zombie_ok: bool = False) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return True
    return zombie_ok and state == "Z"


@contextlib.contextmanager
def launcher(workers: int, tmp_path, wait_ready: bool = True, extra_env: dict | None = None):
    ports = free_ports(workers + 1)
    app_port, base = ports[0], ports[1]
    env = {**os.environ, "WORKERS": str(workers), "PORT": str(app_port), "MEDIA_PORT_BASE": str(base),
           "TTS_PROVIDER": "mock", "CALLS_DIR": str(tmp_path), "DIALOGUE": "confirm_only",
           "PUBLIC_WS_BASE": f"ws://127.0.0.1:{app_port}", "BIND_HOST": "127.0.0.1", "TTS_WARM": "0",
           **(extra_env or {})}
    p = subprocess.Popen([sys.executable, "-m", "voice_app.serve"], cwd=VOICE_APP, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if wait_ready:
            deadline = time.monotonic() + 40
            for port in [base + k for k in range(workers)]:  # /healthz answers only once that worker serves
                while not healthz_ok(port):
                    assert p.poll() is None, "launcher exited during start-up"
                    assert time.monotonic() < deadline, f"worker on {port} never became healthy"
                    time.sleep(0.2)
        yield p, app_port, base
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)  # never leak workers
        p.wait()
        if p.stdout:
            p.stdout.close()


def worker_pids(launcher_pid: int) -> list[int]:
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            cmd = Path(f"/proc/{d}/cmdline").read_bytes().decode(errors="replace")
        except (OSError, IndexError):
            continue
        if ppid == launcher_pid and "spawn_main" in cmd:
            out.append(int(d))
    return out


async def one_call(app_port: int, i: int) -> tuple[int, int]:
    """session:new on /app, then open and close the media socket on the URL's port. Returns (url port, close code)."""
    async with websockets.connect(f"ws://127.0.0.1:{app_port}/app", subprotocols=["ws.jambonz.org"]) as ws:
        await ws.send(json.dumps({"type": "session:new", "msgid": f"m{i}", "call_sid": f"sid-{i}", "data": {}}))
        ack = json.loads(await asyncio.wait_for(ws.recv(), 10))
        url = ack["data"][0]["url"]
        port = urlsplit(url).port
        async with websockets.connect(url) as media:
            await asyncio.sleep(0.2)
            closed = media.close_code  # None while open; 4404 would have closed it already
            await media.close()
        return port, closed


def test_launcher_serves_listen_urls_on_each_worker_port(tmp_path):
    with launcher(2, tmp_path) as (p, app_port, base):
        seen: dict[int, int] = {}

        async def run():
            # SO_REUSEPORT spreads by connection hash, so keep opening batches of 20 until both workers answered.
            for batch in range(5):
                res = await asyncio.gather(*(one_call(app_port, batch * 20 + i) for i in range(20)))
                for port, closed in res:
                    assert closed is None, f"media socket closed early ({closed}) on {port}"
                    seen[port] = seen.get(port, 0) + 1
                if len(seen) == 2:
                    return

        asyncio.run(run())
        assert set(seen) == {base, base + 1}, seen


def test_launcher_exits_when_a_worker_dies(tmp_path):
    with launcher(2, tmp_path) as (p, app_port, base):
        pids = worker_pids(p.pid)
        assert len(pids) == 2
        os.kill(pids[0], signal.SIGKILL)
        assert p.wait(timeout=5) != 0
        time.sleep(0.2)
        for pid in pids:
            assert not Path(f"/proc/{pid}").exists()


def test_launcher_forwards_sigterm(tmp_path):
    with launcher(2, tmp_path) as (p, app_port, base):
        pids = worker_pids(p.pid)
        assert len(pids) == 2
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=12) == 0
        for pid in pids:
            assert not Path(f"/proc/{pid}").exists()


def test_workers_exit_when_launcher_is_sigkilled(tmp_path):
    with launcher(2, tmp_path) as (p, app_port, base):
        pids = worker_pids(p.pid)
        assert len(pids) == 2
        os.kill(p.pid, signal.SIGKILL)  # no chance to clean up: PR_SET_PDEATHSIG must stop the workers
        p.wait()
        deadline = time.monotonic() + 5
        while not all(is_gone(pid, zombie_ok=True) for pid in pids):  # reparented to a possibly non-reaping PID 1
            assert time.monotonic() < deadline, "orphaned workers still running"
            time.sleep(0.1)
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", app_port), timeout=1).close()


def test_sigterm_during_startup_stops_every_started_worker(tmp_path):
    # 3 s between worker starts: SIGTERM lands while the launcher is still in its start loop with workers unstarted
    with launcher(4, tmp_path, wait_ready=False, extra_env={"SERVE_START_DELAY_S": "3"}) as (p, app_port, base):
        deadline = time.monotonic() + 20
        while not worker_pids(p.pid):  # handlers installed, first worker started
            assert time.monotonic() < deadline
            time.sleep(0.01)
        p.send_signal(signal.SIGTERM)
        t0 = time.monotonic()
        assert p.wait(timeout=12) == 0
        assert time.monotonic() - t0 < 8, "the start loop kept going after the signal"
        assert group_gone(p.pid)


def test_app_port_listens_only_after_worker_is_serving(tmp_path):
    with launcher(1, tmp_path, wait_ready=False) as (p, app_port, base):
        deadline = time.monotonic() + 40
        while True:
            try:
                socket.create_connection(("127.0.0.1", app_port), timeout=0.2).close()
                break
            except OSError:
                assert p.poll() is None and time.monotonic() < deadline
                time.sleep(0.005)
        assert healthz_ok(base)  # the moment the shared port accepts, the worker must already be answering


def test_media_port_conflict_fails_clearly(tmp_path):
    with launcher(1, tmp_path, wait_ready=False) as (p, app_port, base):
        pass  # ports were free; the launcher's group is SIGKILLed on exit
    assert group_gone(p.pid, timeout=5)
    squat = socket.socket()
    squat.bind(("127.0.0.1", base))
    try:
        env = {**os.environ, "WORKERS": "1", "PORT": str(app_port), "MEDIA_PORT_BASE": str(base),
               "TTS_PROVIDER": "mock", "CALLS_DIR": str(tmp_path), "DIALOGUE": "confirm_only"}
        r = subprocess.run([sys.executable, "-m", "voice_app.serve"], cwd=VOICE_APP, env=env, timeout=30,
                           capture_output=True, text=True, start_new_session=True)
        assert r.returncode != 0
        assert f"media port {base} in use" in r.stderr
    finally:
        squat.close()

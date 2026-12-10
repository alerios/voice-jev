"""The documented uvicorn command must accept an engine-VAD utterance clip larger than 64 KiB (a clip over ~4.1 s
of 8 kHz L16). Starts a real uvicorn with the `--ws-max-size` value from the README and sends such a clip."""
import asyncio
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
import websockets

from voice_app.audio import SAMPLE_RATE

VOICE_APP = Path(__file__).resolve().parents[1]
REPO = VOICE_APP.parent


def documented_ws_max_size() -> int:
    """The one `--ws-max-size` value used by every uvicorn command in voice-app/README.md and AGENTS.md."""
    vals = set()
    for doc in (VOICE_APP / "README.md", REPO / "AGENTS.md"):
        vals |= {int(v) for v in re.findall(r"--ws-max-size (\d+)", doc.read_text())}
    assert len(vals) == 1, f"the docs disagree on --ws-max-size: {sorted(vals)}"
    return vals.pop()


def test_docs_ws_max_size_fits_an_engine_vad_clip():
    assert documented_ws_max_size() >= 1 << 20  # app.MAX_MEDIA_BYTES: a 30 s utterance is 960 KB


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _metrics(port: int) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/metrics", timeout=1) as r:
            return r.read().decode()
    except OSError:
        return ""


@contextlib.contextmanager
def uvicorn_server(tmp_path, ws_max_size: int):
    port = _free_port()
    env = {**os.environ, "TTS_PROVIDER": "mock", "CALLS_DIR": str(tmp_path), "DIALOGUE": "confirm_only",
           "PUBLIC_WS_BASE": f"ws://127.0.0.1:{port}", "TTS_WARM": "0"}
    p = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "--factory", "voice_app.app:create_app", "--host", "127.0.0.1",
         "--port", str(port), "--ws-max-size", str(ws_max_size)],
        cwd=VOICE_APP, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 30
        while not _metrics(port):
            if p.poll() is not None or time.monotonic() > deadline:
                pytest.skip("uvicorn could not start or bind an ephemeral port")
            time.sleep(0.1)
        yield port
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)  # never leak the server
        p.wait()


def test_documented_uvicorn_accepts_engine_vad_clip_over_64k(tmp_path):
    n = 100_000  # > 64 KiB: about 6.3 s of 8 kHz L16
    with uvicorn_server(tmp_path, documented_ws_max_size()) as port:

        async def run():
            async with websockets.connect(f"ws://127.0.0.1:{port}/app", subprotocols=["ws.jambonz.org"]) as ws:
                await ws.send(json.dumps({"type": "session:new", "msgid": "m1", "call_sid": "big", "data": {}}))
                url = json.loads(await asyncio.wait_for(ws.recv(), 10))["data"][0]["url"]
                async with websockets.connect(url, max_size=None) as media:
                    await media.send(json.dumps({"callSid": "big", "sampleRate": SAMPLE_RATE,
                                                 "capabilities": {"vad": True, "marks": True}}))
                    await media.send(json.dumps({"event": "vad", "type": "speechEnd", "reason": "silence",
                                                 "ms": 6250, "durationMs": 6250, "bytes": n}))
                    await media.send(b"\x00\x00" * (n // 2))
                    deadline = time.monotonic() + 5
                    while "voiceapp_utterances_total 1" not in await asyncio.to_thread(_metrics, port):
                        assert time.monotonic() < deadline, "the clip never reached the app"
                        await asyncio.sleep(0.05)
                    await asyncio.sleep(0.2)
                    assert media.close_code is None, f"media socket closed ({media.close_code})"
                    await media.send(json.dumps({"event": "dtmf", "dtmf": "9"}))  # still usable

        asyncio.run(run())

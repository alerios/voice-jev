#!/usr/bin/env python3
"""Fill user-data.sh.tpl for up.sh and print it. All inputs come from the environment (set by up.sh).

The server files travel as ONE gzipped tar (base64) because EC2 user-data is limited to 16 KB.
Every CLEF_* value is validated here, so nothing unchecked reaches the boot script.
"""
from __future__ import annotations

import base64
import io
import os
import re
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_USER_DATA = 16 * 1024


def _int(env: dict, name: str, default: str, lo: int, hi: int) -> int:
    raw = env.get(name) or default
    if not re.fullmatch(r"\d+", raw) or not lo <= int(raw) <= hi:
        raise SystemExit(f"{name} must be an integer in {lo}..{hi}, got {raw!r}")
    return int(raw)


def _hex(env: dict, name: str) -> str:
    raw = env.get(name) or ""
    if not re.fullmatch(r"[0-9a-f]{40}", raw):
        raise SystemExit(f"{name} must be a 40-character git revision, got {raw!r}")
    return raw


def _fill(t: str, subs: dict) -> str:
    for k, v in subs.items():
        t = t.replace(k, v)
    if re.search(r"__[A-Z_]+__", t.replace("__pycache__", "")):
        raise SystemExit("unfilled placeholder left in user-data")
    if len(t.encode()) > MAX_USER_DATA:
        raise SystemExit(f"user-data is {len(t.encode())} bytes, over the 16 KB EC2 limit")
    return t


def bundle(model: str) -> str:
    files = {"decibel": {"server.py": "decibel_server.py"},
             "clef-omni": {"server.py": "clef_server.py", "clef_batcher.py": "clef_batcher.py"}}[model]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, src in files.items():
            data = (HERE / src).read_bytes()
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def render(env: dict) -> str:
    model = env["MODEL"]
    replicas = _int(env, "CLEF_REPLICAS", "1", 1, 8)
    mode = env.get("CLEF_MODE") or "lock"
    if mode not in ("lock", "batch"):
        raise SystemExit(f"CLEF_MODE must be lock or batch, got {mode!r}")
    gpus = (env.get("CLEF_GPUS") or "").strip()
    if gpus and gpus != "auto" and not (re.fullmatch(r"\d+", gpus) and 1 <= int(gpus) <= 8):
        raise SystemExit(f"CLEF_GPUS must be auto or an integer in 1..8, got {gpus!r}")
    if gpus and replicas != 1:
        raise SystemExit("CLEF_GPUS (one server per GPU) and CLEF_REPLICAS (several servers on one GPU) are exclusive")
    bind = env.get("CLEF_BIND") or "127.0.0.1"
    if not re.fullmatch(r"[0-9.]+", bind):
        raise SystemExit(f"CLEF_BIND must be an IPv4 address, got {bind!r}")
    lines = [f"CLEF_BIND={bind}", f"CLEF_REPLICAS_FORCE={'1' if env.get('CLEF_REPLICAS_FORCE') == '1' else '0'}"]
    if model == "clef-omni":
        lines += [f"CLEF_MODE={mode}",
                  f"CLEF_BATCH_MAX={_int(env, 'CLEF_BATCH_MAX', '8', 1, 256)}",
                  f"CLEF_BATCH_WAIT_MS={_int(env, 'CLEF_BATCH_WAIT_MS', '15', 0, 1000)}",
                  f"CLEF_BATCH_TOKEN_BUDGET={_int(env, 'CLEF_BATCH_TOKEN_BUDGET', '0', 0, 10**7)}",
                  f"CLEF_QUEUE_MAX={_int(env, 'CLEF_QUEUE_MAX', '256', 1, 10**5)}"]
        if gpus:
            lines.append(f"CLEF_GPUS={gpus}")
    elif replicas != 1 or mode != "lock" or gpus:
        raise SystemExit("CLEF_REPLICAS / CLEF_MODE / CLEF_GPUS only apply to MODEL=clef-omni")
    for name, pat in (("REPO", r"[\w.-]+/[\w.-]+"), ("REV", r"[0-9a-f]{40}"), ("PY", r"3\.\d+")):
        if not re.fullmatch(pat, env.get(name) or ""):
            raise SystemExit(f"{name} must match {pat}, got {env.get(name)!r}")
    if model == "qwen-audio-jev":
        # The model's own Space app on 127.0.0.1:7860 (no server bundle, no replicas); pinned space and bench revisions.
        if bind != "127.0.0.1":
            raise SystemExit("MODEL=qwen-audio-jev serves on 127.0.0.1 only (RIG_SG_ID does not apply)")
        t = (HERE / "user-data-qwen.sh.tpl").read_text()
        subs = {"__TTL_MIN__": str(_int(env, "TTL_MIN", "120", 1, 10**5)), "__MODEL_REPO__": env["REPO"],
                "__REVISION__": _hex(env, "REV"), "__SPACE_REVISION__": _hex(env, "SPACE_REV"),
                "__BENCH_BASE__": _hex(env, "BENCH_BASE"), "__PYTHON__": env["PY"]}
        return _fill(t, subs)
    t = (HERE / "user-data.sh.tpl").read_text()
    subs = {"__TTL_MIN__": str(_int(env, "TTL_MIN", "120", 1, 10**5)), "__MODEL_NAME__": model,
            "__MODEL_REPO__": env["REPO"], "__REVISION__": env["REV"], "__PYTHON__": env["PY"],
            "__PIP_INSTALL__": env.get("PIP", ""), "__SERVER_B64__": bundle(model), "__SERVER_ENV__": "\n".join(lines),
            "__REPLICAS__": str(replicas), "__MPS__": "1" if env.get("CLEF_MPS") == "1" else "0"}
    return _fill(t, subs)


if __name__ == "__main__":
    sys.stdout.write(render(dict(os.environ)))

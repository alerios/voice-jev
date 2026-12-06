"""Per-call JSON log: calls/<call_sid>.json."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path


class CallLog:
    def __init__(self, path_dir: str = "calls/", call_sid: str = "unknown", engine_call_id: str = ""):
        self.call_sid = call_sid
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", call_sid).replace("..", "_") or "unknown"
        self._path = Path(path_dir) / f"{safe}.json"
        self.data: dict = {"call_sid": call_sid, "engineCallId": engine_call_id, "startedAt": time.time(), "turns": [], "reason": None}
        self._closed = False

    def turn(self, **fields) -> None:
        if self._closed:
            return
        self.data["turns"].append({"at": time.time(), **fields})
        self._write()

    def set(self, **fields) -> None:
        if self._closed:
            return
        self.data.update(fields)
        self._write()

    def close(self, reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        self.data["reason"] = reason
        self.data["endedAt"] = time.time()
        self._write()

    def _write(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self.data, indent=2, default=str))

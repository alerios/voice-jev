"""One playout clock per process: a single task ticks every `step_ms` and tops up every playing Pacer."""
from __future__ import annotations

import asyncio
import logging
import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .turns import Pacer

log = logging.getLogger(__name__)

_DEFAULTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, PlayoutClock] = weakref.WeakKeyDictionary()


class PlayoutClock:
    """Ticks on an absolute grid (`loop.time()` based, no drift). Each tick calls `Pacer._tick(now)` for every
    registered pacer; a pacer does its (possibly slow) sends in its own task, so a stalled socket only skips
    that pacer's ticks. The clock task exits when no pacer is registered and restarts on the next register."""

    def __init__(self, step_ms: int = 20):
        self._step = step_ms / 1000
        self._pacers: set[Pacer] = set()
        self._task: asyncio.Task[None] | None = None

    @classmethod
    def default(cls) -> PlayoutClock:
        loop = asyncio.get_running_loop()
        clock = _DEFAULTS.get(loop)
        if clock is None:
            clock = _DEFAULTS[loop] = cls()
        return clock

    def register(self, p: Pacer) -> None:
        loop = asyncio.get_running_loop()
        self._pacers.add(p)
        if self._task is None or self._task.done():
            self._task = loop.create_task(self._run(), name="playout-clock")
        self._tick_one(p, loop.time())  # first frames go out now, not at the next grid point

    def unregister(self, p: Pacer) -> None:
        self._pacers.discard(p)

    def _tick_one(self, p: Pacer, now: float) -> None:
        try:
            p._tick(now)
        except Exception as e:  # one broken pacer must not stop everyone else's audio
            log.warning("playout tick failed (%s); dropping that pacer", type(e).__name__)
            self._pacers.discard(p)
            p.stop()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        nxt = loop.time()
        while self._pacers:
            now = loop.time()
            for p in list(self._pacers):
                self._tick_one(p, now)
            nxt += self._step
            now = loop.time()
            if nxt < now - self._step:
                nxt = now  # stalled for more than a tick: resync instead of bursting
            await asyncio.sleep(max(nxt - now, 0.0))

    async def aclose(self) -> None:
        task, self._task = self._task, None
        for p in list(self._pacers):
            p.stop()  # releases anyone waiting in drained()
        self._pacers.clear()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

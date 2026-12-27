"""Processes started ahead of the call that will use them.

Starting the Claude CLI costs most of a second before it reads its prompt. A worker is a
CLI process that has already started and is blocked on stdin, so a call that finds one
pays only for the model.

Each worker serves exactly one call. Keeping one process alive across calls would also
keep its conversation, so one NPC's thoughts would reach the next NPC's prompt.

An idle worker has sent nothing to a provider and spends no quota. It does hold memory,
so the pool is small and drops workers nobody has used for a while.
"""

import atexit
import subprocess
import threading
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from mind.logging_config import get_logger

logger = get_logger()

Spawn = Callable[[], subprocess.Popen]


@dataclass(eq=False)
class _Idle:
    key: Hashable
    process: subprocess.Popen
    expiry: threading.Timer


def _discard(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    # Reaps the process and closes its pipes.
    process.communicate()


class WarmWorkerPool:
    """At most ``size`` idle processes, each dropped after ``idle_seconds``.

    ``key`` identifies interchangeable workers: same command line, same account.
    Each ``take()`` schedules one background replacement so consecutive decisions stay warm;
    idle replacements spend no quota and expire after ``idle_seconds``. ``size`` 0
    (``MIND_CLAUDE_WARM_WORKERS=0``) turns both warming and replacement off. Thread-safe;
    processes are started outside the lock.
    """

    def __init__(self, size: int, idle_seconds: float):
        self.size = size
        self.idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._idle: list[_Idle] = []  # oldest first
        self._starting: list[Hashable] = []
        self._closed = False
        atexit.register(self.close)

    def idle_count(self, key: Hashable | None = None) -> int:
        with self._lock:
            return sum(key is None or worker.key == key for worker in self._idle)

    def prewarm(self, key: Hashable, spawn: Spawn) -> bool:
        """Start one more worker for ``key`` if there is room; True if any is on hand.

        Blocks while the process starts. A full pool gives up its oldest worker only to a
        key that has none, so a changed account or model is not locked out.
        """
        evicted: _Idle | None = None
        with self._lock:
            if self._closed or self.size < 1:
                return False
            on_hand = key in self._starting or any(w.key == key for w in self._idle)
            if len(self._idle) + len(self._starting) >= self.size:
                if on_hand or not self._idle:
                    return on_hand
                evicted = self._idle.pop(0)
            self._starting.append(key)
        if evicted is not None:
            evicted.expiry.cancel()
            _discard(evicted.process)

        process: subprocess.Popen | None = None
        try:
            process = spawn()
        finally:
            with self._lock:
                self._starting.remove(key)
                keep = process is not None and not self._closed
                if keep:
                    self._park(key, process)
        if not keep and process is not None:
            _discard(process)
        return keep

    def take(self, key: Hashable, spawn: Spawn) -> subprocess.Popen | None:
        """A live worker for ``key``, or None. Its replacement starts in the background."""
        taken: subprocess.Popen | None = None
        dead: list[subprocess.Popen] = []
        with self._lock:
            for worker in [w for w in self._idle if w.key == key]:
                self._idle.remove(worker)
                worker.expiry.cancel()
                if worker.process.poll() is None:
                    taken = worker.process
                    break
                dead.append(worker.process)
        for process in dead:
            _discard(process)
        if taken is not None:
            threading.Thread(target=self._replace, args=(key, spawn), daemon=True).start()
        return taken

    def close(self) -> None:
        """Kill every idle worker and start no more."""
        with self._lock:
            self._closed = True
            idle, self._idle = self._idle, []
        for worker in idle:
            worker.expiry.cancel()
            _discard(worker.process)

    def _replace(self, key: Hashable, spawn: Spawn) -> None:
        try:
            self.prewarm(key, spawn)
        except Exception as error:  # noqa: BLE001 - the next call simply starts cold
            logger.warning(f"Could not start a replacement warm worker: {error}")

    def _park(self, key: Hashable, process: subprocess.Popen) -> None:
        """Caller holds the lock."""
        expiry = threading.Timer(self.idle_seconds, lambda: self._expire(worker))
        expiry.daemon = True
        worker = _Idle(key, process, expiry)
        self._idle.append(worker)
        expiry.start()

    def _expire(self, worker: _Idle) -> None:
        with self._lock:
            if worker not in self._idle:
                return
            self._idle.remove(worker)
        _discard(worker.process)

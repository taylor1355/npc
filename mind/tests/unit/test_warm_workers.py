"""WarmWorkerPool bookkeeping, over real but trivial child processes."""

import subprocess
import sys
import threading
import time

import pytest

from mind.apis.warm_workers import WarmWorkerPool


class Spawner:
    """Starts processes that wait on stdin forever, and remembers them."""

    def __init__(self):
        self.started: list[subprocess.Popen] = []

    def __call__(self) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.started.append(process)
        return process


@pytest.fixture
def spawn():
    spawner = Spawner()
    yield spawner
    for process in spawner.started:
        if process.poll() is None:
            process.kill()
            process.communicate()


@pytest.fixture
def make_pool():
    pools: list[WarmWorkerPool] = []

    def make(size=2, idle_seconds=60.0) -> WarmWorkerPool:
        pools.append(WarmWorkerPool(size, idle_seconds))
        return pools[-1]

    yield make
    for pool in pools:
        pool.close()


def eventually(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        time.sleep(0.01)


def test_an_empty_pool_gives_nothing_and_starts_nothing(make_pool, spawn):
    assert make_pool().take("a", spawn) is None
    assert spawn.started == []


def test_the_pool_never_exceeds_its_size(make_pool, spawn):
    pool = make_pool(size=2)
    assert [pool.prewarm("a", spawn) for _ in range(4)] == [True] * 4
    assert pool.idle_count() == len(spawn.started) == 2


def test_simultaneous_prewarms_respect_the_size(make_pool, spawn):
    """Workers still starting count too, or a village deciding at once would overshoot."""
    pool = make_pool(size=2)
    release = threading.Event()

    def slow_spawn():
        release.wait(10)
        return spawn()

    threads = [threading.Thread(target=pool.prewarm, args=("a", slow_spawn)) for _ in range(6)]
    for thread in threads:
        thread.start()
    release.set()
    for thread in threads:
        thread.join()
    assert len(spawn.started) == 2


def test_taking_a_worker_replaces_it(make_pool, spawn):
    pool = make_pool(size=1)
    pool.prewarm("a", spawn)

    taken = pool.take("a", spawn)

    assert taken is spawn.started[0]
    eventually(lambda: pool.idle_count("a") == 1)
    assert spawn.started[1] is not taken
    taken.kill()
    taken.communicate()


def test_a_dead_worker_is_skipped(make_pool, spawn):
    pool = make_pool(size=1)
    pool.prewarm("a", spawn)
    spawn.started[0].kill()
    spawn.started[0].wait()

    assert pool.take("a", spawn) is None
    assert pool.idle_count() == 0


def test_a_new_key_evicts_the_oldest_worker_when_full(make_pool, spawn):
    pool = make_pool(size=2)
    pool.prewarm("a", spawn)
    pool.prewarm("a", spawn)

    assert pool.prewarm("b", spawn) is True

    assert (pool.idle_count("a"), pool.idle_count("b")) == (1, 1)
    assert spawn.started[0].poll() is not None


def test_an_unused_worker_expires(make_pool, spawn):
    pool = make_pool(idle_seconds=0.2)
    pool.prewarm("a", spawn)
    eventually(lambda: pool.idle_count() == 0)
    eventually(lambda: spawn.started[0].poll() is not None)


def test_a_failed_start_frees_its_place(make_pool, spawn):
    pool = make_pool(size=1)

    def broken():
        raise OSError("no such program")

    with pytest.raises(OSError):
        pool.prewarm("a", broken)
    assert pool.prewarm("a", spawn) is True


def test_closing_kills_idle_workers_and_stops_new_ones(make_pool, spawn):
    pool = make_pool()
    pool.prewarm("a", spawn)

    pool.close()

    assert spawn.started[0].poll() is not None
    assert pool.prewarm("a", spawn) is False
    assert len(spawn.started) == 1


def test_a_worker_still_starting_when_the_pool_closes_is_killed(make_pool, spawn):
    pool = make_pool()

    def close_meanwhile():
        process = spawn()
        pool.close()
        return process

    assert pool.prewarm("a", close_meanwhile) is False
    assert spawn.started[0].poll() is not None

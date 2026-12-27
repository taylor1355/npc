"""Embedding must neither oversubscribe the CPU nor block the server's event loop."""

import asyncio
import threading
import uuid

import numpy as np
import pytest
import torch

from mind.cognitive_architecture.memory import vector_db_memory
from mind.cognitive_architecture.memory.vector_db_memory import (
    DEFAULT_EMBEDDING_THREADS,
    EMBEDDING_THREADS_ENV,
    EmbeddingModelPool,
    VectorDBMemory,
    VectorDBQuery,
)
from mind.cognitive_architecture.working_memory import FormedMemory

WAIT_S = 10.0


class _Encoder:
    """Records encoding threads; optionally blocks until the test releases it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.released_in_time = True

    def encode(self, text, **_kwargs):
        self.calls.append((text, threading.get_ident()))
        self.started.set()
        # Bounded, so a regression that blocks the loop fails instead of hanging.
        if not self.release.wait(WAIT_S):
            self.released_in_time = False
        return np.array([1.0, float(len(text))], dtype=np.float32)


def _store(encoder: _Encoder) -> VectorDBMemory:
    return VectorDBMemory(
        collection_name=f"offload_{uuid.uuid4().hex[:8]}",
        embedding_model="offload-test-model",
        embedding_pool=EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: encoder),
    )


@pytest.fixture
def clean_env(monkeypatch):
    for name in (EMBEDDING_THREADS_ENV, "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class TestThreadCap:
    @pytest.mark.parametrize(
        ("env", "expected"),
        [
            ({}, DEFAULT_EMBEDDING_THREADS),
            ({EMBEDDING_THREADS_ENV: "5"}, 5),
            ({EMBEDDING_THREADS_ENV: "0"}, 1),
            ({EMBEDDING_THREADS_ENV: "many"}, DEFAULT_EMBEDDING_THREADS),
            ({"OMP_NUM_THREADS": "8"}, None),
            ({"MKL_NUM_THREADS": "8"}, None),
            ({"OMP_NUM_THREADS": ""}, DEFAULT_EMBEDDING_THREADS),
            ({"OMP_NUM_THREADS": "8", EMBEDDING_THREADS_ENV: "3"}, 3),
        ],
    )
    def test_cap_resolution(self, clean_env, env, expected):
        for name, value in env.items():
            clean_env.setenv(name, value)
        assert vector_db_memory._embedding_thread_cap() == expected

    def test_user_omp_setting_leaves_torch_untouched(self, clean_env):
        calls = []
        clean_env.setattr(torch, "set_num_threads", calls.append)
        clean_env.setenv("OMP_NUM_THREADS", "8")
        EmbeddingModelPool(factory=lambda _m, _d: _Encoder()).encode("m", "text")
        assert calls == []

    def test_cap_is_applied_on_every_encoding_thread(self, clean_env):
        """The OpenMP limit is per thread, so applying it once elsewhere is not enough."""
        capped: list[tuple[int, int]] = []
        clean_env.setattr(
            torch, "set_num_threads", lambda n: capped.append((n, threading.get_ident()))
        )
        encoder = _Encoder()
        pool = EmbeddingModelPool(factory=lambda _m, _d: encoder)

        pool.encode("m", "main")
        worker = threading.Thread(target=pool.encode, args=("m", "worker"))
        worker.start()
        worker.join(WAIT_S)

        assert [n for n, _ in capped] == [DEFAULT_EMBEDDING_THREADS] * 2
        assert [ident for _, ident in capped] == [ident for _, ident in encoder.calls]
        assert capped[0][1] != capped[1][1]


@pytest.mark.asyncio
class TestSearchOffload:
    async def test_event_loop_runs_while_a_search_encodes(self):
        encoder = _Encoder()
        store = _store(encoder)
        store.add_memory("stored")
        encoder.calls.clear()
        encoder.started.clear()
        encoder.release.clear()
        daily = FormedMemory(content="same day", importance=5.0)

        searches = [
            asyncio.create_task(store.search(VectorDBQuery(query=q), daily_memories=[daily]))
            for q in ("first", "second")
        ]
        try:
            # Only a live event loop can get here and release the encoder.
            async with asyncio.timeout(WAIT_S):
                while not encoder.started.is_set():
                    await asyncio.sleep(0.001)
            assert not any(task.done() for task in searches)
        finally:
            encoder.release.set()
        results = await asyncio.gather(*searches)

        assert encoder.released_in_time
        assert all({m.content for m in found} == {"stored", "same day"} for found in results)
        assert {"first", "second", "same day"} == {text for text, _ in encoder.calls}
        assert threading.get_ident() not in {ident for _, ident in encoder.calls}

    async def test_store_cleared_while_encoding_returns_no_memories(self):
        encoder = _Encoder()
        store = _store(encoder)
        store.add_memory("stored")
        encoder.started.clear()
        encoder.release.clear()

        search = asyncio.create_task(store.search(VectorDBQuery(query="anything")))
        try:
            async with asyncio.timeout(WAIT_S):
                while not encoder.started.is_set():
                    await asyncio.sleep(0.001)
            store.clear()
        finally:
            encoder.release.set()

        assert await search == []

    async def test_encoder_error_reaches_the_caller(self):
        encoder = _Encoder()
        store = _store(encoder)
        store.add_memory("stored")

        def fail(*_args, **_kwargs):
            raise RuntimeError("encoder failed")

        encoder.encode = fail
        with pytest.raises(RuntimeError, match="encoder failed"):
            await store.search(VectorDBQuery(query="anything"))

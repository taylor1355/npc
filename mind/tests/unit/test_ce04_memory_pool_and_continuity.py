"""Unit tests for Wave CE04:
1. Demand-scaled EmbeddingModelPool sharing across VectorDBMemory instances
2. Hybrid same-day FormedMemory recall before consolidation & zero duplicates after
3. Chronological event_buffer ordering (NPC-1427) & [Since Last Deliberation] wake-up digest
"""

import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import numpy as np
import pytest
from chromadb.api.client import SharedSystemClient
from langchain_core.messages import AIMessage

from mind.cognitive_architecture.actions import AvailableAction
from mind.cognitive_architecture.memory.retrieval import RetrievalWeights
from mind.cognitive_architecture.memory.vector_db_memory import (
    DEFAULT_EMBEDDING_POOL,
    EmbeddingModelPool,
    VectorDBMemory,
    VectorDBQuery,
)
from mind.cognitive_architecture.nodes.formatting import format_recent_events
from mind.cognitive_architecture.nodes.memory_retrieval.node import MemoryRetrievalNode
from mind.cognitive_architecture.nodes.reflection.node import ReflectionNode
from mind.cognitive_architecture.observations import (
    MindEvent,
    MindEventType,
    Observation,
    StatusObservation,
)
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import FormedMemory, NewMemory, WorkingMemory
from mind.interfaces.mcp.mind import EVENT_BUFFER_MAX_SIZE, Mind


class _DeterministicEncoder:
    """Fast deterministic encoder with token-bag similarity + optional encode delay."""

    VOCAB = (
        "sword",
        "forge",
        "blacksmith",
        "steel",
        "rain",
        "meadow",
        "bandit",
        "bridge",
        "apple",
        "orchard",
        "tavern",
        "ale",
    )

    def __init__(self, tag: str = "enc", delay_s: float = 0.0) -> None:
        self.tag = tag
        self.delay_s = delay_s
        self.calls: list[object] = []
        self._guard = threading.Lock()
        self._active = 0
        self.max_concurrent = 0

    def encode(self, texts, prompt=None, show_progress_bar=False, **_kwargs):
        with self._guard:
            self._active += 1
            if self._active > self.max_concurrent:
                self.max_concurrent = self._active
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            self.calls.append(texts)
            single = isinstance(texts, str)
            batch = [texts] if single else list(texts)
            rows = [self._embed_one(t) for t in batch]
            out = np.stack(rows)
            return out[0] if single else out
        finally:
            with self._guard:
                self._active -= 1

    def _embed_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vocab_vec = np.array(
            [1.0 if word in lower else 0.0 for word in self.VOCAB], dtype=np.float32
        )
        if float(np.linalg.norm(vocab_vec)) > 0.0:
            return vocab_vec / np.linalg.norm(vocab_vec)
        digest = hashlib.sha256(f"{self.tag}|{text}".encode()).digest()
        fallback = np.array([digest[i] + 1 for i in range(len(self.VOCAB))], dtype=np.float32)
        return fallback / np.linalg.norm(fallback)


@pytest.fixture
def isolated_chroma():
    SharedSystemClient.clear_system_cache()
    yield
    SharedSystemClient.clear_system_cache()


class TestEmbeddingModelPool:
    """Demand-scaled, thread-safe shared encoder pool."""

    def test_nine_vector_db_memories_share_one_encoder_instance(self, isolated_chroma):
        created: list[_DeterministicEncoder] = []

        def factory(model_name: str, device: str | None) -> _DeterministicEncoder:
            enc = _DeterministicEncoder(tag=f"{model_name}:{device}:{len(created)}")
            created.append(enc)
            return enc

        pool = EmbeddingModelPool(max_replicas=1, factory=factory)
        stores = [
            VectorDBMemory(
                collection_name=f"villager_{i}_{uuid.uuid4().hex[:8]}",
                embedding_model="shared-test-model",
                embedding_pool=pool,
            )
            for i in range(9)
        ]

        assert len(created) == 1
        assert pool.replica_count("shared-test-model") == 1
        assert all(store.encoder is created[0] for store in stores)

    def test_default_pool_keys_by_model_and_device(self, monkeypatch, isolated_chroma):
        DEFAULT_EMBEDDING_POOL.clear()
        calls: list[tuple[str, str | None]] = []

        def fake_st(model_name: str, device: str | None = None):
            calls.append((model_name, device))
            return _DeterministicEncoder(tag=f"{model_name}:{device}")

        monkeypatch.setattr(
            "mind.cognitive_architecture.memory.vector_db_memory.SentenceTransformer",
            fake_st,
        )
        try:
            a1 = VectorDBMemory(collection_name=f"a1_{uuid.uuid4().hex[:8]}", embedding_model="m1")
            a2 = VectorDBMemory(collection_name=f"a2_{uuid.uuid4().hex[:8]}", embedding_model="m1")
            b1 = VectorDBMemory(collection_name=f"b1_{uuid.uuid4().hex[:8]}", embedding_model="m2")
            c1 = VectorDBMemory(
                collection_name=f"c1_{uuid.uuid4().hex[:8]}", embedding_model="m1", device="cpu"
            )

            assert a1.encoder is a2.encoder
            assert a1.encoder is not b1.encoder
            assert a1.encoder is not c1.encoder
            assert calls == [("m1", None), ("m2", None), ("m1", "cpu")]
        finally:
            DEFAULT_EMBEDDING_POOL.clear()

    def test_concurrent_encode_is_serialized_per_replica(self):
        enc = _DeterministicEncoder(delay_s=0.015)
        pool = EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: enc)

        def work(idx: int) -> np.ndarray:
            return pool.encode("m1", f"steel sword {idx}")

        with ThreadPoolExecutor(max_workers=6) as executor:
            vectors = list(executor.map(work, range(6)))

        assert len(vectors) == 6
        assert enc.max_concurrent == 1
        assert pool.replica_count("m1") == 1

    def test_demand_scaling_spawns_replica_when_wait_exceeds_threshold(self):
        active_lock = threading.Lock()
        active_total = 0
        max_total = 0
        created = 0

        class _SlowEncoder(_DeterministicEncoder):
            def encode(self, texts, **kwargs):
                nonlocal active_total, max_total
                with active_lock:
                    active_total += 1
                    if active_total > max_total:
                        max_total = active_total
                try:
                    return super().encode(texts, **kwargs)
                finally:
                    with active_lock:
                        active_total -= 1

        def factory(_model: str, _device: str | None):
            nonlocal created
            created += 1
            return _SlowEncoder(tag=f"r{created}", delay_s=0.12)

        pool = EmbeddingModelPool(max_replicas=2, scale_wait_threshold_s=0.02, factory=factory)

        def work(idx: int) -> np.ndarray:
            return pool.encode("m_scale", f"forge steel {idx}")

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(work, range(2)))

        assert len(results) == 2
        assert created == 2
        assert pool.replica_count("m_scale") == 2
        assert max_total == 2

    def test_clear_evicts_cached_buckets(self):
        created = 0

        def factory(_m: str, _d: str | None):
            nonlocal created
            created += 1
            return _DeterministicEncoder(tag=f"gen{created}")

        pool = EmbeddingModelPool(max_replicas=1, factory=factory)
        first = pool.get_encoder("m_clear")
        pool.clear()
        assert pool.replica_count("m_clear") == 0
        second = pool.get_encoder("m_clear")
        assert first is not second
        assert created == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_chroma")
class TestHybridSameDayMemoryRecall:
    """Same-day FormedMemory recall before sleep consolidation & zero duplicates after."""

    async def test_same_day_formed_memory_retrieved_before_consolidation(self):
        enc = _DeterministicEncoder()
        pool = EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: enc)
        store = VectorDBMemory(
            collection_name=f"same_day_{uuid.uuid4().hex[:8]}",
            embedding_model="test-hybrid-model",
            embedding_pool=pool,
        )
        assert store.collection.count() == 0

        sword_mem = FormedMemory.stamp(
            NewMemory(
                content="I forged a sharp steel sword at the blacksmith forge", importance=8.0
            ),
            StatusObservation(position=(10, 10), current_zone_id="zone_forge"),
            formed_at_time=200,
        )
        rain_mem = FormedMemory.stamp(
            NewMemory(content="Rain fell gently over the quiet meadow", importance=3.0),
            StatusObservation(position=(40, 40), current_zone_id="zone_meadow"),
            formed_at_time=190,
        )

        node = MemoryRetrievalNode(
            store,
            memories_per_query=2,
            weights=RetrievalWeights(relevance=3.0, importance=1.0, recency=1.0, spatial=0.5),
        )
        state = PipelineState(
            observation=Observation(
                entity_id="npc_smith",
                current_simulation_time=220,
                status=StatusObservation(position=(10, 10), current_zone_id="zone_forge"),
            ),
            memory_queries=["steel sword at the forge"],
            same_day_memories=[sword_mem, rain_mem],
        )

        result = await node.process(state)

        assert len(result.retrieved_memories) == 2
        assert "steel sword" in result.retrieved_memories[0].content.lower()
        assert result.retrieved_memories[0].timestamp == 200
        assert result.retrieved_memories[0].zone_id == "zone_forge"

        # Embedding should be cached on the FormedMemory across repeat wake-ups.
        calls_after_first = len(enc.calls)
        state2 = PipelineState(
            observation=state.observation,
            memory_queries=["blacksmith sword"],
            same_day_memories=[sword_mem, rain_mem],
        )
        await node.process(state2)
        # Only the new query text is encoded; neither FormedMemory is re-encoded.
        assert len(enc.calls) == calls_after_first + 1

    async def test_merge_ranking_and_zero_duplicates_after_consolidation(self):
        enc = _DeterministicEncoder()
        pool = EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: enc)
        store = VectorDBMemory(
            collection_name=f"hybrid_consolidate_{uuid.uuid4().hex[:8]}",
            embedding_model="test-hybrid-model",
            embedding_pool=pool,
        )
        # Existing consolidated memory from yesterday
        store.add_memory(
            content="The orchard had sweet apples by the bridge",
            importance=6.0,
            timestamp=100,
            location=(5, 5),
            zone_id="zone_orchard",
        )

        class _DummyPipeline:
            llm = None

        mind = Mind(
            mind_id="mind_hybrid",
            entity_id="npc_hybrid",
            traits=["observant"],
            pipeline=_DummyPipeline(),
            memory_store=store,
            working_memory=WorkingMemory(),
            llm_model="test-model",
            last_simulation_time=500,
        )
        same_day = FormedMemory.stamp(
            NewMemory(content="Bandits crossed the north bridge with steel swords", importance=9.0),
            StatusObservation(position=(12, 14), current_zone_id="zone_bridge"),
            formed_at_time=480,
        )
        mind.daily_memories.append(same_day)

        obs = Observation(
            entity_id="npc_hybrid",
            current_simulation_time=520,
            status=StatusObservation(position=(12, 14), current_zone_id="zone_bridge"),
        )
        state_before = mind.build_pipeline_state(obs)
        state_before.memory_queries = ["bandits on the bridge", "orchard apples"]

        node = MemoryRetrievalNode(store, memories_per_query=5)
        before_result = await node.process(state_before)
        before_contents = [m.content for m in before_result.retrieved_memories]
        assert any("Bandits crossed the north bridge" in c for c in before_contents)
        assert any("orchard had sweet apples" in c for c in before_contents)
        assert len(before_contents) == len(set(before_contents))

        # Sleep consolidation flushes daily_memories into ChromaDB and clears the buffer.
        consolidated_count = await mind.consolidate()
        assert consolidated_count == 1
        assert mind.daily_memories == []

        obs_after = Observation(
            entity_id="npc_hybrid",
            current_simulation_time=600,
            status=StatusObservation(position=(12, 14), current_zone_id="zone_bridge"),
        )
        state_after = mind.build_pipeline_state(obs_after)
        state_after.memory_queries = ["bandits on the bridge"]
        after_result = await node.process(state_after)

        matching = [
            m
            for m in after_result.retrieved_memories
            if "Bandits crossed the north bridge" in m.content
        ]
        assert len(matching) == 1

        # Even if a same-day entry overlaps an already-persisted ChromaDB row (same stable ID),
        # no duplicate is returned.
        dedup_hits = await store.search(
            VectorDBQuery(query="bandits on the bridge", top_k=5, current_simulation_time=600),
            daily_memories=[same_day],
        )
        matching_dedup = [m for m in dedup_hits if "Bandits crossed the north bridge" in m.content]
        assert len(matching_dedup) == 1

    async def test_same_day_memory_without_formed_at_time_abstains_on_recency(self):
        """Regression for R1 finding 2: formed_at_time=None must safely abstain in rank()."""
        enc = _DeterministicEncoder()
        pool = EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: enc)
        store = VectorDBMemory(
            collection_name=f"none_recency_{uuid.uuid4().hex[:8]}",
            embedding_model="test-hybrid-model",
            embedding_pool=pool,
        )
        store.add_memory(
            content="Rain fell gently over the quiet meadow",
            importance=3.0,
            timestamp=100,
        )
        unstamped = FormedMemory.stamp(
            NewMemory(
                content="I forged a sharp steel sword at the blacksmith forge", importance=8.0
            ),
            StatusObservation(position=(10, 10), current_zone_id="zone_forge"),
        )
        assert unstamped.formed_at_time is None

        hits = await store.search(
            VectorDBQuery(
                query="steel sword at the forge",
                top_k=2,
                current_simulation_time=500,
                current_zone_id="zone_forge",
                current_position=(10, 10),
            ),
            daily_memories=[unstamped],
        )
        assert len(hits) == 2
        assert hits[0].id == unstamped.same_day_id
        assert hits[0].timestamp is None

    async def test_same_day_dedup_by_stable_id_preserves_distinct_identical_wording(self):
        """Regression for R1 finding 3: identical wording at a new time/place is not hidden."""
        enc = _DeterministicEncoder()
        pool = EmbeddingModelPool(max_replicas=1, factory=lambda _m, _d: enc)
        store = VectorDBMemory(
            collection_name=f"id_dedup_{uuid.uuid4().hex[:8]}",
            embedding_model="test-hybrid-model",
            embedding_pool=pool,
        )
        older = store.add_memory(
            content="The blacksmith forge glowed bright red",
            importance=6.0,
            timestamp=100,
            location=(2, 2),
            zone_id="zone_old_forge",
        )
        newer_same_day = FormedMemory.stamp(
            NewMemory(content="The blacksmith forge glowed bright red", importance=7.0),
            StatusObservation(position=(10, 10), current_zone_id="zone_forge"),
            formed_at_time=450,
        )

        hits = await store.search(
            VectorDBQuery(
                query="blacksmith forge",
                top_k=5,
                current_simulation_time=460,
                current_zone_id="zone_forge",
                current_position=(10, 10),
            ),
            daily_memories=[newer_same_day],
        )
        returned_ids = {m.id for m in hits}
        assert older.id in returned_ids
        assert newer_same_day.same_day_id in returned_ids


class TestChronologicalEventBufferAndWakeupDigest:
    """NPC-1427 chronological event ordering and [Since Last Deliberation] delta header."""

    @staticmethod
    def _make_mind() -> Mind:
        return Mind(
            mind_id="mind_events",
            entity_id="npc_events",
            traits=["curious"],
            pipeline=None,
            memory_store=None,
            working_memory=WorkingMemory(situation_assessment="Idle at the market"),
            llm_model="test-model",
        )

    def test_event_buffer_preserves_chronological_order_under_max_size(self):
        mind = self._make_mind()
        events = [
            MindEvent(
                timestamp=100 + i,
                event_type=MindEventType.INTERACTION_STARTED,
                payload={"interaction_name": f"task_{i}"},
            )
            for i in range(10)
        ]

        mind.update_events(events, current_time=115)

        timestamps = [e.timestamp for e in mind.event_buffer]
        assert timestamps == list(range(100, 110))
        rendered_lines = format_recent_events(mind.event_buffer).splitlines()
        assert rendered_lines[0].startswith("[t=100]")
        assert rendered_lines[-1].startswith("[t=109]")

    def test_event_buffer_retains_15_most_recent_in_chronological_order_over_max_size(self):
        """Regression for NPC-1427: >15 events must keep the 15 newest in oldest->newest order."""
        mind = self._make_mind()
        events = [
            MindEvent(
                timestamp=100 + i,
                event_type=MindEventType.INTERACTION_STARTED,
                payload={"interaction_name": f"task_{i}"},
            )
            for i in range(22)
        ]

        mind.update_events(events, current_time=125)

        assert len(mind.event_buffer) == EVENT_BUFFER_MAX_SIZE
        timestamps = [e.timestamp for e in mind.event_buffer]
        assert timestamps == list(range(107, 122))
        rendered_lines = format_recent_events(mind.event_buffer).splitlines()
        assert rendered_lines[0].startswith("[t=107]")
        assert rendered_lines[-1].startswith("[t=121]")

    @pytest.mark.asyncio
    async def test_wakeup_delta_digest_summarizes_elapsed_gap_location_and_salient_events(self):
        mind = self._make_mind()
        first_obs = Observation(
            entity_id="npc_events",
            current_simulation_time=100,
            status=StatusObservation(
                position=(2, 3),
                current_zone_id="zone_market",
                current_zone_name="Market",
            ),
        )
        # First deliberation: no prior simulation time -> no delta digest.
        first_state = mind.build_pipeline_state(first_obs)
        assert first_state.wakeup_delta_digest == ""
        mind.record_deliberation_snapshot(first_obs)

        # Same-timestamp deliberation: zero elapsed gap -> no delta digest.
        same_time_state = mind.build_pipeline_state(first_obs)
        assert same_time_state.wakeup_delta_digest == ""

        # Time passes (45 game-minutes), NPC moves to the Forge, and events arrive.
        mind.update_events(
            [
                MindEvent(
                    timestamp=105,
                    event_type=MindEventType.ACTION_CHOSEN,
                    payload={"action": "move_to", "parameters": {"x": 12, "y": 8}},
                ),
                MindEvent(
                    timestamp=130,
                    event_type=MindEventType.MOVEMENT_COMPLETED,
                    payload={
                        "status": "ARRIVED",
                        "intended_destination": [12, 8],
                        "actual_destination": [12, 8],
                    },
                ),
                MindEvent(
                    timestamp=142,
                    event_type=MindEventType.INTERACTION_BID_RECEIVED,
                    payload={
                        "interaction_name": "conversation",
                        "bid_id": "bid_42",
                        "bidder_id": "npc_bob",
                    },
                ),
            ],
            current_time=145,
        )

        second_obs = Observation(
            entity_id="npc_events",
            current_simulation_time=145,
            status=StatusObservation(
                position=(12, 8),
                current_zone_id="zone_forge",
                current_zone_name="Forge",
            ),
        )
        second_state = mind.build_pipeline_state(second_obs)
        digest = second_state.wakeup_delta_digest

        assert digest.startswith("[Since Last Deliberation]")
        assert "45 game-minutes (t=100 -> t=145)" in digest
        assert "Market (2, 3) -> Forge (12, 8)" in digest
        assert "Arrived at (12, 8)" in digest
        assert "Interaction bid received: conversation" in digest
        assert "move_to" not in digest

        # Verify ReflectionNode prepends the digest to the Working Memory prompt section.
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content=(
                '{"updated_working_memory": {"situation_assessment": "Arrived at Forge"}, '
                '"new_memories": [], "chosen_action": {"action": "wait", "parameters": {}}}'
            )
        )
        second_state.available_actions = [AvailableAction(name="wait", description="Wait")]
        node = ReflectionNode(mock_llm)
        await node.process(second_state)

        prompt_text = mock_llm.ainvoke.call_args[0][0][0].content
        assert "[Since Last Deliberation]" in prompt_text
        assert "Market (2, 3) -> Forge (12, 8)" in prompt_text
        assert "Idle at the market" in prompt_text

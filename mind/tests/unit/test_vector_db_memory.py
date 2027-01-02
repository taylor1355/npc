"""Unit tests for VectorDBMemory"""

import uuid

import pytest
from pydantic import ValidationError

from mind.cognitive_architecture.memory.retrieval import RetrievalWeights
from mind.cognitive_architecture.memory.vector_db_memory import (
    EMBEDDING_MODEL_KEY,
    WORLD_EPOCH_KEY,
    VectorDBMemory,
    VectorDBQuery,
)


@pytest.mark.asyncio
class TestVectorDBMemory:
    """Test VectorDBMemory in isolation"""

    @pytest.fixture
    def memory_store(self):
        """A VectorDBMemory whose state cannot reach any other test.

        Isolation used to be a shared collection name plus a teardown `clear()`,
        and that is not sufficient in either half.

        On chromadb 1.5.9, **deleting a collection poisons collections created
        afterwards**: a row added later reads back with a deleted row's metadata
        merged into its own, and it happens across differently-named collections
        in the same client (a control without any delete stays clean). So one
        test's `clear()` - whether from this teardown or from
        `test_clear_removes_all_memories` - could make a later test see tags no
        memory in it ever had.

        Two changes, because either alone is insufficient: a per-test collection
        name removes the shared-state half, and resetting chromadb's
        process-global system cache around every test discards the poisoned
        state that a delete leaves behind. Teardown no longer deletes anything;
        the cache reset is what reclaims it.
        """
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        store = VectorDBMemory(collection_name=f"test_collection_{uuid.uuid4().hex[:12]}")
        yield store
        SharedSystemClient.clear_system_cache()

    async def test_add_and_search_memory(self, memory_store):
        """Should add memory and retrieve it via search"""
        # Add a memory
        memory_store.add_memory(content="Worked on sword at forge", importance=7.0, timestamp=100)

        # Search for it
        query = VectorDBQuery(query="forge work", top_k=5)
        results = await memory_store.search(query)

        # Should find the memory
        assert len(results) > 0
        assert any("sword" in m.content.lower() for m in results)

    async def test_search_returns_top_k_results(self, memory_store):
        """Should limit results to top_k"""
        # Add multiple memories
        for i in range(10):
            memory_store.add_memory(content=f"Memory number {i}", importance=5.0)

        # Search with top_k=3
        query = VectorDBQuery(query="memory", top_k=3)
        results = await memory_store.search(query)

        # Should only return 3 results
        assert len(results) <= 3

    async def test_importance_affects_retrieval(self, memory_store):
        """Should prioritize high-importance memories"""
        # Add low importance memory
        memory_store.add_memory(
            content="Routine blacksmith work",
            importance=2.0,
        )

        # Add high importance memory with similar content
        memory_store.add_memory(
            content="Important blacksmith discovery",
            importance=9.0,
        )

        # Search. Importance weighted above relevance, as the removed
        # importance_weight=0.5 did (it implied a relevance coefficient of 0.5
        # against an importance coefficient of 0.5, with recency taking 0.2 -
        # the ratio, not the absolute numbers, is what this test ever depended on).
        query = VectorDBQuery(
            query="blacksmith",
            top_k=2,
            weights=RetrievalWeights(relevance=1.0, importance=2.0, recency=1.0),
        )
        results = await memory_store.search(query)

        # High importance should be ranked higher
        assert len(results) > 0
        # The high importance one should be first
        assert results[0].importance > results[1].importance

    async def test_recency_decay(self, memory_store):
        """Should apply recency decay to old memories.

        Ages are stated in game minutes and the gap is deliberately large: the
        curve is now Park's exponential (0.995 per game HOUR) rather than the
        hyperbolic 1/(1 + delta/1000) it replaced, so the previous 900-minute gap
        was only 15 game hours - about a 7% difference, which is correct
        behaviour for two memories from the same day but too thin to constrain
        anything. 1500 game hours apart is a real forgetting-curve difference.
        """
        # Roughly 62 game days old.
        memory_store.add_memory(
            content="Long ago blacksmith event",
            importance=8.0,
            timestamp=10_000,
        )

        # Formed this instant.
        memory_store.add_memory(
            content="Recent blacksmith event",
            importance=8.0,
            timestamp=100_000,
        )

        query = VectorDBQuery(
            query="blacksmith event",
            top_k=2,
            current_simulation_time=100_000,
            weights=RetrievalWeights(relevance=1.0, importance=1.0, recency=2.0),
        )
        results = await memory_store.search(query)

        # Should retrieve both
        assert len(results) == 2
        # Recent one should be first due to recency weighting
        assert results[0].timestamp == 100_000

    async def test_search_empty_store(self, memory_store):
        """Should return empty list when no memories exist"""
        query = VectorDBQuery(query="anything", top_k=5)
        results = await memory_store.search(query)

        assert results == []

    async def test_clear_removes_all_memories(self, memory_store):
        """Should remove all memories from the store"""
        # Add memories
        for i in range(5):
            memory_store.add_memory(content=f"Content {i}", importance=5.0)

        # Verify they exist
        query = VectorDBQuery(query="content", top_k=10)
        results = await memory_store.search(query)
        assert len(results) > 0

        # Clear
        memory_store.clear()

        # Verify empty
        results_after = await memory_store.search(query)
        assert results_after == []

    async def test_metadata_preserved(self, memory_store):
        """Should preserve metadata in stored memories"""
        # Add memory with metadata
        memory_store.add_memory(
            content="Event at forge",
            importance=7.0,
            timestamp=500,
            location=(10, 20),
        )

        # Retrieve
        query = VectorDBQuery(query="forge", top_k=1)
        results = await memory_store.search(query)

        # Check metadata preserved
        assert len(results) > 0
        retrieved = results[0]
        assert retrieved.timestamp == 500
        assert retrieved.location == (10, 20)
        assert retrieved.importance == 7.0

    async def test_add_memory_returns_memory_object(self, memory_store):
        """Should return Memory object with generated ID and embedding"""
        # Add a memory
        memory = memory_store.add_memory(
            content="Test memory content",
            importance=5.0,
            timestamp=100,
            location=(5, 10),
        )

        # Should return Memory with all fields populated
        assert memory.id is not None
        assert memory.content == "Test memory content"
        assert memory.importance == 5.0
        assert memory.timestamp == 100
        assert memory.location == (5, 10)
        assert memory.embedding is not None
        assert len(memory.embedding) > 0

    async def test_memory_ids_are_stable(self, memory_store):
        """Should preserve memory IDs across retrievals"""
        # Add a memory
        added_memory = memory_store.add_memory(content="Test memory content")
        original_id = added_memory.id

        # Retrieve it
        query = VectorDBQuery(query="Test memory", top_k=1)
        results = await memory_store.search(query)

        assert len(results) == 1
        assert results[0].id == original_id

    async def test_add_memory_with_tags(self, memory_store):
        """Should store and retrieve tags via round-trip"""
        memory = memory_store.add_memory(
            content="Architecture insight about pathfinding",
            importance=7.0,
            tags=["architecture", "pathfinding"],
        )
        assert memory.tags == ["architecture", "pathfinding"]

        query = VectorDBQuery(query="pathfinding", top_k=1)
        results = await memory_store.search(query)
        assert set(results[0].tags) == {"architecture", "pathfinding"}

    async def test_tag_filtered_search(self, memory_store):
        """Should filter results by tags when provided"""
        memory_store.add_memory(content="Social interaction at market", tags=["social"])
        memory_store.add_memory(content="Architecture of the castle", tags=["architecture"])
        memory_store.add_memory(content="Routine patrol route", tags=["routine"])

        query = VectorDBQuery(query="activity", top_k=10, tags=["social"])
        results = await memory_store.search(query)

        assert len(results) >= 1
        assert all("social" in m.tags for m in results)

    async def test_search_without_tags_returns_all(self, memory_store):
        """No tag filter = all results returned"""
        memory_store.add_memory(content="Tagged memory", tags=["test"])
        memory_store.add_memory(content="Untagged memory")

        query = VectorDBQuery(query="memory", top_k=10)
        results = await memory_store.search(query)
        assert len(results) == 2

    async def test_add_memory_without_tags(self, memory_store):
        """Backward compatible - no tags = empty list"""
        memory = memory_store.add_memory(content="No tags here")
        assert memory.tags == []

    async def test_multi_tag_or_filter(self, memory_store):
        """Should match memories with ANY of the requested tags, by exact membership.

        `antisocial` overlaps `social` as a substring and `architecture_review`
        overlaps `architecture`; both must be excluded. Without them the OR branch
        passes under either reading of $contains (membership or substring), so the
        overlapping tags are what make this test constrain the semantic rather than
        merely observe it.
        """
        memory_store.add_memory(content="Social debugging session", tags=["social", "debugging"])
        memory_store.add_memory(content="Architecture review", tags=["architecture"])
        memory_store.add_memory(content="Routine task", tags=["routine"])
        memory_store.add_memory(content="Avoided the crowd", tags=["antisocial"])
        memory_store.add_memory(content="Reviewed the architecture", tags=["architecture_review"])

        query = VectorDBQuery(query="work", top_k=10, tags=["social", "architecture"])
        results = await memory_store.search(query)

        result_tag_sets = [set(m.tags) for m in results]
        assert any("social" in ts for ts in result_tag_sets)
        assert any("architecture" in ts for ts in result_tag_sets)
        assert not any(ts == {"routine"} for ts in result_tag_sets)
        # Substring-overlapping tags must not be swept in by the OR filter.
        assert not any("antisocial" in ts for ts in result_tag_sets)
        assert not any("architecture_review" in ts for ts in result_tag_sets)

    async def test_untagged_memories_excluded_by_tag_filter(self, memory_store):
        """Tag filter should exclude memories with no tags"""
        memory_store.add_memory(content="Has tags", tags=["important"])
        memory_store.add_memory(content="No tags at all")

        query = VectorDBQuery(query="memory", top_k=10, tags=["important"])
        results = await memory_store.search(query)

        assert len(results) == 1
        assert results[0].tags == ["important"]

    async def test_tag_filter_is_exact_not_substring(self, memory_store):
        """`social` must not match `antisocial` - $contains on an array is membership, not substring."""
        memory_store.add_memory(content="Avoided the crowd", tags=["antisocial"])
        memory_store.add_memory(content="Chatted at the market", tags=["social"])

        results = await memory_store.search(
            VectorDBQuery(query="people", top_k=10, tags=["social"])
        )

        assert [m.tags for m in results] == [["social"]]

    async def test_unknown_query_field_is_rejected(self):
        """A misspelled/unsupported filter must raise, not silently run unfiltered.

        Regression for the silent-drop bug: with pydantic's default
        extra='ignore', VectorDBQuery(query=..., tags=[...]) built against a
        model without a `tags` field discarded the filter and returned an
        unfiltered result set indistinguishable from a filtered one. Constructing
        with a field the model does not declare must fail loudly.
        """
        with pytest.raises(ValidationError):
            VectorDBQuery(query="anything", top_k=5, tagz=["typo"])

    async def test_similarity_influences_ranking(self, memory_store):
        """High-similarity/low-importance should outrank low-similarity/high-importance.

        Regression for the bug where similarity_score was hardcoded to 1.0,
        making the combined score depend only on importance + recency. With a
        modest importance_weight, real semantic similarity must be able to flip
        the ranking in favor of the more relevant (but less important) memory.
        """
        # On-topic but low importance.
        memory_store.add_memory(
            content="The blacksmith forged a gleaming steel sword at the forge",
            importance=1.0,
        )
        # Off-topic but high importance.
        memory_store.add_memory(
            content="A gentle rain fell over the quiet meadow at dawn",
            importance=10.0,
        )

        # Modest importance weight: similarity should dominate. The removed
        # importance_weight=0.2 / recency_weight=0.0 pair implied a 0.8 relevance
        # coefficient against 0.2 importance - the same 4:1 ratio expressed here
        # explicitly, which is the point of the new model: relevance is a weight
        # you set, not a leftover.
        query = VectorDBQuery(
            query="forging a sword at the blacksmith forge",
            top_k=2,
            weights=RetrievalWeights(relevance=4.0, importance=1.0, recency=0.0),
        )
        results = await memory_store.search(query)

        assert len(results) == 2
        # The semantically relevant (low-importance) memory must rank first,
        # which is only possible once real similarity feeds the combined score.
        assert "sword" in results[0].content.lower()
        assert results[0].importance < results[1].importance

    async def test_a_high_importance_memory_cosine_missed_can_still_be_retrieved(
        self, memory_store
    ):
        """The candidate pool must be wider than top_k, or the score cannot promote.

        This is the test that proves the formula was structurally inert.
        `search()` asked ChromaDB for `n_results=min(top_k, count)`, so the
        candidate set WAS the cosine top-k and the weighted score could only
        reorder it. At the production top_k of 2 that meant sorting two items,
        and a memory cosine had not already surfaced was unreachable **at any
        weight** - which is why the importance and recency weights were close to
        decorative.

        Here a semantically distant memory of maximum importance sits behind six
        closer trivia. It is not in the cosine top 2, so it cannot be returned
        unless the pool is widened before scoring. Weighted heavily toward
        importance, it must come back first.
        """
        # Six on-topic trivia: the cosine top-k for this query.
        for i in range(6):
            memory_store.add_memory(
                content=f"I hammered another horseshoe at the forge, number {i}",
                importance=1.0,
            )

        # Off-topic, but the most significant thing that ever happened to her.
        memory_store.add_memory(
            content="My mother died in the winter fever and I held her hand at the end",
            importance=10.0,
        )

        query = VectorDBQuery(
            query="working at the forge on horseshoes",
            top_k=2,
            weights=RetrievalWeights(relevance=1.0, importance=3.0, recency=1.0),
        )
        results = await memory_store.search(query)

        assert len(results) == 2
        assert "mother" in results[0].content.lower(), (
            "a high-importance memory outside the cosine top-k must still be "
            f"retrievable; got {[m.content for m in results]}"
        )

    async def test_a_lived_memory_outranks_untimestamped_backstory(self, memory_store):
        """Regression for the recency inversion.

        Untimestamped memories used to score *perfect* recency (1.0). Config
        seeds are exactly the untimestamped case and lived memories exactly the
        timestamped one, so hardcoded backstory permanently outranked
        experience, by a margin that widened with playtime.

        Two details of the setup are load-bearing under min-max normalization,
        and both remove an uncontrolled variable rather than weakening the
        property:

        - **Two timestamped memories, not one.** Recency is normalized over the
          candidates that scored on it, so a single timestamped memory leaves
          that term no range and it degenerates to the neutral midpoint. Recency
          is inherently comparative here, and a realistic store has several lived
          memories.
        - **Relevance weighted to zero.** These contents are near-identical, and
          min-max *amplifies* a tiny cosine difference across the full interval.
          Left in, the assertion would turn on embedding noise rather than on the
          recency inversion it exists to catch.
        """
        # The initial_long_term_memories path: no timestamp, never rated.
        memory_store.add_memory(content="Alice worked at the blacksmith forge", importance=5.0)

        # A lived memory, formed just now.
        memory_store.add_memory(
            content="Alice worked at the blacksmith forge today",
            importance=5.0,
            timestamp=100_000,
        )

        # A second lived memory, long ago, so recency has a range to normalize over.
        memory_store.add_memory(
            content="Alice worked at the blacksmith forge long ago",
            importance=5.0,
            timestamp=40_000,
        )

        query = VectorDBQuery(
            query="Alice at the blacksmith forge",
            top_k=3,
            current_simulation_time=100_000,
            weights=RetrievalWeights(relevance=0.0, importance=1.0, recency=1.0),
        )
        results = await memory_store.search(query)

        assert len(results) == 3
        assert results[0].timestamp == 100_000, (
            "a memory that actually happened must outrank untimestamped backstory"
        )
        # The untimestamped seed lands between the two lived memories: abstaining
        # on recency, it is neither floated by a 1.0 sentinel nor sunk by a 0 one.
        assert results[1].timestamp is None
        assert results[2].timestamp == 40_000

    async def test_an_unrated_memory_reads_back_as_unrated(self, memory_store):
        """None round-trips as None, not as a fabricated default.

        ChromaDB refuses an empty metadata dict, so a memory with no importance,
        no timestamp and no tags is stored with no metadata at all. It must read
        back as all-unset rather than raising or acquiring defaults.
        """
        added = memory_store.add_memory(content="Something nobody ever rated")

        results = await memory_store.search(
            VectorDBQuery(query="Something nobody ever rated", top_k=10)
        )
        assert results

        # Located by id rather than by rank: this class shares one collection
        # across its tests, so asserting on results[0] would couple the check to
        # what the neighbouring tests left behind.
        match = next((m for m in results if m.id == added.id), None)
        assert match is not None
        assert match.importance is None
        assert match.timestamp is None
        assert match.tags == []

    @pytest.mark.xfail(
        reason=(
            "Upstream chromadb 1.5.9 defect, not our arithmetic: after "
            "delete_collection + get_or_create_collection under the same name, a "
            "newly added row reads back with a DELETED row's metadata merged into "
            "its own. Reproduced with the chromadb API alone, so nothing in this "
            "repo can fix it here. VectorDBMemory.clear() is the only path that "
            "reaches the state and has no production call site, so exposure today "
            "is test-isolation only - which the per-test collection name in the "
            "memory_store fixture now removes. Left as a documented xfail rather "
            "than deleted so the day chromadb fixes it is visible."
        ),
        strict=False,
    )
    async def test_an_unrated_memory_does_not_inherit_a_deleted_memorys_metadata(
        self, memory_store
    ):
        """Pins the upstream metadata-staleness defect described in the xfail marker.

        The sequence matters: write tagged memories, clear, then write an
        untagged unrated one. Without the clear it passes, which is why this
        surfaced as cross-test contamination rather than as a direct failure.
        """
        memory_store.add_memory(content="Avoided the crowd", tags=["antisocial"])
        memory_store.add_memory(content="Chatted at the market", tags=["social"])
        memory_store.clear()

        added = memory_store.add_memory(content="Something nobody ever rated")

        results = await memory_store.search(
            VectorDBQuery(query="Something nobody ever rated", top_k=10)
        )

        match = next((m for m in results if m.id == added.id), None)
        assert match is not None
        assert match.tags == [], f"inherited a deleted row's metadata: {match.tags}"
        assert match.importance is None


@pytest.mark.asyncio
class TestRecencyReinforcementPersistence:
    """Retrieval writes the reinforced anchor back to the store.

    The arithmetic itself is covered in
    tests/unit/memory/test_retrieval_scoring.py. What is at stake here is the
    plumbing: that the write happens, that it does not destroy neighbouring
    metadata, and that a failed write is not silent.
    """

    def _store(self, alpha):
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        return VectorDBMemory(
            collection_name=f"test_reinforce_{uuid.uuid4().hex[:12]}",
            recency_reinforcement_alpha=alpha,
        )

    def _stored_metadata(self, store, memory_id):
        return store.collection.get(ids=[memory_id], include=["metadatas"])["metadatas"][0]

    async def test_retrieval_moves_the_anchor_and_preserves_other_metadata(self):
        """ChromaDB's update MERGES rather than replaces - verified against 1.5.9.

        This is the load-bearing half: passing only the two changed keys must not
        drop importance, tags or the creation timestamp. Under replace semantics
        they would be blanked, and every later retrieval would abstain on
        importance while looking entirely normal.
        """
        store = self._store(alpha=0.3)
        added = store.add_memory(
            content="The bandit raid on the north bridge",
            importance=8.0,
            timestamp=0,
            tags=["danger"],
        )

        await store.search(
            VectorDBQuery(query="bandit raid north bridge", top_k=1, current_simulation_time=6000)
        )

        stored = self._stored_metadata(store, added.id)
        assert stored["effective_time"] == pytest.approx(1800.0, abs=1e-6)
        assert stored["last_accessed"] == 6000
        # Untouched by the partial update.
        assert stored["importance"] == 8.0
        assert stored["timestamp"] == 0
        assert stored["tags"] == ["danger"]

    async def test_a_repeatedly_recalled_memory_ends_more_recent_than_a_once_recalled_one(self):
        """Equal creation time; only retrieval count differs.

        Compared on the stored anchors rather than through one combined query, so
        the assertion is about the reinforcement and not about which phrasing the
        embedding model happened to prefer.
        """
        store = self._store(alpha=0.3)
        often = store.add_memory(content="The bandit raid on the north bridge", timestamp=0)
        once = store.add_memory(content="The harvest festival in the village square", timestamp=0)

        for _ in range(5):
            await store.search(
                VectorDBQuery(
                    query="bandit raid north bridge", top_k=1, current_simulation_time=6000
                )
            )
        await store.search(
            VectorDBQuery(
                query="harvest festival village square", top_k=1, current_simulation_time=6000
            )
        )

        often_anchor = self._stored_metadata(store, often.id)["effective_time"]
        once_anchor = self._stored_metadata(store, once.id)["effective_time"]

        assert often_anchor > once_anchor
        assert once_anchor < 6000, "one recall must not erase the memory's whole age"

    async def test_alpha_one_reproduces_last_access_decay_end_to_end(self):
        store = self._store(alpha=1.0)
        added = store.add_memory(content="The bandit raid on the north bridge", timestamp=0)

        await store.search(
            VectorDBQuery(query="bandit raid north bridge", top_k=1, current_simulation_time=6000)
        )

        assert self._stored_metadata(store, added.id)["effective_time"] == pytest.approx(6000.0)

    async def test_alpha_zero_reproduces_creation_time_decay_end_to_end(self):
        store = self._store(alpha=0.0)
        added = store.add_memory(content="The bandit raid on the north bridge", timestamp=0)

        await store.search(
            VectorDBQuery(query="bandit raid north bridge", top_k=1, current_simulation_time=6000)
        )

        assert self._stored_metadata(store, added.id)["effective_time"] == pytest.approx(0.0)

    async def test_a_reset_clock_does_not_drag_the_anchor_backwards(self):
        """Scenario restart under a retained collection - open question D-5.

        Writing an EMA update against a reset clock would persist a pulled-back
        anchor, and repeated retrieval would drag it below `now` until the
        clamp's warning stopped firing. Refusing the write keeps the damage
        read-time only.
        """
        store = self._store(alpha=0.3)
        added = store.add_memory(content="The bandit raid on the north bridge", timestamp=100_000)

        await store.search(
            VectorDBQuery(query="bandit raid north bridge", top_k=1, current_simulation_time=5)
        )

        assert self._stored_metadata(store, added.id)["effective_time"] == pytest.approx(100_000.0)

    async def test_a_failed_reinforcement_write_is_reported_not_swallowed(
        self, monkeypatch, caplog
    ):
        """A silently-failed write means the memory stops aging correctly forever.

        Retrieval itself must still succeed - the caller asked for memories and
        we have them - but the failure has to reach the log naming the memory, or
        the store degrades invisibly.
        """
        import logging

        store = self._store(alpha=0.3)
        added = store.add_memory(content="The bandit raid on the north bridge", timestamp=0)

        def explode(*args, **kwargs):
            raise RuntimeError("simulated ChromaDB write failure")

        monkeypatch.setattr(store.collection, "update", explode)

        with caplog.at_level(logging.ERROR, logger="mind"):
            results = await store.search(
                VectorDBQuery(
                    query="bandit raid north bridge", top_k=1, current_simulation_time=6000
                )
            )

        assert results, "retrieval must still return what it found"
        assert any(added.id in record.getMessage() for record in caplog.records), (
            "the failed write must be reported and name the memory it affected"
        )

    def test_an_out_of_range_alpha_is_rejected_at_construction(self):
        """Outside [0, 1] the update pushes the anchor past the present, or back
        beyond the memory's own creation. Reject where it is configured."""
        for bad_alpha in (-0.1, 1.1):
            with pytest.raises(ValueError):
                VectorDBMemory(
                    collection_name=f"test_bad_alpha_{uuid.uuid4().hex[:8]}",
                    recency_reinforcement_alpha=bad_alpha,
                )


@pytest.fixture
def isolated_chroma(monkeypatch, tmp_path):
    """Isolate ChromaDB's process-global client cache and CWD per test, so a
    PersistentClient opened here can't alias another test's on-disk store."""
    from chromadb.api.client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    monkeypatch.chdir(tmp_path)
    yield
    SharedSystemClient.clear_system_cache()


@pytest.mark.usefixtures("isolated_chroma")
class TestDeleteCollection:
    """delete_collection is idempotent (delete-if-exists), with no encoder load."""

    def test_delete_absent_collection_on_existing_path_does_not_raise(self):
        """Deleting a missing collection from an existing storage path is a silent
        no-op, not a raise (ChromaDB's delete_collection raises on absent). The path
        must already exist (so the missing-path early-return doesn't mask the case),
        but the named collection must not - exercising the delete-if-exists guard."""
        import os

        storage_path = os.path.join(os.getcwd(), "chroma_persist")

        # Persist a DIFFERENT collection so the storage path exists on disk while the
        # target collection does not - isolating the absent-collection branch.
        VectorDBMemory(collection_name="present_one", storage_path=storage_path)
        assert os.path.exists(storage_path)
        assert VectorDBMemory.collection_exists(storage_path, "never_made") is False

        # Must not raise.
        VectorDBMemory.delete_collection(storage_path, "never_made")

        # Still absent (delete-if-exists left the world unchanged).
        assert VectorDBMemory.collection_exists(storage_path, "never_made") is False


@pytest.mark.usefixtures("isolated_chroma")
class TestClearGuards:
    """clear() promises an empty collection and a valid self.collection afterward.

    It must keep that promise when the collection it is clearing is already gone, and
    when a concurrent clear recreates the name in the window between its own delete
    and create. Both states are reachable: forget_mind deletes a collection out from
    under a still-resident store, and two clears can interleave.
    """

    def test_clear_tolerates_an_already_deleted_collection(self):
        """A store whose collection was deleted underneath it can still clear().

        The load-bearing assertions are the ones after the call: not raising is only
        half the contract, and absorbing the delete without recreating would trade a
        raise for a store whose self.collection points at nothing.
        """
        store = VectorDBMemory(collection_name="orphaned")
        store.add_memory(content="doomed", importance=5.0)

        # Model forget_mind deleting the collection out from under a resident store.
        store.client.delete_collection("orphaned")

        store.clear()

        assert store.collection.count() == 0
        store.add_memory(content="written after clear", importance=5.0)
        assert store.collection.count() == 1

    def test_clear_survives_a_concurrent_recreate_between_delete_and_create(self, monkeypatch):
        """The delete guard alone does not make clear() race-safe: a concurrent clear
        can finish its own delete+create in the window between ours, and then our
        recreate meets a name that already exists.

        The interleaving is forced deterministically by wrapping delete_collection -
        the wrapper performs the real delete and then plays the other thread's
        recreate before returning, which is exactly the state clear() resumes into.
        """
        store = VectorDBMemory(collection_name="raced")
        real_delete = store.client.delete_collection
        interleaved = []

        def delete_then_concurrent_recreate(name):
            real_delete(name)
            if interleaved:
                return
            interleaved.append(name)
            store.client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

        monkeypatch.setattr(store.client, "delete_collection", delete_then_concurrent_recreate)

        store.clear()

        assert interleaved == ["raced"], "the race window was never exercised"
        assert store.collection.count() == 0
        store.add_memory(content="written after the race", importance=5.0)
        assert store.collection.count() == 1


@pytest.mark.usefixtures("isolated_chroma")
class TestWorldEpochStamp:
    """NPC-1432: world_epoch_id stamps prevent stale-memory corruption across
    scenario restarts.

    Every test here constructs its own in-memory stores from scratch — epoch
    validation lives in ``_open_collection``, which fires at construction, so
    the act of creating a second store against the same client/name IS the test.
    """

    def _name(self) -> str:
        return f"epoch_test_{uuid.uuid4().hex[:12]}"

    def test_matching_epoch_reuses_collection(self):
        """Same epoch → memories persist across reopens."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        store.add_memory(content="forged a sword", importance=7.0, timestamp=100)
        assert store.collection.count() == 1

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        assert store2.collection.count() == 1

    def test_mismatched_epoch_discards_stale_memories(self):
        """Different epoch → old memories are gone, collection is empty."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        store.add_memory(content="old world memory", importance=5.0, timestamp=50000)
        assert store.collection.count() == 1

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_B")
        assert store2.collection.count() == 0, "memories from a previous epoch must be discarded"

    def test_epoch_stored_in_collection_metadata(self):
        """The epoch is readable from the collection's metadata."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_X")
        meta = store.collection.metadata or {}
        assert meta.get(WORLD_EPOCH_KEY) == "epoch_X"

    def test_no_epoch_provided_reuses_any_collection(self):
        """A caller without world_epoch_id always reuses (backward compat)."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        store.add_memory(content="from epoch A", importance=5.0)

        store2 = VectorDBMemory(collection_name=name)
        assert store2.collection.count() == 1, (
            "an epoch-unaware caller must not lose existing memories"
        )

    def test_both_no_epoch_reuses_collection(self):
        """Both legacy (no epoch) → memories persist."""
        name = self._name()
        store = VectorDBMemory(collection_name=name)
        store.add_memory(content="legacy memory", importance=5.0)

        store2 = VectorDBMemory(collection_name=name)
        assert store2.collection.count() == 1

    def test_legacy_collection_restamped_on_first_epoch(self):
        """A legacy collection (no epoch) opened with an epoch is restamped:
        data is preserved AND the epoch is now recorded in metadata."""
        name = self._name()
        store = VectorDBMemory(collection_name=name)
        store.add_memory(content="legacy memory", importance=5.0, timestamp=100)
        assert store.collection.count() == 1

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        assert store2.collection.count() == 1, "data must survive restamping"
        meta = store2.collection.metadata or {}
        assert meta.get(WORLD_EPOCH_KEY) == "epoch_A", (
            "the legacy collection must now carry the epoch stamp"
        )

    def test_restamped_collection_then_epoch_change_discards(self):
        """Full lifecycle: legacy → restamp with epoch_A → reopen with epoch_B
        must discard, because the restamp wrote epoch_A into metadata."""
        name = self._name()
        store = VectorDBMemory(collection_name=name)
        store.add_memory(content="legacy memory", importance=5.0)

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        assert store2.collection.count() == 1

        store3 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_B")
        assert store3.collection.count() == 0, (
            "after restamping, an epoch change must discard stale memories"
        )

    def test_epoch_mismatch_then_new_memories_work(self):
        """After an epoch reset, the new collection accepts writes normally."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        store.add_memory(content="old", importance=5.0, timestamp=50000)

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_B")
        assert store2.collection.count() == 0
        store2.add_memory(content="new world memory", importance=8.0, timestamp=10)
        assert store2.collection.count() == 1

    @pytest.mark.asyncio
    async def test_epoch_mismatch_prevents_future_timestamp_corruption(self):
        """The motivating bug: a retained collection from a previous epoch has
        memories with future timestamps relative to the restarted game clock.
        After epoch reset, those memories are gone and cannot corrupt recency."""
        name = self._name()
        store = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        store.add_memory(content="epic battle at the fort", importance=9.0, timestamp=100_000)
        assert store.collection.count() == 1

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_B")
        store2.add_memory(content="woke up in the village", importance=5.0, timestamp=10)

        results = await store2.search(
            VectorDBQuery(query="battle", top_k=5, current_simulation_time=10)
        )
        assert not any("epic battle" in m.content for m in results), (
            "stale memories from a previous epoch must not appear in search"
        )

    def test_empty_legacy_collection_gets_stamped(self):
        """An empty collection without an epoch is deleted and recreated with
        the epoch stamp, not restamped (no data to copy)."""
        name = self._name()
        VectorDBMemory(collection_name=name)

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        meta = store2.collection.metadata or {}
        assert meta.get(WORLD_EPOCH_KEY) == "epoch_A"
        assert store2.collection.count() == 0

    def test_restamp_without_model_key_does_not_stamp_current_model(self):
        """A legacy collection with no EMBEDDING_MODEL_KEY that is restamped
        must not blindly stamp ``self.embedding_model`` onto vectors it didn't
        encode.  The restamp preserves the absence so the model check fires."""
        name = self._name()
        store = VectorDBMemory(collection_name=name)
        store.add_memory(content="old vectors", importance=5.0, timestamp=100)
        client = store.client
        client.delete_collection(name)
        col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
        col.add(ids=["m1"], documents=["old vectors"], embeddings=[[0.1] * 384])

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        meta = store2.collection.metadata or {}
        assert meta.get(EMBEDDING_MODEL_KEY) == store2.embedding_model
        assert store2.collection.count() == 1

    def test_restamp_with_different_model_key_triggers_reembed(self):
        """A legacy collection stamped with a DIFFERENT model that is then
        restamped with an epoch must still fire the model check and re-embed."""
        name = self._name()
        store = VectorDBMemory(collection_name=name)
        store.add_memory(content="old vectors", importance=5.0, timestamp=100)
        client = store.client
        client.delete_collection(name)
        col = client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine", EMBEDDING_MODEL_KEY: "totally-different-model"},
        )
        col.add(ids=["m1"], documents=["old vectors"], embeddings=[[0.1] * 384])

        store2 = VectorDBMemory(collection_name=name, world_epoch_id="epoch_A")
        meta = store2.collection.metadata or {}
        assert meta.get(EMBEDDING_MODEL_KEY) == store2.embedding_model
        assert store2.collection.count() == 1


@pytest.mark.asyncio
class TestHybridBM25Search:
    """Prove that BM25 lexical enrichment retrieves documents that dense-only
    search misses — proper nouns, rare keywords, exact item names."""

    @pytest.fixture
    def memory_store(self):
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        store = VectorDBMemory(collection_name=f"test_hybrid_{uuid.uuid4().hex[:12]}")
        yield store
        SharedSystemClient.clear_system_cache()

    async def test_proper_noun_recall(self, memory_store):
        """A made-up proper noun that dense embeddings subword-split should
        still be retrievable by exact name."""
        memory_store.add_memory(
            content="Met Zarvindel the potion merchant at the eastern bazaar",
            importance=6.0,
            timestamp=100,
        )
        for i in range(30):
            memory_store.add_memory(
                content=f"Walked through the market and bought supplies (trip {i})",
                importance=5.0,
                timestamp=100 + i,
            )

        results = await memory_store.search(
            VectorDBQuery(query="Zarvindel", top_k=3, current_simulation_time=200)
        )
        assert any("Zarvindel" in m.content for m in results), (
            "BM25 should surface the proper noun even when dense search misses it"
        )

    async def test_rare_keyword_recall(self, memory_store):
        """A rare technical keyword buried among semantically-similar memories."""
        memory_store.add_memory(
            content="The adamantium ingot can only be smelted at extremely high temperatures",
            importance=7.0,
            timestamp=100,
        )
        for i in range(30):
            memory_store.add_memory(
                content=f"Smelted iron ore into ingots at the forge (batch {i})",
                importance=5.0,
                timestamp=100 + i,
            )

        results = await memory_store.search(
            VectorDBQuery(query="adamantium", top_k=3, current_simulation_time=200)
        )
        assert any("adamantium" in m.content for m in results), (
            "BM25 should surface the rare keyword"
        )

    async def test_bm25_index_survives_clear(self, memory_store):
        """After clear(), the BM25 index should be empty too."""
        memory_store.add_memory(content="A unique keyword xylophone", importance=5.0)
        memory_store.clear()

        assert memory_store._bm25.doc_count == 0

        memory_store.add_memory(content="Something completely different", importance=5.0)
        results = await memory_store.search(VectorDBQuery(query="xylophone", top_k=5))
        assert not any("xylophone" in m.content for m in results)

    async def test_bm25_index_rebuilt_on_open(self):
        """Reopening a persisted collection should rebuild the BM25 index."""
        import tempfile

        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        name = f"test_rebuild_{uuid.uuid4().hex[:12]}"
        # ignore_cleanup_errors: Windows holds chroma.sqlite3 open after del
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store1 = VectorDBMemory(collection_name=name, storage_path=tmp)
            store1.add_memory(content="Gorblax the warrior was here", importance=5.0)
            del store1

            SharedSystemClient.clear_system_cache()
            store2 = VectorDBMemory(collection_name=name, storage_path=tmp)
            assert store2._bm25.doc_count == 1
            results = store2._bm25.query("Gorblax")
            assert len(results) == 1
        SharedSystemClient.clear_system_cache()

    async def test_bm25_independently_identifies_exact_name(self, memory_store):
        """BM25 independently identifies the exact-name target. Dense embeddings
        also handle rare tokens well, so this test does not claim dense misses
        the target — it proves BM25 is an independent recall path."""
        from unittest.mock import patch

        target_content = "Spoke with Thragnok about the enchanted crystal blade"
        memory_store.add_memory(content=target_content, importance=7.0, timestamp=100)

        distractors = [
            "The crystal formations in the cave were beautiful",
            "A blade of grass swayed in the wind near the river",
            "The enchantment on the ring faded over time",
            "Spoke with the village elder about crop prices",
            "The merchant sold various blades and shields",
        ]
        for i, text in enumerate(distractors):
            memory_store.add_memory(content=text, importance=5.0, timestamp=100 + i)
        for i in range(25):
            memory_store.add_memory(
                content=f"Routine patrol through the village streets (round {i})",
                importance=4.0,
                timestamp=110 + i,
            )

        query = VectorDBQuery(query="Thragnok", top_k=3, current_simulation_time=200)

        # BM25 independently finds the target by exact keyword.
        bm25_hits = memory_store._bm25.query("Thragnok", top_k=3)
        bm25_ids = {doc_id for doc_id, _ in bm25_hits}
        all_ids = memory_store.collection.get()["ids"]
        target_id = None
        for mid in all_ids:
            doc = memory_store.collection.get(ids=[mid], include=["documents"])["documents"][0]
            if "Thragnok" in doc:
                target_id = mid
                break
        assert target_id is not None
        assert target_id in bm25_ids, "BM25 should surface the exact-name target"

        # With BM25 disabled, search still works but loses the BM25 enrichment path.
        with patch.object(memory_store._bm25, "query", return_value=[]):
            await memory_store.search(query)

        # With BM25 enabled, hybrid search includes the target.
        hybrid_results = await memory_store.search(query)
        assert any("Thragnok" in m.content for m in hybrid_results), (
            "Hybrid search should retrieve the exact-name target"
        )

    async def test_bm25_respects_tag_filter(self, memory_store):
        """A BM25 hit without the required tag must NOT appear in results."""
        memory_store.add_memory(
            content="Zarvindel sold a rare potion at the bazaar",
            importance=7.0,
            timestamp=100,
        )
        memory_store.add_memory(
            content="Zarvindel the wizard cast a spell",
            importance=7.0,
            timestamp=100,
            tags=["recipe"],
        )
        for i in range(30):
            memory_store.add_memory(
                content=f"Walked the market streets (trip {i})",
                importance=5.0,
                timestamp=100 + i,
                tags=["recipe"],
            )

        results = await memory_store.search(
            VectorDBQuery(
                query="Zarvindel",
                top_k=5,
                current_simulation_time=200,
                tags=["recipe"],
            )
        )
        for m in results:
            assert "bazaar" not in m.content, "Untagged BM25 hit must not bypass the tag filter"

"""Simple memory store using ChromaDB for vector storage"""

import asyncio
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import chromadb
import numpy as np
import torch
from chromadb.errors import NotFoundError
from pydantic import BaseModel, ConfigDict
from sentence_transformers import SentenceTransformer

from mind.constants import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RECENCY_REINFORCEMENT_ALPHA,
    EMBEDDING_MODEL_PROMPTS,
)
from mind.logging_config import get_logger

from ..id_generator import IdGenerator
from ..working_memory import FormedMemory
from .bm25 import BM25Index
from .models import ImportanceScore, Memory, VectorDBMetadata
from .retrieval import (
    RetrievalContext,
    RetrievalWeights,
    ScoredCandidate,
    candidate_pool_size,
    default_terms,
    rank,
    reinforced_time,
    should_reinforce,
)

logger = get_logger()

# Environment variable controlling the maximum number of encoder replicas per
# (model_name, device) bucket in EmbeddingModelPool. Defaults to 1 so all minds
# in a server process share a single loaded encoder (~1.7 GB) instead of loading
# one copy per mind (~15.8 GB for 9 villagers).
EMBEDDING_POOL_MAX_REPLICAS_ENV = "NPC_EMBEDDING_POOL_MAX_REPLICAS"
EMBEDDING_POOL_SCALE_WAIT_ENV = "NPC_EMBEDDING_POOL_SCALE_WAIT_SECONDS"
DEFAULT_EMBEDDING_POOL_MAX_REPLICAS = 1
DEFAULT_EMBEDDING_POOL_SCALE_WAIT_SECONDS = 0.05

# Intra-op CPU threads torch may use for one encode. Torch's own default is one per
# core, which on a busy machine makes short-text encoding several times SLOWER: every
# parallel region waits for its last thread to be scheduled (CE05 benchmark, 14 threads
# under load: MiniLM 14 ms -> 532 ms, EmbeddingGemma 2 401 ms -> 1509 ms).
EMBEDDING_THREADS_ENV = "MIND_EMBEDDING_THREADS"
DEFAULT_EMBEDDING_THREADS = 2
# Standard thread-count variables torch already honours. If the user set one, the
# built-in default stays out of the way; an explicit MIND_EMBEDDING_THREADS still wins.
_TORCH_THREAD_ENVS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass
class _EncoderReplica:
    """One loaded encoder instance and its exclusive encode lock."""

    encoder: Any
    lock: threading.Lock = field(default_factory=threading.Lock)
    busy: bool = False


@dataclass
class _ModelBucket:
    """Pool state for a single (model_name, device) key."""

    factory_identity: Any
    condition: threading.Condition = field(default_factory=threading.Condition)
    replicas: list[_EncoderReplica] = field(default_factory=list)
    pending_spawns: int = 0
    next_index: int = 0


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        logger.warning(f"Invalid {name}={raw!r}; falling back to {default}")
        return default
    return max(1, parsed)


def _parse_non_negative_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        logger.warning(f"Invalid {name}={raw!r}; falling back to {default}")
        return default
    return max(0.0, parsed)


def _embedding_thread_cap() -> int | None:
    """Threads to cap torch at, or None to leave the user's own torch settings alone."""
    if not os.environ.get(EMBEDDING_THREADS_ENV) and any(
        os.environ.get(name) for name in _TORCH_THREAD_ENVS
    ):
        return None
    return _parse_positive_int_env(EMBEDDING_THREADS_ENV, DEFAULT_EMBEDDING_THREADS)


def _apply_embedding_thread_cap() -> None:
    """Cap torch's intra-op threads for the CALLING thread.

    Must run on the thread that encodes, not once at import: OpenMP keeps the limit per
    thread, so a worker thread starts at one-per-core again even though
    torch.get_num_threads() there already reports the capped value.
    """
    cap = _embedding_thread_cap()
    if cap is not None:
        torch.set_num_threads(cap)


class EmbeddingModelPool:
    """Thread-safe, demand-scaled pool of SentenceTransformer encoders.

    Keyed by ``(model_name, device)``. Defaults to a single shared replica per
    model (``NPC_EMBEDDING_POOL_MAX_REPLICAS=1``) with per-replica locking
    around ``.encode()`` calls. When ``max_replicas > 1`` and all loaded
    replicas stay busy beyond ``scale_wait_threshold_s``, a new replica is
    spawned on demand up to ``max_replicas``.
    """

    def __init__(
        self,
        *,
        max_replicas: int | None = None,
        scale_wait_threshold_s: float | None = None,
        factory: Callable[[str, str | None], Any] | None = None,
    ) -> None:
        if max_replicas is not None and max_replicas < 1:
            raise ValueError(f"max_replicas must be >= 1 (got {max_replicas})")
        if scale_wait_threshold_s is not None and scale_wait_threshold_s < 0.0:
            raise ValueError(
                f"scale_wait_threshold_s must be >= 0.0 (got {scale_wait_threshold_s})"
            )
        self._max_replicas = max_replicas
        self._scale_wait_threshold_s = scale_wait_threshold_s
        self._factory = factory
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, str | None], _ModelBucket] = {}

    def _effective_max_replicas(self) -> int:
        if self._max_replicas is not None:
            return self._max_replicas
        return _parse_positive_int_env(
            EMBEDDING_POOL_MAX_REPLICAS_ENV, DEFAULT_EMBEDDING_POOL_MAX_REPLICAS
        )

    def _effective_scale_wait_s(self) -> float:
        if self._scale_wait_threshold_s is not None:
            return self._scale_wait_threshold_s
        return _parse_non_negative_float_env(
            EMBEDDING_POOL_SCALE_WAIT_ENV, DEFAULT_EMBEDDING_POOL_SCALE_WAIT_SECONDS
        )

    def _build_encoder(self, model_name: str, device: str | None) -> Any:
        if self._factory is not None:
            return self._factory(model_name, device)
        if device is None:
            return SentenceTransformer(model_name)
        return SentenceTransformer(model_name, device=device)

    def _get_or_create_bucket(self, model_name: str, device: str | None) -> _ModelBucket:
        key = (model_name, device)
        factory_id = self._factory if self._factory is not None else SentenceTransformer
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None or (
                self._factory is None and bucket.factory_identity is not factory_id
            ):
                bucket = _ModelBucket(factory_identity=factory_id)
                self._buckets[key] = bucket
            return bucket

    def _spawn_replica(
        self, bucket: _ModelBucket, model_name: str, device: str | None, *, claim: bool
    ) -> _EncoderReplica:
        """Build one encoder outside the bucket lock and register it."""
        try:
            encoder = self._build_encoder(model_name, device)
        except BaseException:
            with bucket.condition:
                bucket.pending_spawns -= 1
                bucket.condition.notify_all()
            raise

        replica = _EncoderReplica(encoder=encoder, busy=claim)
        with bucket.condition:
            bucket.replicas.append(replica)
            bucket.pending_spawns -= 1
            bucket.condition.notify_all()
        return replica

    def get_encoder(self, model_name: str, device: str | None = None) -> Any:
        """Ensure at least one replica is loaded for ``(model_name, device)`` and return it.

        Load/inspection handle only (e.g. ``get_embedding_dimension()`` or identity
        checks): callers must NOT invoke ``.encode()`` directly on the returned
        object, which would bypass the per-replica lock. Use :meth:`encode` or
        :meth:`checkout` for all encoding.
        """
        bucket = self._get_or_create_bucket(model_name, device)
        should_spawn = False
        with bucket.condition:
            while not bucket.replicas:
                if bucket.pending_spawns == 0:
                    bucket.pending_spawns += 1
                    should_spawn = True
                    break
                bucket.condition.wait()
            if not should_spawn:
                return bucket.replicas[0].encoder

        replica = self._spawn_replica(bucket, model_name, device, claim=False)
        return replica.encoder

    @contextmanager
    def checkout(self, model_name: str, device: str | None = None) -> Iterator[Any]:
        """Acquire exclusive access to a pooled encoder replica."""
        bucket = self._get_or_create_bucket(model_name, device)
        replica: _EncoderReplica | None = None
        should_spawn = False
        wait_start: float | None = None

        with bucket.condition:
            while True:
                count = len(bucket.replicas)
                for offset in range(count):
                    idx = (bucket.next_index + offset) % count
                    candidate = bucket.replicas[idx]
                    if not candidate.busy:
                        candidate.busy = True
                        bucket.next_index = (idx + 1) % count
                        replica = candidate
                        break
                if replica is not None:
                    break

                max_replicas = self._effective_max_replicas()
                total_planned = count + bucket.pending_spawns
                if count == 0 and bucket.pending_spawns == 0:
                    bucket.pending_spawns += 1
                    should_spawn = True
                    break

                if total_planned < max_replicas:
                    threshold = self._effective_scale_wait_s()
                    if wait_start is None:
                        wait_start = time.monotonic()
                    remaining = threshold - (time.monotonic() - wait_start)
                    if remaining > 0.0:
                        bucket.condition.wait(timeout=remaining)
                        continue
                    bucket.pending_spawns += 1
                    should_spawn = True
                    break

                bucket.condition.wait()

        if should_spawn:
            replica = self._spawn_replica(bucket, model_name, device, claim=True)

        assert replica is not None
        with replica.lock:
            try:
                yield replica.encoder
            finally:
                with bucket.condition:
                    replica.busy = False
                    bucket.condition.notify_all()

    def encode(
        self,
        model_name: str,
        texts: str | list[str],
        *,
        device: str | None = None,
        prompt: str | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode text(s) using a locked pooled replica."""
        _apply_embedding_thread_cap()
        with self.checkout(model_name, device=device) as encoder:
            if prompt is None:
                return encoder.encode(texts, show_progress_bar=show_progress_bar)
            return encoder.encode(texts, prompt=prompt, show_progress_bar=show_progress_bar)

    def replica_count(self, model_name: str, device: str | None = None) -> int:
        """Number of currently loaded replicas for ``(model_name, device)``."""
        with self._lock:
            bucket = self._buckets.get((model_name, device))
        if bucket is None:
            return 0
        with bucket.condition:
            return len(bucket.replicas)

    def clear(self) -> None:
        """Drop all cached encoder buckets (primarily for test isolation)."""
        with self._lock:
            self._buckets.clear()


# Process-wide default encoder pool shared across all VectorDBMemory instances.
DEFAULT_EMBEDDING_POOL = EmbeddingModelPool()


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance ``1 - cos_sim`` in ``[0, 2]``, matching ChromaDB's cosine space."""
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    cos_sim = float(np.dot(a, b) / (norm_a * norm_b))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return 1.0 - cos_sim


# Collection-metadata key recording which embedding model wrote a collection's vectors.
# ChromaDB fixes a collection's vector width at its first write and cannot change a
# collection's metadata afterwards (even re-sending hnsw:space is refused), so the stamp
# can only be applied when a collection is CREATED - which is why a collection that lacks
# it is rebuilt rather than stamped in place.
EMBEDDING_MODEL_KEY = "embedding_model"

# Collection-metadata key recording which world epoch wrote a collection. A new
# world/scenario run (or a restart that resets the game clock) mints a fresh epoch id
# so stale memories with future timestamps never corrupt recency/EMA decay.
WORLD_EPOCH_KEY = "world_epoch_id"

# Suffix of the staging collection a re-embed or re-stamp builds beside the live one.
# Chroma's collection names allow it, and it sorts beside its source in a listing.
REEMBED_SUFFIX = "__reembed"

# Rows read from the old collection, embedded, and written to the new one per round trip.
REEMBED_BATCH_SIZE = 64


def _delete_collection_if_exists(client: chromadb.ClientAPI, collection_name: str) -> None:
    """Delete a collection, treating "already gone" as success.

    ChromaDB's delete_collection raises on a missing collection rather than
    no-op'ing, so every caller wanting delete-if-exists has to absorb that raise.
    Absorbing it directly is safe because delete_collection signals this condition
    with a precise NotFoundError. Prefer this shape over a get_collection probe
    followed by an unguarded delete - the probe leaves a window in which a concurrent
    deleter can win the race, so the delete raises anyway and the idempotence the
    probe was meant to buy does not hold.
    """
    try:
        client.delete_collection(collection_name)
    except NotFoundError:
        pass


class VectorDBQuery(BaseModel):
    """Query parameters for vector database search

    Rejects unknown fields. Pydantic's default is extra='ignore', which makes a
    misspelled or not-yet-supported filter silently vanish: the search then runs
    unfiltered and returns a full, plausible-looking result set that the caller
    reads as filtered. A dropped filter is a wrong answer, not a missing one, so
    it must fail at construction rather than degrade into unfiltered data.
    """

    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: int = 5

    # Per-query weight override. None uses the module defaults (Park's 1/1/1).
    # This replaces the previous importance_weight/recency_weight pair, which
    # expressed relevance only implicitly and could drive it negative; those
    # fields are removed rather than deprecated, and extra="forbid" above means
    # any straggler fails at construction instead of silently reverting.
    weights: RetrievalWeights | None = None

    current_simulation_time: int | None = None

    # The place the NPC is standing in RIGHT NOW, for SpatialTerm. None means
    # "the NPC knows no place here", which is an abstention rather than a filter:
    # nothing is excluded from the pool by it, the spatial dimension simply has
    # nothing to say. Not a tags-style filter - see SpatialTerm.
    current_zone_id: str | None = None

    # Where the NPC is standing, in grid cells, for SpatialTerm's distance
    # grading. Like current_zone_id this filters nothing - it only lets the
    # spatial dimension say "nearer" rather than only "same place or not".
    current_position: tuple[int, int] | None = None

    # Filter to memories with ANY of these tags. Storage layer only: nothing in the
    # cognitive pipeline sets this yet, and no node passes tags to add_memory, so
    # every stored memory is currently untagged. Producer/consumer wiring is NPC-1013.
    tags: list[str] | None = None


class ChromaQueryResult(BaseModel):
    """Wrapper for ChromaDB query results with cleaner access"""

    ids: list[list[str]]
    documents: list[list[str]]

    # Entries are None for rows stored with no metadata at all. ChromaDB refuses
    # to write an empty metadata dict, so a memory whose every field is unset
    # (never rated, never timestamped, untagged) is written without metadata and
    # reads back as None here - which is a faithful round-trip of "nothing was
    # recorded", not a loss.
    metadatas: list[list[dict | None]]

    distances: list[list[float]] | None = None

    @property
    def first_query_ids(self) -> list[str]:
        """Get IDs from first query result"""
        return self.ids[0] if self.ids else []

    @property
    def first_query_documents(self) -> list[str]:
        """Get documents from first query result"""
        return self.documents[0] if self.documents else []

    @property
    def first_query_metadatas(self) -> list[dict | None]:
        """Get metadatas from first query result"""
        return self.metadatas[0] if self.metadatas else []

    @property
    def first_query_distances(self) -> list[float | None]:
        """Get cosine distances from first query result, or Nones when absent"""
        if self.distances and self.distances[0]:
            return list(self.distances[0])
        return [None] * len(self.first_query_ids)

    def iter_first_query(self):
        """Iterate over (id, document, metadata, distance) tuples for first query"""
        return zip(
            self.first_query_ids,
            self.first_query_documents,
            self.first_query_metadatas,
            self.first_query_distances,
        )


class VectorDBMemory:
    """Vector-based memory storage using ChromaDB - a configurable component for memory systems

    This is a modular building block that can be used by task-specific memory systems
    (e.g., episodic memory, semantic memory). It handles vector embeddings, similarity
    search, and metadata storage.
    """

    def __init__(
        self,
        collection_name: str = "memories",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        storage_path: str | None = None,
        recency_reinforcement_alpha: float = DEFAULT_RECENCY_REINFORCEMENT_ALPHA,
        *,
        device: str | None = None,
        embedding_pool: EmbeddingModelPool | None = None,
        world_epoch_id: str | None = None,
    ):
        """Initialize vector database memory component

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: SentenceTransformer model name for embeddings
            storage_path: Directory path for persistent storage (None = in-memory only)
            recency_reinforcement_alpha: How strongly one retrieval pulls a
                memory's recency anchor toward the present. 1.0 reproduces
                Park's decay-from-last-retrieval exactly; 0.0 reproduces
                decay-from-creation exactly. See
                DEFAULT_RECENCY_REINFORCEMENT_ALPHA.
            device: Optional torch device passed to the shared EmbeddingModelPool.
            embedding_pool: Optional pool override (defaults to DEFAULT_EMBEDDING_POOL).
            world_epoch_id: Opaque id for the current world/scenario epoch. When
                provided, opening a collection stamped with a different epoch
                discards the stale memories instead of inheriting them.
        """
        if not 0.0 <= recency_reinforcement_alpha <= 1.0:
            raise ValueError(
                "recency_reinforcement_alpha must lie in [0, 1] "
                f"(got {recency_reinforcement_alpha}); outside it, retrieval would push a "
                "memory's anchor past the present or backwards past its own creation"
            )
        self.recency_reinforcement_alpha = recency_reinforcement_alpha
        self.world_epoch_id = world_epoch_id

        # Initialize shared embedding model from pool. `self.encoder` is kept for
        # inspection (e.g. embedding dimension) and test identity checks only;
        # all encoding MUST go through `self._encode(...)` so the pool lock is held.
        self.embedding_model = embedding_model
        self.device = device
        self._embedding_pool = embedding_pool or DEFAULT_EMBEDDING_POOL
        self.encoder = self._embedding_pool.get_encoder(embedding_model, device=device)
        self._prompt = EMBEDDING_MODEL_PROMPTS.get(embedding_model)

        # Initialize ChromaDB with telemetry disabled
        settings = chromadb.Settings(anonymized_telemetry=False, allow_reset=True)

        if storage_path:
            self.client = chromadb.PersistentClient(path=storage_path, settings=settings)
        else:
            self.client = chromadb.EphemeralClient(settings=settings)

        # Get or create the collection, re-embedding it first when another model wrote it
        self.collection = self._open_collection(collection_name)

        # In-memory lexical index rebuilt from the collection's stored documents.
        self._bm25 = BM25Index()
        self._rebuild_bm25()

    def _collection_metadata(self) -> dict[str, str]:
        """Metadata a collection is created with: cosine space, writing model, and epoch."""
        meta: dict[str, str] = {"hnsw:space": "cosine", EMBEDDING_MODEL_KEY: self.embedding_model}
        if self.world_epoch_id is not None:
            meta[WORLD_EPOCH_KEY] = self.world_epoch_id
        return meta

    def _rebuild_bm25(self) -> None:
        """Populate the BM25 index from all documents currently in the collection."""
        total = self.collection.count()
        if total == 0:
            return
        offset = 0
        docs: list[tuple[str, str]] = []
        while offset < total:
            page = self.collection.get(
                limit=REEMBED_BATCH_SIZE, offset=offset, include=["documents"]
            )
            ids = page["ids"]
            if not ids:
                break
            for doc_id, doc in zip(ids, page["documents"], strict=True):
                if doc is not None:
                    docs.append((doc_id, doc))
            offset += len(ids)
        self._bm25.build(docs)

    def _encode(self, texts: str | list[str]) -> np.ndarray:
        """Embed one text or a list of them, applying the model's task prefix if it has one.

        Every embedding this store writes or queries goes through here, so a stored
        vector and a query vector can never disagree about the prefix, and concurrent
        calls serialize safely through the shared EmbeddingModelPool.

        Blocks for the encode and any wait for a replica, so async code must run it in
        a worker thread.
        """
        return self._embedding_pool.encode(
            self.embedding_model,
            texts,
            device=self.device,
            prompt=self._prompt,
            show_progress_bar=False,
        )

    def _encode_for_search(
        self, query_text: str, daily_memories: Sequence[FormedMemory]
    ) -> np.ndarray:
        """Embed a query, and cache vectors for any same-day memories lacking one."""
        query_vec = np.asarray(self._encode(query_text), dtype=np.float32)
        for daily in daily_memories:
            if daily.cached_embedding(self.embedding_model) is None:
                vector = np.asarray(self._encode(daily.content), dtype=np.float32)
                daily.set_embedding(self.embedding_model, vector.tolist())
        return query_vec

    def _open_collection(self, collection_name: str):
        """Open the named collection, validating epoch and embedding-model stamps.

        **Epoch check** (only when ``self.world_epoch_id`` is active):

        A collection stamped with a different ``world_epoch_id`` contains memories
        from another world/scenario run — timestamps that are in this run's future
        would corrupt recency decay and EMA reinforcement.  The mismatch cases:

        +----------------+------------+------------------------------------------+
        | stored epoch   | new epoch  | action                                   |
        +----------------+------------+------------------------------------------+
        | None           | None       | reuse (both sides legacy)                |
        | None           | "abc"      | restamp — copy data to a new collection   |
        |                |            | carrying the epoch (backward-safe adopt)  |
        | "abc"          | None       | reuse (caller is epoch-unaware)           |
        | "abc"          | "abc"      | reuse (match)                            |
        | "abc"          | "xyz"      | reset — discard stale memories            |
        +----------------+------------+------------------------------------------+

        The epoch check runs BEFORE the embedding-model check: a mismatched epoch
        discards all data, making a model rebuild pointless.

        **Embedding-model check** (unchanged):

        A collection is only usable if the model that wrote its vectors is the one
        that will embed the queries. A non-empty collection whose stamp is absent
        or names another model is rebuilt from its stored documents via
        ``self._encode()``.
        """
        staging_name = f"{collection_name}{REEMBED_SUFFIX}"
        existing = {c.name for c in self.client.list_collections()}

        if collection_name not in existing and staging_name in existing:
            # A previous rebuild finished writing the staging collection, dropped the
            # old one, and died before the rename. Staging is only ever promoted after
            # it holds every row, so it is complete and finishing the rename is the
            # whole recovery.
            logger.warning(
                f"Recovering memory collection '{collection_name}': finishing an interrupted "
                f"re-embed by promoting '{staging_name}'"
            )
            self.client.get_collection(staging_name).modify(name=collection_name)
            existing = {c.name for c in self.client.list_collections()}

        if collection_name not in existing:
            # get_or_create rather than create: two stores opening one new name at once
            # must both get a collection, as they did before the stamp existed.
            return self.client.get_or_create_collection(
                name=collection_name, metadata=self._collection_metadata()
            )

        collection = self.client.get_collection(collection_name)
        metadata = collection.metadata or {}

        # --- Epoch validation ---------------------------------------------------
        if self.world_epoch_id is not None:
            stored_epoch = metadata.get(WORLD_EPOCH_KEY)
            if stored_epoch is not None and stored_epoch != self.world_epoch_id:
                count = collection.count()
                logger.warning(
                    f"Epoch mismatch for collection '{collection_name}': "
                    f"stored={stored_epoch!r}, current={self.world_epoch_id!r}. "
                    f"Discarding {count} stale memories from previous epoch."
                )
                self.client.delete_collection(collection_name)
                _delete_collection_if_exists(self.client, staging_name)
                return self.client.create_collection(
                    name=collection_name, metadata=self._collection_metadata()
                )

            if stored_epoch is None:
                legacy_count = collection.count()
                if legacy_count > 0:
                    collection = self._restamp_collection(collection)
                    metadata = collection.metadata or {}
                    # Fall through to the embedding-model check below so a
                    # restamp that preserved the wrong (or absent) model stamp
                    # still triggers a re-embed.
                else:
                    # Nothing to carry over, only a stamp to apply — and a stamp
                    # can only be applied at creation.
                    self.client.delete_collection(collection_name)
                    return self.client.create_collection(
                        name=collection_name, metadata=self._collection_metadata()
                    )

        # --- Embedding-model validation -----------------------------------------
        written_by = metadata.get(EMBEDDING_MODEL_KEY)
        if written_by == self.embedding_model:
            return collection

        if collection.count() == 0:
            self.client.delete_collection(collection_name)
            return self.client.create_collection(
                name=collection_name, metadata=self._collection_metadata()
            )

        return self._reembed_collection(collection, written_by)

    def _restamp_collection(self, collection):
        """Copy a legacy collection (no epoch stamp) to a new one carrying the epoch.

        Preserves all data — ids, documents, metadatas, AND embeddings — so no
        re-encoding is needed. Uses the same staging-then-swap pattern as
        ``_reembed_collection`` for crash safety.

        The staging collection's metadata is built from scratch (cosine space +
        epoch) with the stored embedding model carried only when present, so an
        unstamped collection stays unstamped. ``_open_collection`` falls through
        to the embedding-model check after restamp, which triggers a re-embed
        when the models disagree.
        """
        name = collection.name
        staging_name = f"{name}{REEMBED_SUFFIX}"
        total = collection.count()
        started = time.monotonic()
        logger.info(
            f"Restamping memory collection '{name}' ({total} memories) "
            f"with world_epoch_id={self.world_epoch_id!r}"
        )

        stored_metadata = collection.metadata or {}
        written_by = stored_metadata.get(EMBEDDING_MODEL_KEY)
        staging_meta: dict[str, str] = {"hnsw:space": "cosine"}
        if self.world_epoch_id is not None:
            staging_meta[WORLD_EPOCH_KEY] = self.world_epoch_id
        if written_by is not None:
            staging_meta[EMBEDDING_MODEL_KEY] = written_by

        _delete_collection_if_exists(self.client, staging_name)
        staging = self.client.create_collection(name=staging_name, metadata=staging_meta)
        try:
            copied = 0
            while copied < total:
                page = collection.get(
                    limit=REEMBED_BATCH_SIZE,
                    offset=copied,
                    include=["documents", "metadatas", "embeddings"],
                )
                ids = page["ids"]
                if not ids:
                    break
                self._add_rows(
                    staging, ids, page["embeddings"], page["documents"], page["metadatas"]
                )
                copied += len(ids)

            if staging.count() != total:
                raise RuntimeError(
                    f"Restamping collection '{name}' wrote {staging.count()} of {total} "
                    "memories. The collection was left unchanged."
                )
        except Exception:
            _delete_collection_if_exists(self.client, staging_name)
            raise

        self.client.delete_collection(name)
        staging.modify(name=name)
        logger.info(
            f"Restamped memory collection '{name}': {total} memories in "
            f"{time.monotonic() - started:.1f}s"
        )
        return staging

    def _reembed_collection(self, collection, written_by: str | None):
        """Rebuild `collection` via self._encode() and return the replacement.

        Built beside the original and swapped in only once it holds every row, so a
        failure at any point before the swap leaves the original untouched and a failure
        during the swap is recovered by _open_collection. A document that cannot be
        re-embedded (no stored text) aborts the whole rebuild loudly: dropping the row
        would be silent memory loss, and keeping its old vector would be exactly the
        mixed-model state this exists to prevent.
        """
        name = collection.name
        staging_name = f"{name}{REEMBED_SUFFIX}"
        total = collection.count()
        started = time.monotonic()
        logger.warning(
            f"Re-embedding memory collection '{name}' ({total} memories): written by "
            f"{written_by or 'an unrecorded model'}, opened with {self.embedding_model}"
        )

        # A staging collection that coexists with the original is a rebuild that died
        # before completing: partial, so discarded rather than resumed.
        _delete_collection_if_exists(self.client, staging_name)
        staging = self.client.create_collection(
            name=staging_name, metadata=self._collection_metadata()
        )
        try:
            copied = 0
            while copied < total:
                page = collection.get(
                    limit=REEMBED_BATCH_SIZE,
                    offset=copied,
                    include=["documents", "metadatas"],
                )
                ids = page["ids"]
                if not ids:
                    break
                documents = page["documents"]
                for row_id, document in zip(ids, documents, strict=True):
                    if document is None:
                        raise RuntimeError(
                            f"Cannot re-embed memory '{row_id}' in collection '{name}': "
                            "it has no stored document. The collection was left unchanged."
                        )
                vectors = self._encode(list(documents)).tolist()
                self._add_rows(staging, ids, vectors, documents, page["metadatas"])
                copied += len(ids)

            if staging.count() != total:
                raise RuntimeError(
                    f"Re-embedding collection '{name}' wrote {staging.count()} of {total} "
                    "memories. The collection was left unchanged."
                )
        except Exception:
            _delete_collection_if_exists(self.client, staging_name)
            raise

        self.client.delete_collection(name)
        staging.modify(name=name)
        logger.warning(
            f"Re-embedded memory collection '{name}': {total} memories in "
            f"{time.monotonic() - started:.1f}s"
        )
        return staging

    @staticmethod
    def _add_rows(collection, ids, vectors, documents, metadatas) -> None:
        """Add rows, keeping the ones stored without metadata free of it.

        ChromaDB reads a metadata-less row back as None and refuses an empty dict, so a
        batch is split on that rather than coerced; see add_memory for why metadatas
        must never be passed as None for a row that has some.
        """
        with_meta = [i for i, m in enumerate(metadatas) if m]
        without_meta = [i for i, m in enumerate(metadatas) if not m]
        if with_meta:
            collection.add(
                ids=[ids[i] for i in with_meta],
                embeddings=[vectors[i] for i in with_meta],
                documents=[documents[i] for i in with_meta],
                metadatas=[metadatas[i] for i in with_meta],
            )
        if without_meta:
            collection.add(
                ids=[ids[i] for i in without_meta],
                embeddings=[vectors[i] for i in without_meta],
                documents=[documents[i] for i in without_meta],
            )

    @staticmethod
    def collection_exists(storage_path: str, collection_name: str) -> bool:
        """Check whether a persisted collection exists without creating it.

        Opens a PersistentClient at storage_path and probes for the collection via
        get_collection, which raises NotFoundError when absent. Unlike the
        constructor (which uses get_or_create_collection), this is strictly
        read-only: it never creates the collection as a side effect, so it's safe
        for relink to decide whether retained memory survived a release.

        Args:
            storage_path: Directory path for persistent storage
            collection_name: Name of the ChromaDB collection to probe

        Returns:
            True if the collection exists, False otherwise
        """
        # PersistentClient(path=...) creates the directory if it's absent, so probing
        # a never-persisted path would leave an empty DB dir on disk. Short-circuit
        # before constructing the client to keep this probe truly read-only.
        if not storage_path or not os.path.exists(storage_path):
            return False

        settings = chromadb.Settings(anonymized_telemetry=False, allow_reset=True)
        client = chromadb.PersistentClient(path=storage_path, settings=settings)
        try:
            client.get_collection(name=collection_name)
            return True
        except NotFoundError:
            pass
        # An interrupted re-embed leaves the full rebuilt collection under the staging
        # name; opening the store promotes it, so the memories do survive.
        try:
            client.get_collection(name=f"{collection_name}{REEMBED_SUFFIX}")
            return True
        except NotFoundError:
            return False

    @staticmethod
    def delete_collection(storage_path: str, collection_name: str) -> None:
        """Delete a persisted collection without instantiating a full store.

        Mirrors collection_exists: opens a bare PersistentClient and deletes the
        named collection directly. Unlike constructing VectorDBMemory(...) to call
        .clear(), this loads no SentenceTransformer encoder and never calls
        get_or_create_collection (which would recreate the very collection we're
        about to delete). Use this for the non-resident forget path, where no live
        store exists.

        Idempotent (delete-if-exists): safe to call whether or not the path or the
        collection exists. A never-persisted path is a no-op, and an absent
        collection is a no-op too - see _delete_collection_if_exists for why the
        raise is absorbed rather than probed for.

        Args:
            storage_path: Directory path for persistent storage
            collection_name: Name of the ChromaDB collection to delete
        """
        if not storage_path or not os.path.exists(storage_path):
            return

        settings = chromadb.Settings(anonymized_telemetry=False, allow_reset=True)
        client = chromadb.PersistentClient(path=storage_path, settings=settings)
        _delete_collection_if_exists(client, collection_name)
        _delete_collection_if_exists(client, f"{collection_name}{REEMBED_SUFFIX}")

    def add_memory(
        self,
        content: str,
        importance: ImportanceScore | None = None,
        timestamp: int | None = None,
        location: tuple[int, int] | None = None,
        zone_id: str | None = None,
        tags: list[str] | None = None,
        subject_ids: list[str] | None = None,
        memory_id: str | None = None,
    ) -> Memory:
        """Add a memory to the store

        Args:
            content: Memory content text
            importance: Poignancy on the 1-10 rubric, from the LLM that formed
                the memory. None means never rated - a caller with no rating must
                pass None rather than inventing one, because the retrieval
                scorer abstains on None and cannot tell an invented midpoint
                from a real rating.
            timestamp: Elapsed game minutes
                (SimulationTime.get_elapsed_game_minutes). None means unknown;
                do not substitute 0, which is a valid reading.
            location: Grid coordinates (x, y)
            zone_id: The place the memory was FORMED in, as a simulation zone
                id. None means unplaced - formed outside any zone, or on ground
                the NPC knew no place for - and SpatialTerm abstains on it. Pass
                None rather than "" or a sentinel id; the key is dropped from the
                stored metadata entirely so the absence survives a round trip.
            tags: Categorical tags for filtering
            subject_ids: Entities this memory is about. Reserved for NPC-401 /
                NPC-411; no production caller sets it yet.
            memory_id: Optional stable identifier to preserve across
                same-day retrieval and consolidation (defaults to a fresh ID).
        """
        tag_list = tags or []
        subject_id_list = subject_ids or []

        # Generate memory ID unless the caller supplied a stable one (e.g. consolidation)
        memory_id = memory_id or IdGenerator.generate_memory_id()

        # Create memory object
        memory = Memory(
            id=memory_id,
            content=content,
            timestamp=timestamp,
            importance=importance,
            location=location,
            zone_id=zone_id,
            tags=tag_list,
        )

        # Generate embedding
        embedding = self._encode(content).tolist()
        memory.embedding = embedding

        metadata = VectorDBMetadata(
            importance=importance,
            timestamp=timestamp,
            location_x=location[0] if location else None,
            location_y=location[1] if location else None,
            zone_id=zone_id,
            tags=tag_list,
            subject_ids=subject_id_list,
            # The EMA is seeded at creation; retrieval pulls it toward the
            # present from there.
            effective_time=timestamp,
            last_accessed=timestamp,
        )

        # Store in ChromaDB (empty arrays not allowed in metadata, so exclude them)
        metadata_dict = metadata.model_dump(exclude_none=True)
        if not metadata_dict.get("tags"):
            metadata_dict.pop("tags", None)
        if not metadata_dict.get("subject_ids"):
            metadata_dict.pop("subject_ids", None)

        # VectorDBMetadata.schema_version is non-optional, so exclude_none always
        # leaves at least one key. That is what keeps this dict non-empty, and it
        # must stay that way: ChromaDB rejects an empty metadata dict, and
        # passing metadatas=None instead makes the row read back carrying a
        # deleted row's metadata. See VectorDBMetadata.schema_version.
        if not metadata_dict:
            raise ValueError(
                f"refusing to write memory {memory_id} with empty metadata - "
                "ChromaDB would return another row's metadata for it"
            )

        self.collection.add(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[metadata_dict],
        )
        self._bm25.add(memory_id, content)

        return memory

    async def search(
        self,
        query: VectorDBQuery,
        daily_memories: Sequence[FormedMemory] | None = None,
    ) -> list[Memory]:
        """Search consolidated memories and optional unconsolidated same-day memories.

        All encoding happens up front in one worker thread, so a slow or contended
        encoder never blocks the event loop other minds share. Everything after it runs
        without awaiting, so no other task can change the store between reading the
        candidates and reinforcing them.
        """
        # Same-day FormedMemory items carry no tags, so a tag-filtered query only
        # matches tagged rows in ChromaDB.
        unconsolidated = list(daily_memories) if daily_memories and not query.tags else []

        if not unconsolidated and self.collection.count() == 0:
            return []

        query_vec = await asyncio.to_thread(self._encode_for_search, query.query, unconsolidated)
        query_embedding = query_vec.tolist()
        # Counted after the await: the store may have changed while encoding.
        collection_count = self.collection.count()

        candidates: list[ScoredCandidate] = []
        persisted_ids: set[str] = set()

        # Build tag filter once, shared by both dense and BM25 paths.
        where_clause = None
        if query.tags:
            if len(query.tags) == 1:
                where_clause = {"tags": {"$contains": query.tags[0]}}
            else:
                where_clause = {"$or": [{"tags": {"$contains": t}} for t in query.tags]}

        if collection_count > 0:
            # Over-fetch by cosine, then score the pool. Fetching exactly top_k would
            # make the weighted score a reranker over the cosine top-k - see
            # retrieval.candidate_pool_size for why that is not a retrieval formula.
            raw_results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=candidate_pool_size(query.top_k, collection_count),
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )

            # Parse into typed model
            results = ChromaQueryResult(**raw_results)

            for memory_id, content, metadata_dict, distance in results.iter_first_query():
                persisted_ids.add(memory_id)
                candidates.append(
                    ScoredCandidate(
                        memory_id=memory_id,
                        content=content,
                        # None means the row was stored with no metadata at all; that is
                        # an all-unset record, not a parse failure.
                        metadata=VectorDBMetadata.model_validate(metadata_dict or {}),
                        distance=distance,
                    )
                )

        # BM25 lexical enrichment: surface proper nouns and keywords that
        # dense retrieval may miss, then merge into the same candidate pool.
        # BM25 scores are not carried forward — novel hits compete on the
        # same Park scoring terms (relevance/importance/recency/spatial) as
        # every other candidate. An exact-name hit with a poor cosine distance
        # can therefore lose to a high-importance recent distractor.
        if collection_count > 0:
            bm25_pool = candidate_pool_size(query.top_k, collection_count)
            bm25_hits = self._bm25.query(query.query, top_k=bm25_pool)
            novel_ids = [doc_id for doc_id, _ in bm25_hits if doc_id not in persisted_ids]
            if novel_ids:
                fetched = self.collection.get(
                    ids=novel_ids,
                    where=where_clause,
                    include=["documents", "metadatas", "embeddings"],
                )
                for fid, fdoc, fmeta, femb in zip(
                    fetched["ids"],
                    fetched["documents"],
                    fetched["metadatas"],
                    fetched["embeddings"],
                    strict=True,
                ):
                    persisted_ids.add(fid)
                    dist = (
                        _cosine_distance(query_vec, np.asarray(femb, dtype=np.float32))
                        if femb is not None
                        else None
                    )
                    candidates.append(
                        ScoredCandidate(
                            memory_id=fid,
                            content=fdoc,
                            metadata=VectorDBMetadata.model_validate(fmeta or {}),
                            distance=dist,
                        )
                    )

        if unconsolidated:
            seen_daily_ids: set[str] = set()
            for daily in unconsolidated:
                # Deduplicate by stable memory ID (carried through consolidation)
                # rather than content so a new same-day memory that shares wording
                # with an older persisted memory from another time/place is not hidden.
                daily_id = daily.same_day_id
                if daily_id in persisted_ids or daily_id in seen_daily_ids:
                    continue
                seen_daily_ids.add(daily_id)

                daily_vec = np.asarray(
                    daily.cached_embedding(self.embedding_model), dtype=np.float32
                )

                daily_meta = VectorDBMetadata(
                    importance=daily.importance,
                    timestamp=daily.formed_at_time,
                    location_x=daily.formed_at_position[0] if daily.formed_at_position else None,
                    location_y=daily.formed_at_position[1] if daily.formed_at_position else None,
                    zone_id=daily.formed_in_zone_id,
                    effective_time=daily.formed_at_time,
                    last_accessed=daily.formed_at_time,
                )
                candidates.append(
                    ScoredCandidate(
                        memory_id=daily.same_day_id,
                        content=daily.content,
                        metadata=daily_meta,
                        distance=_cosine_distance(query_vec, daily_vec),
                    )
                )

        if not candidates:
            return []

        # All scoring arithmetic lives in retrieval.py, which imports no storage
        # backend - that is what makes the formula testable as a pure function.
        context = RetrievalContext(
            query=query.query,
            current_simulation_time=query.current_simulation_time,
            current_zone_id=query.current_zone_id,
            current_position=query.current_position,
        )
        ranked = rank(
            candidates,
            context,
            query.weights or RetrievalWeights(),
            default_terms(),
            query.top_k,
        )

        self._reinforce_retrieved(
            [candidate for _, candidate in ranked if candidate.memory_id in persisted_ids],
            query.current_simulation_time,
        )

        return [
            Memory(
                id=candidate.memory_id,
                content=candidate.content,
                timestamp=candidate.metadata.timestamp,
                importance=candidate.metadata.importance,
                location=candidate.metadata.get_location(),
                zone_id=candidate.metadata.zone_id,
                tags=candidate.metadata.tags,
            )
            for _, candidate in ranked
        ]

    def _reinforce_retrieved(self, candidates: list[ScoredCandidate], now: int | None) -> None:
        """Pull each returned memory's recency anchor toward the present.

        This is what makes recency measure how persistently a memory has
        mattered rather than only when it was formed. One metadata update per
        returned memory per query - no LLM call, no re-embedding. ChromaDB's
        `update` MERGES the keys given with those already stored (verified
        against 1.5.9), so passing only the two changed fields cannot drop
        importance, tags or the creation timestamp.

        Failure is logged, never swallowed: a silently-failed write means the
        memory stops aging correctly for the rest of its life, and every later
        retrieval would look entirely normal. Retrieval itself still succeeds -
        the caller asked for memories and we have them - so this reports and
        continues rather than raising.
        """
        if now is None:
            return

        ids: list[str] = []
        metadatas: list[dict] = []
        for candidate in candidates:
            anchor = candidate.metadata.recency_anchor
            if not should_reinforce(anchor, now):
                continue
            ids.append(candidate.memory_id)
            metadatas.append(
                {
                    "effective_time": reinforced_time(
                        anchor, now, self.recency_reinforcement_alpha
                    ),
                    "last_accessed": now,
                }
            )

        if not ids:
            return

        try:
            self.collection.update(ids=ids, metadatas=metadatas)
        except Exception:
            logger.exception(
                f"Failed to reinforce recency for {len(ids)} retrieved memories "
                f"({', '.join(ids)}). Their recency anchors are now stale, so they will "
                "age as if this retrieval never happened."
            )

    def drop_collection(self) -> None:
        """Delete this store's collection, treating "already gone" as success.

        The destructive counterpart to clear(): nothing is recreated, so self.collection
        is left pointing at a deleted collection. Callers that keep using the store must
        reassign it - clear() does; forget_mind, the external caller, is discarding the
        store anyway.
        Exposed so callers outside this module (forget_mind) can drop a live store's
        collection without reaching through .client and importing chromadb's exception
        types to guard it.
        """
        _delete_collection_if_exists(self.client, self.collection.name)
        _delete_collection_if_exists(self.client, f"{self.collection.name}{REEMBED_SUFFIX}")

    def clear(self):
        """Clear all memories, leaving an empty collection behind.

        Both halves are guarded, because both can lose the same race. A live store can
        outlive its collection (forget_mind deletes it out from under a resident store),
        so the delete tolerates an absent collection; and a concurrent clear can complete
        its own delete+create in the window between ours, so the recreate has to tolerate
        the name already existing - create_collection raises InternalError on a duplicate
        name, which is far too broad to swallow around a mutating call. get_or_create is
        the right shape here for the same reason it is the wrong shape in
        delete_collection: there recreating would defeat the purpose, here recreating is
        the purpose.

        Under that race the collection handed back is the concurrent clear's rather than
        ours. That is still an empty collection under the name, which is what this method
        promises; what it must not do is leave self.collection pointing at a deleted
        collection, which is what letting the raise escape would do.
        """
        # Read the name before the drop: afterward self.collection refers to a deleted
        # collection, and this method's job is to stop depending on it.
        collection_name = self.collection.name
        self.drop_collection()
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata=self._collection_metadata()
        )
        self._bm25.clear()

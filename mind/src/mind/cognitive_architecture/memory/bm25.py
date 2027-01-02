"""Incremental BM25 Okapi index for lexical retrieval.

Self-contained: no external dependency beyond the standard library. Designed as
the lexical half of VectorDBMemory's hybrid search — proper nouns, item names,
and recipe keywords that dense embeddings shred into subword noise retrieve here
by exact token match.

The index is in-memory and rebuilt from ChromaDB on collection open. Adds are
O(terms-in-document); queries are O(query-terms * matching-docs).
"""

from __future__ import annotations

import math
import re
from collections import Counter

# BM25 Okapi standard parameters.
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens. Deliberately simple: the value of BM25 in
    hybrid search is exact-token recall, not linguistic sophistication."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Incremental BM25 Okapi index over string documents keyed by id."""

    def __init__(self, *, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        self.k1 = k1
        self.b = b

        self._doc_ids: list[str] = []
        self._doc_lens: list[int] = []
        self._doc_freqs: list[Counter[str]] = []
        self._id_to_idx: dict[str, int] = {}

        # term -> set of doc indices containing it
        self._inverted: dict[str, set[int]] = {}
        self._total_tokens: int = 0
        self._live_count: int = 0

    @property
    def doc_count(self) -> int:
        return self._live_count

    @property
    def avgdl(self) -> float:
        if self.doc_count == 0:
            return 0.0
        return self._total_tokens / self.doc_count

    def add(self, doc_id: str, text: str) -> None:
        """Index a document. Replaces any previous entry with the same id."""
        if doc_id in self._id_to_idx:
            self.remove(doc_id)

        idx = len(self._doc_ids)
        tokens = tokenize(text)
        freq = Counter(tokens)

        self._doc_ids.append(doc_id)
        self._doc_lens.append(len(tokens))
        self._doc_freqs.append(freq)
        self._id_to_idx[doc_id] = idx
        self._total_tokens += len(tokens)
        self._live_count += 1

        for term in freq:
            posting = self._inverted.get(term)
            if posting is None:
                posting = set()
                self._inverted[term] = posting
            posting.add(idx)

    def remove(self, doc_id: str) -> None:
        """Remove a document from the index. No-op if absent."""
        idx = self._id_to_idx.pop(doc_id, None)
        if idx is None:
            return

        freq = self._doc_freqs[idx]
        self._total_tokens -= self._doc_lens[idx]
        self._live_count -= 1
        for term in freq:
            posting = self._inverted.get(term)
            if posting is not None:
                posting.discard(idx)
                if not posting:
                    del self._inverted[term]

        # Tombstone the slot rather than compacting — keeps existing indices
        # stable, which matters because _inverted stores indices.
        self._doc_ids[idx] = ""
        self._doc_lens[idx] = 0
        self._doc_freqs[idx] = Counter()

    def clear(self) -> None:
        """Drop all indexed documents."""
        self._doc_ids.clear()
        self._doc_lens.clear()
        self._doc_freqs.clear()
        self._id_to_idx.clear()
        self._inverted.clear()
        self._total_tokens = 0
        self._live_count = 0

    def query(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return up to top_k (doc_id, score) pairs, highest score first."""
        terms = tokenize(text)
        if not terms or self.doc_count == 0:
            return []

        n = self.doc_count
        avgdl = self.avgdl
        scores: dict[int, float] = {}

        for term in set(terms):
            posting = self._inverted.get(term)
            if posting is None:
                continue
            df = len(posting)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for idx in posting:
                tf = self._doc_freqs[idx][term]
                dl = self._doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl) if avgdl > 0 else tf
                numerator = tf * (self.k1 + 1.0)
                scores[idx] = scores.get(idx, 0.0) + idf * numerator / denom

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return [(self._doc_ids[idx], score) for idx, score in ranked[:top_k]]

    def build(self, docs: list[tuple[str, str]]) -> None:
        """Bulk-build from (id, text) pairs. Clears any existing index first."""
        self.clear()
        for doc_id, text in docs:
            self.add(doc_id, text)

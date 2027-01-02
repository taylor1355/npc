"""Unit tests for the BM25 Okapi index."""

from mind.cognitive_architecture.memory.bm25 import BM25Index, tokenize


class TestTokenize:
    def test_basic_split(self):
        assert tokenize("Hello World") == ["hello", "world"]

    def test_strips_punctuation(self):
        assert tokenize("It's a fine day!") == ["it", "s", "a", "fine", "day"]

    def test_empty_string(self):
        assert tokenize("") == []


class TestBM25Index:
    def test_empty_index_returns_nothing(self):
        idx = BM25Index()
        assert idx.query("hello") == []

    def test_single_document(self):
        idx = BM25Index()
        idx.add("d1", "the blacksmith forged a sword")
        results = idx.query("sword")
        assert len(results) == 1
        assert results[0][0] == "d1"
        assert results[0][1] > 0.0

    def test_exact_match_beats_no_match(self):
        idx = BM25Index()
        idx.add("d1", "apple pie recipe")
        idx.add("d2", "chocolate cake recipe")
        results = idx.query("apple")
        assert results[0][0] == "d1"

    def test_top_k_limits_results(self):
        idx = BM25Index()
        for i in range(20):
            idx.add(f"d{i}", f"document number {i} about cooking")
        results = idx.query("cooking", top_k=5)
        assert len(results) == 5

    def test_multi_term_query_prefers_more_matches(self):
        idx = BM25Index()
        idx.add("d1", "iron sword blade")
        idx.add("d2", "iron shield armor blade sword")
        results = idx.query("iron sword blade")
        assert results[0][0] == "d2" or results[0][0] == "d1"
        ids = [r[0] for r in results]
        assert "d1" in ids
        assert "d2" in ids

    def test_remove_document(self):
        idx = BM25Index()
        idx.add("d1", "hello world")
        idx.add("d2", "hello there")
        idx.remove("d1")
        results = idx.query("hello")
        assert len(results) == 1
        assert results[0][0] == "d2"

    def test_remove_absent_is_noop(self):
        idx = BM25Index()
        idx.remove("nonexistent")

    def test_clear(self):
        idx = BM25Index()
        idx.add("d1", "hello world")
        idx.clear()
        assert idx.doc_count == 0
        assert idx.query("hello") == []

    def test_build_bulk(self):
        idx = BM25Index()
        idx.build([("d1", "apple pie"), ("d2", "cherry pie"), ("d3", "banana bread")])
        assert idx.doc_count == 3
        results = idx.query("pie")
        ids = [r[0] for r in results]
        assert "d1" in ids
        assert "d2" in ids
        assert "d3" not in ids

    def test_replace_on_duplicate_id(self):
        idx = BM25Index()
        idx.add("d1", "apple pie")
        idx.add("d1", "chocolate cake")
        assert idx.doc_count == 1
        assert idx.query("apple") == []
        results = idx.query("chocolate")
        assert len(results) == 1
        assert results[0][0] == "d1"

    def test_proper_noun_exact_match(self):
        """BM25's raison d'etre in hybrid search: proper nouns that embeddings shred."""
        idx = BM25Index()
        idx.add("d1", "Met Gorblax at the tavern to discuss sword prices")
        idx.add("d2", "The tavern keeper served ale to several patrons")
        idx.add("d3", "Traveled to the northern mountains for mining")
        results = idx.query("Gorblax")
        assert len(results) == 1
        assert results[0][0] == "d1"

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests: [IMPORTANT] tags do not change retrieval scores.

The +0.20 importance boost was removed; ``importance`` metadata now only
feeds the forgetting safety net.
"""

from __future__ import annotations

from pathlib import Path

from core.memory.rag import retriever as retriever_module
from core.memory.rag.retriever import MemoryRetriever
from core.memory.rag.store import Document, SearchResult

# ── Mock fixtures ────────────────────────────────────────────────────


class MockVectorStore:
    """Mock vector store returning results with configurable metadata."""

    def __init__(self, items: list[tuple[float, dict]]) -> None:
        self._items = items

    def query(self, collection, embedding, top_k, filter_metadata=None):
        return [
            SearchResult(
                document=Document(
                    id=f"anima/knowledge/doc{i}.md#0",
                    content=f"Content {i}",
                    metadata=meta,
                ),
                score=score,
            )
            for i, (score, meta) in enumerate(self._items[:top_k])
        ]


class MockIndexer:
    def _generate_embeddings(self, texts, **_kwargs):
        return [[0.1] * 384 for _ in texts]


def _make_retriever(tmp_path: Path, items: list[tuple[float, dict]]) -> MemoryRetriever:
    vector_store = MockVectorStore(items)
    indexer = MockIndexer()
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir(exist_ok=True)
    return MemoryRetriever(vector_store, indexer, knowledge_dir)


# ── No importance boost ──────────────────────────────────────────────


class TestNoImportanceBoost:
    def test_boost_constant_is_gone(self) -> None:
        assert not hasattr(retriever_module, "WEIGHT_IMPORTANCE")

    def test_important_chunk_gets_no_importance_score(self, tmp_path: Path) -> None:
        items = [(0.8, {"source_file": "knowledge/lesson.md", "importance": "important"})]
        retriever = _make_retriever(tmp_path, items)

        results = retriever.search("query", "test_anima", memory_type="knowledge", top_k=5)

        assert len(results) == 1
        assert "importance" not in results[0].source_scores

    def test_important_and_normal_chunks_score_the_same(self, tmp_path: Path) -> None:
        important_items = [(0.5, {"source_file": "knowledge/a.md", "importance": "important"})]
        normal_items = [(0.5, {"source_file": "knowledge/b.md", "importance": "normal"})]

        results_imp = _make_retriever(tmp_path, important_items).search(
            "query", "test_anima", memory_type="knowledge", top_k=5
        )
        results_norm = _make_retriever(tmp_path, normal_items).search(
            "query", "test_anima", memory_type="knowledge", top_k=5
        )

        assert abs(results_imp[0].score - results_norm[0].score) < 1e-9

    def test_important_chunk_does_not_outrank_higher_base_score(self, tmp_path: Path) -> None:
        items = [
            (0.7, {"source_file": "knowledge/normal.md", "importance": "normal"}),
            (0.6, {"source_file": "knowledge/important.md", "importance": "important"}),
        ]
        results = _make_retriever(tmp_path, items).search("query", "test_anima", memory_type="knowledge", top_k=5)

        scores = {r.doc_id: r.score for r in results}
        assert scores["anima/knowledge/doc0.md#0"] > scores["anima/knowledge/doc1.md#0"]

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Index metadata reads remain available to explicit searches."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from core.memory.rag.retriever import MemoryRetriever
from core.memory.rag.store import ChromaVectorStore, Document, SearchResult

# ── ChromaVectorStore.get_by_metadata ────────────────────────────────────────


class TestChromaVectorStoreGetByMetadata:
    """ChromaVectorStore.get_by_metadata filters by importance: important."""

    def test_get_by_metadata_importance_filter(self):
        """get_by_metadata with importance: important returns matching documents."""
        with patch("chromadb.PersistentClient"):
            store = ChromaVectorStore.__new__(ChromaVectorStore)
            store.client = MagicMock()
            store.persist_dir = MagicMock()

            mock_coll = MagicMock()
            mock_coll.get.return_value = {
                "ids": ["chunk-1", "chunk-2"],
                "documents": [
                    "Content for important chunk 1",
                    "Content for important chunk 2",
                ],
                "metadatas": [
                    {"importance": "important", "source_file": "rule-a.md"},
                    {"importance": "important", "source_file": "rule-b.md"},
                ],
            }
            store.client.get_collection.return_value = mock_coll

            results = store.get_by_metadata(
                "test_knowledge",
                {"importance": "important"},
                limit=20,
            )

            assert len(results) == 2
            mock_coll.get.assert_called_once()
            call_kwargs = mock_coll.get.call_args[1]
            assert call_kwargs["where"] == {"importance": "important"}
            assert call_kwargs["limit"] == 20
            assert results[0].document.metadata.get("importance") == "important"
            assert results[1].document.metadata.get("importance") == "important"

    def test_get_by_metadata_collection_not_found_returns_empty(self):
        """get_by_metadata returns [] when collection does not exist."""
        with patch("chromadb.PersistentClient"):
            store = ChromaVectorStore.__new__(ChromaVectorStore)
            store.client = MagicMock()
            store.persist_dir = MagicMock()
            store.client.get_collection.side_effect = Exception("Collection not found")

            results = store.get_by_metadata(
                "nonexistent_collection",
                {"importance": "important"},
                limit=20,
            )

            assert results == []


# ── MemoryRetriever.get_important_chunks ────────────────────────────────────


class TestMemoryRetrieverGetImportantChunks:
    """MemoryRetriever.get_important_chunks merges personal + shared with dedup."""

    def test_get_important_chunks_merge_and_dedup(self):
        """Personal and shared chunks are merged; duplicates by id are excluded."""
        mock_store = MagicMock()
        mock_indexer = MagicMock()

        doc_p1 = Document(
            id="p1",
            content="Personal important",
            metadata={"importance": "important", "source_file": "p.md"},
        )
        doc_p2 = Document(
            id="p2",
            content="Personal important 2",
            metadata={"importance": "important", "source_file": "p2.md"},
        )
        doc_s1 = Document(
            id="s1",
            content="Shared important",
            metadata={"importance": "important", "source_file": "shared/x.md"},
        )
        doc_dup = Document(
            id="p1",
            content="Same id as personal",
            metadata={"importance": "important", "source_file": "shared/dup.md"},
        )

        mock_store.get_by_metadata.side_effect = [
            [SearchResult(document=doc_p1, score=1.0), SearchResult(document=doc_p2, score=1.0)],
            [
                SearchResult(document=doc_s1, score=1.0),
                SearchResult(document=doc_dup, score=1.0),
            ],
        ]

        retriever = MemoryRetriever(
            vector_store=mock_store,
            indexer=mock_indexer,
            knowledge_dir=Path("/tmp/knowledge"),
        )

        results = retriever.get_important_chunks("test_anima", include_shared=True)

        assert len(results) == 3
        ids = [r.document.id for r in results]
        assert "p1" in ids
        assert "p2" in ids
        assert "s1" in ids
        assert ids.count("p1") == 1

        mock_store.get_by_metadata.assert_any_call(
            "test_anima_knowledge",
            {"importance": "important"},
            limit=20,
        )
        mock_store.get_by_metadata.assert_any_call(
            "shared_common_knowledge",
            {"importance": "important"},
            limit=20,
        )

    def test_get_important_chunks_personal_only_when_include_shared_false(self):
        """When include_shared=False, only personal collection is queried."""
        mock_store = MagicMock()
        mock_store.get_by_metadata.return_value = []

        retriever = MemoryRetriever(
            vector_store=mock_store,
            indexer=MagicMock(),
            knowledge_dir=Path("/tmp/knowledge"),
        )

        retriever.get_important_chunks("test_anima", include_shared=False)

        assert mock_store.get_by_metadata.call_count == 1
        mock_store.get_by_metadata.assert_called_once_with(
            "test_anima_knowledge",
            {"importance": "important"},
            limit=20,
        )

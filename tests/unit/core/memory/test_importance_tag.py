from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""[IMPORTANT] is recognised only at line start or in frontmatter, in knowledge/procedures."""

from pathlib import Path

import pytest

from core.memory.importance import is_important_chunk


@pytest.mark.parametrize(
    "content",
    [
        "[IMPORTANT] keep this",
        "# Title\n\n[IMPORTANT] keep this",
        "## [IMPORTANT] heading tag\nbody",
        "  [IMPORTANT] indented",
    ],
)
def test_line_start_tag_is_important(content: str) -> None:
    assert is_important_chunk(content, {}, "knowledge") is True
    assert is_important_chunk(content, {}, "procedures") is True


@pytest.mark.parametrize(
    "content",
    [
        "Use the `[IMPORTANT]` tag sparingly.",
        "## [ACTION-RULE] [IMPORTANT] mid-heading",
        "> quoted: [IMPORTANT] something",
        "- [IMPORTANT] bullet from an old session summary",
        "[重要] 'x' はメモリファイルではなく",
        "```\n[IMPORTANT] example inside a fence\n```",
        "~~~md\n[IMPORTANT] example\n~~~\nplain text",
    ],
)
def test_other_mentions_are_not_tags(content: str) -> None:
    assert is_important_chunk(content, {}, "knowledge") is False


def test_frontmatter_marks_every_chunk() -> None:
    assert is_important_chunk("no tag in this chunk", {"importance": "important"}, "knowledge") is True
    assert is_important_chunk("no tag", {"importance": "normal"}, "knowledge") is False


@pytest.mark.parametrize("memory_type", ["episodes", "common_knowledge", "skills", "activity_log", ""])
def test_only_knowledge_and_procedures_count(memory_type: str) -> None:
    assert is_important_chunk("[IMPORTANT] x", {"importance": "important"}, memory_type) is False


def test_indexer_and_bm25_use_the_same_rule(tmp_path: Path) -> None:
    from core.memory.rag.indexer import MemoryIndexer
    from core.memory.retrieval.bm25 import _file_metadata

    anima_dir = tmp_path / "anima"
    (anima_dir / "knowledge").mkdir(parents=True)
    path = anima_dir / "knowledge" / "note.md"
    path.write_text("x", encoding="utf-8")
    indexer = MemoryIndexer.__new__(MemoryIndexer)
    indexer.collection_prefix = "anima"
    indexer.anima_dir = anima_dir

    for content, expected in (("[IMPORTANT] rule", "important"), ("see [IMPORTANT] rule", "normal")):
        meta = indexer._extract_metadata(path, content, "knowledge", 0, 1, frontmatter={})
        assert meta["importance"] == expected
        bm25_meta = _file_metadata(path, "knowledge", "knowledge/note.md", 0, 1, content, {})
        assert bm25_meta["importance"] == expected

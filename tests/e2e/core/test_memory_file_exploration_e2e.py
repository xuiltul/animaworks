from __future__ import annotations

from pathlib import Path

from core.memory.manager import MemoryManager
from core.tooling.handler import ToolHandler


def _handler(anima_dir: Path) -> ToolHandler:
    anima_dir.mkdir(parents=True)
    (anima_dir / "permissions.json").write_text(
        '{"version":1,"file_roots":["/"],"commands":{"allow_all":true,"allow":[],"deny":[]},'
        '"external_tools":{"allow_all":true},"tool_creation":{"personal":true,"shared":false}}',
        encoding="utf-8",
    )
    return ToolHandler(anima_dir, MemoryManager(anima_dir), tool_registry=[], superuser=True)


def test_file_tools_see_fresh_writes_and_overwrites(tmp_path: Path) -> None:
    handler = _handler(tmp_path / "animas" / "test")

    handler.handle(
        "write_memory_file",
        {"path": "knowledge/retention.md", "content": "Dashboard集計問題とMetrics保管方針"},
    )

    hit = handler.handle("Grep", {"pattern": "Metrics", "glob": "*.md"})
    miss = handler.handle("Grep", {"pattern": "qzxv_nonexistent_847291", "glob": "*.md"})

    assert "knowledge/retention.md" in hit
    assert "Metrics保管方針" in hit
    assert miss == "No matches for pattern 'qzxv_nonexistent_847291'"

    handler.handle("read_memory_file", {"path": "knowledge/retention.md"})
    handler.handle(
        "write_memory_file",
        {"path": "knowledge/retention.md", "content": "Meridian device policy", "mode": "overwrite"},
    )
    assert "No matches for pattern" in handler.handle("Grep", {"pattern": "Metrics", "glob": "*.md"})
    assert "knowledge/retention.md" in handler.handle("Grep", {"pattern": "Meridian", "glob": "*.md"})

    handler.handle(
        "archive_memory_file",
        {"path": "knowledge/retention.md", "reason": "superseded in boundary test"},
    )
    assert not (tmp_path / "animas/test/knowledge/retention.md").exists()
    assert not (tmp_path / "animas/test/vectordb").exists()


def test_public_activity_search_by_timestamp(tmp_path: Path) -> None:
    anima_dir = tmp_path / "animas" / "test"
    handler = _handler(anima_dir)
    log_dir = anima_dir / "activity_log"
    log_dir.mkdir(exist_ok=True)
    (log_dir / "2026-12-12.jsonl").write_text(
        '{"ts":"2026-12-12T08:00","content":"Meridian early"}\n{"ts":"2026-12-12T10:00","content":"Meridian late"}\n'
    )
    result = handler.handle("Grep", {"pattern": "T10:.*Meridian", "path": "activity_log"})
    assert "Meridian late" in result
    assert "Meridian early" not in result


def test_public_search_fixed_gold_set_meets_hit_targets(tmp_path: Path) -> None:
    handler = _handler(tmp_path / "animas" / "test")
    gold = {
        "Widget": ("knowledge/retention.md", "Widget metrics retention policy"),
        "espresso": ("knowledge/coffee.md", "Alice prefers espresso for morning focus"),
        "ZephyrNova": ("knowledge/project.md", "ZephyrNova launch checklist and telemetry"),
        "請求書": ("knowledge/accounting.md", "請求書の月次照合と承認手順"),
        "incident": ("knowledge/ops.md", "production incident response procedure"),
    }
    for source, content in gold.values():
        handler.handle("write_memory_file", {"path": source, "content": content})

    files = handler.handle("Glob", {"pattern": "*.md", "path": "knowledge"})
    for query, (source, content) in gold.items():
        assert Path(source).name in files
        assert Path(source).name in handler.handle("Grep", {"pattern": query, "path": "knowledge"})
        assert content in handler.handle("read_memory_file", {"path": source})


def test_retired_search_is_not_exposed(tmp_path: Path) -> None:
    from core.tooling.policy.surface import MCP_TOOL_NAMES

    handler = _handler(tmp_path / "animas" / "test")
    assert "search_memory" not in MCP_TOOL_NAMES
    assert "search_memory" not in handler._dispatch
    assert {"Glob", "Grep", "read_memory_file"} <= handler._dispatch.keys()

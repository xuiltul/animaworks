"""Truncation markers block write-back; read_memory_file pages large files.

A tool result that was cut short carries a marker. Writing that result back
replaced aoi's cron.md with a partial copy (cron.md:247, 2026-11). The write
tools now refuse content with any marker, and read_memory_file returns large
files in line-based pages that fit under the tool-output cap.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.i18n import t
from core.platform.process_role import PROCESS_ROLE_ENV
from core.tooling.handler import ToolHandler
from core.tooling.truncation_markers import find_truncation_marker, truncation_markers

_OUTPUT_TRUNCATED_JA = t("handler.output_truncated", locale="ja", size=61234)
_OUTPUT_TRUNCATED_EN = t("handler.output_truncated", locale="en", size=61234)
_LINE_CAP_MARKER = "[Truncated: showing 2000 of 2400 lines. Use read_file tool or narrow your search to access more.]"
_WEB_FETCH_MARKER = "[Truncated — content exceeded 8000 chars]"

_MARKED_BODIES = [
    pytest.param(f"# cron\n\nline\n\n{_OUTPUT_TRUNCATED_JA}\n", id="ja-output-cap"),
    pytest.param(f"# cron\n\nline\n\n{_OUTPUT_TRUNCATED_EN}\n", id="en-output-cap"),
    pytest.param(f"# cron\n\nline\n{_LINE_CAP_MARKER}\n", id="2000-line-cap"),
    pytest.param(f"page\n\n{_WEB_FETCH_MARKER}", id="web-fetch-cap"),
    pytest.param(
        "page\n\n" + t("handler.memory_read_page", locale="ja", start=1, end=10, total=20, next_offset=11),
        id="ja-page-footer",
    ),
    pytest.param(
        "page\n\n" + t("handler.memory_read_page_end", locale="en", start=11, end=20, total=20),
        id="en-page-footer",
    ),
]


@pytest.fixture
def anima_dir(tmp_path: Path) -> Path:
    for sub in ("knowledge", "procedures", "episodes", "state", "shortterm"):
        (tmp_path / sub).mkdir()
    (tmp_path / "AGENTS.md").write_text("injection\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def handler(anima_dir: Path) -> ToolHandler:
    memory = MagicMock()
    memory.anima_dir = anima_dir
    return ToolHandler(anima_dir=anima_dir, memory=memory)


@pytest.fixture(autouse=True)
def no_action_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("core.tooling.policy.action_gate.find_action_rules", lambda *a, **k: [])


def _error_type(result: str) -> str | None:
    try:
        return json.loads(result).get("error_type")
    except (ValueError, AttributeError):
        return None


# ── Marker detection ─────────────────────────────────────


def test_markers_cover_every_language_of_output_truncated() -> None:
    from core.i18n import _STRINGS

    markers = truncation_markers()
    for value in _STRINGS["handler.output_truncated"].values():
        assert value.split("{", 1)[0] in markers
    assert "[Truncated: showing " in markers
    assert "[Truncated — content exceeded" in markers


def test_plain_text_has_no_marker() -> None:
    assert find_truncation_marker("切り詰めの話をするだけの本文。Truncated は単語として書ける。") is None
    assert find_truncation_marker("") is None
    assert find_truncation_marker(None) is None


# ── write_memory_file ────────────────────────────────────


class TestWriteMemoryFileRejectsMarkers:
    @pytest.mark.parametrize("body", _MARKED_BODIES)
    def test_overwrite_rejected(self, handler: ToolHandler, anima_dir: Path, body: str) -> None:
        target = anima_dir / "knowledge" / "topic.md"
        target.write_text("original\n", encoding="utf-8")
        handler.handle("read_memory_file", {"path": "knowledge/topic.md"})

        result = handler.handle("write_memory_file", {"path": "knowledge/topic.md", "content": body})

        assert _error_type(result) == "TruncatedContent"
        assert target.read_text(encoding="utf-8") == "original\n"

    def test_append_rejected(self, handler: ToolHandler, anima_dir: Path) -> None:
        target = anima_dir / "state" / "notes.md"
        target.write_text("original\n", encoding="utf-8")

        result = handler.handle(
            "write_memory_file",
            {"path": "state/notes.md", "content": f"more\n{_OUTPUT_TRUNCATED_JA}", "mode": "append"},
        )

        assert _error_type(result) == "TruncatedContent"
        assert target.read_text(encoding="utf-8") == "original\n"

    def test_new_file_rejected(self, handler: ToolHandler, anima_dir: Path) -> None:
        result = handler.handle(
            "write_memory_file",
            {"path": "knowledge/new.md", "content": f"x\n{_LINE_CAP_MARKER}"},
        )

        assert _error_type(result) == "TruncatedContent"
        assert not (anima_dir / "knowledge" / "new.md").exists()

    def test_message_names_the_marker_as_reason(self, handler: ToolHandler) -> None:
        result = handler.handle(
            "write_memory_file",
            {"path": "knowledge/new.md", "content": f"x\n{_OUTPUT_TRUNCATED_EN}"},
        )

        message = json.loads(result)["message"]
        assert _OUTPUT_TRUNCATED_EN.split("{", 1)[0].strip()[:20] in message
        assert "offset" in message

    def test_clean_content_still_written(self, handler: ToolHandler, anima_dir: Path) -> None:
        result = handler.handle("write_memory_file", {"path": "knowledge/clean.md", "content": "# clean\n\nbody\n"})

        assert _error_type(result) is None
        assert "body" in (anima_dir / "knowledge" / "clean.md").read_text(encoding="utf-8")

    def test_agents_md_rejected_before_root_settings_proxy(self, tmp_path: Path, monkeypatch) -> None:
        anima_dir = tmp_path / "animas" / "alice"
        anima_dir.mkdir(parents=True)
        (anima_dir / "AGENTS.md").write_text("Old injection\n", encoding="utf-8")
        (anima_dir / "status.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")
        (anima_dir / "permissions.json").write_text(json.dumps({"version": 1, "file_roots": ["/"]}), encoding="utf-8")
        monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(tmp_path))
        monkeypatch.setenv(PROCESS_ROLE_ENV, "task_runner")
        handler = ToolHandler(anima_dir=anima_dir, memory=MagicMock(), messenger=MagicMock(), tool_registry=[])

        with patch("core.host_api.host_api.post") as host_post:
            for mode in ("overwrite", "append"):
                result = handler.handle(
                    "write_memory_file",
                    {"path": "AGENTS.md", "content": f"New\n{_OUTPUT_TRUNCATED_JA}", "mode": mode},
                )
                assert _error_type(result) == "TruncatedContent", mode

        host_post.assert_not_called()
        assert (anima_dir / "AGENTS.md").read_text(encoding="utf-8") == "Old injection\n"


# ── write_file / edit_file ───────────────────────────────


class TestFileToolsRejectMarkers:
    @pytest.mark.parametrize("tool", ["write_file", "Write"])
    def test_write_file_rejected(self, handler: ToolHandler, anima_dir: Path, tool: str) -> None:
        target = anima_dir / "state" / "out.md"

        result = handler.handle(tool, {"path": str(target), "content": f"x\n{_OUTPUT_TRUNCATED_EN}"})

        assert _error_type(result) == "TruncatedContent"
        assert not target.exists()

    @pytest.mark.parametrize("tool", ["edit_file", "Edit"])
    def test_edit_file_rejected(self, handler: ToolHandler, anima_dir: Path, tool: str) -> None:
        target = anima_dir / "state" / "doc.md"
        target.write_text("alpha\nbeta\n", encoding="utf-8")

        result = handler.handle(
            tool,
            {"path": str(target), "old_string": "beta", "new_string": f"beta\n{_LINE_CAP_MARKER}"},
        )

        assert _error_type(result) == "TruncatedContent"
        assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"

    def test_edit_that_removes_a_marker_is_allowed(self, handler: ToolHandler, anima_dir: Path) -> None:
        target = anima_dir / "state" / "doc.md"
        target.write_text(f"alpha\n{_OUTPUT_TRUNCATED_JA}\n", encoding="utf-8")

        result = handler.handle(
            "edit_file",
            {"path": str(target), "old_string": _OUTPUT_TRUNCATED_JA, "new_string": "omega"},
        )

        assert _error_type(result) is None
        assert target.read_text(encoding="utf-8") == "alpha\nomega\n"


# ── read_memory_file paging ──────────────────────────────


def _big_japanese_file(path: Path, target_bytes: int = 120_000) -> str:
    lines: list[str] = []
    size = 0
    i = 0
    while size < target_bytes:
        line = f"{i:05d} 日本語の行です。切り詰めずに最後まで読めることを確かめる。\n"
        lines.append(line)
        size += len(line.encode("utf-8"))
        i += 1
    text = "".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


class TestReadMemoryFilePaging:
    def test_120kb_japanese_file_pages_cleanly(self, handler: ToolHandler, anima_dir: Path) -> None:
        original = _big_japanese_file(anima_dir / "knowledge" / "big.md")
        total = len(original.splitlines())

        pieces: list[str] = []
        offset = 1
        calls = 0
        while True:
            calls += 1
            assert calls < 10
            result = handler.handle("read_memory_file", {"path": "knowledge/big.md", "offset": offset})
            assert len(result.encode("utf-8")) <= ToolHandler._MAX_TOOL_OUTPUT_BYTES
            body, _, footer = result.rpartition("\n\n")
            assert find_truncation_marker(body) is None
            assert t("handler.output_truncated", size=0).split("{", 1)[0][:10] not in result
            pieces.append(body + "\n")
            if f"{total}" in footer and "offset=" not in footer:
                break
            offset = int(footer.rsplit("offset=", 1)[1].rstrip("]"))

        assert calls >= 3
        assert "".join(pieces) == original

    def test_paged_read_does_not_unlock_overwrite(self, handler: ToolHandler, anima_dir: Path) -> None:
        _big_japanese_file(anima_dir / "knowledge" / "big.md")
        handler.handle("read_memory_file", {"path": "knowledge/big.md"})

        result = handler.handle("write_memory_file", {"path": "knowledge/big.md", "content": "short"})

        assert _error_type(result) == "ReadBeforeWrite"

    def test_small_file_returned_whole_without_footer(self, handler: ToolHandler, anima_dir: Path) -> None:
        (anima_dir / "knowledge" / "small.md").write_text("one\ntwo\n", encoding="utf-8")

        result = handler.handle("read_memory_file", {"path": "knowledge/small.md"})

        assert result == "one\ntwo\n"
        assert "knowledge/small.md" in handler._read_paths

    def test_many_short_lines_under_page_size_returned_whole(self, handler: ToolHandler, anima_dir: Path) -> None:
        text = "".join(f"{i}\n" for i in range(3000))
        (anima_dir / "knowledge" / "lines.md").write_text(text, encoding="utf-8")

        result = handler.handle("read_memory_file", {"path": "knowledge/lines.md"})

        assert result == text
        assert "knowledge/lines.md" in handler._read_paths

    def test_offset_and_limit_select_lines(self, handler: ToolHandler, anima_dir: Path) -> None:
        (anima_dir / "knowledge" / "five.md").write_text("a\nb\nc\nd\ne\n", encoding="utf-8")

        result = handler.handle("read_memory_file", {"path": "knowledge/five.md", "offset": 2, "limit": 2})

        assert result.startswith("b\nc\n\n")
        assert "offset=4" in result
        assert "knowledge/five.md" not in handler._read_paths

    def test_offset_past_end_is_an_error(self, handler: ToolHandler, anima_dir: Path) -> None:
        (anima_dir / "knowledge" / "five.md").write_text("a\nb\n", encoding="utf-8")

        result = handler.handle("read_memory_file", {"path": "knowledge/five.md", "offset": 9})

        assert _error_type(result) == "InvalidArguments"

    def test_single_line_longer_than_a_page_is_cut_and_not_marked_read(
        self, handler: ToolHandler, anima_dir: Path
    ) -> None:
        (anima_dir / "knowledge" / "wide.md").write_text("あ" * 30_000, encoding="utf-8")

        result = handler.handle("read_memory_file", {"path": "knowledge/wide.md"})

        assert len(result.encode("utf-8")) <= ToolHandler._MAX_TOOL_OUTPUT_BYTES
        assert t("handler.memory_read_page_end", start=1, end=1, total=1) in result
        assert "knowledge/wide.md" not in handler._read_paths

    def test_schema_has_offset_and_limit(self) -> None:
        from core.tooling.policy.schemas.memory import MEMORY_TOOLS

        schema = next(tool for tool in MEMORY_TOOLS if tool["name"] == "read_memory_file")
        props = schema["parameters"]["properties"]
        assert props["offset"]["type"] == "integer"
        assert props["limit"]["type"] == "integer"
        assert schema["parameters"]["required"] == ["path"]

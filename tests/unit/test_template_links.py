# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
"""Every doc path that a template points an Anima at must exist.

Animas follow pointers such as ``reference/operations/heartbeat-cron-guide.md``
with ``read_memory_file``. A pointer to a moved or missing file sends them to
an error, so this scan resolves each one the way the templates use them:

- ``common_knowledge/…``, ``reference/…`` and ``common_skills/…`` resolve from
  the locale root (``common_skills/<name>.md`` also matches ``<name>/SKILL.md``).
- A bare category path (``communication/board-guide.md``) resolves inside the
  tree of the file that mentions it (``common_knowledge/`` or ``reference/``),
  or next to the file.
- A Markdown link target resolves next to the file.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
_LOCALES = ("ja", "en", "ko", "zh")
_SCAN = (
    "prompts",
    "common_knowledge",
    "reference",
    "common_skills",
    "anima_templates",
    "roles",
    "BOOTSTRAP.md",
    "company",
)
_TOP_DIRS = ("common_knowledge/", "reference/", "common_skills/")
_TOKEN_RE = re.compile(
    r"`([^`\s]+\.md)`"
    r"|\]\(([^)\s#]+\.md)(?:#[^)]*)?\)"
    r"|(?<![\w/.~$-])((?:common_knowledge|reference|common_skills)/[\w./-]+\.md)"
)

# Illustrative paths in examples, not pointers to real documents.
_PLACEHOLDERS = {
    ("reference/anatomy/priming-channels.md", "common_skills/bar/SKILL.md"),
    ("reference/troubleshooting/common-issues.md", "common_skills/bar/SKILL.md"),
    ("common_skills/skill-creator/SKILL.md", "common_skills/bar/SKILL.md"),
    ("reference/operations/tool-usage-overview.md", "common_skills/.../SKILL.md"),
    ("reference/internals/common-knowledge-access-paths.md", "common_knowledge/operations/new-guide.md"),
}


def _category_dirs(locale_dir: Path) -> set[str]:
    cats: set[str] = set()
    for base in ("common_knowledge", "reference"):
        base_dir = locale_dir / base
        if base_dir.is_dir():
            cats.update(f"{p.name}/" for p in base_dir.iterdir() if p.is_dir())
    return cats


def _scanned_files(locale_dir: Path) -> list[Path]:
    files: list[Path] = []
    for entry in _SCAN:
        path = locale_dir / entry
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.md")))
    return files


def _broken_links(locale: str) -> list[str]:
    locale_dir = _TEMPLATES_DIR / locale
    cats = _category_dirs(locale_dir)
    broken: list[str] = []
    for md in _scanned_files(locale_dir):
        rel = md.relative_to(locale_dir).as_posix()
        top = md.relative_to(locale_dir).parts[0]
        for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            for match in _TOKEN_RE.finditer(line):
                token = (match.group(1) or match.group(2) or match.group(3)).strip()
                if token.startswith(("http", "~", "$", "/", "{")) or any(c in token for c in "{<*"):
                    continue
                target = token[2:] if token.startswith("./") else token
                is_doc = target.startswith(_TOP_DIRS) or any(target.startswith(c) for c in cats) or match.group(2)
                if not is_doc or (rel, token) in _PLACEHOLDERS:
                    continue
                if target.startswith(_TOP_DIRS):
                    candidates = [locale_dir / target]
                elif top in ("common_knowledge", "reference"):
                    candidates = [locale_dir / top / target, md.parent / target]
                else:
                    candidates = [md.parent / target]
                if target.startswith("common_skills/"):
                    candidates.append(locale_dir / target[: -len(".md")] / "SKILL.md")
                if not any(c.exists() for c in candidates):
                    broken.append(f"{rel}:{lineno}: {token}")
    return broken


@pytest.mark.parametrize("locale", _LOCALES)
def test_template_doc_pointers_resolve(locale: str) -> None:
    assert _broken_links(locale) == []


@pytest.mark.parametrize("locale", _LOCALES)
def test_placeholder_allowlist_is_still_needed(locale: str) -> None:
    """Each allowlisted example path still appears where it is allowlisted."""
    locale_dir = _TEMPLATES_DIR / locale
    for rel, token in sorted(_PLACEHOLDERS):
        assert token in (locale_dir / rel).read_text(encoding="utf-8"), f"{locale}/{rel}: {token}"


def test_scan_finds_a_broken_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scan reports a pointer to a file that is not there."""
    locale_dir = tmp_path / "xx"
    (locale_dir / "prompts").mkdir(parents=True)
    (locale_dir / "reference" / "operations").mkdir(parents=True)
    (locale_dir / "reference" / "operations" / "real.md").write_text("# Real\n", encoding="utf-8")
    (locale_dir / "prompts" / "rules.md").write_text(
        "See `reference/operations/real.md` and `common_knowledge/operations/real.md`.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "_TEMPLATES_DIR", tmp_path)
    assert _broken_links("xx") == ["prompts/rules.md:1: common_knowledge/operations/real.md"]

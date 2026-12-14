#!/usr/bin/env python3
"""Build the allowlisted VitePress site, or check the public documentation."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"
# Each entry ties an implementation boundary to the article that explains it.
TOPICS = [
    ("実行モード", "core/config/model_mode.py core/execution", "architecture/execution", "7モードとモデル解決順"),
    ("記憶と検索", "core/memory core/prompt core/activity", "memory/index", "検索と自動で渡す情報の区別"),
    ("定期業務", "core/runtime", "architecture/lifecycle", "受信・定期確認・時刻指定"),
    ("待機と再開", "core/tasks", "architecture/tasks", "解除条件と再投入"),
    ("組織", "core/org", "guides/first-team", "直属関係と委任先"),
    ("連絡", "core/messaging", "architecture/messaging", "直接連絡と共有先"),
    ("会議", "deploy/meeting", "integrations/meetings", "参加環境と文字起こし"),
    ("権限", "core/trust.py core/tooling/policy", "security", "情報の由来と実行権限"),
    ("運用", "cli", "operations/recovery", "状態の確認と再実行の判断"),
    ("リファレンス", "server/routes scripts/gen_reference.py", "reference/api", "経路ごとの表と GET・HEAD"),
]


def review() -> None:
    print("## 実装と文書の対応表\n")
    print("直近7日間に変更された実装を数え、見直す記事の候補を示す。件数は重複を除いたファイル数。\n")
    print("| 領域 | 実装 | 記事 | 確認する内容 | 変更数 |")
    print("|---|---|---|---|---:|")
    for topic, paths, article, detail in TOPICS:
        changed = subprocess.check_output(
            ["git", "log", "--since=7 days ago", "--name-only", "--pretty=format:", "--", *paths.split()],
            cwd=ROOT,
            text=True,
        )
        count = len(set(changed.splitlines()) - {""})
        print(f"| {topic} | `{paths}` | `docs/ja/{article}.md` | {detail} | {count} |")


def check() -> None:
    sys.path.insert(0, str(ROOT))
    from cli.parser import build_parser
    from core.config.model_mode import CANONICAL_MODES

    parser = build_parser()
    seen = set()
    for _, paths, key, _ in TOPICS:
        for item in paths.split() + [f"docs/ja/{key}.md"]:
            if not (ROOT / item).exists():
                raise ValueError(item)
    for lang in ("ja", "en", "ko"):
        root = ROOT / "docs" / lang
        execution = (root / "architecture/execution.md").read_text()
        modes = set(re.findall(r"^\| ([A-Z]) \|", execution, re.M))
        if modes != CANONICAL_MODES:
            raise ValueError(f"{lang} execution modes differ: {modes ^ CANONICAL_MODES}")
        for file in root.rglob("*.md"):
            text = file.read_text()
            for src in re.findall(r"`((?:core|server|cli|scripts|templates)/[\w/_.-]+\.py)`", text):
                if not (ROOT / src).is_file():
                    raise ValueError(f"{file}: missing {src}")
            for block in re.findall(r"^```(?:sh|bash|shell)\n(.*?)^```", text, re.M | re.S):
                for line in block.replace("\\\n", " ").splitlines():
                    cmd = re.match(r"^(?:uv run (?:--no-sync )?)?animaworks (.+)", line.strip())
                    if cmd and cmd[1] not in seen:
                        # Parse only. Never dispatch commands found in Markdown.
                        parser.parse_args(shlex.split(cmd[1], comments=True))
                        seen.add(cmd[1])
    if not seen:
        raise ValueError("No CLI examples found")
    print(f"Verified {len(seen)} distinct CLI examples and {len(CANONICAL_MODES)} execution modes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Validate code references, modes and CLI syntax")
    action.add_argument("--dry-run", action="store_true", help="Prepare public Markdown and diagrams only")
    action.add_argument("--diff", action="store_true", help="Print a seven-day implementation review")
    args = parser.parse_args()
    if args.diff:
        review()
    elif args.check:
        check()
    else:
        subprocess.run(["npm", "run", "prepare:docs" if args.dry_run else "build"], check=True, cwd=SITE)


if __name__ == "__main__":
    main()

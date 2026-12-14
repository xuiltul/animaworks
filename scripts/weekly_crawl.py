"""Summarize a Monday–Sunday crawl without sending the archive to a model."""

import json
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path


def digest(research: Path, monday: date) -> dict:
    if not research.is_dir():
        raise FileNotFoundError(research)
    previous = monday - timedelta(days=7)
    end = monday + timedelta(days=7)
    slots = {f"{monday + timedelta(days=d):%Y%m%d}-{h:02}00" for d in range(7) for h in range(0, 24, 3)}
    seen, prior, current = set(), set(), {}
    counts = Counter()
    for path in sorted(research.glob("*-crawl-????????-????.md"), key=lambda p: p.stem[-13:]):
        stamp = path.stem[-13:]
        day = date.fromisoformat(stamp[:8])
        if day >= end:
            break
        slots.discard(stamp)
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"^- URL:[ \t]*(\S+)[ \t]*$(?:\n- 概要: *(.*))?", text, re.M):
            url, summary = match.groups()
            if url not in seen:
                counts[f"{day:%G-W%V} {stamp[-4:]}"] += 1
                seen.add(url)
            if previous <= day < monday:
                prior.add(url)
            elif day >= monday and url not in prior:
                current.setdefault(url, {"source": path.name, "summary": (summary or "")[:300]})
    return {
        "week": monday.strftime("%G-W%V"),
        "missing": sorted(slots),
        "first_seen": {k: n for k, n in counts.items() if k[:8] >= (monday - timedelta(days=14)).strftime("%G-W%V")},
        "added_vs_previous": current,
    }


if __name__ == "__main__":
    today = date.today()
    monday = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else today - timedelta(days=today.weekday() + 7)
    if monday.weekday():
        sys.exit("Specify an ISO week, e.g. 2026-W50")
    root = Path(__file__).resolve().parents[1]
    report = digest(root.parents[1] / "shared/research", monday)
    report["packets"] = [
        p.name
        for p in sorted((root / "state").glob("*-competitor-transfer-packet-????????.md"))
        if monday <= date.fromisoformat(p.stem[-8:]) < monday + timedelta(days=7)
    ]
    print(json.dumps(report, ensure_ascii=False, indent=2))

from datetime import date

from scripts.weekly_crawl import digest


def test_weekly_changes_separate_first_seen_and_returning_urls(tmp_path):
    def crawl(stamp, *urls):
        (tmp_path / f"sample-crawl-{stamp}.md").write_text(
            "".join(f"- URL: {url}\n- 概要: headline\n" for url in urls), encoding="utf-8"
        )

    crawl("20251220-0300", "returning")
    crawl("20251225-0300", "old")
    crawl("20251229-0300", "new", "old", "returning")
    crawl("20260104-1800", "new")
    crawl("20260105-0000", "future")
    result = digest(tmp_path, date(2025, 12, 29))
    assert result["week"] == "2026-W01"
    assert len(result["missing"]) == 54
    assert set(result["added_vs_previous"]) == {"new", "returning"}
    assert result["added_vs_previous"]["new"]["summary"] == "headline"
    assert result["first_seen"]["2026-W01 0300"] == 1
    assert "2026-W01 1800" not in result["first_seen"]

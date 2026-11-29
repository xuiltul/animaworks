"""Unit tests for core.runtime.schedule_parser with standard cron expression format."""
# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from apscheduler.triggers.cron import CronTrigger

from core.runtime.schedule_parser import (
    _posix_dow_to_apsched,
    parse_cron_md,
    parse_heartbeat_config,
    parse_schedule,
)

# ── parse_cron_md tests ───────────────────────────────────


class TestParseCronMd:
    """Tests for the new cron.md format with ``schedule:`` directives."""

    def test_basic_llm_task(self):
        """Basic LLM-type task with schedule directive."""
        content = """\
## Morning Standup
schedule: 0 9 * * *
type: llm
Check yesterday's progress and plan today.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        task = tasks[0]
        assert task.name == "Morning Standup"
        assert task.schedule == "0 9 * * *"
        assert task.type == "llm"
        assert "progress" in task.description

    def test_command_type_with_bash(self):
        """Command-type task with bash command."""
        content = """\
## DB Backup
schedule: 0 2 * * *
type: command
command: /usr/local/bin/backup.sh
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        task = tasks[0]
        assert task.name == "DB Backup"
        assert task.schedule == "0 2 * * *"
        assert task.type == "command"
        assert task.command == "/usr/local/bin/backup.sh"

    def test_command_type_with_tool_and_args(self):
        """Command-type task with tool and YAML args."""
        content = """\
## Deploy
schedule: 0 2 * * 1-5
type: command
tool: run_deploy
args:
  env: staging
  dry_run: true
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        task = tasks[0]
        assert task.name == "Deploy"
        assert task.schedule == "0 2 * * 1-5"
        assert task.type == "command"
        assert task.tool == "run_deploy"
        assert task.args == {"env": "staging", "dry_run": True}

    def test_multiple_tasks(self):
        """Multiple tasks in one cron.md."""
        content = """\
## Morning Report
schedule: 0 9 * * *
type: llm
Summarize overnight events.

## Evening Cleanup
schedule: 30 17 * * 1-5
type: command
command: /opt/cleanup.sh
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 2
        assert tasks[0].name == "Morning Report"
        assert tasks[0].schedule == "0 9 * * *"
        assert tasks[1].name == "Evening Cleanup"
        assert tasks[1].schedule == "30 17 * * 1-5"

    def test_every_5_minutes(self):
        """Task running every 5 minutes."""
        content = """\
## Health Check
schedule: */5 * * * *
type: command
tool: health_check
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == "*/5 * * * *"

    def test_no_schedule_line(self):
        """Task without schedule: line gets empty schedule."""
        content = """\
## Orphan Task
type: llm
Do something without a schedule.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == ""
        assert tasks[0].name == "Orphan Task"

    def test_default_type_is_llm(self):
        """When type: is missing, defaults to llm."""
        content = """\
## Simple Task
schedule: 0 12 * * *
Just do something at noon.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].type == "llm"

    def test_skills_block_list(self):
        """skills: YAML block list is parsed into CronTask.skills."""
        content = """\
## Skilled Task
schedule: 0 9 * * *
skills:
  - github-pr-review
  - repo-health-check
Review the repository.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skills == ["github-pr-review", "repo-health-check"]

    def test_skills_inline_comma_list(self):
        """skills: inline comma list is normalized into separate refs."""
        content = """\
## Skilled Task
schedule: 0 9 * * *
skills: github-pr-review, skills/repo-health/SKILL.md
Review the repository.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skills == ["github-pr-review", "skills/repo-health/SKILL.md"]

    def test_empty_content(self):
        """Empty content returns no tasks."""
        assert parse_cron_md("") == []
        assert parse_cron_md("   \n  \n") == []


# ── HTML comment tests ────────────────────────────────────


class TestHtmlCommentExclusion:
    """Tests for HTML comment stripping before cron.md parsing."""

    def test_html_comment_single_line_excluded(self):
        """A task fully wrapped in a single HTML comment block is excluded."""
        content = """\
<!-- ## Disabled Task
schedule: 0 9 * * *
type: llm
Do something disabled -->
"""
        tasks = parse_cron_md(content)
        assert tasks == []

    def test_html_comment_multiline_excluded(self):
        """Multiple tasks inside one HTML comment block are all excluded."""
        content = """\
<!--
## Task A
schedule: 0 8 * * *
type: llm
Description A

## Task B
schedule: 0 17 * * 5
type: llm
Description B
-->
"""
        tasks = parse_cron_md(content)
        assert tasks == []

    def test_html_comment_partial_exclusion(self):
        """Only commented-out tasks are excluded; tasks outside remain."""
        content = """\
## Active Task
schedule: 0 9 * * *
type: llm
I should be parsed.

<!-- ## Disabled Task
schedule: 0 10 * * *
type: llm
I should NOT be parsed. -->

## Another Active
schedule: 0 8 * * 1-5
type: llm
I should also be parsed.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 2
        assert tasks[0].name == "Active Task"
        assert tasks[1].name == "Another Active"

    def test_no_comments_unchanged(self):
        """Content without HTML comments parses normally (regression)."""
        content = """\
## Daily Report
schedule: 0 18 * * *
type: llm
Summarize the day.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].name == "Daily Report"
        assert tasks[0].schedule == "0 18 * * *"
        assert tasks[0].type == "llm"
        assert "Summarize" in tasks[0].description

    def test_nested_comment_markers(self):
        """Greedy-minimal match: <!-- ... <!-- ... --> stops at first -->."""
        content = """\
<!-- outer <!-- inner --> still visible
## Visible Task
schedule: 0 7 * * *
type: llm
Should be parsed.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].name == "Visible Task"


# ── parse_schedule tests ──────────────────────────────────


class TestParseSchedule:
    """Tests for parse_schedule with standard cron expressions."""

    def test_daily_at_nine(self):
        """Standard daily 9am cron expression."""
        trigger = parse_schedule("0 9 * * *")
        assert trigger is not None
        assert isinstance(trigger, CronTrigger)

    def test_every_5_minutes(self):
        """Every 5 minutes cron expression."""
        trigger = parse_schedule("*/5 * * * *")
        assert trigger is not None

    def test_weekday_at_two_am(self):
        """Weekdays at 2am."""
        trigger = parse_schedule("0 2 * * 1-5")
        assert trigger is not None

    def test_friday_at_five_thirty(self):
        """Fridays at 5:30pm."""
        trigger = parse_schedule("30 17 * * 5")
        assert trigger is not None

    def test_first_of_month(self):
        """First of every month at midnight."""
        trigger = parse_schedule("0 0 1 * *")
        assert trigger is not None

    def test_complex_expression(self):
        """Complex cron with ranges and lists."""
        trigger = parse_schedule("0,30 9-17 * * 1-5")
        assert trigger is not None

    def test_every_hour(self):
        """Every hour at minute 0."""
        trigger = parse_schedule("0 * * * *")
        assert trigger is not None

    def test_empty_string_returns_none(self):
        """Empty string returns None."""
        assert parse_schedule("") is None

    def test_whitespace_only_returns_none(self):
        """Whitespace-only string returns None."""
        assert parse_schedule("   ") is None

    def test_invalid_expression_returns_none(self, caplog):
        """Invalid expression returns None with warning."""
        with caplog.at_level(logging.WARNING):
            result = parse_schedule("not a cron expression")
        assert result is None
        assert "Invalid cron expression" in caplog.text

    def test_japanese_schedule_returns_none(self, caplog):
        """Old Japanese format is no longer supported."""
        with caplog.at_level(logging.WARNING):
            result = parse_schedule("毎日 9:00 JST")
        assert result is None
        assert "Invalid cron expression" in caplog.text

    def test_too_few_fields_returns_none(self, caplog):
        """Fewer than 5 fields returns None."""
        with caplog.at_level(logging.WARNING):
            result = parse_schedule("0 9 *")
        assert result is None

    def test_too_many_fields_returns_none(self, caplog):
        """More than 5 fields returns None."""
        with caplog.at_level(logging.WARNING):
            result = parse_schedule("0 9 * * * *")
        assert result is None

    def test_leading_trailing_whitespace_handled(self):
        """Leading/trailing whitespace is stripped."""
        trigger = parse_schedule("  0 9 * * *  ")
        assert trigger is not None


# ── parse_heartbeat_config tests ──────────────────────────


class TestParseHeartbeatConfig:
    """Tests for HEARTBEAT.md parsing (unchanged from previous format)."""

    def test_basic_active_hours(self):
        """Parse active hours from heartbeat content."""
        start, end = parse_heartbeat_config("## 活動時間\n9:00-22:00")
        assert start == 9
        assert end == 22

    def test_defaults_without_time_range(self):
        """None returned when no time range in content."""
        start, end = parse_heartbeat_config("15分間隔")
        assert start is None
        assert end is None

    def test_ignores_time_range_like_history_outside_active_hours(self):
        """PR history text outside the active-hours section is not parsed."""
        content = """# Heartbeat
## 活動時間
24時間（サーバー設定タイムゾーン）

## 通知履歴
- #2841,#2842,#2843:1-2日
"""
        start, end = parse_heartbeat_config(content)
        assert start is None
        assert end is None


# ── skip_pattern tests ───────────────────────────────────


class TestSkipPattern:
    """Tests for skip_pattern directive parsing."""

    def test_skip_pattern_parsed(self):
        """skip_pattern directive is correctly parsed."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
skip_pattern: ^\\[\\s*\\]$
args:
  sync: true
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern == "^\\[\\s*\\]$"

    def test_skip_pattern_none_when_absent(self):
        """skip_pattern is None when not specified."""
        content = """\
## Simple
schedule: 0 9 * * *
type: command
tool: simple_tool
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern is None

    def test_empty_skip_pattern_normalized_to_none(self):
        """Empty skip_pattern: line (no value) is normalized to None."""
        content = """\
## Empty
schedule: 0 9 * * *
type: command
tool: some_tool
skip_pattern:
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern is None

    def test_invalid_regex_skip_pattern_normalized_to_none(self, caplog):
        """Invalid regex in skip_pattern is warned and set to None."""
        content = """\
## Bad Regex
schedule: 0 9 * * *
type: command
tool: some_tool
skip_pattern: [unterminated
"""
        with caplog.at_level(logging.WARNING):
            tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern is None
        assert "Invalid skip_pattern" in caplog.text

    def test_skip_pattern_double_quoted_stripped(self):
        """Double-quoted skip_pattern has quotes stripped (YAML-like syntax)."""
        content = """\
## Check
schedule: */5 * * * *
type: command
command: /path/to/script.sh
skip_pattern: "NEW_MENTIONS: 0"
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern == "NEW_MENTIONS: 0"

    def test_skip_pattern_single_quoted_stripped(self):
        """Single-quoted skip_pattern has quotes stripped."""
        content = """\
## Check
schedule: */5 * * * *
type: command
command: /path/to/script.sh
skip_pattern: 'No new messages'
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern == "No new messages"

    def test_skip_pattern_quotes_preserved_when_inner_quotes(self):
        """Quotes are preserved when inner content contains the same quote char."""
        content = """\
## Check
schedule: */5 * * * *
type: command
command: /path/to/script.sh
skip_pattern: "status": "ACTIVE"
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern == '"status": "ACTIVE"'

    def test_skip_pattern_with_tool_and_args(self):
        """skip_pattern works alongside tool and args."""
        content = """\
## Full
schedule: */5 * * * *
type: command
tool: chatwork_unreplied
skip_pattern: ^\\[\\s*\\]$
args:
  sync: true
  sync_limit: 10
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].tool == "chatwork_unreplied"
        assert tasks[0].skip_pattern == "^\\[\\s*\\]$"
        assert tasks[0].args == {"sync": True, "sync_limit": 10}


# ── trigger_heartbeat tests ──────────────────────────────


class TestTriggerHeartbeat:
    """Tests for trigger_heartbeat directive parsing."""

    def test_trigger_heartbeat_default_true(self):
        """trigger_heartbeat defaults to True when not specified."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is True

    def test_trigger_heartbeat_false(self):
        """trigger_heartbeat: false is parsed correctly."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
trigger_heartbeat: false
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is False

    def test_trigger_heartbeat_no(self):
        """trigger_heartbeat: no is treated as False."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
trigger_heartbeat: no
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is False

    def test_trigger_heartbeat_zero(self):
        """trigger_heartbeat: 0 is treated as False."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
trigger_heartbeat: 0
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is False

    def test_trigger_heartbeat_true_explicit(self):
        """trigger_heartbeat: true is parsed correctly."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
trigger_heartbeat: true
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is True

    def test_trigger_heartbeat_with_skip_pattern(self):
        """trigger_heartbeat works alongside skip_pattern."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
skip_pattern: ^\\[\\s*\\]$
trigger_heartbeat: false
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].skip_pattern == "^\\[\\s*\\]$"
        assert tasks[0].trigger_heartbeat is False

    def test_trigger_heartbeat_case_insensitive(self):
        """trigger_heartbeat: False (capitalized) is treated as False."""
        content = """\
## Check
schedule: */5 * * * *
type: command
tool: check_something
trigger_heartbeat: False
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].trigger_heartbeat is False


# ── Blank template format tests ──────────────────────────


class TestBlankTemplateFormat:
    """Tests for the updated blank cron.md template."""

    def test_blank_template_parses_correctly(self):
        """Updated blank template with schedule: lines parses correctly."""
        content = (Path(__file__).resolve().parents[3] / "templates/ja/anima_templates/_blank/cron.md").read_text()
        # Replace {name} placeholder
        content = content.replace("{name}", "test")
        tasks = parse_cron_md(content)
        # Active section has 2 tasks (commented-out ones are excluded)
        assert len(tasks) == 2
        assert tasks[0].name == "毎朝の業務計画"
        assert tasks[0].schedule == "0 9 * * *"
        assert tasks[0].type == "llm"
        assert tasks[1].name == "週次振り返り"
        assert tasks[1].schedule == "0 17 * * 5"
        assert tasks[1].type == "llm"

    def test_blank_weekly_review_runs_on_friday(self):
        """The blank template's weekly review uses POSIX 5 = Friday."""
        content = (Path(__file__).resolve().parents[3] / "templates/ja/anima_templates/_blank/cron.md").read_text()
        tasks = parse_cron_md(content.replace("{name}", "test"))
        trigger = parse_schedule(tasks[1].schedule)
        assert trigger is not None
        sunday_noon = datetime(2026, 11, 29, 12, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
        fire = trigger.get_next_fire_time(None, sunday_noon)
        assert fire is not None
        # The trigger fires in its own timezone; the weekday and time are read there.
        assert fire.strftime("%A %H:%M") == "Friday 17:00"

    def test_blank_template_schedules_are_valid(self):
        """All schedules in the blank template are valid cron expressions."""
        content = (Path(__file__).resolve().parents[3] / "templates/ja/anima_templates/_blank/cron.md").read_text()
        content = content.replace("{name}", "test")
        tasks = parse_cron_md(content)
        for task in tasks:
            if task.schedule:
                trigger = parse_schedule(task.schedule)
                assert trigger is not None, f"Invalid schedule for {task.name}: '{task.schedule}'"

    def test_h3_heading_schedule_not_parsed(self):
        """H3 heading with cron expression should NOT be parsed as schedule."""
        content = """\
## Bad Task
### */5 * * * *
type: command
command: echo hello
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == ""  # Should NOT have schedule
        assert tasks[0].name == "Bad Task"

    def test_natural_language_schedule_not_parsed(self):
        """Natural language time like '09:00' should NOT be a valid schedule."""
        assert parse_schedule("09:00") is None
        assert parse_schedule("毎週金曜 17:00") is None
        assert parse_schedule("every 5 minutes") is None


# ── Inline comment stripping tests ───────────────────────


class TestInlineCommentStripping:
    """Tests for stripping inline comments from directive values."""

    def test_schedule_with_inline_comment(self):
        """Inline comment after schedule is stripped."""
        content = """\
## Task
schedule: 0 10 * * 1,4  # 毎週月・木 10:00 JST
type: llm
Do something.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == "0 10 * * 1,4"

    def test_type_with_inline_comment(self):
        """Inline comment after type is stripped."""
        content = """\
## Task
schedule: 0 9 * * *
type: llm  # LLM判断が必要
Do something.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].type == "llm"

    def test_command_with_inline_comment(self):
        """Inline comment after command is stripped."""
        content = """\
## Task
schedule: 0 2 * * *
type: command
command: /usr/bin/backup.sh  # nightly backup
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].command == "/usr/bin/backup.sh"

    def test_tool_with_inline_comment(self):
        """Inline comment after tool is stripped."""
        content = """\
## Task
schedule: 0 9 * * *
type: command
tool: health_check  # ヘルスチェック
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].tool == "health_check"

    def test_hash_without_leading_space_preserved(self):
        """Hash without leading space is NOT treated as comment (safety)."""
        content = """\
## Task
schedule: 0 9 * * *
type: command
command: echo#nocomment
"""
        tasks = parse_cron_md(content)
        assert tasks[0].command == "echo#nocomment"


# ── YAML list prefix stripping tests ─────────────────────


class TestYamlListPrefixStripping:
    """Tests for stripping YAML list prefix '- ' from directive lines."""

    def test_yaml_list_prefix_schedule(self):
        """YAML list prefix '- ' before schedule: is stripped."""
        content = """\
## Task
- schedule: 0 9 * * *
- type: llm
Do something.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == "0 9 * * *"
        assert tasks[0].type == "llm"

    def test_yaml_list_prefix_command(self):
        """YAML list prefix '- ' before command: is stripped."""
        content = """\
## Task
- schedule: 0 2 * * *
- type: command
- command: /usr/bin/backup.sh
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].command == "/usr/bin/backup.sh"

    def test_markdown_list_in_description_preserved(self):
        """Markdown list items in description are preserved (not stripped)."""
        content = """\
## Task
schedule: 0 9 * * *
type: llm
Do these things:
- Check the logs
- Review PRs
- Update docs
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert "- Check the logs" in tasks[0].description
        assert "- Review PRs" in tasks[0].description


# ── Combined tolerance tests ─────────────────────────────


class TestCombinedTolerances:
    """Tests for combined format tolerance (YAML prefix + inline comments)."""

    def test_yaml_list_prefix_plus_inline_comment(self):
        """Both YAML list prefix AND inline comment are handled together."""
        content = """\
## Task
- schedule: 0 10 * * 1,4  # 毎週月・木
- type: llm  # LLM型
Do something.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == "0 10 * * 1,4"
        assert tasks[0].type == "llm"


class TestAdditionalHeartbeatConfigFormats:
    def test_active_hours_with_jst_suffix_and_spacing(self):
        content = """# Heartbeat
## 活動時間
8:00 - 23:00（JST）
"""
        start, end = parse_heartbeat_config(content)
        assert start == 8
        assert end == 23

    def test_standard_active_hours_without_heading_marker(self):
        start, end = parse_heartbeat_config("活動時間\n9:00 - 22:00")
        assert start == 9
        assert end == 22

    def test_invalid_hours_inside_active_hours_section_are_ignored(self):
        content = """# Heartbeat
## 活動時間
43:1-2
"""
        start, end = parse_heartbeat_config(content)
        assert start is None
        assert end is None

    def test_english_active_hours_heading(self):
        content = """# Heartbeat
## Active Hours
9:00 - 22:00 (server timezone)
"""
        start, end = parse_heartbeat_config(content)
        assert start == 9
        assert end == 22

    def test_empty_heartbeat_content(self):
        start, end = parse_heartbeat_config("")
        assert start is None
        assert end is None


class TestAdditionalScheduleParserCases:
    def test_quiet_parse_suppresses_display_poll_warnings(self, caplog):
        content = "## Notes\nNo schedule\n## Code\nschedule: 0 9 * * *\ntype: llm\n```sh\necho ok\n```"
        tasks = parse_cron_md(content, warn=False)
        assert parse_schedule(tasks[0].schedule, warn=False) is None
        assert parse_schedule(tasks[1].schedule, warn=False) is not None
        assert caplog.records == []

    def test_sunday_start_range_does_not_raise(self):
        """POSIX 0-4 must convert without creating an invalid range."""
        trigger = parse_schedule("30 17 * * 0-4")
        assert trigger is not None
        assert isinstance(trigger, CronTrigger)


class TestPosixDowToApsched:
    def test_wildcard_passthrough(self):
        assert _posix_dow_to_apsched("*") == "*"

    def test_single_value(self):
        """POSIX 4 (Thu) → ISO 3."""
        assert _posix_dow_to_apsched("4") == "3"

    def test_single_value_monday(self):
        """POSIX 1 (Mon) → ISO 0."""
        assert _posix_dow_to_apsched("1") == "0"

    def test_single_value_sunday_posix0(self):
        """POSIX 0 (Sun) → ISO 6."""
        assert _posix_dow_to_apsched("0") == "6"

    def test_single_value_sunday_posix7(self):
        """POSIX 7 (Sun alias) → ISO 6."""
        assert _posix_dow_to_apsched("7") == "6"

    def test_comma_separated(self):
        """POSIX '1,4' (Mon,Thu) → ISO '0,3'."""
        assert _posix_dow_to_apsched("1,4") == "0,3"

    def test_normal_range_no_wrap(self):
        """POSIX '1-5' (Mon–Fri) → ISO '0-4'."""
        assert _posix_dow_to_apsched("1-5") == "0-4"

    def test_sunday_start_range(self):
        """POSIX '0-4' (Sun–Thu) → ISO '6,0-3'."""
        assert _posix_dow_to_apsched("0-4") == "6,0-3"

    def test_full_week_range(self):
        result = _posix_dow_to_apsched("0-6")
        trigger = parse_schedule(f"0 9 * * {result}")
        assert trigger is not None

    def test_range_ending_at_sunday(self):
        """POSIX '5-7' (Fri–Sun) → ISO '4-6'."""
        assert _posix_dow_to_apsched("5-7") == "4-6"

    def test_step_normal_range(self):
        """POSIX '1-5/2' (Mon,Wed,Fri) → ISO individual values."""
        assert _posix_dow_to_apsched("1-5/2") == "0,2,4"

    @pytest.mark.parametrize(
        "expr",
        [
            "30 17 * * 0-4",
            "0 9 * * 0",
            "0 9 * * 0-6",
            "0 9 * * 5-7",
        ],
    )
    def test_parse_schedule_accepts_sunday_ranges(self, expr: str):
        trigger = parse_schedule(expr)
        assert trigger is not None, f"parse_schedule({expr!r}) returned None"

    def test_quoted_schedule_with_inline_comment(self):
        """Quoted schedule with inline comment: both quotes and comment stripped."""
        content = """\
## Task
schedule: "0 9 * * *"  # daily
type: llm
Do something.
"""
        tasks = parse_cron_md(content)
        assert len(tasks) == 1
        assert tasks[0].schedule == "0 9 * * *"


# ── Template cron examples (4 locales) ───────────────────

_TEMPLATES_ROOT = Path(__file__).resolve().parents[3] / "templates"
_LOCALES = ("ja", "en", "ko", "zh")
_SCHEDULE_LINE_RE = re.compile(r"^\s*(?:✅\s*)?schedule:\s*(?P<expr>.+?)\s*$")
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def _schedule_exprs(lines: list[str]) -> list[str]:
    """Return cron expressions from ``schedule:`` lines, without trailing notes.

    Format-description lines such as ``schedule: 分 時 日 月 曜日`` and lines
    marked as wrong examples (``❌``) are left out.
    """
    exprs: list[str] = []
    for line in lines:
        match = _SCHEDULE_LINE_RE.match(line)
        if not match:
            continue
        expr = re.split(r"\s+(?:←|#)", match.group("expr"), maxsplit=1)[0].strip().strip('"')
        if expr[:1] and (expr[0].isdigit() or expr[0] == "*"):
            exprs.append(expr)
    return exprs


class TestTemplateCronExamples:
    """Every cron example shipped in the templates is a valid POSIX expression."""

    @pytest.mark.parametrize("locale", _LOCALES)
    def test_blank_cron_schedule_lines_parse(self, locale: str):
        path = _TEMPLATES_ROOT / locale / "anima_templates/_blank/cron.md"
        exprs = _schedule_exprs(path.read_text(encoding="utf-8").splitlines())
        assert len(exprs) == 4  # 2 active tasks + 2 commented-out examples
        for expr in exprs:
            assert parse_schedule(expr, warn=False) is not None, f"{locale}: {expr!r}"
        assert "0 17 * * 5" in exprs
        assert "0 9 * * 1-5" in exprs

    @pytest.mark.parametrize("locale", _LOCALES)
    def test_cron_skill_fenced_schedule_lines_parse(self, locale: str):
        path = _TEMPLATES_ROOT / locale / "common_skills/cron-management/SKILL.md"
        blocks = _FENCE_RE.findall(path.read_text(encoding="utf-8"))
        exprs = _schedule_exprs([line for block in blocks for line in block.splitlines()])
        assert len(exprs) >= 10
        for expr in exprs:
            assert parse_schedule(expr, warn=False) is not None, f"{locale}: {expr!r}"

    def test_templates_use_posix_weekday_numbers(self):
        wrong = ("0=月", "0=Mon", "0=월", "0=周一")
        hits = [
            f"{path.relative_to(_TEMPLATES_ROOT)}: {marker}"
            for path in sorted(_TEMPLATES_ROOT.rglob("*.md"))
            for marker in wrong
            if marker in path.read_text(encoding="utf-8")
        ]
        assert hits == []

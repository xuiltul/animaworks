<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/memory/index.md -->
<!-- i18n: source-sha256=02bf486dc725f4d648b4120387802ed1719169decf927a37d32a00ae296057a4 generated=2026-12-15 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Memory System

AnimaWorks stores memory in files. Animas bring relevant material into context when needed and decide how to write, consolidate and organize records.

## Correspondence with the Human Memory Model

| Human Memory | AnimaWorks | Role |
|---|---|---|
| Working memory | LLM context | Temporarily holds information needed for current decisions. |
| Episodic memory | `episodes/` | Records what happened and when, in chronological order. |
| Semantic memory | `knowledge/` | Holds knowledge, lessons, and policies derived from experience. |
| Procedural memory | `procedures/`, `skills/` | Holds how to perform tasks and reusable procedures. |
| Structured facts | `facts/` | Existing facts remain searchable. New facts are no longer extracted automatically. |

See [runtime context](priming.md) and [file search](retrieval.md) for the two ways to access information.

## Memory Directory

Each Anima's memory area is located under `~/.animaworks/animas/{name}/`.

| Directory | Role |
|---|---|
| `episodes/` | Episodic records of daily events and work. |
| `knowledge/` | Semantic memory. Holds knowledge, lessons, policies, etc., in Markdown. |
| `procedures/` | Holds procedures in Markdown, and tracks confidence and versions using execution results. |
| `facts/` | Stores atomic facts in date-based JSONL files. |
| `skills/` | Holds reusable skill documents for procedures and tool usage. |
| `state/` | Holds status data such as current status and entity registry that can be reconstructed from facts. |
| `shortterm/` | Holds short-term data and streaming journals during sessions. |

Interpersonal profiles are placed in the shared area at `shared/users/` and are referenced separately from Anima-specific long-term memory.

## Frontmatter

Markdown files in `knowledge/` and `procedures/` can have YAML frontmatter. `core/memory/frontmatter.py` handles common read/write, repair, and default value completion. It is not a closed schema with uniformly required keys, but metadata that depends on content and purpose.

In `knowledge/`, maintenance uses `created_at`, `updated_at`, `confidence`, `source_episodes`, `auto_consolidated` and `version`. Reports update `success_count`, `failure_count` and confidence. `valid_from` and `valid_until` limit validity. `description` summarizes the entry. See [runtime context](priming.md).

In `procedures/`, `description`, `confidence`, `success_count`, `failure_count`, `version`, `created_at`, and `updated_at` are used to describe procedures and track usage results. `auto_distilled` indicates procedures created by automatic distillation, and `protected` is a protection designation. `core/memory/skill_metadata.py` handles procedure metadata in a common format with the skill catalog. If `description` is absent, it can be supplemented from the document's `## 概要`. `core/skills/loader.py` handles loading metadata for skill documents.

See [configuration](../reference/config.md) for defaults and [memory review](consolidation.md) for maintaining records and tracking procedure usage.

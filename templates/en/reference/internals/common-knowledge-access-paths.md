# common_knowledge reference paths

The four paths by which Anima accesses common_knowledge, and the mechanism of background RAG index construction.

---

## Overview of reference paths

| # | Path | Type | Anima's awareness |
|---|------|--------|------------|
| 1 | System prompt hint | Automatic | Actively accesses after seeing the hint |
| 2 | `search_memory` tool | Active | Explicit search with scope specification |
| 3 | `read_memory_file` / `write_memory_file` | Active | Direct access with path specification |
| 4 | Claude Code direct file I/O (Mode S) | Active | Direct access via Read/Write etc. |

---

## Path 1: Hint injection into the system prompt

Use `search_memory` when you need knowledge, episodes, activity history or existing facts. Choose `scope="skills"` for skills and `scope="procedures"` for procedures. Check the source with `read_memory_file`. Treat results as reference material and respect permissions and approval requirements.

## Path 2: `search_memory` tool

When Anima calls `search_memory(query="...", scope="common_knowledge")`, it searches common_knowledge using a hybrid of keyword search and vector search.

- **Keyword search**: Text scan of .md files within `~/.animaworks/common_knowledge/`
- **Vector search**: Searches the `shared_common_knowledge` collection
- **Scope specification**: `knowledge` / `episodes` / `procedures` / `common_knowledge` / `skills` / `activity_log` / `all`. Restricted search with `"common_knowledge"`, also included with `"all"` (default)
- **`scope="all"`**: In addition to the various vector search collections, **integrates BM25 results from activity_log via RRF (Reciprocal Rank Fusion)**. Recent action logs also appear as candidates during broad searches

### Usage example
```
search_memory(query="メッセージ 送信", scope="common_knowledge")
search_memory(query="レート制限", scope="all")
```

## Path 3: `read_memory_file` / `write_memory_file`

When Anima calls `read_memory_file(path="common_knowledge/...")`, it detects the path prefix and resolves it to `~/.animaworks/common_knowledge/`.

- **Read**: Accessible to all Anima instances
- **Write**: Accessible to all Anima instances (for accumulating shared knowledge)
- **Path traversal defense**: `is_relative_to` check prevents access outside common_knowledge

### Usage example
```
read_memory_file(path="common_knowledge/00_index.md")
write_memory_file(path="common_knowledge/operations/new-guide.md", content="...")
```

## Path 4: Claude Code direct file I/O (Mode S only)

In Mode S, Anima can directly access `~/.animaworks/common_knowledge/` using Claude Code's built-in tools (Read, Write, Grep, Glob, etc.).

- **Permission**: Allowed as a shared read-only directory via `handler_perms.py`
- **Target mode**: Mode S (Agent SDK) only

---

## Background: RAG index construction

For common_knowledge to be found via vector search, it must be indexed in ChromaDB.

### Index timing

1. **At Anima startup**: When `MemoryManager` is initialized, `_ensure_shared_knowledge_indexed()` is called, detecting changes via SHA-256 hash. If changes exist, re-indexing is performed into the `shared_common_knowledge` collection
2. **Daily at 04:00**: `_run_daily_indexing()` performs incremental index updates on all Anima vector DBs. common_knowledge is also re-indexed at this timing

### Chunking strategy

In the case of `memory_type="common_knowledge"`, chunking is performed using the same **Markdown heading delimiters** as knowledge.

### Collection name

`shared_common_knowledge` (a single collection shared by all Anima instances)

---

## Differences from reference/

| Item | common_knowledge | reference |
|------|-----------------|-----------|
| RAG index | Targeted (`shared_common_knowledge`) | **Not targeted** |
| `search_memory` | Searchable via `knowledge` / `episodes` / `procedures` / `common_knowledge` / `skills` / `activity_log` / `all` (`reference/` is excluded) | Not searchable |
| `read_memory_file` | Readable and writable | **Read-only** |
| Use | Everyday practical guides and decision criteria | Detailed technical reference |
| System prompt | Hint injection present | Hint injection present (separate section) |

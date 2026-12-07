# Memory System Guide

A reference for how Anima's memory works, its types, and how to use them appropriately.
Use this to check how to search, write, and organize memories.

## Overview of Memory

Your memory consists of multiple types that correspond to the memory model of the human brain:

| Memory Type | Directory | Human Equivalent | Content |
|-----------|------------|------------|------|
| **Short-term memory** | `shortterm/` | Working memory | Context of recent conversations |
| **Episodic memory** | `episodes/` | Memory of experiences | What was done and when |
| **Semantic memory** | `knowledge/` | Knowledge | Things learned and know-how |
| **Procedural memory** | `procedures/` | Body-learned procedures | Step-by-step instructions on how to do things |
| **Skills** | `skills/` | Special talents and expertise | Executable procedure documents |

Additionally, there is memory shared across all Anima instances:

| Shared Memory | Path | Content |
|---------|------|------|
| **Shared knowledge** | `common_knowledge/` | Framework reference (including this file itself) |
| **Common skills** | `common_skills/` | Skills available to all Anima instances |
| **Organization shared knowledge** | `shared/common_knowledge/` | Knowledge accumulated by the organization during operations |
| **User profile** | `shared/users/` | Cross-Anima user information |

---

## Short-term Memory (shortterm/）

Holds **the context of recent conversations and sessions**. Equivalent to human working memory.

- Separated by session type via `shortterm/chat/` and `shortterm/heartbeat/` (with subdirectories per `thread_id` as needed)
- Each session-type directory contains `session_state.json` / `session_state.md` and `archive/` (completed or replaced entries are moved to `archive/`)
- When context window usage exceeds a threshold, older portions are automatically externalized
- For streaming execution, checkpoints recording tool completion positions (for reconnection and retry) are also managed at the same level
- Used to maintain context across sessions
- During daily housekeeping, archives related to short-term memory have a retention limit (adjustable via configuration)

You do not need to manipulate short-term memory directly. The framework manages it automatically.

---

## Episodic Memory (episodes/）

**Daily log of "what was done and when"**. Equivalent to human experiential memory.

- Automatically recorded in date-based files (e.g., `2026-03-09.md`). **Date-prefix plus suffix** patterns like `2026-03-09_topic.md` are also handled for splitting within the same day
- Consolidation's episode collection reads files matching the above pattern within a recent 24-hour window and splits entries by headings in the `## HH:MM — タイトル` format. Files without headings are treated as a single entry based on modification time (mtime)
- Used to recall "what was I doing last week" or "have I handled this issue before"
- Daily and weekly Consolidation (memory consolidation) performs summarization and knowledge extraction through Anima's own tool loop (described later)

### Writing Memories

```
write_memory_file(path="episodes/2026-03-09.md", content="...")
```

### Searching Memories

```
search_memory(query="Slack API接続テスト", scope="episodes")
```

---

## Semantic memory (knowledge/）

**Learned knowledge, know-how, and patterns**. Corresponds to what humans "know".

- Lessons and patterns extracted from episodes
- Technical notes, response policies, judgment criteria
- Automatically accumulated through Consolidation, and can also be actively written by yourself
- Legacy-format files are migrated to YAML frontmatter on first load (`knowledge/.migrated` marker)

Examples:
- "Slack API rate limits are Tier 1 at 1req/sec」
- "This client tends to contact us on Mondays"
- "Pre-deployment checklist"

### Writing Memories

```
write_memory_file(path="knowledge/slack-api-notes.md", content="...")
```

### Searching Memories

```
search_memory(query="Slack API レート制限", scope="knowledge")
```

---

## Procedural memory (procedures/）

**Step-by-step procedure documents for "how to do it"**. Corresponds to procedures humans have "learned by body".

- Problem-solving procedures, workflows for routine work
- **Not as fully protected as skills**: can be subject to the forgetting pipeline based on metadata (procedure-specific rules described later)
- Version history remains in `archive/`, and old versions are pruned once they exceed a certain count (also linked with the number of procedure archives retained by the forgetting engine)

Examples:
- "SSL certificate renewal procedure"
- "Onboarding procedure for a new Anima"
- "Escalation procedure during production incidents"

### Writing Memories

```
write_memory_file(path="procedures/ssl-renewal.md", content="...")
```

### Searching Memories

```
search_memory(query="SSL証明書 更新", scope="procedures")
```

---

## Skills (skills/）

**Executable procedure documents and tool usage guides**. Corresponds to "special skills".

- There are personal skills (`skills/`) and shared skills (`common_skills/`)
- Read needed skills via active skill context, Skill Router, Skill Hub, or `read_memory_file(path="...")`
- You do not need to always read the entire skill body. First look at the name, description, and pointer, and read the body only when needed
- `procedures/` with a proven track record may be promoted as a quarantine skill
- **Always exempt from forgetting in the vector store** (`skills` / `shared_users` types are protected)

### Checking Skills

```
read_memory_file(path="skills/newstaff/SKILL.md")  # スキルの全文を取得
```

### Creating Skills

```
create_skill(skill_name="deploy-procedure", description="本番デプロイ手順", body="...")
```

---

## Automatic memory processes

compact's automatic recall includes sender information, incomplete tasks, explicitly specified resident pointers, recent send history, and unnotified items for humans. For conversation and task requests or questions, it searches related knowledge, and for heartbeat, cron, and inbox, it also retrieves recent activity and episodes within the common configuration limit. Broad graph expansion is not automatically injected; use explicit search when needed. `priming.max_tokens` defaults to 2,000, and notifications and mandatory resident rules are retained separately.

Search when past instructions, customer information, or ongoing work is needed. There is no need to ritually search on every response or report success on every use. Read the body of skills and procedures when needed. Only explicitly specified memories are automatically resident; `[IMPORTANT]` alone does not constitute a resident specification.

For actions with side effects, permission, approval, and duplicate-execution prevention apply. Untrusted search results are separated from trusted context.

Daily consolidation only generates episodes and does not rewrite knowledge (except for consolidation of project archives). Activity raw records and memory originals are retained. Weekly and monthly changes, low activation, and automatic generation of facts are also disabled by default. Indexing, repair, and reading of existing facts are maintained. Optional maintenance also preserves customer-specific details, sources, and safety rules. Skipping or no changes is normal and is not a reason for retry.

Curator promotion and retirement are proposal-only by default. Safety blocks can be quarantined immediately, and explicit operator action is also possible. Usage result counts are diagnostic material and do not prove work quality.

---

## Choosing Between Memory Tools

| What you want to do | Tool | Example |
|------------|--------|-----|
| Search memories by keyword | `search_memory` | `search_memory(query="API設定", scope="all")` |
| Read a specific file | `read_memory_file` | `read_memory_file(path="knowledge/api-notes.md")` |
| Write a memory | `write_memory_file` | `write_memory_file(path="knowledge/new-insight.md", content="...")` |
| Organize unneeded memories | `archive_memory_file` | `archive_memory_file(path="knowledge/outdated.md")` |

### Choosing a scope (search range)

| scope | Search target | When to use |
|-------|---------|----------|
| `knowledge` | Knowledge and know-how | "Do I know anything about this?" |
| `episodes` | Past activity logs | "Have I done this before?" |
| `procedures` | Procedure documents | "What are the steps for this task?" |
| `common_knowledge` | Shared references | "What are the framework specifications?" |
| `skills` | Skills and common skills (vector search) | "What skills can I use for this task?" |
| `activity_log` | Recent activity logs (tool results, messages, etc.) | "Content of the email I just read" or "the search results from earlier" |
| `all` | All of the above (vector search + activity_log BM25 integrated via RRF) | When you want to search broadly |

---

## How RAG (Vector Search) Works

RAG (Retrieval-Augmented Generation) is used to search memory:

1. **Indexing**: `knowledge/`, `episodes/`, `procedures/`, shared `common_knowledge/`, and others are chunked and stored via embedding in a vector store (Chroma by default, in a persistent directory for each Anima). File hashes are stored in `index_meta.json`, and **only changed files** are updated via diff.
2. **Separate collection for conversation summaries**: Read `state/conversation.json`’s **`compressed_summary`**, chunk by `### ` heading, and load into a **dedicated collection** (`memory_type: conversation_summary` / metadata `source: conversation_gist`). Separate from the regular knowledge index, it allows compressed notes from long-term chats to be included in search.
3. **`.ragignore`**: Write glob-like patterns in `~/.animaworks/`, directly under the data directory (`.ragignore`), and matching paths will be excluded from indexing (comment lines `#` are allowed).
4. **Embedding Model**: `config.json`’s `rag.embedding_model` (`intfloat/multilingual-e5-small` if unset). The vector DB (ChromaDB) is owned by each Anima’s root process; other processes deliver requests to root via the server’s internal API (`/api/internal/vector`). Embedding and reranking are computed in one place on the server.
5. **Search**: Vector search and BM25 keyword search run in parallel, their rankings are combined using RRF, and the top candidates are reranked by a cross-encoder. The `rag.min_retrieval_score` in `config.json` can set a lower bound for results. The same lower bound is resolved for searches via Priming or tools.

6. **Incremental Updates and Rebuilding**: In addition to re-indexing in response to file changes, **index rebuilding** runs after daily/weekly/monthly lifecycles to ensure consistency. If RAG inconsistencies are detected, repair can quarantine `vectordb` and rebuild.

RAG is used automatically when `search_memory` is called. There is no need to think about how it works, but  
**Tips for improving search accuracy**:
- Use queries that include specific keywords
- When writing memories, make the title and content clear (the filename affects keyword priority in Priming)
- Keep related information together in the same file

<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/architecture/prompt.md -->
<!-- i18n: source-sha256=e7093919e1f8d8d97d2cc574f284549a8301ce6f61120d6ead4afb18ff7b42e5 generated=2026-11-29 engine=local model=deepseek-v4.1-flash-1017-abl translator=2 -->

> Confirmed commit: b304b7dc

# Building the system prompt

`core/prompt/builder.py` builds the system prompt based on memory, execution mode, trigger, and the current request, and `core/prompt/assembler.py` assembles sections with XML boundary tags to fit within the budget. Fixed parts are grouped at the beginning, with status information that changes each turn placed afterward.

## Section structure and order

The builder creates six logical groups. The assembly order is groups 1, 2, 4, 5, 6, the skill catalog, and finally the dynamic group 3.

1. **Environment and behavior rules** — runtime information, workspace, Anima's `IDENTITY.md` / `SOUL.md`, `AGENTS.md`, behavior rules.
2. **Anima's own information** — bootstrap status, the company's vision, speciality, permissions.
3. **Memory and capabilities** — memory guide, tool guide matched to trigger / mode, available external tools, active skill context.
4. **Organization and communication** — organizational relationships, internal messages, methods for notifying humans.
5. **Meta configuration** — emotion instructions during chat, and response rules for specific engines.
6. **Current situation** — current time, `current_state.md`, recent resolution, priming, applicable human notifications, short-term memory.

Group 3 gathers information that changes per turn. By treating the preceding groups as a stable prefix, the provider's prompt cache is easier to reuse. When the context window is small, some environment information and optional sections are omitted according to the prompt tier.

## Skills and tool guide

The skill catalog is placed immediately after group 6. In modes other than mode A, Anima-specific and company-trusted skills are listed in the same form every turn, keeping the beginning of the prompt as the same byte sequence across turns. Common skills and procedures are not included in the list and are found via `search_memory`. Only in mode A (LiteLLM), the request text is passed to the skill router and up to 3 relevant candidates are included; if there are no candidates, the same fixed list is used. Probation and auto-created (`auto_created`) skills are not included in the list. In chat, the body of activated skills is also added to the context. In automatic execution, skills that require human approval are excluded from the list.

The tool guide switches according to heartbeat, engines that use MCP, and other engines. Skill bodies and the actual inputs/outputs of tools are loaded on demand, and the system prompt contains the available entry points and necessary rules.

## Budget and handling bloat

The assembler allocates budget based on section priority, and elastic sections are trimmed at the Markdown paragraph level. Individual paragraphs are not cut mid-way, and if the hard ceiling is exceeded, lower-priority rigid sections are also removed. The default normal target is 6,000 tokens, the upper limit is 35% of the context window, and this can be changed via configuration.

The size warning for `AGENTS.md` is added only during consolidation when the configured character-count threshold is exceeded. The routed catalog in mode A also has a count limit. For the full and individual configuration lists, see the [configuration reference](../reference/config.md).

## Template resolution

Markdown templates are placed under `templates/{locale}/`. The `resolve_template_path` of `core/paths.py` is searched in the order of the specified locale, `en`, `ja`, and `_shared`. Runtime template paths based on the distribution format are treated as a compatibility fallback after this search.

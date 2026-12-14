<!-- 自動翻訳ファイル・編集禁止 (AUTO-TRANSLATED, DO NOT EDIT). 正本: docs/ja/architecture/prompt.md -->
<!-- i18n: source-sha256=1383d64cb937181b63dc3d1c56643108606e15747685bb8bc098f189373ab001 generated=2026-12-14 engine=codex model=gpt-6 translator=2 -->

> Confirmed commit: d6bad2fc4

# Building the system prompt

`core/prompt/builder.py` builds the system prompt based on memory, execution mode, trigger, and the current request, and `core/prompt/assembler.py` assembles sections with XML boundary tags to fit within the budget. Fixed parts are grouped at the beginning, with status information that changes each turn placed afterward.

## Section structure and order

Runtime settings, permissions, tools, organization and response settings precede the current state.

1. **Environment and behavior rules** — runtime information, workspace, Anima's `IDENTITY.md` / `SOUL.md`, `AGENTS.md`, behavior rules.
2. **Anima's own information** — bootstrap status, the company's vision, speciality, permissions.
3. **Memory and capabilities** — memory guide, tool guide matched to trigger / mode, available external tools, active skill context.
4. **Organization and communication** — organizational relationships, internal messages, methods for notifying humans.
5. **Meta configuration** — emotion instructions during chat, and response rules for specific engines.
6. **Current situation** — current time, `current_state.md`, recent resolution, priming, applicable human notifications, short-term memory.

Putting changing information last helps providers reuse a cached prefix. Small budgets can omit optional sections.

## Skills and tool guide

Skills and procedures are discovered on demand. Explicitly activated chat skills apply to their thread. Background runs receive a short role, supervisor, direct reports and current work. Detailed personality and company vision are reserved for chat.

The tool guide switches according to heartbeat, engines that use MCP, and other engines. Skill bodies and the actual inputs/outputs of tools are loaded on demand, and the system prompt contains the available entry points and necessary rules.

## Budget and handling bloat

The assembler allocates budget based on section priority, and elastic sections are trimmed at the Markdown paragraph level. Individual paragraphs are not cut mid-way, and if the hard ceiling is exceeded, lower-priority rigid sections are also removed. The default normal target is 6,000 tokens, the upper limit is 35% of the context window, and this can be changed via configuration.

Consolidation warns when `AGENTS.md` is too long.

## Template resolution

Markdown templates are placed under `templates/{locale}/`. The `resolve_template_path` of `core/paths.py` is searched in the order of the specified locale, `en`, `ja`, and `_shared`. Runtime template paths based on the distribution format are treated as a compatibility fallback after this search.

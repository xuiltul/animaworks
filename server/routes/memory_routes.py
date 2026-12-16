from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
import logging
import re
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from core.memory.conversation.memory import ConversationMemory
from core.memory.frontmatter import parse_frontmatter
from core.memory.manager import MemoryManager
from core.time_utils import get_app_timezone
from server.supervisor.process_handle import ProcessState

logger = logging.getLogger("animaworks.routes.memory")

_WIKILINK_PATTERN = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def _make_memory_node_id(rel_key: str, memory_type: str) -> str:
    """Build a stable node ID for the memory graph API."""
    if memory_type == "knowledge":
        return rel_key
    return f"{memory_type}:{rel_key}"


def _running_anima_supervisor(request: Request, name: str) -> Any | None:
    """Return a running Anima-main supervisor without permitting concurrent offline writes."""
    supervisor = getattr(request.app.state, "supervisor", None)
    handle = getattr(supervisor, "processes", {}).get(name) if supervisor is not None else None
    if handle is None:
        return None
    is_alive = getattr(handle, "is_alive", None)
    alive = bool(is_alive()) if callable(is_alive) else getattr(handle, "state", None) == ProcessState.RUNNING
    if not alive:
        return None
    if getattr(handle, "state", None) != ProcessState.RUNNING:
        raise HTTPException(status_code=503, detail=f"Anima is shutting down: {name}")
    return supervisor


def _frontmatter_fields(path: Path) -> dict[str, Any]:
    """Read graph-facing metadata, using mtime when created_at is absent."""
    metadata: dict[str, Any] = {}
    try:
        metadata, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to read graph metadata from %s: %s", path, exc)

    created_at = metadata.get("created_at")
    if created_at is None:
        try:
            created_at = datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=get_app_timezone(),
            ).isoformat()
        except OSError:
            created_at = None
    return {
        "created_at": created_at,
        "updated_at": metadata.get("updated_at"),
        "confidence": metadata.get("confidence"),
        "source_episodes": metadata.get("source_episodes", []),
    }


def _build_explicit_graph(anima_dir: Path) -> dict[str, Any]:
    """Map Markdown wikilinks to visible files, preferring exact IDs to stems."""
    root = anima_dir.resolve()
    nodes: dict[str, dict[str, Any]] = {}
    stems: dict[str, str] = {}
    links: dict[str, list[str]] = {}
    for memory_type in ("knowledge", "procedures"):
        source_dir = root / memory_type
        for path in sorted(source_dir.rglob("*.md")):
            try:
                if not path.resolve().is_relative_to(root) or not path.is_file():
                    continue
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError, RuntimeError) as exc:
                logger.warning("Failed to scan wikilinks in %s: %s", path, exc)
                continue
            rel_key = str(path.relative_to(source_dir).with_suffix(""))
            node_id = _make_memory_node_id(rel_key, memory_type)
            nodes[node_id] = {"id": node_id, "memory_type": memory_type, "stem": path.stem, **_frontmatter_fields(path)}
            stems.setdefault(path.stem, node_id)
            links[node_id] = _WIKILINK_PATTERN.findall(content)

    edges = []
    for source, matches in links.items():
        seen: set[str] = set()
        for match in matches:
            key = match.strip().removesuffix(".md")
            target = key if key in nodes else stems.get(key)
            if target is None or target == source or target in seen:
                continue
            seen.add(target)
            edges.append({"source": source, "target": target, "link_type": "explicit", "similarity": 1.0})
    return {"nodes": list(nodes.values()), "edges": edges, "partial": True, "edges_capped": False}


def create_memory_router() -> APIRouter:
    router = APIRouter()

    # ── Episodes ──────────────────────────────────────────

    @router.get("/animas/{name}/episodes")
    async def list_episodes(name: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        return {"files": memory.list_episode_files()}

    @router.get("/animas/{name}/episodes/calendar")
    async def episode_calendar(
        name: str,
        request: Request,
        year: int = Query(..., ge=1, le=9999),
        month: int = Query(..., ge=1, le=12),
    ):
        """Return lightweight episode availability for every day in a month."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        episode_dates = set(memory.list_episode_files())
        days = []
        for day_number in range(1, monthrange(year, month)[1] + 1):
            episode_date = date(year, month, day_number).isoformat()
            has_episode = episode_date in episode_dates
            size_bytes = 0
            if has_episode:
                try:
                    size_bytes = (memory.episodes_dir / f"{episode_date}.md").stat().st_size
                except OSError:
                    has_episode = False
            days.append(
                {
                    "date": episode_date,
                    "has_episode": has_episode,
                    "size_bytes": size_bytes,
                }
            )
        return {"year": year, "month": month, "days": days}

    @router.get("/animas/{name}/episodes/{date}")
    async def get_episode(name: str, date: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        path = memory.episodes_dir / f"{date}.md"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Episode not found")
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise HTTPException(status_code=500, detail=f"Failed to read file: {e}") from None
        return {"date": date, "content": content}

    # ── Knowledge ─────────────────────────────────────────

    @router.get("/animas/{name}/knowledge")
    async def list_knowledge(name: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        return {"files": memory.list_knowledge_files()}

    @router.get("/animas/{name}/knowledge/{topic}")
    async def get_knowledge(name: str, topic: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        path = memory.knowledge_dir / f"{topic}.md"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Knowledge not found")
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise HTTPException(status_code=500, detail=f"Failed to read file: {e}") from None
        return {"topic": topic, "content": content}

    # ── Procedures ────────────────────────────────────────

    @router.get("/animas/{name}/procedures")
    async def list_procedures(name: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        return {"files": memory.list_procedure_files()}

    @router.get("/animas/{name}/procedures/{proc}")
    async def get_procedure(name: str, proc: str, request: Request):
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)
        path = memory.procedures_dir / f"{proc}.md"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Procedure not found")
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise HTTPException(status_code=500, detail=f"Failed to read file: {e}") from None
        return {"name": proc, "content": content}

    # ── Conversation ──────────────────────────────────────

    @router.get("/animas/{name}/conversation")
    async def get_conversation(name: str, request: Request):
        """View current conversation state."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        # Read model config from anima directory
        from core.config.models import load_model_config

        model_config = load_model_config(anima_dir)

        conv = ConversationMemory(anima_dir, model_config)
        state = conv.load()
        return {
            "anima": name,
            "total_turn_count": state.total_turn_count,
            "raw_turns": len(state.turns),
            "compressed_turn_count": state.compressed_turn_count,
            "has_summary": bool(state.compressed_summary),
            "summary_preview": (state.compressed_summary[:300] if state.compressed_summary else ""),
            "total_token_estimate": state.total_token_estimate,
            "turns": [
                {
                    "role": t.role,
                    "content": (t.content[:200] + "..." if len(t.content) > 200 else t.content),
                    "timestamp": t.timestamp,
                    "token_estimate": t.token_estimate,
                }
                for t in state.turns
            ],
        }

    # NOTE: /conversation/full has been removed.
    # Use GET /animas/{name}/conversation/history (sessions.py) instead,
    # which reads from the permanent activity_log.

    @router.delete("/animas/{name}/conversation")
    async def clear_conversation(name: str, request: Request):
        """Clear conversation history for a fresh start."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        from core.config.models import load_model_config

        model_config = load_model_config(anima_dir)

        supervisor = _running_anima_supervisor(request, name)
        if supervisor is not None:
            return await supervisor.send_request(name, "clear_conversation", {})

        conv = ConversationMemory(anima_dir, model_config)
        await conv.aclear()
        return {"status": "cleared", "anima": name}

    @router.post("/animas/{name}/conversation/compress")
    async def compress_conversation(name: str, request: Request):
        """Manually trigger conversation compression."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        from core.config.models import load_model_config

        model_config = load_model_config(anima_dir)

        supervisor = _running_anima_supervisor(request, name)
        if supervisor is not None:
            return await supervisor.send_request(name, "compress_conversation", {})

        conv = ConversationMemory(anima_dir, model_config)
        compressed = await conv.compress_if_needed()
        state = conv.load()
        return {
            "compressed": compressed,
            "anima": name,
            "total_turn_count": state.total_turn_count,
            "total_token_estimate": state.total_token_estimate,
        }

    # ── Stats ─────────────────────────────────────────────

    @router.get("/animas/{name}/memory/graph")
    async def memory_graph(name: str, request: Request):
        """Return the explicit-link memory graph for UI display."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        return _build_explicit_graph(anima_dir)

    @router.get("/animas/{name}/memory/stats")
    async def memory_stats(name: str, request: Request):
        """Return memory storage statistics for an anima."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        memory = MemoryManager(anima_dir, read_only=True)

        def dir_stats(directory):
            if not directory.exists():
                return {"count": 0, "total_bytes": 0}
            files = list(directory.glob("*.md"))
            return {
                "count": len(files),
                "total_bytes": sum(f.stat().st_size for f in files),
            }

        return {
            "anima": name,
            "episodes": dir_stats(memory.episodes_dir),
            "knowledge": dir_stats(memory.knowledge_dir),
            "procedures": dir_stats(memory.procedures_dir),
        }

    return router

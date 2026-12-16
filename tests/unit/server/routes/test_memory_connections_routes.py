"""The memory browser must work without publishing legacy facts."""

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from server.routes.memory_routes import create_memory_router


async def test_memory_routes_exclude_legacy_facts(tmp_path):
    app = FastAPI()
    app.state.animas_dir = tmp_path
    app.include_router(create_memory_router())
    facts = tmp_path / "alice" / "facts" / "past.jsonl"
    facts.parent.mkdir(parents=True)
    facts.write_text('{"text":"legacy"}\n')
    before = facts.read_bytes()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for suffix in ("connections", "connections/entity?name=demo"):
            assert (await client.get(f"/animas/alice/memory/{suffix}")).status_code == 404
        stats = await client.get("/animas/alice/memory/stats")
        assert stats.status_code == 200
        assert set(stats.json()) == {"anima", "episodes", "knowledge", "procedures"}
    assert facts.read_bytes() == before
    assert not any("connections" in path for path in app.openapi()["paths"])

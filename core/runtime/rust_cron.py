"""Optional single-dispatch adapter. APScheduler remains the only clock."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from core.schemas import CronTask


@dataclass(frozen=True)
class RustCron:
    binary: Path
    root: Path
    owner: str

    @classmethod
    def for_owner(cls, directory: Path) -> RustCron | None:
        if not isinstance(directory, Path):
            return None
        root = directory.parent.parent
        if not (root / "run" / "cron-v2" / "enabled" / directory.name).is_file():
            return None
        return cls(Path.home() / ".local/libexec/animaworks-v2", root, directory.name)

    async def _invoke(self, verb: str, *args: str, payload: bytes = b"") -> str:
        proc = await asyncio.create_subprocess_exec(
            str(self.binary),
            "bridge",
            verb,
            str(self.root),
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(payload), timeout=12)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            raise RuntimeError(f"Rust cron {verb} failed (exit {proc.returncode})")
        return stdout.decode().strip()

    async def reserve(self, task: CronTask) -> str:
        payload = json.dumps({"name": task.name, "type": task.type, "schedule": task.schedule, "command": task.command})
        claim = await self._invoke("claim", self.owner, payload=payload.encode())
        if claim != "duplicate" and (len(claim) != 32 or not claim.isalnum()):
            raise RuntimeError("Invalid dispatch receipt")
        return claim

    def command(self, claim: str) -> list[str]:
        return [str(self.binary), "bridge", "exec", str(self.root), self.owner, claim]

    async def finish(self, claim: str, success: bool, interrupted: bool) -> None:
        await self._invoke("finish", claim, "uncertain" if interrupted else "done" if success else "failed")

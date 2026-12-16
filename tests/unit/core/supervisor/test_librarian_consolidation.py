from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.anima.factory import TEMPLATES_DIR, create_from_template


@pytest.mark.parametrize("locale", ["ja", "en"])
def test_librarian_template_configuration(tmp_path: Path, locale: str) -> None:
    animas_dir = tmp_path / "animas"
    animas_dir.mkdir()
    with (
        patch("core.anima.factory.ANIMA_TEMPLATES_DIR", TEMPLATES_DIR / locale / "anima_templates"),
        patch("core.anima.factory.BOOTSTRAP_TEMPLATE", tmp_path / "no"),
    ):
        anima_dir = create_from_template(animas_dir, "librarian")

    status = json.loads((anima_dir / "status.json").read_text(encoding="utf-8"))
    assert status == {
        "enabled": True,
        "heartbeat_enabled": False,
        "role": "general",
        "speciality": "librarian",
    }
    assert list((anima_dir / "skills").iterdir()) == []
    assert "{name}" not in (anima_dir / "IDENTITY.md").read_text(encoding="utf-8")
    assert "schedule:" not in (anima_dir / "cron.md").read_text(encoding="utf-8")

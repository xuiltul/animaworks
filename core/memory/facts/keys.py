"""Read legacy entity aliases without building an index."""

import re
from pathlib import Path

_NORMALIZE_RE = re.compile(r"[^0-9A-Za-z\u3040-\u30ff\u3400-\u9fff+&'-]+")


def normalize_entity_key(value: object) -> str:
    """Normalize an entity/alias into the stable registry key space."""
    text = str(value or "").replace("’", "'")
    text = _NORMALIZE_RE.sub(" ", text).strip().casefold()
    return " ".join(part for part in text.split() if part)


def entity_registry_path(anima_dir: Path) -> Path:
    return Path(anima_dir) / "state" / "entity_registry.json"

from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of AnimaWorks core/server, licensed under Apache-2.0.
# See LICENSE for the full license text.

"""Channel A: Sender profile lookup."""

import logging
from pathlib import Path

from core.config.file_access_policy import find_denied_root, load_denied_roots
from core.memory.peer_profiles import peer_profile_path

logger = logging.getLogger("animaworks.priming")


async def channel_a_sender_profile(anima_dir: Path, sender_name: str) -> str:
    """Point to permitted profiles without reading or injecting their contents."""
    from core.paths import get_shared_dir

    if (
        not sender_name
        or Path(sender_name).name != sender_name
        or sender_name in {".", ".."}
        or any(ord(c) < 32 for c in sender_name)
    ):
        return ""
    shared_users_dir = (get_shared_dir() / "users").resolve()
    profile_path = (shared_users_dir / sender_name / "index.md").resolve()
    if not profile_path.is_relative_to(shared_users_dir):
        return ""
    denied_roots = load_denied_roots(anima_dir)
    paths = (profile_path, peer_profile_path(anima_dir, sender_name))
    return "\n".join(
        str(path) for path in paths if path and find_denied_root(path, denied_roots) is None and path.is_file()
    )

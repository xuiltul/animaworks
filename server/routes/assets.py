from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0
import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, field_validator

from core.anima.workspace_files import IDENTITY_FILE
from core.i18n import t
from core.platform.tasks import spawn
from server.events import emit
from server.routes.attachment_preview import AttachmentPreviewError, preview_attachment
from server.routes.media_proxy import proxy_external_image

logger = logging.getLogger("animaworks.routes.assets")

_UNSET = object()

# ── Slack avatar helper ──────────────────────────────────────────────

_SLACK_AVATAR_DIR = Path(__file__).resolve().parents[2] / "assets" / "slack-avatars"
_SLACK_ICON_SIZE = 512

_BUSTUP_CANDIDATES = [
    "avatar_bustup_realistic.png",
    "avatar_bustup.png",
]


def _update_slack_avatar(anima_name: str, assets_dir: Path, *, force: bool = False) -> bool:
    """Crop bustup image to square and save to slack-avatars/ directory.

    Skips if a hand-crafted avatar already exists (git-tracked) unless
    *force* is True.  Returns True if the avatar was updated.
    """
    _SLACK_AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _SLACK_AVATAR_DIR / f"{anima_name}.png"
    if out_path.is_file() and not force:
        logger.debug("Slack avatar already exists for '%s'; skipping auto-generation", anima_name)
        return False

    src: Path | None = None
    for candidate in _BUSTUP_CANDIDATES:
        p = assets_dir / candidate
        if p.is_file():
            src = p
            break
    if src is None:
        return False

    from PIL import Image

    with Image.open(src) as img:
        img = img.convert("RGB")
        w, h = img.size
        if h > w:
            cropped = img.crop((0, 0, w, w))
        elif w > h:
            offset = (w - h) // 2
            cropped = img.crop((offset, 0, offset + h, h))
        else:
            cropped = img
        resized = cropped.resize((_SLACK_ICON_SIZE, _SLACK_ICON_SIZE), Image.LANCZOS)

    resized.save(out_path, format="PNG", optimize=True)
    logger.info("Slack avatar updated: %s (%s -> %s)", anima_name, src.name, out_path)
    return True


_ASSET_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
}

_ATTACHMENT_CONTENT_TYPES = {
    **_ASSET_CONTENT_TYPES,
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
    ".csv": "text/csv; charset=utf-8",
    # Audio
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    # Video
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    # Plain-text family — deliberately never text/html or text/markdown so
    # browsers do not interpret the content.
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".markdown": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".json": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".yml": "text/plain; charset=utf-8",
    ".toml": "text/plain; charset=utf-8",
    ".ini": "text/plain; charset=utf-8",
    ".py": "text/plain; charset=utf-8",
    ".js": "text/plain; charset=utf-8",
    ".ts": "text/plain; charset=utf-8",
    ".sh": "text/plain; charset=utf-8",
    ".sql": "text/plain; charset=utf-8",
    ".xml": "text/plain; charset=utf-8",
    # Office (preview API only; always served as attachment)
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xlsm": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

_ATTACHMENT_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp"})
_ATTACHMENT_TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".log",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".py",
        ".js",
        ".ts",
        ".sh",
        ".sql",
        ".xml",
    }
)
_ATTACHMENT_AUDIO_SUFFIXES = frozenset({".mp3", ".m4a", ".aac", ".wav", ".ogg", ".oga", ".opus", ".flac"})
_ATTACHMENT_VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".webm"})
_ATTACHMENT_INLINE_SUFFIXES = frozenset(
    {
        *_ATTACHMENT_IMAGE_SUFFIXES,
        *_ATTACHMENT_AUDIO_SUFFIXES,
        *_ATTACHMENT_VIDEO_SUFFIXES,
        *_ATTACHMENT_TEXT_SUFFIXES,
        ".pdf",
        ".csv",
    }
)
_ATTACHMENT_INLINE_CSP = (
    "sandbox; default-src 'none'; img-src 'self' data:; media-src 'self'; style-src 'unsafe-inline'"
)

# Server-side avatar thumbnail sizes (matches client image-cache.js)
# S/M/L are square crops; P/C preserve the original aspect ratio and constrain
# only their named edge for the chat presence panel and call screen.
_THUMB_SIZES: dict[str, int] = {"S": 96, "M": 192, "L": 400, "P": 360, "C": 1100}
_THUMB_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def _resolve_thumbnail(file_path: Path, size_key: str) -> Path | None:
    """Return a WebP thumbnail path for *file_path*, or None to serve original.

    Cache layout: ``<assets>/.thumbs/{filename}.{S|M|L|P|C}.webp``
    Regenerates when the source mtime is newer than the cache.
    On any failure (invalid size, missing Pillow, corrupt image) returns None
    so the caller falls back to the original file without raising.
    """
    key = (size_key or "").upper()
    if key not in _THUMB_SIZES:
        if size_key:
            logger.warning(
                "Invalid size param %r for %s; serving original",
                size_key,
                file_path.name,
            )
        return None

    if file_path.suffix.lower() not in _THUMB_IMAGE_SUFFIXES:
        return None

    target_px = _THUMB_SIZES[key]
    thumbs_dir = file_path.parent / ".thumbs"
    thumb_path = thumbs_dir / f"{file_path.name}.{key}.webp"

    try:
        src_mtime = file_path.stat().st_mtime_ns
        if thumb_path.is_file() and thumb_path.stat().st_mtime_ns >= src_mtime:
            return thumb_path
    except OSError:
        pass

    try:
        from PIL import Image
    except ImportError:
        logger.warning("Pillow not available; serving original for %s", file_path.name)
        return None

    try:
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(file_path) as img:
            if img.mode in ("P", "RGBA", "LA"):
                img = img.convert("RGBA")
            else:
                img = img.convert("RGB")
            w, h = img.size
            if key in {"P", "C"}:
                if key == "P" and w > target_px:
                    new_size = (target_px, max(1, round(h * target_px / w)))
                elif key == "C" and h > target_px:
                    new_size = (max(1, round(w * target_px / h)), target_px)
                else:
                    new_size = (w, h)
                if new_size != img.size:
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
                quality = 82
            else:
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                img = img.crop((left, top, left + side, top + side))
                img = img.resize((target_px, target_px), Image.Resampling.LANCZOS)
                quality = 85
            img.save(thumb_path, format="WEBP", quality=quality)
        logger.debug("Generated thumbnail %s size=%s", thumb_path.name, key)
        return thumb_path
    except Exception as exc:
        logger.warning(
            "Failed to generate thumbnail for %s: %s; serving original",
            file_path.name,
            exc,
        )
        return None


_FACE_SIZES: dict[str, int] = {"S": 96, "M": 192}


def _face_source(assets_dir: Path, emotion: str, style: str) -> Path | None:
    suffix = "_realistic" if style == "realistic" else ""
    stem = "avatar_bustup" if emotion == "neutral" else f"avatar_bustup_{emotion}"
    source = assets_dir / f"{stem}{suffix}.png"
    if source.is_file():
        return source
    fallback = assets_dir / f"icon{suffix}.png"
    return fallback if fallback.is_file() else None


def _face_crop_config(assets_dir: Path, style: str) -> tuple[float, float, float]:
    """Load normalized face crop coordinates, using the checked mei default."""
    # Head and shoulders fit inside the round icon for both anime and realistic bust-ups.
    default = (0.15, 0.0, 0.70)
    path = assets_dir / "face_crop.json"
    if not path.is_file():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        config = data.get(style, data) if isinstance(data, dict) else {}
        if not isinstance(config, dict):
            return default
        x, y, width = (float(config.get(key, fallback)) for key, fallback in zip(("x", "y", "w"), default, strict=True))
        if not all(0 <= value <= 1 for value in (x, y, width)) or width <= 0:
            return default
        return x, y, width
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        logger.warning("Invalid face crop configuration at %s", path)
        return default


def _resolve_face_thumbnail(
    source: Path,
    assets_dir: Path,
    emotion: str,
    style: str,
    size_key: str,
) -> Path:
    """Generate or reuse a cropped WebP face thumbnail."""
    target_px = _FACE_SIZES[size_key]
    thumbs_dir = assets_dir / ".thumbs"
    thumb_path = thumbs_dir / f"face2_{emotion}_{style}.{size_key}.webp"
    crop_path = assets_dir / "face_crop.json"
    newest_source_mtime = source.stat().st_mtime_ns
    if crop_path.is_file():
        newest_source_mtime = max(newest_source_mtime, crop_path.stat().st_mtime_ns)
    if thumb_path.is_file() and thumb_path.stat().st_mtime_ns >= newest_source_mtime:
        return thumb_path

    from PIL import Image

    thumbs_dir.mkdir(parents=True, exist_ok=True)
    is_face = source.name.startswith("avatar_bustup")
    with Image.open(source) as original:
        image = original.convert("RGBA") if original.mode in ("P", "RGBA", "LA") else original.convert("RGB")
        width, height = image.size
        if is_face:
            x, y, crop_width = _face_crop_config(assets_dir, style)
            side = max(1, min(round(crop_width * width), width, height))
            left = max(0, min(round(x * width), width - side))
            top = max(0, min(round(y * height), height - side))
        else:
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((target_px, target_px), Image.Resampling.LANCZOS)
        temporary = thumb_path.with_suffix(".webp.tmp")
        image.save(temporary, format="WEBP", quality=85)
        temporary.replace(thumb_path)
    return thumb_path


class AssetGenerateRequest(BaseModel):
    prompt: str | None = None
    negative_prompt: str = ""
    steps: list[str] | None = None
    skip_existing: bool = True
    image_style: str | None = None


class ExpressionGenerateRequest(BaseModel):
    expression: str
    image_style: str | None = None

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, v: str) -> str:
        from core.schemas import VALID_EMOTIONS

        if v not in VALID_EMOTIONS:
            raise ValueError(f"Invalid expression: {v}. Valid: {', '.join(sorted(VALID_EMOTIONS))}")
        return v


class AssetRegenerateRequest(BaseModel):
    """Regenerate a single pipeline asset step (admin UI)."""

    step: Literal["fullbody", "bustup", "icon", "chibi", "pixel", "3d", "rigging", "animations"]
    image_style: str | None = None
    prompt: str | None = None
    negative_prompt: str = ""


class RemakePreviewRequest(BaseModel):
    style_from: str | None = None
    vibe_strength: float = 0.6
    vibe_info_extracted: float = 0.8
    prompt: str | None = None
    seed: int | None = None
    image_style: str | None = None
    backup_id: str | None = None
    face_reference_url: str | None = None  # URL of a face photo for IP-Adapter
    import_as_is: bool = False  # Import face reference directly as avatar
    num_inference_steps: int = 25  # Diffusers inference step count (quality vs speed)

    @field_validator("face_reference_url")
    @classmethod
    def validate_face_ref_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        from urllib.parse import urlparse

        parsed = urlparse(v)
        if parsed.scheme.lower() != "https":
            raise ValueError("Only HTTPS URLs are allowed for face_reference_url")
        host = (parsed.hostname or "").lower()
        if not host:
            raise ValueError("Invalid URL: missing hostname")
        if host in ("localhost", "127.0.0.1", "::1") or host.startswith(("10.", "192.168.", "172.")):
            raise ValueError("Private network URLs are not allowed")
        return v

    @field_validator("num_inference_steps")
    @classmethod
    def validate_steps(cls, v: int) -> int:
        return max(5, min(100, v))

    @field_validator("vibe_strength", "vibe_info_extracted")
    @classmethod
    def validate_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Value must be between 0.0 and 1.0 (got {v})")
        return v

    @field_validator("backup_id")
    @classmethod
    def validate_backup_id(cls, v: str | None) -> str | None:
        if v is not None and not re.match(r"^assets_backup_\d{8}_\d{6}$", v):
            raise ValueError(f"Invalid backup_id format: {v}. Expected: assets_backup_YYYYMMDD_HHMMSS")
        return v


class RemakeConfirmRequest(BaseModel):
    backup_id: str
    image_style: str | None = None
    preview_file: str | None = None
    fullbody_only: bool = False

    @field_validator("backup_id")
    @classmethod
    def validate_backup_id(cls, v: str) -> str:
        if not re.match(r"^assets_backup_\d{8}_\d{6}$", v):
            raise ValueError(f"Invalid backup_id format: {v}. Expected: assets_backup_YYYYMMDD_HHMMSS")
        return v


def _normalize_asset_steps(steps: list[str] | None) -> list[str] | None:
    """Append the pixel sheet whenever a step updates its identity references."""
    if steps is None:
        return None
    normalized = list(dict.fromkeys(steps))
    if ("bustup" in normalized or "chibi" in normalized) and "pixel" not in normalized:
        normalized.append("pixel")
    return normalized


def _next_preview_counter(assets_dir: Path, is_realistic: bool) -> int:
    """Return the next sequential preview counter."""
    pattern = "_preview_*_realistic.png" if is_realistic else "_preview_*.png"
    existing = sorted(assets_dir.glob(pattern))
    if not existing:
        return 1
    last = existing[-1].stem
    # Extract digits: _preview_003 or _preview_003_realistic
    parts = last.replace("_realistic", "").split("_")
    for p in reversed(parts):
        if p.isdigit():
            return int(p) + 1
    return len(existing) + 1


def _effective_image_config(
    *,
    image_style: str | None = None,
    enable_3d: bool | None = None,
    style_reference: object = _UNSET,
):
    """Load image generation config and apply per-request overrides."""
    from core.config.models import ImageGenConfig, load_config

    try:
        base_config = load_config().image_gen
        updates: dict[str, object] = {}
        if image_style is not None:
            updates["image_style"] = image_style
        if enable_3d is not None:
            updates["enable_3d"] = enable_3d
        if style_reference is not _UNSET:
            updates["style_reference"] = style_reference
        return base_config.model_copy(update=updates)
    except Exception:
        kwargs: dict[str, object] = {}
        if image_style is not None:
            kwargs["image_style"] = image_style
        if enable_3d is not None:
            kwargs["enable_3d"] = enable_3d
        if style_reference is not _UNSET:
            kwargs["style_reference"] = style_reference
        return ImageGenConfig(**kwargs)


def _resolve_attachment_path(animas_dir: Path, name: str, filename: str) -> Path:
    """Resolve an attachment filename the same way for delivery and preview."""
    anima_dir = animas_dir / name
    if not anima_dir.exists():
        raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

    safe_name = Path(filename).name
    if safe_name != filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = anima_dir / "attachments" / safe_name
    if not file_path.exists() or not file_path.is_file():
        tmp_path = animas_dir.parent / "tmp" / "attachments" / safe_name
        if tmp_path.exists() and tmp_path.is_file():
            file_path = tmp_path
        else:
            raise HTTPException(status_code=404, detail="Attachment not found")
    return file_path


def _inline_requested(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def create_assets_router() -> APIRouter:
    router = APIRouter()

    @router.get("/animas/{name}/assets")
    async def list_assets(name: str, request: Request):
        """List available assets for an anima."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        assets_dir = anima_dir / "assets"
        if not assets_dir.exists():
            return {"assets": []}
        return {
            "assets": [{"name": f.name, "size": f.stat().st_size} for f in sorted(assets_dir.iterdir()) if f.is_file()]
        }

    @router.get("/animas/{name}/assets/metadata")
    async def get_asset_metadata(name: str, request: Request):
        """Return structured metadata about a anima's available assets."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        assets_dir = anima_dir / "assets"
        base_url = f"/api/animas/{name}/assets"

        anime_asset_files = {
            "avatar_fullbody": "avatar_fullbody.png",
            "avatar_bustup": "avatar_bustup.png",
            "avatar_icon": "icon.png",
            "avatar_chibi": "avatar_chibi.png",
            "model_chibi": "avatar_chibi.glb",
            "model_rigged": "avatar_chibi_rigged.glb",
        }

        realistic_asset_files = {
            "avatar_fullbody_realistic": "avatar_fullbody_realistic.png",
            "avatar_bustup_realistic": "avatar_bustup_realistic.png",
            "avatar_icon_realistic": "icon_realistic.png",
        }

        # Resolve current display mode from config
        display_mode = "anime"
        try:
            from core.config.models import load_config

            display_mode = load_config().image_gen.image_style or "anime"
        except Exception:
            logger.debug("Best-effort operation failed", exc_info=True)

        result: dict = {
            "name": name,
            "assets": {},
            "assets_realistic": {},
            "animations": {},
            "colors": None,
            "display_mode": display_mode,
        }

        if assets_dir.exists():
            for key, filename_ in anime_asset_files.items():
                path = assets_dir / filename_
                if path.exists():
                    st = path.stat()
                    result["assets"][key] = {
                        "filename": filename_,
                        "url": f"{base_url}/{filename_}?v={int(st.st_mtime)}",
                        "size": st.st_size,
                    }

            for key, filename_ in realistic_asset_files.items():
                path = assets_dir / filename_
                if path.exists():
                    st = path.stat()
                    result["assets_realistic"][key] = {
                        "filename": filename_,
                        "url": f"{base_url}/{filename_}?v={int(st.st_mtime)}",
                        "size": st.st_size,
                    }

            # Icon: before icon_realistic.png existed, pipeline wrote only icon.png — use it as fallback
            # for the other mode's metadata so the gallery does not show "not generated".
            icon_png = assets_dir / "icon.png"
            icon_realistic = assets_dir / "icon_realistic.png"
            if icon_png.is_file() and "avatar_icon_realistic" not in result["assets_realistic"]:
                result["assets_realistic"]["avatar_icon_realistic"] = {
                    "filename": "icon.png",
                    "url": f"{base_url}/icon.png",
                    "size": icon_png.stat().st_size,
                }
            if icon_realistic.is_file() and "avatar_icon" not in result["assets"]:
                result["assets"]["avatar_icon"] = {
                    "filename": "icon_realistic.png",
                    "url": f"{base_url}/icon_realistic.png",
                    "size": icon_realistic.stat().st_size,
                }

            # Scan expression variants
            from core.schemas import VALID_EMOTIONS

            expressions: dict = {}
            for emotion in sorted(VALID_EMOTIONS):
                if emotion == "neutral":
                    continue
                fname = f"avatar_bustup_{emotion}.png"
                path = assets_dir / fname
                if path.exists():
                    st = path.stat()
                    expressions[emotion] = {
                        "filename": fname,
                        "url": f"{base_url}/{fname}?v={int(st.st_mtime)}",
                        "size": st.st_size,
                    }
            result["expressions"] = expressions

            realistic_expressions: dict = {}
            for emotion in sorted(VALID_EMOTIONS):
                if emotion == "neutral":
                    continue
                fname = f"avatar_bustup_{emotion}_realistic.png"
                path = assets_dir / fname
                if path.exists():
                    st = path.stat()
                    realistic_expressions[emotion] = {
                        "filename": fname,
                        "url": f"{base_url}/{fname}?v={int(st.st_mtime)}",
                        "size": st.st_size,
                    }
            result["expressions_realistic"] = realistic_expressions

            for f in sorted(assets_dir.iterdir()):
                if f.is_file() and f.name.startswith("anim_") and f.suffix == ".glb":
                    anim_name = f.stem[len("anim_") :]
                    st = f.stat()
                    result["animations"][anim_name] = {
                        "filename": f.name,
                        "url": f"{base_url}/{f.name}?v={int(st.st_mtime)}",
                        "size": st.st_size,
                    }

        # Extract image_color from IDENTITY.md
        identity_path = anima_dir / IDENTITY_FILE
        if identity_path.exists():
            try:
                text = identity_path.read_text(encoding="utf-8")
                match = re.search(
                    r"(?:\u30a4\u30e1\u30fc\u30b8\u30ab\u30e9\u30fc|image[_ ]?color|\u30ab\u30e9\u30fc)\s*[:\uff1a]\s*.*?(#[0-9A-Fa-f]{6})",
                    text,
                )
                if match:
                    result["colors"] = {"image_color": match.group(1)}
            except OSError:
                pass

        from starlette.responses import JSONResponse as _StlJSONResponse

        return _StlJSONResponse(
            content=result,
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/animas/{name}/assets/remake-preview")
    async def list_remake_previews(name: str, request: Request):
        """List generated preview files.

        Polling fallback for clients whose WebSocket dropped while the
        background generation was running (mobile browsers suspend sockets
        in background tabs, losing the one-shot remake_preview_ready event).
        Registered before the {filename} catch-all so it takes precedence.
        """
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        assets_dir = anima_dir / "assets"
        previews = sorted(p.name for p in assets_dir.glob("_preview_*.png")) if assets_dir.exists() else []
        backups = sorted(
            (d.name for d in anima_dir.iterdir() if d.is_dir() and d.name.startswith("assets_backup_")),
            reverse=True,
        )
        return {
            "previews": previews,
            "backup_id": backups[0] if backups else None,
        }

    @router.get("/animas/{name}/assets/face/{emotion}")
    def get_face_asset(
        name: str,
        emotion: str,
        request: Request,
        size: str = "S",
        style: str = "anime",
    ):
        """Serve a cached square crop of an Anima's bustup expression."""
        from core.schemas import VALID_EMOTIONS

        if emotion not in VALID_EMOTIONS:
            raise HTTPException(status_code=400, detail="Invalid emotion")
        if size not in _FACE_SIZES:
            raise HTTPException(status_code=400, detail="Invalid size; expected S or M")
        if style not in {"anime", "realistic"}:
            raise HTTPException(status_code=400, detail="Invalid style; expected anime or realistic")
        if not name or Path(name).name != name or name in {".", ".."}:
            raise HTTPException(status_code=400, detail="Invalid anima name")

        animas_dir = request.app.state.animas_dir
        anima_dir = (animas_dir / name).resolve()
        if not anima_dir.is_relative_to(animas_dir.resolve()):
            raise HTTPException(status_code=400, detail="Invalid anima path")
        if not anima_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        assets_dir = anima_dir / "assets"
        source = _face_source(assets_dir, emotion, style)
        if source is None:
            raise HTTPException(status_code=404, detail="Face asset not found")
        try:
            face_path = _resolve_face_thumbnail(source, assets_dir, emotion, style, size)
        except ImportError as exc:
            raise HTTPException(status_code=500, detail="Image processing is unavailable") from exc
        except OSError as exc:
            logger.warning("Failed to create face image for %s/%s: %s", name, emotion, exc)
            raise HTTPException(status_code=500, detail="Unable to create face image") from exc
        return FileResponse(
            face_path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=0, must-revalidate"},
        )

    @router.head("/animas/{name}/assets/{filename}")
    @router.get("/animas/{name}/assets/{filename}")
    def get_asset(
        name: str,
        filename: str,
        request: Request,
        size: str | None = None,
    ):
        """Serve a static asset file from a anima's assets directory.

        Optional ``size`` query (``S``/``M``/``L`` = 96/192/400px) returns a
        server-generated WebP thumbnail with disk cache under ``.thumbs/``.
        Omitted or invalid size serves the original file unchanged.
        """
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        if ".." in filename or "/" in filename or "\\" in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        safe_name = Path(filename).name
        if safe_name != filename:
            raise HTTPException(status_code=400, detail="Invalid filename")

        assets_dir = anima_dir / "assets"
        file_path = (assets_dir / safe_name).resolve()
        if not file_path.is_relative_to(assets_dir.resolve()):
            raise HTTPException(status_code=400, detail="Invalid path")
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")

        serve_path = file_path
        suffix = file_path.suffix.lower()
        content_type = _ASSET_CONTENT_TYPES.get(suffix, "application/octet-stream")

        if size is not None:
            thumb = _resolve_thumbnail(file_path, size)
            if thumb is not None:
                serve_path = thumb
                content_type = "image/webp"

        stat = serve_path.stat()
        # Include the original file mtime so a remade icon.png invalidates
        # thumbnail ETags even if a stale .thumbs file is still on disk.
        etag_src = f"{serve_path}:{stat.st_size}:{stat.st_mtime_ns}:{file_path.stat().st_mtime_ns}"
        etag = f'"{hashlib.md5(etag_src.encode()).hexdigest()}"'  # noqa: S324
        cache_control = "public, max-age=0, must-revalidate" if size is not None else "public, max-age=3600"

        if_none_match = request.headers.get("if-none-match")
        if if_none_match == etag:
            return Response(
                status_code=304,
                headers={"ETag": etag, "Cache-Control": cache_control},
            )

        return FileResponse(
            serve_path,
            media_type=content_type,
            headers={"Cache-Control": cache_control, "ETag": etag},
        )

    @router.head("/animas/{name}/attachments/{filename}")
    @router.get("/animas/{name}/attachments/{filename}")
    async def get_attachment(
        name: str,
        filename: str,
        request: Request,
        inline: str | None = None,
    ):
        """Serve a user-uploaded attachment from a anima's attachments directory.

        ``?inline=1`` switches safe content types (images, audio, video, PDF,
        plain text, CSV) to an inline disposition so the chat viewer can render
        them.  HTML/SVG/Office/unknown files always stay attachments.
        """
        animas_dir = request.app.state.animas_dir
        file_path = _resolve_attachment_path(animas_dir, name, filename)

        suffix = file_path.suffix.lower()
        content_type = _ATTACHMENT_CONTENT_TYPES.get(suffix, "application/octet-stream")
        inline_response = _inline_requested(inline) and suffix in _ATTACHMENT_INLINE_SUFFIXES
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        }
        if inline_response:
            headers["Content-Disposition"] = f"inline; filename*=UTF-8''{quote(file_path.name, safe='')}"
            # Chrome's built-in PDF viewer can fail under a CSP sandbox, so the
            # PDF case deliberately omits the CSP header.
            if suffix != ".pdf":
                headers["Content-Security-Policy"] = _ATTACHMENT_INLINE_CSP
        elif suffix not in _ATTACHMENT_IMAGE_SUFFIXES:
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(file_path.name, safe='')}"

        return FileResponse(
            file_path,
            media_type=content_type,
            headers=headers,
        )

    @router.get("/animas/{name}/attachments/{filename}/preview")
    async def get_attachment_preview(name: str, filename: str, request: Request):
        """Return a structure-only JSON preview of a chat attachment."""
        animas_dir = request.app.state.animas_dir
        file_path = _resolve_attachment_path(animas_dir, name, filename)
        try:
            preview = await asyncio.to_thread(preview_attachment, file_path)
        except AttachmentPreviewError as exc:
            raise HTTPException(status_code=exc.status_code, detail=t(exc.message_key)) from exc
        return JSONResponse(preview, headers={"Cache-Control": "no-store"})

    @router.get("/media/proxy")
    async def media_proxy(url: str, request: Request):
        return await proxy_external_image(url, request)

    @router.post("/animas/{name}/assets/generate")
    async def generate_assets(
        name: str,
        body: AssetGenerateRequest,
        request: Request,
    ):
        """Trigger character asset generation pipeline."""
        import asyncio

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        if not body.prompt:
            raise HTTPException(status_code=400, detail="prompt is required")

        from core.integrations.image_gen import ImageGenPipeline

        pipeline_kwargs: dict = {}
        if body.image_style:
            pipeline_kwargs["config"] = _effective_image_config(image_style=body.image_style)

        pipeline = ImageGenPipeline(anima_dir, **pipeline_kwargs)

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.generate_all(
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                skip_existing=body.skip_existing,
                steps=_normalize_asset_steps(body.steps),
            ),
        )

        # Broadcast asset update via WebSocket
        generated: list[str] = []
        if result.fullbody_path:
            generated.append("avatar_fullbody.png")
        if result.bustup_path:
            generated.append("avatar_bustup.png")
        if result.icon_path:
            generated.append(result.icon_path.name)
        if result.chibi_path:
            generated.append("avatar_chibi.png")
        if result.model_path:
            generated.append("avatar_chibi.glb")
        if result.rigged_model_path:
            generated.append("avatar_chibi_rigged.glb")
        if result.pixel_sheet_path:
            generated.append(result.pixel_sheet_path.name)
        for _, anim_path in result.animation_paths.items():
            generated.append(anim_path.name)

        if generated:
            await emit(
                request,
                "anima.assets_updated",
                {
                    "name": name,
                    "assets": generated,
                    "errors": result.errors,
                },
            )

        return result.to_dict()

    @router.post("/animas/{name}/assets/generate-expression")
    async def generate_expression_on_demand(
        name: str,
        body: ExpressionGenerateRequest,
        request: Request,
    ):
        """Generate a specific bustup expression variant on demand."""
        import asyncio

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        is_realistic = body.image_style == "realistic"
        assets_dir = anima_dir / "assets"
        ref_filename = "avatar_fullbody_realistic.png" if is_realistic else "avatar_fullbody.png"
        reference_path = assets_dir / ref_filename
        if not reference_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No reference image ({ref_filename}) found",
            )

        reference_bytes = reference_path.read_bytes()

        from core.integrations.image_gen import ImageGenPipeline

        style = body.image_style or "anime"
        pipeline = ImageGenPipeline(
            anima_dir,
            config=_effective_image_config(image_style=style),
        )

        loop = asyncio.get_running_loop()
        result_path = await loop.run_in_executor(
            None,
            lambda: pipeline.generate_bustup_expression(
                reference_image=reference_bytes,
                expression=body.expression,
                skip_existing=False,
            ),
        )

        if result_path:
            await emit(
                request,
                "anima.assets_updated",
                {
                    "name": name,
                    "assets": [result_path.name],
                    "expression": body.expression,
                },
            )

        return {
            "expression": body.expression,
            "path": str(result_path) if result_path else None,
            "url": f"/api/animas/{name}/assets/{result_path.name}" if result_path else None,
        }

    @router.post("/animas/{name}/assets/regenerate-step")
    async def regenerate_asset_step(
        name: str,
        body: AssetRegenerateRequest,
        request: Request,
    ):
        """Regenerate one pipeline step (fullbody, bustup, icon, chibi, pixel, 3d, rigging, animations)."""
        import asyncio

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        style = body.image_style or "anime"
        from core.config.models import ImageGenConfig
        from core.integrations.image_gen import ImageGenPipeline

        pipeline = ImageGenPipeline(
            anima_dir,
            config=ImageGenConfig(image_style=style),
        )

        prompt = body.prompt or ""
        if body.step == "fullbody":
            if not prompt:
                from core.anima.asset_reconciler import _resolve_prompt

                prompt = _resolve_prompt(anima_dir, style="realistic" if style == "realistic" else "anime") or ""
            if not prompt.strip():
                raise HTTPException(
                    status_code=400,
                    detail="prompt is required for fullbody regeneration (or add assets/prompt.txt)",
                )

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.generate_all(
                prompt=prompt,
                negative_prompt=body.negative_prompt,
                skip_existing=False,
                steps=_normalize_asset_steps([body.step]),
            ),
        )

        generated: list[str] = []
        if result.fullbody_path:
            generated.append(result.fullbody_path.name)
        if result.bustup_path:
            generated.append(result.bustup_path.name)
        if result.icon_path:
            generated.append(result.icon_path.name)
        if result.chibi_path:
            generated.append(result.chibi_path.name)
        if result.model_path:
            generated.append(result.model_path.name)
        if result.rigged_model_path:
            generated.append(result.rigged_model_path.name)
        if result.pixel_sheet_path:
            generated.append(result.pixel_sheet_path.name)
        for _, anim_path in result.animation_paths.items():
            generated.append(anim_path.name)

        if generated:
            await emit(
                request,
                "anima.assets_updated",
                {
                    "name": name,
                    "assets": generated,
                    "errors": result.errors,
                },
            )

        return {"ok": True, **result.to_dict()}

    @router.post("/animas/{name}/assets/upload-fullbody")
    async def upload_fullbody_asset(
        name: str,
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        image_style: str = Form("anime"),  # noqa: B008
    ):
        """Upload a PNG/JPEG to overwrite the anima's full-body reference image."""
        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        assets_dir = anima_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        _MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
        raw = await file.read(_MAX_UPLOAD_BYTES + 1)
        if len(raw) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 20 MB)")
        if len(raw) < 8:
            raise HTTPException(status_code=400, detail="Empty or invalid image file")

        is_png = raw[:8] == b"\x89PNG\r\n\x1a\n"
        is_jpeg = raw[:3] == b"\xff\xd8\xff"
        if not (is_png or is_jpeg):
            raise HTTPException(status_code=400, detail="Only PNG or JPEG uploads are supported")

        is_realistic = image_style == "realistic"
        out_name = "avatar_fullbody_realistic.png" if is_realistic else "avatar_fullbody.png"
        out_path = assets_dir / out_name
        out_path.write_bytes(raw)

        await emit(
            request,
            "anima.assets_updated",
            {
                "name": name,
                "assets": [out_name],
                "errors": [],
            },
        )

        return {
            "path": str(out_path),
            "url": f"/api/animas/{name}/assets/{out_name}",
            "filename": out_name,
        }

    # ── Remake Preview / Confirm / Cancel ──────────────────

    @router.post("/animas/{name}/assets/remake-preview")
    async def remake_preview(
        name: str,
        body: RemakePreviewRequest,
        request: Request,
    ):
        """Generate a fullbody preview, optionally using Vibe Transfer."""
        import asyncio
        import shutil

        from core.time_utils import now_local

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        # Resolve image_style: request body > config default (not "anime" hardcode)
        style = body.image_style
        if not style:
            try:
                from core.config.models import load_config

                style = load_config().image_gen.image_style or "realistic"
            except Exception:
                style = "realistic"
        is_realistic = style == "realistic"

        # Resolve vibe image when style_from is provided
        vibe_image: bytes | None = None
        if body.style_from:
            style_dir = animas_dir / body.style_from
            if not style_dir.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Style reference anima not found: {body.style_from}",
                )
            style_ref_filename = "avatar_fullbody_realistic.png" if is_realistic else "avatar_fullbody.png"
            style_fullbody = style_dir / "assets" / style_ref_filename
            if not style_fullbody.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Style reference has no {style_ref_filename}: {body.style_from}",
                )
            vibe_image = style_fullbody.read_bytes()

        # Download face reference image if URL is provided
        face_reference_bytes: bytes | None = None
        if body.face_reference_url:
            logger.info("Downloading face reference from: %s", body.face_reference_url)
            try:
                face_resp = await proxy_external_image(body.face_reference_url, request)
                face_reference_bytes = face_resp.body
                import hashlib as _hashlib

                _ref_hash = _hashlib.md5(face_reference_bytes).hexdigest()[:8]
                logger.info(
                    "Face reference downloaded: %d bytes (md5prefix=%s)",
                    len(face_reference_bytes),
                    _ref_hash,
                )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to download face reference image: {exc}",
                ) from exc

            # Note: face cropping for IP-Adapter is handled inside the image backend
            # (diffusers_local._crop_to_face via SCRFD) to avoid double-cropping.
            # A coarse server-side pre-crop caused partial face cut-off which made
            # IP-Adapter produce non-human faces.

        # Resolve prompt (style-aware) — try cached first, then LLM synthesis, then fallback
        prompt = body.prompt
        if not prompt:
            from core.anima.asset_reconciler import _extract_prompt, _resolve_prompt

            # Fast path: check cached prompt files
            prompt = _resolve_prompt(anima_dir, style="realistic" if is_realistic else "anime")
            if not prompt:
                # Slow path: extract from IDENTITY.md / character_sheet.md via LLM
                logger.info("No cached prompt for '%s', attempting LLM synthesis…", name)
                try:
                    import asyncio as _asyncio

                    prompt = await _asyncio.wait_for(
                        _extract_prompt(anima_dir, style="realistic" if is_realistic else "anime", synthesize=True),
                        timeout=45.0,
                    )
                except TimeoutError:
                    logger.warning("LLM prompt synthesis timed out for '%s', using default prompt", name)
                    prompt = None
            if not prompt:
                # Fallback: generate a default prompt from the anima name
                logger.info("No appearance data for '%s', using default prompt", name)
                if is_realistic:
                    prompt = (
                        f"realistic full-length full-body photo of a professional young Japanese person "
                        f"named {name}, solo, single subject, one person only, standing naturally, "
                        f"centered composition, facing camera, plain modern office lobby background, "
                        f"minimal background clutter, friendly approachable expression, neat appearance, "
                        f"clean professional attire, polished office style, natural lighting, high detail, "
                        f"no other people, no crowd, no duplicate body, no extra limbs"
                    )
                else:
                    prompt = (
                        f"1girl, {name}, solo, standing, full body, simple background, "
                        f"office lady, professional attire, neat hair, smile, looking at viewer, "
                        f"high quality, detailed"
                    )
                # Cache for future use
                try:
                    cache_dir = anima_dir / "assets"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_name = "prompt_realistic.txt" if is_realistic else "prompt.txt"
                    (cache_dir / cache_name).write_text(prompt + "\n", encoding="utf-8")
                    logger.info("Cached default %s prompt for '%s'", "realistic" if is_realistic else "anime", name)
                except OSError:
                    pass

        # Reuse existing backup or create a new one
        assets_dir = anima_dir / "assets"
        backup_id = body.backup_id
        if backup_id:
            backup_dir = anima_dir / backup_id
            if not backup_dir.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Backup not found: {backup_id}",
                )
        else:
            ts = now_local().strftime("%Y%m%d_%H%M%S")
            backup_id = f"assets_backup_{ts}"
            backup_dir = anima_dir / backup_id
            if assets_dir.exists():
                shutil.copytree(assets_dir, backup_dir)
                logger.info("Backup created: %s", backup_dir)

        from core.integrations.image_gen import ImageGenPipeline

        pipeline = ImageGenPipeline(
            anima_dir,
            config=_effective_image_config(
                image_style=style or "realistic",
                style_reference=None,
            ),
        )

        gen_kwargs: dict = {
            "prompt": prompt,
            "skip_existing": False,
            "steps": ["fullbody"],
            "seed": body.seed,
        }
        if vibe_image is not None:
            gen_kwargs["vibe_image"] = vibe_image
        if face_reference_bytes is not None:
            gen_kwargs["face_reference_image"] = face_reference_bytes
        # Pass strength sliders whenever any reference (style or face) is active
        if vibe_image is not None or face_reference_bytes is not None:
            gen_kwargs["vibe_strength"] = body.vibe_strength
            gen_kwargs["vibe_info_extracted"] = body.vibe_info_extracted
        gen_kwargs["num_inference_steps"] = body.num_inference_steps

        # Detect low-VRAM mode so the UI can warn before starting
        _low_vram_mode = False
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                _free_vram, _ = _torch.cuda.mem_get_info()
                _low_vram_mode = _free_vram < 7 * 1024**3
        except Exception:
            logger.debug("Best-effort operation failed", exc_info=True)

        # Emit start event immediately so UI shows spinner
        await emit(
            request,
            "anima.image_gen_progress",
            {
                "name": name,
                "step": "fullbody",
                "current": 0,
                "total": 0,
                "pct": 0,
                "low_vram": _low_vram_mode,
            },
        )

        # Capture everything needed for the background task before returning HTTP
        _backup_id_original = body.backup_id
        _seed_used = body.seed
        _app_state = request.app.state

        async def _bg_generate() -> None:
            import shutil as _shutil
            import time as _time

            bg_loop = asyncio.get_running_loop()

            def _on_step(current: int, total: int) -> None:
                _ws = getattr(_app_state, "ws_manager", None)
                if _ws is None:
                    return
                pct = int(current * 100 / total) if total > 0 else 0
                try:
                    asyncio.run_coroutine_threadsafe(
                        _ws.broadcast(
                            {
                                "type": "anima.image_gen_progress",
                                "data": {
                                    "name": name,
                                    "step": "fullbody",
                                    "current": current,
                                    "total": total,
                                    "pct": pct,
                                },
                            }
                        ),
                        bg_loop,
                    )
                except Exception:
                    logger.debug("Best-effort operation failed", exc_info=True)

            gen_kwargs["fullbody_step_callback"] = _on_step

            async def _ws_emit(etype: str, data: dict) -> None:
                _ws = getattr(_app_state, "ws_manager", None)
                if _ws:
                    try:
                        await _ws.broadcast({"type": etype, "data": data})
                    except Exception:
                        logger.debug("Best-effort operation failed", exc_info=True)

            async def _emit_ready(source_bytes: bytes) -> None:
                """Save source_bytes as a numbered preview only, then emit ready event.

                The canonical avatar file (avatar_fullbody_realistic.png) is NOT
                updated here — it is only written when the user explicitly confirms
                via remake-confirm.  Writing it during preview caused a feedback loop:
                the Face Reference URL could point to the avatar file, so each retry
                would use the previous generation as input and progressively degrade.
                """
                assets_dir.mkdir(parents=True, exist_ok=True)
                counter = _next_preview_counter(assets_dir, is_realistic)
                preview_filename = (
                    f"_preview_{counter:03d}_realistic.png" if is_realistic else f"_preview_{counter:03d}.png"
                )
                (assets_dir / preview_filename).write_bytes(source_bytes)
                preview_url = f"/api/animas/{name}/assets/{preview_filename}?v={int(_time.time())}"
                await _ws_emit(
                    "anima.remake_preview_ready",
                    {
                        "name": name,
                        "preview_url": preview_url,
                        "preview_file": preview_filename,
                        "seed_used": _seed_used,
                        "backup_id": backup_id,
                    },
                )

            # ── Import as-is: use face reference directly as avatar ──
            if body.import_as_is and face_reference_bytes is not None:
                try:
                    import io as _io

                    from PIL import Image as _Img

                    img = _Img.open(_io.BytesIO(face_reference_bytes)).convert("RGB")
                    # Fit within max dimensions while preserving aspect ratio
                    max_w, max_h = (512, 768) if is_realistic else (512, 512)
                    img.thumbnail((max_w, max_h), _Img.LANCZOS)
                    buf = _io.BytesIO()
                    img.save(buf, format="PNG", optimize=True)
                    logger.info("Import-as-is used for '%s'", name)
                    await _emit_ready(buf.getvalue())
                    return
                except Exception as _import_exc:
                    logger.warning("Import-as-is failed (%s), falling back to generation", _import_exc)

            # ── Fast path: PIL resize when a reference image is available ──
            # When vibe_image (style_from fullbody) is provided and VRAM is low,
            # skip SDXL entirely — just resize the reference to target dimensions.
            # This is instant and produces a usable preview without any GPU work.
            if _low_vram_mode and vibe_image is not None:
                try:
                    import io as _io

                    from PIL import Image as _Img

                    img = _Img.open(_io.BytesIO(vibe_image)).convert("RGB")
                    target_w, target_h = (512, 768) if is_realistic else (512, 512)
                    img = img.resize((target_w, target_h), _Img.LANCZOS)
                    buf = _io.BytesIO()
                    img.save(buf, format="PNG", optimize=True)
                    logger.info("Fast PIL resize used for '%s' (low-VRAM, vibe reference available)", name)
                    await _emit_ready(buf.getvalue())
                    return
                except Exception as _pil_exc:
                    logger.warning("PIL fast path failed (%s), falling back to SDXL", _pil_exc)

            try:
                result = await bg_loop.run_in_executor(
                    None,
                    lambda: pipeline.generate_all(**gen_kwargs),
                )

                if result.errors:
                    if not _backup_id_original and backup_dir.exists():
                        if assets_dir.exists():
                            _shutil.rmtree(assets_dir)
                        backup_dir.rename(assets_dir)
                        logger.info("Assets restored from backup after failure: %s", name)
                    await _ws_emit(
                        "anima.image_gen_progress",
                        {
                            "name": name,
                            "step": "fullbody",
                            "current": -1,
                            "total": -1,
                            "pct": -1,
                            "error": "; ".join(result.errors),
                        },
                    )
                    return

                # Save preview via shared helper
                output_filename = "avatar_fullbody_realistic.png" if is_realistic else "avatar_fullbody.png"
                source_path = assets_dir / output_filename
                if source_path.exists():
                    generated_bytes = source_path.read_bytes()

                    # Restore the canonical avatar BEFORE emitting the preview
                    # notification.  The WebSocket message triggers the UI to
                    # display the result, and the user may click Retry immediately.
                    # That retry request re-downloads face_reference_url, which may
                    # point to the avatar file — restoring first ensures it always
                    # gets the original image, not the freshly generated one.
                    original_avatar = backup_dir / output_filename
                    if original_avatar.exists():
                        source_path.write_bytes(original_avatar.read_bytes())
                        logger.info("Restored canonical avatar from backup after preview")
                    else:
                        logger.debug("No original avatar in backup — skipping restore (%s)", original_avatar)

                    await _emit_ready(generated_bytes)

            except Exception as exc:
                logger.exception("Background fullbody generation failed for %s", name)
                await _ws_emit(
                    "anima.image_gen_progress",
                    {
                        "name": name,
                        "step": "fullbody",
                        "current": -1,
                        "total": -1,
                        "pct": -1,
                        "error": str(exc),
                    },
                )

        spawn(_bg_generate(), name=f"asset-backup-generate-{name}-{backup_id}")

        # Return 202 immediately — result arrives via WebSocket
        return JSONResponse(
            status_code=202,
            content={"status": "generating", "backup_id": backup_id},
        )

    @router.post("/animas/{name}/assets/remake-confirm")
    async def remake_confirm(
        name: str,
        body: RemakeConfirmRequest,
        request: Request,
    ):
        """Accept the preview and cascade-rebuild all remaining assets."""
        import asyncio
        import shutil as _sh

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        # Verify backup exists
        backup_dir = anima_dir / body.backup_id
        if not backup_dir.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Backup not found: {body.backup_id}",
            )

        # Resolve image_style: request body > config default
        style = body.image_style
        if not style:
            try:
                from core.config.models import load_config

                style = load_config().image_gen.image_style or "realistic"
            except Exception:
                style = "realistic"
        is_realistic = style == "realistic"
        fullbody_filename = "avatar_fullbody_realistic.png" if is_realistic else "avatar_fullbody.png"
        assets_dir = anima_dir / "assets"

        # Copy selected preview file to the canonical fullbody path
        if body.preview_file:
            safe_preview = Path(body.preview_file).name
            if safe_preview != body.preview_file or ".." in body.preview_file:
                raise HTTPException(status_code=400, detail="Invalid preview filename")
            preview_path = assets_dir / safe_preview
            if not preview_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Preview file not found: {safe_preview}",
                )
            _sh.copy2(preview_path, assets_dir / fullbody_filename)

        fullbody_path = assets_dir / fullbody_filename
        if not fullbody_path.exists():
            raise HTTPException(
                status_code=400,
                detail=f"No {fullbody_filename} preview found. Run remake-preview first.",
            )

        # ── Fullbody-only mode: copy fullbody to all other slots ──
        if body.fullbody_only:
            app = request.app

            async def _run_fullbody_copy() -> None:
                try:
                    import shutil as _sh2

                    # Determine target files
                    bustup_name = "avatar_bustup_realistic.png" if is_realistic else "avatar_bustup.png"
                    _sh2.copy2(fullbody_path, assets_dir / bustup_name)
                    await _emit_ws(
                        "anima.remake_progress",
                        {"name": name, "step": "bustup", "status": "completed", "progress_pct": 100},
                    )

                    # Copy fullbody to all expression variants
                    style_suffix = "_realistic" if is_realistic else ""
                    expressions = ["smile", "laugh", "troubled", "surprised", "thinking", "embarrassed"]
                    for _i, expr in enumerate(expressions):
                        expr_name = f"avatar_bustup_{expr}{style_suffix}.png"
                        _sh2.copy2(fullbody_path, assets_dir / expr_name)
                        await _emit_ws(
                            "anima.remake_progress",
                            {"name": name, "step": f"expression:{expr}", "status": "completed", "progress_pct": 100},
                        )

                    # Clean up backup
                    if backup_dir.exists():
                        _sh2.rmtree(backup_dir, ignore_errors=True)
                        logger.info("Removed backup after fullbody-only copy: %s", backup_dir.name)

                    await _emit_ws(
                        "anima.remake_complete", {"name": name, "steps_completed": ["fullbody_copy"], "errors": []}
                    )
                except Exception:
                    logger.exception("Fullbody-only copy failed for %s", name)
                    await _emit_ws(
                        "anima.remake_complete",
                        {"name": name, "steps_completed": [], "errors": ["Internal error during fullbody copy"]},
                    )

            async def _emit_ws(event_type: str, data: dict) -> None:
                ws = getattr(app.state, "ws_manager", None)
                if ws:
                    await ws.broadcast({"type": event_type, "data": data})

            remaining_steps = ["bustup"] + [
                f"expression:{e}" for e in ["smile", "laugh", "troubled", "surprised", "thinking", "embarrassed"]
            ]
            spawn(_run_fullbody_copy(), name=f"asset-fullbody-copy-{name}")
            return {"status": "started", "steps": remaining_steps, "mode": "fullbody_only"}

        # ── Normal cascade rebuild ──
        # Resolve prompt (style-aware)
        from core.anima.asset_reconciler import _resolve_prompt

        prompt = (
            _resolve_prompt(
                anima_dir,
                style="realistic" if is_realistic else "anime",
            )
            or ""
        )
        if not prompt:
            raise HTTPException(
                status_code=400,
                detail="No prompt available in assets. Cannot cascade rebuild.",
            )

        if is_realistic:
            remaining_steps = ["bustup", "pixel"]
        else:
            remaining_steps = ["bustup", "chibi", "pixel", "3d", "rigging", "animations"]

        from core.integrations.image_gen import ImageGenPipeline

        pipeline = ImageGenPipeline(
            anima_dir,
            config=_effective_image_config(image_style=style or "realistic"),
        )

        app = request.app

        async def _run_cascade() -> None:
            try:
                loop = asyncio.get_running_loop()

                def _progress(step: str, status: str, pct: int) -> None:
                    asyncio.run_coroutine_threadsafe(
                        _emit_ws(
                            "anima.remake_progress",
                            {
                                "name": name,
                                "step": step,
                                "status": status,
                                "progress_pct": pct,
                            },
                        ),
                        loop,
                    )

                result = await loop.run_in_executor(
                    None,
                    lambda: pipeline.generate_all(
                        prompt=prompt,
                        skip_existing=False,
                        steps=remaining_steps,
                        progress_callback=_progress,
                    ),
                )

                completed = []
                if result.bustup_paths:
                    completed.append("bustup")
                if result.chibi_path:
                    completed.append("chibi")
                if result.model_path:
                    completed.append("3d")
                if result.rigged_model_path:
                    completed.append("rigging")
                if result.pixel_sheet_path:
                    completed.append("pixel")
                if result.animation_paths:
                    completed.append("animations")

                # Clean up backup after successful rebuild — the new assets
                # are canonical now; keeping the backup would let a stale
                # DELETE /remake-preview restore outdated files.
                if backup_dir.exists():
                    import shutil as _sh2

                    _sh2.rmtree(backup_dir, ignore_errors=True)
                    logger.info("Removed backup after successful rebuild: %s", backup_dir.name)

                try:
                    _update_slack_avatar(name, assets_dir)
                except Exception:
                    logger.debug("Slack avatar update failed for %s", name, exc_info=True)

                await _emit_ws(
                    "anima.remake_complete",
                    {
                        "name": name,
                        "steps_completed": completed,
                        "errors": result.errors,
                    },
                )
            except Exception:
                logger.exception("Cascade rebuild failed for %s", name)
                await _emit_ws(
                    "anima.remake_complete",
                    {
                        "name": name,
                        "steps_completed": [],
                        "errors": ["Internal error during cascade rebuild"],
                    },
                )

        async def _emit_ws(event_type: str, data: dict) -> None:
            ws = getattr(app.state, "ws_manager", None)
            if ws:
                await ws.broadcast({"type": event_type, "data": data})

        spawn(_run_cascade(), name=f"asset-cascade-{name}")

        return {
            "status": "started",
            "steps": remaining_steps,
        }

    @router.delete("/animas/{name}/assets/remake-preview")
    async def cancel_remake_preview(name: str, request: Request):
        """Cancel a remake preview by restoring from the most recent backup."""
        import shutil

        animas_dir = request.app.state.animas_dir
        anima_dir = animas_dir / name
        if not anima_dir.exists():
            raise HTTPException(status_code=404, detail=f"Anima not found: {name}")

        # Find the most recent backup
        backups = sorted(
            (d for d in anima_dir.iterdir() if d.is_dir() and d.name.startswith("assets_backup_")),
            reverse=True,
        )
        if not backups:
            raise HTTPException(status_code=404, detail="No backup found to restore")

        latest_backup = backups[0]
        assets_dir = anima_dir / "assets"

        # Restore from backup
        if assets_dir.exists():
            shutil.rmtree(assets_dir)
        latest_backup.rename(assets_dir)
        logger.info("Restored assets from backup: %s", latest_backup.name)

        # Clean up any remaining preview files
        for pf in assets_dir.glob("_preview_*.png"):
            pf.unlink(missing_ok=True)

        return {"status": "restored", "backup_used": latest_backup.name}

    return router

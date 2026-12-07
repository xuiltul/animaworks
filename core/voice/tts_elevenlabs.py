# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""ElevenLabs TTS provider — REST API streaming.

Audio is requested as raw 16-bit PCM and sent on as short WAV segments (like the
Gemini provider). The MP3 stream arrived in ~1 KB pieces that the browser had to
decode one by one, which played back choppy; WAV segments decode exactly and
also let the session and the phone path measure and shrink the audio.
"""

from __future__ import annotations

import io
import logging
import os
import wave
from collections.abc import AsyncIterator
from typing import Any

import httpx

from core.voice.tts_base import BaseTTSProvider, TTSConfig, TTSSynthesisError
from core.voice.tts_gemini import pcm_to_wav

logger = logging.getLogger(__name__)

BASE_URL = "https://api.elevenlabs.io/v1"
DEFAULT_API_KEY_ENV = "ELEVENLABS_API_KEY"
DEFAULT_MODEL_ID = "eleven_v4_turbo"
HTTP_TIMEOUT = 60.0
OUTPUT_FORMAT = "pcm_24000"  # available on every plan (44.1 kHz PCM needs Pro)
SAMPLE_RATE = 24000
# The first segment is short so speech starts quickly; later ones are longer.
FIRST_SEGMENT_SECONDS = 0.5
SEGMENT_SECONDS = 1.0


def _credential_api_key(env_var: str) -> str | None:
    """The key from config / vault / env, the same lookup as the ElevenLabs STT."""
    try:
        from core.credentials import get_credential

        return get_credential("elevenlabs", "elevenlabs", env_var=env_var) or None
    except Exception:
        return None


# ── ElevenLabsTTS ──────────────────────────────────────────────


class ElevenLabsTTS(BaseTTSProvider):
    """ElevenLabs REST API TTS provider."""

    def __init__(self, voice_config: Any) -> None:
        """Initialize with voice config.

        Args:
            voice_config: Config with elevenlabs.api_key_env, elevenlabs.model_id.
        """
        el = getattr(voice_config, "elevenlabs", None) or {}
        self._api_key_env = (
            el.get("api_key_env") if isinstance(el, dict) else getattr(el, "api_key_env", None)
        ) or DEFAULT_API_KEY_ENV
        self._default_model_id = (
            el.get("model_id") if isinstance(el, dict) else getattr(el, "model_id", None)
        ) or DEFAULT_MODEL_ID

    def _get_api_key(self) -> str | None:
        return os.environ.get(self._api_key_env) or _credential_api_key(self._api_key_env)

    async def synthesize(self, text: str, config: TTSConfig) -> AsyncIterator[bytes]:
        """Stream WAV segments (mono 16-bit, 24 kHz) via the ElevenLabs streaming endpoint.

        Raises:
            TTSSynthesisError: On HTTP errors or missing API key.
        """
        api_key = self._get_api_key()
        if not api_key:
            raise TTSSynthesisError(f"ElevenLabs: API key not configured (env: {self._api_key_env})")
        voice_id = await self._resolve_voice_id(config)
        model_id = config.extra.get("model_id") or self._default_model_id
        buf = bytearray()
        segment_bytes = int(SAMPLE_RATE * 2 * FIRST_SEGMENT_SECONDS)
        sent = False
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{BASE_URL}/text-to-speech/{voice_id}/stream",
                    params={"output_format": OUTPUT_FORMAT},
                    headers={
                        "xi-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json={"text": text, "model_id": model_id},
                ) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) >= segment_bytes:
                            # pieces can split a sample: keep the odd byte for the next segment
                            whole = len(buf) - len(buf) % 2
                            yield pcm_to_wav(bytes(buf[:whole]), SAMPLE_RATE)
                            del buf[:whole]
                            sent = True
                            segment_bytes = int(SAMPLE_RATE * 2 * SEGMENT_SECONDS)
            except httpx.HTTPError as e:
                logger.warning("ElevenLabs synthesis failed: %s", e)
                raise TTSSynthesisError(f"ElevenLabs synthesis failed: {e}") from e
        whole = len(buf) - len(buf) % 2
        if whole:
            yield pcm_to_wav(bytes(buf[:whole]), SAMPLE_RATE)
            sent = True
        if not sent:
            raise TTSSynthesisError("ElevenLabs: empty response from TTS")

    async def synthesize_full(self, text: str, config: TTSConfig) -> bytes:
        """Generate one complete WAV (non-streaming).

        Raises:
            TTSSynthesisError: On synthesis failure.
        """
        pcm = bytearray()
        async for seg in self.synthesize(text, config):
            with wave.open(io.BytesIO(seg), "rb") as w:
                pcm.extend(w.readframes(w.getnframes()))
        return pcm_to_wav(bytes(pcm), SAMPLE_RATE)

    async def list_voices(self) -> list[dict]:
        """List available ElevenLabs voices."""
        api_key = self._get_api_key()
        if not api_key:
            return []
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            try:
                r = await client.get(
                    f"{BASE_URL}/voices",
                    headers={"xi-api-key": api_key},
                )
                r.raise_for_status()
                data = r.json()
                return [{"id": v.get("voice_id", ""), "name": v.get("name", "")} for v in data.get("voices", [])]
            except httpx.HTTPError:
                return []

    async def health_check(self) -> bool:
        """Check if ElevenLabs API is available."""
        if not self._get_api_key():
            return False
        voices = await self.list_voices()
        return len(voices) > 0

    def supported_formats(self) -> list[str]:
        return ["wav"]

    async def _resolve_voice_id(self, config: TTSConfig) -> str:
        """Resolve voice_id; fallback to first voice from list if empty."""
        vid = (config.voice_id or "").strip()
        if vid:
            return vid
        voices = await self.list_voices()
        if voices:
            fallback = voices[0].get("id", "")
            logger.warning(
                "ElevenLabs: empty voice_id, falling back to first voice %r",
                fallback,
            )
            return fallback
        logger.warning("ElevenLabs: no voices available, using empty id")
        return ""

from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""ElevenLabs Speech-to-Text for one finished utterance.

Drop-in for :class:`core.voice.stt.VoiceSTT` where a voice session only needs
whole-utterance transcription (the meeting bridge). Each call sends one
16 kHz mono PCM16 utterance as WAV to ``/v1/speech-to-text`` and returns the
same ``{"raw_text", "language"}`` shape as the Whisper engine.

There is no rolling partial decode: ``supports_streaming`` is ``False`` so the
session skips the LocalAgreement streamer (it would re-send the growing buffer
to the API many times per utterance).
"""

import io
import logging
import wave
from collections.abc import Callable, Iterable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.elevenlabs.io/v1/speech-to-text"
DEFAULT_MODEL = "scribe_v3"
API_KEY_ENV = "ELEVENLABS_API_KEY"
SAMPLE_RATE = 16000
# ElevenLabs reports ISO 639-3 codes; the voice session expects ISO 639-1.
_ISO639_3_TO_1 = {"jpn": "ja", "eng": "en", "kor": "ko", "zho": "zh", "cmn": "zh"}


class ElevenLabsSTTError(RuntimeError):
    """Raised when the ElevenLabs STT request cannot be made or fails."""


def _default_api_key() -> str:
    from core.credentials import get_credential

    return get_credential("elevenlabs", "elevenlabs", env_var=API_KEY_ENV)


def pcm16_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw mono PCM16 in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


class ElevenLabsSTT:
    """Whole-utterance ElevenLabs STT with the VoiceSTT call shape."""

    supports_streaming = False

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL,
        language: str = "ja",
        keyterms: Iterable[str] = (),
        timeout: float = 30.0,
        api_key_resolver: Callable[[], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.language = language
        self.keyterms = tuple(k for k in (s.strip() for s in keyterms) if k)
        self.timeout = timeout
        self._api_key_resolver = api_key_resolver or _default_api_key

    def _api_key(self) -> str:
        try:
            key = (self._api_key_resolver() or "").strip()
        except Exception as e:  # ToolConfigError and friends
            raise ElevenLabsSTTError(f"ElevenLabs API key not configured ({API_KEY_ENV})") from e
        if not key:
            raise ElevenLabsSTTError(f"ElevenLabs API key not configured ({API_KEY_ENV})")
        return key

    def _fields(self, *, diarize: bool = False) -> list[tuple[str, str]]:
        fields = [
            ("model_id", self.model_id),
            ("language_code", self.language),
            ("tag_audio_events", "false"),
            ("diarize", "true" if diarize else "false"),
        ]
        if diarize:
            fields.append(("timestamps_granularity", "word"))
        if self.model_id.startswith("scribe_v3"):
            fields += [("numbers_format", "digits"), ("secondary_language_codes", "en")]
            fields += [("keyterms", term) for term in self.keyterms]
        return fields

    def _request_parts(
        self, audio_data: bytes, *, diarize: bool = False
    ) -> tuple[dict[str, str], list[tuple[str, Any]]]:
        headers = {"xi-api-key": self._api_key()}
        files: list[tuple[str, Any]] = [("file", ("utterance.wav", pcm16_to_wav(audio_data), "audio/wav"))]
        files += [(k, (None, v)) for k, v in self._fields(diarize=diarize)]
        return headers, files

    def _result(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise ElevenLabsSTTError(f"ElevenLabs STT HTTP {response.status_code}: {response.text[:200]}")
        data = response.json()
        text = str(data.get("text") or "").strip()
        language = str(data.get("language_code") or self.language or "ja")
        return {"raw_text": text, "language": _ISO639_3_TO_1.get(language, language)}

    def transcribe_buffer(self, audio_data: bytes, **_: Any) -> dict[str, Any]:
        """Synchronously transcribe one utterance (16 kHz mono PCM16)."""
        headers, files = self._request_parts(audio_data)
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(API_URL, headers=headers, files=files)
        return self._result(response)

    async def transcribe_buffer_async(self, audio_data: bytes, **_: Any) -> dict[str, Any]:
        """Transcribe one utterance without blocking the event loop."""
        headers, files = self._request_parts(audio_data)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(API_URL, headers=headers, files=files)
        return self._result(response)

    async def diarize_async(self, audio_data: bytes) -> dict[str, Any]:
        """Transcribe a longer stretch with speakers: the API's JSON, with ``words``
        (``text``, ``start``, ``end``, ``type``, ``speaker_id``)."""
        headers, files = self._request_parts(audio_data, diarize=True)
        async with httpx.AsyncClient(timeout=max(self.timeout, 120.0)) as client:
            response = await client.post(API_URL, headers=headers, files=files)
        if response.status_code >= 400:
            raise ElevenLabsSTTError(f"ElevenLabs STT HTTP {response.status_code}: {response.text[:200]}")
        return response.json()


__all__ = ["ElevenLabsSTT", "ElevenLabsSTTError", "pcm16_to_wav"]

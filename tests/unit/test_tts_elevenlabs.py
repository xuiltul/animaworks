"""Unit tests for the ElevenLabs TTS provider (no network)."""

from __future__ import annotations

import io
import wave

import httpx
import pytest

from core.config.schemas import VoiceConfig
from core.voice import tts_elevenlabs
from core.voice.tts_base import TTSConfig, TTSSynthesisError
from core.voice.tts_elevenlabs import ElevenLabsTTS


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _provider(monkeypatch: pytest.MonkeyPatch, chunks: list[bytes], seen: list[httpx.Request]) -> ElevenLabsTTS:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"content-type": "audio/pcm"}, stream=_Chunks(chunks))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        tts_elevenlabs.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    return ElevenLabsTTS(VoiceConfig())


def _wav(seg: bytes) -> tuple[int, bytes]:
    with wave.open(io.BytesIO(seg), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth()) == (1, 2)
        return w.getframerate(), w.readframes(w.getnframes())


async def test_streams_pcm_as_whole_sample_wav_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    """~1 KB pieces with odd sizes become WAV segments that never split a sample."""
    pcm = bytes(range(256)) * 300  # 76 800 bytes = 1.6 s at 24 kHz
    chunks, i, size = [], 0, 1377
    while i < len(pcm):
        chunks.append(pcm[i : i + size])
        i += size
        size = 89 if size == 1377 else 1377
    seen: list[httpx.Request] = []
    tts = _provider(monkeypatch, chunks, seen)

    segments = [seg async for seg in tts.synthesize("こんにちは", TTSConfig(provider="elevenlabs", voice_id="v1"))]

    assert seen[0].url.params["output_format"] == "pcm_24000"
    assert seen[0].url.path.endswith("/text-to-speech/v1/stream")
    decoded = [_wav(seg) for seg in segments]
    assert all(rate == 24000 for rate, _ in decoded)
    assert all(len(frames) % 2 == 0 for _, frames in decoded)
    assert b"".join(frames for _, frames in decoded) == pcm
    # a short first segment for a quick start, then about one second each
    assert len(decoded[0][1]) < 24000 * 2 * 0.6
    assert len(segments) >= 2


async def test_synthesize_full_is_one_wav(monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = b"\x01\x02" * 30000
    tts = _provider(monkeypatch, [pcm[:777], pcm[777:]], [])
    rate, frames = _wav(await tts.synthesize_full("x", TTSConfig(provider="elevenlabs", voice_id="v1")))
    assert rate == 24000 and frames == pcm
    assert tts.supported_formats() == ["wav"]


async def test_empty_audio_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    tts = _provider(monkeypatch, [], [])
    with pytest.raises(TTSSynthesisError):
        _ = [seg async for seg in tts.synthesize("x", TTSConfig(provider="elevenlabs", voice_id="v1"))]

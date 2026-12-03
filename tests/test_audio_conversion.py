"""Tests for the accepted local-ASR audio formats and conversion."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

from app.services import audio


def wav_bytes(rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


def test_already_prepared_wav_is_returned_unchanged():
    original = wav_bytes()
    prepared = audio.prepare_wav_16k_mono(original, filename="clip.WAV")
    assert prepared.data == original
    assert prepared.filename == "audio.wav"
    assert prepared.converted is False


@pytest.mark.parametrize("filename", ["clip.m4a", "clip.mp3", "clip.ogg", "clip.opus", "clip.wav"])
def test_accepted_formats_are_converted_to_16k_mono(monkeypatch, tmp_path, filename):
    monkeypatch.setattr(audio.shutil, "which", lambda name: "ffmpeg")
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(wav_bytes())
        return object()

    monkeypatch.setattr(audio.subprocess, "run", fake_run)

    prepared = audio.prepare_wav_16k_mono(b"not-a-wav", filename=filename)

    assert prepared.data == wav_bytes()
    assert prepared.converted is True
    assert calls
    assert "16000" in calls[0]
    assert "pcm_s16le" in calls[0]
    assert Path(calls[0][calls[0].index("-ac") + 1]).as_posix() == "1"


def test_unsupported_format_is_rejected():
    with pytest.raises(RuntimeError, match="Unsupported audio format .aac"):
        audio.prepare_wav_16k_mono(b"data", filename="clip.aac")

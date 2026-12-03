"""Smoke tests for the ASR evaluation script."""

from __future__ import annotations

import csv
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import requests

from scripts import evaluate_asr


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    return buffer.getvalue()


def setup_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    clip = recordings / "clip.wav"
    clip.write_bytes(wav_bytes())
    transcripts = tmp_path / "transcripts.csv"
    with transcripts.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "text"])
        writer.writerow(["clip.wav", "amababi y'ibigori arashye"])
    cache = tmp_path / "draft_cache.json"
    return recordings, transcripts, cache


def run_main(recordings: Path, transcripts: Path, cache: Path, output: Path) -> int:
    return evaluate_asr.main(
        [
            "--backend", "sunbird",
            "--transcripts", str(transcripts),
            "--recordings", str(recordings),
            "--cache", str(cache),
            "--output", str(output),
        ]
    )


def test_main_uses_cached_draft_and_prints_example(tmp_path, capsys):
    recordings, transcripts, cache = setup_dataset(tmp_path)
    cache.write_text(
        json.dumps({"clip.wav": "amababi y'ibigori arashye"}),
        encoding="utf-8",
    )
    output = tmp_path / "results.csv"

    assert not hasattr(evaluate_asr, "transcribe")
    assert run_main(recordings, transcripts, cache, output) == 0

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["reference"] == "amababi y'ibigori arashye"
    assert rows[0]["transcription"] == "amababi y'ibigori arashye"
    assert float(rows[0]["word_error_rate"]) == 0.0
    assert rows[0]["status"] == "ok"
    assert rows[0]["error"] == ""

    printed = capsys.readouterr()
    assert (
        "Example: file=clip.wav | reference=amababi y'ibigori arashye "
        "| transcription=amababi y'ibigori arashye"
    ) in printed.out
    assert "Failed transcriptions: 0" in printed.out


def test_main_reports_live_backend_failure_as_failed(tmp_path, monkeypatch, capsys):
    recordings, transcripts, cache = setup_dataset(tmp_path)
    cache.write_text("{}", encoding="utf-8")

    def failing_transcribe(self, *args, **kwargs):
        raise requests.HTTPError(
            "401 Client Error: Unauthorized",
            response=SimpleNamespace(status_code=401),
        )

    monkeypatch.setattr(evaluate_asr.SunbirdASR, "transcribe", failing_transcribe)
    output = tmp_path / "results.csv"

    assert run_main(recordings, transcripts, cache, output) == 0

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["status"] == "failed"
    assert rows[0]["word_error_rate"] == ""
    assert "401 Client Error: Unauthorized" in rows[0]["error"]
    assert "HTTP 401" in rows[0]["error"]

    printed = capsys.readouterr()
    assert "Failed clip.wav: HTTPError: 401 Client Error: Unauthorized (HTTP 401)" in printed.err
    assert "Failed transcriptions: 1" in printed.out
    assert "Total word error rate: 0.00%" in printed.out


def test_main_marks_empty_cached_transcription_as_failed(tmp_path, capsys):
    recordings, transcripts, cache = setup_dataset(tmp_path)
    cache.write_text(json.dumps({"clip.wav": ""}), encoding="utf-8")
    output = tmp_path / "results.csv"

    assert run_main(recordings, transcripts, cache, output) == 0

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["status"] == "failed"
    assert rows[0]["word_error_rate"] == ""
    assert "empty transcription" in rows[0]["error"]
    assert "Failed transcriptions: 1" in capsys.readouterr().out

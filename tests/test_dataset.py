"""Tests for the transcript dataset loader and WER metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from app.ml import dataset
from app.ml.metrics import corpus_word_error_rate, word_error_counts, word_error_rate


def write_transcripts(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "text"])
        writer.writerows(rows)


def test_loader_reads_bom_csv_and_resolves_nested_paths(tmp_path):
    recordings = tmp_path / "recordings"
    nested = recordings / "speaker one"
    nested.mkdir(parents=True)
    (nested / "clip.wav").write_bytes(b"wav")
    (recordings / "note.ogg").write_bytes(b"ogg")

    csv_path = tmp_path / "transcripts.csv"
    write_transcripts(
        csv_path,
        [
            ("speaker one/clip.wav", " amababi y'ibigori "),
            ("note.ogg", "isazi y'ibishyimbo"),
        ],
    )

    records = dataset.load_transcripts(csv_path, recordings)

    assert [(record.audio_path.name, record.transcript) for record in records] == [
        ("clip.wav", "amababi y'ibigori"),
        ("note.ogg", "isazi y'ibishyimbo"),
    ]
    assert all(record.audio_path.is_file() for record in records)


def test_loader_skips_empty_text_and_reports_count(tmp_path):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    (recordings / "clip.wav").write_bytes(b"wav")

    csv_path = tmp_path / "transcripts.csv"
    write_transcripts(
        csv_path,
        [
            ("clip.wav", "ubushyuhe ku birayi"),
            ("clip.wav", "   "),
        ],
    )

    stats: dict[str, int] = {}
    records = dataset.load_transcripts(csv_path, recordings, stats=stats)

    assert len(records) == 1
    assert stats["skipped_empty"] == 1


def test_loader_skips_missing_unsupported_and_unsafe_paths(tmp_path):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"wav")

    csv_path = tmp_path / "transcripts.csv"
    write_transcripts(
        csv_path,
        [
            ("missing.wav", "ijambo rimwe"),
            ("clip.aac", "ijambo rimwe"),
            ("../outside.wav", "ijambo rimwe"),
        ],
    )

    stats: dict[str, int] = {}
    assert dataset.load_transcripts(csv_path, recordings, stats=stats) == []
    assert stats["skipped_missing"] == 1
    assert stats["skipped_unsupported"] == 1
    assert stats["skipped_invalid_path"] == 1


def test_loader_accepts_windows_separators(tmp_path):
    recordings = tmp_path / "recordings"
    nested = recordings / "nested"
    nested.mkdir(parents=True)
    (nested / "clip.wav").write_bytes(b"wav")

    csv_path = tmp_path / "transcripts.csv"
    write_transcripts(csv_path, [("nested\\clip.wav", "amazi")])

    records = dataset.load_transcripts(csv_path, recordings)
    assert len(records) == 1
    assert records[0].audio_path == nested / "clip.wav"


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("amababi y'ibigori arashye", "amababi y'ibigori arashye", 0.0),
        ("Amababi", "amababi", 0.0),
        ("a b c", "a x c d", 2 / 3),
        ("a b c", "a c", 1 / 3),
        ("", "", 0.0),
        ("", "ijambo", 1.0),
    ],
)
def test_word_error_rate(reference, hypothesis, expected):
    assert word_error_rate(reference, hypothesis) == pytest.approx(expected)


def test_word_error_rate_ignores_apostrophes_and_hyphens():
    assert word_error_rate("y'ibigori arashye", "yibigori arashye") == pytest.approx(0.0)
    assert word_error_counts("imizi-y'ibishyimbo", "imiziyibishyimbo") == (0, 0, 0, 1)


def test_word_error_counts_returns_edits_and_reference_length():
    assert word_error_counts("a b c", "a x c d") == (1, 0, 1, 3)


def test_corpus_wer_uses_total_reference_words():
    counts = [word_error_counts("a b c", "a b c"), word_error_counts("x y", "x z")]
    assert corpus_word_error_rate(counts) == pytest.approx(1 / 5)

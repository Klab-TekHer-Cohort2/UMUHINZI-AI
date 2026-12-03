"""Tests for the cached transcript alignment script."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts import align_transcripts as align
from scripts.align_transcripts import Alignment, AlignmentResult, Sentence


def write_sentences(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text"])
        writer.writerows(rows)


def write_cache(path: Path, drafts: dict[str, str]) -> None:
    path.write_text(json.dumps(drafts, ensure_ascii=False), encoding="utf-8")


def test_normalize_text_lowercases_and_removes_punctuation_and_apostrophes():
    assert (
        align.normalize_text("  Amababi y'ibigori, arashye!  ")
        == "amababi yibigori arashye"
    )


def test_shuffled_drafts_are_matched_by_similarity_not_position():
    sentences = [
        Sentence("1", "Sentence one."),
        Sentence("2", "Sentence two."),
        Sentence("3", "Sentence three."),
        Sentence("4", "Sentence four."),
    ]

    result = align.assign_recordings(
        ["Sentence four!", "sentence one", "sentence three", "sentence two"],
        sentences,
    )

    assert [match.sentence_id for match in result.alignments] == ["4", "1", "3", "2"]
    assert [match.text for match in result.alignments] == [
        "Sentence four.",
        "Sentence one.",
        "Sentence three.",
        "Sentence two.",
    ]
    assert all(match.similarity > 0.9 for match in result.alignments)
    assert result.conflicts == []
    assert result.missing_ids == []


def test_two_recordings_preferring_the_same_sentence_are_conflicts():
    sentences = [
        Sentence("1", "Sentence one."),
        Sentence("2", "Sentence two."),
        Sentence("3", "Sentence three."),
    ]

    result = align.assign_recordings(
        ["Sentence one.", "Sentence one.", "Sentence three."],
        sentences,
    )

    assert [conflict.sentence_id for conflict in result.conflicts] == ["1"]
    assert result.conflicts[0].recordings == [0, 1]
    assert sorted(match.sentence_id for match in result.alignments) == ["1", "2", "3"]

    paths = [Path(f"recording-{index}.wav") for index in range(3)]
    output = Path("transcripts.csv")
    reviews = align.write_output(output, paths, Path("."), result)
    review_by_file = {review.file: review for review in reviews}
    assert "prefers" in review_by_file["recording-0.wav"].reason
    assert "prefers" in review_by_file["recording-1.wav"].reason


def test_hungarian_fallback_matches_scipy(monkeypatch):
    cost = [
        [4.0, 1.0, 3.0, 2.0, 5.0],
        [2.0, 5.0, 1.0, 4.0, 3.0],
        [3.0, 2.0, 4.0, 1.0, 5.0],
    ]
    expected = align._scipy_assignment(cost)

    assert align._hungarian_assignment(cost) == expected

    def missing_scipy(matrix):
        raise ImportError

    monkeypatch.setattr(align, "_scipy_assignment", missing_scipy)
    assert align._solve_assignment(cost) == expected


def test_write_output_records_review_reasons(tmp_path):
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    output = tmp_path / "transcripts.csv"
    result = AlignmentResult(
        [
            Alignment(0, "7", "Reference sentence.", 0.42, False),
            Alignment(1, "8", "Another reference.", 0.95, True),
        ],
        ["9"],
        [],
    )

    reviews = align.write_output(output, [first, second], tmp_path, result)

    assert [review.sentence_id for review in reviews] == ["7", "8"]
    assert "similarity" in reviews[0].reason
    assert "best two" in reviews[1].reason
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["text"] for row in rows] == [
        "Reference sentence.",
        "Another reference.",
    ]
    assert [row["needs_review"] for row in rows] == ["yes", "yes"]
    assert float(rows[0]["similarity"]) == pytest.approx(0.42, abs=1e-4)


def test_main_ignores_filename_labels_and_reuses_cache(tmp_path, capsys):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    mislabeled = recordings / "WhatsApp Audio 001.opus, sentence three.ogg"
    other_one = recordings / "WhatsApp Ptt 2026-11-30 at 9.00.00 AM.ogg"
    other_two = recordings / "WhatsApp Ptt 2026-11-30 at 8.00.00 AM.ogg"
    for path in (mislabeled, other_one, other_two):
        path.write_bytes(b"audio")

    sentences_file = tmp_path / "sentences.csv"
    write_sentences(
        sentences_file,
        [
            ("1", "Sentence one."),
            ("2", "Sentence two."),
            ("3", "Sentence three."),
            ("4", "Sentence four."),
        ],
    )
    cache = tmp_path / "draft_cache.json"
    write_cache(
        cache,
        {
            mislabeled.name: "Sentence three!",
            other_one.name: "Sentence one.",
            other_two.name: "Sentence two.",
        },
    )
    output = tmp_path / "transcripts.csv"
    argv = [
        "--recordings", str(recordings),
        "--sentences", str(sentences_file),
        "--cache", str(cache),
        "--output", str(output),
    ]

    assert not hasattr(align, "recording_sort_key")
    assert not hasattr(align, "FIRST_FILE_PREFIX")
    assert align.main(argv) == 0

    with output.open(encoding="utf-8", newline="") as handle:
        rows = {row["file"]: row for row in csv.DictReader(handle)}
    assert rows[mislabeled.name]["sentence_id"] == "3"
    assert rows[other_one.name]["sentence_id"] == "1"
    assert rows[other_two.name]["sentence_id"] == "2"
    assert rows[mislabeled.name]["text"] == "Sentence three."
    assert all(row["needs_review"] == "no" for row in rows.values())

    printed = capsys.readouterr().out
    assert "Rows needing review: 0" in printed
    assert "Conflicting preferences: 0" in printed
    assert "Sentence ids without a recording: 4" in printed

    assert align.main(argv) == 0
    with output.open(encoding="utf-8", newline="") as handle:
        second_run = {row["file"]: row for row in csv.DictReader(handle)}
    assert second_run == rows


def test_main_prints_conflicts(tmp_path, capsys):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    first = recordings / "first.ogg"
    second = recordings / "second.ogg"
    first.write_bytes(b"audio")
    second.write_bytes(b"audio")
    sentences_file = tmp_path / "sentences.csv"
    write_sentences(
        sentences_file,
        [("1", "Sentence one."), ("2", "Sentence two.")],
    )
    cache = tmp_path / "draft_cache.json"
    write_cache(cache, {first.name: "Sentence one.", second.name: "Sentence one."})

    assert align.main(
        [
            "--recordings", str(recordings),
            "--sentences", str(sentences_file),
            "--cache", str(cache),
            "--output", str(tmp_path / "transcripts.csv"),
        ]
    ) == 0

    printed = capsys.readouterr().out
    assert "Conflicting preferences: 1" in printed
    assert "sentence 1: first.ogg, second.ogg" in printed


def test_main_fails_instead_of_calling_api_when_a_draft_is_missing(tmp_path):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    audio = recordings / "clip.ogg"
    audio.write_bytes(b"audio")
    sentences_file = tmp_path / "sentences.csv"
    write_sentences(sentences_file, [("1", "Sentence one.")])
    cache = tmp_path / "draft_cache.json"
    write_cache(cache, {})

    with pytest.raises(SystemExit, match="No cached draft"):
        align.main(
            [
                "--recordings", str(recordings),
                "--sentences", str(sentences_file),
                "--cache", str(cache),
                "--output", str(tmp_path / "transcripts.csv"),
            ]
        )

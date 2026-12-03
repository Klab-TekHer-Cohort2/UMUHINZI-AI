"""Align cached Sunbird drafts with the Kinyarwanda sentence list.

Usage (from the project folder, with the venv active):

    python scripts/align_transcripts.py

Matching ignores file names, timestamps, and recording order: every cached draft
is compared with every sentence, and a one-to-one assignment over all sentences
maximises total normalised character similarity. Drafts are read only from
``data/draft_cache.json``; this script never calls the Sunbird API. The CSV
reference text always comes from ``data/sentences.csv``.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml import dataset  # noqa: E402

REVIEW_THRESHOLD = 0.6
AMBIGUITY_GAP = 0.1
FIELDNAMES = ["file", "text", "sentence_id", "similarity", "needs_review"]


class Sentence(NamedTuple):
    id: str
    text: str


class Alignment(NamedTuple):
    index: int
    sentence_id: str
    text: str
    similarity: float
    ambiguous: bool


class Conflict(NamedTuple):
    sentence_id: str
    recordings: list[int]


class AlignmentResult(NamedTuple):
    alignments: list[Alignment]
    missing_ids: list[str]
    conflicts: list[Conflict]


class ReviewRow(NamedTuple):
    file: str
    sentence_id: str
    similarity: float
    reason: str


def _case_insensitive_child(parent: Path, name: str) -> Path:
    direct = parent / name
    if direct.exists():
        return direct
    folded = name.casefold()
    try:
        for child in parent.iterdir():
            if child.name.casefold() == folded:
                return child
    except OSError:
        pass
    return direct


def default_sentences_file() -> Path:
    return _case_insensitive_child(dataset.DATA_DIR, "sentences.csv")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=None)
    parser.add_argument("--sentences", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def relative_name(path: Path, root: Path) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def list_recordings(root: Path) -> list[Path]:
    return [
        path
        for path in Path(root).rglob("*")
        if path.is_file()
        and path.suffix.lower() in dataset.SUPPORTED_AUDIO_EXTENSIONS
    ]


def load_sentences(path: Path | str) -> list[Sentence]:
    sentences: list[Sentence] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sentence_id = (row.get("id") or "").strip()
            text = (row.get("text") or "").strip()
            if sentence_id and text:
                sentences.append(Sentence(sentence_id, text))
    return sentences


def load_cache(path: Path) -> dict[str, str]:
    if not Path(path).exists():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Ignoring unreadable cache {path}: {exc}", file=sys.stderr)
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): value
        for key, value in payload.items()
        if isinstance(value, str)
    }


def cached_drafts(
    paths: Sequence[Path], root: Path, cache_path: Path
) -> list[str]:
    cache = load_cache(cache_path)
    drafts: list[str] = []
    for path in paths:
        key = relative_name(path, root)
        if key not in cache:
            raise SystemExit(
                f"No cached draft for {key}; this script never calls the Sunbird API"
            )
        drafts.append(cache[key])
    print(f"Loaded {len(drafts)} draft(s) from {cache_path}.")
    return drafts


def normalize_text(text: str) -> str:
    cleaned = "".join(
        character
        for character in text.casefold()
        if not unicodedata.category(character).startswith("P")
    )
    return " ".join(cleaned.split())


def character_similarity(draft: str, sentence: str) -> float:
    left = normalize_text(draft)
    right = normalize_text(sentence)
    if not left or not right:
        return 0.0
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


def _scipy_assignment(cost: list[list[float]]) -> list[int]:
    from scipy.optimize import linear_sum_assignment

    row_indices, column_indices = linear_sum_assignment(cost)
    result = [-1] * len(cost)
    for row, column in zip(row_indices, column_indices):
        result[int(row)] = int(column)
    return result


def _hungarian_assignment(cost: Sequence[Sequence[float]]) -> list[int]:
    rows = [list(row) for row in cost]
    count = len(rows)
    if count == 0:
        return []
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("cost matrix rows must have the same length")
    if count > columns:
        raise ValueError("cost matrix must have at least as many columns as rows")

    u = [0.0] * (count + 1)
    v = [0.0] * (columns + 1)
    assigned_row = [0] * (columns + 1)
    previous = [0] * (columns + 1)

    for row in range(1, count + 1):
        assigned_row[0] = row
        column = 0
        minimum = [float("inf")] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column] = True
            current_row = assigned_row[column]
            delta = float("inf")
            next_column = 0
            for candidate in range(1, columns + 1):
                if used[candidate]:
                    continue
                reduced = (
                    rows[current_row - 1][candidate - 1]
                    - u[current_row]
                    - v[candidate]
                )
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    previous[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(columns + 1):
                if used[candidate]:
                    u[assigned_row[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if assigned_row[column] == 0:
                break
        while True:
            earlier = previous[column]
            assigned_row[column] = assigned_row[earlier]
            column = earlier
            if column == 0:
                break

    result = [-1] * count
    for column in range(1, columns + 1):
        if assigned_row[column] != 0:
            result[assigned_row[column] - 1] = column - 1
    return result


def _solve_assignment(cost: list[list[float]]) -> list[int]:
    try:
        return _scipy_assignment(cost)
    except ImportError:
        return _hungarian_assignment(cost)


def assign_recordings(
    drafts: Sequence[str], sentences: Sequence[Sentence]
) -> AlignmentResult:
    count = len(drafts)
    available = len(sentences)
    if count > available:
        raise ValueError(
            f"More recordings ({count}) than sentences ({available}); "
            "cannot assign them one-to-one."
        )

    similarities = [
        [character_similarity(draft, sentence.text) for sentence in sentences]
        for draft in drafts
    ]
    cost = [[1.0 - score for score in row] for row in similarities]
    assignment = _solve_assignment(cost)

    preferred_groups: dict[int, list[int]] = {}
    for index, row in enumerate(similarities):
        preferred = max(range(available), key=lambda column: row[column])
        preferred_groups.setdefault(preferred, []).append(index)
    conflicts = [
        Conflict(sentences[column].id, recordings)
        for column, recordings in preferred_groups.items()
        if len(recordings) > 1
    ]

    alignments: list[Alignment] = []
    used: set[int] = set()
    for index, sentence_index in enumerate(assignment):
        sentence = sentences[sentence_index]
        ordered = sorted(similarities[index], reverse=True)
        gap = ordered[0] - ordered[1] if available > 1 else 1.0
        alignments.append(
            Alignment(
                index,
                sentence.id,
                sentence.text,
                similarities[index][sentence_index],
                gap < AMBIGUITY_GAP,
            )
        )
        used.add(sentence_index)

    missing_ids = [
        sentence.id
        for index, sentence in enumerate(sentences)
        if index not in used
    ]
    return AlignmentResult(alignments, missing_ids, conflicts)


def write_output(
    path: Path,
    paths: Sequence[Path],
    root: Path,
    result: AlignmentResult,
) -> list[ReviewRow]:
    conflicted_rows = {
        row for conflict in result.conflicts for row in conflict.recordings
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    reviews: list[ReviewRow] = []
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for alignment in result.alignments:
            reasons: list[str] = []
            if alignment.similarity < REVIEW_THRESHOLD:
                reasons.append(
                    f"similarity {alignment.similarity:.4f} < {REVIEW_THRESHOLD:.1f}"
                )
            if alignment.ambiguous:
                reasons.append("best two sentences are within 0.1")
            if alignment.index in conflicted_rows:
                reasons.append("another recording also prefers this sentence")
            filename = relative_name(paths[alignment.index], root)
            if reasons:
                reviews.append(
                    ReviewRow(
                        filename,
                        alignment.sentence_id,
                        alignment.similarity,
                        "; ".join(reasons),
                    )
                )
            writer.writerow(
                {
                    "file": filename,
                    "text": alignment.text,
                    "sentence_id": alignment.sentence_id,
                    "similarity": f"{alignment.similarity:.4f}",
                    "needs_review": "yes" if reasons else "no",
                }
            )
    return reviews


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    recordings = args.recordings or dataset.RECORDINGS_DIR
    sentences_path = args.sentences or default_sentences_file()
    cache_path = args.cache or dataset.DATA_DIR / "draft_cache.json"
    output_path = args.output or dataset.DATA_DIR / "transcripts.csv"

    paths = list_recordings(recordings)
    drafts = cached_drafts(paths, recordings, cache_path)
    sentences = load_sentences(sentences_path)
    result = assign_recordings(drafts, sentences)
    reviews = write_output(output_path, paths, recordings, result)

    print(f"Rows needing review: {len(reviews)}")
    for review in reviews:
        print(
            f"  {review.file} -> {review.sentence_id} "
            f"(similarity {review.similarity:.4f}; {review.reason})"
        )
    print(f"Conflicting preferences: {len(result.conflicts)}")
    for conflict in result.conflicts:
        files = ", ".join(
            relative_name(paths[index], recordings) for index in conflict.recordings
        )
        print(f"  sentence {conflict.sentence_id}: {files}")
    print(
        "Sentence ids without a recording: "
        + (", ".join(result.missing_ids) if result.missing_ids else "none")
    )
    print(f"Saved {len(result.alignments)} row(s) to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

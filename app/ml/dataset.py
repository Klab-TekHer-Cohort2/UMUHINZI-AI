"""Load the Kinyarwanda speech transcript dataset.

The CSV lives at `data/transcripts.csv` and is UTF-8 with a BOM, so it must be
read with `utf-8-sig`. The `file` column contains a path relative to
`data/recordings`; recordings may be nested in subfolders and may use any of
the audio formats listed in `SUPPORTED_AUDIO_EXTENSIONS`.

Every returned record pairs an existing audio file with its (non-empty)
reference transcript.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_AUDIO_EXTENSIONS = {".m4a", ".mp3", ".ogg", ".opus", ".wav"}


class TranscriptRecord(NamedTuple):
    """An audio file and the text spoken in it."""

    audio_path: Path
    transcript: str


def _case_insensitive_child(parent: Path, name: str) -> Path | None:
    """Find a file/directory whose name matches `name` ignoring case."""
    if not parent.is_dir():
        return None

    direct = parent / name
    if direct.exists():
        return direct

    folded = name.casefold()
    try:
        for child in parent.iterdir():
            if child.name.casefold() == folded:
                return child
    except OSError:
        return None
    return None


def _default_data_dir() -> Path:
    found = _case_insensitive_child(PROJECT_ROOT, "data")
    return found if found is not None and found.is_dir() else PROJECT_ROOT / "data"


DATA_DIR = _default_data_dir()


def _default_recordings_dir() -> Path:
    found = _case_insensitive_child(DATA_DIR, "recordings")
    return found if found is not None and found.is_dir() else DATA_DIR / "recordings"


def _default_transcripts_file() -> Path:
    found = _case_insensitive_child(DATA_DIR, "transcripts.csv")
    return found if found is not None else DATA_DIR / "transcripts.csv"


RECORDINGS_DIR = _default_recordings_dir()
TRANSCRIPTS_FILE = _default_transcripts_file()


def _relative_path_parts(relative_path: str) -> tuple[str, ...] | None:
    """Normalize a CSV path, refusing absolute paths and parent traversal."""
    normalized = relative_path.strip().replace("\\", "/")
    if not normalized:
        return None

    parts = Path(normalized).parts
    if Path(normalized).is_absolute() or ".." in parts:
        return None
    return parts


def _resolve_audio_path(recordings_dir: Path, relative_path: str) -> Path | None:
    """Resolve a CSV path safely, allowing nested folders and case differences."""
    parts = _relative_path_parts(relative_path)
    if parts is None:
        return None

    candidate = recordings_dir
    for index, part in enumerate(parts):
        direct = candidate / part
        if direct.exists():
            candidate = direct
        else:
            match = _case_insensitive_child(candidate, part)
            if match is None:
                return None
            candidate = match

        if index < len(parts) - 1 and not candidate.is_dir():
            return None

    if not candidate.is_file():
        return None

    try:
        resolved = candidate.resolve()
        resolved_root = recordings_dir.resolve()
    except OSError:
        return None

    if not resolved.is_relative_to(resolved_root):
        return None
    return resolved


def load_transcripts(
    transcripts_file: Path | str | None = None,
    recordings_dir: Path | str | None = None,
    *,
    skip_empty_text: bool = True,
    stats: dict[str, int] | None = None,
) -> list[TranscriptRecord]:
    """Return ``(audio_path, transcript)`` records from the CSV.

    Rows with an empty transcript are skipped by default. When `stats` is a
    dictionary, the number of skipped rows is stored under ``skipped_empty``,
    ``skipped_missing``, ``skipped_unsupported`` and ``skipped_invalid_path``.
    """
    csv_path = Path(transcripts_file) if transcripts_file else TRANSCRIPTS_FILE
    root = Path(recordings_dir) if recordings_dir else RECORDINGS_DIR

    counts = {
        "skipped_empty": 0,
        "skipped_missing": 0,
        "skipped_unsupported": 0,
        "skipped_invalid_path": 0,
    }

    records: list[TranscriptRecord] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            transcript = (row.get("text") or "").strip()
            if skip_empty_text and not transcript:
                counts["skipped_empty"] += 1
                continue

            relative_path = (row.get("file") or "").strip()
            parts = _relative_path_parts(relative_path)
            audio_path = _resolve_audio_path(root, relative_path)
            if audio_path is None:
                suffix = Path(parts[-1]).suffix.lower() if parts else ""
                if parts is None:
                    counts["skipped_invalid_path"] += 1
                elif suffix not in SUPPORTED_AUDIO_EXTENSIONS:
                    counts["skipped_unsupported"] += 1
                else:
                    counts["skipped_missing"] += 1
                continue

            records.append(TranscriptRecord(audio_path, transcript))

    if stats is not None:
        stats.update(counts)
    return records


load_dataset = load_transcripts

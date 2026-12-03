"""Evaluate the configured ASR backend against data/transcripts.csv.

Usage (from the project folder, with the venv active):

    python scripts/evaluate_asr.py --backend sunbird
    python scripts/evaluate_asr.py --backend nvidia

For ``sunbird``, drafts already present in ``data/draft_cache.json`` are reused
without another API call. Files that still need a live transcription are sent
through the selected backend directly, so errors are reported instead of being
silently turned into empty transcriptions. Failed and empty results are marked
``failed`` in the output CSV and excluded from the word error rate.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from app.ml import dataset  # noqa: E402
from app.ml.metrics import corpus_word_error_rate, word_error_counts, word_error_rate  # noqa: E402
from app.services.asr import NvidiaASR, SunbirdASR  # noqa: E402
from app.services.audio import prepare_wav_16k_mono  # noqa: E402
from scripts.align_transcripts import load_cache  # noqa: E402

BACKENDS = ("sunbird", "nvidia")
FIELDNAMES = ["file", "reference", "transcription", "word_error_rate", "status", "error"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=None,
        help="ASR backend to use (default: ASR_BACKEND from .env)",
    )
    parser.add_argument("--transcripts", type=Path, default=None)
    parser.add_argument("--recordings", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def _http_status(exc: BaseException) -> object | None:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if status is not None:
            return status
        current = current.__cause__ or current.__context__
    return None


def _format_error(exc: BaseException) -> str:
    status = _http_status(exc)
    message = f"{type(exc).__name__}: {exc}"
    if status is not None:
        message += f" (HTTP {status})"
    return message


def _live_transcribe(backend: str, path: Path) -> str:
    prepared = prepare_wav_16k_mono(
        path.read_bytes(), filename=path.name
    )
    asr = SunbirdASR() if backend == "sunbird" else NvidiaASR()
    return asr.transcribe(
        prepared.data,
        filename=prepared.filename,
        content_type=prepared.content_type,
    )


def evaluate(
    *,
    backend: str,
    transcripts_file: Path | None = None,
    recordings_dir: Path | None = None,
    cache_file: Path | None = None,
    output_file: Path | None = None,
) -> tuple[list[dict[str, object]], float, dict[str, int]]:
    """Return result rows, corpus WER over successes, and dataset/failure stats."""
    stats: dict[str, int] = {}
    records = dataset.load_transcripts(
        transcripts_file,
        recordings_dir,
        stats=stats,
    )

    root = Path(recordings_dir) if recordings_dir else dataset.RECORDINGS_DIR
    cache_path = cache_file or dataset.DATA_DIR / "draft_cache.json"
    cache = load_cache(cache_path) if backend == "sunbird" else {}

    rows: list[dict[str, object]] = []
    counts: list[tuple[int, int, int, int]] = []
    failed = 0

    for index, record in enumerate(records, start=1):
        relative_path = os.path.relpath(record.audio_path, root).replace(os.sep, "/")
        error = ""
        result = ""
        try:
            if backend == "sunbird" and relative_path in cache:
                result = cache[relative_path]
            else:
                result = _live_transcribe(backend, record.audio_path)
            if not result.strip():
                raise ValueError("empty transcription")
        except Exception as exc:
            error = _format_error(exc)
            print(f"Failed {relative_path}: {error}", file=sys.stderr)
            failed += 1
            result = ""

        if error:
            status = "failed"
            error_rate = None
        else:
            status = "ok"
            counts.append(word_error_counts(record.transcript, result))
            error_rate = word_error_rate(record.transcript, result)

        rows.append(
            {
                "file": relative_path,
                "reference": record.transcript,
                "transcription": result,
                "word_error_rate": "" if error_rate is None else f"{error_rate:.4f}",
                "status": status,
                "error": error,
            }
        )
        if index == 1:
            print(
                f"Example: file={relative_path} | reference={record.transcript} "
                f"| transcription={result}"
            )
        if error_rate is None:
            print(f"[{index}/{len(records)}] {relative_path}: FAILED")
        else:
            print(f"[{index}/{len(records)}] {relative_path}: WER {error_rate:.2%}")

    stats["failed"] = failed
    return rows, corpus_word_error_rate(counts), stats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    backend = (args.backend or config.ASR_BACKEND or "").strip().lower()
    if backend not in BACKENDS:
        raise SystemExit("Choose a backend with --backend sunbird or --backend nvidia")

    output = args.output or (
        dataset.DATA_DIR / f"results_{backend}.csv"
    )
    rows, total_wer, stats = evaluate(
        backend=backend,
        transcripts_file=args.transcripts,
        recordings_dir=args.recordings,
        cache_file=args.cache,
    )

    skipped = stats.get("skipped_empty", 0)
    if skipped:
        print(f"Skipped {skipped} record(s) with an empty text column.")
    for key, label in (
        ("skipped_missing", "missing audio file"),
        ("skipped_unsupported", "unsupported audio format"),
        ("skipped_invalid_path", "invalid file path"),
    ):
        if stats.get(key):
            print(f"Skipped {stats[key]} record(s) with {label}.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Failed transcriptions: {stats['failed']}")
    print(f"Total word error rate: {total_wer:.2%}")
    print(f"Saved results to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

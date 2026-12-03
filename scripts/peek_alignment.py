"""Peek at the first aligned transcript rows without calling any API.

Usage (from the project folder, with the venv active):

    python scripts/peek_alignment.py

Reads ``data/transcripts.csv`` and ``data/draft_cache.json``, prints the first
20 rows with the cached Sunbird draft and the CSV reference text, then prints
the average similarity for each block of 10 rows.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml import dataset  # noqa: E402
from scripts.align_transcripts import load_cache  # noqa: E402

HEADERS = ("row", "file", "draft", "reference", "similarity")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--block-size", type=int, default=10)
    return parser.parse_args(argv)


def read_rows(path: Path, limit: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def similarity_value(row: dict[str, str]) -> float:
    try:
        return float((row.get("similarity") or "").strip())
    except ValueError:
        return 0.0


def print_table(table: list[tuple[str, ...]]) -> None:
    widths = [
        max(len(header), *(len(row[index]) for row in table))
        for index, header in enumerate(HEADERS)
    ]
    print(" | ".join(header.ljust(widths[index]) for index, header in enumerate(HEADERS)))
    print("-+-".join("-" * width for width in widths))
    for row in table:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit < 1 or args.block_size < 1:
        raise SystemExit("--limit and --block-size must be positive")

    transcripts_path = args.transcripts or dataset.DATA_DIR / "transcripts.csv"
    cache_path = args.cache or dataset.DATA_DIR / "draft_cache.json"
    if not Path(transcripts_path).exists():
        raise SystemExit(f"Missing transcripts file: {transcripts_path}")

    cache = load_cache(cache_path)
    rows = read_rows(transcripts_path, args.limit)
    if not rows:
        print("No transcript rows to show.")
        return 0

    table: list[tuple[str, ...]] = []
    for number, row in enumerate(rows, start=1):
        filename = (row.get("file") or "").strip()
        table.append(
            (
                str(number),
                filename,
                cache.get(filename, ""),
                (row.get("text") or "").strip(),
                (row.get("similarity") or "").strip(),
            )
        )

    print_table(table)
    for start in range(0, len(rows), args.block_size):
        block = rows[start : start + args.block_size]
        average = sum(similarity_value(row) for row in block) / len(block)
        print(
            f"Average similarity for rows {start + 1}-{start + len(block)}: "
            f"{average:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

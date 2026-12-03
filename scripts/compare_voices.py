"""Compare Kinya Flex speakers, Meta MMS and Sunbird on the same sentences.

Usage (from the project folder, with the venv active):

    python scripts/compare_voices.py
    python scripts/compare_voices.py --limit 10
    python scripts/compare_voices.py --backends kinyaflex mms
    python scripts/compare_voices.py --backends kinyaflex --speakers 0 1

The script reads the first N sentences from ``Data/sentences.csv``, synthesizes
each one with every selected voice, writes the audio to
``Data/tts_probe/<backend>/`` and prints the elapsed seconds per sentence. The
files are for a Kinyarwanda listening test and are git-ignored.

Kinya Flex TTS by C4IR Rwanda and KiNLP, CC-BY-4.0.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config
from app.services.tts import KinyaFlexTTS, MmsTTS, SunbirdTTS, TTSError

DEFAULT_SENTENCES = PROJECT_ROOT / "Data" / "sentences.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "Data" / "tts_probe"
ALL_BACKENDS = ("kinyaflex", "mms", "sunbird")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences",
        type=Path,
        default=DEFAULT_SENTENCES,
        help="CSV with id,text columns (default: Data/sentences.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of sentences to synthesize (default: 10)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Folder for generated audio (default: Data/tts_probe)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=ALL_BACKENDS,
        default=list(ALL_BACKENDS),
        help="Backends to compare (default: all)",
    )
    parser.add_argument(
        "--speakers",
        nargs="+",
        type=int,
        choices=(0, 1, 2),
        default=[0, 1, 2],
        help="Kinya Flex speaker ids to compare (default: 0 1 2)",
    )
    return parser.parse_args(argv)


def load_sentences(path: Path, limit: int) -> list[tuple[str, str]]:
    if limit < 1:
        raise SystemExit("--limit must be at least 1")
    if not path.exists():
        raise SystemExit(f"Sentences file not found: {path}")

    sentences: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            raw_id = (row.get("id") or "").strip()
            sentence_id = re.sub(r"[^A-Za-z0-9_-]+", "-", raw_id) or str(
                len(sentences) + 1
            )
            sentences.append((sentence_id, text))
            if len(sentences) >= limit:
                break
    if not sentences:
        raise SystemExit(f"No sentences found in {path}")
    return sentences


def build_jobs(
    args: argparse.Namespace,
) -> list[tuple[str, Callable[[str], object]]]:
    jobs: list[tuple[str, Callable[[str], object]]] = []

    if "kinyaflex" in args.backends:
        for speaker in args.speakers:
            backend = KinyaFlexTTS(speaker=speaker)
            jobs.append(
                (
                    f"kinyaflex-speaker-{speaker}",
                    lambda text, backend=backend: backend.synthesize(text),
                )
            )

    if "mms" in args.backends:
        backend = MmsTTS()
        jobs.append(("mms", lambda text, backend=backend: backend.synthesize(text)))

    if "sunbird" in args.backends:
        if not config.sunbird_is_configured():
            print("sunbird: skipped (SUNBIRD_API_TOKEN is not configured)")
        else:
            backend = SunbirdTTS()
            jobs.append(
                ("sunbird", lambda text, backend=backend: backend.synthesize(text))
            )

    return jobs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sentences = load_sentences(args.sentences, args.limit)
    jobs = build_jobs(args)
    if not jobs:
        print("No backends selected.")
        return 1

    print(f"sentences: {len(sentences)} from {args.sentences}")
    print("Kinya Flex TTS by C4IR Rwanda and KiNLP, CC-BY-4.0.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for name, synthesize in jobs:
        backend_dir = args.out_dir / name
        backend_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{name}")

        for sentence_id, text in sentences:
            started = time.perf_counter()
            try:
                audio = synthesize(text)
            except TTSError as exc:
                failures += 1
                print(f"  {sentence_id}: FAILED: {exc}")
                continue
            elapsed = time.perf_counter() - started

            if not audio.data:
                failures += 1
                print(f"  {sentence_id}: FAILED: empty audio ({elapsed:.2f}s)")
                continue

            output = backend_dir / f"{sentence_id}.wav"
            output.write_bytes(audio.data)
            print(
                f"  {sentence_id}: {elapsed:.2f}s "
                f"{len(audio.data)} bytes -> {output.name}"
            )

    print(f"\nDone. {failures} failure(s). Audio in {args.out_dir}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

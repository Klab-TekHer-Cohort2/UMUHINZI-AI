"""Listen-test helper for local Meta MMS and Sunbird TTS.

Usage (from the project folder, with the venv active):

    python scripts/probe_tts.py --text "amababi y'ibigori arashye"
    python scripts/probe_tts.py --diagnosis "imvura nyinshi yangije imyaka yanjye"
    python scripts/probe_tts.py --pest fall_armyworm
    python scripts/probe_tts.py --diagnosis "amababi y'ibigori arashye kandi afite uduhumbi" --backend sunbird --temperatures 0.2 0.3 0.5

The script prints the exact text sent to the TTS backend, synthesizes it, saves
each response under ``Data/tts_probe`` and reports byte size and elapsed time.
MMS is local and cached; Sunbird calls the API once per temperature and uses
SunbirdTTS directly, so failures are printed instead of falling back to silent
mock audio. Use ``--dry-run`` to inspect the text without synthesis.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config
from app.i18n import rw
from app.ml import diagnosis
from app.services import tts
from app.services.tts import SunbirdTTS, TTSError

DEFAULT_TEMPERATURES = (0.2, 0.3, 0.5)
DEFAULT_DIAGNOSIS = "amababi y'ibigori arashye kandi afite uduhumbi"

EXTENSIONS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/flac": "flac",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Exact written text to speak")
    source.add_argument(
        "--diagnosis",
        help="Symptom sentence; the script prints the generated diagnosis reply",
    )
    source.add_argument("--pest", help="Pest id from the knowledge base")
    parser.add_argument(
        "--backend",
        choices=("mms", "sunbird", "mock"),
        default="mms",
        help="TTS backend to probe",
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=list(DEFAULT_TEMPERATURES),
        help="Sunbird temperature values to compare",
    )
    parser.add_argument("--language", default=None, help="Override TTS_LANGUAGE")
    parser.add_argument("--voice", default=None, help="Override TTS_VOICE")
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override SUNBIRD_TIMEOUT_SECONDS for slow API responses",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "Data" / "tts_probe",
        help="Folder for generated audio files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact spoken text without calling Sunbird",
    )
    return parser.parse_args(argv)


def resolve_written_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.diagnosis:
        result = diagnosis.diagnose(args.diagnosis)
        print(
            f"diagnosis: category={result.category} "
            f"pest={result.pest_id} confidence={result.confidence:.2f}"
        )
        return diagnosis.build_reply(result)
    if args.pest:
        if args.pest not in diagnosis.load_pests():
            raise SystemExit(f"Unknown pest id: {args.pest}")
        return diagnosis.build_reply(diagnosis.result_for_pest(args.pest))

    result = diagnosis.diagnose(DEFAULT_DIAGNOSIS)
    print(
        f"diagnosis: category={result.category} "
        f"pest={result.pest_id} confidence={result.confidence:.2f}"
    )
    return diagnosis.build_reply(result)


def extension_for(content_type: str) -> str:
    return EXTENSIONS.get(content_type.split(";")[0].strip().lower(), "bin")


def slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")[:48]
    return cleaned or "tts"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    written = resolve_written_text(args)
    spoken = rw.spoken_reply(written)
    language = (args.language or config.TTS_LANGUAGE or "kin").strip()
    voice = (args.voice or config.TTS_VOICE or "Keza").strip()

    print(f"written: {written}")
    print(f"spoken:  {spoken}")
    print(f"length: {len(spoken)} chars, {len(spoken.split())} words")
    mode = "stream" if args.backend == "sunbird" else "local"
    print(f"request: backend={args.backend} language={language} voice={voice} mode={mode}")

    if args.dry_run:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(spoken.encode("utf-8")).hexdigest()[:8]
    stem = f"{slug(spoken)}-{digest}"

    if args.backend == "mms":
        started = time.perf_counter()
        audio = tts.synthesize(
            written,
            backend="mms",
            language=language,
            voice=voice,
        )
        elapsed = time.perf_counter() - started
        if not audio.data:
            print(f"mms: FAILED: no audio produced ({elapsed:.2f}s)")
            return 1

        output = args.out_dir / f"{stem}-mms.wav"
        output.write_bytes(audio.data)
        print(f"mms: {output.name} {len(audio.data)} bytes {audio.content_type}")
        print(f"first call: {elapsed:.2f}s")

        started = time.perf_counter()
        cached = tts.synthesize(
            written,
            backend="mms",
            language=language,
            voice=voice,
        )
        print(
            f"cached call: {time.perf_counter() - started:.4f}s "
            f"(same bytes={cached.data == audio.data})"
        )
        return 0

    if args.backend == "mock":
        audio = tts.synthesize(written, backend="mock")
        print(f"mock: no audio ({len(audio.data)} bytes)")
        return 0

    if not config.sunbird_is_configured():
        raise SystemExit("SUNBIRD_API_TOKEN is not configured; add it to .env")

    for temperature in args.temperatures:
        backend = SunbirdTTS(
            language=language,
            voice=voice,
            temperature=temperature,
            timeout=args.timeout,
        )
        try:
            audio = backend.synthesize(spoken)
        except TTSError as exc:
            print(f"temperature={temperature}: FAILED: {exc}")
            continue
        if not audio.data:
            print(f"temperature={temperature}: FAILED: empty audio")
            continue

        extension = extension_for(audio.content_type)
        filename = f"{stem}-t{str(temperature).replace('.', '_')}.{extension}"
        output = args.out_dir / filename
        output.write_bytes(audio.data)
        print(
            f"temperature={temperature}: {output.name} "
            f"{len(audio.data)} bytes {audio.content_type}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

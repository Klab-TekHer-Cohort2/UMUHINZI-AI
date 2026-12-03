"""Measure Kinyarwanda TTS cut-offs for full sentences and joined chunks.

Usage (from the project folder, with the venv active):

    python scripts/tts_cutoff_check.py
    python scripts/tts_cutoff_check.py --backends kinyaflex mms
    python scripts/tts_cutoff_check.py --sentence-limit 15 --timeout 10

Audio is written to ``Data/tts_probe/cutoff/<backend>/`` (git-ignored). A file is
called "cut" when the RMS energy of its last 150 ms is not near silence.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config
from app.i18n import rw
from app.services import tts

BACKENDS = ("kinyaflex", "sunbird", "mms")
DEFAULT_SENTENCE_LIMIT = 15
TAIL_SECONDS = 0.150
NEAR_SILENT_RMS = 0.02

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


@dataclass(frozen=True)
class ProbeText:
    label: str
    text: str
    spoken: str


@dataclass(frozen=True)
class Measurement:
    backend: str
    label: str
    mode: str
    filename: str
    duration: float
    characters: int
    seconds_per_10_chars: float
    tail_rms: float
    tail_peak: float
    cut: bool
    error: str = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sentences",
        type=Path,
        default=PROJECT_ROOT / "Data" / "sentences.csv",
        help="CSV with an id and text column",
    )
    parser.add_argument(
        "--sentence-limit",
        type=int,
        default=DEFAULT_SENTENCE_LIMIT,
        help="How many CSV sentences to probe",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=BACKENDS,
        default=list(BACKENDS),
        help="Backends to probe",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "Data" / "tts_probe" / "cutoff",
        help="Folder for generated audio",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override SUNBIRD_TIMEOUT_SECONDS for this probe",
    )
    return parser.parse_args(argv)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")[:48] or "tts"


def probe_texts(path: Path, limit: int) -> list[ProbeText]:
    rows: list[ProbeText] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            if not text or len(rows) >= limit:
                continue
            rows.append(
                ProbeText(
                    label=f"sentence-{row.get('id') or len(rows) + 1}",
                    text=text,
                    spoken=rw.spoken_advice(text),
                )
            )
    for label, text in (
        ("greeting", rw.WEB_CALL_GREETING),
        ("greeting-voice", rw.VOICE_WELCOME),
        ("follow-up-menu", rw.VOICE_MENU),
        ("follow-up-repeat", rw.VOICE_REPEAT),
        ("follow-up-record", rw.VOICE_RECORD),
    ):
        rows.append(
            ProbeText(label=label, text=text, spoken=rw.spoken_advice(text))
        )
    return rows


def extension_for(content_type: str) -> str:
    return EXTENSIONS.get(content_type.split(";")[0].strip().lower(), "bin")


def _read_wav(data: bytes) -> tuple[int, list[float]]:
    with wave.open(io.BytesIO(data), "rb") as reader:
        rate = reader.getframerate()
        width = reader.getsampwidth()
        channels = reader.getnchannels()
        raw = reader.readframes(reader.getnframes())
    if width == 1:
        values = [(byte - 128) / 128.0 for byte in raw]
    elif width == 2:
        count = len(raw) // 2
        values = [value / 32768.0 for value in _unpack_i16(raw, count)]
    elif width == 4:
        count = len(raw) // 4
        values = [value / 2147483648.0 for value in _unpack_i32(raw, count)]
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if channels > 1:
        values = [
            sum(values[index : index + channels]) / channels
            for index in range(0, len(values), channels)
        ]
    return rate, values


def _unpack_i16(raw: bytes, count: int) -> list[int]:
    import struct

    return list(struct.unpack("<" + "h" * count, raw[: count * 2]))


def _unpack_i32(raw: bytes, count: int) -> list[int]:
    import struct

    return list(struct.unpack("<" + "i" * count, raw[: count * 4]))


def measure(
    *,
    backend: str,
    label: str,
    mode: str,
    filename: str,
    data: bytes,
    characters: int,
    error: str = "",
) -> Measurement:
    if error:
        return Measurement(
            backend=backend,
            label=label,
            mode=mode,
            filename=filename,
            duration=0.0,
            characters=characters,
            seconds_per_10_chars=0.0,
            tail_rms=0.0,
            tail_peak=0.0,
            cut=False,
            error=error,
        )

    try:
        rate, values = _read_wav(data)
    except Exception as exc:
        return Measurement(
            backend=backend,
            label=label,
            mode=mode,
            filename=filename,
            duration=0.0,
            characters=characters,
            seconds_per_10_chars=0.0,
            tail_rms=0.0,
            tail_peak=0.0,
            cut=False,
            error=f"{type(exc).__name__}: could not decode audio",
        )

    duration = len(values) / rate if rate else 0.0
    tail_count = max(1, int(round(rate * TAIL_SECONDS)))
    tail = values[-tail_count:] or [0.0]
    tail_rms = math.sqrt(sum(sample * sample for sample in tail) / len(tail))
    tail_peak = max(abs(sample) for sample in tail)
    cut = tail_rms > NEAR_SILENT_RMS
    return Measurement(
        backend=backend,
        label=label,
        mode=mode,
        filename=filename,
        duration=duration,
        characters=characters,
        seconds_per_10_chars=duration * 10.0 / max(1, characters),
        tail_rms=tail_rms,
        tail_peak=tail_peak,
        cut=cut,
    )


def _backend(backend: str, timeout: int | None):
    if backend == "kinyaflex":
        return tts.KinyaFlexTTS()
    if backend == "mms":
        return tts.MmsTTS()
    return tts.SunbirdTTS(
        timeout=timeout or config.SUNBIRD_TIMEOUT_SECONDS,
        voice=config.TTS_VOICE,
        language=config.TTS_LANGUAGE,
    )


def probe_backend(
    *,
    backend: str,
    texts: list[ProbeText],
    out_dir: Path,
    timeout: int | None,
) -> tuple[list[Measurement], dict[str, str]]:
    directory = out_dir / backend
    directory.mkdir(parents=True, exist_ok=True)
    measurements: list[Measurement] = []
    verdicts: dict[str, str] = {}

    if backend == "kinyaflex" and not tts.kinyaflex_is_available():
        return measurements, {"error": "Kinya Flex dependencies unavailable"}
    if backend == "mms" and not tts.mms_is_available():
        return measurements, {"error": "MMS dependencies unavailable"}
    if backend == "sunbird" and not config.sunbird_is_configured():
        return measurements, {"error": "Sunbird token not configured"}

    try:
        engine = _backend(backend, timeout)
    except Exception as exc:
        return measurements, {"error": f"{type(exc).__name__}: backend unavailable"}

    for item in texts:
        stem = f"{_slug(item.label)}-{_slug(item.spoken)[:24]}"
        full_cut = False
        joined_cut = False

        try:
            full = engine.synthesize(item.spoken)
            if not full.data:
                raise tts.TTSError("empty audio")
            filename = f"{stem}-full.{extension_for(full.content_type)}"
            (directory / filename).write_bytes(full.data)
            result = measure(
                backend=backend,
                label=item.label,
                mode="full",
                filename=filename,
                data=full.data,
                characters=len(item.spoken),
            )
            measurements.append(result)
            full_cut = result.cut
        except Exception as exc:
            measurements.append(
                measure(
                    backend=backend,
                    label=item.label,
                    mode="full",
                    filename=f"{stem}-full.wav",
                    data=b"",
                    characters=len(item.spoken),
                    error=f"{type(exc).__name__}: synthesis failed",
                )
            )

        chunks = tts.split_speech(item.spoken)
        audios: list[tts.SynthesizedAudio] = []
        chunk_cut = False
        for index, chunk in enumerate(chunks):
            try:
                audio = engine.synthesize(chunk.text)
                if not audio.data:
                    raise tts.TTSError("empty audio")
                audios.append(audio)
                filename = (
                    f"{stem}-chunk{index + 1:02d}."
                    f"{extension_for(audio.content_type)}"
                )
                (directory / filename).write_bytes(audio.data)
                result = measure(
                    backend=backend,
                    label=item.label,
                    mode="chunk",
                    filename=filename,
                    data=audio.data,
                    characters=len(chunk.text),
                )
                measurements.append(result)
                chunk_cut = chunk_cut or result.cut
            except Exception as exc:
                measurements.append(
                    measure(
                        backend=backend,
                        label=item.label,
                        mode="chunk",
                        filename=f"{stem}-chunk{index + 1:02d}.wav",
                        data=b"",
                        characters=len(chunk.text),
                        error=f"{type(exc).__name__}: synthesis failed",
                    )
                )
                audios.append(tts.SynthesizedAudio())

        if audios and any(audio.data for audio in audios):
            try:
                target_rate = (
                    tts.KINYAFLEX_SAMPLE_RATE if backend == "kinyaflex" else None
                )
                joined = tts._join_chunks(chunks, audios, target_rate=target_rate)
                if not joined.data:
                    raise tts.TTSError("empty joined audio")
                filename = f"{stem}-joined.wav"
                (directory / filename).write_bytes(joined.data)
                result = measure(
                    backend=backend,
                    label=item.label,
                    mode="joined",
                    filename=filename,
                    data=joined.data,
                    characters=len(item.spoken),
                )
                measurements.append(result)
                joined_cut = result.cut
            except Exception as exc:
                measurements.append(
                    measure(
                        backend=backend,
                        label=item.label,
                        mode="joined",
                        filename=f"{stem}-joined.wav",
                        data=b"",
                        characters=len(item.spoken),
                        error=f"{type(exc).__name__}: join failed",
                    )
                )

        if full_cut:
            verdicts[item.label] = "model output"
        elif joined_cut or chunk_cut:
            verdicts[item.label] = "chunk joiner"
        else:
            verdicts[item.label] = "neither (dashboard player)"

    return measurements, verdicts


def print_table(measurements: list[Measurement]) -> None:
    headers = (
        "backend",
        "text",
        "mode",
        "file",
        "chars",
        "s",
        "s/10ch",
        "tailRMS",
        "tailPeak",
        "state",
    )
    rows = []
    for item in measurements:
        state = "ERROR" if item.error else ("CUT" if item.cut else "ok")
        rows.append(
            (
                item.backend,
                item.label,
                item.mode,
                item.filename,
                str(item.characters),
                f"{item.duration:.2f}",
                f"{item.seconds_per_10_chars:.2f}",
                f"{item.tail_rms:.4f}",
                f"{item.tail_peak:.4f}",
                state,
            )
        )
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        if rows
        else len(headers[index])
        for index in range(len(headers))
    ]
    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def print_verdicts(verdicts: dict[str, dict[str, str]]) -> None:
    print("\nCut step by backend:")
    for backend, by_text in verdicts.items():
        if "error" in by_text:
            print(f"  {backend}: {by_text['error']}")
            continue
        counts: dict[str, int] = {}
        for verdict in by_text.values():
            counts[verdict] = counts.get(verdict, 0) + 1
        summary = ", ".join(f"{name}: {count}" for name, count in sorted(counts.items()))
        print(f"  {backend}: {summary}")
        for label, verdict in by_text.items():
            print(f"    {label}: {verdict}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    texts = probe_texts(args.sentences, args.sentence_limit)
    print(f"Probing {len(texts)} texts ({args.sentence_limit} CSV sentences + prompts)")
    measurements: list[Measurement] = []
    verdicts: dict[str, dict[str, str]] = {}
    for backend in args.backends:
        found, verdict = probe_backend(
            backend=backend,
            texts=texts,
            out_dir=args.out_dir,
            timeout=args.timeout,
        )
        measurements.extend(found)
        verdicts[backend] = verdict
    print()
    print_table(measurements)
    print_verdicts(verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

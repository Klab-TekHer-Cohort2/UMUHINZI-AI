"""Text-to-speech behind a small `synthesize(text)` abstraction.

Backends are selected with `TTS_BACKEND` in `.env` (`mms`, `sunbird`,
`kinyaflex` or `mock`):

- `mms` (default) - loads `facebook/mms-tts-kin` locally with `transformers`
  once, then synthesizes on CPU with no network calls per reply.
- `kinyaflex` - optional local Kinya Flex TTS model from C4IR Rwanda / KiNLP
  (CC-BY-4.0). The checkpoint is downloaded once with `huggingface_hub`, then
  reused from `KINYAFLEX_MODEL_DIR`. It runs at 24 kHz, supports speakers 0-2,
  and needs the optional `requirements-kinyaflex.txt` dependencies.
- `mock` - no network and no audio. It is the last resort when both real
  backends fail. It returns empty bytes so the dashboard hides the player and
  `/voice` falls back to `<Say>`. This keeps the whole demo usable without API
  keys. It can also be selected directly for a silent demo.
- `sunbird` - calls Sunbird AI's Kinyarwanda TTS endpoint
  (`POST /tasks/audio/speech`) with `language`, `voice`, `temperature`, a fixed
  `seed` and `response_mode=stream`, using the existing `SUNBIRD_API_TOKEN`.
  Language and voice come from config (`kin` / `Keza` by default) so Sunbird
  never falls back to Luganda. Written replies are rewritten for speech by
  `rw.spoken_advice()` before synthesis (full detail, no truncation); the text
  shown on screen is untouched.
  If Sunbird returns a signed `audio_url` instead of raw bytes, we download it.
  On any error we log a clear warning (never the token or the signed URL) and
  fall back to `TTS_FALLBACK`, then to mock, i.e. no audio.

Text is normalized before synthesis: curly apostrophes become `'`, emoji and
unsupported symbols are dropped (with a log line), and the remaining words are
never split at an apostrophe. The spoken reply is packed into chunks of at
least three words, split only at whitespace when it exceeds 120 characters or
12 words. Each chunk is synthesized on its own, cached on disk on its own, and
joined back into one mono 16-bit WAV with a 200 ms padded, 20 ms faded ending
plus the recorded pause: 0.25 s after a comma and 0.6 s after `. ! ?`, `;`, `:`
or a line break. If the main backend fails for a chunk, only that chunk uses
the fallback chain.

Synthesized audio is cached briefly in memory so `/voice` can expose a stable
`<Play url="...">` URL to Africa's Talking. Backend output is also cached on
disk by `(chunk text, backend, voice)` so repeated replies are instant. If the
main backend fails or is unavailable, `TTS_FALLBACK` is tried; if that also
fails, mock is used and a warning names the failed backend and the fallback
used.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import re
import shutil
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from app import config
from app.i18n.rw import spoken_advice

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "kin"  # ISO 639-3 code for Kinyarwanda
DEFAULT_VOICE = "Keza"
TTS_SEED = 42
MAX_TTS_BYTES = 10 * 1024 * 1024
CACHE_TTL_SECONDS = 3600
CACHE_MAX_ITEMS = 128
PAUSE_AFTER_COMMA = 0.25
PAUSE_AFTER_SENTENCE = 0.6
MAX_CHUNK_CHARS = 120
MIN_CHUNK_WORDS = 3
MAX_CHUNK_WORDS = 12
CHUNK_END_PADDING = 0.2
CHUNK_FADE_OUT = 0.02
_ALLOWED_SPEECH_MARKS = frozenset(".,;:!?'\"-")
_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
KINYAFLEX_SAMPLE_RATE = 24000
KINYAFLEX_SPEAKERS = {0: "female 1", 1: "female 2", 2: "male"}


class TTSError(RuntimeError):
    """Raised when the real TTS backend cannot produce audio."""


@dataclass(frozen=True)
class SynthesizedAudio:
    """Audio bytes and their MIME type (empty data = no audio available)."""

    data: bytes = b""
    content_type: str = "audio/wav"


@dataclass(frozen=True)
class SpeechChunk:
    """A piece of spoken text and the silence to add after it."""

    text: str
    pause_after: float = 0.0


_SPLIT_DELIMITERS = re.compile(r"([.!?;:,\n])")


def _has_words(text: str) -> bool:
    return any(character.isalnum() for character in text)


def normalize_speech_text(text: str) -> str:
    """Normalize quotes and drop characters the TTS voices cannot speak."""
    normalized = unicodedata.normalize("NFKC", text).translate(
        _APOSTROPHE_TRANSLATION
    )
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    kept: list[str] = []
    dropped: list[str] = []
    for character in normalized:
        if (
            character.isalnum()
            or character.isspace()
            or character in _ALLOWED_SPEECH_MARKS
        ):
            kept.append(character)
        else:
            dropped.append(character)

    cleaned = "".join(kept)
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()

    if dropped:
        unique = "".join(dict.fromkeys(dropped))
        logger.info(
            "Dropped %d unsupported TTS character(s), e.g. %r",
            len(dropped),
            unique[:20],
        )
    return cleaned


def _split_long_chunk(chunk: SpeechChunk) -> list[SpeechChunk]:
    """Split an over-long chunk at word boundaries without breaking words."""
    words = chunk.text.split()
    if len(chunk.text) <= MAX_CHUNK_CHARS and len(words) <= MAX_CHUNK_WORDS:
        return [chunk]

    pieces: list[list[str]] = []
    current: list[str] = []
    for word in words:
        candidate = [*current, word]
        candidate_text = " ".join(candidate)
        if current and (
            len(candidate_text) > MAX_CHUNK_CHARS
            or len(candidate) > MAX_CHUNK_WORDS
        ):
            pieces.append(current)
            current = [word]
        else:
            current = candidate
    if current:
        pieces.append(current)

    if len(pieces) > 1 and len(pieces[-1]) < MIN_CHUNK_WORDS:
        short = pieces.pop()
        needed = MIN_CHUNK_WORDS - len(short)
        if len(pieces[-1]) >= MIN_CHUNK_WORDS + needed:
            moved = pieces[-1][-needed:]
            pieces[-1] = pieces[-1][:-needed]
            pieces.append([*moved, *short])
        else:
            pieces[-1] = [*pieces[-1], *short]

    if len(pieces) <= 1:
        text = " ".join(pieces[0]) if pieces else chunk.text
        return [SpeechChunk(text, chunk.pause_after)]

    return [
        SpeechChunk(
            " ".join(piece),
            PAUSE_AFTER_COMMA if index < len(pieces) - 1 else chunk.pause_after,
        )
        for index, piece in enumerate(pieces)
    ]


def _split_speech_segments(text: str) -> list[SpeechChunk]:
    """Split on punctuation while keeping every word intact."""
    normalized = normalize_speech_text(text)
    segments: list[SpeechChunk] = []
    buffer = ""

    for part in _SPLIT_DELIMITERS.split(normalized):
        if part in {".", "!", "?", ";", ":", ",", "\n"}:
            pause = PAUSE_AFTER_COMMA if part == "," else PAUSE_AFTER_SENTENCE
            if part != "\n":
                buffer += part
            candidate = buffer.strip()
            if _has_words(candidate):
                segments.append(SpeechChunk(candidate, pause))
            elif segments:
                previous = segments[-1]
                segments[-1] = SpeechChunk(
                    f"{previous.text}{candidate}",
                    max(previous.pause_after, pause),
                )
            buffer = ""
        else:
            buffer += part

    leftover = buffer.strip()
    if leftover:
        if _has_words(leftover):
            segments.append(SpeechChunk(leftover, 0.0))
        elif segments:
            previous = segments[-1]
            segments[-1] = SpeechChunk(
                f"{previous.text}{leftover}", previous.pause_after
            )
    return segments


def _pack_segments(segments: list[SpeechChunk]) -> list[SpeechChunk]:
    """Combine short fragments so each chunk has at least three words."""
    packed: list[SpeechChunk] = []
    current: SpeechChunk | None = None

    for segment in segments:
        if current is None:
            current = segment
            continue

        if (
            len(current.text.split()) >= MIN_CHUNK_WORDS
            and current.pause_after > 0
        ):
            packed.append(current)
            current = segment
            continue

        combined = SpeechChunk(
            f"{current.text} {segment.text}".strip(),
            segment.pause_after,
        )
        if (
            len(combined.text.split()) <= MAX_CHUNK_WORDS
            and len(combined.text) <= MAX_CHUNK_CHARS
        ):
            current = combined
        elif len(current.text.split()) < MIN_CHUNK_WORDS:
            current = combined
        else:
            packed.append(current)
            current = segment

    if current is not None:
        packed.append(current)

    if len(packed) > 1 and len(packed[-1].text.split()) < MIN_CHUNK_WORDS:
        short = packed.pop()
        previous = packed[-1]
        packed[-1] = SpeechChunk(
            f"{previous.text} {short.text}".strip(),
            short.pause_after,
        )
    return packed


def split_speech(text: str) -> list[SpeechChunk]:
    """Split normalized text into chunks without breaking words or apostrophes."""
    expanded: list[SpeechChunk] = []
    for chunk in _pack_segments(_split_speech_segments(text)):
        expanded.extend(_split_long_chunk(chunk))
    return expanded


class BaseTTS:
    """Interface every text-to-speech backend must implement."""

    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> SynthesizedAudio:
        raise NotImplementedError


class MockTTS(BaseTTS):
    """Safe fallback: never calls the network and never returns fake audio."""

    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> SynthesizedAudio:
        return SynthesizedAudio()


def mms_is_available() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "scipy")
    )


def kinyaflex_is_available() -> bool:
    """True when the optional Kinya Flex runtime packages are installed."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in (
            "torch",
            "torchaudio",
            "deepkin",
            "librosa",
            "huggingface_hub",
        )
    )


def kinyaflex_model_loaded() -> bool:
    """True once the checkpoint has been loaded into memory."""
    return KinyaFlexTTS._model is not None


class MmsTTS(BaseTTS):
    """Local Kinyarwanda speech synthesis with Meta's MMS VITS model."""

    _model = None
    _tokenizer = None
    _torch = None
    _wavfile = None
    _sample_rate = 22050
    _load_lock = threading.Lock()

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (
            model_name or config.MMS_TTS_MODEL or "facebook/mms-tts-kin"
        ).strip()

    def _load(self) -> None:
        if MmsTTS._model is not None and MmsTTS._tokenizer is not None:
            return
        with MmsTTS._load_lock:
            if MmsTTS._model is not None and MmsTTS._tokenizer is not None:
                return
            if not mms_is_available():
                raise TTSError(
                    "Local MMS TTS needs torch, transformers and scipy installed"
                )
            try:
                from scipy.io import wavfile
                from transformers import AutoTokenizer, VitsModel

                import torch
            except ImportError as exc:
                raise TTSError(
                    "Local MMS TTS needs torch, transformers and scipy installed"
                ) from exc
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = VitsModel.from_pretrained(self.model_name)
            except Exception as exc:
                raise TTSError(
                    f"Could not load MMS TTS model '{self.model_name}'"
                ) from exc
            model.eval()
            MmsTTS._model = model
            MmsTTS._tokenizer = tokenizer
            MmsTTS._torch = torch
            MmsTTS._wavfile = wavfile
            MmsTTS._sample_rate = int(
                getattr(model.config, "sampling_rate", MmsTTS._sample_rate)
            )

    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> SynthesizedAudio:
        if not text.strip():
            return SynthesizedAudio()

        self._load()
        try:
            inputs = MmsTTS._tokenizer(text=text, return_tensors="pt")
            with MmsTTS._torch.inference_mode():
                waveform = MmsTTS._model(**inputs).waveform
        except Exception as exc:
            raise TTSError(f"MMS TTS synthesis failed: {exc}") from exc

        try:
            pcm = (
                (waveform.squeeze(0).cpu().numpy() * 32767)
                .clip(-32768, 32767)
                .astype("<i2")
            )
            buffer = io.BytesIO()
            MmsTTS._wavfile.write(buffer, MmsTTS._sample_rate, pcm)
        except Exception as exc:
            raise TTSError("Could not encode MMS TTS audio as WAV") from exc

        data = buffer.getvalue()
        if not data:
            raise TTSError("MMS TTS returned empty audio")
        return SynthesizedAudio(data=data, content_type="audio/wav")


class KinyaFlexTTS(BaseTTS):
    """Local Kinya Flex TTS from C4IR Rwanda / KiNLP (CC-BY-4.0)."""

    _model = None
    _device = None
    _sample_rate = KINYAFLEX_SAMPLE_RATE
    _load_lock = threading.Lock()
    _infer_lock = threading.Lock()

    def __init__(
        self,
        speaker: int | str | None = None,
        device: str | None = None,
        checkpoint: str | Path | None = None,
    ) -> None:
        raw_speaker = config.KINYAFLEX_SPEAKER if speaker is None else speaker
        try:
            self.speaker = int(raw_speaker)
        except (TypeError, ValueError) as exc:
            raise TTSError(
                f"KINYAFLEX_SPEAKER must be 0, 1 or 2; got {raw_speaker!r}"
            ) from exc
        if self.speaker not in KINYAFLEX_SPEAKERS:
            raise TTSError(
                f"KINYAFLEX_SPEAKER must be 0, 1 or 2; got {self.speaker}"
            )
        self.device = (
            device if device is not None else config.KINYAFLEX_DEVICE or "auto"
        ).strip().lower()
        if checkpoint is not None:
            path = Path(checkpoint)
            self.checkpoint = (
                path if path.is_absolute() else config.BASE_DIR / path
            )
        else:
            self.checkpoint = config.kinyaflex_checkpoint_path()

    def _resolve_device(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise TTSError(
                    "KINYAFLEX_DEVICE=cuda but CUDA is not available"
                )
            return torch.device("cuda")
        if self.device == "cpu":
            return torch.device("cpu")
        raise TTSError(
            f"KINYAFLEX_DEVICE must be auto, cpu or cuda; got {self.device!r}"
        )

    def _ensure_checkpoint(self) -> Path:
        path = self.checkpoint
        try:
            if path.exists() and path.stat().st_size > 0:
                return path
        except OSError as exc:
            raise TTSError(
                f"Could not read Kinya Flex checkpoint '{path.name}'"
            ) from exc

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise TTSError(
                "huggingface_hub is required to download the Kinya Flex checkpoint"
            ) from exc
        except OSError as exc:
            raise TTSError(
                f"Could not create Kinya Flex model folder '{path.parent}'"
            ) from exc

        logger.info(
            "Downloading Kinya Flex TTS checkpoint %s/%s to %s (first run only)",
            config.KINYAFLEX_REPO_ID,
            config.KINYAFLEX_CHECKPOINT_FILENAME,
            path.parent,
        )
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=config.KINYAFLEX_REPO_ID,
                    filename=config.KINYAFLEX_CHECKPOINT_FILENAME,
                    local_dir=str(path.parent),
                )
            )
        except Exception as exc:
            raise TTSError(
                "Could not download the Kinya Flex TTS checkpoint from "
                f"{config.KINYAFLEX_REPO_ID}"
            ) from exc

        try:
            if downloaded.resolve() != path.resolve():
                shutil.copyfile(downloaded, path)
        except OSError as exc:
            raise TTSError(
                f"Could not store Kinya Flex checkpoint at '{path}'"
            ) from exc

        if not path.exists() or path.stat().st_size == 0:
            raise TTSError("Downloaded Kinya Flex checkpoint is missing or empty")
        return path

    def _load(self) -> None:
        if KinyaFlexTTS._model is not None:
            return
        with KinyaFlexTTS._load_lock:
            if KinyaFlexTTS._model is not None:
                return
            if not kinyaflex_is_available():
                raise TTSError(
                    "Kinya Flex TTS needs the optional dependencies; install "
                    "requirements-kinyaflex.txt"
                )
            try:
                from deepkin.models.flex_tts import FlexKinyaTTS
            except Exception as exc:
                raise TTSError("Could not import DeepKIN Kinya Flex TTS") from exc

            device = self._resolve_device()
            checkpoint = self._ensure_checkpoint()
            started = time.perf_counter()
            try:
                model = FlexKinyaTTS.from_pretrained(device, str(checkpoint))
            except Exception as exc:
                raise TTSError(
                    f"Could not load Kinya Flex checkpoint '{checkpoint.name}'"
                ) from exc

            model.eval()
            KinyaFlexTTS._model = model
            KinyaFlexTTS._device = device
            logger.info(
                "Kinya Flex TTS loaded from %s on %s in %.1fs",
                checkpoint,
                device,
                time.perf_counter() - started,
            )

    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> SynthesizedAudio:
        if not text.strip():
            return SynthesizedAudio()

        self._load()
        try:
            import torch
            from deepkin.data.kinya_norm import text_to_sequence
            from deepkin.modules.tts_commons import intersperse

            ids = text_to_sequence(text, norm=True)
            if not ids:
                raise TTSError("Kinya Flex TTS could not convert the text to tokens")
            ids = intersperse(ids, 0)
            started = time.perf_counter()
            with KinyaFlexTTS._infer_lock, torch.inference_mode():
                waveform = KinyaFlexTTS._model(ids, self.speaker, speed=1.0)
            elapsed = time.perf_counter() - started
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Kinya Flex TTS synthesis failed: {exc}") from exc

        try:
            samples = waveform.detach().cpu().float().numpy().reshape(-1)
            pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(KINYAFLEX_SAMPLE_RATE)
                writer.writeframes(pcm.tobytes())
        except Exception as exc:
            raise TTSError("Could not encode Kinya Flex TTS audio as WAV") from exc

        data = buffer.getvalue()
        if not data:
            raise TTSError("Kinya Flex TTS returned empty audio")
        logger.info(
            "Kinya Flex TTS synthesized %d chars with speaker %d in %.2fs",
            len(text),
            self.speaker,
            elapsed,
        )
        return SynthesizedAudio(data=data, content_type="audio/wav")


def _extract_audio_url(payload: object) -> str | None:
    """Read a signed audio URL from the different Sunbird response shapes."""
    if not isinstance(payload, dict):
        return None

    candidates = [
        payload.get("audio_url"),
        payload.get("url"),
        payload.get("output"),
        payload.get("data"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, dict):
            for key in ("audio_url", "url", "output"):
                nested = candidate.get(key)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return None


def _absolute_url(url: str) -> str:
    """Sunbird sometimes returns a host without the scheme."""
    if url.startswith(("http://", "https://")):
        return url
    return f"https://{url}"


def _looks_like_audio(content_type: str, data: bytes) -> bool:
    if content_type.startswith("audio/"):
        return True
    return data.startswith(
        (b"RIFF", b"ID3", b"OggS", b"fLaC", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")
    )


class SunbirdTTS(BaseTTS):
    """Real Kinyarwanda speech synthesis via the Sunbird AI API."""

    def __init__(
        self,
        token: str | None = None,
        url: str | None = None,
        timeout: int | None = None,
        voice: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
    ) -> None:
        # Read secrets at call time; never hardcode or log them.
        self.token = (token if token is not None else config.SUNBIRD_API_TOKEN).strip()
        self.url = url or config.SUNBIRD_TTS_URL
        self.timeout = timeout or config.SUNBIRD_TIMEOUT_SECONDS
        self.language = (
            language if language is not None else config.TTS_LANGUAGE or DEFAULT_LANGUAGE
        ).strip()
        self.voice = (voice if voice is not None else config.TTS_VOICE).strip() or DEFAULT_VOICE
        self.temperature = (
            config.TTS_TEMPERATURE if temperature is None else float(temperature)
        )

    def synthesize(
        self, text: str, *, language: str | None = None
    ) -> SynthesizedAudio:
        if not text.strip():
            return SynthesizedAudio()
        if not self.token:
            raise TTSError(
                "SUNBIRD_API_TOKEN is not set; add it to .env or use TTS_BACKEND=mock"
            )

        payload: dict[str, object] = {
            "text": text,
            "language": self.language or DEFAULT_LANGUAGE,
            "voice": self.voice or DEFAULT_VOICE,
            "response_mode": "stream",
            "temperature": self.temperature,
            "seed": TTS_SEED,
        }

        headers = {"Authorization": f"Bearer {self.token}"}
        try:
            response = requests.post(
                self.url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise TTSError("Sunbird TTS request timed out") from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403):
                raise TTSError(
                    "Sunbird token is invalid or expired (HTTP "
                    f"{status}); create a fresh token at https://api.sunbird.ai/keys"
                ) from exc
            raise TTSError(f"Sunbird TTS returned HTTP {status}") from exc
        except requests.RequestException as exc:
            raise TTSError("Could not reach the Sunbird TTS API") from exc

        content_type = (
            response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        )
        looks_like_json = "json" in content_type or response.content.lstrip()[:1] in (
            b"{",
            b"[",
        )

        if looks_like_json:
            try:
                body = response.json()
            except ValueError as exc:
                raise TTSError("Sunbird TTS returned invalid JSON") from exc

            audio_url = _extract_audio_url(body)
            if not audio_url:
                raise TTSError("Sunbird TTS response did not include audio")
            try:
                download = requests.get(
                    _absolute_url(audio_url), timeout=self.timeout
                )
                download.raise_for_status()
            except requests.RequestException as exc:
                raise TTSError("Could not download Sunbird TTS audio") from exc
            data = download.content
            content_type = (
                download.headers.get("Content-Type", "").split(";")[0].strip()
                or "audio/wav"
            )
            if not _looks_like_audio(content_type, data):
                raise TTSError("Sunbird TTS download was not audio")
        else:
            data = response.content
            if not _looks_like_audio(content_type, data):
                raise TTSError("Sunbird TTS returned a non-audio response")

        if not data:
            raise TTSError("Sunbird TTS returned empty audio")
        if len(data) > MAX_TTS_BYTES:
            raise TTSError("Sunbird TTS audio is too large")
        return SynthesizedAudio(data=data, content_type=content_type or "audio/wav")


_OUTPUT_CACHE: dict[tuple[str, str, str], SynthesizedAudio] = {}
_OUTPUT_CACHE_LOCK = threading.Lock()


def _output_cache_key(text: str, backend: str, voice: str) -> tuple[str, str, str]:
    return (text, backend, voice)


def _output_cache_paths(key: tuple[str, str, str]) -> tuple[Path, Path]:
    digest = hashlib.sha256("\0".join(key).encode("utf-8")).hexdigest()
    directory = Path(config.TTS_CACHE_DIR)
    return directory / f"{digest}.audio", directory / f"{digest}.json"


def _read_output_cache(key: tuple[str, str, str]) -> SynthesizedAudio | None:
    with _OUTPUT_CACHE_LOCK:
        cached = _OUTPUT_CACHE.get(key)
    if cached is not None:
        return cached
    if not config.TTS_CACHE_ENABLED:
        return None

    audio_path, meta_path = _output_cache_paths(key)
    try:
        if not audio_path.exists() or not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = audio_path.read_bytes()
    except (OSError, ValueError):
        return None
    if not data:
        return None

    audio = SynthesizedAudio(
        data=data,
        content_type=meta.get("content_type") or "audio/wav",
    )
    with _OUTPUT_CACHE_LOCK:
        _OUTPUT_CACHE[key] = audio
    return audio


def _write_output_cache(key: tuple[str, str, str], audio: SynthesizedAudio) -> None:
    if not audio.data:
        return
    with _OUTPUT_CACHE_LOCK:
        _OUTPUT_CACHE[key] = audio
    if not config.TTS_CACHE_ENABLED:
        return

    try:
        directory = Path(config.TTS_CACHE_DIR)
        directory.mkdir(parents=True, exist_ok=True)
        audio_path, meta_path = _output_cache_paths(key)
        temporary = audio_path.with_suffix(".tmp")
        temporary.write_bytes(audio.data)
        temporary.replace(audio_path)
        meta_path.write_text(
            json.dumps({"content_type": audio.content_type}),
            encoding="utf-8",
        )
    except OSError:
        return


SUPPORTED_BACKENDS = {"mms", "sunbird", "kinyaflex", "mock"}


def _normalize_backend(name: str | None, default: str) -> str:
    normalized = (name if name is not None else default or "mock").strip().lower()
    return normalized if normalized in SUPPORTED_BACKENDS else "mock"


def _backend_label(name: str) -> str:
    if name == "mms":
        return "MMS"
    if name == "sunbird":
        return "Sunbird"
    if name == "kinyaflex":
        return "Kinya Flex"
    return "mock (no audio)"


def _voice_for_backend(backend_name: str, voice: str | None = None) -> str:
    """Return the cache/voice key appropriate for a backend."""
    if backend_name == "kinyaflex":
        if voice is not None:
            try:
                return str(int(voice))
            except (TypeError, ValueError):
                pass
        return str(config.KINYAFLEX_SPEAKER)
    if voice is not None:
        return voice
    return (config.TTS_VOICE or DEFAULT_VOICE).strip()


def _synthesize_with_backend(
    backend_name: str,
    text: str,
    *,
    language: str | None,
    voice: str,
) -> SynthesizedAudio:
    if backend_name == "mms":
        return MmsTTS().synthesize(text, language=language)
    if backend_name == "sunbird":
        return SunbirdTTS(voice=voice).synthesize(text, language=language)
    if backend_name == "kinyaflex":
        return KinyaFlexTTS(
            speaker=_voice_for_backend("kinyaflex", voice)
        ).synthesize(text, language=language)
    return MockTTS().synthesize(text, language=language)


def _synthesize_chunk(
    chunk: SpeechChunk,
    *,
    backend_name: str,
    fallback_name: str,
    language: str | None,
    voice_name: str,
) -> SynthesizedAudio:
    """Synthesize one chunk, using the fallback chain for this chunk only."""
    key = _output_cache_key(chunk.text, backend_name, voice_name)
    cached = _read_output_cache(key)
    if cached is not None:
        return cached

    if backend_name == "mock":
        return MockTTS().synthesize(chunk.text, language=language)

    try:
        audio = _synthesize_with_backend(
            backend_name, chunk.text, language=language, voice=voice_name
        )
        _write_output_cache(key, audio)
        return audio
    except Exception as exc:
        if fallback_name == "mock":
            logger.warning(
                "%s TTS failed: %s. Falling back to %s.",
                _backend_label(backend_name),
                exc,
                _backend_label("mock"),
            )
            return MockTTS().synthesize(chunk.text, language=language)

        logger.warning(
            "%s TTS failed: %s. Falling back to %s.",
            _backend_label(backend_name),
            exc,
            _backend_label(fallback_name),
        )
        try:
            audio = _synthesize_with_backend(
                fallback_name,
                chunk.text,
                language=language,
                voice=_voice_for_backend(fallback_name),
            )
            _write_output_cache(key, audio)
            return audio
        except Exception as fallback_exc:
            logger.warning(
                "%s TTS failed: %s. Falling back to %s.",
                _backend_label(fallback_name),
                fallback_exc,
                _backend_label("mock"),
            )
            return MockTTS().synthesize(chunk.text, language=language)


def _wav_sample_rate(data: bytes) -> int:
    with wave.open(io.BytesIO(data), "rb") as reader:
        return reader.getframerate()


def _wav_to_mono16(data: bytes, target_rate: int) -> bytes:
    """Decode WAV bytes to mono 16-bit PCM at target_rate."""
    with wave.open(io.BytesIO(data), "rb") as reader:
        source_rate = reader.getframerate()
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        raw = reader.readframes(reader.getnframes())

    if sample_width == 1:
        samples = (
            np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        packed = (
            np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        )
        values = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sample_width}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if source_rate != target_rate and samples.size:
        duration = samples.size / source_rate
        target_size = max(1, int(round(duration * target_rate)))
        samples = np.interp(
            np.linspace(0.0, 1.0, target_size, dtype=np.float64),
            np.linspace(0.0, 1.0, samples.size, dtype=np.float64),
            samples,
        ).astype(np.float32)

    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    return pcm.tobytes()


def _apply_fade_out(pcm: bytes, sample_rate: int) -> bytes:
    """Fade the last CHUNK_FADE_OUT seconds of one chunk to avoid clicks."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    fade_frames = min(
        samples.size,
        max(1, int(round(sample_rate * CHUNK_FADE_OUT))),
    )
    if fade_frames:
        samples[-fade_frames:] *= np.linspace(
            1.0, 0.0, fade_frames, endpoint=False, dtype=np.float32
        )
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def _join_chunks(
    chunks: list[SpeechChunk],
    audios: list[SynthesizedAudio],
    *,
    target_rate: int | None = None,
) -> SynthesizedAudio:
    """Join chunk audio with end padding, fades and the recorded pauses."""
    pairs = [
        (chunk, audio)
        for chunk, audio in zip(chunks, audios)
        if audio.data
    ]
    if not pairs:
        return SynthesizedAudio()

    try:
        target_rate = target_rate or _wav_sample_rate(pairs[0][1].data)
        padding = b"\x00\x00" * int(round(target_rate * CHUNK_END_PADDING))
        parts: list[bytes] = []
        for index, (chunk, audio) in enumerate(pairs):
            pcm = _wav_to_mono16(audio.data, target_rate)
            parts.append(_apply_fade_out(pcm, target_rate))
            parts.append(padding)
            if index < len(pairs) - 1 and chunk.pause_after > 0:
                silence_frames = int(round(target_rate * chunk.pause_after))
                parts.append(b"\x00\x00" * silence_frames)

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(target_rate)
            writer.writeframes(b"".join(parts))
        return SynthesizedAudio(buffer.getvalue(), "audio/wav")
    except (wave.Error, EOFError, ValueError, TypeError) as exc:
        logger.warning("Could not join TTS audio chunks as WAV: %s", exc)
        content_types = {audio.content_type for _, audio in pairs}
        if len(content_types) == 1:
            return SynthesizedAudio(
                b"".join(audio.data for _, audio in pairs),
                pairs[0][1].content_type,
            )
        return pairs[0][1]


def synthesize(
    text: str,
    *,
    language: str | None = None,
    backend: str | None = None,
    voice: str | None = None,
) -> SynthesizedAudio:
    """Synthesize speech chunk by chunk, with per-chunk fallback and pauses."""
    backend_name = _normalize_backend(backend, config.TTS_BACKEND)
    fallback_name = _normalize_backend(config.TTS_FALLBACK, "sunbird")
    voice_name = _voice_for_backend(backend_name, voice)
    spoken = spoken_advice(text)
    if not spoken:
        return SynthesizedAudio()

    chunks = split_speech(spoken)
    if not chunks:
        return SynthesizedAudio()

    if backend_name == "mock":
        return MockTTS().synthesize(spoken, language=language)

    audios = [
        _synthesize_chunk(
            chunk,
            backend_name=backend_name,
            fallback_name=fallback_name,
            language=language,
            voice_name=voice_name,
        )
        for chunk in chunks
    ]
    target_rate = (
        KINYAFLEX_SAMPLE_RATE if backend_name == "kinyaflex" else None
    )
    return _join_chunks(chunks, audios, target_rate=target_rate)


@dataclass(frozen=True)
class CachedAudio:
    data: bytes
    content_type: str
    expires_at: float


_audio_cache: dict[str, CachedAudio] = {}


def cache_audio(text: str, audio: SynthesizedAudio) -> str:
    """Cache audio under a hash of the text and return its public key."""
    if not audio.data:
        return ""

    now = time.time()
    for key, item in list(_audio_cache.items()):
        if item.expires_at <= now:
            _audio_cache.pop(key, None)

    key = hashlib.sha256(f"{audio.content_type}:{text}".encode("utf-8")).hexdigest()
    _audio_cache[key] = CachedAudio(
        data=audio.data,
        content_type=audio.content_type,
        expires_at=now + CACHE_TTL_SECONDS,
    )
    while len(_audio_cache) > CACHE_MAX_ITEMS:
        _audio_cache.pop(next(iter(_audio_cache)))
    return key


def get_cached_audio(key: str) -> CachedAudio | None:
    item = _audio_cache.get(key)
    if item is None:
        return None
    if item.expires_at <= time.time():
        _audio_cache.pop(key, None)
        return None
    return item


def clear_cache() -> None:
    """Useful for tests and a clean demo restart."""
    _audio_cache.clear()
    with _OUTPUT_CACHE_LOCK:
        _OUTPUT_CACHE.clear()
    try:
        directory = Path(config.TTS_CACHE_DIR)
        for pattern in ("*.audio", "*.json", "*.tmp"):
            for path in directory.glob(pattern):
                path.unlink()
    except OSError:
        return

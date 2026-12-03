"""Central configuration, loaded from environment variables / `.env`.

Keeping all settings in one place makes it easy to explain during the demo.
Copy `.env.example` to `.env` before running the server.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = folder that contains `app/`.
BASE_DIR = Path(__file__).resolve().parent.parent

# Load `.env` if it exists (it is git-ignored and only used locally).
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to a default."""
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    """Read a float environment variable, falling back to a default."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# --- Africa's Talking (telephony / SMS) ---
AT_USERNAME = os.getenv("AT_USERNAME", "sandbox")
AT_API_KEY = os.getenv("AT_API_KEY", "").strip()
AT_SENDER_ID = os.getenv("AT_SENDER_ID", "UMUHINZI")
AT_USSD_CODE = os.getenv("AT_USSD_CODE", "*123#")

# --- Outbreak early warning ---
OUTBREAK_THRESHOLD = _int("OUTBREAK_THRESHOLD", 3)
OUTBREAK_WINDOW_DAYS = _int("OUTBREAK_WINDOW_DAYS", 7)

# --- Storage ---
DATABASE_PATH = os.getenv("DATABASE_PATH", "umuhinzi.db")
# Make a relative DB path relative to the project root, not the CWD.
DB_FILE = Path(DATABASE_PATH)
if not DB_FILE.is_absolute():
    DB_FILE = BASE_DIR / DB_FILE

# --- ASR / TTS backends ---
# `mock` is the safe ASR default. TTS defaults to the free local Meta MMS model;
# set TTS_BACKEND=sunbird, kinyaflex or mock in `.env` to override it.
ASR_BACKEND = os.getenv("ASR_BACKEND", "mock").strip().lower()
if ASR_BACKEND not in {"mock", "sunbird", "nvidia"}:
    ASR_BACKEND = "mock"
ASR_FALLBACK = os.getenv("ASR_FALLBACK", "sunbird").strip().lower()
TTS_BACKEND = os.getenv("TTS_BACKEND", "mms").strip().lower() or "mms"
TTS_FALLBACK = os.getenv("TTS_FALLBACK", "sunbird").strip().lower() or "sunbird"

DEFAULT_NVIDIA_ASR_MODEL = "nvidia/stt_rw_conformer_transducer_large"
NVIDIA_ASR_MODEL = os.getenv("NVIDIA_ASR_MODEL", DEFAULT_NVIDIA_ASR_MODEL).strip()

# --- Sunbird AI speech services (free developer tier) ---
# One token is shared by STT and TTS. Never commit or log this value.
SUNBIRD_API_TOKEN = os.getenv("SUNBIRD_API_TOKEN", "").strip()
SUNBIRD_STT_URL = os.getenv(
    "SUNBIRD_STT_URL", "https://api.sunbird.ai/tasks/audio/transcriptions"
).strip()
SUNBIRD_TTS_URL = os.getenv(
    "SUNBIRD_TTS_URL", "https://api.sunbird.ai/tasks/audio/speech"
).strip()
SUNBIRD_TTS_VOICE = os.getenv("SUNBIRD_TTS_VOICE", "").strip()
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "kin").strip() or "kin"
TTS_VOICE = (
    os.getenv("TTS_VOICE", "Keza").strip() or SUNBIRD_TTS_VOICE or "Keza"
)
TTS_TEMPERATURE = _float("TTS_TEMPERATURE", 0.5)
SUNBIRD_TIMEOUT_SECONDS = _int("SUNBIRD_TIMEOUT_SECONDS", 45)

# --- Local Meta MMS-TTS ---
MMS_TTS_MODEL = os.getenv("MMS_TTS_MODEL", "facebook/mms-tts-kin").strip()
TTS_CACHE_DIR = Path(
    os.getenv("TTS_CACHE_DIR", str(BASE_DIR / "Data" / "tts_cache"))
)
if not TTS_CACHE_DIR.is_absolute():
    TTS_CACHE_DIR = BASE_DIR / TTS_CACHE_DIR
TTS_CACHE_ENABLED = os.getenv("TTS_CACHE_ENABLED", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# --- Kinya Flex TTS (C4IR Rwanda / KiNLP, CC-BY-4.0) ---
# Optional local model. The ~1.1 GB checkpoint is downloaded once with
# huggingface_hub and reused from Data/kinyaflex_model/.
KINYAFLEX_REPO_ID = os.getenv(
    "KINYAFLEX_REPO_ID", "C4IR-RW/kinya-flex-tts"
).strip()
KINYAFLEX_CHECKPOINT_FILENAME = os.getenv(
    "KINYAFLEX_CHECKPOINT_FILENAME", "kinya_flex_tts_base_trained.pt"
).strip()
KINYAFLEX_CHECKPOINT = os.getenv("KINYAFLEX_CHECKPOINT", "").strip()
KINYAFLEX_MODEL_DIR = Path(
    os.getenv("KINYAFLEX_MODEL_DIR", str(BASE_DIR / "Data" / "kinyaflex_model"))
)
if not KINYAFLEX_MODEL_DIR.is_absolute():
    KINYAFLEX_MODEL_DIR = BASE_DIR / KINYAFLEX_MODEL_DIR
# 0 = female 1, 1 = female 2, 2 = male.
KINYAFLEX_SPEAKER = _int("KINYAFLEX_SPEAKER", 0)
KINYAFLEX_DEVICE = os.getenv("KINYAFLEX_DEVICE", "auto").strip().lower() or "auto"


def kinyaflex_checkpoint_path() -> Path:
    """Return the configured local checkpoint path (downloaded on first use)."""
    if KINYAFLEX_CHECKPOINT:
        path = Path(KINYAFLEX_CHECKPOINT)
        return path if path.is_absolute() else BASE_DIR / path
    return KINYAFLEX_MODEL_DIR / KINYAFLEX_CHECKPOINT_FILENAME


def africastalking_is_configured() -> bool:
    """True when real API keys are present; otherwise SMS/voice runs in dry-run mode."""
    return bool(AT_API_KEY) and AT_API_KEY != "your_africastalking_api_key_here"


def sunbird_is_configured() -> bool:
    """True when a Sunbird token is available. Used only for status displays."""
    return bool(SUNBIRD_API_TOKEN)

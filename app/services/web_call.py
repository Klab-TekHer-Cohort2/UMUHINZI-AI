"""Orchestration for the dashboard's web phone (Call tab).

The web phone is stateless like the other channels: the dashboard keeps the
chat history and sends one recording per turn. This module reuses the same
`asr.transcribe()`, diagnosis/outbreak pipeline, `rw.spoken_reply()` and
`tts.synthesize()` code as `/asr`, `/voice` and `/tts`; it only adds the
location-aware outbreak warning and a short-lived playback URL.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app import config
from app.db import storage
from app.i18n import rw
from app.ml import diagnosis
from app.services import asr, tts, webhooks

logger = logging.getLogger(__name__)


@dataclass
class WebCallSession:
    district: str | None = None
    sector: str | None = None
    location_asked: bool = False
    sector_asked: bool = False
    crop: str | None = None
    symptoms: list[str] = field(default_factory=list)
    asked_questions: set[str] = field(default_factory=set)
    followup_turns: int = 0


_web_sessions: dict[str, WebCallSession] = {}


def _get_session(session_id: str) -> WebCallSession:
    return _web_sessions.setdefault(session_id, WebCallSession())


def clear_sessions() -> None:
    _web_sessions.clear()


DISTRICT_LIST = [
    "Gasabo", "Kicukiro", "Nyarugenge", "Musanze", "Huye", "Rubavu",
    "Gatsibo", "Nyagatare", "Gicumbi", "Rwamagana", "Kayonza", "Kirehe",
    "Ngoma", "Bugesera", "Ruhango", "Nyanza", "Nyaruguru", "Gisagara",
    "Kamonyi", "Muhanga", "Ngororero", "Nyabihu", "Rusizi", "Nyamasheke"
]
SECTOR_LIST = [
    "Kacyiru", "Remera", "Kimihurura", "Gisozi", "Kigali", "Nyamirambo",
    "Kimisagara", "Kibagabaga", "Nyarutarama", "Gatenga", "Niboye"
]


def parse_location(text: str) -> tuple[str | None, str | None]:
    if not text:
        return None, None
    found_district = None
    found_sector = None
    text_lower = text.casefold()

    for d in DISTRICT_LIST:
        if d.casefold() in text_lower:
            found_district = d
            break

    for s in SECTOR_LIST:
        if s.casefold() in text_lower:
            found_sector = s
            break

    return found_district, found_sector


@dataclass(frozen=True)
class OutbreakWarning:
    """One concise warning for the farmer's sector or district."""

    pest_id: str
    scope: str
    message_rw: str
    alert_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "pest_id": self.pest_id,
            "scope": self.scope,
            "message_rw": self.message_rw,
            "alert_id": self.alert_id,
        }


def _pest_names(pest_id: str) -> tuple[str, str]:
    """Return (pest name, first crop) in Kinyarwanda, with safe fallbacks."""
    try:
        pest = diagnosis.get_pest(pest_id)
    except KeyError:
        return pest_id, "ibihingwa byawe"

    name = str(pest.get("name_rw") or pest_id).split("(", 1)[0].strip()
    crops = (pest.get("crops") or {}).get("rw") or []
    crop = str(crops[0]).strip() if crops else "ibihingwa byawe"
    return name or pest_id, crop


def _find_active_alert(
    *,
    district: str | None,
    sector: str | None,
    pest_id: str | None = None,
) -> tuple[dict, str] | None:
    """Return the most specific active alert (sector before district)."""
    sector_key = (sector or "").strip().casefold()
    district_key = (district or "").strip().casefold()
    if not sector_key and not district_key:
        return None

    alerts = storage.list_alerts(active_only=True)
    for scope, key in (("sector", sector_key), ("district", district_key)):
        if not key:
            continue
        for alert in alerts:
            if pest_id and alert.get("pest_id") != pest_id:
                continue
            if (alert.get(scope) or "").strip().casefold() == key:
                return alert, scope
    return None


def _warning(alert: dict, scope: str) -> OutbreakWarning:
    pest_id = str(alert.get("pest_id") or "")
    pest_name, crop = _pest_names(pest_id)
    place = "mu sektori yawe" if scope == "sector" else "mu karere kawe"
    message = rw.WEB_CALL_OUTBREAK_WARNING.format(
        pest=pest_name, place=place, crop=crop
    )
    return OutbreakWarning(
        pest_id=pest_id,
        scope=scope,
        message_rw=message,
        alert_id=alert.get("id"),
    )


def _warning_for(
    *,
    district: str | None,
    sector: str | None,
    pest_id: str | None = None,
) -> OutbreakWarning | None:
    found = _find_active_alert(
        district=district, sector=sector, pest_id=pest_id
    )
    return None if found is None else _warning(*found)


def _spoken(
    text: str, warning: OutbreakWarning | None = None
) -> str:
    """Speak the reply and warning separately so the warning is never cut off."""
    parts = [rw.spoken_reply(text)]
    if warning is not None:
        parts.append(rw.spoken_reply(warning.message_rw))
    return " ".join(part for part in parts if part).strip()


def _audio(spoken: str) -> dict:
    """Speak already-cleaned text and expose a short-lived playback URL."""
    try:
        audio = tts.synthesize(spoken)
    except Exception as exc:
        logger.warning("Web call TTS failed: %s", type(exc).__name__)
        return {"audio_available": False, "audio_url": None}

    if not audio.data:
        return {"audio_available": False, "audio_url": None}

    key = tts.cache_audio(spoken, audio)
    return {"audio_available": True, "audio_url": f"/tts/audio/{key}"}


def _response(
    *,
    session_id: str,
    action: str,
    reply_rw: str,
    spoken_text: str,
    transcription: str = "",
    diagnosis_result: diagnosis.DiagnosisResult | None = None,
    outbreak_warning: OutbreakWarning | None = None,
    outbreak_alert: dict | None = None,
) -> dict:
    return {
        "session_id": session_id,
        "action": action,
        "transcription": transcription,
        "diagnosis": (
            diagnosis_result.to_dict() if diagnosis_result is not None else None
        ),
        "reply_rw": reply_rw,
        "spoken_text": spoken_text,
        "outbreak_warning": (
            outbreak_warning.to_dict() if outbreak_warning is not None else None
        ),
        "outbreak_alert": outbreak_alert,
        "asr_backend": config.ASR_BACKEND,
        "tts_backend": config.TTS_BACKEND,
        **_audio(spoken_text),
    }


def start_call(
    *, session_id: str, district: str | None, sector: str | None
) -> dict:
    """Greet the farmer, adding location question or outbreak warning."""
    session = _get_session(session_id)
    if district:
        session.district = district
    if sector:
        session.sector = sector

    if not session.district and not session.sector:
        phone_hash = storage.hash_identifier(session_id)
        d, s = storage.get_caller_location(phone_hash)
        if d:
            session.district = d
        if s:
            session.sector = s

    warning = _warning_for(district=session.district, sector=session.sector)
    greeting = rw.WEB_CALL_GREETING

    if not session.district and not session.sector and not session.location_asked:
        session.location_asked = True
        loc_q = "Muraho, muri mu wuhe karere n'uwuhe murenge?"
        reply = f"{greeting} {loc_q}"
        if warning is not None:
            reply = f"{reply} {warning.message_rw}"
        return _response(
            session_id=session_id,
            action="start",
            reply_rw=reply,
            spoken_text=_spoken(loc_q, warning),
            outbreak_warning=warning,
        )

    reply = greeting
    if warning is not None:
        reply = f"{greeting} {warning.message_rw}"

    return _response(
        session_id=session_id,
        action="start",
        reply_rw=reply,
        spoken_text=_spoken(greeting, warning),
        outbreak_warning=warning,
    )


def process_turn(
    *,
    session_id: str,
    district: str | None,
    sector: str | None,
    audio: bytes,
    filename: str | None,
    content_type: str | None,
) -> dict:
    """Transcribe one recording, diagnose it, and speak the reply."""
    session = _get_session(session_id)
    if district:
        session.district = district
    if sector:
        session.sector = sector

    try:
        text = asr.transcribe(audio, filename=filename, content_type=content_type)
    except Exception as exc:
        logger.warning("Web call ASR failed: %s", type(exc).__name__)
        text = ""

    if not text:
        return _response(
            session_id=session_id,
            action="turn",
            reply_rw=rw.VOICE_REPEAT,
            spoken_text=rw.spoken_reply(rw.VOICE_REPEAT),
        )

    # Check location parsing if location was asked and missing
    if session.location_asked and (not session.district or not session.sector):
        dist, sect = parse_location(text)
        if dist:
            session.district = dist
        if sect:
            session.sector = sect
        if dist or sect:
            storage.save_caller_location(
                storage.hash_identifier(session_id), session.district, session.sector
            )
        if not session.district and not session.sector:
            crops = diagnosis.rab.detect_crops(text)
            if not crops and len(text.split()) < 3:
                advice = rw.advice_text("shared.unverified_chemical")
                return _response(
                    session_id=session_id,
                    action="turn",
                    reply_rw=advice,
                    spoken_text=rw.spoken_reply(advice),
                    transcription=text,
                )

    result, alert = webhooks.process_report(
        text=text,
        sector=session.sector,
        district=session.district,
        reporter_hash=storage.hash_identifier(session_id),
        session_id=session_id,
    )
    advice = diagnosis.build_reply(result)
    warning = None
    if result.pest_id:
        warning = _warning_for(
            district=session.district, sector=session.sector, pest_id=result.pest_id
        )
    reply = advice
    if warning is not None:
        reply = f"{advice} {warning.message_rw}"

    return _response(
        session_id=session_id,
        action="turn",
        reply_rw=reply,
        spoken_text=_spoken(advice, warning),
        transcription=text,
        diagnosis_result=result,
        outbreak_warning=warning,
        outbreak_alert=alert,
    )

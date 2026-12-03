"""Tests for the dashboard web phone (`/web-call/*`) using mock backends."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config
from app.db import storage
from app.main import app
from app.services import alerts as alert_service
from app.services import asr, tts, webhooks

client = TestClient(app)

FALL_ARMYWORM_TEXT = "amababi y'ibigori arashye kandi afite uduhumbi"
BEAN_FLY_TEXT = "isazi y'ibishyimbo, amababi y'umuhondo"
SESSION = "web-session-secret"


@pytest.fixture
def web_call_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_FILE", tmp_path / "web-call-test.db")
    monkeypatch.setattr(config, "ASR_BACKEND", "mock")
    monkeypatch.setattr(config, "TTS_BACKEND", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "OUTBREAK_THRESHOLD", 3)
    monkeypatch.setattr(config, "OUTBREAK_WINDOW_DAYS", 7)
    storage.init_db()
    webhooks.clear_all_sessions()
    tts.clear_cache()
    yield
    webhooks.clear_all_sessions()
    tts.clear_cache()


def start_call(
    *,
    session: str = SESSION,
    district: str = "Gasabo",
    sector: str = "Kacyiru",
):
    return client.post(
        "/web-call/turn",
        data={
            "session_id": session,
            "district": district,
            "sector": sector,
            "action": "start",
        },
    )


def call_turn(
    *,
    session: str = SESSION,
    district: str = "Gasabo",
    sector: str = "Kacyiru",
    audio: bytes = b"fake-web-audio",
):
    return client.post(
        "/web-call/turn",
        data={
            "session_id": session,
            "district": district,
            "sector": sector,
            "action": "turn",
        },
        files={"audio": ("recording.wav", audio, "audio/wav")},
    )


def seed_outbreak(
    *,
    pest_id: str = "fall_armyworm",
    sector: str = "Kacyiru",
    district: str = "Gasabo",
    count: int = 3,
) -> None:
    for _ in range(count):
        storage.save_diagnosis(
            reporter_hash=storage.hash_identifier("other-farmer"),
            pest_id=pest_id,
            sector=sector,
            district=district,
        )
    alert_service.check_outbreak(pest_id, sector, district)


def test_locations_endpoint_uses_project_lists(web_call_db):
    response = client.get("/web-call/locations")

    assert response.status_code == 200
    body = response.json()
    assert body["districts"] == ["Gasabo", "Kicukiro", "Nyarugenge"]
    assert body["sectors"] == ["Kacyiru", "Remera", "Kimihurura"]


def test_start_call_greets_without_warning(web_call_db):
    response = start_call()

    assert response.status_code == 200
    body = response.json()
    assert body["action"] == "start"
    assert body["transcription"] == ""
    assert body["diagnosis"] is None
    assert body["outbreak_warning"] is None
    assert "Muraho" in body["reply_rw"]
    assert "Iburira" not in body["spoken_text"]
    assert body["audio_available"] is False
    assert body["audio_url"] is None
    assert body["asr_backend"] == "mock"
    assert body["tts_backend"] == "mock"


def test_start_call_adds_sector_outbreak_warning(web_call_db):
    seed_outbreak()

    body = start_call(sector="Kacyiru", district="Gasabo").json()

    warning = body["outbreak_warning"]
    assert warning is not None
    assert warning["pest_id"] == "fall_armyworm"
    assert warning["scope"] == "sector"
    assert "Iburira" in body["reply_rw"]
    assert "mu sektori yawe" in body["reply_rw"]
    assert "ibigori" in body["reply_rw"]
    assert "Iburira" in body["spoken_text"]
    assert "Genzura" in body["spoken_text"]


def test_start_call_uses_district_when_sector_has_no_alert(web_call_db):
    seed_outbreak(sector="Kacyiru", district="Gasabo")

    body = start_call(sector="Remera", district="Gasabo").json()

    warning = body["outbreak_warning"]
    assert warning is not None
    assert warning["scope"] == "district"
    assert "mu karere kawe" in body["reply_rw"]


def test_start_call_ignores_outbreak_in_other_district(web_call_db):
    seed_outbreak(sector="Kacyiru", district="Gasabo")

    body = start_call(sector="Remera", district="Kicukiro").json()

    assert body["outbreak_warning"] is None
    assert "Iburira" not in body["reply_rw"]


def test_start_call_prefers_sector_alert_over_district_alert(web_call_db):
    seed_outbreak(
        pest_id="fall_armyworm", sector="Kacyiru", district="Gasabo", count=3
    )
    seed_outbreak(
        pest_id="bean_fly", sector="Remera", district="Gasabo", count=3
    )

    body = start_call(sector="Remera", district="Gasabo").json()

    warning = body["outbreak_warning"]
    assert warning is not None
    assert warning["scope"] == "sector"
    assert warning["pest_id"] == "bean_fly"


def test_turn_transcribes_diagnoses_and_saves_hashed_report(
    web_call_db, monkeypatch
):
    calls: dict = {}

    def fake_transcribe(audio, **kwargs):
        calls["audio"] = audio
        calls["kwargs"] = kwargs
        return FALL_ARMYWORM_TEXT

    monkeypatch.setattr(asr, "transcribe", fake_transcribe)

    response = call_turn()

    assert response.status_code == 200
    body = response.json()
    assert calls["audio"] == b"fake-web-audio"
    assert calls["kwargs"]["filename"] == "recording.wav"
    assert calls["kwargs"]["content_type"] == "audio/wav"
    assert body["action"] == "turn"
    assert body["transcription"] == FALL_ARMYWORM_TEXT
    assert body["diagnosis"]["pest_id"] == "fall_armyworm"
    assert "Twahisemo: Nkongwa idasanzwe, ku ibigori" in body["reply_rw"]
    assert body["outbreak_warning"] is None

    reports = storage.list_recent_diagnoses()
    assert len(reports) == 1
    assert reports[0]["pest_id"] == "fall_armyworm"
    assert reports[0]["reporter_hash"] == storage.hash_identifier(SESSION)
    assert SESSION not in repr(reports)


def test_turn_adds_warning_after_diagnosis_for_same_pest(
    web_call_db, monkeypatch
):
    seed_outbreak()
    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: FALL_ARMYWORM_TEXT)

    body = call_turn().json()

    warning = body["outbreak_warning"]
    assert warning is not None
    assert warning["pest_id"] == "fall_armyworm"
    assert warning["scope"] == "sector"
    assert "Iburira" in body["reply_rw"]
    assert "Iburira" in body["spoken_text"]
    assert body["outbreak_alert"] is not None
    assert body["outbreak_alert"]["created"] is False
    assert len(storage.list_recent_diagnoses()) == 4


def test_turn_warns_for_district_alert_for_same_pest(web_call_db, monkeypatch):
    seed_outbreak(sector="Kacyiru", district="Gasabo")
    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: FALL_ARMYWORM_TEXT)

    body = call_turn(sector="Remera", district="Gasabo").json()

    warning = body["outbreak_warning"]
    assert warning is not None
    assert warning["scope"] == "district"
    assert warning["pest_id"] == "fall_armyworm"
    assert "mu karere kawe" in body["reply_rw"]


def test_turn_skips_warning_for_different_pest(web_call_db, monkeypatch):
    seed_outbreak(pest_id="fall_armyworm")
    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: BEAN_FLY_TEXT)

    body = call_turn().json()

    assert body["diagnosis"]["pest_id"] == "bean_fly"
    assert body["outbreak_warning"] is None
    assert "Iburira" not in body["reply_rw"]


def test_turn_does_not_warn_for_unknown_diagnosis(web_call_db, monkeypatch):
    seed_outbreak(pest_id="fall_armyworm")
    monkeypatch.setattr(
        asr, "transcribe", lambda *args, **kwargs: "ibihingwa byanjye birakomeye"
    )

    body = call_turn().json()

    assert body["diagnosis"]["pest_id"] is None
    assert body["outbreak_warning"] is None
    assert "Iburira" not in body["reply_rw"]
    assert "Iburira" not in body["spoken_text"]


def test_turn_warns_when_this_report_creates_the_outbreak(
    web_call_db, monkeypatch
):
    seed_outbreak(count=2)
    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: FALL_ARMYWORM_TEXT)

    body = call_turn().json()

    assert body["outbreak_alert"]["created"] is True
    assert body["outbreak_warning"] is not None
    assert body["outbreak_warning"]["pest_id"] == "fall_armyworm"
    assert "Iburira" in body["reply_rw"]
    assert "Iburira" in body["spoken_text"]


def test_turn_with_no_speech_asks_to_repeat_and_saves_nothing(
    web_call_db, monkeypatch
):
    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: "")

    body = call_turn().json()

    assert body["transcription"] == ""
    assert body["diagnosis"] is None
    assert body["outbreak_warning"] is None
    assert "Ntabwo numvise amajwi neza" in body["reply_rw"]
    assert storage.list_recent_diagnoses() == []


def test_turn_handles_asr_failure(web_call_db, monkeypatch):
    def broken_transcribe(*args, **kwargs):
        raise RuntimeError("asr exploded")

    monkeypatch.setattr(asr, "transcribe", broken_transcribe)

    response = call_turn()

    assert response.status_code == 200
    body = response.json()
    assert body["transcription"] == ""
    assert body["diagnosis"] is None
    assert "Ntabwo numvise amajwi neza" in body["reply_rw"]
    assert storage.list_recent_diagnoses() == []


def test_turn_requires_audio(web_call_db):
    response = client.post(
        "/web-call/turn",
        data={
            "session_id": SESSION,
            "district": "Gasabo",
            "sector": "Kacyiru",
            "action": "turn",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Audio is required for a call turn"


def test_web_call_keeps_reply_when_tts_fails(web_call_db, monkeypatch):
    def broken_tts(*args, **kwargs):
        raise RuntimeError("tts exploded")

    monkeypatch.setattr(tts, "synthesize", broken_tts)

    response = start_call()

    assert response.status_code == 200
    body = response.json()
    assert "Muraho" in body["reply_rw"]
    assert body["audio_available"] is False
    assert body["audio_url"] is None


def test_web_call_returns_cached_tts_audio(web_call_db, monkeypatch):
    monkeypatch.setattr(
        tts,
        "synthesize",
        lambda text, **kwargs: tts.SynthesizedAudio(
            b"RIFF-web-call", "audio/wav"
        ),
    )

    body = start_call().json()

    assert body["audio_available"] is True
    assert body["audio_url"].startswith("/tts/audio/")
    audio_response = client.get(body["audio_url"])
    assert audio_response.status_code == 200
    assert audio_response.content == b"RIFF-web-call"
    assert audio_response.headers["content-type"].startswith("audio/wav")


def test_start_call_asks_location_when_unknown(web_call_db):
    response = client.post(
        "/web-call/turn",
        data={
            "session_id": "unknown-loc-session",
            "district": "",
            "sector": "",
            "action": "start",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "Muraho, muri mu wuhe karere n'uwuhe murenge?" in body["reply_rw"]


def test_turn_parses_location_and_saves_profile(web_call_db, monkeypatch):
    session_id = "loc-parse-session"
    start_resp = client.post(
        "/web-call/turn",
        data={
            "session_id": session_id,
            "district": "",
            "sector": "",
            "action": "start",
        },
    ).json()
    assert "Muraho, muri mu wuhe karere n'uwuhe murenge?" in start_resp["reply_rw"]

    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: "Gasabo Kacyiru")
    call_turn(session=session_id, district="", sector="")

    monkeypatch.setattr(asr, "transcribe", lambda *args, **kwargs: FALL_ARMYWORM_TEXT)
    turn2_resp = call_turn(session=session_id, district="", sector="").json()
    assert "Muraho, muri mu wuhe karere n'uwuhe murenge?" not in turn2_resp["reply_rw"]
    assert "Twahisemo:" in turn2_resp["reply_rw"]

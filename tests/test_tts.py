"""Tests for text-to-speech backends, /tts and the cached Play audio endpoint."""

import io
import logging
import struct
import wave
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from app import config
from app.i18n import rw
from app.main import app
from app.ml.diagnosis import build_reply, result_for_pest
from app.services import tts

client = TestClient(app)
FAKE_TOKEN = "test-token-not-a-real-secret"

# Obviously fake audio bytes; no real encoding is needed for these tests.
FAKE_AUDIO = b"RIFF-fake-wav-bytes"

TEST_RATE = 8000


def _tone_wav(sample_rate=TEST_RATE, duration=0.1, amplitude=3000):
    """Return a real mono 16-bit WAV of a constant tone."""
    frame_count = int(round(sample_rate * duration))
    frames = struct.pack("<" + "h" * frame_count, *([amplitude] * frame_count))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(frames)
    return buffer.getvalue()


def _read_pcm(data):
    with wave.open(io.BytesIO(data), "rb") as reader:
        rate = reader.getframerate()
        frames = reader.readframes(reader.getnframes())
    values = struct.unpack("<" + "h" * (len(frames) // 2), frames)
    return rate, values


def _silence_runs(values):
    runs = []
    count = 0
    for value in values:
        if value == 0:
            count += 1
        elif count:
            runs.append(count)
            count = 0
    if count:
        runs.append(count)
    return runs


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(
        self,
        content: bytes = b"",
        headers: dict | None = None,
        payload: dict | None = None,
        status_code: int = 200,
    ):
        self.content = content
        self.headers = headers or {}
        self._payload = payload or {}
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"HTTP {self.status_code}", response=self
            )

    def json(self) -> dict:
        return self._payload


def test_spoken_reply_removes_brackets_and_english_pest_names():
    text = (
        "Twahisemo: Inyo y'ibigori (Fall Armyworm). "
        "Icyo wakora: Kura udukoko ku mababi. "
        "Kugira ngo bitazongere: Sura umurima."
    )

    spoken = rw.spoken_reply(text)

    assert "Fall Armyworm" not in spoken
    assert "(" not in spoken and ")" not in spoken
    assert "inyo y'ibigori" in spoken
    assert "Icyo wakora" not in spoken
    assert "Kugira ngo bitazongere" not in spoken
    assert spoken.endswith(".")


def test_spoken_reply_maps_english_pest_names():
    assert rw.spoken_reply("Fall Armyworm") == "inyo y'ibigori."


def test_spoken_reply_reads_numbers_and_removes_symbols():
    spoken = rw.spoken_reply("Hinga 2 ibigori kuri 50% #4 & 3.")

    assert "kabiri" in spoken
    assert "mirongo itanu ku ijana" in spoken
    assert "kane" in spoken
    assert "eshatu" in spoken
    for symbol in ("%", "#", "&", "(", ")"):
        assert symbol not in spoken


def test_spoken_reply_splits_long_clauses_into_short_sentences():
    text = (
        "Twahisemo: Inyo y'ibigori (Fall Armyworm). "
        "Icyo wakora: Kura udukoko ku mababi, ubite mu mazi y'isabune, "
        "hanyuma ubaze umujyanama w'ubuhinzi."
    )

    spoken = rw.spoken_reply(text)
    sentences = [sentence for sentence in spoken.split(". ") if sentence]

    assert len(sentences) <= 4
    assert all(len(sentence.split()) <= 12 for sentence in sentences)


def test_spoken_reply_limits_to_four_short_sentences():
    text = (
        "Twahisemo: Inyo y'ibigori (Fall Armyworm). "
        "Icyo wakora: Kura udukoko ku mababi n'amaboko, ubite mu mazi y'isabune. "
        "Baza umujyanama w'ubuhinzi ku muti wemewe wo kurwanya inyo. "
        "Kugira ngo bitazongere: Hinga ibigori n'ibishyimbo kugabanya inyo. "
        "Hari ubutumwa bwihutirwa muri sektori yawe."
    )

    spoken = rw.spoken_reply(text)
    sentences = [sentence for sentence in spoken.split(". ") if sentence]

    assert len(sentences) <= 4
    assert all(len(sentence.split()) <= 12 for sentence in sentences)


def test_spoken_advice_keeps_full_recipe_without_truncation():
    text = (
        "Shyira 20 g ya sabune isanzwe cyangwa detergent, idafite bleach "
        "cyangwa sabune y'umuti, mu litiro 20 z'amazi, hafi ikiyiko kimwe "
        "muri knapsack yuzuye, usize mu mababi saa kumi za mugitondo."
    )

    short = rw.spoken_reply(text)
    full = rw.spoken_advice(text)

    assert "makumyabiri" in full
    assert len(full.split()) > len(short.split())
    assert full.endswith(".")


def test_spoken_advice_maps_english_names_and_removes_brackets():
    spoken = rw.spoken_advice("Twahisemo: Inyo y'ibigori (Fall Armyworm).")

    assert "Fall Armyworm" not in spoken
    assert "(" not in spoken and ")" not in spoken
    assert "inyo y'ibigori" in spoken


def test_written_reply_preserves_source_card_text():
    written = build_reply(result_for_pest("fall_armyworm"))

    assert "Twahisemo: Nkongwa idasanzwe, ku ibigori" in written
    assert "[needs Kinyarwanda]" not in written
    assert "Reba" in written


@pytest.fixture
def tts_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TTS_BACKEND", "mock")
    monkeypatch.setattr(config, "TTS_FALLBACK", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", "")
    monkeypatch.setattr(config, "SUNBIRD_TTS_URL", "https://example.test/tts")
    monkeypatch.setattr(config, "SUNBIRD_TTS_VOICE", "")
    monkeypatch.setattr(config, "TTS_LANGUAGE", "kin")
    monkeypatch.setattr(config, "TTS_VOICE", "Keza")
    monkeypatch.setattr(config, "TTS_TEMPERATURE", 0.5)
    monkeypatch.setattr(config, "SUNBIRD_TIMEOUT_SECONDS", 7)
    monkeypatch.setattr(config, "KINYAFLEX_SPEAKER", 0)
    monkeypatch.setattr(config, "KINYAFLEX_DEVICE", "auto")
    tts.clear_cache()
    yield
    tts.clear_cache()


def test_mock_backend_returns_no_audio():
    result = tts.MockTTS().synthesize("Muraho")

    assert result.data == b""
    assert result.content_type == "audio/wav"


def test_sunbird_stream_request_and_audio(tts_setup, monkeypatch, caplog):
    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return FakeResponse(FAKE_AUDIO, {"Content-Type": "audio/wav"})

    monkeypatch.setattr(tts.requests, "post", fake_post)

    backend = tts.SunbirdTTS(
        token=FAKE_TOKEN,
        url="https://example.test/tasks/audio/speech",
        timeout=7,
        voice="TestVoice",
    )

    with caplog.at_level(logging.WARNING):
        audio = backend.synthesize("Muraho", language="kin")

    assert audio.data == FAKE_AUDIO
    assert audio.content_type == "audio/wav"
    assert captured["url"] == "https://example.test/tasks/audio/speech"
    assert captured["headers"] == {"Authorization": f"Bearer {FAKE_TOKEN}"}
    assert captured["json"] == {
        "text": "Muraho",
        "language": "kin",
        "voice": "TestVoice",
        "response_mode": "stream",
        "temperature": 0.5,
        "seed": tts.TTS_SEED,
    }
    assert captured["timeout"] == 7
    assert FAKE_TOKEN not in caplog.text


def test_sunbird_request_sends_kinyarwanda_language_and_keza_voice(
    tts_setup, monkeypatch
):
    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse(FAKE_AUDIO, {"Content-Type": "audio/wav"})

    monkeypatch.setattr(tts.requests, "post", fake_post)
    monkeypatch.setattr(config, "TTS_BACKEND", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", FAKE_TOKEN)

    tts.synthesize("Muraho")

    body = captured["json"]
    assert body["language"] == "kin"
    assert body["voice"] == "Keza"
    assert "Muraho" in body["text"]
    assert body["temperature"] == 0.5
    assert body["seed"] == tts.TTS_SEED
    for rejected in ("model", "platform", "max_new_audio_tokens"):
        assert rejected not in body


def test_sunbird_uses_temperature_and_language_overrides(tts_setup, monkeypatch):
    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse(FAKE_AUDIO, {"Content-Type": "audio/wav"})

    monkeypatch.setattr(tts.requests, "post", fake_post)

    backend = tts.SunbirdTTS(
        token=FAKE_TOKEN,
        language="kin",
        voice="Keza",
        temperature=0.2,
    )
    backend.synthesize("Muraho")

    assert captured["json"]["language"] == "kin"
    assert captured["json"]["voice"] == "Keza"
    assert captured["json"]["temperature"] == 0.2


def test_sunbird_rejects_non_audio_stream_response(tts_setup, monkeypatch):
    monkeypatch.setattr(
        tts.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            b"<html>error</html>", {"Content-Type": "text/html"}
        ),
    )

    with pytest.raises(tts.TTSError, match="non-audio"):
        tts.SunbirdTTS(token=FAKE_TOKEN).synthesize("Muraho")


def test_sunbird_downloads_signed_audio_url(tts_setup, monkeypatch):
    signed = "storage.example.test/tts/abc.wav?sig=secret"
    captured: dict = {}

    monkeypatch.setattr(
        tts.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(
            content=b'{"audio_url": "' + signed.encode() + b'"}',
            headers={"Content-Type": "application/json"},
            payload={"audio_url": signed},
        ),
    )

    def fake_get(url, timeout=None):
        captured["url"] = url
        captured["timeout"] = timeout
        return FakeResponse(FAKE_AUDIO, {"Content-Type": "audio/mpeg"})

    monkeypatch.setattr(tts.requests, "get", fake_get)

    audio = tts.SunbirdTTS(token=FAKE_TOKEN).synthesize("Muraho")

    assert audio.data == FAKE_AUDIO
    assert audio.content_type == "audio/mpeg"
    assert captured["url"] == f"https://{signed}"
    assert captured["timeout"] == 7


def test_missing_token_raises_clear_error(tts_setup):
    with pytest.raises(tts.TTSError, match="SUNBIRD_API_TOKEN is not set"):
        tts.SunbirdTTS(token="").synthesize("Muraho")


def test_expired_token_raises_clear_error(tts_setup, monkeypatch):
    monkeypatch.setattr(
        tts.requests,
        "post",
        lambda *args, **kwargs: FakeResponse(status_code=401),
    )

    with pytest.raises(tts.TTSError, match="invalid or expired"):
        tts.SunbirdTTS(token=FAKE_TOKEN).synthesize("Muraho")


def test_dispatcher_falls_back_to_mock(tts_setup, monkeypatch, caplog):
    def broken_sunbird(self, *args, **kwargs):
        raise tts.TTSError("Sunbird token is invalid or expired")

    monkeypatch.setattr(config, "TTS_BACKEND", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", FAKE_TOKEN)
    monkeypatch.setattr(tts.SunbirdTTS, "synthesize", broken_sunbird)

    with caplog.at_level(logging.WARNING):
        audio = tts.synthesize("Muraho")

    assert audio.data == b""
    assert "Falling back to mock" in caplog.text
    assert FAKE_TOKEN not in caplog.text


def test_main_backend_failure_uses_fallback(tts_setup, monkeypatch, caplog):
    calls: list[str] = []

    def broken_mms(self, text, **kwargs):
        calls.append("mms")
        raise tts.TTSError("MMS model is unavailable")

    def working_sunbird(self, text, **kwargs):
        calls.append("sunbird")
        return tts.SynthesizedAudio(FAKE_AUDIO, "audio/wav")

    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "sunbird")
    monkeypatch.setattr(tts.MmsTTS, "synthesize", broken_mms)
    monkeypatch.setattr(tts.SunbirdTTS, "synthesize", working_sunbird)

    with caplog.at_level(logging.WARNING):
        audio = tts.synthesize("Muraho")

    assert audio.data == FAKE_AUDIO
    assert calls == ["mms", "sunbird"]
    assert "MMS TTS failed" in caplog.text
    assert "Falling back to Sunbird" in caplog.text


def test_both_backends_fail_uses_mock(tts_setup, monkeypatch, caplog):
    calls: list[str] = []

    def broken_mms(self, text, **kwargs):
        calls.append("mms")
        raise tts.TTSError("MMS model is unavailable")

    def broken_sunbird(self, text, **kwargs):
        calls.append("sunbird")
        raise tts.TTSError("Sunbird token is invalid or expired")

    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", FAKE_TOKEN)
    monkeypatch.setattr(tts.MmsTTS, "synthesize", broken_mms)
    monkeypatch.setattr(tts.SunbirdTTS, "synthesize", broken_sunbird)

    with caplog.at_level(logging.WARNING):
        audio = tts.synthesize("Muraho")

    assert audio.data == b""
    assert calls == ["mms", "sunbird"]
    assert "MMS TTS failed" in caplog.text
    assert "Falling back to Sunbird" in caplog.text
    assert "Sunbird TTS failed" in caplog.text
    assert "Falling back to mock" in caplog.text
    assert FAKE_TOKEN not in caplog.text


def test_dispatcher_sends_spoken_text_to_backend(tts_setup, monkeypatch):
    captured: list[str] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", FAKE_TOKEN)

    def fake_synthesize(self, text, **kwargs):
        captured.append(text)
        return tts.SynthesizedAudio(FAKE_AUDIO, "audio/wav")

    monkeypatch.setattr(tts.SunbirdTTS, "synthesize", fake_synthesize)
    written = build_reply(result_for_pest("fall_armyworm"))

    audio = tts.synthesize(written)

    assert captured
    assert all("Fall Armyworm" not in text for text in captured)
    assert any("nkongwa idasanzwe" in text.casefold() for text in captured)
    assert audio.data == FAKE_AUDIO * len(captured)


def test_sunbird_uses_tts_voice_setting(tts_setup, monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(config, "TTS_VOICE", "Keza")

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse(FAKE_AUDIO, {"Content-Type": "audio/wav"})

    monkeypatch.setattr(tts.requests, "post", fake_post)

    tts.SunbirdTTS(token=FAKE_TOKEN).synthesize("Muraho")

    assert captured["json"]["voice"] == "Keza"


def test_mms_dispatch_generates_wav_and_reuses_disk_cache(
    tts_setup, monkeypatch, tmp_path
):
    calls: list[str] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append(text)
        return tts.SynthesizedAudio(b"RIFF-fake-mms-wav", "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    first = tts.synthesize("Muraho")
    second = tts.synthesize("Muraho")

    assert first.data == second.data == b"RIFF-fake-mms-wav"
    assert calls == ["Muraho."]

    with tts._OUTPUT_CACHE_LOCK:
        tts._OUTPUT_CACHE.clear()
    third = tts.synthesize("Muraho")

    assert third.data == b"RIFF-fake-mms-wav"
    assert calls == ["Muraho."]


def test_mms_cache_key_includes_voice(tts_setup, monkeypatch, tmp_path):
    calls: list[str] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append(text)
        return tts.SynthesizedAudio(b"RIFF-fake-mms-wav", "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    tts.synthesize("Muraho", voice="Keza")
    tts.synthesize("Muraho", voice="Ikaze")

    assert calls == ["Muraho.", "Muraho."]


def test_mms_failure_falls_back_to_mock(tts_setup, monkeypatch, caplog):
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")

    def broken_synthesize(self, text, **kwargs):
        raise tts.TTSError("MMS model is unavailable")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", broken_synthesize)
    with caplog.at_level(logging.WARNING):
        audio = tts.synthesize("Muraho")

    assert audio.data == b""
    assert "MMS TTS failed" in caplog.text
    assert "Falling back to mock" in caplog.text


def test_tts_endpoint_with_mock_has_no_audio(tts_setup):
    response = client.post("/tts", json={"text": "Muraho"})

    assert response.status_code == 200
    assert response.content == b""
    assert response.headers["X-TTS-Backend"] == "mock"
    assert response.headers["X-Audio-Available"] == "0"


def test_tts_endpoint_returns_audio_and_cached_play_url(tts_setup, monkeypatch):
    monkeypatch.setattr(config, "TTS_BACKEND", "sunbird")
    monkeypatch.setattr(
        tts,
        "synthesize",
        lambda text, **kwargs: tts.SynthesizedAudio(FAKE_AUDIO, "audio/mpeg"),
    )

    response = client.post("/tts", json={"text": "Muraho"})

    assert response.status_code == 200
    assert response.content == FAKE_AUDIO
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.headers["X-Audio-Available"] == "1"
    key = response.headers["X-Audio-Key"]
    assert len(key) == 64

    cached = client.get(f"/tts/audio/{key}")
    assert cached.status_code == 200
    assert cached.content == FAKE_AUDIO
    assert cached.headers["content-type"].startswith("audio/mpeg")

    missing = client.get("/tts/audio/not-a-real-key")
    assert missing.status_code == 404


def test_tts_endpoint_rejects_empty_text(tts_setup):
    response = client.post("/tts", json={"text": ""})
    assert response.status_code == 422


def test_health_reports_tts_backend_without_token(tts_setup):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["tts_backend"] == "mock"
    assert isinstance(body["mms_available"], bool)
    assert isinstance(body["sunbird_configured"], bool)
    assert isinstance(body["kinyaflex_available"], bool)
    assert body["kinyaflex_speaker"] == 0
    assert body["kinyaflex_device"] == "auto"
    assert isinstance(body["kinyaflex_model_loaded"], bool)
    assert "token" not in " ".join(body.keys()).lower()


def test_normalize_speech_text_maps_curly_apostrophes_and_drops_symbols(caplog):
    text = "Amababi y\u2019ibigori \U0001F33D \u2764 100% #4"

    with caplog.at_level(logging.INFO):
        normalized = tts.normalize_speech_text(text)

    assert "y'ibigori" in normalized
    assert "\u2019" not in normalized
    assert "\U0001F33D" not in normalized
    assert "\u2764" not in normalized
    assert "%" not in normalized
    assert "#" not in normalized
    assert "Dropped" in caplog.text


def test_split_speech_orders_chunks_and_marks_pauses():
    chunks = tts.split_speech(
        "Muraho, mwaramutse. Amakuru?\nNi byiza; reka tuvuge: ndabona."
    )

    assert [chunk.text for chunk in chunks] == [
        "Muraho, mwaramutse. Amakuru?",
        "Ni byiza; reka tuvuge: ndabona.",
    ]
    assert [chunk.pause_after for chunk in chunks] == [
        tts.PAUSE_AFTER_SENTENCE,
        tts.PAUSE_AFTER_SENTENCE,
    ]


def test_split_speech_never_breaks_words_or_apostrophes():
    text = " ".join(["y'ibigori"] * 40) + "."

    chunks = tts.split_speech(text)

    assert len(chunks) > 1
    for chunk in chunks:
        for word in chunk.text.split():
            assert word in {"y'ibigori", "y'ibigori."}
    assert "".join(chunk.text for chunk in chunks).replace(" ", "") == (
        text.replace(" ", "")
    )


def test_split_speech_merges_short_segments_into_three_word_chunks():
    chunks = tts.split_speech(
        "Muraho, mwaramutse. Amakuru? Ni byiza; reka tuvuge: ndabona."
    )

    assert all(
        len(chunk.text.split()) >= tts.MIN_CHUNK_WORDS for chunk in chunks
    )


def test_split_speech_breaks_long_chunks_at_word_boundaries():
    long_text = " ".join(["amababi"] * 40) + "."

    chunks = tts.split_speech(long_text)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= tts.MAX_CHUNK_CHARS for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks).replace(" ", "") == (
        long_text.replace(" ", "")
    )


def test_synthesize_pads_and_pauses_between_chunks(
    tts_setup, monkeypatch, tmp_path
):
    calls: list[str] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append(text)
        return tts.SynthesizedAudio(_tone_wav(), "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    audio = tts.synthesize(
        "Muraho, mwaramutse. Amakuru? Ni byiza; reka tuvuge: ndabona."
    )

    assert calls == [
        "Muraho, mwaramutse. Amakuru?",
        "Ni byiza; reka tuvuge: ndabona.",
    ]

    rate, values = _read_pcm(audio.data)
    assert rate == TEST_RATE
    padding = int(round(TEST_RATE * tts.CHUNK_END_PADDING))
    pause = int(round(TEST_RATE * tts.PAUSE_AFTER_SENTENCE))
    assert _silence_runs(values) == [padding + pause, padding]
    assert len(values) == 2 * int(TEST_RATE * 0.1) + 2 * padding + pause


def test_synthesize_pads_the_end_of_a_single_chunk(
    tts_setup, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        return tts.SynthesizedAudio(_tone_wav(), "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    audio = tts.synthesize("Muraho")

    rate, values = _read_pcm(audio.data)
    padding = int(round(rate * tts.CHUNK_END_PADDING))
    assert len(values) == int(rate * 0.1) + padding
    assert values[-padding:] == (0,) * padding
    assert values[-padding - 1] != 0


def test_synthesize_uses_same_sample_rate_for_all_chunks(
    tts_setup, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        rate = 16000 if text.endswith("?") else TEST_RATE
        return tts.SynthesizedAudio(_tone_wav(rate), "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    audio = tts.synthesize(
        "Muraho. Ndi Umuhinzi AI. Vuga ikibazo cy'ibihingwa byawe. Amakuru?"
    )

    rate, values = _read_pcm(audio.data)
    assert rate == TEST_RATE
    padding = int(round(TEST_RATE * tts.CHUNK_END_PADDING))
    pause = int(round(TEST_RATE * tts.PAUSE_AFTER_SENTENCE))
    assert _silence_runs(values) == [padding + pause, padding]


def test_fallback_is_used_only_for_the_failed_chunk(
    tts_setup, monkeypatch, tmp_path
):
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "sunbird")
    monkeypatch.setattr(config, "SUNBIRD_API_TOKEN", FAKE_TOKEN)
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    first = "Muraho, mwaramutse. Amakuru?"
    second = "Ni byiza; reka tuvuge: ndabona."

    def flaky_mms(self, text, **kwargs):
        calls.append(("mms", text))
        if text == first:
            raise tts.TTSError("first chunk failed")
        return tts.SynthesizedAudio(_tone_wav(), "audio/wav")

    def working_sunbird(self, text, **kwargs):
        calls.append(("sunbird", text))
        return tts.SynthesizedAudio(_tone_wav(), "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", flaky_mms)
    monkeypatch.setattr(tts.SunbirdTTS, "synthesize", working_sunbird)

    audio = tts.synthesize(
        "Muraho, mwaramutse. Amakuru? Ni byiza; reka tuvuge: ndabona."
    )

    assert calls == [
        ("mms", first),
        ("sunbird", first),
        ("mms", second),
    ]
    assert audio.data


def test_synthesize_reuses_per_chunk_disk_cache(
    tts_setup, monkeypatch, tmp_path
):
    calls: list[str] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "mms")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append(text)
        return tts.SynthesizedAudio(_tone_wav(), "audio/wav")

    monkeypatch.setattr(tts.MmsTTS, "synthesize", fake_synthesize)

    text = "Muraho, mwaramutse. Amakuru? Ni byiza; reka tuvuge: ndabona."
    expected = [
        "Muraho, mwaramutse. Amakuru?",
        "Ni byiza; reka tuvuge: ndabona.",
    ]
    first = tts.synthesize(text)
    assert calls == expected

    # Simulate a fresh process: drop memory, keep the per-chunk files on disk.
    with tts._OUTPUT_CACHE_LOCK:
        tts._OUTPUT_CACHE.clear()
    second = tts.synthesize(text)

    assert calls == expected
    assert second.data == first.data


@pytest.mark.parametrize("speaker", [-1, 3, "not-a-speaker"])
def test_kinyaflex_rejects_invalid_speaker(speaker):
    with pytest.raises(tts.TTSError, match="KINYAFLEX_SPEAKER"):
        tts.KinyaFlexTTS(speaker=speaker)


def test_kinyaflex_reuses_existing_checkpoint(tmp_path):
    checkpoint = tmp_path / "kinya_flex_tts_base_trained.pt"
    checkpoint.write_bytes(b"same checkpoint")

    backend = tts.KinyaFlexTTS(speaker=0, checkpoint=checkpoint)

    assert backend._ensure_checkpoint() == checkpoint


def test_kinyaflex_downloads_checkpoint_once(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    calls: list[dict] = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.write_bytes(b"downloaded checkpoint")
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(config, "KINYAFLEX_REPO_ID", "test/kinya-flex")
    monkeypatch.setattr(
        config, "KINYAFLEX_CHECKPOINT_FILENAME", "model.pt"
    )
    checkpoint = tmp_path / "model.pt"
    backend = tts.KinyaFlexTTS(speaker=0, checkpoint=checkpoint)

    assert backend._ensure_checkpoint() == checkpoint
    assert backend._ensure_checkpoint() == checkpoint
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "test/kinya-flex"
    assert calls[0]["filename"] == "model.pt"


def test_kinyaflex_dispatch_uses_configured_speaker(
    tts_setup, monkeypatch, tmp_path
):
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "kinyaflex")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "KINYAFLEX_SPEAKER", 1)
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append((text, self.speaker))
        return tts.SynthesizedAudio(_tone_wav(tts.KINYAFLEX_SAMPLE_RATE))

    monkeypatch.setattr(tts.KinyaFlexTTS, "synthesize", fake_synthesize)

    audio = tts.synthesize("Muraho")

    assert audio.data
    assert calls == [("Muraho.", 1)]
    with tts._OUTPUT_CACHE_LOCK:
        keys = list(tts._OUTPUT_CACHE)
    assert ("Muraho.", "kinyaflex", "1") in keys


def test_kinyaflex_cache_is_per_speaker(tts_setup, monkeypatch, tmp_path):
    calls: list[int] = []
    monkeypatch.setattr(config, "TTS_BACKEND", "kinyaflex")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        calls.append(self.speaker)
        return tts.SynthesizedAudio(_tone_wav(tts.KINYAFLEX_SAMPLE_RATE))

    monkeypatch.setattr(tts.KinyaFlexTTS, "synthesize", fake_synthesize)

    monkeypatch.setattr(config, "KINYAFLEX_SPEAKER", 0)
    tts.synthesize("Muraho")
    monkeypatch.setattr(config, "KINYAFLEX_SPEAKER", 2)
    tts.synthesize("Muraho")

    assert calls == [0, 2]


def test_kinyaflex_failure_falls_back_to_mock(
    tts_setup, monkeypatch, caplog
):
    monkeypatch.setattr(config, "TTS_BACKEND", "kinyaflex")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")

    def broken_synthesize(self, text, **kwargs):
        raise tts.TTSError("Kinya Flex checkpoint is missing")

    monkeypatch.setattr(tts.KinyaFlexTTS, "synthesize", broken_synthesize)

    with caplog.at_level(logging.WARNING):
        audio = tts.synthesize("Muraho")

    assert audio.data == b""
    assert "Kinya Flex TTS failed" in caplog.text
    assert "Falling back to mock" in caplog.text


def test_kinyaflex_synthesize_writes_24khz_wav(tts_setup, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("deepkin")
    calls: list[tuple[list[int], int, float]] = []

    class FakeModel:
        def __call__(self, ids, speaker, speed=1.0):
            calls.append((ids, speaker, speed))
            return torch.tensor([0.0, 0.25, -0.25], dtype=torch.float32)

    monkeypatch.setattr(tts.KinyaFlexTTS, "_model", FakeModel())
    monkeypatch.setattr(tts.KinyaFlexTTS, "_load", lambda self: None)

    audio = tts.KinyaFlexTTS(speaker=2).synthesize("Muraho")

    rate, values = _read_pcm(audio.data)
    assert rate == tts.KINYAFLEX_SAMPLE_RATE
    assert len(values) == 3
    assert calls and calls[0][1] == 2
    assert calls[0][2] == 1.0


def test_kinyaflex_single_chunk_is_resampled_to_24khz(
    tts_setup, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "TTS_BACKEND", "kinyaflex")
    monkeypatch.setattr(config, "TTS_FALLBACK", "mock")
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path / "tts-cache")
    monkeypatch.setattr(config, "TTS_CACHE_ENABLED", True)

    def fake_synthesize(self, text, **kwargs):
        return tts.SynthesizedAudio(_tone_wav(16000, duration=0.2))

    monkeypatch.setattr(tts.KinyaFlexTTS, "synthesize", fake_synthesize)

    audio = tts.synthesize("Muraho")

    rate, _ = _read_pcm(audio.data)
    assert rate == tts.KINYAFLEX_SAMPLE_RATE

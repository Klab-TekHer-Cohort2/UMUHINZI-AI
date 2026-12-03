"""Stage 2 tests: knowledge base, diagnosis model, keyword fallback, API."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.i18n import rw
from app.main import app
from app.ml import diagnosis
from app.ml.diagnosis import (
    build_reply,
    build_short_reply,
    chemical_guidance,
    diagnose,
    keyword_match,
    list_pests,
    load_categories,
    load_pests,
    result_for_pest,
)
from app.ml.text import normalize
from app.ml.train import build_pipeline

client = TestClient(app)

REQUIRED_PESTS = {
    "fall_armyworm",
    "maize_stalk_borer",
    "cassava_mosaic",
    "bean_fly",
    "banana_bacterial_wilt",
    "potato_late_blight",
}

ALLOWED_CATEGORIES = {
    "chewing_insect",
    "sucking_insect",
    "fungal_disease",
    "bacterial_disease",
    "viral_disease",
    "nutrient_or_soil",
    "water_or_weather",
    "unknown",
}

APP_DATA = Path(__file__).resolve().parent.parent / "app" / "data"
LEXICON_FILE = APP_DATA / "lexicon_rw.json"
CARDS_FILE = APP_DATA / "cards_rab.json"
DIALOGUE_FILE = APP_DATA / "dialogue_rw.json"

DRAFT_CACHE = (
    Path(__file__).resolve().parent.parent / "Data" / "draft_cache.json"
)


def test_knowledge_base_has_required_pests():
    pests = load_pests()
    assert REQUIRED_PESTS.issubset(pests.keys())
    for pest in pests.values():
        assert pest["name_rw"]
        assert pest["name_en"]
        assert pest["crops"]["rw"]
        assert pest["keywords"]["rw"]
        assert pest["treatment"]["rw"]
        assert pest["prevention"]["rw"]


def test_normalization_removes_apostrophes_and_punctuation():
    assert normalize("ÁMABABI Y'IBIGORI, ARASHYE!") == "amababi y ibigori arashye"


def test_knowledge_base_has_categories_and_general_advice():
    pests = load_pests()
    categories = load_categories()

    assert set(categories) == ALLOWED_CATEGORIES
    for pest in pests.values():
        assert pest["category"] in ALLOWED_CATEGORIES
    for info in categories.values():
        assert info["name_rw"]
        assert info["name_en"]
        assert info["advice"]["rw"]
        assert info["advice"]["en"]


def test_training_pipeline_uses_word_and_char_features():
    features = build_pipeline().named_steps["features"]
    transformers = dict(features.transformer_list)

    assert transformers["word"].ngram_range == (1, 2)
    assert transformers["char"].analyzer == "char_wb"
    assert transformers["char"].ngram_range == (2, 5)


def test_model_diagnoses_fall_armyworm_kinyarwanda():
    result = diagnose("amababi y'ibigori arashye kandi afite uduhumbi")
    assert result.pest_id == "fall_armyworm"
    assert result.confident is True
    assert result.confidence >= 0.45
    assert result.method in {"model", "keywords"}


def test_diagnosis_handles_lowercase_text_without_diacritics():
    plain = "amababi y'ibigori arashye kandi afite uduhumbi"
    variant = "ÁMABABI Y'IBIGORI ARASHYE KANDI AFITE UDUHUMBI"

    assert diagnose(plain).pest_id == "fall_armyworm"
    assert diagnose(variant).pest_id == "fall_armyworm"


def test_model_diagnoses_potato_late_blight_english():
    result = diagnose("potato leaves have dark spots and white mold")
    assert result.pest_id == "potato_late_blight"
    assert result.confidence >= 0.45


@pytest.mark.parametrize(
    ("text", "pest_id", "crop_rw"),
    [
        (
            "amababi y'ibigori arashye kandi afite uduhumbi",
            "fall_armyworm",
            "ibigori",
        ),
        (
            "igishorobwa gitobagura amababi nyuma kakinjira mu "
            "rutirw'ikigori, hakagaragara ifu cyaciye imyenge",
            "maize_stalk_borer",
            "ibigori",
        ),
        (
            "isazi ziri ku mizi y'ibishyimbo",
            "bean_fly",
            "ibishyimbo",
        ),
        (
            "ibitoke biraba kandi bifite umutobe wera",
            "banana_xanthomonas_wilt",
            "urutoki",
        ),
        (
            "potato leaves have dark spots and white mold",
            "potato_late_blight",
            "ibirayi",
        ),
        (
            "imyumbati ifite amababi y'umuhondo n'agoretse",
            "cassava_mosaic",
            "imyumbati",
        ),
    ],
)
def test_rab_source_phrases_return_specific_problem_and_card(
    text, pest_id, crop_rw
):
    result = diagnose(text)

    assert result.pest_id == pest_id
    assert result.crop_rw == crop_rw
    assert result.card_id == pest_id
    assert result.answer_name_rw
    assert result.answer_name_rw.endswith(f", ku {crop_rw}")
    assert result.top_candidates
    assert result.top_candidates[0]["pest_id"] == pest_id


def test_keyword_fallback_matches_banana_wilt():
    result = keyword_match("igitoke cyanjye gifite umutobe wera mu gishishwa")
    assert result is not None
    assert result.pest_id == "banana_bacterial_wilt"
    assert result.method == "keywords"
    assert "umutobe wera" in result.matched_keywords


def test_fuzzy_keyword_match_handles_one_letter_asr_error():
    result = keyword_match("igitoke gifite umutobe wena mu gishishwa")

    assert result is not None
    assert result.pest_id == "banana_bacterial_wilt"
    assert "umutobe wera" in result.matched_keywords


def test_real_sunbird_draft_with_asr_errors_still_finds_pest():
    drafts = json.loads(DRAFT_CACHE.read_text(encoding="utf-8"))
    text = drafts["WhatsApp Ptt 2026-11-30 at 8.44.41 AM (1).ogg"]

    result = diagnose(text)

    assert result.pest_id == "bean_fly"
    assert result.category == "chewing_insect"
    assert result.pest_confidence > 0.60


def test_known_pest_result_names_problem_and_crop():
    result = diagnose("amababi y'ibigori arashye kandi afite uduhumbi")

    assert result.category == "chewing_insect"
    assert result.category_confidence >= 0.35
    assert result.pest_id == "fall_armyworm"
    assert result.crop_rw == "ibigori"
    assert result.answer_name_rw == "Nkongwa idasanzwe, ku ibigori"
    assert result.card_id == "fall_armyworm"
    assert result.pest_confidence > 0.60
    reply = build_short_reply(result)
    assert "Twahisemo: Nkongwa idasanzwe, ku ibigori" in reply
    assert "Icyiciro" not in reply


def test_problem_answer_suppresses_category_name_for_source_phrases():
    phrase = (
        "igishorobwa gitobagura amababi nyuma kakinjira mu rutirw'ikigori, "
        "hakagaragara ifu cyaciye imyenge"
    )

    result = diagnose(phrase)
    reply = build_reply(result)

    assert result.pest_id == "maize_stalk_borer"
    assert "Nkongwa, ku ibigori" in reply
    assert "Iyonnyi zirya amababi" not in reply
    assert "Indwara y" not in reply


def test_missing_crop_asks_crop_question_instead_of_guessing():
    result = diagnose("imvura nyinshi yangije imyaka yanjye")

    assert result.pest_id is None
    assert result.follow_up_id == "crop_missing"
    assert result.needs_crop is True
    assert result.follow_up_question == "Ni iki gihingwa?"
    assert build_reply(result) == "Ni iki gihingwa?"
    assert result.confident is False


def test_soil_symptom_without_crop_asks_crop_question():
    result = diagnose("ubutaka bwo mu murima wanjye bwumye cyane")

    assert result.pest_id is None
    assert result.follow_up_id == "crop_missing"
    assert result.needs_crop is True


def test_unknown_text_asks_for_crop():
    result = diagnose("mfite ikibazo gishya")
    assert result.pest_id is None
    assert result.confident is False
    assert build_reply(result) == "Ni iki gihingwa?"


def test_reply_names_specific_problem_and_crop():
    result = diagnose("isazi ziri ku mizi y'ibishyimbo")
    reply = build_reply(result)
    assert result.pest_id == "bean_fly"
    assert result.name_rw in reply
    assert "Twahisemo: Isazi y'ibishyimbo, ku ibishyimbo" in reply
    # Keep replies short for live phone calls.
    assert len(reply) < 700


def test_close_fall_armyworm_and_stalk_borer_ask_one_question():
    result = diagnose("ibigori bifite inyo mu giti n'amababi arashye")

    assert result.pest_id is None
    assert result.follow_up_id == "separate_fall_armyworm_maize_stalk_borer"
    assert result.follow_up_rw == "Ese amababi afite imyenge, cyangwa hari ifu n'imyobo imbere mu giti?"
    assert result.follow_up_review_status == "draft"
    assert "imyenge" in result.follow_up_question
    assert build_reply(result) == result.follow_up_question


def test_pests_endpoint():
    response = client.get("/pests")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 6
    assert any(p["id"] == "fall_armyworm" for p in body["pests"])


def test_diagnose_endpoint():
    response = client.post(
        "/diagnose",
        json={"text": "amababi y'imyumbati arimo mosaic kandi agoretse"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["diagnosis"]["pest_id"] == "cassava_mosaic"
    assert body["diagnosis"]["category"] == "viral_disease"
    assert body["diagnosis"]["category_confidence"] >= 0.35
    assert body["reply_rw"]
    assert "Twahisemo" in body["reply_rw"]


STRUCTURED_FIELDS = {
    "how_to_recognise",
    "damage",
    "act_when",
    "steps",
    "safety",
    "home_methods_note",
    "chemical_options",
    "sources",
}
STEP_GROUPS = {"cultural", "home_methods", "biological", "chemical_last_resort"}
CHEMICAL_FIELDS = {
    "active_ingredient",
    "example_use",
    "dose",
    "waiting_days_before_harvest",
    "verified_by",
    "verified_on",
}


def _assert_key_exists(key):
    assert key in rw.ADVICE_TEXT, key


def _assert_structured(entry):
    assert STRUCTURED_FIELDS.issubset(entry)
    assert 2 <= len(entry["how_to_recognise"]) <= 3
    _assert_key_exists(entry["damage"])
    _assert_key_exists(entry["act_when"])
    _assert_key_exists(entry["home_methods_note"])
    for key in entry["how_to_recognise"]:
        _assert_key_exists(key)
    for key in entry["safety"]:
        _assert_key_exists(key)

    assert set(entry["steps"]) == STEP_GROUPS
    for group, keys in entry["steps"].items():
        assert keys, group
        for key in keys:
            _assert_key_exists(key)

    for option in entry["chemical_options"]:
        assert CHEMICAL_FIELDS.issubset(option)
        if option["verified_by"] is not None:
            assert option["dose"] is not None

    assert isinstance(entry["sources"], list)
    for url in entry["sources"]:
        assert url.startswith("https://")


def test_every_pest_has_structured_advice():
    for pest in load_pests().values():
        _assert_structured(pest)
        assert pest["safety"]
        assert pest["sources"]


def test_every_category_has_structured_advice():
    for category in load_categories().values():
        _assert_structured(category)


def test_chemical_options_are_hidden_until_verified():
    for pest in load_pests().values():
        reply = build_reply(result_for_pest(pest["id"])).casefold()
        for option in pest["chemical_options"]:
            ingredient = option["active_ingredient"].casefold()
            assert ingredient not in reply

        if pest["chemical_options"]:
            expected = rw.advice_text("shared.unverified_chemical").casefold()
            assert expected in reply


def test_chemical_guidance_gates_on_verification():
    verified = {
        "chemical_options": [
            {
                "active_ingredient": "test ingredient",
                "example_use": "test use",
                "dose_as_written": "label rate",
                "dose_in_source": True,
                "waiting_days_before_harvest": 7,
                "verified_by": "RAB agronomist",
                "verified_on": "2026-12-02",
            }
        ]
    }
    assert "test ingredient" in chemical_guidance(verified)

    unverified = {"chemical_options": []}
    assert chemical_guidance(unverified) == rw.advice_text(
        "shared.unverified_chemical"
    )


@pytest.mark.parametrize(
    "ingredient",
    ["aluminium phosphide", "Aluminum phosphide", "Phosphine", "PH3"],
)
def test_fumigants_are_never_spoken(ingredient):
    fumigant = {
        "chemical_options": [
            {
                "active_ingredient": ingredient,
                "example_use": "test use",
                "dose_as_written": "label rate",
                "dose_in_source": True,
                "waiting_days_before_harvest": None,
                "verified_by": "RAB agronomist",
                "verified_on": "2026-12-03",
            }
        ]
    }
    assert chemical_guidance(fumigant) == rw.advice_text(
        "shared.unverified_chemical"
    )


def test_verified_by_and_dose_allows_a_chemical_to_be_spoken():
    option = {
        "active_ingredient": "test ingredient",
        "example_use": "test use",
        "dose_as_written": "label rate",
        "dose_in_source": True,
        "waiting_days_before_harvest": None,
        "verified_by": "REVIEWER_NAME",
        "verified_on": "2026-12-03",
    }
    assert "test ingredient" in chemical_guidance(
        {"chemical_options": [option]}
    )


def test_verified_by_without_dose_asks_for_the_dose():
    option = {
        "active_ingredient": "test ingredient",
        "example_use": "test use",
        "dose_as_written": None,
        "dose_in_source": False,
        "waiting_days_before_harvest": None,
        "verified_by": "REVIEWER_NAME",
        "verified_on": "2026-12-03",
    }
    guidance = chemical_guidance({"chemical_options": [option]})
    assert guidance == rw.advice_text(
        "shared.verified_chemical_missing_dose"
    ).format(ingredient="test ingredient")


def test_missing_dose_does_not_reuse_another_options_dose():
    missing = {
        "active_ingredient": "first ingredient",
        "dose_as_written": None,
        "dose_in_source": False,
        "verified_by": "REVIEWER_NAME",
    }
    with_dose = {
        "active_ingredient": "second ingredient",
        "dose_as_written": "5 ml per litre",
        "dose_in_source": True,
        "verified_by": "REVIEWER_NAME",
    }
    guidance = chemical_guidance({"chemical_options": [missing, with_dose]})
    assert guidance == rw.advice_text(
        "shared.verified_chemical_missing_dose"
    ).format(ingredient="first ingredient")
    assert "5 ml" not in guidance


def test_dose_without_verified_by_is_not_spoken():
    option = {
        "active_ingredient": "test ingredient",
        "dose_as_written": "label rate",
        "dose_in_source": True,
        "verified_by": None,
    }
    assert chemical_guidance({"chemical_options": [option]}) == rw.advice_text(
        "shared.unverified_chemical"
    )


def test_card_reply_uses_source_details_without_inventing_kinyarwanda():
    reply = build_reply(result_for_pest("fall_armyworm"))
    assert "Twahisemo: Nkongwa idasanzwe, ku ibigori" in reply
    assert "[needs Kinyarwanda]" not in reply
    assert "Reba" in reply
    assert "window-pane" not in reply
    assert len(reply) < 700


def test_lexicon_uses_crop_before_ambiguous_name():
    terms = json.loads(LEXICON_FILE.read_text(encoding="utf-8"))["terms"]

    def matches(name, crop):
        return [
            term["id"]
            for term in terms
            if term["rw"] == name and term.get("crop_rw") == crop
        ]

    assert matches("Kirabiranya", "ibirayi") == ["potato_bacterial_wilt"]
    assert matches("Kirabiranya", "urutoki") == ["banana_xanthomonas_wilt"]
    assert matches("Kabore", "imyumbati") == ["cassava_brown_streak"]
    assert matches("Kabore", "urutoki") == ["banana_fusarium_wilt"]


def test_cards_store_standard_names_and_source_spellings():
    cards = json.loads(CARDS_FILE.read_text(encoding="utf-8"))["cards"]
    by_id = {card["id"]: card for card in cards}
    expected_pages = {
        "fall_armyworm": "114-115",
        "maize_stalk_borer": "113-114",
        "bean_fly": "144-145",
        "banana_xanthomonas_wilt": "159-160",
        "potato_late_blight": "171-172",
        "cassava_mosaic": "180, 182-183",
    }

    for card in cards:
        assert card["status"] == "found_in_source"
        assert card["pages"] == expected_pages[card["id"]]
        assert card["verified_by"] == (
            "RAB Agenda Agricole 2023, "
            f"p.{expected_pages[card['id']]}, checked by Joy"
        )
        for option in card.get("chemical_options", []):
            assert option["rwanda_registered"] is None

    assert by_id["bean_fly"]["scientific_name"] == "Melanagromyza phaseoli"
    assert by_id["bean_fly"]["as_written_in_source"] == "Malanagromyza phaseoli"
    assert by_id["potato_late_blight"]["scientific_name"] == "Phytophthora infestans"
    assert (
        by_id["potato_late_blight"]["as_written_in_source"]
        == "Phytophtora infestans"
    )


def test_stalk_borer_lambda_option_is_marked_missing_dose():
    cards = json.loads(CARDS_FILE.read_text(encoding="utf-8"))["cards"]
    card = next(card for card in cards if card["id"] == "maize_stalk_borer")
    option = next(
        option
        for option in card["chemical_options"]
        if option["active_ingredient"] == "Lambda-cyhalothrin"
    )

    assert option["dose_as_written"] is None
    assert option["dose_in_source"] is False


def test_dithane_keeps_source_spelling_to_confirm():
    cards = json.loads(CARDS_FILE.read_text(encoding="utf-8"))["cards"]
    card = next(card for card in cards if card["id"] == "potato_late_blight")
    option = next(
        option
        for option in card["chemical_options"]
        if option["active_ingredient"] == "Dithane"
    )

    assert option["name_as_written"] == "Ditane"
    assert option["name_to_confirm"] == (
        "Dithane, confirm the spelling on the pack with an agro-dealer"
    )


def test_dialogue_chemical_source_note_is_draft():
    entries = json.loads(DIALOGUE_FILE.read_text(encoding="utf-8"))["entries"]
    entry = next(entry for entry in entries if entry["id"] == "chemical_source_note")

    assert entry["review_status"] == "draft"
    assert entry["rw"].startswith("Umuti uvugwa mu gitabo cya RAB")
    assert "dose" in entry["en"]


def test_followup_loop_prevention_crop_and_symptoms():
    session_id = "test-session-loop-1"
    diagnosis.clear_conversation_session(session_id)

    # Turn 1: symptom without crop asks crop question
    r1 = diagnose("amababi arashye", session_id=session_id)
    assert r1.follow_up_id == "crop_missing"
    assert r1.follow_up_question == "Ni iki gihingwa?"

    # Turn 2: answer crop "ibigori" -> should NOT ask "Ni iki gihingwa?" again
    r2 = diagnose("ibigori", session_id=session_id)
    assert r2.follow_up_id != "crop_missing"

    session = diagnosis.get_conversation_session(session_id)
    assert session.crop == "ibigori"
    assert "crop_missing" in session.asked_questions
    diagnosis.clear_conversation_session(session_id)


def test_followup_hard_limit_advances_to_diagnosis():
    session_id = "test-session-limit-2"
    diagnosis.clear_conversation_session(session_id)

    diagnose("amababi arashye", session_id=session_id)
    diagnose("ibigori", session_id=session_id)
    r = diagnose("inyo mu giti", session_id=session_id)

    assert r.pest_id is not None or r.category != "unknown"
    diagnosis.clear_conversation_session(session_id)

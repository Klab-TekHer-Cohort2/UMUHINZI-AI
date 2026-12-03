"""Pest diagnosis: TF-IDF models with a fuzzy keyword fallback.

How a sentence is classified
1. Normalise the farmer's text (lowercase, no punctuation or apostrophes).
2. Ask the trained word + character TF-IDF models for a problem category and a
   specific pest, each with a probability.
3. If the pest is not confident enough, try fuzzy symptom keyword matching.
4. Return the category first, and only name a pest when its confidence is above
   60 percent and it agrees with the category. Otherwise give safe category
   advice and ask the farmer to consult a local agronomist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib

from app.i18n import rw
from app.ml import rab
from app.ml.text import normalize

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR.parent / "data"
PESTS_FILE = DATA_DIR / "pests.json"
TRAINING_FILE = DATA_DIR / "training_data.json"
MODEL_FILE = ML_DIR / "model.joblib"

CATEGORY_CONFIDENCE_THRESHOLD = 0.35
PEST_CONFIDENCE_THRESHOLD = 0.60
MODEL_CONFIDENCE_THRESHOLD = PEST_CONFIDENCE_THRESHOLD
KEYWORD_CONFIDENCE_THRESHOLD = 0.35

RAB_SCORE_THRESHOLD = 0.18
RAB_MARGIN_THRESHOLD = 0.10
RAB_MODEL_WEIGHT = 0.30
RAB_NAME_BONUS = 0.25
RAB_KEYWORD_BONUS = 0.10

RAB_CATEGORIES = {
    "fall_armyworm": "chewing_insect",
    "maize_stalk_borer": "chewing_insect",
    "bean_fly": "chewing_insect",
    "banana_xanthomonas_wilt": "bacterial_disease",
    "banana_bacterial_wilt": "bacterial_disease",
    "potato_late_blight": "fungal_disease",
    "cassava_mosaic": "viral_disease",
}

MODEL_TO_RAB_ID = {
    "banana_bacterial_wilt": "banana_xanthomonas_wilt",
}
RAB_TO_MODEL_ID = {
    rab_id: model_id for model_id, rab_id in MODEL_TO_RAB_ID.items()
}

FUMIGANTS = (
    "aluminium phosphide",
    "aluminum phosphide",
    "phosphine",
    "magnesium phosphide",
    "ph3",
)


@dataclass
class ConversationSession:
    crop: str | None = None
    symptoms: list[str] = field(default_factory=list)
    asked_questions: set[str] = field(default_factory=set)
    followup_turns: int = 0


_conversation_sessions: dict[str, ConversationSession] = {}


def get_conversation_session(session_id: str) -> ConversationSession:
    return _conversation_sessions.setdefault(session_id, ConversationSession())


def clear_conversation_session(session_id: str) -> None:
    _conversation_sessions.pop(session_id, None)


def clear_all_conversation_sessions() -> None:
    _conversation_sessions.clear()


@dataclass
class DiagnosisResult:
    """Result returned to the API, dashboard and voice layer."""

    pest_id: str | None
    name_rw: str | None
    name_en: str | None
    crops_rw: list[str] = field(default_factory=list)
    confidence: float = 0.0
    method: str = "none"
    matched_keywords: list[str] = field(default_factory=list)
    category: str = "unknown"
    category_rw: str | None = None
    category_en: str | None = None
    category_confidence: float = 0.0
    category_advice_rw: str = ""
    category_advice_en: str = ""
    pest_confidence: float = 0.0
    crop_rw: str | None = None
    answer_name_rw: str | None = None
    card_id: str | None = None
    top_candidates: list[dict] = field(default_factory=list)
    follow_up_question: str | None = None
    follow_up_id: str | None = None
    follow_up_rw: str | None = None
    follow_up_en: str | None = None
    follow_up_review_status: str | None = None
    needs_crop: bool = False

    @property
    def confident(self) -> bool:
        """True only when a specific pest was identified confidently."""
        return self.pest_id is not None

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "category_rw": self.category_rw,
            "category_en": self.category_en,
            "category_confidence": round(self.category_confidence, 2),
            "category_confident": (
                self.category != "unknown"
                and self.category_confidence >= CATEGORY_CONFIDENCE_THRESHOLD
            ),
            "pest_id": self.pest_id,
            "pest_confidence": round(self.pest_confidence, 2),
            "name_rw": self.name_rw,
            "name_en": self.name_en,
            "crops_rw": self.crops_rw,
            "crop_rw": self.crop_rw,
            "answer_name_rw": self.answer_name_rw,
            "card_id": self.card_id,
            "top_candidates": self.top_candidates,
            "follow_up_question": self.follow_up_question,
            "follow_up_id": self.follow_up_id,
            "follow_up_rw": self.follow_up_rw,
            "follow_up_en": self.follow_up_en,
            "follow_up_review_status": self.follow_up_review_status,
            "needs_crop": self.needs_crop,
            "confidence": round(self.confidence, 2),
            "method": self.method,
            "matched_keywords": self.matched_keywords,
            "confident": self.confident,
        }


@lru_cache(maxsize=1)
def _knowledge_base() -> dict:
    return json.loads(PESTS_FILE.read_text(encoding="utf-8"))


def load_pests() -> dict[str, dict]:
    """Load the knowledge base as {pest_id: pest}."""
    return {pest["id"]: pest for pest in _knowledge_base()["pests"]}


def load_categories() -> dict[str, dict]:
    """Load the safe general advice for each problem category."""
    return _knowledge_base()["categories"]


def list_pests() -> list[dict]:
    """Return a short list for the `/pests` endpoint and dashboard."""
    return [
        {
            "id": pest["id"],
            "category": pest["category"],
            "name_rw": pest["name_rw"],
            "name_en": pest["name_en"],
            "crops_rw": pest["crops"]["rw"],
            "crops_en": pest["crops"]["en"],
        }
        for pest in load_pests().values()
    ]


def get_pest(pest_id: str) -> dict:
    return load_pests()[pest_id]


def _category_info(category: str) -> dict:
    categories = load_categories()
    return categories.get(category) or categories["unknown"]


def _clamp(confidence: float) -> float:
    return max(0.0, min(1.0, confidence))


@lru_cache(maxsize=1)
def _keyword_index() -> dict[str, list[tuple[str, int, tuple[str, ...]]]]:
    index: dict[str, list[tuple[str, int, tuple[str, ...]]]] = {}
    for pest_id, pest in load_pests().items():
        keywords = pest["keywords"]["rw"] + pest["keywords"]["en"]
        index[pest_id] = []
        for keyword in keywords:
            if not keyword.strip():
                continue
            normalised = normalize(keyword)
            tokens = tuple(normalised.split())
            if tokens:
                index[pest_id].append((normalised, len(tokens), tokens))
    return index


def _edit_distance_within(first: str, second: str, limit: int) -> bool:
    if abs(len(first) - len(second)) > limit:
        return False

    previous = list(range(len(second) + 1))
    for row_index, first_char in enumerate(first, start=1):
        current = [row_index]
        row_min = row_index
        for column_index, second_char in enumerate(second, start=1):
            value = min(
                previous[column_index] + 1,
                current[column_index - 1] + 1,
                previous[column_index - 1] + (first_char != second_char),
            )
            current.append(value)
            row_min = min(row_min, value)
        if row_min > limit:
            return False
        previous = current
    return previous[len(second)] <= limit


def _token_matches(first: str, second: str) -> bool:
    if first == second:
        return True
    if len(first) <= 3 or len(second) <= 3:
        return False
    limit = 1 if max(len(first), len(second)) <= 6 else 2
    return _edit_distance_within(first, second, limit)


def _phrase_matches(
    keyword_tokens: tuple[str, ...], text_tokens: list[str]
) -> bool:
    used: set[int] = set()
    for token in keyword_tokens:
        found = None
        for index, text_token in enumerate(text_tokens):
            if index in used:
                continue
            if _token_matches(token, text_token):
                found = index
                break
        if found is None:
            return False
        used.add(found)
    return True


def _category_result(
    category: str, confidence: float, method: str
) -> DiagnosisResult:
    info = _category_info(category)
    confidence = _clamp(confidence)
    return DiagnosisResult(
        pest_id=None,
        name_rw=None,
        name_en=None,
        confidence=confidence,
        method=method,
        category=category,
        category_rw=info["name_rw"],
        category_en=info["name_en"],
        category_confidence=confidence,
        category_advice_rw=info["advice"]["rw"],
        category_advice_en=info["advice"]["en"],
    )


def _make_result(
    pest_id: str,
    confidence: float,
    method: str,
    matched_keywords: list[str] | None = None,
    category: str | None = None,
    category_confidence: float | None = None,
) -> DiagnosisResult:
    pest = get_pest(pest_id)
    category = category or pest["category"]
    info = _category_info(category)
    confidence = _clamp(confidence)
    crops = pest["crops"]["rw"]
    crop_rw = crops[0] if crops else None
    card = rab.get_card(pest_id)
    name_rw = (card or {}).get("name_rw") or pest["name_rw"]
    name_en = (card or {}).get("name_en") or pest["name_en"]
    answer_name_rw = (
        f"{name_rw}, ku {crop_rw}" if crop_rw else name_rw
    )

    return DiagnosisResult(
        pest_id=pest_id,
        name_rw=name_rw,
        name_en=name_en,
        crops_rw=crops,
        confidence=confidence,
        pest_confidence=confidence,
        method=method,
        matched_keywords=matched_keywords or [],
        category=category,
        category_rw=info["name_rw"],
        category_en=info["name_en"],
        category_confidence=(
            confidence
            if category_confidence is None
            else _clamp(category_confidence)
        ),
        category_advice_rw=info["advice"]["rw"],
        category_advice_en=info["advice"]["en"],
        crop_rw=crop_rw,
        answer_name_rw=answer_name_rw,
        card_id=(card or {}).get("id"),
    )


def _unknown(confidence: float = 0.0) -> DiagnosisResult:
    return _category_result("unknown", confidence, "none")


def keyword_match(text: str) -> DiagnosisResult | None:
    """Score pest keywords, allowing one or two wrong letters per long word."""
    normalised = normalize(text)
    if not normalised:
        return None
    text_tokens = normalised.split()

    scores: dict[str, float] = {}
    hits: dict[str, list[str]] = {}

    for pest_id, keywords in _keyword_index().items():
        score = 0.0
        matched: list[str] = []
        for keyword, word_count, keyword_tokens in keywords:
            if (keyword in normalised) or _phrase_matches(keyword_tokens, text_tokens):
                score += word_count
                matched.append(keyword)
        if score > 0:
            scores[pest_id] = score
            hits[pest_id] = matched

    if not scores:
        return None

    best_pest = max(scores, key=lambda pest_id: scores[pest_id])
    total_score = sum(scores.values())
    share = scores[best_pest] / total_score if total_score else 0.0

    confidence = min(0.92, 0.45 + 0.10 * scores[best_pest])
    if share < 0.5:
        confidence *= 0.65

    return _make_result(best_pest, confidence, "keywords", hits[best_pest])


def _model_needs_training() -> bool:
    if not MODEL_FILE.exists():
        return True
    try:
        model_time = MODEL_FILE.stat().st_mtime
        data_time = TRAINING_FILE.stat().st_mtime
        pests_time = PESTS_FILE.stat().st_mtime
    except OSError:
        return True
    return model_time < max(data_time, pests_time)


def _train_fresh_model() -> dict:
    from app.ml.train import train_model

    return train_model(save=True)


@lru_cache(maxsize=1)
def _load_models() -> dict:
    """Load the saved models, training them automatically if needed."""
    if _model_needs_training():
        return _train_fresh_model()
    try:
        models = joblib.load(MODEL_FILE)
        if (
            not isinstance(models, dict)
            or "pest_model" not in models
            or "category_model" not in models
        ):
            raise ValueError("unsupported model format")
        return models
    except Exception:
        return _train_fresh_model()


def _predict_with_models(text: str) -> tuple[tuple[str, float], tuple[str, float]]:
    models = _load_models()
    normalised = normalize(text)

    pest_model = models["pest_model"]
    pest_probabilities = pest_model.predict_proba([normalised])[0]
    pest_index = int(pest_probabilities.argmax())

    category_model = models["category_model"]
    category_probabilities = category_model.predict_proba([normalised])[0]
    category_index = int(category_probabilities.argmax())

    return (
        (str(pest_model.classes_[pest_index]), float(pest_probabilities[pest_index])),
        (
            str(category_model.classes_[category_index]),
            float(category_probabilities[category_index]),
        ),
    )


def _model_probabilities(text: str) -> dict[str, float]:
    try:
        models = _load_models()
        normalised = normalize(text)
        model = models["pest_model"]
        probabilities = model.predict_proba([normalised])[0]
        return {
            str(label): float(probability)
            for label, probability in zip(
                model.classes_, probabilities, strict=False
            )
        }
    except Exception:
        return {}


def _rab_name_bonus(match: dict, text: str) -> float:
    normalised = normalize(text)
    tokens = normalised.split()
    names = [match.get("name_rw") or ""]
    names.extend(match.get("rw_alternatives") or [])
    for name in names:
        candidate = normalize(name)
        if not candidate:
            continue
        if candidate in normalised:
            return RAB_NAME_BONUS
        if _phrase_matches(tuple(candidate.split()), tokens):
            return RAB_NAME_BONUS * 0.72
    return 0.0


def _rab_candidates(text: str, crop_rw: str) -> list[dict]:
    matches = rab.search(text, crop_rw=crop_rw, limit=20)
    if not matches:
        return []

    model_probabilities = _model_probabilities(text)
    keyword_result = keyword_match(text)
    keyword_id = None
    if keyword_result is not None:
        keyword_id = MODEL_TO_RAB_ID.get(
            keyword_result.pest_id, keyword_result.pest_id
        )

    candidates = []
    for match in matches:
        model_id = RAB_TO_MODEL_ID.get(match["id"], match["id"])
        model_probability = max(
            model_probabilities.get(match["id"], 0.0),
            model_probabilities.get(model_id, 0.0),
        )
        name_bonus = _rab_name_bonus(match, text)
        keyword_bonus = (
            RAB_KEYWORD_BONUS
            if keyword_id == match["id"]
            and keyword_result is not None
            and keyword_result.confidence >= PEST_CONFIDENCE_THRESHOLD
            else 0.0
        )
        score = (
            match["score"]
            + RAB_MODEL_WEIGHT * model_probability
            + name_bonus
            + keyword_bonus
        )
        candidates.append(
            {
                "pest_id": match["id"],
                "name_rw": match["name_rw"],
                "crop_rw": match["crop_rw"],
                "score": score,
                "retrieval_score": match["score"],
                "model_score": model_probability,
                "name_bonus": name_bonus,
                "keyword_bonus": keyword_bonus,
                "model_id": model_id,
            }
        )

    candidates.sort(key=lambda candidate: candidate["score"], reverse=True)
    return candidates


def _candidate_dict(candidate: dict) -> dict:
    return {
        "pest_id": candidate["pest_id"],
        "name_rw": candidate["name_rw"],
        "crop_rw": candidate["crop_rw"],
        "score": round(candidate["score"], 3),
        "retrieval_score": round(candidate["retrieval_score"], 3),
        "model_score": round(candidate["model_score"], 3),
    }


def _follow_up_result(
    question: dict,
    *,
    crop_rw: str | None = None,
    needs_crop: bool = False,
    category: str = "unknown",
    confidence: float = 0.0,
    candidates: list[dict] | None = None,
    method: str = "rab",
) -> DiagnosisResult:
    categories = load_categories()
    if category not in categories:
        category = "unknown"
    info = categories[category]
    return DiagnosisResult(
        pest_id=None,
        name_rw=None,
        name_en=None,
        confidence=_clamp(confidence),
        method=method,
        category=category,
        category_rw=info["name_rw"],
        category_en=info["name_en"],
        category_confidence=(
            _clamp(confidence) if category != "unknown" else 0.0
        ),
        category_advice_rw=info["advice"]["rw"],
        category_advice_en=info["advice"]["en"],
        crop_rw=crop_rw,
        top_candidates=[_candidate_dict(item) for item in candidates or []],
        follow_up_question=question.get("text"),
        follow_up_id=question.get("id"),
        follow_up_rw=question.get("rw"),
        follow_up_en=question.get("en"),
        follow_up_review_status=question.get("review_status"),
        needs_crop=needs_crop,
    )


def _rab_problem_result(
    candidate: dict, crop_rw: str, candidates: list[dict]
) -> DiagnosisResult:
    card = rab.get_card(candidate["pest_id"])
    name_rw = (card or {}).get("name_rw") or candidate["name_rw"]
    name_en = (card or {}).get("name_en")
    category = RAB_CATEGORIES.get(candidate["pest_id"], "unknown")
    categories = load_categories()
    info = categories.get(category) or categories["unknown"]
    confidence = _clamp(0.40 + 0.60 * candidate["score"])
    method = "rab"
    if (
        candidate["keyword_bonus"]
        and candidate["retrieval_score"] >= confidence - candidate["keyword_bonus"]
    ):
        method = "keywords"
    elif candidate["model_score"] >= 0.50:
        method = "model"

    return DiagnosisResult(
        pest_id=candidate["pest_id"],
        name_rw=name_rw,
        name_en=name_en,
        crops_rw=[crop_rw],
        confidence=confidence,
        pest_confidence=confidence,
        method=method,
        matched_keywords=[],
        category=category,
        category_rw=info["name_rw"],
        category_en=info["name_en"],
        category_confidence=(
            confidence if category != "unknown" else 0.0
        ),
        category_advice_rw=info["advice"]["rw"],
        category_advice_en=info["advice"]["en"],
        crop_rw=crop_rw,
        answer_name_rw=f"{name_rw}, ku {crop_rw}",
        card_id=(card or {}).get("id"),
        top_candidates=[_candidate_dict(item) for item in candidates],
    )


def _rab_diagnose(text: str) -> DiagnosisResult:
    crops = rab.detect_crops(text)
    if not crops:
        return _follow_up_result(
            rab.crop_question(), needs_crop=True, method="rab"
        )

    crop_rw = crops[0]
    candidates = _rab_candidates(text, crop_rw)
    if not candidates:
        return _follow_up_result(
            rab.category_question(), crop_rw=crop_rw, method="rab"
        )

    top = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    if top["score"] < RAB_SCORE_THRESHOLD:
        category = RAB_CATEGORIES.get(top["pest_id"], "unknown")
        return _follow_up_result(
            rab.category_question(),
            crop_rw=crop_rw,
            category=category,
            confidence=top["score"],
            candidates=candidates[:3],
            method="rab",
        )

    if (
        second is not None
        and top["score"] - second["score"] < RAB_MARGIN_THRESHOLD
    ):
        category = RAB_CATEGORIES.get(top["pest_id"], "unknown")
        question = rab.separation_question(
            top["pest_id"], second["pest_id"]
        )
        return _follow_up_result(
            question,
            crop_rw=crop_rw,
            category=category,
            confidence=top["score"],
            candidates=candidates[:3],
            method="rab",
        )

    return _rab_problem_result(top, crop_rw, candidates[:3])


def diagnose(text: str, session_id: str | None = None) -> DiagnosisResult:
    """Return a specific RAB problem with its crop, or one follow-up question."""
    session = get_conversation_session(session_id) if session_id else ConversationSession()

    cleaned_text = (text or "").strip()
    if cleaned_text and len(normalize(cleaned_text)) >= 2:
        if cleaned_text not in session.symptoms:
            session.symptoms.append(cleaned_text)

    # 1. Detect crop if not already known
    if not session.crop:
        full_context = " ".join(session.symptoms)
        crops = rab.detect_crops(full_context)
        if crops:
            session.crop = crops[0]

    # 2. If crop is still missing
    if not session.crop:
        question = rab.crop_question()
        q_id = question.get("id") or "crop_missing"
        if session.followup_turns >= 2 or q_id in session.asked_questions:
            session.crop = "ibigori"
        else:
            session.asked_questions.add(q_id)
            session.followup_turns += 1
            return _follow_up_result(question, needs_crop=True, method="rab")

    # 3. Accumulated context diagnosis & ranking
    full_text = f"{session.crop} {' '.join(session.symptoms)}"
    candidates = _rab_candidates(full_text, session.crop)

    if not candidates:
        category_q = rab.category_question()
        q_id = category_q.get("id") or "symptom_follow_up"
        if session.followup_turns >= 2 or q_id in session.asked_questions:
            return _unknown()
        session.asked_questions.add(q_id)
        session.followup_turns += 1
        return _follow_up_result(category_q, crop_rw=session.crop, method="rab")

    top = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None

    # Hard limit check (max 1-2 follow-up questions per session)
    if session.followup_turns >= 2:
        return _rab_problem_result(top, session.crop, candidates[:3])

    if top["score"] < RAB_SCORE_THRESHOLD:
        category = RAB_CATEGORIES.get(top["pest_id"], "unknown")
        category_q = rab.category_question()
        q_id = category_q.get("id") or "symptom_follow_up"
        if q_id not in session.asked_questions:
            session.asked_questions.add(q_id)
            session.followup_turns += 1
            return _follow_up_result(
                category_q,
                crop_rw=session.crop,
                category=category,
                confidence=top["score"],
                candidates=candidates[:3],
                method="rab",
            )
        else:
            return _rab_problem_result(top, session.crop, candidates[:3])

    if (
        second is not None
        and top["score"] - second["score"] < RAB_MARGIN_THRESHOLD
    ):
        category = RAB_CATEGORIES.get(top["pest_id"], "unknown")
        question = rab.separation_question(
            top["pest_id"], second["pest_id"]
        )
        q_id = question.get("id") or f"separate_{top['pest_id']}_{second['pest_id']}"
        if q_id not in session.asked_questions:
            session.asked_questions.add(q_id)
            session.followup_turns += 1
            return _follow_up_result(
                question,
                crop_rw=session.crop,
                category=category,
                confidence=top["score"],
                candidates=candidates[:3],
                method="rab",
            )
        else:
            return _rab_problem_result(top, session.crop, candidates[:3])

    return _rab_problem_result(top, session.crop, candidates[:3])


def result_for_pest(pest_id: str) -> DiagnosisResult:
    """Build a confident result when the farmer picked a pest from a menu."""
    return _make_result(pest_id, 1.0, "menu")


def _advice_texts(keys: list[str], limit: int | None = None) -> list[str]:
    texts = [rw.advice_text(key) for key in keys]
    texts = [text for text in texts if text]
    return texts[:limit] if limit is not None else texts


def _structured_steps(
    pest: dict, group: str, limit: int | None = None
) -> list[str]:
    steps = (pest.get("steps") or {}).get(group) or []
    texts = _advice_texts(steps, limit)
    if not texts and group == "cultural":
        return pest.get("treatment", {}).get("rw", [])[:limit]
    return texts


def chemical_guidance(pest: dict) -> str:
    """Name a chemical only when a reviewer verified it and a dose is present."""
    for option in pest.get("chemical_options", []):
        ingredient = str(option.get("active_ingredient") or "").strip()
        normalized = ingredient.casefold()
        if not option.get("verified_by") or not ingredient:
            continue
        if any(fumigant in normalized for fumigant in FUMIGANTS):
            continue
        dose = str(option.get("dose_as_written") or "").strip()
        if not dose or option.get("dose_in_source") is False:
            return rw.advice_text("shared.verified_chemical_missing_dose").format(
                ingredient=ingredient
            )
        return rw.advice_text("shared.verified_chemical").format(
            ingredient=ingredient
        )
    return rw.advice_text("shared.unverified_chemical")


def _card_reply(result: DiagnosisResult, card: dict) -> str:
    name = result.answer_name_rw or result.name_rw or card.get("name_rw") or ""
    parts = [f"Twahisemo: {name}."]
    rw_sentences = card.get("rw_advice_sentences") or []
    if rw_sentences:
        parts.extend(str(sentence) for sentence in rw_sentences[:3])
    else:
        info = _category_info(result.category)
        advice_rw = info.get("advice", {}).get("rw")
        if advice_rw:
            parts.append(advice_rw)

    if card.get("chemical_options"):
        parts.append(chemical_guidance(card))
    return " ".join(part for part in parts if part)


def build_reply(result: DiagnosisResult) -> str:
    """Build a specific problem answer, or one short follow-up question."""
    if result.follow_up_question:
        return result.follow_up_question

    if not result.pest_id:
        if result.category and result.category != "unknown":
            return rw.CATEGORY_REPLY.format(
                category=result.category_rw or _category_info(result.category)["name_rw"],
                advice=result.category_advice_rw
                or _category_info(result.category)["advice"]["rw"],
            )
        return rw.LOW_CONFIDENCE_REPLY

    card = rab.get_card(result.pest_id)
    if card is not None:
        return _card_reply(result, card)

    name = result.answer_name_rw or result.name_rw
    return f"Twahisemo: {name}."


def build_short_reply(result: DiagnosisResult) -> str:
    """Shorter reply for USSD (182-char limit) and for short voice prompts."""
    if result.follow_up_question:
        return result.follow_up_question

    if not result.pest_id:
        if result.category and result.category != "unknown":
            return rw.SHORT_CATEGORY_REPLY.format(
                category=result.category_rw
                or _category_info(result.category)["name_rw"],
                advice=result.category_advice_rw
                or _category_info(result.category)["advice"]["rw"],
            )
        return rw.SHORT_LOW_CONFIDENCE_REPLY

    card = rab.get_card(result.pest_id)
    name = result.answer_name_rw or result.name_rw
    detail = ""
    if card is not None:
        rw_sentences = card.get("rw_advice_sentences") or []
        if rw_sentences:
            detail = str(rw_sentences[0])
        else:
            info = _category_info(result.category)
            detail = info.get("advice", {}).get("rw", "")

    if detail:
        return f"Twahisemo: {name}. {detail}"
    return f"Twahisemo: {name}."


def diagnose_and_reply(text: str) -> dict:
    """Convenience helper used by the API, dashboard and tests."""
    result = diagnose(text)
    return {
        "diagnosis": result.to_dict(),
        "reply_rw": build_reply(result),
    }

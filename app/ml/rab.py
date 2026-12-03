"""RAB source retrieval for crop-specific problem answers.

The source is the RAB/MINAGRI Agenda Agricole 2023 excerpt in
`docs/sources/agenda_agricole_2023_p109-217.txt`. Problem sections are split
with the names and page ranges stored in `app/data/lexicon_rw.json`, then
ranked with character n-gram TF-IDF after apostrophes, case and accents are
normalised.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ml.text import normalize

ML_DIR = Path(__file__).resolve().parent
APP_DIR = ML_DIR.parent
DATA_DIR = APP_DIR / "data"
SOURCE_FILE = (
    APP_DIR.parent
    / "docs"
    / "sources"
    / "agenda_agricole_2023_p109-217.txt"
)
LEXICON_FILE = DATA_DIR / "lexicon_rw.json"
CARDS_FILE = DATA_DIR / "cards_rab.json"
DIALOGUE_FILE = DATA_DIR / "dialogue_rw.json"
INDEX_FILE = DATA_DIR / "rab_index.json"

PROBLEM_TYPES = {"disease", "pest"}

CROP_ALIASES = {
    "ibigori": ("ibigori", "ikigori", "bigori", "kigori", "maize"),
    "ibishyimbo": ("ibishyimbo", "igishyimbo", "bishyimbo", "ishyimbo", "beans"),
    "ibirayi": ("ibirayi", "igirayi", "birayi", "irayi", "potato"),
    "imyumbati": ("imyumbati", "umwumbati", "myumbati", "cassava"),
    "urutoki": (
        "urutoki",
        "igitoki",
        "ibitoki",
        "ibitoke",
        "umuneke",
        "insina",
        "toki",
        "banana",
    ),
    "inyanya": ("inyanya", "tomato"),
    "umuceri": ("umuceri", "rice"),
    "ingano": ("ingano", "wheat"),
    "soya": ("soya", "soybean"),
    "amasaka": ("amasaka", "sorghum"),
}

PAGE_RE = re.compile(r"=== PAGE (\d+) ===")
PAGE_NUMBER_RE = re.compile(r"^\s*\d+\s*$")


def _normalise_for_search(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_pages(value: str | None) -> list[int]:
    pages: list[int] = []
    for part in re.split(r"[,\s]+", value or ""):
        if not part:
            continue
        if "-" in part:
            start, end = [int(piece) for piece in part.split("-", 1)]
            pages.extend(range(start, end + 1))
        elif part.isdigit():
            pages.append(int(part))
    return pages


def _source_lines() -> tuple[list[str], list[int]]:
    lines = SOURCE_FILE.read_text(encoding="utf-8").splitlines()
    pages: list[int] = []
    current = 0
    for line in lines:
        match = PAGE_RE.match(line)
        if match:
            current = int(match.group(1))
        pages.append(current)
    return lines, pages


def _heading_index(
    term: dict,
    lines: list[str],
    line_pages: list[int],
    pages: set[int],
) -> int | None:
    name = _normalise_for_search(term.get("rw") or "")
    alternatives = [
        _normalise_for_search(value)
        for value in (term.get("rw_alternatives") or [])
    ]
    for index, line in enumerate(lines):
        if line_pages[index] not in pages:
            continue
        normalised = _normalise_for_search(line)
        if name and name in normalised:
            return index
        if any(value and value in normalised for value in alternatives):
            return index
    return None


def _clean_section(lines: list[str]) -> str:
    kept = []
    for line in lines:
        if PAGE_RE.match(line) or PAGE_NUMBER_RE.match(line):
            continue
        cleaned = line.strip()
        if cleaned:
            kept.append(cleaned)
    return "\n".join(kept)


def _build_index_payload() -> dict:
    lines, line_pages = _source_lines()
    lexicon = json.loads(LEXICON_FILE.read_text(encoding="utf-8"))
    terms = [
        term
        for term in lexicon["terms"]
        if term.get("status") == "found_in_source"
        and term.get("type") in PROBLEM_TYPES
        and term.get("crop_rw")
    ]

    located: list[tuple[int, int, dict]] = []
    for term in terms:
        pages = set(_parse_pages(term.get("source_pages")))
        if not pages:
            continue
        start = _heading_index(term, lines, line_pages, pages)
        if start is None:
            start = next(
                (
                    index
                    for index, page in enumerate(line_pages)
                    if page in pages
                ),
                len(lines),
            )
        page_end = max(
            (
                index
                for index, page in enumerate(line_pages)
                if page in pages
            ),
            default=start,
        )
        located.append((start, page_end, term))

    located.sort(key=lambda item: item[0])

    sections = []
    for position, (start, page_end, term) in enumerate(located):
        next_start = (
            located[position + 1][0]
            if position + 1 < len(located)
            else len(lines)
        )
        end = min(max(start + 1, next_start), page_end + 1)
        body = _clean_section(lines[start:end])
        sections.append(
            {
                "id": term["id"],
                "type": term.get("type"),
                "crop_rw": term["crop_rw"],
                "crop_en": term.get("crop_en"),
                "name_rw": term["rw"],
                "name_en": term.get("en"),
                "rw_alternatives": term.get("rw_alternatives") or [],
                "source_pages": term.get("source_pages"),
                "text": body,
            }
        )

    return {
        "_meta": {
            "source": str(SOURCE_FILE.relative_to(APP_DIR.parent)).replace(
                "\\", "/"
            ),
            "source_mtime": SOURCE_FILE.stat().st_mtime,
            "lexicon_mtime": LEXICON_FILE.stat().st_mtime,
            "section_count": len(sections),
        },
        "sections": sections,
    }


def _index_is_current(payload: dict) -> bool:
    meta = payload.get("_meta") or {}
    return (
        bool(payload.get("sections"))
        and meta.get("source_mtime") == SOURCE_FILE.stat().st_mtime
        and meta.get("lexicon_mtime") == LEXICON_FILE.stat().st_mtime
    )


@lru_cache(maxsize=1)
def load_index() -> dict:
    if INDEX_FILE.exists():
        try:
            payload = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            if _index_is_current(payload):
                return payload
        except (OSError, ValueError):
            pass

    payload = _build_index_payload()
    try:
        INDEX_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return payload


@lru_cache(maxsize=1)
def _search_engine():
    payload = load_index()
    sections = payload["sections"]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=1,
        lowercase=False,
    )
    documents = []
    for section in sections:
        parts = [
            section.get("text") or "",
            section.get("name_rw") or "",
            " ".join(section.get("rw_alternatives") or []),
            section.get("name_en") or "",
        ]
        documents.append(_normalise_for_search(" ".join(parts)))
    matrix = vectorizer.fit_transform(documents)
    return sections, vectorizer, matrix


def search(
    text: str, crop_rw: str | None = None, limit: int = 8
) -> list[dict]:
    sections, vectorizer, matrix = _search_engine()
    query = _normalise_for_search(text)
    if not query:
        return []
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    rows = [
        {
            "score": float(scores[index]),
            **sections[index],
        }
        for index in range(len(sections))
        if not crop_rw or sections[index]["crop_rw"] == crop_rw
    ]
    rows.sort(key=lambda row: row["score"], reverse=True)
    return rows[:limit]


def load_lexicon_terms() -> list[dict]:
    return json.loads(LEXICON_FILE.read_text(encoding="utf-8"))["terms"]


def load_cards() -> dict[str, dict]:
    cards = json.loads(CARDS_FILE.read_text(encoding="utf-8"))["cards"]
    return {card["id"]: card for card in cards}


def get_card(problem_id: str) -> dict | None:
    cards = load_cards()
    if problem_id in cards:
        return cards[problem_id]
    if problem_id == "banana_bacterial_wilt":
        return cards.get("banana_xanthomonas_wilt")
    return None


@lru_cache(maxsize=1)
def crop_aliases() -> dict[str, tuple[str, ...]]:
    aliases = {crop: tuple(values) for crop, values in CROP_ALIASES.items()}
    for term in load_lexicon_terms():
        if term.get("type") != "crop":
            continue
        crop = term.get("rw") or ""
        if not crop:
            continue
        values = list(aliases.get(crop, ()))
        values.append(crop)
        english = term.get("en")
        if english:
            values.append(str(english))
        aliases[crop] = tuple(dict.fromkeys(values))
    return aliases


def detect_crops(text: str) -> list[str]:
    normalised = _normalise_for_search(text)
    if not normalised:
        return []

    padded = f" {normalised} "
    found: list[tuple[int, str]] = []
    for crop, aliases in crop_aliases().items():
        positions = []
        for alias in aliases:
            value = _normalise_for_search(alias)
            if not value:
                continue
            token = f" {value} "
            if token in padded:
                positions.append(padded.find(token))
            elif len(value) >= 5 and value in normalised:
                positions.append(normalised.find(value))
        if positions:
            found.append((min(positions), crop))

    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(crop for _, crop in found))


def load_dialogue_entries() -> dict[str, dict]:
    payload = json.loads(DIALOGUE_FILE.read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in payload.get("entries", [])}


def _question(entry: dict | None) -> dict | None:
    if entry is None:
        return None
    text = entry.get("rw") or "Nyamuneka sobanura ikibazo cyawe cyangwa uvuge ikihingwa."
    return {
        **entry,
        "text": text,
        "needs_kinyarwanda": False,
    }


def crop_question() -> dict:
    entry = load_dialogue_entries().get("crop_missing")
    if entry is None:
        return {
            "id": "crop_missing",
            "rw": "Ni iki gihingwa?",
            "en": "Which crop is affected?",
            "review_status": "draft",
            "text": "Ni iki gihingwa?",
            "needs_kinyarwanda": False,
        }
    return _question(entry)


def category_question() -> dict:
    entry = load_dialogue_entries().get("symptom_follow_up")
    if entry is None:
        return {
            "id": "symptom_follow_up",
            "rw": "Ni ikihe gice cy'igihingwa cyerekana ikibazo: amababi, igiti, imizi, cyangwa imbuto?",
            "en": "Which part of the plant shows the problem: leaves, stem, roots, or fruit?",
            "review_status": "draft",
            "text": "Ni ikihe gice cy'igihingwa cyerekana ikibazo: amababi, igiti, imizi, cyangwa imbuto?",
            "needs_kinyarwanda": False,
        }
    return _question(entry)


def separation_question(first: str, second: str) -> dict:
    entries = load_dialogue_entries()
    pair = {first, second}
    for entry in entries.values():
        if entry.get("purpose") != "separate":
            continue
        if set(entry.get("problems") or []) == pair:
            return _question(entry) or {}

    entry = entries.get("close_pair_generic")
    if entry is not None:
        question = dict(entry)
        rw_text = entry.get("rw") or "Ni iki muri ibi ubona: {first} cyangwa {second}?"
        question["text"] = rw_text.format(
            first=first, second=second
        )
        question["needs_kinyarwanda"] = False
        return question

    names = f"{first} cyangwa {second}"
    return {
        "id": "close_pair_generic",
        "rw": f"Ni iki muri ibi ubona: {names}?",
        "en": f"Which of these do you see: {first} or {second}?",
        "review_status": "draft",
        "text": f"Ni iki muri ibi ubona: {names}?",
        "needs_kinyarwanda": False,
    }

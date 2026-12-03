"""Train the lightweight pest and problem-category classifiers.

Usage (from the project folder, with the venv active):

    python -m app.ml.train

The script reads `app/data/training_data.json`, trains word + character TF-IDF
pipelines with logistic regression and saves them to `app/ml/model.joblib`.

The diagnosis module also calls `train_model()` automatically when the model
file is missing or older than the training data, so the app works out of the
box after cloning.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

from app.ml.text import normalize

ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR.parent / "data"
TRAINING_FILE = DATA_DIR / "training_data.json"
PESTS_FILE = DATA_DIR / "pests.json"
MODEL_FILE = ML_DIR / "model.joblib"
MODEL_VERSION = 2


@lru_cache(maxsize=1)
def _pest_categories() -> dict[str, str]:
    payload = json.loads(PESTS_FILE.read_text(encoding="utf-8"))
    return {pest["id"]: pest["category"] for pest in payload["pests"]}


def build_pipeline() -> Pipeline:
    """Create the word + character TF-IDF and Logistic Regression classifier."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            ("classifier", LogisticRegression(max_iter=1000, C=4.0)),
        ]
    )


def load_training_rows() -> list[dict]:
    """Read the sample symptom phrases from JSON."""
    return json.loads(TRAINING_FILE.read_text(encoding="utf-8"))


def train_model(save: bool = True, verbose: bool = False) -> dict:
    """Train both classifiers and optionally save them to disk."""
    rows = load_training_rows()
    texts = [normalize(row["text"]) for row in rows]
    categories = [
        row.get("category") or _pest_categories()[row["pest_id"]] for row in rows
    ]

    pest_pairs = [
        (text, row["pest_id"])
        for text, row in zip(texts, rows)
        if row.get("pest_id")
    ]
    pest_texts = [text for text, _ in pest_pairs]
    pest_labels = [label for _, label in pest_pairs]

    pest_model = build_pipeline().fit(pest_texts, pest_labels)
    category_model = build_pipeline().fit(texts, categories)

    model = {
        "version": MODEL_VERSION,
        "pest_model": pest_model,
        "category_model": category_model,
    }

    if verbose:
        pest_scores = cross_val_score(build_pipeline(), pest_texts, pest_labels, cv=3)
        category_scores = cross_val_score(build_pipeline(), texts, categories, cv=3)
        print(f"Training examples: {len(texts)}")
        print(f"Pests/classes: {len(set(pest_labels))}")
        print(f"Problem categories: {len(set(categories))}")
        print(f"Pest 3-fold accuracy: {pest_scores.mean():.2f}")
        print(f"Category 3-fold accuracy: {category_scores.mean():.2f}")

    if save:
        joblib.dump(model, MODEL_FILE)
        if verbose:
            print(f"Saved model to: {MODEL_FILE}")

    return model


if __name__ == "__main__":
    train_model(verbose=True)

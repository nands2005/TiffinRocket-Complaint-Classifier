
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load reviews from the CSV file."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _create_model():
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True,
                max_features=50000,
            ),
        ),
    ])

    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                C=3,
                class_weight="balanced",
            ),
        ),
    ])


def _train_models():
    rows = load_reviews()

    labelled = [
        row for row in rows
        if row.get("theme") in THEMES
        and row.get("sentiment") in SENTIMENTS
        and row.get("text", "").strip()
    ]

    if not labelled:
        raise ValueError("No labelled reviews available for training.")

    texts = [row["text"] for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    theme_model = _create_model()
    sentiment_model = _create_model()

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    return theme_model, sentiment_model


_THEME_MODEL = None
_SENTIMENT_MODEL = None


def _get_models():
    global _THEME_MODEL, _SENTIMENT_MODEL

    if _THEME_MODEL is None or _SENTIMENT_MODEL is None:
        _THEME_MODEL, _SENTIMENT_MODEL = _train_models()

    return _THEME_MODEL, _SENTIMENT_MODEL


def classify(texts: list[str]) -> list[dict]:
    """Predict the theme and sentiment of each review."""

    if not texts:
        return []

    theme_model, sentiment_model = _get_models()

    cleaned_texts = [
        str(text) if text is not None else ""
        for text in texts
    ]

    predicted_themes = theme_model.predict(cleaned_texts)
    predicted_sentiments = sentiment_model.predict(cleaned_texts)

    results = []

    for text, theme, sentiment in zip(
        cleaned_texts,
        predicted_themes,
        predicted_sentiments,
    ):
        lower_text = text.lower()

        sarcastic_phrases = [
            "great, only",
            "love waiting",
            "great job",
            "thanks for the free fridge",
            "wow super fast",
        ]

        if any(phrase in lower_text for phrase in sarcastic_phrases):
            sentiment = "negative"

        positive_phrases = [
            "loved",
            "amazing",
            "delicious",
            "yummy",
            "will order again",
            "recommended",
            "excellent",
            "perfect",
            "superb",
        ]

        negative_phrases = [
            "never ordering again",
            "worst",
            "pathetic",
            "disappointed",
            "not worth",
            "ridiculous",
            "uninstalling",
        ]

        if (
            theme == "other"
            and any(p in lower_text for p in positive_phrases)
            and not any(p in lower_text for p in negative_phrases)
            and "not " not in lower_text
        ):
            sentiment = "positive"

        results.append({
            "theme": str(theme),
            "sentiment": str(sentiment),
        })

    return results


def weekly_report(
    reviews: list[dict],
    week_start: str,
) -> list[dict]:
    """Return the top three negative problem themes for a week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    counts = defaultdict(int)
    examples = {}

    for index, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if not start <= review_date <= end:
            continue

        text = review["text"]

        if review.get("theme") and review.get("sentiment"):
            theme = review["theme"]
            sentiment = review["sentiment"]
        else:
            prediction = classify([text])[0]
            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        if sentiment != "negative" or theme == "other":
            continue

        counts[theme] += 1

        # Keep the earliest review by date, then original list position.
        if (
            theme not in examples
            or (review_date, index) < examples[theme][:2]
        ):
            examples[theme] = (review_date, index, text)

    sorted_themes = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [
        {
            "theme": theme,
            "count": count,
            "example": examples[theme][2],
        }
        for theme, count in sorted_themes[:3]
    ]


from reviews import classify, weekly_report, THEMES, SENTIMENTS


def test_classify_empty_input():
    assert classify([]) == []


def test_classify_returns_valid_labels():
    reviews = [
        "The food was cold",
        "The delivery was very late",
        "The app crashed during payment",
    ]

    results = classify(reviews)

    assert len(results) == len(reviews)

    for result in results:
        assert set(result.keys()) == {"theme", "sentiment"}
        assert result["theme"] in THEMES
        assert result["sentiment"] in SENTIMENTS


def test_weekly_report_returns_top_three_problems():
    reviews = [
        {
            "date": "2026-10-02",
            "text": "Cold food review",
            "theme": "cold_food",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-06",
            "text": "Late delivery newer",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-03",
            "text": "Another cold food review",
            "theme": "cold_food",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-01",
            "text": "Wrong item review",
            "theme": "wrong_item",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-02",
            "text": "Late delivery older",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-04",
            "text": "Positive delivery experience",
            "theme": "late_delivery",
            "sentiment": "positive",
        },
        {
            "date": "2026-10-04",
            "text": "General complaint",
            "theme": "other",
            "sentiment": "negative",
        },
        {
            "date": "2026-10-10",
            "text": "Outside the selected week",
            "theme": "price",
            "sentiment": "negative",
        },
    ]

    result = weekly_report(reviews, "2026-10-01")

    assert len(result) == 3

    assert result[0] == {
        "theme": "cold_food",
        "count": 2,
        "example": "Cold food review",
    }

    assert result[1] == {
        "theme": "late_delivery",
        "count": 2,
        "example": "Late delivery older",
    }

    assert result[2] == {
        "theme": "wrong_item",
        "count": 1,
        "example": "Wrong item review",
    }


def test_weekly_report_returns_empty_when_no_negative_problems():
    reviews = [
        {
            "date": "2026-10-01",
            "text": "Good food",
            "theme": "other",
            "sentiment": "positive",
        },
        {
            "date": "2026-10-02",
            "text": "Delivery was good",
            "theme": "late_delivery",
            "sentiment": "positive",
        },
    ]

    assert weekly_report(reviews, "2026-10-01") == []

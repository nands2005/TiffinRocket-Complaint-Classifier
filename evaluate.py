
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from reviews.classifier import load_reviews, THEMES, SENTIMENTS, _create_model


def evaluate():
    rows = load_reviews()

    labelled = [
        row for row in rows
        if row["theme"] in THEMES
        and row["sentiment"] in SENTIMENTS
        and row["text"].strip()
    ]

    texts = [row["text"] for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    indices = list(range(len(texts)))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=themes,
    )

    X_train = [texts[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]

    y_theme_train = [themes[i] for i in train_idx]
    y_theme_test = [themes[i] for i in test_idx]

    y_sentiment_train = [sentiments[i] for i in train_idx]
    y_sentiment_test = [sentiments[i] for i in test_idx]

    theme_model = _create_model()
    theme_model.fit(X_train, y_theme_train)
    theme_predictions = theme_model.predict(X_test)

    sentiment_model = _create_model()
    sentiment_model.fit(X_train, y_sentiment_train)
    sentiment_predictions = sentiment_model.predict(X_test)

    print("\n========== DATASET INFORMATION ==========")
    print("Total labelled reviews:", len(labelled))
    print("Training reviews:", len(train_idx))
    print("Testing reviews:", len(test_idx))

    print("\n========== THEME CLASSIFICATION ==========")
    print(
        "Accuracy:",
        round(accuracy_score(y_theme_test, theme_predictions) * 100, 2),
        "%",
    )
    print(classification_report(
        y_theme_test,
        theme_predictions,
        zero_division=0,
    ))

    print("\n========== SENTIMENT CLASSIFICATION ==========")
    print(
        "Accuracy:",
        round(accuracy_score(y_sentiment_test, sentiment_predictions) * 100, 2),
        "%",
    )
    print(classification_report(
        y_sentiment_test,
        sentiment_predictions,
        zero_division=0,
    ))

    print("\n========== THEME MISCLASSIFICATIONS ==========")
    for i, (actual, predicted) in enumerate(
        zip(y_theme_test, theme_predictions)
    ):
        if actual != predicted:
            print("\nReview:", X_test[i])
            print("Actual theme:", actual)
            print("Predicted theme:", predicted)

    print("\n========== SENTIMENT MISCLASSIFICATIONS ==========")
    for i, (actual, predicted) in enumerate(
        zip(y_sentiment_test, sentiment_predictions)
    ):
        if actual != predicted:
            print("\nReview:", X_test[i])
            print("Actual sentiment:", actual)
            print("Predicted sentiment:", predicted)


if __name__ == "__main__":
    evaluate()

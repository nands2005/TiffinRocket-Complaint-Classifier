
from collections import defaultdict

from reviews import load_reviews, weekly_report


def main():
    reviews = load_reviews()

    if not reviews:
        print("No reviews found in the dataset.")
        return

    # Group reviews by their calendar week (Monday to Sunday).
    weeks = defaultdict(list)

    from datetime import date, timedelta

    for review in reviews:
        review_date = date.fromisoformat(review["date"])
        week_start = review_date - timedelta(days=review_date.weekday())
        weeks[week_start.isoformat()].append(review)

    print("\n========== TIFFINROCKET WEEKLY COMPLAINT REPORT ==========")

    for week_start in sorted(weeks):
        print(f"\nWeek starting: {week_start}")

        report = weekly_report(reviews, week_start)

        if not report:
            print("No negative complaints found this week.")
            continue

        for rank, item in enumerate(report, start=1):
            print(f"\n{rank}. Theme: {item['theme']}")
            print(f"   Negative reviews: {item['count']}")
            print(f"   Example: {item['example']}")

    print("\n========== REPORT COMPLETED ==========")


if __name__ == "__main__":
    main()

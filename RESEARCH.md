
# Research Note

## 1. What I compared

I evaluated the classification model using 600 labelled reviews. I divided the dataset into 80% training data (480 reviews) and 20% testing data (120 reviews). I used an 80:20 stratified split with random_state=42 to maintain the distribution of theme labels.

| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules | Not measured | Not measured | No API cost; processing time not measured | Simple to implement but depends on manually defined keywords. |
| TF-IDF + Logistic Regression | 87.50% | 85.83% | Local CPU processing; no API charges. Runtime not measured. | Uses word and character n-grams to identify patterns in reviews. |
| AI model | Not used | Not used | Not applicable | External AI model was not required. |

## 2. Labels

I used only the 600 labelled reviews provided in the dataset for training and evaluation. The remaining 900 unlabelled reviews were not used for training or evaluation.

I trained two separate machine learning models: one for theme classification and another for sentiment classification. I did not manually add labels or use the unlabelled reviews for model training.

## 3. What I chose and why

I selected TF-IDF with Logistic Regression because it provides a good balance between classification performance, processing cost and simplicity. It achieved 87.50% theme accuracy and 85.83% sentiment accuracy on 120 held-out reviews. Since it runs locally without an external AI API, it avoids per-review API charges and is suitable for a workload of approximately 2,000 reviews per week.

## 4. Where it goes wrong

The model has difficulty with Hinglish, spelling variations, sarcasm and reviews containing multiple complaints.

Examples of incorrect predictions from the test set:

1. Review: "Bhai. veg thali missing frrrom my order and taxes and fees doubled my bill. never ordeing again"
   - Actual theme: wrong_item
   - Predicted theme: price
   - Reason: The review mentions both a missing item and increased charges. The model selected the secondary complaint.

2. Review: "Deliveeer hone mein bahut time laga. disappointed"
   - Actual theme: other
   - Predicted theme: late_delivery
   - Reason: The model identified a Hinglish expression about delayed delivery, but the labelled category was other.

3. Review: "Good packaging, no spill"
   - Actual sentiment: positive
   - Predicted sentiment: negative
   - Reason: The model incorrectly interpreted this short positive review.

These examples show that the model can struggle with mixed complaints, multilingual expressions and short reviews.

## 5. One number that shows it works

Theme classification achieved 87.50% accuracy on 120 held-out reviews that were not used to train the theme model.

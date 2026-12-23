# Error Analysis

## Model

- Vectorizer: TF-IDF (unigrams)
- Classifier: Logistic Regression
- Class weight: balanced
- Test set size: 968
- Accuracy: 0.7490
- Macro F1: 0.7086

## Error Statistics

- Correct predictions: 725
- Incorrect predictions: 243
- Error rate: 25.10%

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Error Distribution

| True class | Predicted class | Count |
|------------|-----------------|------:|
| Neutral    | Positive        | 79    |
| Positive   | Neutral         | 75    |
| Neutral    | Negative        | 33    |
| Negative   | Neutral         | 26    |
| Positive   | Negative        | 19    |
| Negative   | Positive        | 11    |

The most frequent errors occur between neutral and
positive classes, accounting for 63.4% of all errors.

## Failure Cases

### Neutral → Positive

Example (ID: 3763):
"The bank's leasing arm ended the year with a profit
of 4.4 million euros."

The model may associate the word "profit" with positive
sentiment, although the sentence reports a financial fact
without indicating an improvement.

### Positive → Neutral

Example (ID: 2126):
"The number of outlets will rise to 60-70."

The model may fail to recognize business expansion
as a positive signal when it is expressed without
explicit emotional language.

### Negative → Neutral

Example (ID: 4615):
The company is reducing the number of residential
project starts from 2,700 to approximately 2,300.

The model may struggle to interpret numerical changes
and their business implications.

## Main Limitations

- Limited understanding of semantic context.
- Lack of word order information in unigram TF-IDF.
- Difficulty recognizing implicit sentiment.
- Limited understanding of financial terminology.
- Difficulty interpreting numerical changes.
- Potential ambiguity in dataset annotations.

These limitations are hypotheses based on manually
inspected examples, not confirmed causal explanations.

## Potential Improvements

1. Experiment with contextual embeddings.
2. Fine-tune BERT for financial sentiment classification.
3. Evaluate domain-specific models such as FinBERT.
4. Investigate numerical and financial features.
5. Manually review ambiguous annotations.

Future model improvements should be evaluated using
validation data and an independent holdout set.

## Conclusion

The balanced Logistic Regression model performs better
than the original baseline in terms of macro F1.

However, error analysis reveals difficulties with
context-dependent and implicit financial sentiment.

Contextual transformer models are a promising direction
for further experiments.
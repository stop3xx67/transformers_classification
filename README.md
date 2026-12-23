# Financial News Sentiment Classification

An end-to-end NLP project for classifying English
financial news into three sentiment categories:

- Negative
- Neutral
- Positive

The project covers exploratory data analysis, text
preprocessing, baseline training, model improvement,
error analysis and inference.

## Dataset

The project uses the Financial PhraseBank dataset:

https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news

- Original samples: 4,846
- Features: news text
- Target: sentiment
- Classes: negative, neutral, positive

The original dataset has an imbalanced class distribution:

| Class | Percentage |
|-------|-----------:|
| Neutral | 59.41% |
| Positive | 28.13% |
| Negative | 12.46% |

## Installation

Python 3.12

```bash
git clone https://github.com/stop3xx67/transformers_classification.git
cd transformers_classification
python -m pip install -r requirements.txt
```

Run all commands from the project root.

## Project Pipeline

1. Exploratory data analysis
2. Text cleaning and label encoding
3. Stratified train/test split
4. Baseline training
5. Cross-validation experiments
6. Best model selection
7. Error analysis
8. Inference

## Training

### Exploratory data analysis

```bash
python -m src.finnews_sentiment.visualization.eda
```

### Preprocessing

```bash
python -m src.finnews_sentiment.features.preprocess
```

### Baseline training

```bash
python -m src.finnews_sentiment.models.train_model
```

### Model experiments

```bash
python -m src.finnews_sentiment.models.experiments
```

### Error analysis

```bash
python -m src.finnews_sentiment.visualization.error_analysis
```

## Model Experiments

Models were compared using 5-fold stratified
cross-validation on the training set.

Macro F1 was selected as the primary metric because
of class imbalance.

| Model | CV Macro F1 |
|-------|------------:|
| TF-IDF + Logistic Regression | 0.6546 |
| TF-IDF (1,2 n-grams) + Logistic Regression | 0.6322 |
| TF-IDF + Linear SVM | 0.7092 |
| TF-IDF + Balanced Logistic Regression | 0.7160 |

## Final Test Results

| Metric | Baseline | Best Model |
|--------|---------:|-----------:|
| Accuracy | 0.7500 | 0.7490 |
| Macro F1 | 0.6718 | 0.7086 |

The balanced Logistic Regression model achieved
approximately 5.5% relative improvement in macro F1
compared to the baseline.

Class weighting improved minority-class recognition
while keeping overall accuracy nearly unchanged.

## Error Analysis

![Confusion Matrix](reports/confusion_matrix.png)

- Test samples: 968
- Correct predictions: 725
- Incorrect predictions: 243

The most frequent errors occur between neutral
and positive classes.

Detailed analysis is available in
[Error Analysis](reports/error_analysis.md).

## Inference

The trained TF-IDF vectorizer and classifier
are stored together as a scikit-learn Pipeline
in `models/best_model.joblib`.

Run inference:

```bash
python -m src.finnews_sentiment.models.predict_model
```

### Python usage

```python
from src.finnews_sentiment.models.predict_model import predict_inference

prediction = predict_inference(
    "The company's revenue increased by 30%."
)

print(prediction)
```

Output:

```text
positive
```

### Demo examples

| Input | Expected | Predicted |
|-------|----------|-----------|
| The company's revenue increased by 30%. | Positive | Positive |
| The company reported significant financial losses. | Negative | Neutral |
| The company is headquartered in Finland. | Neutral | Neutral |

### Input and output

- Input: a non-empty English text (`str`).
- Output: a sentiment label (`str`).
- Empty inputs raise `ValueError`.

The preprocessing function is reused during inference.
No model retraining is required.

## Model Limitations

- Limited contextual understanding of financial news.
- Lack of word order information in unigram TF-IDF.
- Difficulty recognizing implicit sentiment.
- Class imbalance.
- Limited vocabulary and domain generalization.
- Potential ambiguity in dataset annotations.

## Future Improvements

- Contextual embeddings.
- BERT fine-tuning.
- Domain-specific models such as FinBERT.
- Improved handling of numerical financial information.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
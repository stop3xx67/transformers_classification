## Inference

The trained model is stored in `models/best_model.joblib`
and includes both the TF-IDF vectorizer and the balanced
Logistic Regression classifier.

### Run inference

From the project root:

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

### Input and output

- Input: a non-empty English financial news text (`str`).
- Output: a sentiment label (`str`).

Supported labels:

- `negative`
- `neutral`
- `positive`

The same text preprocessing is applied during training
and inference. Empty texts are rejected with ValueError.

Predictions are generated without retraining the model.

### Known limitations

The model may misclassify context-dependent financial
news and texts with implicit sentiment.

Test accuracy: 74.90%.
Macro F1: 0.7086.
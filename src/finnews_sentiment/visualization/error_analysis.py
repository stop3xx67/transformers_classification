import joblib
from src.finnews_sentiment.data.load_data import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


model = joblib.load('models/best_model.joblib')

df = load_dataset('data/processed/clean_news.csv')

X, y = df['text'], df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
    )


y_pred = model.predict(X_test)

df_test = pd.DataFrame({
    'text': X_test,
    'true_label': y_test,
    'pred_label': y_pred
    })

errors = df_test[df_test['true_label'] != df_test['pred_label']]

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['negative', 'neutral', 'positive']
)

display.plot(ax=ax, cmap='Blues', values_format='d')

plt.title('Confusion Matrix — Balanced Logistic Regression')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()

plt.savefig('reports/confusion_matrix.png', dpi=150)
plt.close()


neutral_to_positive = errors[(errors['true_label'] == 1) & (errors['pred_label'] == 2)]

positive_to_neutral = errors[(errors['true_label'] == 2) & (errors['pred_label'] == 1)]

negative_to_neutral = errors[(errors['true_label'] == 0) & (errors['pred_label'] == 1)]

print(neutral_to_positive.sample(n=5, random_state=42).to_string())
print(positive_to_neutral.sample(n=5, random_state=42).to_string())
print(negative_to_neutral.sample(n=5, random_state=42).to_string())
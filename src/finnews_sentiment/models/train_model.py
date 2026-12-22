import pandas as pd
from src.finnews_sentiment.data.load_data import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib


def train_model(X_train, y_train):
    pipeline = Pipeline(
        steps=[
            ('tfidf', TfidfVectorizer()),
            ('clf', LogisticRegression())
            ]
        )

    pipeline.fit(X_train, y_train)

    return pipeline


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    class_report = classification_report(y_test, y_pred)

    return accuracy, f1, class_report

                                                    
if __name__ == '__main__':
    df = load_dataset('data/processed/clean_news.csv')

    X, y = df['text'], df['label']


    X_train, X_test, y_train, y_test = train_test_split(
                                                        X,
                                                        y,
                                                        test_size=0.2,
                                                        random_state=42,
                                                        stratify=y
                                                        )

    model = train_model(X_train, y_train)
    accuracy, f1, class_report = evaluate_model(model, X_test, y_test)

    with open('reports/baseline_results.txt', 'w', encoding='utf-8') as f:
        f.write(f'Accuracy: {accuracy}\n')
        f.write(f'F1 Score: {f1}\n')
        f.write(f'Class Report: {class_report}\n')

    joblib.dump(model, 'models/baseline_logreg.joblib')
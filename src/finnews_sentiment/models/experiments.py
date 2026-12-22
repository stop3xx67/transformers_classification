from src.finnews_sentiment.data.load_data import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.finnews_sentiment.models.train_model import evaluate_model
import pandas as pd
import joblib

def main():
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
        )

    baseline_model = joblib.load('models/baseline_logreg.joblib')

    df = load_dataset('data/processed/clean_news.csv')

    X, y = df['text'], df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        random_state=42,
        stratify=y,
        test_size=0.2
        )

    experiments = {
        'baseline': baseline_model,
        'ngram_range': Pipeline(
            steps=[
                ('bigrams', TfidfVectorizer(ngram_range=(1, 2))),
                ('logreg', LogisticRegression())
                ]
            ),
        'balanced': Pipeline(
            steps=[
                ('tfidf', TfidfVectorizer()),
                ('logreg', LogisticRegression(class_weight='balanced'))
                ],
            ),
        'svm': Pipeline(
            steps=[
                ('tfidf', TfidfVectorizer()),
                ('svm', LinearSVC())
                ]
            )
        }


    results = list()

    for key, value in experiments.items():
        scores = cross_val_score(
            estimator=value,
            X=X_train,
            y=y_train,
            cv=cross_validation,
            scoring='f1_macro'
            )

        average = scores.mean()
        std = scores.std()

        results.append({
            'experiment': key,
            'mean_f1': average,
            'std_f1': std
            })

        print(f'Experiment: {key}')
        print(f'Model: {value}')
        print(f'Metrics: {average}')
        print(f'Standard Deviation: {std}')


    df = pd.DataFrame(results)
    sorted_df = df.sort_values(by='mean_f1', ascending=False)

    sorted_df.to_csv('reports/experiments_results.csv', index=False)


    row = sorted_df.iloc[0]
    best_name = row['experiment']
    best_model = experiments[best_name]

    best_model.fit(X_train, y_train)

    accuracy, f1, classification_report = evaluate_model(best_model, X_test, y_test)


    with open('reports/best_model_results.txt', 'w', encoding='utf-8') as file:
        file.write(f'Best Model: {best_name}\n')
        file.write(f'Accuracy: {accuracy}\n')
        file.write(f'F1 Score: {f1}\n')
        file.write(f'Average F1 Score: {row["mean_f1"]}\n')
        file.write(f'Classification Report {classification_report}')

    joblib.dump(best_model, 'models/best_model.joblib')


if __name__ == '__main__':
    main()
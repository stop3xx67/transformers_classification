import pandas as pd
from src.finnews_sentiment.data.load_data import load_dataset


def clean_text(text: str) -> str | None:
    text = text.lower()
    text = text.strip()

    while '  ' in text:
        text = text.replace('  ', ' ')

    if text == "":
        return None

    return text


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.dropna(inplace=True)

    df['text'] = df['text'].apply(clean_text)

    labels = {
        'negative': 0,
        'neutral': 1,
        'positive': 2
        }

    df['label'] = df['sentiment'].map(labels)

    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)

    return df

def main():
    df = load_dataset(
        'data/raw/all-data.csv',
        encoding='latin-1',
        header=None,
        names=['sentiment', 'text']
        )
    print(df.shape)
    print(df['sentiment'].value_counts(normalize=True) * 100)

    print("\n============ПРЕПРОЦЕССИН============\n")

    df = preprocess_dataset(df)
    print(df.shape)
    print(df['sentiment'].value_counts(normalize=True) * 100)

    df.to_csv('data/processed/clean_news.csv', index=False)


if __name__ == '__main__':
    main()
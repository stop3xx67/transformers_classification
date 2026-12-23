import joblib
from src.finnews_sentiment.features.preprocess import clean_text


model = joblib.load('models/best_model.joblib')


def predict_inference(text: str) -> str:
    text = clean_text(text)

    if not isinstance(text, str) or not text:
        raise ValueError('Text cannot be empty')

    prediction = model.predict([text])[0]

    labels = {
        0: 'negative',
        1: 'neutral',
        2: 'positive'
        }

    return labels[prediction]

def main():
    texts = [
        "The company's revenue increased by 30%.",
        "The company reported significant financial losses.",
        "The company is headquartered in Finland.",
        "   THE COMPANY'S PROFITS INCREASED.   ",
        "the     company reported     losses.",
        "   "
        ]

    for text in texts:
        try:
            prediction = predict_inference(text)
            print(f'Text: {text}')
            print(f'Prediction: {prediction}\n')

        except ValueError as error:
            print(f'Error: {error}')
            continue


if __name__ == '__main__':
    main()
import pickle
import re

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 200

# Load model
model = load_model("sentiment_lstm.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    word_index = pickle.load(f)


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    words = text.split()

    sequence = []

    for word in words:
        index = word_index.get(word)

        if index is not None and index < 10000:
            sequence.append(index + 3)

    padded = pad_sequences([sequence], maxlen=MAX_LEN)

    return padded


def predict_sentiment(text):
    processed = preprocess_text(text)

    prediction = model.predict(processed)[0][0]

    if prediction >= 0.5:
        return "Positive", prediction
    else:
        return "Negative", prediction


if __name__ == "__main__":
    review = input("Enter review: ")

    sentiment, score = predict_sentiment(review)

    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {score:.4f}")
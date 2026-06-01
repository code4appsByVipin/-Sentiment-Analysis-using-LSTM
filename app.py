import streamlit as st
import pickle
import re

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 200

model = load_model("sentiment_lstm.h5")

with open("tokenizer.pkl", "rb") as f:
    word_index = pickle.load(f)


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    sequence = []

    for word in text.split():
        index = word_index.get(word)

        if index is not None and index < 10000:
            sequence.append(index + 3)

    return pad_sequences([sequence], maxlen=MAX_LEN)


st.title("Sentiment Analysis using LSTM")

user_input = st.text_area("Enter a review")

if st.button("Predict"):

    processed = preprocess_text(user_input)

    prediction = model.predict(processed)[0][0]

    if prediction >= 0.5:
        st.success(f"Positive 😊 ({prediction:.4f})")
    else:
        st.error(f"Negative 😞 ({prediction:.4f})")
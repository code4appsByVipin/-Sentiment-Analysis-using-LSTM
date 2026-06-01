# Sentiment Analysis using LSTM

## Objective

Build an LSTM-based deep learning model to classify movie reviews as Positive or Negative using the IMDb dataset.

---

## Dataset

IMDb Movie Reviews Dataset

* 25,000 training reviews
* 25,000 testing reviews
* Binary sentiment labels:

  * Positive (1)
  * Negative (0)

---

## Preprocessing

1. Convert text to lowercase
2. Remove special characters
3. Tokenization
4. Convert words to sequences
5. Pad sequences to fixed length

---

## Model Architecture

Embedding Layer → LSTM Layer → Dense Layer → Dropout → Output Layer

### Configuration

* Vocabulary Size: 10,000
* Embedding Dimension: 128
* LSTM Units: 128
* Sequence Length: 200

---

## Accuracy

Example Result:

Test Accuracy: 86% – 89%

---

## How to Run

### Train Model

```bash
python model_training.py
```

### Predict Sentiment

```bash
python predict.py
```

### Run Web App

```bash
streamlit run app.py
```

---

## Sample Outputs

Input:

```text
This movie was fantastic and full of great performances.
```

Output:

```text
Positive (0.94)
```

Input:

```text
Worst movie I have ever watched.
```

Output:

```text
Negative (0.08)
```

---

## GitHub Repository Structure

```text
sentiment-analysis-lstm/
├── model_training.py
├── predict.py
├── app.py
├── sentiment_lstm.h5
├── tokenizer.pkl
├── README.md
└── requirements.txt
```

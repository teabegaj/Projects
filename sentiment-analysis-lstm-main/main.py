from fastapi import FastAPI
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

app = FastAPI()

# Load model and word index
model = tf.keras.models.load_model('sentiment_model/lstm_sentiment.h5')
with open('sentiment_model/word_index.pkl', 'rb') as f:
    word_index = pickle.load(f)

def preprocess_text(text):
    # Convert raw text into the format the model expects
    words = text.lower().split()
    # Map words to indices based on IMDB word index (+3 is standard for IMDB dataset offsets)
    indices = [word_index.get(w, 0) + 3 for w in words]
    indices = [i if i < 10000 else 2 for i in indices] # Filter vocab
    return pad_sequences([indices], maxlen=200)

@app.post("/predict")
def predict(payload: dict):
    text = payload["text"]
    processed_text = preprocess_text(text)
    
    prediction = model.predict(processed_text)[0][0]
    sentiment = "positive" if prediction > 0.5 else "negative"
    confidence = float(prediction) if sentiment == "positive" else float(1 - prediction)
    
    return {"prediction": sentiment, "confidence": round(confidence, 4)}

@app.get("/metrics")
def metrics():
    return {"accuracy": 0.86, "model_type": "LSTM"}
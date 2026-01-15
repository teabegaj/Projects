import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# Configuration
max_words = 10000 # Only use top 10k words
max_len = 200     # Reviews will be 200 words long

print("Loading data...")
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_words)

# Padding: Ensures all reviews are the same length
x_train = pad_sequences(x_train, maxlen=max_len)
x_test = pad_sequences(x_test, maxlen=max_len)

# Building the Model
model = tf.keras.Sequential([
    layers.Embedding(max_words, 128, input_length=max_len),
    layers.LSTM(64, dropout=0.2, recurrent_dropout=0.2),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid') # Output: 0 (Neg) to 1 (Pos)
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Training
print("Starting training...")
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.2)

# Save Model and Word Index (needed for preprocessing in the API)
if not os.path.exists('sentiment_model'):
    os.makedirs('sentiment_model')

model.save('sentiment_model/lstm_sentiment.h5')

# Save the word index so the API knows which number maps to which word
word_index = imdb.get_word_index()
with open('sentiment_model/word_index.pkl', 'wb') as f:
    pickle.dump(word_index, f)

print("Training complete and model saved!")
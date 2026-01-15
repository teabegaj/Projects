import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 1. Load and filter dataset (Cat=3, Dog=5)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

def filter_classes(x, y):
    mask = (y.flatten() == 3) | (y.flatten() == 5)
    x_filtered = x[mask]
    y_filtered = y[mask]
    # Convert labels: Cat=0, Dog=1
    y_filtered = np.where(y_filtered == 3, 0, 1).astype('float32')
    return x_filtered / 255.0, y_filtered

x_train, y_train = filter_classes(x_train, y_train)
x_test, y_test = filter_classes(x_test, y_test)

# 2. Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# 3. Build CNN Model
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    data_augmentation,
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid') # Sigmoid for binary classification
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 4. Train
model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))

# 5. Save Model
model.save("animal_classifier.h5")
print("Model saved as animal_classifier.h5")
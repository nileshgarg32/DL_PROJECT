"""
Trains a LeNet-5 Keras model on MNIST and saves it to cnn.keras.
Run once: python train_keras_model.py
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Data ───────────────────────────────────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
# Pad 28×28 → 32×32 for LeNet-5
x_train = np.pad(x_train, ((0,0),(2,2),(2,2)), 'constant').astype(np.float32) / 255.0
x_test  = np.pad(x_test,  ((0,0),(2,2),(2,2)), 'constant').astype(np.float32) / 255.0
x_train = x_train[..., np.newaxis]  # (60000,32,32,1)
x_test  = x_test[..., np.newaxis]

# ── LeNet-5 ────────────────────────────────────────────────────────────────────
model = keras.Sequential([
    layers.Conv2D(6,  5, activation="tanh", input_shape=(32,32,1)),
    layers.AveragePooling2D(2),
    layers.Conv2D(16, 5, activation="tanh"),
    layers.AveragePooling2D(2),
    layers.Flatten(),
    layers.Dense(120, activation="tanh"),
    layers.Dense(84,  activation="tanh"),
    layers.Dense(10,  activation="softmax"),
], name="LeNet5")

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

model.fit(x_train, y_train, epochs=5, batch_size=128,
          validation_data=(x_test, y_test))

model.save("cnn.keras")
print("Saved cnn.keras")

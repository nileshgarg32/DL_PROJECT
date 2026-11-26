"""
Trains a simple NumPy CNN on MNIST and saves weights to numpy.pkl.
Run once to generate the model file: python train_numpy_model.py
"""
import pickle
import numpy as np
import tensorflow as tf   # only used to download MNIST

# ── Load MNIST ─────────────────────────────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype(np.float32) / 255.0  # (60000,28,28)
x_test  = x_test.astype(np.float32)  / 255.0

# ── Helper functions ───────────────────────────────────────────────────────────
def relu(x): return np.maximum(0, x)
def relu_grad(x): return (x > 0).astype(np.float32)
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def cross_entropy(probs, y):
    n = len(y)
    return -np.log(probs[np.arange(n), y] + 1e-9).mean()

# ── Simple 2-layer fully-connected model (no conv, keeps it fast) ─────────────
# Architecture: 784 → 128 → 64 → 10
np.random.seed(42)
def he(a, b): return np.random.randn(a, b).astype(np.float32) * np.sqrt(2/a)

W1 = he(784, 128); b1 = np.zeros(128, dtype=np.float32)
W2 = he(128,  64); b2 = np.zeros( 64, dtype=np.float32)
W3 = he( 64,  10); b3 = np.zeros( 10, dtype=np.float32)

# Map these to the keys backend.py uses for a 2-conv network.
# Here we store them under fc* keys so the backend can be adapted,
# or you can keep this pure-FC model and adjust backend.py accordingly.
# For simplicity, we package a pure FC model and patch backend.py to use it.

LR = 0.01
EPOCHS = 5
BATCH = 256

x_flat_train = x_train.reshape(-1, 784)
x_flat_test  = x_test.reshape(-1, 784)

for epoch in range(EPOCHS):
    idx = np.random.permutation(len(x_flat_train))
    total_loss = 0
    for start in range(0, len(idx), BATCH):
        bi = idx[start:start+BATCH]
        xb, yb = x_flat_train[bi], y_train[bi]

        # forward
        z1 = xb @ W1 + b1; a1 = relu(z1)
        z2 = a1 @ W2 + b2; a2 = relu(z2)
        z3 = a2 @ W3 + b3
        probs = softmax(z3)
        loss = cross_entropy(probs, yb)
        total_loss += loss

        # backward
        n = len(yb)
        dz3 = probs.copy(); dz3[np.arange(n), yb] -= 1; dz3 /= n
        dW3 = a2.T @ dz3; db3 = dz3.sum(0)
        da2 = dz3 @ W3.T
        dz2 = da2 * relu_grad(z2)
        dW2 = a1.T @ dz2; db2 = dz2.sum(0)
        da1 = dz2 @ W2.T
        dz1 = da1 * relu_grad(z1)
        dW1 = xb.T @ dz1; db1 = dz1.sum(0)

        W1 -= LR * dW1; b1 -= LR * db1
        W2 -= LR * dW2; b2 -= LR * db2
        W3 -= LR * dW3; b3 -= LR * db3

    # test accuracy
    z1 = x_flat_test @ W1 + b1; a1 = relu(z1)
    z2 = a1 @ W2 + b2; a2 = relu(z2)
    z3 = a2 @ W3 + b3
    preds = np.argmax(softmax(z3), axis=1)
    acc = (preds == y_test).mean()
    print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss:.3f}  test_acc={acc:.4f}")

# Save
params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3,
          "type": "fc"}   # "type" tells backend which forward pass to use
with open("numpy.pkl", "wb") as f:
    pickle.dump(params, f)
print("Saved numpy.pkl")

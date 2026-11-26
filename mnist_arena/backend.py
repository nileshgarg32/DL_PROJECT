"""
FastAPI backend — loads both models at startup, runs inference on uploaded images.
"""
import io
import pickle
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import tensorflow as tf

app = FastAPI(title="MNIST Model Arena")

# ── Model loading ────────────────────────────────────────────────────────────

keras_model = None
numpy_params = None

@app.on_event("startup")
def load_models():
    global keras_model, numpy_params
    try:
        keras_model = tf.keras.models.load_model("cnn.keras")
        print("Keras model loaded.")
    except Exception as e:
        print(f"WARNING: Could not load cnn.keras — {e}")

    try:
        with open("numpy.pkl", "rb") as f:
            numpy_params = pickle.load(f)
        print("NumPy model params loaded.")
    except Exception as e:
        print(f"WARNING: Could not load numpy.pkl — {e}")


# ── Image preprocessing ──────────────────────────────────────────────────────

def preprocess_for_keras(img: Image.Image) -> np.ndarray:
    """Grayscale → 32×32 → normalise → shape (1,32,32,1) for LeNet-5."""
    img = img.convert("L").resize((32, 32))
    arr = np.array(img, dtype=np.float32) / 255.0
    # invert if background is white (MNIST has black background)
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.reshape(1, 32, 32, 1)


def preprocess_for_numpy(img: Image.Image) -> np.ndarray:
    """Grayscale → 28×28 → normalise → shape (1,28,28,1)."""
    img = img.convert("L").resize((28, 28))
    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.reshape(1, 28, 28, 1)


# ── NumPy CNN inference ───────────────────────────────────────────────────────
# Simple forward pass through conv → relu → maxpool → flatten → dense layers.
# The pickle file is expected to contain a list/dict of weight arrays produced
# by the matching training script.  Adjust the layer names to match yours.

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def conv2d(x, W, b, stride=1):
    """x: (H,W,C), W: (kH,kW,C,F)"""
    kH, kW, C, F = W.shape
    H, W_in = x.shape[:2]
    oH = (H - kH) // stride + 1
    oW = (W_in - kW) // stride + 1
    out = np.zeros((oH, oW, F), dtype=np.float32)
    for f in range(F):
        for i in range(oH):
            for j in range(oW):
                patch = x[i*stride:i*stride+kH, j*stride:j*stride+kW, :]
                out[i, j, f] = np.sum(patch * W[:, :, :, f]) + b[f]
    return out

def maxpool2d(x, size=2):
    H, W, C = x.shape
    oH, oW = H // size, W // size
    out = np.zeros((oH, oW, C), dtype=np.float32)
    for i in range(oH):
        for j in range(oW):
            out[i, j, :] = x[i*size:(i+1)*size, j*size:(j+1)*size, :].max(axis=(0, 1))
    return out

def numpy_inference(params, img_arr: np.ndarray) -> np.ndarray:
    """
    Run forward pass.
    - If params contains "type"=="fc", uses FC layers (W1/b1, W2/b2, W3/b3).
    - Otherwise assumes CNN layout: conv1_W/b, conv2_W/b, fc1_W/b, fc2_W/b.
    Returns softmax probabilities (10,).
    """
    if params.get("type") == "fc":
        # Fully-connected forward pass (from train_numpy_model.py)
        x = img_arr[0].flatten().reshape(1, -1)  # (1, 784)
        x = relu(x @ params["W1"] + params["b1"])
        x = relu(x @ params["W2"] + params["b2"])
        x =       x @ params["W3"] + params["b3"]
        return softmax(x[0])
    else:
        # Conv forward pass for custom CNN pickles
        x = img_arr[0, :, :, 0]  # (28,28)
        x = x[:, :, np.newaxis]  # (28,28,1)
        x = relu(conv2d(x, params["conv1_W"], params["conv1_b"]))
        x = maxpool2d(x)
        x = relu(conv2d(x, params["conv2_W"], params["conv2_b"]))
        x = maxpool2d(x)
        x = x.flatten()
        x = relu(x @ params["fc1_W"] + params["fc1_b"])
        x = x @ params["fc2_W"] + params["fc2_b"]
        return softmax(x)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "keras_loaded": keras_model is not None,
        "numpy_loaded": numpy_params is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Read & validate image
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="Cannot open image file.")

    result = {}

    # 2. Keras inference
    if keras_model is not None:
        arr = preprocess_for_keras(img)
        probs = keras_model.predict(arr, verbose=0)[0].tolist()
        pred = int(np.argmax(probs))
        result["keras"] = {
            "prediction": pred,
            "confidence": round(probs[pred], 4),
            "probabilities": [round(p, 4) for p in probs],
        }
    else:
        result["keras"] = {"error": "Model not loaded"}

    # 3. NumPy inference
    if numpy_params is not None:
        try:
            arr_np = preprocess_for_numpy(img)
            probs = numpy_inference(numpy_params, arr_np).tolist()
            pred = int(np.argmax(probs))
            result["numpy"] = {
                "prediction": pred,
                "confidence": round(probs[pred], 4),
                "probabilities": [round(p, 4) for p in probs],
            }
        except Exception as e:
            result["numpy"] = {"error": str(e)}
    else:
        result["numpy"] = {"error": "Model not loaded"}

    return JSONResponse(result)


@app.get("/metrics")
def metrics():
    """Evaluate both models on the MNIST test set (runs once per call)."""
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.astype(np.float32) / 255.0

    result = {}

    if keras_model is not None:
        x_k = x_test.reshape(-1, 32, 32, 1) if x_test.shape[1] == 32 else \
              np.pad(x_test, ((0,0),(2,2),(2,2)), 'constant').reshape(-1, 32, 32, 1)
        preds = np.argmax(keras_model.predict(x_k, verbose=0), axis=1)
        result["keras_accuracy"] = round(float((preds == y_test).mean()), 4)

    if numpy_params is not None:
        if numpy_params.get("type") == "fc":
            # Batch evaluation for FC model
            x_flat = x_test.reshape(-1, 784)
            a1 = relu(x_flat @ numpy_params["W1"] + numpy_params["b1"])
            a2 = relu(a1    @ numpy_params["W2"] + numpy_params["b2"])
            z3 =       a2   @ numpy_params["W3"] + numpy_params["b3"]
            e = np.exp(z3 - z3.max(axis=1, keepdims=True))
            probs = e / e.sum(axis=1, keepdims=True)
            preds = np.argmax(probs, axis=1)
            result["numpy_accuracy"] = round(float((preds == y_test).mean()), 4)
        else:
            correct = 0
            for i in range(len(x_test)):
                arr = x_test[i].reshape(1, 28, 28, 1)
                probs = numpy_inference(numpy_params, arr)
                if np.argmax(probs) == y_test[i]:
                    correct += 1
            result["numpy_accuracy"] = round(correct / len(x_test), 4)

    return result

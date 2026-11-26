# MNIST Model Arena — Complete Project Explanation

## Table of Contents

1. [What This Project Is](#1-what-this-project-is)
2. [Project Structure](#2-project-structure)
3. [How the Whole System Fits Together](#3-how-the-whole-system-fits-together)
4. [The MNIST Dataset](#4-the-mnist-dataset)
5. [Model 1 — NumPy Fully-Connected Network](#5-model-1--numpy-fully-connected-network)
6. [Model 2 — Keras LeNet-5](#6-model-2--keras-lenet-5)
7. [The FastAPI Backend (backend.py)](#7-the-fastapi-backend-backendpy)
8. [The Streamlit Frontend (frontend.py)](#8-the-streamlit-frontend-frontendpy)
9. [End-to-End Walkthrough: What Happens When You Upload an Image](#9-end-to-end-walkthrough-what-happens-when-you-upload-an-image)
10. [Technologies Used](#10-technologies-used)
11. [How to Run](#11-how-to-run)

---

## 1. What This Project Is

This project is a **web application** that lets you upload an image of a handwritten digit (0–9) and have **two different neural-network models** predict what digit it is. The two models are:

| Model | Built With | Architecture | Accuracy |
|---|---|---|---|
| **NumPy FC-NN** | Pure NumPy + Python | 3-layer fully-connected network | ~90% |
| **Keras LeNet-5** | TensorFlow / Keras | Classic LeNet-5 convolutional network | ~98% |

The application shows the predictions side-by-side so you can compare how a simple hand-coded model performs against a well-known deep learning architecture.

---

## 2. Project Structure

```
mnist_arena/
├── train_numpy_model.py    ← Step 1: trains the NumPy model, saves numpy.pkl
├── train_keras_model.py    ← Step 1: trains the Keras model, saves cnn.keras
├── numpy.pkl               ← saved NumPy model weights (generated)
├── cnn.keras               ← saved Keras model (generated)
├── backend.py              ← Step 2: FastAPI server (loads models, runs inference)
├── frontend.py             ← Step 3: Streamlit UI (upload image, show results)
├── README.md               ← quick-start guide
└── PROJECT_EXPLANATION.md  ← this file
```

There are **two phases**:

1. **Training phase** (run once) — the two `train_*.py` scripts train each model on MNIST and save the learned weights to disk.
2. **Serving phase** (run every time) — `backend.py` loads the saved weights and serves predictions over HTTP; `frontend.py` gives you a web interface to interact with the backend.

---

## 3. How the Whole System Fits Together

```
┌────────────────────┐         HTTP POST /predict         ┌───────────────────────┐
│                    │  ─────────────────────────────────► │                       │
│   Streamlit UI     │        (sends image file)          │   FastAPI Backend     │
│   (frontend.py)    │                                    │   (backend.py)        │
│                    │  ◄───────────────────────────────── │                       │
│   localhost:8501   │       JSON response with           │   localhost:8000      │
│                    │     predictions from both models   │                       │
└────────────────────┘                                    └───────┬───────┬───────┘
                                                                  │       │
                                                          ┌───────▼──┐ ┌──▼────────┐
                                                          │ NumPy    │ │ Keras     │
                                                          │ FC-NN    │ │ LeNet-5   │
                                                          │          │ │           │
                                                          │numpy.pkl │ │ cnn.keras │
                                                          └──────────┘ └───────────┘
```

- The **user** opens the Streamlit web page in their browser.
- They **upload** a digit image and click "Compare models".
- Streamlit sends the image to the FastAPI backend via an HTTP POST request.
- The backend **preprocesses** the image separately for each model, runs both models, and returns the results as JSON.
- Streamlit **displays** the predictions, confidence scores, and a probability chart.

---

## 4. The MNIST Dataset

MNIST is the standard benchmark dataset for digit recognition. It contains:

- **60,000 training images** — used to teach the models.
- **10,000 test images** — used to measure how well the models learned.
- Each image is **28 × 28 pixels**, grayscale (single channel).
- Each pixel value is 0 (black) to 255 (white).
- Labels are integers 0 through 9.

Both training scripts download MNIST automatically using `tf.keras.datasets.mnist.load_data()`.

**Preprocessing applied during training:**
- Pixel values are divided by 255 to get the range 0.0–1.0 (normalisation).
- For the Keras model, images are zero-padded from 28×28 to 32×32 (LeNet-5's original input size).

---

## 5. Model 1 — NumPy Fully-Connected Network

**File:** `train_numpy_model.py`  
**Saved to:** `numpy.pkl`

### 5.1 Architecture

This is a simple 3-layer fully-connected (dense) neural network written entirely in NumPy — no deep learning framework is used for the model itself.

```
Input (784) ──► Hidden 1 (128, ReLU) ──► Hidden 2 (64, ReLU) ──► Output (10, Softmax)
```

- **Input layer:** each 28×28 image is flattened into a vector of 784 numbers.
- **Hidden layer 1:** 784 → 128 neurons with ReLU activation.
- **Hidden layer 2:** 128 → 64 neurons with ReLU activation.
- **Output layer:** 64 → 10 neurons with Softmax activation (one per digit class).

### 5.2 Weight Initialisation

Weights are initialised using **He initialisation**:

$$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{n_{\text{in}}}}\right)$$

where $n_{\text{in}}$ is the number of input neurons to that layer. Biases are initialised to zero. This helps training converge faster when using ReLU activations.

```python
def he(a, b):
    return np.random.randn(a, b).astype(np.float32) * np.sqrt(2/a)

W1 = he(784, 128);  b1 = np.zeros(128)
W2 = he(128,  64);  b2 = np.zeros(64)
W3 = he( 64,  10);  b3 = np.zeros(10)
```

### 5.3 Forward Pass

For each layer, the forward pass computes:

$$z = x \cdot W + b \quad\text{(linear transformation)}$$
$$a = \text{ReLU}(z) = \max(0, z)$$

For the final layer, **Softmax** converts raw scores into probabilities:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

```python
z1 = xb @ W1 + b1;  a1 = relu(z1)     # layer 1
z2 = a1 @ W2 + b2;  a2 = relu(z2)     # layer 2
z3 = a2 @ W3 + b3                      # output (logits)
probs = softmax(z3)                     # probabilities
```

### 5.4 Loss Function

The loss is **cross-entropy**, which measures how far the predicted probability distribution is from the true label:

$$L = -\frac{1}{N}\sum_{i=1}^{N} \log\!\bigl(p_{i,\,y_i}\bigr)$$

where $p_{i,y_i}$ is the predicted probability for the correct class of sample $i$.

```python
def cross_entropy(probs, y):
    n = len(y)
    return -np.log(probs[np.arange(n), y] + 1e-9).mean()
```

### 5.5 Backward Pass (Backpropagation)

Gradients are computed manually using the chain rule, working backwards from the output layer to the input layer.

**Output layer gradient (softmax + cross-entropy combined):**

$$\frac{\partial L}{\partial z_3} = p - y_{\text{one-hot}}$$

This is a well-known shortcut: the gradient of cross-entropy loss with softmax output is simply the predicted probabilities minus the one-hot encoded labels.

```python
dz3 = probs.copy()
dz3[np.arange(n), yb] -= 1   # subtract 1 from the correct class
dz3 /= n                      # average over the batch
```

**Hidden layer gradients (chain rule through ReLU):**

$$\frac{\partial L}{\partial W_3} = a_2^\top \cdot \frac{\partial L}{\partial z_3}$$
$$\frac{\partial L}{\partial a_2} = \frac{\partial L}{\partial z_3} \cdot W_3^\top$$
$$\frac{\partial L}{\partial z_2} = \frac{\partial L}{\partial a_2} \odot \text{ReLU}'(z_2)$$

where $\text{ReLU}'(z) = 1$ if $z > 0$, else $0$.

```python
dW3 = a2.T @ dz3;   db3 = dz3.sum(0)
da2 = dz3 @ W3.T
dz2 = da2 * relu_grad(z2)        # relu_grad returns 1 where z2 > 0
dW2 = a1.T @ dz2;   db2 = dz2.sum(0)
da1 = dz2 @ W2.T
dz1 = da1 * relu_grad(z1)
dW1 = xb.T @ dz1;   db1 = dz1.sum(0)
```

### 5.6 Weight Update (Gradient Descent)

Each weight is updated by subtracting the gradient scaled by the learning rate:

$$W \leftarrow W - \eta \cdot \frac{\partial L}{\partial W}$$

```python
LR = 0.01
W1 -= LR * dW1;  b1 -= LR * db1
W2 -= LR * dW2;  b2 -= LR * db2
W3 -= LR * dW3;  b3 -= LR * db3
```

### 5.7 Training Loop

The model trains for **5 epochs** with a **batch size of 256**:

1. Shuffle the training data indices.
2. Split the data into mini-batches of 256 samples.
3. For each batch: forward pass → compute loss → backward pass → update weights.
4. At the end of each epoch, compute test accuracy.

### 5.8 Saving the Model

The six weight arrays (W1, b1, W2, b2, W3, b3) plus a `"type": "fc"` marker are saved into a Python pickle file. The `"type"` key tells the backend which forward pass to use during inference.

```python
params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3,
          "type": "fc"}
with open("numpy.pkl", "wb") as f:
    pickle.dump(params, f)
```

---

## 6. Model 2 — Keras LeNet-5

**File:** `train_keras_model.py`  
**Saved to:** `cnn.keras`

### 6.1 Architecture

LeNet-5 is one of the earliest convolutional neural networks, designed by Yann LeCun in 1998. It was originally built for handwritten digit recognition.

```
Input (32×32×1)
  │
  ▼
Conv2D(6 filters, 5×5, tanh)   → 28×28×6
  │
  ▼
AveragePooling2D(2×2)          → 14×14×6
  │
  ▼
Conv2D(16 filters, 5×5, tanh)  → 10×10×16
  │
  ▼
AveragePooling2D(2×2)          → 5×5×16
  │
  ▼
Flatten                        → 400
  │
  ▼
Dense(120, tanh)
  │
  ▼
Dense(84, tanh)
  │
  ▼
Dense(10, softmax)             → probabilities for digits 0–9
```

### 6.2 Layer-by-Layer Explanation

| Layer | What it does |
|---|---|
| **Conv2D(6, 5)** | Slides six 5×5 filters across the input image to detect simple features like edges and curves. |
| **AveragePooling2D(2)** | Shrinks the feature maps by averaging each 2×2 block into one pixel, reducing spatial size by half. |
| **Conv2D(16, 5)** | Applies 16 more filters to detect higher-level patterns built from the first layer's features. |
| **AveragePooling2D(2)** | Another round of spatial downsampling. |
| **Flatten** | Reshapes the 5×5×16 feature maps into a single vector of 400 numbers. |
| **Dense(120)** | Standard fully-connected layer with 120 neurons. |
| **Dense(84)** | Standard fully-connected layer with 84 neurons. |
| **Dense(10, softmax)** | Outputs 10 probabilities — one for each digit class. |

### 6.3 Activation Function: tanh

LeNet-5 uses the **hyperbolic tangent** activation (instead of ReLU used in modern networks):

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

It squashes values into the range (−1, 1).

### 6.4 Training Configuration

```python
model.compile(
    optimizer="adam",                          # adaptive learning rate
    loss="sparse_categorical_crossentropy",   # multi-class classification
    metrics=["accuracy"]
)
model.fit(x_train, y_train,
          epochs=5, batch_size=128,
          validation_data=(x_test, y_test))
```

- **Adam optimiser** adjusts learning rates automatically for each weight.
- **Sparse categorical cross-entropy** is cross-entropy loss where labels are integers (not one-hot vectors).
- Input images are padded from 28×28 to 32×32 using `np.pad` to match LeNet-5's original design.

### 6.5 Saving the Model

```python
model.save("cnn.keras")
```

This saves the full model (architecture + weights + optimiser state) in Keras's native format.

---

## 7. The FastAPI Backend (backend.py)

**File:** `backend.py`  
**Runs on:** `http://localhost:8000`

The backend is the bridge between the frontend and the models. It has three jobs: load models, preprocess images, and run inference.

### 7.1 Model Loading at Startup

When the FastAPI server starts, it loads both models into memory once:

```python
@app.on_event("startup")
def load_models():
    keras_model = tf.keras.models.load_model("cnn.keras")    # Keras model
    numpy_params = pickle.load(open("numpy.pkl", "rb"))       # NumPy weights
```

Loading at startup means every prediction request is fast — no disk I/O during inference.

### 7.2 Image Preprocessing

Each model expects images in a different format, so there are two preprocessing functions:

**For the Keras model (32×32):**

```python
def preprocess_for_keras(img):
    img = img.convert("L")          # 1. Convert to grayscale
    img = img.resize((32, 32))      # 2. Resize to 32×32
    arr = np.array(img) / 255.0     # 3. Normalise to 0–1
    if arr.mean() > 0.5:            # 4. Invert if white background
        arr = 1.0 - arr             #    (MNIST has black background)
    return arr.reshape(1,32,32,1)   # 5. Add batch and channel dims
```

**For the NumPy model (28×28):**

```python
def preprocess_for_numpy(img):
    img = img.convert("L")          # same steps but 28×28
    img = img.resize((28, 28))
    arr = np.array(img) / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.reshape(1,28,28,1)
```

The **background inversion** step is important: if someone uploads a digit drawn on white paper (white background, dark digit), it needs to be flipped to match MNIST's convention (black background, white digit). The heuristic is simple — if the average pixel value is above 0.5, the background is light, so invert.

### 7.3 NumPy Inference

The backend contains the full forward-pass code for the NumPy model. It supports two modes based on the `"type"` key in the pickle:

**FC mode** (`"type": "fc"`) — used by our training script:
```python
x = img.flatten()                       # (784,)
x = relu(x @ W1 + b1)                   # layer 1
x = relu(x @ W2 + b2)                   # layer 2
x = softmax(x @ W3 + b3)               # output probabilities
```

**CNN mode** (if someone provides a convolutional pickle):
- Conv2D → ReLU → MaxPool → Conv2D → ReLU → MaxPool → Flatten → Dense → Dense
- Uses hand-written `conv2d()` and `maxpool2d()` functions.

### 7.4 API Endpoints

The backend exposes three HTTP endpoints:

#### `GET /health` — Health Check

Returns whether the server is running and both models are loaded.

```json
{
  "status": "ok",
  "keras_loaded": true,
  "numpy_loaded": true
}
```

#### `POST /predict` — Run Inference

Accepts an uploaded image file and returns predictions from both models.

**Request:** multipart form with an image file.  
**Response:**

```json
{
  "keras": {
    "prediction": 7,
    "confidence": 0.9983,
    "probabilities": [0.0001, 0.0, 0.0002, 0.0005, 0.0, 0.0, 0.0, 0.9983, 0.0006, 0.0003]
  },
  "numpy": {
    "prediction": 7,
    "confidence": 0.8912,
    "probabilities": [0.0012, 0.0, 0.0056, 0.023, 0.001, 0.0, 0.002, 0.8912, 0.045, 0.031]
  }
}
```

#### `GET /metrics` — Full Test-Set Evaluation

Evaluates both models on all 10,000 MNIST test images and returns accuracy. The NumPy FC model uses a fast **vectorised batch evaluation** (all 10K images at once via matrix multiplication), while the CNN fallback evaluates one image at a time.

```json
{
  "keras_accuracy": 0.9825,
  "numpy_accuracy": 0.898
}
```

---

## 8. The Streamlit Frontend (frontend.py)

**File:** `frontend.py`  
**Runs on:** `http://localhost:8501`

### 8.1 Page Layout

The Streamlit app is organised into these sections:

```
┌──────────────────────────────────────────────┐
│  🔢 MNIST Model Arena                       │
│  Compare a NumPy CNN vs a Keras LeNet-5      │
├──────────────────────────────────────────────┤
│  Upload a handwritten digit image            │
│  [File uploader: PNG / JPG / BMP]            │
│  [Image preview]                             │
│  [🚀 Compare models]                        │
├──────────────────────────────────────────────┤
│  Results                                     │
│  ┌──────────────┐  ┌──────────────┐          │
│  │ NumPy CNN    │  │ Keras LeNet5 │          │
│  │ Digit: 7     │  │ Digit: 7     │          │
│  │ Conf: 89.1%  │  │ Conf: 99.8%  │          │
│  └──────────────┘  └──────────────┘          │
│  ✅ Both models agree — digit 7              │
├──────────────────────────────────────────────┤
│  Class probability comparison                │
│  [Bar chart: 10 bars × 2 models]             │
├──────────────────────────────────────────────┤
│  Overall test-set accuracy                   │
│  [📊 Compute accuracy]                      │
└──────────────────────────────────────────────┘

Sidebar:
  Backend status
  Backend online ✅
  Keras loaded: True
  NumPy loaded: True
```

### 8.2 Sidebar — Backend Health Check

On every page load, the sidebar sends a GET request to `/health` to verify the backend is running. If the backend is down, a red error message is shown.

```python
h = requests.get("http://localhost:8000/health").json()
st.success("Backend online ✅")
```

### 8.3 Image Upload

The file uploader accepts PNG, JPG, and BMP files. After uploading, the image is displayed as a preview.

### 8.4 Prediction Flow

When the user clicks **🚀 Compare models**:

1. The uploaded file is sent to `POST /predict` as a multipart file upload.
2. The JSON response is parsed.
3. Results are shown in two side-by-side columns using `st.metric()` widgets.
4. An **agreement indicator** shows whether both models predicted the same digit (green ✅) or different digits (yellow ⚠️).

### 8.5 Probability Chart

A matplotlib **grouped bar chart** visualises the probability each model assigned to each of the 10 digit classes (0–9). The two models are shown side-by-side in different colours (blue for NumPy, orange for Keras), making it easy to see where they differ.

```python
ax.bar(x - width/2, np_probs, width, label="NumPy CNN",    color="#4C72B0")
ax.bar(x + width/2, k_probs,  width, label="Keras LeNet-5", color="#DD8452")
```

### 8.6 Overall Accuracy

Clicking **📊 Compute accuracy** sends a request to `GET /metrics`. The backend evaluates both models on the full 10,000-image MNIST test set and returns accuracy. This takes about a minute due to the Keras model running 10K predictions.

---

## 9. End-to-End Walkthrough: What Happens When You Upload an Image

Here is exactly what happens, step by step, when you upload a digit image and click "Compare models":

### Step 1: Upload

You select an image file through the Streamlit file uploader widget. The file is held in browser memory.

### Step 2: Send to Backend

Streamlit makes an HTTP POST request to `http://localhost:8000/predict` with the image as a multipart form file attachment.

### Step 3: Receive and Validate

FastAPI receives the uploaded file. The backend reads the raw bytes and tries to open them as an image using Pillow. If the file is not a valid image, it returns HTTP 400.

### Step 4: Preprocess for Keras

The image is converted to grayscale, resized to 32×32, normalised to 0–1, inverted if needed, and reshaped to `(1, 32, 32, 1)`.

### Step 5: Keras Inference

The preprocessed array is passed to `keras_model.predict()`. The Keras LeNet-5 runs its convolutional layers, pooling layers, and dense layers, producing 10 output probabilities. The class with the highest probability is the prediction.

### Step 6: Preprocess for NumPy

The same original image is converted to grayscale, resized to 28×28 (different size!), normalised, inverted if needed, and reshaped to `(1, 28, 28, 1)`.

### Step 7: NumPy Inference

The preprocessed array is flattened to 784 values and passed through the three-layer forward pass using the saved weight matrices. After the final softmax, the result is 10 probabilities.

### Step 8: Build Response

The backend packages both results into a JSON object:
- Predicted digit for each model
- Confidence (probability of the predicted class)
- Full 10-class probability distribution

### Step 9: Display Results

Streamlit receives the JSON and renders:
- Two metric cards (one per model) with predicted digit and confidence.
- A green/yellow banner indicating whether the models agree.
- A grouped bar chart comparing the probability distributions.

---

## 10. Technologies Used

| Technology | Role | Why it is used |
|---|---|---|
| **Python** | Programming language | All files are Python. |
| **NumPy** | Numerical computing | The NumPy model is built entirely with NumPy arrays and matrix operations. Also used for image arrays everywhere. |
| **TensorFlow / Keras** | Deep learning framework | Used to define, train, save, and load the LeNet-5 model. Also used to download MNIST data. |
| **Pickle** | Serialisation | Saves the NumPy model's weight dictionaries to disk. |
| **FastAPI** | Web framework (backend) | Provides the REST API that accepts image uploads and returns predictions. |
| **Uvicorn** | ASGI server | Runs the FastAPI application. |
| **Streamlit** | Web framework (frontend) | Provides the interactive dashboard — file uploader, buttons, columns, metrics, charts. |
| **Pillow (PIL)** | Image processing | Opens uploaded images, converts to grayscale, resizes. |
| **Matplotlib** | Plotting | Renders the probability comparison bar chart in the Streamlit UI. |
| **Requests** | HTTP client | Used by Streamlit to send requests to the FastAPI backend. |
| **python-multipart** | File upload parsing | Required by FastAPI to handle multipart form data (file uploads). |

---

## 11. How to Run

### Prerequisites

```bash
pip install tensorflow numpy pillow fastapi uvicorn streamlit requests python-multipart matplotlib
```

### Step 1 — Train the Models (one-time)

```bash
cd mnist_arena
python train_keras_model.py    # produces cnn.keras (~98% accuracy)
python train_numpy_model.py    # produces numpy.pkl  (~90% accuracy)
```

### Step 2 — Start the Backend

```bash
uvicorn backend:app --port 8000
```

You should see:
```
Keras model loaded.
NumPy model params loaded.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 3 — Start the Frontend (new terminal)

```bash
streamlit run frontend.py
```

### Step 4 — Use the App

1. Open **http://localhost:8501** in your browser.
2. Upload a handwritten digit image.
3. Click **🚀 Compare models**.
4. See results, confidence, and probability charts.
5. Optionally click **📊 Compute accuracy** for full test-set evaluation.

> [!IMPORTANT]
> Both the backend (port 8000) and frontend (port 8501) must be running simultaneously. The frontend talks to the backend over HTTP — if the backend is not running, the sidebar will show "Backend offline ❌".

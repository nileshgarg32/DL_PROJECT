# MNIST Model Arena

Compare a **NumPy FC-NN** and a **Keras LeNet-5** on handwritten digit images.

## Project layout

```
mnist_arena/
├── backend.py            ← FastAPI backend (inference + metrics)
├── frontend.py           ← Streamlit frontend
├── train_keras_model.py  ← trains & saves cnn.keras
├── train_numpy_model.py  ← trains & saves numpy.pkl
└── README.md
```

## Setup

```bash
pip install tensorflow numpy pillow fastapi uvicorn streamlit requests python-multipart
```

## Quick start

### 1 — Train the models (one-time)
```bash
cd mnist_arena
python train_keras_model.py   # → cnn.keras
python train_numpy_model.py   # → numpy.pkl
```

### 2 — Start the backend
```bash
uvicorn backend:app --reload --port 8000
```

### 3 — Start the frontend (new terminal)
```bash
streamlit run frontend.py
```

Then open **http://localhost:8501** in your browser.

## Usage

1. Upload any handwritten digit image (PNG / JPG).
2. Click **Compare models**.
3. See predictions, confidence, and a side-by-side probability chart.
4. Optionally click **Compute accuracy** to evaluate both models on the full MNIST test set.

## Notes

- The NumPy model is a simple 3-layer FC network (784 → 128 → 64 → 10).  
  The backend's `numpy_inference()` automatically detects `"type": "fc"` in the pickle and uses the FC forward pass.
- The Keras model is a LeNet-5 that expects 32×32 input (28×28 images are padded at preprocessing time).
- If you bring your own `cnn.keras` / `numpy.pkl`, make sure the weight keys match what `backend.py` expects.

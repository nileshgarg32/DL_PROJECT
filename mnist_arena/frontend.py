"""
Streamlit frontend — upload a digit image and compare NumPy CNN vs Keras LeNet-5.
"""
import requests
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

BACKEND = "http://localhost:8000"

st.set_page_config(page_title="MNIST Model Arena", layout="centered")
st.title("🔢 MNIST Model Arena")
st.caption("Compare a NumPy CNN vs a Keras LeNet-5 on handwritten digit images.")

# ── Sidebar: health check ────────────────────────────────────────────────────
with st.sidebar:
    st.header("Backend status")
    try:
        h = requests.get(f"{BACKEND}/health", timeout=3).json()
        st.success("Backend online ✅")
        st.write(f"Keras loaded: {h.get('keras_loaded')}")
        st.write(f"NumPy loaded: {h.get('numpy_loaded')}")
    except Exception:
        st.error("Backend offline ❌  —  start backend.py first.")

# ── Image upload ─────────────────────────────────────────────────────────────
st.subheader("Upload a handwritten digit image")
uploaded = st.file_uploader("PNG / JPG / BMP", type=["png", "jpg", "jpeg", "bmp"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded image", width=200)

    if st.button("🚀 Compare models"):
        with st.spinner("Running inference…"):
            uploaded.seek(0)
            try:
                resp = requests.post(
                    f"{BACKEND}/predict",
                    files={"file": (uploaded.name, uploaded, uploaded.type)},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the backend. Is it running?")
                st.stop()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()

        numpy_res = data.get("numpy", {})
        keras_res = data.get("keras", {})

        # ── Result cards ─────────────────────────────────────────────────────
        st.subheader("Results")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### NumPy CNN")
            if "error" in numpy_res:
                st.error(numpy_res["error"])
            else:
                st.metric("Predicted digit", numpy_res["prediction"])
                st.metric("Confidence", f"{numpy_res['confidence']*100:.1f}%")

        with col2:
            st.markdown("### Keras LeNet-5")
            if "error" in keras_res:
                st.error(keras_res["error"])
            else:
                st.metric("Predicted digit", keras_res["prediction"])
                st.metric("Confidence", f"{keras_res['confidence']*100:.1f}%")

        # ── Agreement indicator ───────────────────────────────────────────────
        np_pred = numpy_res.get("prediction")
        k_pred  = keras_res.get("prediction")
        if np_pred is not None and k_pred is not None:
            if np_pred == k_pred:
                st.success(f"✅ Both models agree — digit **{np_pred}**")
            else:
                st.warning(f"⚠️ Models disagree: NumPy says **{np_pred}**, Keras says **{k_pred}**")

        # ── Probability chart ─────────────────────────────────────────────────
        np_probs = numpy_res.get("probabilities")
        k_probs  = keras_res.get("probabilities")
        if np_probs or k_probs:
            st.subheader("Class probability comparison")
            digits = list(range(10))
            fig, ax = plt.subplots(figsize=(9, 3))
            x = np.arange(10)
            width = 0.35
            if np_probs:
                ax.bar(x - width/2, np_probs, width, label="NumPy CNN", color="#4C72B0")
            if k_probs:
                ax.bar(x + width/2, k_probs,  width, label="Keras LeNet-5", color="#DD8452")
            ax.set_xticks(x)
            ax.set_xticklabels(digits)
            ax.set_xlabel("Digit class")
            ax.set_ylabel("Probability")
            ax.set_ylim(0, 1)
            ax.legend()
            st.pyplot(fig)

# ── Overall accuracy ──────────────────────────────────────────────────────────
st.divider()
st.subheader("Overall test-set accuracy")
st.caption("Evaluates both models on the full MNIST test set (10 000 images). Takes ~1 min.")

if st.button("📊 Compute accuracy"):
    with st.spinner("Evaluating on MNIST test set…"):
        try:
            m = requests.get(f"{BACKEND}/metrics", timeout=300).json()
            c1, c2 = st.columns(2)
            c1.metric("NumPy CNN accuracy",   f"{m.get('numpy_accuracy', 'N/A') * 100:.2f}%" if 'numpy_accuracy' in m else "N/A")
            c2.metric("Keras LeNet-5 accuracy", f"{m.get('keras_accuracy', 'N/A') * 100:.2f}%" if 'keras_accuracy' in m else "N/A")
        except Exception as e:
            st.error(f"Could not fetch metrics: {e}")

"""Streamlit interface for the trained MNIST digit classifier."""
from pathlib import Path

import streamlit as st
from PIL import Image

from model_loader import load_or_train_model
from preprocessing import preprocess_image

MODEL_PATH = Path(__file__).with_name("mnist_digit_classifier.pkl")

st.set_page_config(page_title="MNIST Digit Classifier", page_icon="✍️", layout="centered")
st.title("MNIST Handwritten Digit Recognition")
st.write("Upload one clear handwritten digit. The app converts it to grayscale, checks its background, resizes it to 28 × 28 pixels, and scales the pixels to 0–1.")
st.caption("The model expects a black background with a light digit, like MNIST. A light page with dark handwriting is inverted automatically when the image border indicates a light background.")

@st.cache_resource
def load_model():
    return load_or_train_model(MODEL_PATH)

upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"] )
if upload is not None:
    try:
        image = Image.open(upload).convert("RGB")
        features, processed = preprocess_image(image)
        left, right = st.columns(2)
        with left:
            st.subheader("Uploaded image")
            st.image(image, use_container_width=True)
        with right:
            st.subheader("Model input (28 × 28)")
            st.image(processed, clamp=True, use_container_width=True)
            st.caption("Black background and light strokes")
        with st.spinner("Preparing the MNIST classifier on first launch…"):
            model = load_model()
        prediction = int(model.predict(features)[0])
        st.success(f"Predicted digit: **{prediction}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            st.caption(f"Model probability for this class: {probabilities[prediction]:.1%}")
    except Exception as error:
        st.error(f"Could not process this image: {error}")

st.divider()
st.caption("This classroom demo works best with one centered digit on a plain background. A full-page photo, shadows, or unusual handwriting can reduce accuracy.")

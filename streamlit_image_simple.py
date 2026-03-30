"""Minimal Streamlit UI: upload an image, predict with your saved Keras model (see image.ipynb)."""
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

st.title("Image classifier")

dataset_dir = st.text_input("Dataset folder (for class names)", "dataset")
model_path = st.text_input("Saved model path", "my_cnn.keras")
up = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

p = Path(dataset_dir)
classes = sorted([d.name for d in p.iterdir() if d.is_dir()]) if p.is_dir() else []
st.caption("Classes: " + (", ".join(classes) if classes else "(folder missing)"))

if up and Path(model_path).is_file() and classes:
    model = tf.keras.models.load_model(model_path)
    img = tf.keras.utils.load_img(up, target_size=(224, 224))
    arr = tf.keras.utils.img_to_array(img)
    pred = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    i = int(np.argmax(pred))
    st.image(img, caption="224×224")
    st.write("Prediction:", classes[i], f"({pred[i]:.2f})")
elif up:
    st.warning("Need a valid model file and dataset folder with class subfolders.")

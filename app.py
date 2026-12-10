from pathlib import Path
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "bone_fracture_model.keras"
CLASSES_PATH = ROOT / "models" / "class_names.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="AI Bone Fracture Classifier", page_icon="🦴")
st.title("🦴 AI-Based Bone Fracture Classification")
st.write("Upload an X-ray image to see the model's predicted fracture category.")

if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.error("Trained model not found. Run `python train.py` after preparing the dataset.")
    st.stop()

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text())
    return model, classes

model, class_names = load_artifacts()
uploaded = st.file_uploader("Choose an X-ray image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)
    resized = image.resize(IMG_SIZE)
    array = np.asarray(resized, dtype=np.float32)
    prediction = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    index = int(np.argmax(prediction))
    st.subheader(f"Predicted category: {class_names[index]}")
    st.metric("Model confidence", f"{prediction[index] * 100:.1f}%")
    st.write("Class probabilities")
    for name, score in sorted(zip(class_names, prediction), key=lambda x: x[1], reverse=True):
        st.write(f"{name}: {score * 100:.1f}%")
    st.warning("Educational demonstration only. This model is not a medical device and must not be used for diagnosis or treatment decisions.")

"""Streamlit demo: upload an MRI image, see the model's prediction."""
import streamlit as st
from PIL import Image

from braintumor.predict import load_model, predict_image

st.set_page_config(page_title="Brain Tumor Detection", page_icon=":brain:")
st.title("Brain Tumor Detection")
st.warning("Educational project. Not a medical device and not a diagnosis. Always consult a doctor.")


@st.cache_resource
def get_model():
    return load_model("models")


try:
    model, class_names = get_model()
except Exception:
    st.error("No trained model found in ./models. Run `python -m braintumor.train` first.")
    st.stop()

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file)
    st.image(img, caption="Uploaded image", width=320)
    probs = predict_image(model, class_names, img)
    best = max(probs, key=probs.get)
    st.subheader(f"Prediction: {best} ({probs[best]:.1%})")
    st.bar_chart(probs)

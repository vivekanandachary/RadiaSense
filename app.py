# Streamlit app for RadiaSense
# Run with: streamlit run app.py

import numpy as np
import streamlit as st
from PIL import Image

import train
from train import train_model, predict, make_heatmap, overlay, load_image, fake_xray

st.set_page_config(page_title="RadiaSense", page_icon="🩻")
st.title("🩻 RadiaSense")
st.write("X-ray screening demo with a heatmap showing which area affected the result")
st.warning("This is a student project, not a medical device. Do not use it to "
           "make any health decision.")


@st.cache_resource
def load_model():
    return train_model()


with st.spinner("Training model, please wait..."):
    data = load_model()

r = data["results"]
if data["fake_data"]:
    st.info("The model was trained on computer generated images, not real X-rays.")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{r['accuracy'] * 100:.1f}%")
col2.metric("Abnormal found", f"{r['recall'] * 100:.1f}%")
col3.metric("False alarms", r["false_alarms"])
st.write("Model used:", data["name"])

st.subheader("Try an image")
file = st.file_uploader("Upload an X-ray (jpg or png)", type=["jpg", "jpeg", "png"])
sample = st.button("Or generate a sample image")

img_array = None
if file is not None:
    img_array = load_image(Image.open(file))
elif sample:
    rng = np.random.default_rng()
    img_array = fake_xray(bool(rng.integers(0, 2)), rng)

if img_array is not None:
    prob = predict(data, img_array)
    heat = make_heatmap(data, img_array)

    left, right = st.columns(2)
    left.image(Image.fromarray((img_array * 255).astype(np.uint8)).resize((320, 320)),
               caption="Image used by the model")
    right.image(overlay(img_array, heat), caption="Red = most important area")

    st.metric("Chance of abnormal", f"{prob * 100:.0f}%")
    if prob >= 0.5:
        st.error("Looks abnormal. Needs a doctor to check.")
    else:
        st.success("Looks normal.")

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications import mobilenet_v2
from transformers import pipeline

st.set_page_config(page_title="Uzair Arya Cotton & Wheat", page_icon="🌾")

WHEAT = ["a wheat plant", "wheat ears in a field", "a wheat leaf"]
COTTON = ["a cotton plant", "a cotton boll", "a cotton leaf"]
GROUPS = {
    "HUMAN": ["a person", "a man", "a woman", "a human face"],
    "ANIMAL": ["an animal", "a dog", "a cat", "a bird"],
    "INSECT": ["an insect close up"],
    "MACHINE / VEHICLE": ["an airplane", "a car", "a motorcycle",
                          "a tractor", "a machine"],
    "OTHER PLANT": ["a maize cob", "a maize plant", "a rice plant",
                    "sugarcane", "a turnip plant", "a radish plant",
                    "a spinach plant", "a beet or chard plant",
                    "a mustard plant", "a potato plant", "a tomato plant",
                    "weeds and herbs", "a shrub with berries", "a tree",
                    "a flower", "fruit"],
    "OBJECT": ["a helmet", "cloth or clothes", "a document or screenshot",
               "a household object", "a mobile phone", "a building"]}
OTHERS = [x for labels in GROUPS.values() for x in labels]
NOTE = "This model supports only wheat and cotton plants."
CONFUSED = ("I AM CONFUSED. I cannot tell if it is healthy or unhealthy. "
            "Please upload a closer and clearer photo.")
BOLL_OK = ["a healthy cotton boll with clean white fibre",
           "a fluffy white open cotton boll"]
BOLL_BAD = ["a rotten cotton boll", "a cotton boll with worms or insects",
            "a black or stained damaged cotton boll"]
LEAF = ["a cotton leaf", "a cotton plant with only leaves"]

@st.cache_resource
def load():
    base = mobilenet_v2.MobileNetV2(
        input_shape=(160, 160, 3), include_top=False,
        weights="imagenet", pooling="avg")
    models = {"Wheat": tf.keras.models.load_model(
                  "Wheat_model.keras", compile=False),
              "Cotton": tf.keras.models.load_model(
                  "Cotton_model.keras", compile=False)}
    clip = pipeline("zero-shot-image-classification",
                    model="openai/clip-vit-base-patch32")
    return base, models, clip

def pixels(image):
    image = image.convert("RGB").resize((160, 160))
    return np.asarray(image, dtype="float32") / 127.5 - 1

def check_boll(clip, image):
    out = clip(image, candidate_labels=BOLL_OK + BOLL_BAD + LEAF,
               hypothesis_template="a photo of {}")
    s = {r["label"]: r["score"] for r in out}
    good = max(s[k] for k in BOLL_OK)
    bad = max(s[k] for k in BOLL_BAD)
    leaf = max(s[k] for k in LEAF)
    if leaf >= max(good, bad):
        return None
    if max(good, bad) / (good + bad) < 0.7:
        return "warning", "Plant: Cotton (boll). " + CONFUSED
    if good > bad:
        return "success", "Plant: Cotton (boll). Status: HEALTHY"
    return "error", "Plant: Cotton (boll). Status: UNHEALTHY"

def analyze(image):
    base, models, clip = load()
    gray = np.asarray(image.convert("L"), dtype="float32")
    if gray.mean() < 25 or gray.std() < 12:
        return "warning", "This photo is not supported. " + NOTE
    out = clip(image, candidate_labels=WHEAT + COTTON + OTHERS,
               hypothesis_template="a photo of {}")
    s = {r["label"]: r["score"] for r in out}
    wheat = sum(s[k] for k in WHEAT)
    cotton = sum(s[k] for k in COTTON)
    if max(wheat, cotton) < 0.6:
        totals = {n: sum(s[k] for k in labels)
                  for n, labels in GROUPS.items()}
        kind = max(totals, key=totals.get)
        if totals[kind] >= 0.5:
            return "info", (f"Status: {kind}. This is not a wheat or "
                            "cotton plant. " + NOTE)
        return "warning", "I AM CONFUSED. Please upload a clear photo."
    plant = "Wheat" if wheat > cotton else "Cotton"
    if plant == "Cotton":
        boll = check_boll(clip, image)
        if boll:
            return boll
    f = base.predict(pixels(image)[None], verbose=0)
    sick = float(models[plant].predict(f, verbose=0)[0][1])
    if 0.3 < sick < 0.7:
        return "warning", f"Plant: {plant}. " + CONFUSED
    if sick >= 0.5:
        return "error", (f"Plant: {plant}. Status: UNHEALTHY "
                         f"(disease chance {sick * 100:.1f}%)")
    return "success", (f"Plant: {plant}. Status: HEALTHY "
                       f"(disease chance {sick * 100:.1f}%)")

st.markdown("<h1 style='text-align:center'>🌾🌿 Uzair Arya 🌿🌾</h1>"
            "<h3 style='text-align:center'>Cotton & Wheat Health "
            "Dashboard</h3>", unsafe_allow_html=True)
st.write(NOTE)
file = st.file_uploader("Upload photo", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file).convert("RGB")
    st.image(image)
    with st.spinner("Checking..."):
        kind, text = analyze(image)
    getattr(st, kind)(text)
st.caption("AI results can be wrong. Confirm with an expert.")

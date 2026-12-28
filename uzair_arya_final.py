import os, random, io, base64
import numpy as np
import kagglehub
import tensorflow as tf
import gradio as gr
from PIL import Image, ImageFile
from sklearn.metrics import classification_report
from tensorflow.keras.applications import mobilenet_v2
from transformers import pipeline

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(42)
tf.keras.utils.set_random_seed(42)
gr.close_all()
SKIP = ["maize", "corn", "rice", "sugarcane", "redrot", "red rot",
        "tungro", "leaf smut", "common rust", "gray leaf",
        "brownspot", "brown spot", "thirps"]

def group(name):
    n = name.lower().replace("_", " ").replace("-", " ")
    if any(w in n for w in SKIP):
        return None
    if "cotton" in n:
        return "Cotton", 0 if "healthy" in n else 1
    if "wheat" in n:
        return "Wheat", 0 if "healthy" in n else 1
    if "leaf curl" in n:
        return "Cotton", 1
    if "flag smut" in n:
        return "Wheat", 1
    return None

print("STEP 1: Downloading data")
data_path = kagglehub.dataset_download(
    "jawadali1045/20k-multi-class-crop-disease-images")
files = {"Wheat": [[], []], "Cotton": [[], []]}
for folder, _, names in sorted(os.walk(data_path)):
    g = group(os.path.basename(folder))
    if g is None:
        continue
    for n in sorted(names):
        if n.lower().endswith((".jpg", ".jpeg", ".png")):
            files[g[0]][g[1]].append(os.path.join(folder, n))

def pixels(image):
    image = image.convert("RGB").resize((160, 160))
    return np.asarray(image, dtype="float32") / 127.5 - 1

base = mobilenet_v2.MobileNetV2(
    input_shape=(160, 160, 3), include_top=False,
    weights="imagenet", pooling="avg")

def train(crop):
    print("STEP 2: Training", crop)
    images, labels = [], []
    for label in [0, 1]:
        paths = files[crop][label]
        random.shuffle(paths)
        for p in paths[:600]:
            try:
                images.append(pixels(Image.open(p)))
                labels.append(label)
            except Exception:
                pass
    order = np.random.permutation(len(labels))
    F = base.predict(np.stack(images)[order], batch_size=64)
    y = np.array(labels)[order]
    cut = int(0.8 * len(y))
    model = tf.keras.Sequential([
        tf.keras.layers.Input((1280,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(2, activation="softmax")])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    counts = np.bincount(y[:cut], minlength=2)
    weights = {i: float(cut / (2 * c)) for i, c in enumerate(counts)}
    model.fit(F[:cut], y[:cut], epochs=25, class_weight=weights, verbose=0)
    pred = model.predict(F[cut:], verbose=0).argmax(axis=1)
    print("TEST REPORT:", crop)
    print(classification_report(y[cut:], pred,
                                target_names=["Healthy", "Unhealthy"]))
    model.save(crop + "_model.keras")
    return model

models = {"Wheat": train("Wheat"), "Cotton": train("Cotton")}

print("STEP 3: Loading plant checker")
clip = pipeline("zero-shot-image-classification",
                model="openai/clip-vit-base-patch32")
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
OTHERS = [label for labels in GROUPS.values() for label in labels]
NOTE = "This model supports only wheat and cotton plants."
CONFUSED = ("I AM CONFUSED. I cannot tell if it is healthy or unhealthy."
            "\nPlease upload a closer and clearer photo.")
BOLL_OK = ["a healthy cotton boll with clean white fibre",
           "a fluffy white open cotton boll"]
BOLL_BAD = ["a rotten cotton boll", "a cotton boll with worms or insects",
            "a black or stained damaged cotton boll"]
LEAF = ["a cotton leaf", "a cotton plant with only leaves"]

def check_boll(image):
    out = clip(image, candidate_labels=BOLL_OK + BOLL_BAD + LEAF,
               hypothesis_template="a photo of {}")
    s = {r["label"]: r["score"] for r in out}
    good = max(s[k] for k in BOLL_OK)
    bad = max(s[k] for k in BOLL_BAD)
    leaf = max(s[k] for k in LEAF)
    if leaf >= max(good, bad):
        return None
    if max(good, bad) / (good + bad) < 0.7:
        return "Plant: Cotton (boll)\n" + CONFUSED
    status = "HEALTHY" if good > bad else "UNHEALTHY"
    return f"Plant: Cotton (boll)\nStatus: {status}"

def analyze(image):
    if image is None:
        return "Please upload a photo."
    image = image.convert("RGB")
    gray = np.asarray(image.convert("L"), dtype="float32")
    if gray.mean() < 25 or gray.std() < 12:
        return "This photo is not supported.\n" + NOTE
    out = clip(image, candidate_labels=WHEAT + COTTON + OTHERS,
               hypothesis_template="a photo of {}")
    s = {r["label"]: r["score"] for r in out}
    wheat = sum(s[k] for k in WHEAT)
    cotton = sum(s[k] for k in COTTON)
    if max(wheat, cotton) < 0.6:
        totals = {name: sum(s[k] for k in labels)
                  for name, labels in GROUPS.items()}
        kind = max(totals, key=totals.get)
        if totals[kind] >= 0.5:
            return (f"Status: {kind}\nThis is not a wheat or cotton "
                    "plant.\n" + NOTE)
        return ("I AM CONFUSED. Please upload a clear photo.\n" + NOTE)
    plant = "Wheat" if wheat > cotton else "Cotton"
    if plant == "Cotton":
        boll = check_boll(image)
        if boll:
            return boll
    f = base.predict(pixels(image)[None], verbose=0)
    sick = float(models[plant].predict(f, verbose=0)[0][1])
    if 0.3 < sick < 0.7:
        return f"Plant: {plant}\n" + CONFUSED
    status = "UNHEALTHY" if sick >= 0.5 else "HEALTHY"
    return (f"Plant: {plant}\nStatus: {status}\n"
            f"Disease chance: {sick * 100:.1f}%")

def tag(crop):
    img = Image.open(files[crop][0][0]).convert("RGB").resize((150, 150))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    data = base64.b64encode(buf.getvalue()).decode()
    return (f'<img src="data:image/jpeg;base64,{data}" '
            'style="width:130px;height:130px;border-radius:50%">')

print("STEP 4: Creating public link")
with gr.Blocks(title="Uzair Arya Cotton & Wheat") as app:
    gr.HTML(
        '<div style="text-align:center">'
        '<div style="display:flex;justify-content:center;gap:16px">'
        + tag("Cotton") + tag("Wheat") +
        '</div><h1>Uzair Arya</h1>'
        '<h3>Cotton &amp; Wheat Health Dashboard</h3></div>')
    gr.Markdown(NOTE)
    photo = gr.Image(type="pil", label="Upload photo")
    button = gr.Button("Check Plant", variant="primary")
    result = gr.Textbox(label="Result", lines=5)
    button.click(analyze, photo, result)
    gr.Markdown("AI results can be wrong. Confirm with an expert.")

app.launch(share=True)
print("LINK:", app.share_url)

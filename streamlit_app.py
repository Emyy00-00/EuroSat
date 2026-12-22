import glob
import os

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import efficientnet_b0


# 1) load the trained model (only once)
@st.cache_resource
def load_model():
    checkpoint = torch.load("model.pth", map_location="cpu")
    class_names = checkpoint["classes"]

    model = efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names


model, class_names = load_model()

# 2) same preprocessing as in training
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def predict(image):
    if image is None:
        return None
    arr = np.array(image.convert("RGB").resize((64, 64)))
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
    x = (x - MEAN) / STD
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return {name: float(p) for name, p in zip(class_names, probs)}


# 3) the web page (edit this part to change the UI)
st.title("EuroSAT Land Use Classification")
st.write("Upload a Sentinel-2 satellite image patch to classify its land use. "
         "Model: fine-tuned EfficientNet-B0 (test accuracy 98.5%).")

uploaded = st.file_uploader("Satellite image", type=["jpg", "jpeg", "png"])
examples = sorted(glob.glob("examples/*.jpg"))
choice = None
if examples:
    choice = st.selectbox("Or try an example", examples, index=None,
                          format_func=lambda p: os.path.basename(p)[:-4])

source = uploaded or choice
if source:
    image = Image.open(source)
    st.image(image, width=256)
    probs = predict(image)
    top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    st.subheader(f"Prediction: {top3[0][0]}")
    for name, p in top3:
        st.progress(p, text=f"{name}: {p:.1%}")

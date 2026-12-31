from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

st.set_page_config(page_title="YOLOv8 Object Detector", layout="centered")
st.title("Multi-Class Object Detection")

DEFAULT_IMAGE = Path("picture of project/sink.jpg")


@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")


def detect_objects(img_rgb, model, conf_threshold=0.15):
    w, h = img_rgb.size
    resized = img_rgb.resize((640, max(1, int(h * 640 / max(1, w)))))
    arr = np.array(resized)

    results = model(arr, conf=conf_threshold, verbose=False)[0]
    output = resized.copy()
    draw = ImageDraw.Draw(output)

    for b in results.boxes:
        cls_name = model.names[int(b.cls[0])]
        conf = float(b.conf[0]) * 100
        x1, y1, x2, y2 = map(int, b.xyxy[0])

        if cls_name == "potted plant":
            display_name = "Plant"
            clr = (34, 139, 34)
        else:
            display_name = cls_name.capitalize()
            clr = (255, 180, 0)

        lbl = f"{display_name} ({conf:.0f}%)"
        draw.rectangle([x1, y1, x2, y2], outline=clr, width=2)
        draw.text((x1, max(4, y1 - 14)), lbl, fill=clr)

    return output, len(results.boxes)


model = load_model()
conf_value = st.slider("Confidence threshold", 0.05, 0.90, 0.15, 0.05)
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

img_rgb = None
source_label = ""

if uploaded is not None:
    img_rgb = Image.open(uploaded).convert("RGB")
    source_label = uploaded.name
elif DEFAULT_IMAGE.exists():
    img_rgb = Image.open(DEFAULT_IMAGE).convert("RGB")
    source_label = str(DEFAULT_IMAGE)

if img_rgb is not None:
    annotated, count = detect_objects(img_rgb, model, conf_value)
    st.image(annotated, caption=f"{source_label} — {count} detection(s)", use_container_width=True)
else:
    st.info("Upload an image to run detection.")

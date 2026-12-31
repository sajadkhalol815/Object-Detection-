from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="YOLOv8 Object Detector", layout="centered")
st.title("Multi-Class Object Detection")

DEFAULT_IMAGE = Path("picture of project/sink.jpg")


@st.cache_resource
def load_model():
    return YOLO("yolov8m.pt")


def detect_objects(img_bgr, model, conf_threshold=0.15):
    h, w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (640, int(h * 640 / w)))

    results = model(resized, conf=conf_threshold, verbose=False)[0]
    output = resized.copy()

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
        cv2.rectangle(output, (x1, y1), (x2, y2), clr, 2)
        cv2.putText(
            output, lbl, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, clr, 2
        )

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB), len(results.boxes)


model = load_model()
conf_value = st.slider("Confidence threshold", 0.05, 0.90, 0.15, 0.05)
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

img_bgr = None
source_label = ""

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    source_label = uploaded.name
elif DEFAULT_IMAGE.exists():
    img_bgr = cv2.imread(str(DEFAULT_IMAGE))
    source_label = str(DEFAULT_IMAGE)

if img_bgr is not None:
    annotated_rgb, count = detect_objects(img_bgr, model, conf_value)
    st.image(annotated_rgb, caption=f"{source_label} — {count} detection(s)", use_container_width=True)
else:
    st.info("Upload an image to run detection.")
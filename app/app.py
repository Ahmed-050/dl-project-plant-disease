import json
from pathlib import Path
import gradio as gr
import numpy as np
from PIL import Image
import onnxruntime as ort

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "mobilenetv3_large.onnx"
LABELS_PATH = APP_DIR / "labels.json"

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    LABELS = json.load(f)

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def predict(image: Image.Image):
    if image is None:
        return {}
    tensor = preprocess(image)
    logits = session.run(None, {input_name: tensor})[0][0]
    probs = softmax(logits)
    top_k = np.argsort(probs)[::-1][:5]
    return {LABELS[int(i)]: float(probs[int(i)]) for i in top_k}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Leaf Photo"),
    outputs=gr.Label(num_top_classes=5, label="Top Predictions"),
    title="PlantDoc Disease Classifier",
    description="MobileNetV3-Large ONNX deployment (27 classes, 65.68% test accuracy).",
)

if __name__ == "__main__":
    demo.launch()

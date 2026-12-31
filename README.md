ï»¿# PlantDoc Leaf Disease Classifier (MobileNetV3-Large ONNX + Gradio)

Interactive plant leaf disease classification app built on the PlantDoc dataset (27 classes) using MobileNetV3-Large exported to ONNX for CPU inference with Gradio.

- **Live Hugging Face Space:** TODO
- **Accuracy (test split used for validation):** 65.68%
- **ONNX Model Size:** 16.15 MB (app/mobilenetv3_large.onnx)
- **ONNX CPU Latency:** 4.34 ms

## Local Run
Place app/mobilenetv3_large.onnx alongside app/app.py and app/labels.json, then run:
.\.venv\Scripts\python.exe app\app.py

AI335L DEEP LEARNING LAB (BSAI) — WEEK 4 FINAL REPORT
PlantDoc Leaf Disease Classifier with ONNX Deployment and Grad-CAM Explainability
 
# PlantDoc Leaf Disease Classifier (MobileNetV3-Large ONNX + Gradio)

Interactive 27-class plant leaf disease classification app on PlantDoc with ONNX CPU inference and Grad-CAM explainability.

- **Live Hugging Face Space:** TODO
- **Accuracy (test split used for validation):** 65.68%
- **ONNX Model Size:** 16.15 MB (`app/mobilenetv3_large.onnx`)
- **ONNX CPU Latency:** 4.34 ms (sample Grad-CAM run ~962 ms; PyTorch–ONNX parity max diff ~9.54e-6)
- **Dataset & License:** PlantDoc (2,598 images, 13 species, 27 classes, CC-BY-4.0)

## Problem
Field leaf photos suffer from lighting shifts, shadows, and overlapping foliage, making lightweight deployment and visual error inspection essential.

## Method & Architecture
MobileNetV3-Large exported to ONNX for CPU inference, paired with PyTorch `gradcam.py` for `Auto (Top-1)` or target-class overlays.

## Local Run
Place `app/mobilenetv3_large.onnx` alongside `app/app.py` and `app/labels.json`, install dependencies, and run:

```bash
pip install -r requirements.txt
.\.venv\Scripts\python.exe app\app.py



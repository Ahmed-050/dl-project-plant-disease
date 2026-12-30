ï»¿# PlantDoc Leaf Disease Classifier (MobileNetV3-Large ONNX + Gradio)

Interactive plant leaf disease classification app built on the PlantDoc dataset (27 classes) using MobileNetV3-Large exported to ONNX for CPU inference with Gradio.

- **Live Hugging Face Space:** TODO
- **Accuracy (test split used for validation):** 65.68%
- **ONNX Model Size:** 16.15 MB (app/mobilenetv3_large.onnx)
- **ONNX CPU Latency:** 4.34 ms

## Local Run
Place app/mobilenetv3_large.onnx alongside app/app.py and app/labels.json, then run:
.\.venv\Scripts\python.exe app\app.py

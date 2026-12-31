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

# PlantDoc Leaf Disease Classifier (MobileNetV3-Large ONNX + Gradio)

Interactive 27-class plant leaf disease classification app built on the PlantDoc dataset using MobileNetV3-Large exported to ONNX for fast CPU inference, paired with Grad-CAM explainability in Gradio.

- **Live Hugging Face Space:** `[Insert Public Space URL]`
- **GitHub Repository:** https://github.com/Ahmed-050/dl-project-plant-disease
- **Release Tag:** `v1.0`

## Problem
Plant leaf disease classifiers trained on uniform-background lab images suffer sharp accuracy drops on real-world field photographs due to natural lighting shifts, shadows, and cluttered backgrounds. This project provides a lightweight, CPU-friendly web app with visual explainability so users can inspect model focus on affected leaf regions.

## Dataset
- **Name:** PlantDoc (Visual Plant Disease Classification Dataset)
- **Scale:** 2,598 real-world field images across 13 plant species and 27 closed-set classes (healthy leaves + leaf diseases)
- **License:** CC-BY-4.0
- **Sources:** [GitHub (pratikkayal/PlantDoc-Dataset)](https://github.com/pratikkayal/PlantDoc-Dataset) | [Kaggle Mirror](https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset)

## Method & Architecture
- **Model:** `mobilenetv3_large_100` (`app/mobilenetv3_large.pth`) exported to ONNX (`app/mobilenetv3_large.onnx`)
- **Preprocessing:** RGB conversion, resize to 224 × 224, scale to `[0, 1]`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Explainability:** On-demand PyTorch Grad-CAM (`app/gradcam.py`) hooking `conv_head` with `Auto (Top-1)` or target-class switching and adjustable overlay intensity

## Results
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Accuracy (test split used for validation)** | **65.68%** | 27-class closed-set PlantDoc baseline |
| **ONNX Model Size** | **16.15 MB** | `app/mobilenetv3_large.onnx` |
| **ONNX CPU Latency** | **4.34 ms** | CPUExecutionProvider (224 × 224) |
| **Grad-CAM Overhead** | **~962 ms** | On-demand PyTorch backward pass |
| **PyTorch–ONNX Parity** | **max_diff ≈ 9.54 × 10⁻⁶** | Verified numerical alignment |

## Repository Structure
```text
dl-project-plant-disease/
├── README.md
├── requirements.txt
├── docs/
│   ├── plantdoc_final_report.pdf
│   ├── similarity_report.pdf
│   └── presentation_slides.pdf
└── app/
    ├── app.py
    ├── gradcam.py
    ├── labels.json
    ├── mobilenetv3_large.onnx
    └── mobilenetv3_large.pth



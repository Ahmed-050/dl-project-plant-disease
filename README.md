# PlantDoc Leaf Disease Classifier with ONNX Deployment and Grad-CAM Explainability

**AI335L Deep Learning Lab (BSAI) – Week 4 Final Project**
NASTP Institute of Information Technology · Department of Artificial Intelligence · Section Fall-2024
Instructor: Sir Haseeb

**Live demo:** [Insert Public Hugging Face Space URL]

---

## Overview

A 27-class leaf disease classifier for real-world field photos, built on **MobileNetV3-Large**.
The model runs on CPU through **ONNX Runtime**, and an on-demand **Grad-CAM** module shows where the model looked.
Everything is wrapped in an interactive **Gradio** web app.

## Problem

- Models trained on clean lab photos lose accuracy on real field images (shadows, overlapping leaves, soil and stem clutter).
- Heavy vision architectures are hard to run on CPU or edge devices.
- A label alone does not show why the model chose it, which makes it hard to trust.

**Goal:** a compact, CPU-fast and explainable classifier for field images.

## Dataset

- **PlantDoc**: 2,598 real-world field images, 13 plant species, 27 classes (healthy and diseased leaves).
- **License:** CC-BY-4.0
- Sources: [GitHub mirror](https://github.com/pratikkayal/PlantDocDataset) · [Kaggle mirror](https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset)
- Example classes: `Apple leaf`, `Cherry leaf` (healthy); `Apple Scab Leaf`, `Tomato leaf late blight`, `Bell_pepper leaf spot` (diseased).

**Preprocessing** (identical for ONNX Runtime and Grad-CAM):
RGB conversion → bilinear resize to 224 × 224 → scale to [0, 1] → ImageNet normalization
(mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

## Method

| Part | Details |
|---|---|
| Classifier | `mobilenetv3_large_100` (`mobilenetv3_large.pth`) exported to `mobilenetv3_large.onnx` for CPU inference |
| Explainability | `gradcam.py` hooks the final convolutional feature layer (`conv_head`), computes class-specific gradients for **Auto (Top-1)** or a user-selected class, applies ReLU and min-max normalization, maps values with a jet colormap and blends by the intensity slider |
| Interface | `app.py` (Gradio): upload a leaf photo, see Top-5 probabilities, latency and the Grad-CAM overlay |

## Results

| Metric / Configuration | Recorded Value | Notes |
|---|---|---|
| Classification scope | 27 classes (closed-set) | Healthy plant varieties and leaf diseases |
| PlantDoc test accuracy | ~65.7% (baseline) | Reflects field clutter and class overlap |
| PyTorch–ONNX parity | max_diff ≈ 9.54 × 10⁻⁶ | Export is aligned; no drift |
| ONNX CPU latency | ~44.8 ms (sample run) | CPUExecutionProvider, 224 × 224 |
| Grad-CAM overhead | ~962 ms (sample run) | On-demand PyTorch backward pass |

**Example of a low-margin case:** on a damaged bell-pepper leaf, the model split between
*Tomato leaf late blight* (44.1%) and *Bell_pepper leaf spot* (32.0%), with *Tomato Early blight leaf* third (15.0%).
Switching the Grad-CAM target class lets you check whether attention follows the lesions or the background.

## App Features

- Upload a leaf photo
- Top-5 class probabilities and inference latency
- Optional Grad-CAM overlay
- Target class selector: **Auto (Top-1)** or any of the 27 classes
- Heatmap intensity slider

## Project Structure

```text
dl-project-plant-disease/
├── app/
│   ├── app.py                    # Gradio interface
│   ├── gradcam.py                # Grad-CAM explainability module
│   ├── labels.json               # Class names (27 classes)
│   ├── mobilenetv3_large.onnx    # ONNX model (CPU inference)
│   └── mobilenetv3_large.pth     # PyTorch weights (used by Grad-CAM)
├── requirements.txt
└── README.md
```

## Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Ahmed050/dl-project-plant-disease.git
cd dl-project-plant-disease

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the app
cd app
python app.py
```

Then open **http://127.0.0.1:7860** in your browser.

## Deploy on Hugging Face Spaces

1. Create a new public **Gradio** Space.
2. Upload `app.py`, `gradcam.py`, `labels.json`, `requirements.txt` and the model files
   (or pull the weights from Hugging Face Hub).
3. Open the live link once to check it loads before presenting.
4. Tag the GitHub repository as **v1.0**.

## Limitations

- **Closed set:** only 27 classes, with no out-of-distribution rejection.
- **Coarse heatmaps:** Grad-CAM maps are upsampled from a low resolution.
- **Low-margin ambiguity:** overlapping leaves, shadows and low contrast can confuse the model.
- **Data quality:** PlantDoc may contain label noise or near-duplicate images.

## Ethics and Societal Impact

- The tool is a **decision-support aid**, not a replacement for agronomists.
- Misclassification can cause unnecessary fungicide use or delayed treatment of an outbreak.
- Field uploads should avoid identifiable people or private property.
- No API keys or credentials are stored in this repository.

## Future Work

- Audit PlantDoc splits for label noise.
- Fine-tune the upper MobileNetV3 blocks, or use higher-resolution backbones (288–384 px), to push accuracy toward 75–80%.
- Add a low-margin ambiguity warning in the UI.
- Publish the final Hugging Face Space link and the v1.0 release.

## Team

| Member | Reg. ID | Contribution |
|---|---|---|
| Muhammad Ahmed | F2024AI050 | Project proposal, literature review, model training/evaluation, IEEE final report, GitHub release coordination |
| Muhammad Faizan | F2024AI004 | Dataset curation, PlantDoc preprocessing/augmentation pipeline, baseline experiment tracking |
| Muhammad Hamid | F2024AI005 | ONNX export, PyTorch-to-ONNX parity verification, CPU latency benchmarking, Grad-CAM integration |
| Areeb Nasir Sial | F2024AI037 | Gradio web UI design, Hugging Face Spaces deployment, demo video, presentation slides |

## References

1. Z. Salman, A. Muhammad, and D. Han, "Plant disease classification in the wild using vision transformers and mixture of experts," *Frontiers in Plant Science*, vol. 16, art. 1522985, Jun. 2025.
2. S. Potharaju *et al.*, "An explainable vision transformer model with transfer learning for accurate bean leaf disease classification," *Scientific Reports*, vol. 16, art. 10402, Feb. 2026.
3. K. Mookkandi *et al.*, "A robust lightweight vision transformer for classification of crop diseases," *AgriEngineering*, vol. 7, no. 8, art. 268, Aug. 2025.
4. S. M. M. R. Swapno *et al.*, "Explainable transformer framework for fast cotton leaf diagnostics and fabric defect detection," *iScience*, vol. 29, no. 2, art. 114411, Feb. 2026.
5. S. Duhan *et al.*, "Evaluation of lightweight and efficient deep learning models for plant disease classification," *Discover Internet of Things*, 2026.
6. M. S. S. S. V. Garapati, "Lightweight domain adaptation for plant disease detection," *Proc. IEEE ICETCI*, 2026.
7. S. N. Umar, R. Holker, and A. I. Abdullahi, "Plant ensemble model," *Cureus J. Comput. Sci.*, Sep. 2026.
8. W. Shafik *et al.*, "Lightweight vision transformer and ResNet-9 models for real-time plant disease detection and pest classification with SHAP explainability," *BMC Plant Biology*, vol. 26, no. 1, art. 838, Apr. 2026.
 
 
 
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




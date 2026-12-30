<<<<<<< HEAD
﻿# PlantDoc Leaf Disease Classifier (MobileNetV3-Large ONNX + Gradio)

Interactive plant leaf disease classification app built on the PlantDoc dataset (27 classes) using MobileNetV3-Large exported to ONNX for CPU inference with Gradio.

- **Live Hugging Face Space:** TODO
- **Accuracy (test split used for validation):** 65.68%
- **ONNX Model Size:** 16.15 MB (app/mobilenetv3_large.onnx)
- **ONNX CPU Latency:** 4.34 ms

## Local Run
Place app/mobilenetv3_large.onnx alongside app/app.py and app/labels.json, then run:
.\.venv\Scripts\python.exe app\app.py
=======
# Lightweight Vision Transformer for Plant Disease Classification with Grad-CAM Explainability on Field/Real-World Images

##  Project Overview
Plant leaf disease classifiers trained on uniform-background lab images suffer sharp accuracy drops on real-world field photographsdue to natural lighting variations,shadows, and cluttered backgrounds. At the same time, heavy Vision Transformer architectures demand high compute and memory for deployment, while unverified predictions leave users unable to tell whether a model focuses on actual leaf symptoms or background noise. 

This project develops and evaluates a **lightweight Vision Transformer** for multi-class plant disease classification on real-world field images from the **PlantDoc** dataset while using **Grad-CAM heatmaps** to inspect model focus on affected leaf regions.

---

##  Team & Academic Information
* **Institution:** NASTP Institute of Information Technology — Department of Artificial Intelligence (BS Artificial Intelligence)
* **Course:** AI335L - Deep Learning Lab (Section: Fall - 2024)
* **Submitted To:** Sir Haseeb
* **Repository:** [github.com/Ahmed-050/dl-project-plant-disease](https://github.com/Ahmed-050/dl-project-plant-disease)

| Team Member | Roll Number |
| :--- | :--- |
| **Muhammad Ahmed** | `F2024A1050` |
| **Muhammad Faizan** | `F2024A1004` |
| **Muhammad Hamid** | `F2024A1005` |
| **Areeb Nasir Sial** | `F2024A1037` |

---

## Measurable Objectives
1. **Field Classification Accuracy & Macro F1:** Fine-tune a lightweight Vision Transformer (such as MobileViT, TinyViT, or DeiT-Tiny) on the PlantDoc dataset (2,598 real-world field images across 13 plant species and 27 classes) using a fixed train/validation/test split and data augmentation, reporting Top-1 Accuracy and Macro F1-score alongside a lightweight baseline model (such as MobileNetV2).
2. **Model Compactness & Inference Speed:** Measure total parameter count, saved checkpoint size (MB), and average per-image inference latency (ms) in Google Colab or Kaggle to verify low deployment overhead.
3. **Grad-CAM Visual Verification & Web Demo:** Generate Grad-CAM heatmap overlays across correctly and misclassified test samples to check whether attention aligns with visible leaf lesions rather than background clutter, and deploy a working web app that outputs the predicted class, confidence score, and Grad-CAM overlay.

---

## Literature Review (2025–2026)

| Ref | Study & Year | Model / Approach | Dataset(s) | Key Findings / Metrics | Limitation / Research Gap |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **[1]** | Salman et al. (2025) | ViT + Mixture of Experts (MoE) on wild leaf images | PlantVillage, PlantDoc | +20% gain over standard ViT; 68% cross-domain lab-to-field accuracy | Adds MoE routing overhead; no Grad-CAM visual heatmaps on field lesions |
| **[2]** | Potharaju et al. (2026) | Fine-tuned ViT-B/16 with Grad-CAM++ | Field-captured bean leaf dataset | 97.52% validation accuracy with visual lesion localization | Uses heavy ViT-B/16 (~86M params) and a single crop species |
| **[3]** | Mookkandi et al. (2025) | Lightweight MaxViT + CBAM/SE (~814.7K params) | Paddy & wheat crop disease datasets | 98.47% (paddy) and 92.8% (wheat) accuracy under noise | Tested on only two crops; lacks Grad-CAM heatmaps and PlantDoc testing |
| **[4]** | Swapno et al. (2026) | Hybrid CNN + lightweight ViT self-attention & XAI | CottonLeafNet, SAR-CLD | >99.9% validation accuracy with lightweight web interface | Focused on cotton leaves and fabric rather than multi-crop field datasets |
| **[5]** | Duhan et al. (2026) | Benchmark of 5 lightweight models (incl. MobileNetV2) | PlantDoc, Mango, Soybean | 89.86% accuracy on augmented PlantDoc with MobileNetV2 | Evaluates lightweight CNN/YOLO models only; no lightweight ViT or Grad-CAM |
| **[6]** | Garapati (2026) | Sub-5M parameter domain adaptation study | PlantVillage to PlantDoc transfer | Examines lightweight model transfer from lab to field images | Focuses on transfer metrics without Grad-CAM visual error analysis |
| **[7]** | Umar et al. (2026) | CNN + Transformer ensemble with augmentations | PlantVillage, PlantDoc | Evaluates ensemble classification across lab and field sets | Multi-model ensembles raise memory and inference cost vs. single lightweight ViT |
| **[8]** | Shafik et al. (2026) | Lightweight ViT & ResNet-9 with SHAP explainability | Plant disease & pest dataset | 97.4% accuracy, 95.7% F1-score, and real-time inference | Uses SHAP rather than Grad-CAM spatial heatmaps and lacks PlantDoc field testing |

---

## Dataset & Benchmark Baselines

### PlantDoc Dataset
* **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
* **Scale:** 2,598 real-world outdoor leaf images across 13 plant species and 27 classes with natural lighting and background clutter.
* **Sources:** [Official GitHub Repository](https://github.com/pratikkayal/PlantDoc-Dataset) | [Kaggle Mirror](https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset)

### Benchmark Baselines
* **Singh et al. (2020) — Original PlantDoc Benchmark:** 29.73% accuracy (`F1: 0.28`) on uncropped PlantDoc and 70.53% accuracy (`F1: 0.70`) on cropped PlantDoc with InceptionResNetV2.
* **Duhan et al. (2026) — Lightweight Reference:** 89.86% accuracy on augmented PlantDoc with MobileNetV2 (99.59% on Mango; 96.49% on Soybean with MobileNetV3Small).
* **Salman et al. (2025) & Potharaju et al. (2026) — Transformer Context:** +20% gain over standard ViT (68% lab-to-field transfer on PlantDoc) and 97.52% validation accuracy using Grad-CAM++ on field bean leaves.
* **Planned Comparison:** Benchmark a compact Vision Transformer and a lightweight baseline on the same PlantDoc split using Top-1 Accuracy, Macro F1-score, parameter count / checkpoint size (MB), per-image inference latency, and Grad-CAM visual inspection.

---

## Tech Stack & 4-Week Execution Plan
* **Compute & Libraries:** Google Colab / Kaggle Notebooks (GPU), Python, PyTorch, `timm`, Grad-CAM visualization utilities.

- [x] **Week 1:** Finalize the 2-page proposal, verify PlantDoc loading, and set up the GitHub repository.
- [ ] **Week 2:** Build data loaders and field augmentations; train a lightweight baseline classifier and record Top-1 Accuracy, Macro F1-score, parameter count, model size (MB), and inference latency.
- [ ] **Week 3:** Fine-tune a lightweight Vision Transformer on the same PlantDoc split; compare accuracy and efficiency against the baseline; generate Grad-CAM heatmaps on test predictions.
- [ ] **Week 4:** Build a web interface for uploading a leaf image to view disease prediction, confidence score, and Grad-CAM heatmap; complete presentation slides, report, and final demo.

---

## IEEE References
1. Z. Salman, A. Muhammad, and D. Han, "Plant disease classification in the wild using vision transformers and mixture of experts," *Frontiers in Plant Science*, vol. 16, art. 1522985, Jun. 2025. [Online]. Available: https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1522985/full
2. S. Potharaju, A. Singh, D. Singh, S. N. Tambe, P. M. V. V. Kantipudi, and B. Kiranmai, "An explainable vision transformer model with transfer learning for accurate bean leaf disease classification," *Scientific Reports*, vol. 16, art. 10402, Feb. 2026, doi: 10.1038/s41598-026-41723-9.
3. K. Mookkandi, M. K. Nath, S. S. Dash, M. Mishra, and R. Blange, "A robust lightweight vision transformer for classification of crop diseases," *AgriEngineering*, vol. 7, no. 8, art. 268, Aug. 2025. [Online]. Available: https://www.mdpi.com/2624-7402/7/8/268
4. S. M. M. R. Swapno et al., "Explainable transformer framework for fast cotton leaf diagnostics and fabric defect detection," *iScience*, vol. 29, no. 2, art. 114411, Feb. 2026. [Online]. Available: https://pubmed.ncbi.nlm.nih.gov/41717004/
5. S. Duhan, P. Gulia, N. S. Gill, T. A. C. Oliveira, and P. K. Singh, "Evaluation of lightweight and efficient deep learning models for plant disease classification," *Discover Internet of Things*, 2026, doi: 10.1007/s43926-026-00310-0.
6. M. S. S. S. V. Garapati, "Lightweight domain adaptation for plant disease detection: A systematic study of sub-5M parameter models on PlantVillage-PlantDoc transfer," in *Proc. IEEE Int. Conf. Emerg. Techn. Comput. Intell. (ICETCI)*, 2026, doi: 10.1109/icetci71772.2026.11710606.
7. S. N. Umar, R. Holker, and A. I. Abdullahi, "Plant ensemble model: A multi-architecture framework for plant disease classification using convolutional neural networks and transformer models," *Cureus J. Comput. Sci.*, Sep. 2026, doi: 10.7759/s44389-026-00266-w.
8. W. Shafik, A. Tufail, L. C. De Silva, and R. A. A. H. M. Apong, "Lightweight vision transformer and ResNet-9 models for real-time plant disease detection and pest classification with SHAP explainability," *BMC Plant Biol.*, vol. 26, no. 1, art. 838, Apr. 2026, doi: 10.1186/s12870-026-08667-8..
```[cite: 1, 2, 3, 4, 5, 6]

>>>>>>> 384a0d911e56dd1a002dd2d80a21e663be26fc38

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
 
Abstract
 
Plant leaf disease classifiers trained on uniform-background laboratory photographs often experience sharp accuracy drops when deployed on real-world field images affected by lighting shifts, shadows, and overlapping foliage. In addition, heavy vision architectures complicate edge or CPU deployment, while opaque predictions limit user trust. This report presents the end-to-end engineering, evaluation, and deployment of a 27-class PlantDoc leaf disease classifier built on MobileNetV3-Large. The deployed system pairs a CPU-optimized ONNX Runtime inference engine (mobilenetv3_large.onnx) with an on-demand PyTorch Grad-CAM module (gradcam.py) inside an interactive Gradio web interface (app.py). Numerical parity between PyTorch and ONNX Runtime is verified at a maximum absolute difference of 9.54 × 10−6, achieving ~65.7% baseline test accuracy on PlantDoc with ~44.8 ms ONNX CPU latency on sample evaluation runs. The interface supports target-class switching, adjustable heatmap intensity, and low-margin ambiguity inspection. Project repository: https://github.com/Ahmed050/dl-project-plant-disease; live application link: [Insert Public Space URL].
1.	Introduction
 
Early identification of plant diseases is critical for crop protection, yet field-level visual inspection remains time-consuming and prone to human error. While convolutional and transformer models have achieved high scores on controlled laboratory datasets, real-world agricultural photography introduces variable illumination, occlusion, soil and stem clutter, and subtle lesion boundaries across closely related species.
Following the Week 4 mandate of AI335L Deep Learning Lab (30% weightage), this project transitions from notebook experimentation to a reproducible web application with explainability. Specifically, the objectives are: (1) evaluate multi-class field classification across 27 PlantDoc classes (healthy varieties and plant-disease pairs), (2) verify compact inference and PyTorch-to-ONNX numerical parity, and (3) provide Grad-CAM visual overlays alongside honest error analysis.
2.	Literature Review
 
Recent studies (2025–2026) highlight both the promise of lightweight architectures and the persistent gap between lab benchmarks and noisy multi-crop field datasets such as PlantDoc. Table 1 summarizes eight reference works from the project proposal.

Ref	Study &
Year	Model /
Approach	Dataset(s)	Key Findings /
Metrics	Limitation / Gap
[1]	Salman et al.
(2025)	ViT + Mixture of Experts (MoE) on wild leaf images	PlantVillage,
PlantDoc	+20% over standard ViT; 68% lab-tofield accuracy	MoE routing overhead; no GradCAM on field lesions
[2]	Potharaju et al. (2026)	Fine-tuned ViTB/16 with Grad-
CAM++	Field-captured bean leaf dataset	97.52% validation accuracy with localization	Heavy ViT-B/16 (~86M params), single crop
[3]	Mookkandi
et al. (2025)	Lightweight MaxViT
+ CBAM/SE
(~814.7K params)	Paddy & wheat datasets	98.47% paddy, 92.8% wheat under noise	Two crops only; no
Grad-CAM or
PlantDoc test
[4]	Swapno et al.
(2026)	Hybrid CNN + lightweight ViT &
XAI	CottonLeafNet,
SAR-CLD	>99.9% validation accuracy, lightweight web UI	Cotton leaves & fabric; lacks multicrop field set
[5]	Duhan et al.
(2026)	Benchmark of 5 lightweight models (incl. MobileNetV2)	PlantDoc, Mango,
Soybean	89.86% on augmented PlantDoc
(MobileNetV2)	CNN/YOLO only; no lightweight ViT or
Grad-CAM
[6]	Garapati
(2026)	Sub-5M param domain adaptation study	PlantVillage to
PlantDoc	Examines lab-tofield transfer tradeoffs	Lacks Grad-CAM
visual error analysis
[7]	Umar et al.
(2026)	CNN + Transformer ensemble with augmentation	PlantVillage,
PlantDoc	Multi-architecture ensemble evaluation	Higher memory/latency vs. single compact model
[8]	Shafik et al.
(2026)	Lightweight ViT &
ResNet-9 with
SHAP	Plant disease & pest dataset	97.4% accuracy, 95.7% F1, real-time inference	SHAP instead of
Grad-CAM; no
PlantDoc field test
3.	Methodology
 
3.1	Dataset and Preprocessing
The project uses the PlantDoc dataset (2,598 real-world field images across 13 plant species and 27 classes, licensed under CC-BY-4.0; GitHub mirror: pratikkayal/PlantDoc-Dataset, Kaggle mirror: abdulhasibuddin/plant-doc-dataset). Labels cover both healthy leaves (e.g., Apple leaf, Cherry leaf) and diseased leaves (e.g., Apple Scab Leaf, Tomato leaf late blight, Bell_pepper leaf spot).
Both ONNX Runtime inference and PyTorch Grad-CAM reuse identical evaluation preprocessing: RGB conversion, bilinear resize to 224 × 224, scaling to [0, 1], and ImageNet normalization with mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].
3.2	Baseline, Proposed Deployment, and Grad-CAM
A mobilenetv3_large_100 classifier (mobilenetv3_large.pth) was exported to mobilenetv3_large.onnx for fast CPU execution. For explainability, gradcam.py hooks the final convolutional feature layer (conv_head), disables in-place mutations during backward passes, computes class-specific gradients for either Auto (Top-1) or a user-selected target class, applies ReLU and min-max normalization, maps values with a jet-style colormap, and blends dynamically according to the user's intensity slider.
4.	Experiments and Results
 
Table 2 summarizes the verified deployment metrics and external reference context recorded during lab evaluation. Full confusion matrices, training/validation curves, and per-class ablation tables from the Kaggle notebook should be attached in the final submission bundle alongside the similarity report.
Metric / Configuration	Recorded Value	Notes / Verification
Classification Scope	27 classes (closed-set)	Healthy plant varieties & leaf diseases
PlantDoc Test Accuracy	~65.7% (baseline)	Reflects field clutter & class overlap
PyTorch–ONNX Parity	max_diff ≈ 9.54 × 10−6	Confirms export alignment; no drift
ONNX CPU Latency	~44.8 ms (sample run)	CPUExecutionProvider, 224 × 224
Grad-CAM Overhead	~962 ms (sample run)	On-demand PyTorch backward pass
5.	Discussion and Limitations
 
Qualitative testing confirms that errors are frequently driven by low-margin visual overlap rather than broken export code. For example, on a damaged bell-pepper leaf sample, the model split between Tomato leaf late blight (44.1%) and Bell_pepper leaf spot (32.0%), with Tomato Early blight leaf third (15.0%). Switching the Grad-CAM target class enables side-by-side inspection of whether attention tracks necrotic lesions or background foliage.
Key limitations include: (1) closed-set behavior with no out-of-distribution rejection head, (2) coarse spatial resolution of upsampled Grad-CAM maps, (3) sensitivity to overlapping leaves, shadows, and low contrast in heatmap overlays, and (4) potential label noise or near-duplicates in PlantDoc.
6.	Deployment
 
The application follows the required lightweight structure inside app/: app.py (Gradio interface), gradcam.py (explainability module), labels.json, mobilenetv3_large.onnx, and mobilenetv3_large.pth. Users upload a leaf photo, optionally toggle Grad-CAM, pick a target class or Auto (Top-1), adjust overlay intensity, and view Top-5 probabilities, latency, and the overlay.
pip install -r requirements.txt
..\.venv\Scripts\python.exe app.py   # Local verification at http://127.0.0.1:7860
For public hosting per Section 5 of the Week 4 guide, upload app.py, requirements.txt, and model artifacts (or pull weights from Hugging Face Hub) to a public Hugging Face Space, verify cross-device loading before presenting, and tag the repository as v1.0.
7.	Ethics and Societal Impact
 
Automated disease screening should act as a decision-support aid rather than a replacement for agronomists. Misclassification can cause unnecessary fungicide application or delayed treatment of outbreaks. Privacy risk is minimal for plant photography, though field uploads should avoid capturing identifiable workers or private property. No API keys or credentials are stored in the repository.
8.	Conclusion and Future Work
 
This project delivers a working, explainable 27-class PlantDoc classifier with verified ONNX-to-
PyTorch parity (9.54 × 10−6), fast CPU inference, and interactive Grad-CAM target switching. Future work includes auditing PlantDoc splits for label noise, fine-tuning upper MobileNetV3 blocks or higher-resolution backbones (288–384 px) to push accuracy toward 75–80%, adding a low-margin ambiguity warning in the UI, and publishing the final Hugging Face Spaces link and v1.0 release.
Team Contribution Table
 
Member Name	Roll / Reg. ID (Fill In)	Contributions & Responsibilities
Muhammad Ahmed	F2024AI050	Project proposal, literature review, model training/evaluation, IEEE final report, and GitHub release coordination
Muhammad Faizan	F2024AI004	Dataset curation, PlantDoc preprocessing/augmentation pipeline, and baseline experiment tracking
Muhammad Hamid	F2024AI005	ONNX export, PyTorch-to-ONNX parity verification, CPU latency benchmarking, and Grad-CAM integration
Areeb Nasir Sial	F2024AI037	Gradio web UI design, Hugging Face Spaces deployment, demo video, and presentation slides

Submission Checklist (Week 4)
 
☐ Live link verified on another phone or laptop before presentation (no cold-start surprise)
☐ README includes problem, dataset, license (CC-BY-4.0), run instructions, results, and team
☐ Clean setup verified with requirements.txt; no passwords or API keys in repository
☐ GitHub release tag v1.0, IEEE PDF report with attached similarity (plagiarism) report, demo video (2– 3 min), and slides (≤10)
References (IEEE Style)
 
1.	M. Ahmed, "dl-project-plant-disease," GitHub Repository, 2026. [Online]. Available: https://github.com/Ahmed050/dl-project-plant-disease
2.	P. Kayal, "PlantDoc-Dataset," GitHub Repository. [Online]. Available: https://github.com/pratikkayal/PlantDocDataset
3.	A. Hasibuddin, "Plant Doc Dataset," Kaggle Mirror. [Online]. Available:
https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset
4.	Z. Salman, A. Muhammad, and D. Han, "Plant disease classification in the wild using vision transformers and mixture of experts," Frontiers in Plant Science, vol. 16, art. 1522985, Jun. 2025. [Online]. Available:
https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1522985/full
5.	S. Potharaju, A. Singh, D. Singh, S. N. Tambe, P. M. V. V. Kantipudi, and B. Kiranmai, "An explainable vision transformer model with transfer learning for accurate bean leaf disease classification," Scientific Reports, vol. 16, art. 10402, Feb. 2026, doi: 10.1038/s41598-026-41723-9.
6.	K. Mookkandi, M. K. Nath, S. S. Dash, M. Mishra, and R. Blange, "A robust lightweight vision transformer for classification of crop diseases," AgriEngineering, vol. 7, no. 8, art. 268, Aug. 2025. [Online]. Available: https://www.mdpi.com/2624-7402/7/8/268
7.	S. M. M. R. Swapno et al., "Explainable transformer framework for fast cotton leaf diagnostics and fabric defect detection," iScience, vol. 29, no. 2, art. 114411, Feb. 2026. [Online]. Available: https://pubmed.ncbi.nlm.nih.gov/41717004/
8.	S. Duhan, P. Gulia, N. S. Gill, T. A. C. Oliveira, and P. K. Singh, "Evaluation of lightweight and efficient deep learning models for plant disease classification," Discover Internet of Things, 2026, doi: 10.1007/s43926-02600310-0.
9.	M. S. S. S. V. Garapati, "Lightweight domain adaptation for plant disease detection: A systematic study of sub-5M parameter models on PlantVillage-PlantDoc transfer," in Proc. IEEE Int. Conf. Emerg. Techn. Comput. Intell. (ICETCI), 2026, doi: 10.1109/icetci71772.2026.11710606.
10.	S. N. Umar, R. Holker, and A. I. Abdullahi, "Plant ensemble model: A multi-architecture framework for plant disease classification using convolutional neural networks and transformer models," Cureus J. Comput. Sci., Sep. 2026, doi: 10.7759/s44389-026-00266-w.
11.	W. Shafik, A. Tufail, L. C. De Silva, and R. A. A. H. M. Apong, "Lightweight vision transformer and ResNet-9 models for real-time plant disease detection and pest classification with SHAP explainability," BMC Plant Biol., vol. 26, no. 1, art. 838, Apr. 2026, doi: 10.1186/s12870-026-08667-8.



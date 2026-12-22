# Explainable Crop Pathology & Outbreak Triage System (ConvNeXt-Tiny)

An end-to-end computer vision diagnostic and uncertainty-aware triage pipeline built with **PyTorch**, **timm**, **Albumentations**, **Grad-CAM**, and **Gradio** to detect plant leaf diseases (`angular_leaf_spot`, `bean_rust`, `healthy`) from field imagery.

![Grad-CAM Lesion Saliency and Triage Output](gradcam_triage_results.png)

## Problem Motivation
Early detection of foliar crop diseases is critical for food security and smallholder farm productivity. However, black-box image classifiers often fail silently on blurry or ambiguous field photos, eroding trust among agricultural extension workers. This project pairs a modern vision backbone with **visual explainability (Grad-CAM)** and **Shannon predictive entropy gating** so high-confidence diagnoses are automated while uncertain cases are escalated to human agronomists.

## Methodology & Technical Architecture
* **Dataset & Stratified Validation:** Trained and evaluated on `N = 1,167` verified field images from the [Makerere University AI Lab Plant Pathology Dataset](https://huggingface.co) using a reproducible (`seed=42`) 80/20 stratified train-validation split.
* **Domain-Specific Augmentations:** Built an `Albumentations` pipeline simulating field lighting and camera variability (`RandomResizedCrop`, horizontal/vertical flips, and `ColorJitter`).
* **Model & Optimization:** Fine-tuned a pretrained `convnext_tiny` backbone (`dropout=0.3`) using **AdamW** (`lr=2e-4`, `weight_decay=1e-2`), **Cosine Annealing** learning rate scheduling, and **Cross-Entropy Loss with Label Smoothing (`0.1`)**.
* **Explainable AI (Grad-CAM):** Extracted spatial gradient activation maps from the final ConvNeXt stage (`stages[-1].blocks[-1]`) to verify that model predictions localize onto genuine necrotic lesions rather than background foliage.
* **Uncertainty Quantification:** Computed Shannon predictive entropy $H(p) = -\sum_{i} p_i \log p_i$ at inference time to flag low-confidence predictions (`confidence < 0.70` or `entropy > 0.85`) for human review.

## Validation Results (`N = 234` Hold-Out Set)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `angular_leaf_spot` | 0.8462 | 0.9872 | 0.9112 | 78 |
| `bean_rust` | 0.9275 | 0.8101 | 0.8649 | 79 |
| `healthy` | 0.9865 | 0.9481 | 0.9669 | 77 |
| **Macro Average** | **0.9201** | **0.9151** | **0.9143** | **234** |
| **Weighted Average** | **0.9198** | **0.9145** | **0.9139** | **234** |

## Repository Structure
* `explainable_crop_pathology_triage.ipynb` — Complete reproducible notebook containing data loading, training loop, classification metrics, Grad-CAM visualization, and Gradio inference app.
* `gradcam_triage_results.png` — Side-by-side validation comparison of raw field imagery and Grad-CAM lesion saliency overlays.

## Quickstart
```bash
pip install timm albumentations grad-cam gradio scikit-learn datasets torch torchvision

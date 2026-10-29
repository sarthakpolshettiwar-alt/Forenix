# Forenix Module 3: Synthetic Face Forensic Detection Engine

**Current Release:** Step 10 Release Final  
**Branch:** `module3-deepfake`  
**Production Model:** Step 5 Augmented harm128 Model (`harm128_aug_model.joblib`)  
**Calibration:** Step 8 Platt Sigmoid Scaling (`step8_calibrator.joblib`)  
**Production Policy:** Three-Way Decision Policy with Adaptive Uncertainty Band  

---

## 1. Executive Forensic Summary & Validated Scope

Module 3 is Forenix's forensic analysis subsystem dedicated to detecting synthetically generated human facial imagery. Unlike consumer-grade "deepfake detectors" that claim universal detection capabilities, Forenix Module 3 strictly discloses and bounds its forensic scope based on empirical validation:

> **Mandatory Scope & Boundary Disclosure:**  
> *Validated only for StyleGAN-family synthetic faces (StyleGAN, StyleGAN2, StyleGAN3). Modern generators (diffusion models such as Stable Diffusion, Midjourney, FLUX, and closed commercial APIs like DALL-E 3) are NOT reliably detected. A "NOT FLAGGED" result is NOT proof of authenticity or human origin.*

### Strict Forensic Language Standards
In accordance with forensic science guidelines:
- The detector **never** issues verdicts claiming an image is "authentic", "genuine", or "real".
- The only permissible forensic outcomes are:
  1. `LIKELY SYNTHETIC (StyleGAN-family)`: Calibrated probability $\ge t_{high}$ ($0.9156$).
  2. `NOT FLAGGED`: Calibrated probability $\le t_{low}$ ($0.8682$).
  3. `UNCERTAIN`: Calibrated probability in $(t_{low}, t_{high})$ or under degraded input conditions.
  4. `REJECTED`: Automated triage reject (`NO_FACE`, `FACE_TOO_SMALL`, `INVALID`).

---

## 2. Technical Architecture & Pipeline

The Module 3 forensic pipeline executes in four deterministic, fully reproducible stages:

```
[ Uploaded Image (In-Memory Only) ]
                |
                v
    [ 1. Ingestion & Pre-Screening ]
       - File format & magic byte validation (JPEG, PNG, WebP)
       - PIL DecompressionBombError defense (< 89M pixels)
       - Exif orientation normalization
                |
                v
    [ 2. Face Localization & Alignment ]
       - MediaPipe FaceMesh / Face Detection
       - 1.3x bounding box expansion with boundary clamping
       - Rejection if no face detected or crop < 64x64 px
                |
                v
    [ 3. Deep Feature Extraction & Inference ]
       - Standardized 224x224 bicubic crop
       - OpenAI CLIP ViT-B/16 vision tower
       - Concat last 4 transformer hidden layers (3,072 dimensions)
       - Harm128 PCA projection (128 dimensions)
       - Frozen Logistic Regression classification (C=0.01)
                |
                v
    [ 4. Calibration & Adaptive Decision Policy ]
       - Platt sigmoid probability calibration: ECE < 0.006
       - Input quality estimation (JPEG quantization tables & Laplacian blur variance)
       - Adaptive uncertainty band widening under heavy compression / blur
       - 16x16 sliding window occlusion sensitivity heatmap generation
```

---

## 3. Empirical Performance & Metrics

All metrics reflect strictly frozen evaluation on test datasets quarantined throughout training and validation:

| Evaluation Dataset | Sample Count ($N$) | Real Specificity | Real False Positive Rate | Fake Recall (Power) | Uncertainty Rate | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **In-Distribution Test (`test_indist`)** | 4,488 | **98.00%** | **1.24%** | **77.43%** | 2.54% | StyleGAN3 vs FFHQ |
| **Cross-Generator Test (`test_xgen`)** | 16,191 | **98.00%** | **1.24%** | **63.13%** | 7.26% | StyleGAN2 / StyleGAN vs FFHQ |
| **Outside Modern Web Set (`outside_fakes`)** | 104 | &mdash; | &mdash; | **1.92%** | 3.85% | Modern Diffusion/Midjourney (Documented Failure) |
| **Outside Real Photography (`outside_reals`)** | 119 | **97.48%** | **1.68%** | &mdash; | 0.84% | Diverse camera/web captures |

### Platt Calibration Efficacy (Validation Pool $N=32,415$)
- **Expected Calibration Error (ECE, 15 bins)**: Dropped from **0.066078** (uncalibrated) to **0.005998** (< 0.006).
- **Out-of-Fold Log-Loss**: 0.267318 (Platt) vs 0.311005 (Uncalibrated).
- **Platt Transform Equation**:
  $$\hat{p}_{cal} = \frac{1}{1 + \exp(-(0.758660 \cdot s + 0.824283))}$$

---

## 4. Input Quality Drift & Adaptive Uncertainty

Under severe compression or motion blur, high-frequency synthetic artifacts are attenuated, causing false positive risk to drift. Module 3 dynamically inspects:
1. **JPEG Quantization Table Quality**: Computed from the DQT segment of JPEG payloads.
2. **Laplacian Blur Variance**: Computed on the aligned 224x224 grayscale crop.

When estimated quality $< 75$ or blur variance is in the lowest validation decile ($< 51.5416$), the uncertainty threshold band widens from standard ($t_{high}=0.9156$) to condition-native thresholds ($t_{high}=0.9506$ for q60, $t_{high}=0.9766$ for q40). This guarantees that real FPR remains $\le 1.0\%$ even under degraded evidence.

---

## 5. Privacy Guarantee: Zero Raw Byte Retention Contract

Module 3 strictly implements forensic data minimization:
1. **In-Memory Streaming**: The investigator's uploaded image bytes are decoded directly from memory (`io.BytesIO`) and are never written to temporary files or database tables.
2. **Persisted Records**: Only forensic metrics (SHA-256, calibrated probability, thresholds, multi-face geometry), a non-reconstructible 256px thumbnail, and a 224x224 heatmap overlay are stored.
3. **Database Audit**: Confirmed via automated tests that the database schema contains zero columns for raw image bytes.

---

## 6. Training Pipeline & Reproduction Guide

### Environment Prerequisites
- Python virtual environment: `C:\envs\forenix_gpu\Scripts\python.exe`
- CUDA-enabled GPU (NVIDIA RTX 4070 Laptop or higher recommended)
- Dependencies: `torch`, `torchvision`, `transformers`, `scikit-learn`, `mediapipe`, `Pillow`, `reportlab`

### Data Provenance & Licenses
1. **FFHQ (Flickr-Faces-HQ)**: 70,000 real facial images created by NVIDIA. Licensed under Creative Commons BY-NC-SA 4.0.
2. **StyleGAN / StyleGAN2 / StyleGAN3**: Synthetic face benchmarks created by NVIDIA. Released under the NVIDIA Source Code License for non-commercial research.
3. **Stable Diffusion 1.5 & SD-Turbo**: AutoencoderKL and 1-step diffusion models used in Step 7 research. Governed by CreativeML Open RAIL-M and Stability AI community terms.

### Reproduction Commands
```bash
# 1. Feature extraction from aligned face crops
python module3/extract_clip_features.py --manifest C:\Dataset\manifests\manifest_v1.json --output C:\Dataset\embeddings\harm128_embeddings.joblib

# 2. Production model training (Step 5 augmentation)
python module3/train_augmentation.py --config C:\Dataset\trained\frozen_config.json --output C:\Dataset\trained\harm128_aug_model.joblib

# 3. Decision calibration and thresholding (Step 8 Platt scaling)
python module3/run_calibration.py --protocol C:\Dataset\trained\step8_protocol.json --output C:\Dataset\trained\step8_calibrator.joblib
```


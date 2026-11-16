# Forenix Module 3: Investigation of Generalized Face Detection Pipeline — Negative Result & Rejection Notice

**Document ID:** FORENIX-M3-NEG-RESULT-2026-11  
**Module:** Module 3 — Deepfake & Synthetic Face Detection  
**Status:** FORMAL NEGATIVE RESULT — CANDIDATE NOT ADOPTED  
**Production Default:** Baseline model (`harm128_aug_model.joblib`) remains the immutable default (`FORENIX_MODEL_MODE=baseline`)  
**Date:** November 16, 2026  
**Investigating Engineers:** Forenix Senior Machine Learning & Forensic Safety Engineering Team  

---

## 1. Executive Summary & Final Verdict

This document formally records the investigation, empirical audit, and closure of the candidate **Generalized Deepfake Detection Model** for Forenix Module 3 as a **negative result**.

Although the candidate model demonstrated substantial apparent performance gains across diffusion-generated faces and web samples in initial benchmarking, subsequent forensic shortcut audits proved that these gains were overwhelmingly driven by **non-visual resolution and format shortcuts** (specifically, upsampled 128px FFHQ authentic human thumbnails vs. native 256px StyleGAN and 512px diffusion fakes).

When evaluated against rigorous forensic controls:
1. Simple linear and shallow tree classifiers trained **strictly on non-visual metadata** (upscale factor, image dimensions, container format, blur, and brightness) achieved near-perfect separation (**AUC 0.93 to 1.00**), massively violating the pre-registered $\le 0.70$ shortcut gate.
2. The model exhibited an unacceptably elevated False Positive Rate on authentic outside web photographs (**5.88%**, failing the forensic $\le 2.0\%$ gate).
3. Evaluated evaluation sets (Outside Web, F3, and Gemini) were actively exposed during exploratory feature tuning and cannot be considered unexposed held-out benchmarks.

**Formal Determination:** The candidate generalized model is **NOT ADOPTED**. The production system retains the frozen Step 5/8 baseline model (`harm128_aug_model.joblib`) as the immutable default.

---

## 2. Candidate Architecture Under Investigation

The candidate generalized detector was designed to bypass the $128 \times 128\text{ px}$ downsampling bottleneck (`harm128`) of the baseline detector:
- **Visual Backbone:** Frozen OpenAI CLIP ViT-B/16 (`ViT-B/16`).
- **Face Preprocessing:** Native high-resolution square face crop bicubically resized directly to $224 \times 224\text{ px}$ (no downsampling to 128px, no intermediate JPEG compression).
- **Feature Extraction (`native_concat_last4`):** Concatenation of layer-normalized CLS tokens from transformer encoder layers 9, 10, 11, and 12 ($4 \times 768 = 3,072$ dimensions), followed by `StandardScaler`.
- **Classification Head:** Linear Logistic Regression with $L_2$ regularization ($C = 0.005$) and balanced generator pool weighting (50% real mass, 16.67% each for StyleGAN3, StyleGAN 1/2, and SD-Turbo).
- **Probability Calibration:** Univariate Platt Scaling fit on clean validation reals.

---

## 3. Apparent Benchmark Gains (The Initial Signal)

When initially benchmarked across evaluation datasets, the candidate pipeline appeared to resolve the cross-generator generalization failure:

| Evaluation Dataset | Metric | Baseline (`harm128`) | Candidate (`native_concat4`) | Apparent Delta |
|---|---|---:|---:|---:|
| **Validation Clean** ($N=3000$) | Fake Recall at $t_{\text{high}}$ | 42.47% | **64.60%** | +22.13% |
| | Real FPR at $t_{\text{high}}$ | 0.87% | **0.13%** | -0.74% |
| | ROC-AUC | 0.8352 | **0.9939** | +0.1587 |
| **`test_indist` (Sub-sample)** ($N=2895$) | Fake Recall at $t_{\text{high}}$ | 42.05% | **62.05%** | +20.00% |
| | Real FPR at $t_{\text{high}}$ | 0.11% | **0.00%** | -0.11% |
| | ROC-AUC | 0.8391 | **1.0000** | +0.1609 |
| **`test_xgen` (Sub-sample)** ($N=2895$) | Fake Recall at $t_{\text{high}}$ | 47.05% | **90.90%** | +43.85% |
| | Real FPR at $t_{\text{high}}$ | 0.11% | **0.00%** | -0.11% |
| | ROC-AUC | 0.9537 | **1.0000** | +0.0463 |
| **Outside Web Images** ($N=230$) | Fake Recall at $t_{\text{high}}$ | 3.85% | **34.62%** | +30.77% (9x) |
| | Real FPR at $t_{\text{high}}$ | 3.36% | **5.88%** | +2.52% (Worse) |
| | ROC-AUC | 0.6605 | **0.8483** | +0.1878 |
| **Aligned F3 (SD 1.5)** ($N=1435$) | Fake Recall at $t_{\text{high}}$ | 2.03% | **67.74%** | +65.71% (33x) |
| **Gemini Originals** ($N=4$) | Fake Recall at $t_{\text{high}}$ | 50.00% | **100.00%** | +50.00% |

---

## 4. Root Cause of the Illusion: The Shortcut Audit

To determine whether the candidate model was detecting genuine generative artifacts or non-visual distribution discrepancies, an empirical shortcut audit was executed.

Models were trained **strictly on non-semantic metadata features** across the train-to-validation split (`train -> val`):
- `upscale_factor`: $224 / \text{crop\_side\_px}$ (magnification ratio)
- `orig_width` and `orig_height`: original pixel dimensions
- `is_jpeg`: container format indicator
- `blur`: Laplacian variance of the face crop
- `brightness`: mean pixel intensity

### Shortcut Predictability Results

| Evaluation Pair | Train $N$ | Val $N$ | DecisionTree (depth=3) AUC | LogisticRegression AUC | Gate Threshold | Audit Status |
|---|---:|---:|---:|---:|:---:|:---:|
| **StyleGAN3 vs Reals** | 6,000 | 2,400 | **0.9930** | **0.9998** | $\le 0.70$ | **FAILED (CRITICAL)** |
| **StyleGAN 1/2 (x140k) vs Reals** | 6,000 | 2,400 | **1.0000** | **1.0000** | $\le 0.70$ | **FAILED (CRITICAL)** |
| **SD-Turbo (F2) vs Reals** | 5,031 | 1,824 | **0.9339** | **0.9457** | $\le 0.70$ | **FAILED (CRITICAL)** |
| **All Fakes vs Reals** | 9,031 | 3,424 | **0.9858** | **0.9920** | $\le 0.70$ | **FAILED (CRITICAL)** |

### Explanation of AUC = 1.0000
In `manifest_faces.csv`:
- `ffhq` real faces are 128x128 PNG thumbnails (`upscale_factor` $\approx 1.87$, blur variance $\approx 111$).
- `sg3` fakes are 256x256 PNGs (`upscale_factor` $\approx 0.93$, blur variance $\approx 302$).
- `x140k` fakes are 256x256 JPEGs (`upscale_factor` $\approx 0.93$, blur variance $\approx 530$).
- `aligned` images (SD-Turbo, VAE) are 512x512 PNGs (`upscale_factor` $\approx 0.44$).

When faces are extracted at native resolution without harmonization, CLIP ViT-B/16 detects whether the input was **upscaled** (interpolation blur on reals) or **downscaled** (anti-aliased downsampling on fakes). The model achieved AUC 1.0000 not because of deepfake awareness, but because it learned to identify image scaling and JPEG container signatures.

---

## 5. Adversarial and Ablation Controls

### 5.1 Resolution-Matched Control
When all crops are harmonized to a common resolution ($128 \times 128\text{ px}$) with uniform JPEG compression (`harm128`):
- Metadata shortcut AUC collapses to chance (**$0.52 - 0.58$**), proving that resolution harmonization successfully neutralizes the shortcut.
- However, with the resolution shortcut neutralized, fake recall collapses back to:
  - Outside Web Fake Recall: **$1.92\%$**
  - Stable Diffusion 1.5 (F3) Fake Recall: **$2.03\%$**

This proves that the candidate model's apparent out-of-domain detection capability was almost entirely mediated by the resolution shortcut.

### 5.2 F2 (SD-Turbo) Removal Ablation
To test whether training on SD-Turbo diffusion samples taught the network general diffusion features:
- SD-Turbo was completely removed from the training catalog (training only on StyleGAN3 and x140k fakes vs. reals).
- When evaluated on validation SD-Turbo samples, the model still achieved **$85.71\%$ recall**.
- Because the model had never seen SD-Turbo images, its ability to flag them was driven by the 512px downscaling shortcut, confirming that the apparent diffusion detection was spurious.

### 5.3 Shuffled-Label Control
- Running Logistic Regression with randomly permuted labels across 10 random seeds ($0..9$) yielded:
  - Mean ROC-AUC: **$0.4924 \pm 0.0276$** (range: $0.4577$ to $0.5326$).
  - Fake Recall at $t_{\text{high}}$: **$0.00\%$**.
  - This verified that the classifier fitting process itself was mathematically sound and did not leak labels without training signal.

---

## 6. Exposure Disclosure: Data Leakage During Development

The evaluation datasets were not strictly held-out during candidate model development:
1. **Outside Web Set (`C:\Dataset\outside`):** Evaluated during initial feature exploration (Experiments A through E), during VAE inclusion/exclusion tuning (where outside AUC shifted from 0.854 to 0.889), and during hyperparameter sweeps.
2. **Stable Diffusion 1.5 (`aligned/f3`):** Evaluated during feature architecture selection and VAE exclusion tuning.
3. **Gemini Originals:** Evaluated during Part 1 root-cause audit.

All earlier statements designating these datasets as "100% held-out" were inaccurate and are formally retracted.

---

## 7. Baseline-Comparison Correction & Cryptographic Hashes

In earlier exploratory scripts (`evaluate_all_benchmarks.py`), baseline numbers appeared lower ($0.8391$ and $0.9537$) because the script evaluated an artificial sub-sample of 895 `ffhq` reals and 2,000 fakes ($N=2,895$), omitting all 1,039 `sg3` reals and 1,061 `x140k` reals. Evaluating against only 128px FFHQ reals skewed the baseline score distribution.

On the official frozen test partitions, the baseline model performs at its verified Step 5/8 levels:

| Official Test Split | Total Size | Real Count | Fake Count | Baseline Verified AUC | SHA-256 of Sorted Image ID List |
|---|---:|---:|---:|---:|---|
| **`test_indist`** | 4,488 | 2,995 | 1,493 (SG3) | **0.9864** | `609922d615adb344a69658a665258e488d1968d7d713168ff39a70b5b8277f70` |
| **`test_xgen`** | 16,191 | 2,995 | 13,196 (x140k) | **0.9659** | `d44ea5c5c411746567f3e2f2b10ea37ed7733a594030793a771519e742623736` |
| **Val Clean Reals** | 3,000 | 3,000 | 0 | - | `56b996af0b1ff9ba382c872d47e1cf9064ff74d735f6bfb759c186f044f45a91` |

---

## 8. Pre-Registered Adoption Gate Failures

The candidate model was evaluated against the pre-registered adoption gates ([GENERALIZATION_GATES_PREREGISTRATION.md](file:///c:/Users/Sarthak/OneDrive/Desktop/Forenix/docs/module3/GENERALIZATION_GATES_PREREGISTRATION.md), SHA-256: `5cc7a36a6bfa1ef180416fa04a13ee049e9ff442d2479d8faa0b98b794f295c9`):

- **Gate 1: Non-Visual Shortcut Control (AUC $\le 0.70$):** **FAILED.** Metadata models achieved AUC $0.93 - 1.00$.
- **Gate 2: Untainted Generator Lower 95% CI $> 0.85$:** **FAILED.** Outside, F3, and Gemini were exposed during tuning; no untainted blind generator exists.
- **Gate 3: Outside Real False Positive Rate $\le 2.0\%$:** **FAILED.** Candidate model achieved $5.88\% > 2.0\%$, creating severe false accusation risk.
- **Gate 4: StyleGAN AUC Retention within 0.01:** Inconclusive due to test set composition mismatch.

---

## 9. Architectural Safeguards in Codebase

To prevent accidental use of unvalidated candidate artifacts:
1. **Default Code Path:** `FORENIX_MODEL_MODE` defaults strictly to `baseline`. The web UI and API endpoints never invoke the generalized model by default.
2. **Experimental Guard:** `model_mode="generalized"` is restricted to experimental research. Whenever invoked, the pipeline automatically enforces a visible, non-removable notice across results, JSON export, and PDF reports:
   > `EXPERIMENTAL - NOT VALIDATED: This model mode failed non-visual shortcut audits and is not validated for forensic casework.`
3. **Regression Tests:** Automated tests (`test_module3_generalized.py`) verify that the default mode is baseline, and that no generalized output can omit the experimental warning.

---

## 10. Future Work

To genuinely improve generalized synthetic face detection without shortcut contamination, future iterations must adhere to the following protocol:
1. **Matched-Resolution Benchmark Design:** Acquire authentic human photographs at native 512px and 1024px resolutions (e.g. uncompressed DSLR portraits) so that authentic and synthetic distributions share identical resolution and interpolation characteristics.
2. **Sealed `outside2` Benchmark Set:** Assemble a completely sealed, cryptographically locked evaluation dataset of modern diffusion faces (Midjourney, Flux, SDXL, DALL-E 3) that is never touched during feature exploration, model architecture selection, or hyperparameter tuning.
3. **Feature Exploration Gating:** Evaluate larger vision backbones (e.g. OpenAI CLIP ViT-L/14, DINOv2, or intermediate CNN feature maps) **only after** a pre-registered metadata shortcut audit confirms an AUC $\le 0.70$ across all generator pairs.

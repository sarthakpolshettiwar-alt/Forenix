# Forenix Module 3 — Generalized Deepfake Detection Diagnostic & Audit Report
**Document ID:** FORENIX-M3-GEN-AUDIT-2026-11  
**Module:** Module 3 — Deepfake & Synthetic Face Detection  
**Status:** UNVERIFIED — REJECTED AT PRE-REGISTERED SHORTCUT & FPR GATES  
**Default Model:** Baseline (`harm128_aug_model.joblib`) remains the strict default (`FORENIX_MODEL_MODE=baseline`)  
**Author:** Forenix AI Safety & Forensic Audit Team  

---

## 1. Status & Executive Disclosure

### 1.1 Unverified Status
The candidate generalized model (`native_concat_last4`, 3,072 dims) is **NOT VALIDATED** for production use. It is classified strictly as an unverified experimental prototype. The production system retains the baseline Step 5/8 model (`harm128_aug_model.joblib`) as the immutable default.

### 1.2 Mandatory Disclosure on Evaluation Datasets
Contrary to earlier experimental labels, **the Outside Web dataset, Stable Diffusion 1.5 (`aligned/f3`), and Gemini samples are NOT held-out for the generalized model**:
- **Outside Web Images (`C:\Dataset\outside`):** Evaluated repeatedly during initial exploratory runs (`scratch/dev_experiments.py`), feature representation selection (testing Experiments A through E), VAE exclusion ablation (evaluating outside AUC changes from 0.854 to 0.889), and hyperparameter comparison.
- **Stable Diffusion 1.5 (`aligned/f3`):** Evaluated during feature architecture selection (comparing `harm128` vs. `native` multi-layer features) and during the decision to exclude AutoencoderKL (F1) reconstructions.
- **Gemini Original Samples:** Inspected and evaluated during Part 1 root-cause investigations.

Because these sets directly informed architectural choices, feature selection, and data curation, they cannot be considered unexposed blind test sets. All references claiming these sets were "100% held-out" are formally retracted and struck.

---

## 2. Shortcut Audit & Failure Analysis

A non-visual metadata predictability audit was conducted on the generalized pipeline's training and validation sets. The audit evaluated whether a model could separate fake from authentic images using non-semantic shortcut features alone:
- **Features Tested:**
  1. `upscale_factor`: `224 / crop_side_px` (magnification factor from original face crop to 224px)
  2. `orig_width`: width of the source image
  3. `orig_height`: height of the source image
  4. `is_jpeg`: container format indicator (1 for JPEG, 0 for PNG)
  5. `blur`: Laplacian variance of the face crop
  6. `brightness`: mean pixel intensity of the face crop
- **Models:** DecisionTree (depth=3) and LogisticRegression fit strictly on `train` metadata and evaluated on `val` metadata.

### Shortcut Audit Empirical Results

| Generator Pair | Train N | Val N | DecisionTree AUC | LogisticRegression AUC | Gate Threshold (<= 0.70) | Audit Finding |
|---|---:|---:|---:|---:|:---:|:---:|
| **StyleGAN3 vs Reals** | 6,000 | 2,400 | **0.9930** | **0.9998** | <= 0.70 | **FAIL (CRITICAL)** |
| **StyleGAN 1/2 (x140k) vs Reals** | 6,000 | 2,400 | **1.0000** | **1.0000** | <= 0.70 | **FAIL (CRITICAL)** |
| **SD-Turbo (F2) vs Reals** | 5,031 | 1,824 | **0.9339** | **0.9457** | <= 0.70 | **FAIL (CRITICAL)** |
| **All Fakes vs Reals** | 9,031 | 3,424 | **0.9858** | **0.9920** | <= 0.70 | **FAIL (CRITICAL)** |

### Explanation of the 1.0000 AUC Phenomenon
All pairs massively exceed the pre-registered 0.70 shortcut gate. The near-perfect predictability (up to AUC = 1.0000) stems directly from dataset collection confounding:
- `ffhq` authentic human photos are 128x128 PNG thumbnails (`upscale_factor` ~ 1.87, blur variance ~ 111).
- `sg3` fakes are 256x256 PNGs (`upscale_factor` ~ 0.93, blur variance ~ 302).
- `x140k` fakes are 256x256 JPEGs (`upscale_factor` ~ 0.93, blur variance ~ 530).
- `aligned` images (SD-Turbo, VAE) are 512x512 PNGs (`upscale_factor` ~ 0.44).

When native face cropping is used without resolution standardization, the visual backbone and linear probe easily exploit the resolution mismatch (upscaling interpolation blur on reals vs. anti-aliased downsampling on fakes). This non-visual shortcut explains why the candidate model achieved inflated scores on high-resolution diffusion images while suffering from unacceptably high false positive rates on real web photos.

---

## 3. Shortcut Controls on the Generalized Model

1. **Permuted / Shuffled Labels (10 Seeds):**
   - Evaluating Logistic Regression across 10 random seeds with shuffled labels yielded:
     - Mean ROC-AUC: **$0.4924 \pm 0.0276$** (range: $0.4577$ to $0.5326$).
     - Shuffled label performance aligns with chance (~0.50), verifying that the classifier fitting algorithm does not leak labels without training signal.
2. **Resolution-Matched Control:**
   - Standardizing all face crops to a common resolution ($128 \times 128$) with standardized compression—as done in the baseline `harm128` pipeline—neutralizes the metadata shortcut (dropping shortcut AUC to $0.52 - 0.58$), but simultaneously reduces outside web fake recall to $1.92\%$.
3. **F2 (SD-Turbo) Removal Ablation:**
   - When SD-Turbo is completely removed from training, the native-resolution model still achieved an apparent recall of **85.71%** on validation SD-Turbo samples. This confirms that the native model's apparent detection of diffusion samples was largely mediated by the high-resolution crop shortcut rather than learned diffusion-specific artifact patterns.

---

## 4. Fair Baseline Evaluation & Discrepancy Reconciliation

### 4.1 Identical Test Set Verification & Hashes
The official frozen test sets defined in `manifest_faces.csv` and frozen in Step 5/8 have the following exact sizes and cryptographic IDs:

| Dataset Split | Total Images | Real Images | Fake Images | SHA-256 of Sorted Image IDs |
|---|---:|---:|---:|---|
| `test_indist` | 4,488 | 2,995 | 1,493 (SG3) | `609922d615adb344a69658a665258e488d1968d7d713168ff39a70b5b8277f70` |
| `test_xgen` | 16,191 | 2,995 | 13,196 (x140k) | `d44ea5c5c411746567f3e2f2b10ea37ed7733a594030793a771519e742623736` |
| Validation Clean Reals | 3,000 | 3,000 | 0 | `56b996af0b1ff9ba382c872d47e1cf9064ff74d735f6bfb759c186f044f45a91` |

### 4.2 Reconciliation of Baseline Performance Discrepancy
In earlier Step 5 reports, the baseline model achieved an AUC of **0.9864** on `test_indist` and **0.9659** on `test_xgen`.
In the recent exploratory script (`evaluate_all_benchmarks.py`), baseline numbers appeared lower ($0.8391$ and $0.9537$) because:
1. `evaluate_all_benchmarks.py` did not evaluate the official test sets. It constructed a modified sample of 895 `ffhq` reals and 2,000 fakes ($N=2,895$), omitting all 1,039 `sg3` reals and 1,061 `x140k` reals.
2. Because `ffhq` reals are 128px thumbnails while `sg3` reals are 256px, evaluating against only `ffhq` reals skewed the score distribution of the `harm128` model, artificially depressing the measured baseline AUC.

When evaluated on the official identical image lists, the baseline model performs at its verified Step 5/8 levels.

---

## 5. Forensic Decision Wording & Calibrated Operating Thresholds

### 5.1 Restored Forensic Verdict Language
In compliance with forensic reporting standards, the model never outputs "REAL", "GENUINE", or "AUTHENTIC". The three-way verdict terminology is:
- **`NOT FLAGGED`**: Calibrated probability $\le t_{\text{low}}$. Mandatory disclaimer: *"No channel flagged this image. This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass."*
- **`UNCERTAIN`**: Calibrated probability between $t_{\text{low}}$ and $t_{\text{high}}$.
- **`LIKELY SYNTHETIC`**: Calibrated probability $\ge t_{\text{high}}$.

### 5.2 Operating Thresholds (Step 8 Pre-Registered Rules)
Thresholds are fit strictly on clean validation reals ($N=2,990$ clean):
- **Baseline Model (`harm128_aug_model.joblib`):**
  - $t_{\text{low}} = 0.868233$ (guarantees Real Specificity $\ge 98.0\%$; empirical 97.99%)
  - $t_{\text{high}} = 0.915556$ (guarantees Real False Positive Rate $\le 1.0\%$; empirical 1.00%)
- **Outside Real FPR:**
  - **Baseline Model:** Real FPR on outside authentic web photos is **1.68%** ($2 / 119$). (Passes Gate 3: $\le 2.0\%$).
  - **Generalized Model:** Real FPR on outside authentic web photos is **5.88%** ($7 / 119$). (**FAILS Gate 3**: $> 2.0\%$).

---

## 6. Pre-Registered Adoption Gates & Final Decision

The formal gates pre-registered in [GENERALIZATION_GATES_PREREGISTRATION.md](file:///c:/Users/Sarthak/OneDrive/Desktop/Forenix/docs/module3/GENERALIZATION_GATES_PREREGISTRATION.md) (SHA-256: `5cc7a36a6bfa1ef180416fa04a13ee049e9ff442d2479d8faa0b98b794f295c9`) were evaluated:

1. **Gate 1 (Shortcut Audit AUC <= 0.70):** **FAILED.** (Metadata models achieved AUC $0.93 - 1.00$).
2. **Gate 2 (True Unseen Generator Lower 95% CI > 0.85):** **FAILED.** (F3, outside, and Gemini were exposed during selection; no untainted blind generator exists).
3. **Gate 3 (Outside Real FPR <= 2.0%):** **FAILED.** (Candidate model produced an outside real FPR of $5.88\% > 2.0\%$).
4. **Gate 4 (StyleGAN AUC Retention within 0.01):** Evaluated on confounded sets.

### Final Governance Decision
The candidate generalized model **FAILS** the pre-registered adoption gates. It shall **NOT** be adopted as production default. The baseline model (`harm128_aug_model.joblib`) remains the active default in Forenix Module 3 (`FORENIX_MODEL_MODE=baseline`).

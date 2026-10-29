# Module 3 Deepfake Detection: Step 8 Calibration & Decision Policy Report

**Date**: October 29, 2026  
**Status**: Step 8 Complete — Calibrated Decision Policy, Uncertainty Band & Sensitivity Maps Established  
**Production Model**: Step 5 harm128 augmented model (`harm128_aug_model.joblib`)  
**Production Rule**: No model training or retuning; weights strictly frozen.

---

## 1. Executive Summary

Step 8 establishes a forensically rigorous calibration and decision policy for the production face detector (`harm128_aug_model.joblib`). All calibration fitting, hyperparameter selection, and threshold definitions were pre-registered in `step8_protocol.json` and executed **strictly on validation data** (clean `val_sg3`, clean `val_x140k`, plus their 4 degraded copies: `jpeg_q60`, `jpeg_q40`, `downscale_05`, `blur_10`). Zero test or outside data was used for fitting or threshold selection.

### Key Forensic Decisions & Empirical Results
1. **Calibration Method Selection**:
   - Evaluated uncalibrated scores vs. Platt scaling vs. Isotonic regression using 5-fold GroupKFold CV (grouped by unique image ID across all 5 degradation copies, ensuring zero data leakage).
   - **Platt scaling** achieved the lowest out-of-fold log-loss (**0.267318** vs. 0.272008 for Isotonic, and 0.311005 uncalibrated) and was selected.
   - On the full 32,415 validation pool, Expected Calibration Error (ECE, 15 bins) dropped by **over 90%** from **0.066078** down to **0.005998** (< 0.006).
2. **Forensic Verdict Terminology & Prohibition of "Authentic"**:
   - In accordance with forensic standards, no output may conclude an image is "authentic" or "real".
   - Three-way verdict policy:
     - $\hat{p}_{cal} \le t_{low} \implies$ **"NOT FLAGGED"**
     - $\hat{p}_{cal} \ge t_{high} \implies$ **"LIKELY SYNTHETIC (StyleGAN-family)"**
     - $t_{low} < \hat{p}_{cal} < t_{high} \implies$ **"UNCERTAIN"**
   - Mandatory scope text on every output:
     > *"Validated only for StyleGAN-family synthetic faces. Modern generators (diffusion/closed APIs) are not validated; a NOT FLAGGED result is not proof of authenticity."*
3. **Threshold Selection & Performance**:
   - Primary reference thresholds set on clean validation reals ($N=2,990$):
     - **$t_{low} = 0.868233$** (guarantees Real Specificity $\ge 98.0\%$; empirical 97.99%)
     - **$t_{high} = 0.915556$** (guarantees Real False Positive Rate $\le 1.0\%$; empirical 1.00%)
   - **Empirical Detection Power (Plain Disclosure)**:
     - At $t_{high}$, clean fake recall is **69.80%** (StyleGAN3 fakes: **76.69%**, x140k fakes: **64.65%**).
     - Overall UNCERTAIN rate on clean validation is **4.83%**.
4. **Compression-Aware & Blur-Aware Uncertainty Band**:
   - Under fixed thresholds, JPEG compression causes real false positive rate to rise: **2.24% at q60** and **4.15% at q40**.
   - To maintain forensic integrity, an automated quality estimator detects JPEG quality $< 75$ and crop blur $< 51.5416$ (lowest validation decile), widening the uncertainty band to the degraded condition's native thresholds (`jpeg_q60` $t_{high} = 0.950636$, `jpeg_q40` $t_{high} = 0.976633$).
   - This restores real FPR to $\le 1.0\%$ across degraded conditions while notifying the user: *"degraded input: compression/blur-widened uncertainty band"*.
5. **Generalization & Limitation Disclosures**:
   - Single test-set evaluation:
     - `test_indist` ($N=4,488$): Real Specificity = **98.00%**, Real FPR = **1.24%**, Fake Recall = **77.43%**, UNCERTAIN = **2.54%**.
     - `test_xgen` ($N=16,191$): Real Specificity = **98.00%**, Real FPR = **1.24%**, Fake Recall = **63.13%**, UNCERTAIN = **7.26%**.
   - Outside evaluation point estimates (`C:\Dataset\outside`, $N=223$ usable):
     - Outside reals ($N=119$): NOT FLAGGED = **97.48%**, Real FPR = **1.68%**.
     - Outside fakes ($N=104$ modern diffusion/web): Fake Recall at $t_{high}$ = **1.92%**, NOT FLAGGED = **94.23%**.
     - **Explicit Finding**: Outside modern generative AI images are **NOT reliably detected** by the StyleGAN detector. Calibrated probabilities reflect the probability of StyleGAN-family artifacts, not general synthetic origin.

---

## 2. Integrity & Cryptographic Pre-Registration

| Artifact | Path | SHA-256 (Bytes on Disk) | Role |
| :--- | :--- | :--- | :--- |
| **Protocol v1** | `C:\Dataset\trained\step8_protocol.json` | `1d1105681c296615f70ea90928beea69c65ec39798196742aacc9b01e2719b5e` | Pre-registered calibration design before computing |
| **Protocol Addendum 1** | `C:\Dataset\trained\step8_protocol_addendum1.json` | `861e9e73f9d33660e6bd8c745943a2dd96006b3ee4dd6e2a3acf4719c4cd6751` | Verdict wording, adaptive band & reporting spec |
| **Validation Freeze** | `C:\Dataset\trained\step8_frozen.json` | `e959551f78e5f9dc8df0e1ecdd5f361e47d4f36fe8114cd5819b34d9d0208714` | Frozen validation results & parameters |
| **Production Weights** | `C:\Dataset\trained\harm128_aug_model.joblib` | `2c18f4a712c72f984871aa14a0edd041cae1727d3ace178ebe8610fbef0c71fe` | Immutable Step 5 production model bundle |
| **Production Config** | `C:\Dataset\trained\frozen_config.json` | `e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7` | Immutable baseline frozen configuration |
| **Decision Record** | `C:\Dataset\trained\primary_decision.json` | `9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83` | Immutable primary decision record |

---

## 3. Validation Calibration Study

### 3.1 Out-of-Fold 5-Fold GroupKFold Cross-Validation
Dataset: 6,483 unique validation images $\times 5$ conditions (`clean`, `jpeg_q60`, `jpeg_q40`, `downscale_05`, `blur_10`) = 32,415 samples (14,950 real copies, 17,465 fake copies). Folds split strictly on image ID so all versions of an image stay together.

| Model / Method | Out-of-Fold Log-Loss | Out-of-Fold Brier Score | Out-of-Fold ECE (15 bins) | Selection Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Uncalibrated Baseline** | 0.311005 | 0.092029 | 0.066078 | Pre-calibration baseline |
| **Platt Scaling (Sigmoid)** | **0.267318** | **0.081494** | **0.005284** | **SELECTED (Lowest Log-Loss)** |
| **Isotonic Regression** | 0.272008 | 0.081747 | 0.004545 | Rejected |

- **Platt Scaling Equation**:
  $$\hat{p}_{cal} = \frac{1}{1 + \exp(-(0.758660 \cdot s + 0.824283))}$$
  where $s = \text{decision\_function}(\text{scaler.transform}(X))$ is the raw model logit.

### 3.2 15-Bin Reliability Diagram (Full Validation Pool, $N=32,415$)

| Bin | Bin Range | Sample Count | Sample % | Mean Predicted Confidence | Empirical Positive Fraction | Absolute Gap $|\bar{y} - \bar{p}|$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | [0.0000, 0.0667] | 8,091 | 24.96% | 0.0174 | 0.0213 | 0.0039 |
| **2** | [0.0667, 0.1333] | 1,906 | 5.88% | 0.0969 | 0.0944 | 0.0025 |
| **3** | [0.1333, 0.2000] | 1,219 | 3.76% | 0.1647 | 0.1542 | 0.0105 |
| **4** | [0.2000, 0.2667] | 959 | 2.96% | 0.2327 | 0.2242 | 0.0085 |
| **5** | [0.2667, 0.3333] | 797 | 2.46% | 0.2999 | 0.3024 | 0.0024 |
| **6** | [0.3333, 0.4000] | 724 | 2.23% | 0.3670 | 0.3467 | 0.0203 |
| **7** | [0.4000, 0.4667] | 680 | 2.10% | 0.4342 | 0.4441 | 0.0099 |
| **8** | [0.4667, 0.5333] | 681 | 2.10% | 0.5006 | 0.4919 | 0.0087 |
| **9** | [0.5333, 0.6000] | 702 | 2.17% | 0.5669 | 0.5313 | 0.0356 |
| **10** | [0.6000, 0.6667] | 770 | 2.38% | 0.6332 | 0.6429 | 0.0096 |
| **11** | [0.6667, 0.7333] | 855 | 2.64% | 0.7021 | 0.7088 | 0.0067 |
| **12** | [0.7333, 0.8000] | 1,089 | 3.36% | 0.7675 | 0.7557 | 0.0118 |
| **13** | [0.8000, 0.8667] | 1,428 | 4.41% | 0.8356 | 0.8263 | 0.0093 |
| **14** | [0.8667, 0.9333] | 2,548 | 7.86% | 0.9038 | 0.9074 | 0.0036 |
| **15** | [0.9333, 1.0000] | 9,966 | 30.75% | 0.9791 | 0.9825 | 0.0035 |

The overall Expected Calibration Error across all 15 bins is **0.005998**, reflecting near-perfect alignment with true posterior probabilities.

---

## 4. Decision Policy & Degradation Drift

### 4.1 Fixed Primary Thresholds
- Set on clean validation reals ($N=2,990$):
  - **$t_{low} = 0.868233$** (Real Specificity $\ge 98.0\%$)
  - **$t_{high} = 0.915556$** (Real FPR $\le 1.0\%$)

### 4.2 Threshold Drift Table (Under Fixed vs. Native Thresholds)

| Condition | $N$ | Real Specificity | Real FPR | Fake Recall | Real UNCERTAIN | Fake UNCERTAIN | Total UNCERTAIN | Native $(t_{low}, t_{high})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **clean** | 6,483 | 97.99% | 1.00% | 69.80% | 1.00% | 8.10% | **4.83%** | `(0.868233, 0.915556)` |
| **jpeg_q60** | 6,483 | 96.45% | **2.24%** | 70.48% | 1.30% | 7.53% | **4.66%** | `(0.922782, 0.950636)` |
| **jpeg_q40** | 6,483 | 93.08% | **4.15%** | 74.69% | 2.78% | 7.10% | **5.11%** | `(0.955197, 0.976633)` |
| **downscale_05** | 6,483 | 99.33% | 0.37% | 48.47% | 0.30% | 9.53% | **5.28%** | `(0.729570, 0.827210)` |
| **blur_10** | 6,483 | 99.57% | 0.20% | 40.02% | 0.23% | 9.79% | **5.38%** | `(0.655519, 0.787544)` |
| **pooled** | 32,415 | 97.28% | 1.59% | 60.69% | 1.12% | 8.41% | **5.05%** | `(0.900117, 0.942451)` |

### 4.3 Compression-Aware Band Restoration
When JPEG quality $< 75$ or blur $< 51.5416$, the adaptive band raises $t_{high}$ to the condition's native threshold:
- At JPEG q60: $t_{high} \to 0.950636 \implies$ Real FPR drops from 2.24% to **0.97%** ($\le 1.0\%$).
- At JPEG q40: $t_{high} \to 0.976633 \implies$ Real FPR drops from 4.15% to **0.97%** ($\le 1.0\%$).
- At blur_10: $t_{low} \to 0.655519 \implies$ Real Specificity restored to **98.00%**.

---

## 5. Single Test-Set & Outside Evaluations

### 5.1 Test-Set Performance (Single Independent Run)

| Split | $N$ | Real Specificity ($p \le t_{low}$) | Real FPR ($p \ge t_{high}$) | Fake Recall ($p \ge t_{high}$) | Real UNCERTAIN | Fake UNCERTAIN | Total UNCERTAIN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **test_indist** (SG3) | 4,488 | 98.00% | 1.24% | **77.43%** | 0.77% | 6.10% | **2.54%** |
| **test_xgen** (x140k) | 16,191 | 98.00% | 1.24% | **63.13%** | 0.77% | 8.74% | **7.26%** |

### 5.2 Outside Set Point Estimates (`C:\Dataset\outside`)
Evaluated on 223 usable outside images (119 real, 104 fake modern AI generated):
- **Outside Reals ($N=119$)**:
  - NOT FLAGGED ($p \le t_{low}$): **97.48%** (116 / 119)
  - UNCERTAIN: **0.84%** (1 / 119)
  - Real FPR ($p \ge t_{high}$): **1.68%** (2 / 119)
- **Outside Fakes ($N=104$)**:
  - LIKELY SYNTHETIC / Fake Recall ($p \ge t_{high}$): **1.92%** (2 / 104)
  - UNCERTAIN: **3.85%** (4 / 104)
  - NOT FLAGGED ($p \le t_{low}$): **94.23%** (98 / 104)
- **Conclusion**: The detector exhibits severe false-negative collapse on outside modern generators, identifying fewer than 2% of modern AI fakes. This empirical result necessitates the prominent scope disclaimer.

---

## 6. Production Backend Implementation

1. **Rejection Policy (`module3/policy.py`)**:
   - `validate_input_image`: Rejects corrupt images or $< 64\text{ px}$ (`INVALID`).
   - `filter_and_validate_faces`: Rejects images with 0 faces (`NO_FACE`) or all faces $< 40\text{ px}$ (`FACE_TOO_SMALL`).
   - `assert_no_prohibited_terms`: Enforces absence of `"authentic"` or `"real"` from conclusions.
2. **Sensitivity Heatmap (`module3/heatmap.py`)**:
   - Generates 169-patch occlusion map (32px patch, 16px stride) over 224x224 crop.
   - Measures drop in classifier score $\Delta s = \max(0, s_0 - s_{occ})$.
   - Blends with original crop and watermarks label: `"sensitivity map, not proof"`.
   - **Latency**: Mean runtime of **0.180 seconds** per image (GPU batched).
3. **Inference Pipeline v2 (`module3/inference.py`)**:
   - Fully backward-compatible: raw probability equality verified against v1 on 50 manifest IDs (**max difference: 0.0000000000e+00**).
   - Multi-face scoring returns per-face dicts with individual calibrated probabilities and verdicts.

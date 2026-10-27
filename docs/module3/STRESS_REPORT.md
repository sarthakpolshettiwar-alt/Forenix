# Forenix Module 3: Deepfake Detection — Step 6 Stress & Generalization Report

**Document Version:** 1.0  
**Date:** October 27, 2026  
**Environment:** `C:\envs\forenix_gpu\Scripts\python.exe` (Python 3.12.10, PyTorch 2.6.0+cu124, CUDA 12.4)  
**Repository Branch:** `module3-deepfake`  
**Execution Context:** Standalone Forensic Workstation (NVIDIA RTX 3050 A Laptop GPU, 4GB VRAM)  
**Pre-Registered Frozen Hashes:**
- `frozen_config.json`: `e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7`
- `primary_decision.json`: `9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83`
- Aug-Trained Model Bundle: `C:\Dataset\trained\harm128_aug_model.joblib` (`2c18f4a712c72f984871aa14a0edd041cae1727d3ace178ebe8610fbef0c71fe`)

---

## 1. Executive Summary

This report evaluates the **frozen primary model** (`harm128`, feature set `concat_last4` [3072-d], $C=0.01$, data-augmentation trained per `primary_decision.json`) on two stress regimes:
1. **Outside Real-World Images:** 230 uncurated social media and web images (124 real, 106 fake) completely external to development and never seen during training or tuning.
2. **Degraded In-Distribution & Cross-Generator Test Sets:** 17,684 unique test images (`test_indist` [4,488] and `test_xgen` [16,191]) systematically degraded across 5 transmission and compression conditions (JPEG q70, JPEG q50, 0.5x downscale+upscale, Gaussian blur $\sigma=1.0$, and WhatsApp-like resizing/compression).

### Key Findings & Verdicts
- **Generalization to Outside Images:** On accepted images, the model achieves ROC-AUC **0.6358** [0.5602, 0.7065] (cluster bootstrap) and **0.6000** Average Precision. At the frozen provisional threshold ($\tau = 0.509725$, calibrated for 95% specificity on clean validation reals), real specificity is **96.64%** [93.28%, 99.16%], but fake recall is only **16.35%** [09.62%, 24.04%]. **The model does not reliably detect these images.**
- **Non-Face Rejection Robustness:** Across 500 synthetic and neutral non-face inputs (flat gray, uniform/Gaussian noise, text documents, data charts, and natural objects), the two-tier rejection gate (`no_face` and `face_too_small` <40px) rejected **497 / 500 (99.4%)** images with 0 false accepts on non-photographic inputs and 3 false accepts on high-frequency natural scene textures.
- **Robustness to Compression & Transmission:** On `test_indist` and `test_xgen`, the frozen feature extractor exhibits strong representation stability, maintaining ROC-AUC above **0.951** across all 5 degradation conditions (down from clean baseline 0.9857 on `test_indist` and 0.9679 on `test_xgen`). However, threshold drift occurs: JPEG compression shifts prediction probabilities upward (lowering specificity from 94.72% to 87.38%), whereas spatial smoothing/blurring shifts scores downward (lowering fake recall from 84.44% to 64.44%).
- **Metadata Shortcut Warning:** A 5-fold cluster-grouped Decision Tree ($depth=3$) on non-visual image metadata (file size, width, height, aspect ratio) predicts real vs fake with ROC-AUC **0.9184**, well above the 0.70 threshold. When evaluated on the container-isolated subset of Screenshot-named images (119 real, 73 fake), visual-only ROC-AUC is **0.6746** [0.5949, 0.7522] with fake recall of **19.18%**.

---

## 2. Phase 0: Outside Dataset Inventory & Properties

The outside evaluation set consists of 230 total images located at `C:\Dataset\outside\`:
- **Real:** 124 files in `C:\Dataset\outside\real`
- **Fake:** 106 files in `C:\Dataset\outside\fake`

None of the image IDs or filenames appear in `manifest_faces.csv` or any training partition.

### Inventory Breakdown

| Metric | Real Set ($N=124$) | Fake Set ($N=106$) | Combined ($N=230$) |
| :--- | :--- | :--- | :--- |
| **Generators** | mixed/unknown | mixed/unknown | mixed/unknown |
| **Extensions** | `.png`: 124 (100.0%) | `.png`: 73 (68.9%), `.webp`: 29 (27.4%), `.jpeg`: 4 (3.8%) | `.png`: 197, `.webp`: 29, `.jpeg`: 4 |
| **Filename Patterns** | `Screenshot*`: 124 (100.0%) | `Screenshot*`: 73 (68.9%), Web/Hash/ID: 25 (23.6%), `WhatsApp*`: 4 (3.8%), Short Name: 4 (3.8%) | `Screenshot*`: 197, Other Web: 33 |
| **Width (min / median / max)** | 107 / 382 / 788 px | 180 / 701 / 1145 px | 107 / 512 / 1145 px |
| **Height (min / median / max)** | 200 / 453 / 742 px | 180 / 658 / 853 px | 180 / 542 / 853 px |
| **Aspect Ratio (W/H median)** | 0.81 (predominantly vertical mobile screenshots) | 1.00 (predominantly square web crops) | 0.88 |

> [!NOTE]
> **Label-Noise & Ethical Notice:** Outside "real" images are social-media screenshots that may include cosmetic beauty filters, digital retouching, or mobile compression. Outside "fake" images originate from unknown, in-the-wild generative models and web sources; labels reflect documented acquisition assumptions. No human individual in any image is named, identified, or described in this repository.

---

## 3. Phase 2: Non-Face Rejection Stress Tests

To ensure the production inference backend (`module3/inference.py`) refuses to score non-face inputs, 500 synthetic, graphic, and natural non-face images were generated and evaluated:
1. **Flat Gray:** 100 images with uniform intensity ($[0, 255]$) and varied dimensions ($[120, 800]$ px).
2. **Random Noise:** 100 images (50 uniform noise, 50 Gaussian noise $\mu \in [50, 200], \sigma \in [20, 60]$).
3. **Text Documents:** 100 synthetic document/code screenshots with diverse fonts, backgrounds, and contrast.
4. **Data Charts:** 100 matplotlib figures (line graphs, bar charts, scatter plots, correlation heatmaps).
5. **Natural Object Photos:** 100 photographic crops of natural scenes, architecture, and textures from local standard datasets.

### Rejection Performance

| Category | Input Count | No Face Detected | Face Too Small (<40px) | Total Rejected | Rejection Rate (%) | False Accepts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_gray` | 100 | 100 | 0 | 100 | **100.0%** | 0 |
| `random_noise` | 100 | 100 | 0 | 100 | **100.0%** | 0 |
| `text_only` | 100 | 100 | 0 | 100 | **100.0%** | 0 |
| `chart_screenshot` | 100 | 100 | 0 | 100 | **100.0%** | 0 |
| `object_photo` | 100 | 97 | 0 | 97 | **97.0%** | 3 |
| **Total / Overall** | **500** | **497** | **0** | **497** | **99.4%** | **3** |

### False Accept Audit
3 natural object crops triggered false face detections in the short-range detector:
- `object_076`: Box `(158, 66, 49, 49)`, $P(\text{fake}) = 0.0000 \implies$ classified as real.
- `object_080`: Box `(165, 57, 57, 57)`, $P(\text{fake}) = 0.0000 \implies$ classified as real.
- `object_099`: Box `(176, 189, 57, 57)`, $P(\text{fake}) = 0.0215 \implies$ classified as real.

All 3 false accepts occurred on organic foliage/tile textures, had very small face boxes ($< 60$ px), and yielded probabilities near zero ($P \le 0.0215$). All 3 images were preserved in `C:\Dataset\outside_checks\false_accepts\` for examiner review.

---

## 4. Phase 3: Outside Dataset Evaluation

### 4.1 Near-Duplicate Clustering
To guard against optimistic confidence intervals caused by near-duplicate web captures, images within each class were clustered using:
- Perceptual Hash (pHash, 64-bit, hash size 8) Hamming distance $\le 8$, **OR**
- CLIP `harm128` embedding cosine similarity $> 0.95$.

**Clustering Results:**
- **Real:** 124 images partitioned into **124 distinct clusters** (all clusters of size 1).
- **Fake:** 106 images partitioned into **106 distinct clusters** (all clusters of size 1).
- *Finding:* No near-duplicate pairs or burst-capture clusters were detected under these thresholds. Five contact sheets representing the largest clusters were saved to `C:\Dataset\outside_checks\cluster_examples\`.

### 4.2 Rejection Handling & Reject Table
In production, images failing detection or having faces under 40 px are returned as `REJECT` without classification.

| Class | Total Images | No Face Detected | Face Too Small (<40px) | Total Rejections | Reject Rate (%) | Accepted Images | Accuracy Incl. Rejects as Errors (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real** | 124 | 3 | 2 | 5 | 4.03% | 119 | 92.74% (115/124) |
| **Fake** | 106 | 0 | 2 | 2 | 1.89% | 104 | 16.04% (17/106) |
| **Overall** | **230** | **3** | **4** | **7** | **3.04%** | **223** | **57.39% (132/230)** |

*Reject Handling Rule:* For real images, a rejection counts as an error ($119 \text{ accepted} \times 96.64\% \text{ spec} = 115 \text{ correct} \implies 115/124 = 92.74\%$). For fake images, a rejection counts as an error ($104 \text{ accepted} \times 16.35\% \text{ recall} = 17 \text{ correct} \implies 17/106 = 16.04\%$). Overall accuracy including rejects as errors is **57.39%**.

### 4.3 Multi-Face Breakdown
- Real images with $> 1$ face: **4 / 124 (3.2%)**
- Fake images with $> 1$ face: **0 / 106 (0.0%)**

### 4.4 Outside Performance Comparison (Accepted Images, $N=223$)

Metrics are evaluated using the pre-registered provisional threshold ($\tau = 0.509725$). All primary confidence intervals are computed via **1,000-resample Cluster Bootstrap** (stratified by class); image-level bootstrap CIs are also provided and labeled as optimistic.

| Metric | Aug-Trained Model (Headline / Max Face) [Cluster Bootstrap 95% CI] | Aug-Trained Model (Largest Face Score) [Cluster Bootstrap 95% CI] | Clean-Trained Model (Headline Max Face) [Cluster Bootstrap 95% CI] | Optimistic Image-Level Bootstrap CI (Aug Headline) |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | **0.6358** [0.5602, 0.7065] | **0.6381** [0.5621, 0.7081] | **0.6416** [0.5682, 0.7150] | [0.5571, 0.7067] |
| **Average Precision** | **0.6000** [0.5284, 0.6872] | **0.6038** [0.5310, 0.6953] | **0.5674** [0.5091, 0.6392] | [0.5025, 0.7061] |
| **Real Specificity** | **96.64%** [93.28%, 99.16%] | **96.64%** [93.28%, 99.16%] | **68.07%** [59.66%, 76.47%] | [93.22%, 99.20%] |
| **Fake Recall** | **16.35%** [09.62%, 24.04%] | **16.35%** [09.62%, 24.04%] | **51.92%** [42.31%, 61.54%] | [09.89%, 23.23%] |
| **Balanced Accuracy** | **56.49%** [52.95%, 60.10%] | **56.49%** [52.95%, 60.10%] | **59.99%** [53.48%, 66.51%] | [52.47%, 60.47%] |
| **Accuracy** | **59.19%** [55.61%, 63.23%] | **59.19%** [55.61%, 63.23%] | **60.54%** [53.81%, 67.26%] | [52.47%, 65.47%] |

> [!CAUTION]
> **Honest-Wording Verdict:** Because the outside ROC-AUC is only **0.6358** and fake recall at the operational threshold is only **16.35%**, **the model does not reliably detect these images.** While specificity remains high (96.64%), out-of-domain wild synthetic faces fail to trigger the classifier.

### 4.5 Metadata Shortcut Test
A shallow Decision Tree (maximum depth 3) was trained using 5-fold cross-validation (`GroupKFold` grouped by cluster ID) strictly on non-visual container metadata: `[file_size, width, height, is_jpeg, is_png, is_webp, aspect_ratio, is_screenshot]`.

- **5-Fold Cross-Validation ROC-AUC:** **0.9184**
- **Feature Importances:**
  - `aspect_ratio`: 0.5190
  - `file_size`: 0.2068
  - `height`: 0.1822
  - `width`: 0.0919
  - All file-format flags: 0.0000

> [!WARNING]
> **Metadata Shortcut Warning:** The metadata cross-validation ROC-AUC of **0.9184** dramatically exceeds the 0.70 threshold. The outside evaluation set possesses an inherent container shortcut (real images are exclusively vertical mobile screenshots while fake images include square web crops). Raw file properties could achieve >91% discrimination without examining visual content.

### 4.6 Screenshot-Named Subset Evaluation (Removing Container Bias)
To measure true visual discrimination independent of container geometry and file types, the model was evaluated on the subset of images named with the `Screenshot*` prefix (119 real, 73 fake accepted images; all PNG screenshots):

| Metric | Screenshot Subset ($N=192$) [Cluster Bootstrap 95% CI] |
| :--- | :---: |
| **ROC-AUC** | **0.6746** [0.5949, 0.7522] |
| **Average Precision** | **0.5395** [0.4588, 0.6553] |
| **Real Specificity** | **96.64%** [93.28%, 99.16%] |
| **Fake Recall** | **19.18%** [10.92%, 28.77%] |
| **Accuracy** | **67.19%** [63.02%, 71.35%] |

*Observation:* When container bias is eliminated, ROC-AUC improves slightly from 0.6358 to **0.6746**, and fake recall rises from 16.35% to **19.18%**. Nonetheless, detection sensitivity remains poor. Contact sheets of correct and incorrect predictions were saved to `C:\Dataset\outside_checks\prediction_examples\`.

---

## 5. Phase 4: Degraded Test Set Evaluation

The frozen aug-trained model was evaluated on the full test manifest across `test_indist` (4,488 images: 2,995 reals, 1,493 sg3 fakes) and `test_xgen` (16,191 images: 2,995 reals, 13,196 x140k fakes) under 5 standard transmission degradations. All 17,684 unique test images were processed in chunks of 3,000.

### Degradation Results Table

| Degradation Condition | `test_indist` AUC [95% CI] | `test_indist` Spec (%) | `test_indist` Rec (%) | `test_xgen` AUC [95% CI] | `test_xgen` Spec (%) | `test_xgen` Rec (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | 0.9857 [0.9829, 0.9883] | 94.72% | 93.64% | 0.9679 [0.9648, 0.9709] | 94.72% | 84.44% |
| **JPEG Quality 70** | 0.9790 [0.9751, 0.9824] | 92.55% | 92.03% | 0.9601 [0.9565, 0.9636] | 92.55% | 85.45% |
| **JPEG Quality 50** | 0.9726 [0.9683, 0.9768] | 87.38% | 94.37% | 0.9514 [0.9474, 0.9552] | 87.38% | 88.44% |
| **Downscale 0.5x + Upscale** | 0.9784 [0.9749, 0.9818] | 97.83% | 79.04% | 0.9630 [0.9599, 0.9662] | 97.83% | 71.55% |
| **Gaussian Blur ($\sigma=1.0$)** | 0.9749 [0.9710, 0.9786] | 98.40% | 72.34% | 0.9624 [0.9591, 0.9657] | 98.40% | 64.44% |
| **WhatsApp-like Chain** | 0.9771 [0.9728, 0.9807] | 91.09% | 93.57% | 0.9558 [0.9522, 0.9592] | 91.09% | 86.22% |

### Threshold Drift Analysis
1. **Compression Drift (JPEG q70, q50, WhatsApp):**
   - High-frequency DCT quantization introduces block artifacts that the model mistakes for synthetic generation cues.
   - Specificity systematically drops (from 94.72% clean down to 92.55% at q70, 91.09% under WhatsApp, and 87.38% at q50).
   - Concurrently, fake recall appears to rise (up to 88.44% on `test_xgen`), but this is an artifact of the score distribution shifting uniformly upward toward the positive decision threshold.
2. **Smoothing Drift (Downscale 0.5x, Blur $\sigma=1.0$):**
   - Spatial smoothing eliminates pixel-level high-frequency artifact spectra.
   - Scores shift downward toward real: specificity increases up to 98.40%, but fake recall suffers severely (dropping from 84.44% clean down to 71.55% under downscaling and 64.44% under blur).
3. **Representation Robustness:**
   - Despite operating-point drift, ranking discriminability remains exceptionally high (AUC $\ge 0.972$ on `test_indist` and $\ge 0.951$ on `test_xgen`), confirming that the frozen CLIP feature space preserves core generative cues across all tested degradations.

---

## 6. Plain Verdicts

1. **Does it generalize beyond StyleGAN?**
   - **Verdict:** **No.** While the model generalizes across generators within the StyleGAN architecture family (`test_xgen` StyleGAN2/x140k AUC 0.9679), it fails on arbitrary web and social-media synthetic images (outside AUC 0.6358, recall 16.35%). **The model does not reliably detect these images.**
2. **What does it do on non-face inputs?**
   - **Verdict:** The two-stage input filter robustly suppresses non-faces (99.4% rejection rate). Synthetic flat patterns, text documents, and data figures are rejected with 100% reliability. Textured organic objects trigger occasional false face detections ($< 3\%$) but score near zero probability.
3. **How does it behave under compression and transmission?**
   - **Verdict:** The representation is highly robust to degradation (AUC stays $> 0.95$). However, fixed provisional thresholds drift significantly: compression inflates false alarms, whereas blurring and downscaling suppress recall.

---

## 7. Operational Limitations

1. **Failure on Wild Generative Media:** Current linear probe weights are strictly tuned to StyleGAN artifact geometries. Diffusion-based generators, modern face swappers, and heavily filtered web media cannot be reliably detected by this checkpoint.
2. **Calibration Brittleness Under Transmission:** Using a fixed threshold calibrated on pristine uncompressed faces results in unacceptable false alarm rates on compressed social media uploads (FPR rises to 12.6% under JPEG q50).
3. **Container & Framing Shortcut Vulnerability:** As demonstrated by the 0.9184 metadata CV AUC, real-world forensic datasets frequently contain collection shortcuts that must be audited before trusting benchmark numbers.

---

## 8. What This Means for Step 7 and Step 9

### Implications for Step 7 (Calibration & Operating Points)
1. **A Single Threshold is Insufficient:** The provisional threshold ($\tau = 0.5097$) exhibits severe operational drift across transmission regimes. Step 7 cannot rely on a single global decision cutoff.
2. **Degradation-Aware Calibration:** Calibration curves and decision thresholds must be parameterized by detected image quality metrics (e.g. estimated JPEG quality factor or blur kernel width) to maintain a certified false positive rate ($FPR \le 5\%$ or $1\%$).
3. **Conservative High-Specificity Thresholds:** Because outside recall is only 16.35% at 95% specificity, tightening the operating point to 99% specificity would drive outside recall near zero. Step 7 must define an explicit "indeterminate / examiner review" zone rather than forcing binary decisions.

### Implications for Step 9 (Production Forensic Engine & User Interface)
1. **Mandatory Input Rejection Banner:** The pipeline in `module3/inference.py` must retain the strict `no_face` and `face_too_small` rejections, preventing users from attempting to score arbitrary documents or non-face photos.
2. **Multi-Face Breakdown Display:** The user interface must present per-face bounding boxes and confidence scores rather than a solitary scalar, allowing examiners to inspect each subject independently.
3. **Explicit Disclaimer & Scope Limitation:** The forensic report generated by Step 9 must explicitly state: *"This detector is calibrated for StyleGAN-family synthetic faces. In-the-wild diffusion or social-media fakes may not trigger detection; negative findings must not be taken as proof of authenticity."*

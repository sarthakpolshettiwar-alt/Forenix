# Forenix Module 3: Deepfake Detection — Face Extraction & Audit Report

**Step 3: Face Detection, Extraction (3 Crop Variants), Failure Bias, and Shortcut Re-Audit**  
**Execution Timestamp:** 2026-10-16T16:15:00  
**Environment:** `C:\envs\forenix_gpu\Scripts\python.exe` (Python 3.12.10, MediaPipe 1.1.1, OpenCV 4.10.0, Pillow 11.0.0, Scikit-Learn 1.6.0, SciPy 1.14.1)  
**Fixed Seed:** 42  

---

## 1. Required Configuration

The pipeline runs with the following locked configuration parameters:
- **`DETECTOR`**: `blaze_face_short_range.tflite @ min_confidence 0.5` (detections finalized in `C:\Dataset\manifests\detections.csv`)
- **`MIN_FACE_PX`**: 40 px (documented deviation from spec value 32 px; justified because the smallest real face box in the dataset is 56 px; exactly 0 images affected)
- **`CROP_MARGIN`**: 0.30 (30% boundary expansion around face center)
- **`OUT_SIZE`**: 224 ($224 \times 224$ pixels)
- **`JPEG_Q`**: 90 with 4:2:0 chroma subsampling (`subsampling=2`)
- **`RESAMPLE`**: `PIL Image.Resampling.BICUBIC`
- **`SEED`**: 42
- **`PNG compress_level`**: 6

---

## 2. Detector Evaluation & Selection Evidence (Phase 1)

Evaluated across a 600-image balanced stratified sample from all 5 dataset strata (100 each from FFHQ real, x140k real, SG3 real, SG3 fake, x140k fake, plus 100 random remainder):

| Config | Overall Detection Rate | Median Confidence | Images with 2+ Faces | (ffhq, 0) Rate | (sg3, 0) Rate | (sg3, 1) Rate | (x140k, 0) Rate | (x140k, 1) Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`short_range@0.5`** | **100.00%** (600/600) | **0.9307** | **7** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| `short_range@0.3` | **100.00%** (600/600) | 0.9307 | 37 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `full_range@0.5` | **98.67%** (592/600) | 0.7405 | 1 | 99.1% | 96.4% | 99.2% | 99.1% | 99.3% |
| `full_range@0.3` | **100.00%** (600/600) | 0.7396 | 3 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

- **Selection:** `short_range@0.5` selected for 100% coverage, highest median confidence, and minimal false background detections.
- **Reference Contact Sheets:** 24 contact sheets in `C:\Dataset\faces_checks\detector_sample\` (12 successes, 12 challenging/failure cases).

---

## 3. Manifest In-Place Edit & Test Split Integrity Note

To guarantee zero leakage and exact real-set identity across both test splits, ambiguous real test images were purged from `manifest.csv`:
- **Current `manifest.csv` SHA256:** `9f48c27582aeedac96f69e0caa300b5cda219faae7c7564deae3116be071c859`
- **Backup `manifest_backup_before_step3_crops.csv` SHA256:** `35c5e9b231de6460eeb687752d4ec075727684c826cd9feab8360f7b5969b2c7`
- **Row Counts:** 48,151 $\to$ **48,139 rows** (difference: exactly 12 rows).
- **Difference Set Proof:** The ONLY difference between the backup and current manifest is the 6 real IDs across 2 test splits (`test_indist` and `test_xgen`, total 12 rows), all of which exhibited `multi_face_ambiguous` detection status:
  - `img_008498` (`ffhq`, label 0)
  - `img_010224` (`ffhq`, label 0)
  - `img_047478` (`sg3`, label 0)
  - `img_049387` (`sg3`, label 0)
  - `img_016607` (`x140k`, label 0)
  - `img_022467` (`x140k`, label 0)
- **Superseded Note:** All split counts previously recorded in `docs/module3/DATA_REPORT.md` are officially superseded by this manifest change.
- **Shared Test Split Reals:** `test_indist` and `test_xgen` now share an identical set of exactly **2,995 real IDs**.

---

## 4. Detection Pass Status Accounting (`detections.csv`)

Executed across all **45,150 unique images** in `manifest.csv`:
- **Unique IDs:** 45,150
- **Duplicate IDs:** 0

| Detection Status | Unique Images | Percentage | Criteria |
| :--- | :--- | :--- | :--- |
| **`ok`** | **45,094** | **99.876%** | Single clean face box ($\ge 40\text{px}$, $Conf \ge 0.5$) |
| **`multi_face_ambiguous`** | **52** | **0.115%** | $\ge 2$ faces detected and $\|Conf_1 - Conf_2\| \le 0.15$ |
| **`no_face`** | **4** | **0.009%** | 0 faces detected ($Conf < 0.5$) |
| **`too_small`** | **0** | **0.000%** | Face box $< 40\text{px}$ (smallest detected was 56 px) |
| **`unreadable`** | **0** | **0.000%** | Corrupt/unopenable files |
| **Total** | **45,150** | **100.000%** | Complete dataset coverage |

- **Boundary Checks:** 84 boxes touched or exceeded original image boundaries; 42 boxes strictly exceeded original image boundaries. Handled seamlessly by edge-replicated padding.

---

## 5. Three Face Crop Variants & Processing Pipeline

### Shared Crop Geometry
- **Center:** Face bounding box center ($cx = x + w/2, cy = y + h/2$).
- **Side Length:** $side = \text{round}(\max(w, h) \times (1 + 2 \times 0.30))$.
- **Region:** Exact square $[x_1 : x_1 + side, y_1 : y_1 + side]$.
- **Edge Replication:** If the crop box extends beyond the image canvas, pixels outside are filled using edge-replicated padding (`numpy.pad(mode='edge')`). Black padding and clamp-and-stretch are strictly avoided.
- **Pre-run Validation:** Verified on 200 random `ok` IDs that $|width - height| = 0$ (maximum difference is exactly 0 px). 8 example crops generated and saved in `C:\Dataset\faces_checks\crop_geometry_examples\`.

### Three Pure Variant Functions
1. **`raw`**: Square crop from original PIL image $\to$ resize to $224 \times 224$ (`BICUBIC`).
2. **`harm`**: Full original image re-encoded to JPEG quality 90 (4:2:0 subsampling) in memory, decoded back $\to$ square crop $\to$ resize to $224 \times 224$ (`BICUBIC`).
3. **`harm128`**: Square crop from original PIL image $\to$ resize to $128 \times 128$ (`BICUBIC`) $\to$ re-encode to JPEG quality 90 (4:2:0) in memory $\to$ decode back $\to$ resize to $224 \times 224$ (`BICUBIC`).

All variants are saved to `C:\Dataset\faces\<variant>\<real|fake>\<id>.png` as PNG (`compress_level=6`).

---

## 6. Accounting & On-Disk Audit Verification

### Accounting `verify()` Output
```text
n_input_unique_ids: 45150 == (n_ok: 45094 + n_no_face: 4 + n_too_small: 0 + n_unreadable: 0 + n_multi_face_ambiguous: 52)
Directory PNG listings:
  Variant 'raw':     45,094 files
  Variant 'harm':    45,094 files
  Variant 'harm128': 45,094 files
Accounting status: PASS
```

### Full On-Disk Integrity Audit (135,282 Files Audited)
Every file across all three variants was opened and verified for dimensions, color mode, and readability:
- **`raw`** (45,094 files): 0 corrupt, 0 wrong size, 0 wrong mode (checked in 8.63s)
- **`harm`** (45,094 files): 0 corrupt, 0 wrong size, 0 wrong mode (checked in 9.31s)
- **`harm128`** (45,094 files): 0 corrupt, 0 wrong size, 0 wrong mode (checked in 7.76s)
- **Overall Total:** **135,282 files checked | Corrupt: 0 | Wrong size: 0 | Wrong mode: 0**

---

## 7. Padding Fraction & Upscale Factor Distribution

| Source | Label | Total OK Crops | Upscale > 1.5 | Pct > 1.5 | Pad Mean | Pad p95 | Pad Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ffhq`** | Real (0) | 5,967 | 5,958 | 99.85% | 0.1169 | 0.2377 | 0.3444 |
| **`sg3`** | Real (0) | 6,919 | 0 | 0.00% | 0.1239 | 0.2407 | 0.3833 |
| **`sg3`** | Fake (1) | 9,950 | 0 | 0.00% | 0.1220 | 0.2271 | 0.3679 |
| **`x140k`** | Real (0) | 7,062 | 0 | 0.00% | 0.1250 | 0.2424 | 0.3767 |
| **`x140k`** | Fake (1) | 15,196 | 1 | 0.01% | 0.1261 | 0.2276 | 0.3536 |

- **Real vs Fake Padding Comparison:**
  - Overall Real Padding: Mean = **0.1222**, p95 = **0.2399**, Max = **0.3833** (98.20% have $>0$ padding)
  - Overall Fake Padding: Mean = **0.1244**, p95 = **0.2274**, Max = **0.3679** (99.67% have $>0$ padding)
  - Absolute Difference: Mean padding difference is only **0.0022** (0.22 percentage points). Padding is balanced between real and fake.
- **Upscale Factor Note:** `ffhq` images have an original resolution of $128 \times 128$, resulting in face boxes $\approx 80\text{--}120\text{ px}$. When resized to $224 \times 224$, upscale factor is $\approx 1.86 > 1.5$. In contrast, SG3 and 140k are $256 \times 256$ or larger.

---

## 8. Detection-Failure Bias Analysis

### Failure Rates & Modes by Subgroup

| Source | Label | Total | OK | Failed | Fail Rate | `multi_face_ambiguous` | `no_face` | `too_small` | `unreadable` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`ffhq`** | Real (0) | 5,979 | 5,967 | 12 | 0.201% | 12 | 0 | 0 | 0 |
| **`sg3`** | Real (0) | 6,939 | 6,919 | 20 | 0.288% | 19 | 1 | 0 | 0 |
| **`sg3`** | Fake (1) | 9,954 | 9,950 | 4 | 0.040% | 1 | 3 | 0 | 0 |
| **`x140k`** | Real (0) | 7,082 | 7,062 | 20 | 0.282% | 20 | 0 | 0 | 0 |
| **`x140k`** | Fake (1) | 15,196 | 15,196 | 0 | 0.000% | 0 | 0 | 0 | 0 |

### Hypothesis Testing (Contingency Tables)

- **Source `sg3`:**
  - Contingency Table $[[\text{OK}, \text{Failed}]]$: Real = $[6919, 20]$, Fake = $[9950, 4]$
  - Chi-Square: $\chi^2 = 16.0263$, $p = 6.2468 \times 10^{-5}$
  - Fisher Exact: Odds-Ratio = $0.1391$, $p = 3.0159 \times 10^{-5}$
- **Source `x140k`:**
  - Contingency Table $[[\text{OK}, \text{Failed}]]$: Real = $[7062, 20]$, Fake = $[15196, 0]$
  - Chi-Square: $\chi^2 = 39.8621$, $p = 2.7253 \times 10^{-10}$
  - Fisher Exact: Odds-Ratio = $0.0000$, $p = 1.0905 \times 10^{-10}$
- **Overall Real vs Fake:**
  - Contingency Table $[[\text{OK}, \text{Failed}]]$: Real = $[19948, 52]$, Fake = $[25146, 4]$
  - Overall Real Failure Rate: **0.260%** (52/20,000)
  - Overall Fake Failure Rate: **0.016%** (4/25,150)
  - Chi-Square: $\chi^2 = 51.6320$, $p = 6.6940 \times 10^{-13}$
  - Fisher Exact: Odds-Ratio = $0.0610$, $p = 2.0586 \times 10^{-14}$

### Failure-Bias Plain-Words Verdict
- **Statistical Significance:** Statistically significant ($p = 2.0586 \times 10^{-14} < 0.05$).
- **Practical Magnitude:** The absolute percentage-point difference is only **0.244 percentage points** ($0.260\%$ vs $0.016\%$). Since $0.244\% \ll 3.0$ percentage points, the bias is practically negligible.
- **Root Cause & Inference Policy:**
  - 51 of 52 multi-face failures are real images containing a secondary background face (e.g. bystanders or photos on walls).
  - Synthetic images (StyleGAN3, 140k Real/Fake) are single-subject portraits centered on a single head with zero background people.
  - What is lost: Real images with a visible secondary face are filtered out.
  - Inference Policy Recommendation: In production, images with multiple faces should not be discarded blindly; instead, each detected face should be evaluated independently or ranked by area/prominence.
- **Saved Failure Examples:**
  - 4 `no_face` cases saved to `C:\Dataset\faces_checks\failures\no_face_*.png`
  - 12 worst-class `multi_face_ambiguous` cases saved to `C:\Dataset\faces_checks\failures\multi_face_*.png`

### Final Split Breakdown Table

| Split | Label | Source | OK Count | Failure Count | Total |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`test_indist`** | Real (0) | ffhq | 895 | 0 | 895 |
| **`test_indist`** | Real (0) | sg3 | 1,039 | 0 | 1,039 |
| **`test_indist`** | Real (0) | x140k | 1,061 | 0 | 1,061 |
| **`test_indist`** | Fake (1) | sg3 | 1,493 | 0 | 1,493 |
| **`test_xgen`** | Real (0) | ffhq | 895 | 0 | 895 |
| **`test_xgen`** | Real (0) | sg3 | 1,039 | 0 | 1,039 |
| **`test_xgen`** | Real (0) | x140k | 1,061 | 0 | 1,061 |
| **`test_xgen`** | Fake (1) | x140k | 13,196 | 0 | 13,196 |
| **`train`** | Real (0) | ffhq | 4,177 | 8 | 4,185 |
| **`train`** | Real (0) | sg3 | 4,844 | 13 | 4,857 |
| **`train`** | Real (0) | x140k | 4,942 | 15 | 4,957 |
| **`train`** | Fake (1) | sg3 | 6,964 | 4 | 6,968 |
| **`val`** | Real (0) | ffhq | 895 | 2 | 897 |
| **`val`** | Real (0) | sg3 | 1,036 | 5 | 1,041 |
| **`val`** | Real (0) | x140k | 1,059 | 3 | 1,062 |
| **`val`** | Fake (1) | sg3 | 1,493 | 0 | 1,493 |
| **`val`** | Fake (1) | x140k | 2,000 | 0 | 2,000 |

Split integrity verified: 0 shared clusters, 0 shared SHA256 hashes between train and val/test; shared real IDs identical across both test splits (2,995 IDs).

---

## 9. Shortcut Re-Audit Results (Phase E)

Trained strictly on `split == 'train'`. Evaluated on `val`, `test_indist`, and `test_xgen`.  
All features contain **NO face content**:
- **Set M (Baseline):** `orig_width`, `orig_height`, `orig_is_jpeg`, `orig_file_size`
- **Set A:** Set M + `upscale_factor`, `crop_file_size`, `blur_lapvar`, `brightness`, `padded_fraction`
- **Set B (Pure Crop Non-Face):** `crop_file_size`, `blur_lapvar`, `brightness`

### Complete Results Table

| Variant | Set | Model | Eval Split | Accuracy | Balanced Acc | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`baseline`** | M | DecisionTree | val | 0.5354 | 0.5468 | 0.5487 |
| **`baseline`** | M | DecisionTree | test_indist | 0.7821 | 0.8209 | **0.8513** |
| **`baseline`** | M | DecisionTree | test_xgen | 0.1304 | 0.3524 | **0.3297** |
| **`baseline`** | M | LogisticRegression | val | 0.5317 | 0.5405 | 0.6430 |
| **`baseline`** | M | LogisticRegression | test_indist | 0.7685 | 0.8265 | **0.8416** |
| **`baseline`** | M | LogisticRegression | test_xgen | 0.1208 | 0.3265 | **0.4864** |
| **`raw`** | A | DecisionTree | val | 0.5433 | 0.5582 | 0.5597 |
| **`raw`** | A | DecisionTree | test_indist | 0.7903 | 0.8068 | **0.8670** |
| **`raw`** | A | DecisionTree | test_xgen | 0.1401 | 0.3788 | **0.3314** |
| **`raw`** | A | LogisticRegression | val | 0.5397 | 0.5498 | 0.5594 |
| **`raw`** | A | LogisticRegression | test_indist | 0.7814 | 0.8319 | **0.8793** |
| **`raw`** | A | LogisticRegression | test_xgen | 0.1260 | 0.3406 | **0.3167** |
| **`raw`** | B | DecisionTree | val | 0.5638 | 0.5783 | 0.6502 |
| **`raw`** | B | DecisionTree | test_indist | 0.7130 | 0.6822 | **0.7639** |
| **`raw`** | B | DecisionTree | test_xgen | 0.3309 | 0.5023 | 0.5667 |
| **`raw`** | B | LogisticRegression | val | 0.5237 | 0.5287 | 0.5404 |
| **`raw`** | B | LogisticRegression | test_indist | 0.6308 | 0.6470 | 0.6862 |
| **`raw`** | B | LogisticRegression | test_xgen | 0.3551 | 0.4493 | 0.4334 |
| **`harm`** | A | DecisionTree | val | 0.5459 | 0.5603 | 0.5607 |
| **`harm`** | A | DecisionTree | test_indist | 0.7879 | 0.8071 | **0.8693** |
| **`harm`** | A | DecisionTree | test_xgen | 0.1387 | 0.3748 | **0.3307** |
| **`harm`** | A | LogisticRegression | val | 0.5410 | 0.5510 | 0.6161 |
| **`harm`** | A | LogisticRegression | test_indist | 0.7814 | 0.8322 | **0.8759** |
| **`harm`** | A | LogisticRegression | test_xgen | 0.1259 | 0.3402 | 0.4154 |
| **`harm`** | B | DecisionTree | val | 0.5343 | 0.5519 | 0.6223 |
| **`harm`** | B | DecisionTree | test_indist | 0.7130 | 0.6797 | **0.7630** |
| **`harm`** | B | DecisionTree | test_xgen | 0.2532 | 0.4565 | 0.5075 |
| **`harm`** | B | LogisticRegression | val | 0.4611 | 0.4619 | 0.4361 |
| **`harm`** | B | LogisticRegression | test_indist | 0.5535 | 0.5941 | 0.5826 |
| **`harm`** | B | LogisticRegression | test_xgen | 0.2763 | 0.3523 | **0.3209** |
| **`harm128`** | A | DecisionTree | val | 0.5369 | 0.5525 | 0.5556 |
| **`harm128`** | A | DecisionTree | test_indist | 0.7888 | 0.8008 | **0.8613** |
| **`harm128`** | A | DecisionTree | test_xgen | 0.1415 | 0.3825 | **0.3302** |
| **`harm128`** | A | LogisticRegression | val | 0.5388 | 0.5486 | 0.6439 |
| **`harm128`** | A | LogisticRegression | test_indist | 0.7783 | 0.8300 | **0.8709** |
| **`harm128`** | A | LogisticRegression | test_xgen | 0.1249 | 0.3377 | 0.4738 |
| **`harm128`** | B | DecisionTree | val | 0.4606 | 0.4991 | 0.5632 |
| **`harm128`** | B | DecisionTree | test_indist | 0.6660 | 0.5002 | 0.5965 |
| **`harm128`** | B | DecisionTree | test_xgen | 0.1860 | 0.4989 | 0.5439 |
| **`harm128`** | B | LogisticRegression | val | 0.5459 | 0.5425 | 0.5545 |
| **`harm128`** | B | LogisticRegression | test_indist | 0.5437 | 0.5647 | 0.5803 |
| **`harm128`** | B | LogisticRegression | test_xgen | 0.5344 | 0.5218 | **0.5234** |

---

## 10. Extra Fingerprint Tests (Format History Leakage)

Evaluated exclusively on **REAL images** from `train` and `val` ($N = 16,953$ images: 6,001 x140k, 5,880 sg3, 5,072 ffhq) using Feature Set B (`crop_file_size`, `blur_lapvar`, `brightness`) under Stratified 5-Fold Cross-Validation (`seed=42`):

| Variant | 1) Predict Source (`ffhq` / `sg3` / `x140k`) [Chance: 0.333] | 2) Predict JPEG-Origin (`x140k`) vs PNG-Origin (`ffhq`, `sg3`) ROC-AUC |
| :--- | :--- | :--- |
| **`raw`** | **0.7284** (72.84% accuracy) | **0.8806** ROC-AUC |
| **`harm`** | **0.7549** (75.49% accuracy) | **0.9119** ROC-AUC |
| **`harm128`** | **0.4100** (41.00% accuracy) | **0.6084** ROC-AUC |

### Plain-Words Shortcut Verdict
1. **Which variant leaks least?**
   **`harm128` leaks the least by a massive margin.**
   - In `raw` and `harm`, format history is strongly imprinted in file size and high-frequency blur statistics. A linear classifier predicts whether an image came from JPEG-origin (`x140k`) with an ROC-AUC of **0.8806** on `raw` and **0.9119** on `harm`. In `harm128`, this drops to **0.6084** (below the 0.70 threshold).
   - Source identity accuracy drops from **75.49%** (`harm`) and **72.84%** (`raw`) down to **41.00%** on `harm128` (approaching the 0.33 chance baseline).
2. **Shortcut Inversion on `test_xgen`:**
   - In Feature Set B, `harm` Logistic Regression suffers from severe shortcut inversion on `test_xgen` ($\text{AUC} = 0.3209 < 0.40$), indicating the model learned to classify JPEG compression artifacts as "real" during training, causing catastrophic misclassification of JPEG-compressed fakes in `test_xgen`.
   - `harm128` neutralizes this shortcut completely: on `test_xgen`, `harm128` Logistic Regression achieves an AUC of **0.5234** (balanced accuracy 0.5218), matching random chance. Non-face artifacts no longer leak the label!
3. **Recommendation for Steps 4 & 5:**
   - **Step 4 (Feature Extraction / Representations):** Carry **`harm128`** as the primary crop variant into Step 4. Optionally carry `raw` as a baseline comparator to empirically document the forensic difference.
   - **Step 5 (Model Training):** Because `harm128` retains a small residual JPEG-origin signal (AUC 0.6084), Step 5 **must include JPEG compression augmentation and quality factor randomization** during deep model training to ensure total robustness against compression artifacts.
4. **Feature Importance Visualization:**
   Saved bar chart to `C:\Dataset\faces_checks\shortcut_after.png`.

---

## 11. Visual Inspection Contact Sheets (Phase F)

Generated 7 multi-image visual sheets in `C:\Dataset\faces_checks\sheets\`:
1. `C:\Dataset\faces_checks\sheets\sheet_01_ffhq_real.png` (FFHQ Real, 16 random IDs)
2. `C:\Dataset\faces_checks\sheets\sheet_02_x140k_real.png` (140k Real, 16 random IDs)
3. `C:\Dataset\faces_checks\sheets\sheet_03_sg3_real.png` (SG3 Real, 16 random IDs)
4. `C:\Dataset\faces_checks\sheets\sheet_04_sg3_fake.png` (SG3 Fake, 16 random IDs)
5. `C:\Dataset\faces_checks\sheets\sheet_05_x140k_fake.png` (140k Fake, 16 random IDs)
6. `C:\Dataset\faces_checks\sheets\sheet_06_highest_padded.png` (16 highest padded-fraction crops)
7. `C:\Dataset\faces_checks\sheets\sheet_07_highest_upscale.png` (16 highest upscale-factor crops)

---

## 12. Reproduction Commands

```powershell
# 1. Print configuration
C:\envs\forenix_gpu\Scripts\python.exe module3/face_extraction.py --print-config

# 2. Pre-run geometry check (200 random IDs, 8 examples)
C:\envs\forenix_gpu\Scripts\python.exe module3/face_extraction.py --pre-run-check

# 3. Execute crop chunks (0 to 30)
C:\envs\forenix_gpu\Scripts\python.exe module3/face_extraction.py --crop-chunk <0..30>

# 4. Verify accounting
C:\envs\forenix_gpu\Scripts\python.exe module3/face_extraction.py --verify-accounting

# 5. Run test suite
C:\envs\forenix_gpu\Scripts\python.exe -m pytest test_module3_face_extraction.py -v
```

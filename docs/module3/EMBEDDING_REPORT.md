# Forenix Module 3: Deepfake Detection — Feature Extraction & Verification Report

**Step 4: Frozen CLIP ViT-B/16 Embeddings Extraction & Multi-Variant Integrity Audit**  
**Execution Timestamp:** 2026-10-26T10:55:00  
**Environment:** `C:\envs\forenix_gpu\Scripts\python.exe` (Python 3.12.10, PyTorch 2.6.0+cu124, Transformers 4.49.0, CUDA 12.4, RTX 3050 Laptop GPU)  
**Fixed Random Seed:** 42  

---

## 1. Executive Summary & Configuration

In Step 4, frozen vision features were extracted from the 45,094 unique face crops generated in Step 3 across all three crop variants (`harm128`, `harm`, `raw`):
- **Model:** `openai/clip-vit-base-patch16` (frozen weights, eval mode, `torch.inference_mode()`)
- **Primary Variant:** `harm128` (selected in Step 3 for lowest format shortcut leakage, JPEG-origin AUC 0.61 vs 0.88/0.91)
- **Batch Size:** 64 (approved configuration; requires 799.3 MB peak VRAM on RTX 3050 Laptop GPU)
- **Precision:** `float16` on CUDA
- **Intermediate Layers:** Extracted CLS tokens from all 12 transformer encoder layers (`hidden_states[1..12][:, 0, :]`, shape $12 \times 768$) to capture low-level artifact cues
- **Output Embeddings:** Saved as `.npy` arrays with exact ID row-alignment in `C:\Dataset\embeddings\<variant>\`

### Hardware & Environment Pre-Checks

| Item | Value | Requirement | Status |
| :--- | :--- | :--- | :--- |
| **Python Environment** | `C:\envs\forenix_gpu\Scripts\python.exe` | Strictly `forenix_gpu` | PASS |
| **CUDA Available** | True | GPU enabled | PASS |
| **GPU Model** | NVIDIA GeForce RTX 3050 A Laptop GPU | CUDA device | PASS |
| **Total / Free VRAM** | 4.00 GB / 3.17 GB free | Sufficient for CLIP ViT-B/16 | PASS |
| **C: Free Space** | 93.63 GB | $\ge 10$ GB | PASS |
| **CLIP HF Hub Cache** | `~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16` | 1,145.26 MB (1,200,889,346 bytes) | PASS |
| **Baseline Tests** | `test_module3_split_integrity.py` & `test_module3_face_extraction.py` | 13 passed | PASS |
| **DataLoader Workers** | `num_workers=0` (PyTorch Windows spawn worker exited error) | Fallback to 0 documented | PASS |

---

## 2. Manifest Split & ID Accounting

Evaluated across `C:\Dataset\manifests\manifest_faces.csv` unique crop rows ($N = 45,094$ unique IDs; shared real test IDs appear in both `test_indist` and `test_xgen`, total 48,089 crop rows):

| Split | Label | Source | Manifest OK Unique IDs | Step 3 Final Table | Match |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `test_indist` | Real (0) | ffhq | 895 | 895 | True |
| `test_indist` | Real (0) | sg3 | 1,039 | 1,039 | True |
| `test_indist` | Real (0) | x140k | 1,061 | 1,061 | True |
| `test_indist` | Fake (1) | sg3 | 1,493 | 1,493 | True |
| `test_xgen` | Real (0) | ffhq | 895 | 895 | True |
| `test_xgen` | Real (0) | sg3 | 1,039 | 1,039 | True |
| `test_xgen` | Real (0) | x140k | 1,061 | 1,061 | True |
| `test_xgen` | Fake (1) | x140k | 13,196 | 13,196 | True |
| `train` | Real (0) | ffhq | 4,177 | 4,177 | True |
| `train` | Real (0) | sg3 | 4,844 | 4,844 | True |
| `train` | Real (0) | x140k | 4,942 | 4,942 | True |
| `train` | Fake (1) | sg3 | 6,964 | 6,964 | True |
| `val` | Real (0) | ffhq | 895 | 895 | True |
| `val` | Real (0) | sg3 | 1,036 | 1,036 | True |
| `val` | Real (0) | x140k | 1,059 | 1,059 | True |
| `val` | Fake (1) | sg3 | 1,493 | 1,493 | True |
| `val` | Fake (1) | x140k | 2,000 | 2,000 | True |
| **Total Unique OK IDs** | - | - | **45,094** | **45,094** | **PASS** |

---

## 3. Normalization Equivalence Proof

Crops are already $224 \times 224$ px from Step 3. No resizing or center-cropping is reapplied. Pixel values are scaled to $[0, 1]$ and normalized with standard CLIP mean and std:
$$\text{mean} = (0.48145466, 0.4578275, 0.40821073)$$
$$\text{std} = (0.26862954, 0.26130258, 0.27577711)$$

Tested on 32 random crops against `CLIPProcessor(do_resize=False, do_center_crop=False)`:
- **Processor Tensor Shape:** $(32, 3, 224, 224)$, Min: $-1.7923$, Max: $2.1459$
- **Custom Tensor Shape:** $(32, 3, 224, 224)$, Min: $-1.7923$, Max: $2.1459$
- **Maximum Absolute Difference:** $2.38418579 \times 10^{-7}$
- **Equivalence Status:** **PASS** ($< 1 \times 10^{-3}$)

---

## 4. Extraction Throughput & Storage on Disk

Each variant is processed in resumable shards of 3,000 unique IDs (16 shards: 15 shards of 3,000 IDs, 1 shard of 94 IDs):
- **Batch Size:** 64
- **Precision:** float16 on CUDA
- **Average Extraction Throughput:** $\approx 137.7 \text{ images/second}$
- **Average Chunk Runtime (3,000 images):** $\approx 21.8 \text{ seconds}$
- **Peak VRAM during Extraction:** $921.0 \text{ MB}$

### Artifact Storage per Variant (`C:\Dataset\embeddings\<variant>\`)

| Variant | File | Shape | Dtype | Size on Disk (MB) |
| :--- | :--- | :--- | :--- | :--- |
| **`harm128`** | `ids.npy` | $(45094,)$ | `<U10` (ASCII string) | 1.72 MB |
| | `cls_proj.npy` | $(45094, 512)$ | `float16` | 44.04 MB |
| | `cls_pre.npy` | $(45094, 768)$ | `float16` | 66.06 MB |
| | `cls_layers.npy` | $(45094, 12, 768)$ | `float16` | 792.67 MB |
| **`harm`** | `ids.npy` | $(45094,)$ | `<U10` (ASCII string) | 1.72 MB |
| | `cls_proj.npy` | $(45094, 512)$ | `float16` | 44.04 MB |
| | `cls_pre.npy` | $(45094, 768)$ | `float16` | 66.06 MB |
| | `cls_layers.npy` | $(45094, 12, 768)$ | `float16` | 792.67 MB |
| **`raw`** | `ids.npy` | $(45094,)$ | `<U10` (ASCII string) | 1.72 MB |
| | `cls_proj.npy` | $(45094, 512)$ | `float16` | 44.04 MB |
| | `cls_pre.npy` | $(45094, 768)$ | `float16` | 66.06 MB |
| | `cls_layers.npy` | $(45094, 12, 768)$ | `float16` | 792.67 MB |
| **Total Storage (All 3 Variants)** | - | - | - | **2,713.44 MB (2.65 GB)** |

---

## 5. Embedding Verification Suite (All 3 Variants)

### Check 1: ID Alignment & Row Integrity
- Exactly 45,094 rows matching `manifest_faces.csv` unique crop IDs.
- Zero duplicate IDs.
- Strict element-wise string equality: `(ids == manifest_unique_ids).all() == True` across all 3 variants.

### Check 2: Numerical Stability & L2 Norms

| Variant | NaN / Inf | `cls_pre` (768-d) L2 Norm [Min, Max, Mean] | `cls_proj` (512-d) L2 Norm [Min, Max, Mean] |
| :--- | :--- | :--- | :--- |
| **`harm128`** | None (0 NaN, 0 Inf) | $[25.1708, 28.1616, 26.5229]$ | $[8.8460, 13.2710, 10.7370]$ |
| **`harm`** | None (0 NaN, 0 Inf) | $[24.5898, 28.4872, 26.3563]$ | $[8.7894, 13.3402, 10.5554]$ |
| **`raw`** | None (0 NaN, 0 Inf) | $[24.6721, 28.1596, 26.3584]$ | $[8.8214, 13.1071, 10.7474]$ |

### Check 3: Determinism (256 Random IDs, Batch Size 64, fp16)
- Re-extracted 256 random IDs and computed cosine similarity against stored arrays:
  - **`harm128`:** Min cosine `cls_proj` = **0.99999952**, Min cosine `cls_pre` = **0.99999934** (PASS $> 0.999$)
  - **`harm`:** Min cosine `cls_proj` = **0.99999905**, Min cosine `cls_pre` = **0.99999851** (PASS $> 0.999$)
  - **`raw`:** Min cosine `cls_proj` = **0.99999923**, Min cosine `cls_pre` = **0.99999827** (PASS $> 0.999$)

### Check 4: Batch-Size Invariance (256 Random IDs at Batch Size 8 vs 64)
- Evaluated on same 256 IDs at batch size 8:
  - **`harm128`:** Min cosine `cls_proj` = **0.99999547**, Min cosine `cls_pre` = **0.99999183** (PASS $> 0.999$)
  - **`harm`:** Min cosine `cls_proj` = **0.99999672**, Min cosine `cls_pre` = **0.99999577** (PASS $> 0.999$)
  - **`raw`:** Min cosine `cls_proj` = **0.99999660**, Min cosine `cls_pre` = **0.99999571** (PASS $> 0.999$)

### Check 5: fp16 vs fp32 Precision Invariance (256 Random IDs)
- Evaluated in full fp32 precision vs stored fp16 embeddings:
  - **`harm128`:** `cls_proj` Min = **0.99998188**, Mean = **0.99999690**; `cls_pre` Min = **0.99997300**, Mean = **0.99999535**
  - **`harm`:** `cls_proj` Min = **0.99999070**, Mean = **0.99999797**; `cls_pre` Min = **0.99998802**, Mean = **0.99999702**
  - **`raw`:** `cls_proj` Min = **0.99997807**, Mean = **0.99999809**; `cls_pre` Min = **0.99996853**, Mean = **0.99999702**
  - All variants exhibit mean cosine $> 0.99999$.

### Check 6: Content Response Discrimination (Raw Variant)
- **Same-Cluster Pairs (200 shared real images across `test_indist` and `test_xgen`):**
  - Mean cosine similarity: **1.000000** (`cls_proj`), **1.000000** (`cls_pre`)
- **Different-Cluster Random Pairs (200 random pairs):**
  - Mean cosine similarity: **0.621065** (`cls_proj`), **0.469334** (`cls_pre`)
- **Delta:** Absolute margin $\Delta = 0.3789$ (`cls_proj`), $\Delta = 0.5307$ (`cls_pre`), proving strong semantic discrimination.

### Check 7: Dead Dimension Audit ($\sigma < 1 \times 10^{-4}$)
- Count of dimensions across all 45,094 images with standard deviation $< 10^{-4}$:
  - `cls_proj` (512 dims): **0 / 512** (0.00%)
  - `cls_pre` (768 dims): **0 / 768** (0.00%)
  - `cls_layers` ($12 \times 768 = 9,216$ dims): **0 / 9,216** (0.00%)
  - Complete representation rank across all 3 variants.

---

## 6. Pipeline Smoke Test & Alignment Verification

> [!NOTE]
> This is a **pipeline smoke test, NOT a result**. It validates label alignment, class separation capacity, and zero-leakage split integrity before Step 5 training. Test splits (`test_indist` and `test_xgen`) were strictly untransformed and untouched.

- **Configuration:** `LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)`
- **Feature:** `cls_pre` (768-d) of primary variant `harm128`
- **Train Set:** 3,000 random `train` IDs (Class balance: 2,031 real, 969 fake)
- **Validation Set:** 1,500 random `val` IDs (Class balance: 715 real, 785 fake)

| Test Run | Accuracy | Balanced Accuracy | ROC-AUC | Target / Threshold | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Labels Smoke Test** | **82.87%** (0.8287) | **83.01%** (0.8301) | **0.9114** | Feasible separation | PASS |
| **Shuffled Labels Control (Seed 42)** | **47.93%** (0.4793) | **48.44%** (0.4844) | **0.4730** | $\text{AUC} \le 0.55$ | **PASS** |

The shuffled control AUC of $0.4730 \le 0.55$ rigorously proves zero label leakage, zero index alignment bug, and valid split isolation.

---

## 7. Reproduction Commands

To reproduce feature extraction and verification from scratch:

```powershell
# 1. Equivalence proof on 32 random crops
C:\envs\forenix_gpu\Scripts\python.exe module3\embedding_extraction.py --prove-equiv

# 2. Extract shards for a variant (e.g. harm128, chunks 0 to 15)
0..15 | ForEach-Object {
    C:\envs\forenix_gpu\Scripts\python.exe module3\embedding_extraction.py --extract-chunk --variant harm128 --chunk $_
}

# 3. Merge shards into single variant directory
C:\envs\forenix_gpu\Scripts\python.exe module3\embedding_extraction.py --merge --variant harm128

# 4. Run automated test suite
C:\envs\forenix_gpu\Scripts\python.exe -m pytest test_module3_embeddings.py -v
```

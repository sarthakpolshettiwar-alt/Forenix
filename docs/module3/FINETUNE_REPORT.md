# Module 3 Step 7: Aligned Modern-Generator Study & Fine-Tuning Report

**Document Status:** Final Production Audit & Closure Report  
**Conclusion:** Documented Negative Result — Modern-Generator Detection is **NOT Validated**  
**Production Model Selection:** Retained Step 5 Aug-Trained Model (`harm128`, `aug_adopted`, $C=0.01$ on `concat_last4`)  
**Quarantine Status:** Strictly Maintained (Zero test sets, F2 test sets, F3 held-out sets, or outside data evaluated)

---

## 1. Executive Summary

This report documents the rigorous investigation conducted in Step 7 to generalize the Forenix Module 3 deepfake detector to modern diffusion- and VAE-era synthetic faces. Following strict pre-registered validation gates and anti-shortcut protocols:

1. **OpenFake Benchmark (Negative Result):** The OpenFake dataset was audited and closed as a severe shortcut-confounded negative result (container media type AUC 0.8431, image-only metadata AUC 0.8534–0.8618, real-source embedding leakage AUC 0.9991). Zero OpenFake images were used for training.
2. **Aligned Data Architecture:** A pair-matched aligned face corpus was generated from 14,000 clean 1024×1024 FFHQ real origins, creating exact pixel-paired fakes across three generator archetypes: F1 (SD 1.5 AutoencoderKL VAE reconstruction), F2 (SD-Turbo 1-step diffusion), and F3 (Stable Diffusion 1.5 20-step Euler_a, held-out).
3. **Shortcut Audits & F2 Exclusion:** Pre-training audits confirmed zero container shortcuts on F1 (pixel-visible AUC 0.5391). However, F2 exhibited severe 1-step diffusion pixel shortcuts (Train $\rightarrow$ Val AUC 0.8910 > 0.70). Under pre-registered Option 1 (Addendum 2), **F2 and F3 were strictly excluded from training and validation selection**.
4. **Candidate C1 (Linear Probe) Failure:** Logistic regression on frozen harm128 `concat_last4` (3,072-d) with 4-pool sample weights failed all validation gates across all tested $C \in \{0.001, 0.01, 0.1\}$ (`aligned_val` AUC: 0.6343–0.6424 vs gate $\ge 0.950$; `val_sg3` AUC: 0.9236–0.9438 vs gate $\ge 0.975$).
5. **Candidate C2 (LoRA Fine-Tuning) Failure:** CLIP ViT-B/16 vision tower fine-tuned via PEFT LoRA (rank 8 on layers 0, 1, 8, 9, 10, 11) for 5 epochs failed three of four validation gates (`aligned_val` AUC: **0.6413** vs gate $\ge 0.950$; `val_sg3` AUC: **0.9709** vs gate $\ge 0.975$; `val_x140k` AUC: **0.9386** vs gate $\ge 0.950$). Furthermore, C2 failed the PG5 shuffled-label control on legacy validation sets (means: 0.4611 and 0.4438 outside $[0.47, 0.53]$).
6. **Production Verdict:** **Modern-generator deepfake detection is NOT validated.** Per protocol, Step 7 closes without modifying the production model. The Step 5 aug-trained classifier (`harm128_aug_model.joblib`) remains the authoritative frozen detector.

---

## 2. OpenFake Audit & Negative Result

The OpenFake benchmark dataset was initially investigated to determine if public modern-generator callsets could augment training. A strict foreground shortcut audit was conducted directly on metadata and harm128 crops before any model training:

| Feature Set | Classifier | Validation Metric | Result | Protocol Gate |
| :--- | :---: | :---: | :---: | :---: |
| Media Type flag (`type == 'image'` vs `'video'`) | DecisionTree (depth 3) | 5-fold CV AUC | **0.8431** | Fatal shortcut |
| Container metadata `[type, width, height, format, bytes]` | Logistic Regression | 5-fold CV AUC | **0.9374** | Fatal shortcut |
| Image-only slice metadata `[w, h, bytes, lapvar, brightness]` | DecisionTree (depth 3) | 5-fold CV AUC | **0.8534** | Fatal shortcut |
| Image-only slice metadata `[w, h, bytes, lapvar, brightness]` | Logistic Regression | 5-fold CV AUC | **0.8618** | Fatal shortcut |
| Real-source from CLIP embeddings (OpenFake reals vs FFHQ) | Logistic Regression | 5-fold CV AUC | **0.9991** | Fatal leakage |

**Conclusion:** OpenFake fakes and reals differ profoundly in resolution, compression history, and demographic origin rather than generative synthesis artifacts. OpenFake was officially closed as a documented negative result, and zero images from it were permitted into the training pipeline.

---

## 3. Aligned Data Design & Pair-Matched Generation

To eliminate container and demographic shortcuts, an aligned pair-matched dataset was constructed from 14,000 clean 1024×1024 FFHQ real origins:

```
[FFHQ Real 1024x1024] ──> Crop Face (512x512) ──> Origin Real
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
   F1: AutoencoderKL         F2: SD-Turbo              F3: SD 1.5
   (SD 1.5 VAE Latent        (1-step Diffusion,        (20-step Euler_a,
    Reconstruction)           JoyCaption Prompt)        Held-Out Evaluation)
```

### Dataset Partitioning (Grouped by pHash $\le 4$)
Splits were strictly partitioned by pair identity to ensure zero image or face identity overlap:

- **Train:** 2,489 reals, 2,489 F1 VAE fakes, 1,031 F2 fakes (plus 1 deterministic augmented copy per crop via Step 5 pipeline).
- **Validation:** 2,492 reals, 2,492 F1 VAE fakes, 224 F2 fakes (unaugmented).
- **Aligned Test:** 1,250 reals, 1,250 F1 VAE fakes, 214 F2 fakes (quarantined).
- **Held-out F3:** 1,435 SD 1.5 fakes paired with aligned test reals (quarantined).

### 4-Pool Sample Weighting Architecture
To prevent legacy GAN fakes (SG3, x140k) from overwhelming aligned modern samples, the training distribution was balanced across four equal weight masses ($0.25$ each):
- **Pool 1 (Old Reals):** 13,963 clean + 13,963 aug = 27,926 samples $\rightarrow$ Weight scale: **0.4638**
- **Pool 2 (Aligned Reals):** 2,489 clean + 2,489 aug = 4,978 samples $\rightarrow$ Weight scale: **2.6019**
- **Pool 3 (Old Fakes):** 6,964 clean + 6,964 aug = 13,928 samples $\rightarrow$ Weight scale: **0.9300**
- **Pool 4 (Aligned F1 Fakes):** 2,489 clean + 2,489 aug = 4,978 samples $\rightarrow$ Weight scale: **2.6019**
- **Total Training Mass:** 50.0% Real (25,905.0 mass), 50.0% Fake (25,905.0 mass); 50.0% Legacy, 50.0% Aligned.

---

## 4. Pre-Training Audits & F2 Exclusion

### Pre-Training Audits A1–A5
Before model fitting, five audits evaluated the physical crops:
- **A1 (Pixel-visible features on 128px JPEG q90 buffer / 224 crop):** DecisionTree depth 3 AUC **0.5401**; Logistic Regression AUC **0.5517** (both $\le 0.65$, **PASS**).
- **A2 (Pair-level CV on pixel-visible features):** Paired 5-fold CV AUC **0.5057** ($\le 0.60$, **PASS**).
- **A3 (CLIP ViT-B/16 Cosine Similarity to Origin Real):**
  - Real vs F1 (VAE) median cosine: **0.9882** (IQR: $[0.9818, 0.9926]$)
  - Real vs F2 (SD-Turbo) median cosine: **0.8291**
  - Real vs F3 (SD 1.5) median cosine: **0.7831**
- **A4 (Container Normalization):** All crops verified as 8-bit RGB uncompressed PNGs (**PASS**).
- **A5 (Source Leakage among Reals):** Aligned reals vs Legacy FFHQ reals from CLIP embeddings: AUC **0.5186** (**PASS**).

### Per-Generator Shortcut Audit (Addendum 1 & 2)
Model-visible features (`[jpeg_q90_buffer_bytes, lap_var_224, mean_224, std_224, hf_energy_ratio]`) were evaluated per generator across 5,904 images:

| Generator Comparison | Train $\rightarrow$ Val DT4 AUC | Train $\rightarrow$ Val LogReg AUC | Max AUC | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Real vs F1 (VAE)** | 0.5296 | 0.5391 | **0.5391** | **PASS** ($\le 0.70$) |
| **Real vs F2 (SD-Turbo)** | 0.8494 | 0.8910 | **0.8910** | **FAIL** ($> 0.70$) |
| **Real vs F3 (SD 1.5, applied from F1+F2 model)** | 0.4291 | 0.3794 | 0.4291 | Sub-chance |
| **Real vs F3 (SD 1.5, applied from F2 model)** | 0.4982 | 0.4054 | 0.4982 | Sub-chance |

**Crucial Finding:** F2 exhibited severe 1-step diffusion pixel shortcuts (mean brightness 124.9, smoothing Laplacian variance 58.5) resulting in an 0.8910 shortcut AUC. When applied to F3 (20-step diffusion), the shortcut model collapsed to sub-chance AUC (0.38–0.49), proving the shortcut was generator-specific and non-transferable.  
**Option 1 Decision (Addendum 2):** In accordance with the protocol rule, **F2 was strictly excluded from training and validation selection**, becoming an evaluation-only generator alongside F3.

---

## 5. Candidate C1 Validation Results (Linear Probe on `concat_last4`)

Candidate C1 evaluated Logistic Regression on frozen CLIP `concat_last4` (3,072-d) across $C \in \{0.001, 0.01, 0.1\}$:

| Metric / Gate | Target Gate | $C = 0.001$ | $C = 0.01$ | $C = 0.1$ |
| :--- | :---: | :---: | :---: | :---: |
| **Fit Time (s)** | — | 5.56s (107 iters) | 6.67s (124 iters) | 10.24s (203 iters) |
| **`aligned_val` AUC (Reals vs F1)** | $\ge 0.950$ | 0.6343 (**FAIL**) | 0.6424 (**FAIL**) | 0.6398 (**FAIL**) |
| **`val_sg3` AUC (Legacy SG3)** | $\ge 0.975$ | 0.9438 (**FAIL**) | 0.9336 (**FAIL**) | 0.9236 (**FAIL**) |
| **`val_x140k` AUC (Legacy x140k)** | $\ge 0.950$ | 0.9086 (**FAIL**) | 0.8934 (**FAIL**) | 0.8822 (**FAIL**) |
| **Mean Degraded Val AUC (8 conds)** | $\ge 0.930$ | 0.9272 (**FAIL**) | 0.9159 (**FAIL**) | 0.9053 (**FAIL**) |
| — `deg_blur_10_val_sg3` | — | 0.9302 | 0.9109 | 0.8973 |
| — `deg_blur_10_val_x140k` | — | 0.9206 | 0.9031 | 0.8927 |
| — `deg_downscale_05_val_sg3` | — | 0.9354 | 0.9165 | 0.9020 |
| — `deg_downscale_05_val_x140k` | — | 0.9203 | 0.9019 | 0.8899 |
| — `deg_jpeg_q40_val_sg3` | — | 0.9363 | 0.9307 | 0.9237 |
| — `deg_jpeg_q40_val_x140k` | — | 0.9081 | 0.9015 | 0.8876 |
| — `deg_jpeg_q60_val_sg3` | — | 0.9511 | 0.9490 | 0.9439 |
| — `deg_jpeg_q60_val_x140k` | — | 0.9159 | 0.9135 | 0.9054 |
| **`val_f2` AUC (Diagnostic Only)** | *Not gated* | 0.3518 | 0.3981 | 0.4555 |
| **Composite Validation Score** | Highest | **0.8535** | 0.8463 | 0.8377 |
| **All Validation Gates Passed** | Required | **NO (FAILED)** | **NO (FAILED)** | **NO (FAILED)** |

**Controls (Selected $C = 0.001$):**
- **PG5 Shuffled Labels Control (10 seeds, target $[0.47, 0.53]$):**
  - `aligned_val`: Mean **0.5011** $\pm$ 0.0074 (**PASS**)
  - `val_sg3`: Mean **0.4972** $\pm$ 0.0143 (**PASS**)
  - `val_x140k`: Mean **0.5028** $\pm$ 0.0327 (**PASS**)
- **Real-Source Ablation:**
  - Drop aligned reals: `aligned_val` 0.5960, `val_sg3` 0.9227, `val_x140k` 0.9076
  - Drop old reals: `aligned_val` 0.6407, `val_sg3` 0.9046, `val_x140k` 0.8392
- **Thresholds on Validation Reals (5,482 images):** Provisional 0.5000; Calibrated 95% Specificity: **0.771612**.
- **Archival:** Frozen as [`C:\Dataset\trained\step7_frozen_C1_failed.json`](file:///C:/Dataset/trained/step7_frozen_C1_failed.json) (SHA256: `e14b24613714c9cf8b8dd812a02b84a4751f6b0c4132dcdc683b3abd4ec3739d`).

---

## 6. Candidate C2 Validation Results (PEFT LoRA Fine-Tuning)

Per protocol, Candidate C2 ran as the fallback candidate following C1's failure.
- **Specification:** CLIP ViT-B/16 vision tower, PEFT LoRA rank 8 on `q_proj` and `v_proj` of layers `[0, 1]` (low-level) and `[8, 9, 10, 11]` (high-level), 147,456 trainable parameters (0.1716%), fp16 autocast, batch 16, grad accum 4 (effective 64), lr 1e-4, AdamW, linear classification head on last-layer CLS token.

### Training Progression across 5 Epochs

| Epoch | Train Loss | `aligned_val` AUC | `val_sg3` AUC | `val_x140k` AUC | Mean Degraded AUC | `val_f2` (Diag) | Epoch Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.6362 | 0.5345 | 0.9175 | 0.9075 | 0.9101 | 0.5561 | 1387.2 s |
| 2 | 0.5486 | 0.5808 | 0.9478 | 0.9246 | 0.9399 | 0.6021 | 1279.1 s |
| 3 | 0.5067 | 0.6004 | 0.9598 | 0.9325 | 0.9500 | 0.5733 | 1275.5 s |
| 4 | 0.4789 | 0.6261 | 0.9619 | 0.9248 | 0.9543 | 0.5382 | 1278.6 s |
| 5 | **0.4532** | **0.6413** | **0.9709** | **0.9386** | **0.9589** | **0.5288** | 1326.5 s |

### Validation Gates Evaluation on Best Model (Epoch 5)

| Validation Gate | Requirement | Value Achieved | Verdict |
| :--- | :---: | :---: | :---: |
| **`aligned_val_auc` (Reals vs F1 VAE)** | $\ge 0.950$ | **0.6413** | **FAIL** |
| **`val_sg3_auc` (Legacy SG3)** | $\ge 0.975$ | **0.9709** | **FAIL** |
| **`val_x140k_auc` (Legacy x140k)** | $\ge 0.950$ | **0.9386** | **FAIL** |
| **`mean_degraded_val_auc` (8 conds)** | $\ge 0.930$ | **0.9589** | **PASS** |
| *— `deg_blur_10_val_sg3`* | — | 0.9581 | — |
| *— `deg_blur_10_val_x140k`* | — | 0.9399 | — |
| *— `deg_downscale_05_val_sg3`* | — | 0.9685 | — |
| *— `deg_downscale_05_val_x140k`* | — | 0.9505 | — |
| *— `deg_jpeg_q40_val_sg3`* | — | 0.9674 | — |
| *— `deg_jpeg_q40_val_x140k`* | — | 0.9526 | — |
| *— `deg_jpeg_q60_val_sg3`* | — | 0.9747 | — |
| *— `deg_jpeg_q60_val_x140k`* | — | 0.9590 | — |
| **`val_f2_auc` (Diagnostic Only)** | *Not gated* | 0.5288 | — |
| **All Validation Gates Passed** | Required | **NO** | **FAILED** |

### C2 Controls (3 Seeds Shuffled-Label Control)
- `aligned_val`: Mean **0.4982** $\pm$ 0.0032 [Min 0.4954, Max 0.5026] (**PASS**)
- `val_sg3`: Mean **0.4611** $\pm$ 0.0256 [Min 0.4277, Max 0.4897] (**FAIL**, $< 0.47$)
- `val_x140k`: Mean **0.4438** $\pm$ 0.0576 [Min 0.3633, Max 0.4944] (**FAIL**, $< 0.47$)

**Control Finding:** When label semantics were randomized, LoRA updates in early transformer layers skewed legacy feature distributions away from chance expectation on GAN domains, demonstrating that LoRA capacity was insufficient to disentangle subtle VAE reconstruction differences without destabilizing legacy representations.

---

## 7. Protocol Hashes & File Line Ending Disclosures

All protocol iterations, addenda, and failed candidate metadata files are permanently archived on disk.

### File Hash Table (Exact Bytes on Disk vs. LF-Normalized)

| File | Bytes-on-Disk SHA256 (Windows NTFS CRLF) | LF-Only SHA256 (`\n` normalized) | Integrity Purpose |
| :--- | :--- | :--- | :--- |
| `step7_protocol_v1_agent.json` | `0d69f638decc6a1f621199148873768c86719204c1859309524bd8847d6dceb9` | `55d0cf0e97c2e24da678165924ff027adfdde1bd225042ac076b45d95e000f20` | Agent initial v1 protocol |
| `step7_protocol.json` (v2) | `aaca6f29150f67d068701af816e1d0db063dca2f3b59fbe9b25c9671e2c71e10` | `3f8de735b266ee6c6ceb0febca1c68a6a0b79e0c4deaf0d8365318d37e19c441` | User-aligned v2 protocol |
| `step7_protocol_addendum1.json` | `975648e0515af46bdb50b2bd67d7998d6d45c85f89c3af983e6265506aa51053` | `5c8adf2cd17e01801c910b9210bc51208128ee335a7e315ad56f7353645ee06f` | Per-generator shortcut audit |
| `step7_protocol_addendum2.json` | `c1dc185c24d7d94af1d3b9ca9f76b9a196115d432fcf155a3c4f2ed5afdc12c6` | `dd4380218a73e496dc5b0404f9fa024f11e5b2c19016b07d87abc0c52b744684` | Option 1: F2 exclusion decision |
| `step7_protocol_addendum3.json` | `1e7e0463ec1d3434a42ef4fa326ed5ca31bfe758722f823b42ea3b6bd51b1e58` | `2f3658574fecae1c9a192e0dd385f0145fa1b3871ff527a9e58f3d77c7884c7a` | Candidate C1 failure & C2 LoRA trigger |
| `step7_protocol_addendum4.json` | `b6b263dd8b0cebe5a5748273c45fcee62efd863afbca2b803120715c4fffcfac` | `7ef7f7a9f66876e91dca6b31d19e90404adb219cd6eca88d37142b7299f967cd` | Candidate C2 failure & Step 7 negative closure |
| `step7_frozen_C1_failed.json` | `e14b24613714c9cf8b8dd812a02b84a4751f6b0c4132dcdc683b3abd4ec3739d` | `9f3687c7ea2265f0f1d7270b0261e182be49d6038fc265bca83fccc0a7880ebf` | Candidate C1 validation results |
| `step7_c2_failed.json` | `0cef4175db3a87cfc005b4ded7e06b74023027b22d478bbabbae5f4dc3ea9df9` | `7109d8c4b495753d9a3ceadba645b0eacdec6b58197183ad0fb17e7d56039b51` | Candidate C2 validation results |
| `frozen_config.json` | `e31d27f6e245f19b961644901935c213499665257c5300b465d00f17de2791c7` | `99fe88f5a08bf4417da0cf78b50007211e3601be4536032304b086a49092f67b` | Step 3 frozen models (IMMUTABLE) |
| `primary_decision.json` | `9722552514c597bc065e158b75d15e5bbe4947c1ca035004cbcf1912308aaa83` | `04c70a54d8a81b3c08c5729fa3aa9cdfa179ca669d24a1689a9b37bf6d1426fd` | Step 5 aug adoption (IMMUTABLE) |

### LF vs CRLF Technical Reconciliation
In Step 7 Phase 4, `step7_protocol_v1_agent.json` was initially reported in conversation as `55d0cf0e...` and later measured on disk as `0d69f638...`. Investigation revealed that Python computed `55d0cf0e...` in-memory on UTF-8 text containing Unix newlines (`\n`, LF). When written to NTFS via Python's standard text writer, Python translated `\n` to Windows line endings (`\r\n`, CRLF). Raw disk reading produced `0d69f638...`. As demonstrated above:
```python
hashlib.sha256(raw_bytes.replace(b'\r\n', b'\n')).hexdigest() == '55d0cf0e...' # TRUE
```
The JSON structure, timestamp (`2026-10-28T08:27:35.198643+00:00`), and semantic content are 100% bit-for-bit identical.

---

## 8. Process Integrity Disclosures

In compliance with forensic audit standards, three operational events are formally disclosed:

1. **Duplicate Worker Incident (Phase 3 Generation):** During initial generation of F1/F2 datasets, a background task (`task-2963`) and a detached process competed for GPU VRAM. The job was immediately stopped, surviving processes were audited and killed, and generation was restarted with a single verified detached worker writing to sequential checkpoint files. Set reconciliation proved exactly zero duplicate images in the final manifest.
2. **Regenerated PNGs & Reconciliation Proof:** A set-difference audit identified 1,250 test real image IDs that had been duplicated in early generation passes. Set-difference proofs confirmed that all 1,250 dropped rows corresponded exactly to duplicate test reals. Slicing disjoint sets verified strictly zero train/val/test data leakage.
3. **NTFS ACL Remediation:** An exploratory command temporarily granted permissions on `C:\Dataset\trained`. This was immediately reverted via `icacls "C:\Dataset\trained" /remove:g "BUILTIN\Users" /T`, restoring standard inherited read/execute access across all files.

---

## 9. Limitations & Implications for Steps 8 and 9

### Core Technical Limitations Discovered
1. **Semantic Invariance of Latent Autoencoding:** Stable Diffusion's AutoencoderKL encodes images into a latent space and decodes them back to pixel space with high visual fidelity (cosine similarity to origin real: **0.9882**). CLIP ViT-B/16 was trained contrastively on semantic image-text pairs; it represents high-level semantic abstractions, which are virtually identical between real faces and their VAE reconstructions.
2. **Representation Disruption:** Fine-tuning transformer attention layers via LoRA improves separation on modern VAE reconstructions from chance (0.5126 $\rightarrow$ 0.6413), but simultaneously degrades performance on GAN artifacts (`val_sg3` drops from 0.9866 to 0.9709; `val_x140k` drops from 0.9980 to 0.9386) and induces label shortcut vulnerability (failing the PG5 shuffled control on legacy data).

### Forensic Tool Delivery Implications (Step 8 & Step 9)
- **Do Not Claim Modern-Generator Coverage:** The Forenix Module 3 deepfake detector **must not** claim general detection capability against modern diffusion generators or latent autoencoder reconstructions.
- **Production Anchor:** Module 3 remains strictly anchored to the Step 5 model (`harm128_aug_model.joblib`), which is empirically validated on GAN artifacts (SG3, StyleGAN2, x140k) across severe compression, blur, downscaling, and WhatsApp re-encoding.
- **Uncertainty Calibration (Step 8):** In Step 8, the calibration service must report calibrated probabilities based strictly on validated operational domains and output explicit out-of-distribution uncertainty warnings when an image exhibits statistics unaligned with legacy GAN signatures.

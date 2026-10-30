# Module 3 Deepfake Detection: Fix Phase 2 &mdash; Modern-Generator Detector Report

**Date:** October 30, 2026  
**Status:** Fix Phase 2 of 3 Closed as a Documented Result &mdash; No Detector Adopted  
**Protocol Pre-Registration:** `C:\Dataset\trained\fix_protocol_p2.json`  
**Bytes-on-Disk SHA-256:** `c20a36db58e0ed87f8ef75d5bf7175fa0d04b961629fac635e61d6397e32f4ce` (4,506 bytes)  
*Integrity Note on Byte-Repair:* The file was initially written with an appended trailing newline by the editor/write tool (4,507 bytes, SHA-256 `009b466e...`). It was byte-repaired in binary mode by stripping the single trailing newline byte to restore the exact 4,506-byte pre-registered payload (`c20a36db...`). The underlying JSON content and AST are completely unchanged.  
**Production Constraints:** Zero retraining, zero neural weight edits, zero threshold adjustments on primary StyleGAN classifier. Zero external weights downloaded.

---

## 1. Executive Forensic Summary & Negative Benchmark Finding

Fix Phase 2 evaluated whether an open-weights modern-generator image classification detector (e.g., fine-tuned ViT or Swin architectures trained on diffusion/closed API outputs) could be certified and adopted into Module 3.

### Empirical Protocol Gate Failure: No Valid Benchmark Exists
Prior to downloading or evaluating neural weights, the pre-registered protocol mandated a **Metadata Shortcut Audit**:
> *"Shortcut audit first: metadata-only AUC (file size, width, height, format, aspect ratio) on each evaluation set; if > 0.70 the set cannot certify a detector: stop and show me."*

The audit revealed that **every available modern synthetic evaluation benchmark contains profound metadata and container shortcuts**:
1. **Outside Set (`outside\real` vs `outside\fake`):** Achieves **`0.9687` metadata-only Random Forest AUC** (`0.9614` Logistic Regression AUC). Reals are desktop screenshots while fakes are web-scraped social media crops, allowing near-perfect classification from dimensions and compression alone without examining pixels.
2. **Aligned F3 (`f3_sd15` vs aligned reals):** Achieves **`0.9578` metadata-only Logistic Regression AUC** (`0.9095` Random Forest AUC).
3. **Aligned F2 (`f2_sdturbo` vs aligned reals):** Achieves **`0.7617` metadata-only Logistic Regression AUC** (`0.7073` Random Forest AUC).

Furthermore, group audit of `C:\Dataset\outside_checks\groups_strict.csv` established that **outside reals contain only 2 clusters** (`group_id` 0 and 1). Because there are fewer than 6 clusters for reals, held-out group-generalization claims on the outside set are structurally impossible.

### Forensic Conclusion
Because every proposed evaluation set fails the $\le 0.70$ shortcut gate:
- **No candidate detector could be legitimately certified or adopted.**
- **Zero model weights were downloaded or integrated.**
- **Fix Phase 2 closes as a documented result: modern-generator neural detection remains unvalidated.**
- The production pipeline continues to operate solely on the calibrated StyleGAN facial model (`harm128_aug_model.joblib`), with the scope restriction that modern diffusion/API generators are not detected by neural classifiers.

---

## 2. Hugging Face Candidate Search Results

Candidate models were surveyed via `huggingface_hub` `HfApi` for open-weights image classification models targeting synthetic and AI-generated image detection:

| # | Candidate Repo ID | Architecture | License | Size | Downloads | Last Update | Training Description |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A** | `umm-maybe/AI-image-detector` | Swin (`SwinForImageClassification`) | CC-BY-4.0 | ~350 MB | 78,035 | 2024-01-03 | Multi-generator synthetic images (Midjourney, DALL-E 2/3, SD, SDXL) vs real photos |
| **B** | `dima806/ai_vs_human_generated_image_detection` | ViT (`ViTForImageClassification`) | Apache-2.0 | ~343 MB | 2,017 | 2026-01-28 | AI-generated images vs human-generated photography |
| **C** | `dima806/deepfake_vs_real_image_detection` | ViT (`ViTForImageClassification`) | Apache-2.0 | ~343 MB | 7,104 | 2025-01-04 | Deepfake and synthetic faces vs real facial photography (CelebA, FFHQ) |
| **D** | `NYUAD-ComNets/NYUAD_AI-generated_images_detector` | ViT (`ViTForImageClassification`) | Apache-2.0 | ~343 MB | 671 | 2025-01-13 | DALL-E and Stable Diffusion generated images vs real images |

*Status: Per protocol gate failure on all benchmark datasets, zero weights were downloaded.*

---

## 3. Metadata Shortcut Audit Results

5-fold cross-validated classifiers were trained strictly on container metadata features (`file_size`, `width`, `height`, `is_png`, `aspect_ratio`):

| Evaluation Dataset | Sample Size $N$ (Reals / Fakes) | Metadata Logistic Regression AUC | Metadata Random Forest AUC | Protocol Gate ($\le 0.70$) | Benchmark Certification Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Outside Set** | 230 (124 reals / 106 fakes) | **0.9614** | **0.9687** | **FAIL** ($> 0.70$) | **Disqualified (Trivial container shortcut)** |
| **Aligned F3** (`f3_sd15`) | 1,535 (100 reals / 1,435 fakes) | **0.9578** | **0.9095** | **FAIL** ($> 0.70$) | **Disqualified (PNG structure shortcut)** |
| **Aligned F2** (`f2_sdturbo`) | 1,569 (100 reals / 1,469 fakes) | **0.7617** | **0.7073** | **FAIL** ($> 0.70$) | **Disqualified (Dimension/format shortcut)** |
| **StyleGAN test_indist** | 4,488 (2,995 reals / 1,493 fakes) | 0.6243 | 0.6992 | **PASS** ($\le 0.70$) | Valid (StyleGAN only) |
| **StyleGAN test_xgen** | 16,191 (2,995 reals / 13,196 fakes) | 0.6700 | 0.6747 | **PASS** ($\le 0.70$) | Valid (StyleGAN only) |

---

## 4. Audit of Step 10 Commit `292070b`

Commit `292070b` ("module3 step10: hardening, model card, release checklist") was committed on Fri Oct 30 00:51:43 2026. Per project records, **this Step 10 work has not been formally reviewed by the user**.

`git show --stat 292070b` records the following modified/created files:
```text
 RELEASE_CHECKLIST.md            |  80 ++++++++++++++++++++
 app.py                          |   2 +-
 docs/module3/MODEL_CARD.md      |  90 ++++++++++++++++++++++
 docs/module3/README.md          | 127 +++++++++++++++++++++++++++++++
 docs/module3/WEB_INTEGRATION.md |   2 +-
 module3/web/pdf_report.py       |   4 +-
 module3/web/routes.py           |  11 +--
 templates/deepfake/results.html |  12 ++-
 test_module3_web.py             | 163 +++++++++++++++++++++++++++++++++++++++-
 9 files changed, 478 insertions(+), 13 deletions(-)
```

---

## 5. Next Phase Implications

1. **Fix Phase 2 Closed:** No modern-generator neural classifier is adopted. No code, weights, or database modifications have been introduced.
2. **Phase 3 Focus:** Physical pixel-level forensic analyses (frequency spectrum analysis, PRNU sensor noise, error level analysis, or local texture gradients) that operate independently of trained neural feature spaces.


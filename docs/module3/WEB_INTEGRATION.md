# Module 3 Web Integration & Forensic Service Architecture

**Module:** Deepfake & Synthetic Media Detection  
**Step:** Step 9 of 10  
**Blueprint:** `deepfake_detection` mounted at `/deepfake-detection`  
**Production Model:** Step 5 Augmented harm128 Classifier (`harm128_aug_model.joblib`)  
**Production Calibrator:** Step 8 Platt Logistic Calibrator (`step8_calibrator.joblib`)  
**Calibrated Decision Thresholds:** $t_{\text{low}} = 0.8682$, $t_{\text{high}} = 0.9156$  
**Protocol Pre-Registration SHA-256:** `861e9e73f9d33660e6bd8c745943a2dd96006b3ee4dd6e2a3acf4719c4cd6751`

---

## 1. Executive Summary

Step 9 integrates Module 3 into the Forenix forensic analysis platform. The integration delivers a scope-first web interface, secure in-memory ingestion, calibrated probability scoring, visual sensitivity heatmaps, and formal forensic PDF dossier export.

All aspects of the implementation strictly comply with Forenix's negative result policy, zero raw byte retention contract, and IDOR enumeration defenses.

---

## 2. Blueprint Routes & Endpoints

| Method | Endpoint | Description | Security Controls |
| :--- | :--- | :--- | :--- |
| `GET` | `/deepfake-detection/` | Upload interface, scope notice, and user history | `@login_required` |
| `POST` | `/deepfake-detection/analyze` | In-memory image analysis & DB persistence | `@login_required`, CSRF, Rate limit (20/hr), Magic bytes, 10MB limit |
| `GET` | `/deepfake-detection/results/<id>` | Full forensic report with gauge & sensitivity map | `@login_required`, Strict ownership check (404) |
| `GET` | `/deepfake-detection/export/<id>` | Complete JSON dossier export | `@login_required`, Strict ownership check (404) |
| `GET` | `/deepfake-detection/report/<id>` | ReportLab forensic PDF dossier export | `@login_required`, Strict ownership check (404) |
| `POST` | `/deepfake-detection/delete/<id>` | Delete analysis and associated blobs | `@login_required`, CSRF, Strict ownership check (404) |
| `GET` | `/deepfake-detection/thumbnail/<id>` | Authenticated 256px face crop thumbnail | `@login_required`, Strict ownership check (404) |
| `GET` | `/deepfake-detection/heatmap/<id>` | Authenticated occlusion sensitivity map | `@login_required`, Strict ownership check (404) |

---

## 3. Security & Operational Hardening

### 3.1 Zero Raw Byte Retention Contract
- **In-Memory Streaming:** Uploaded image files are read strictly in memory via `io.BytesIO`. At no point in the lifecycle is the original image written to persistent disk or database storage.
- **Retained Artifacts:** Forenix stores only:
  1. Standard forensic metadata (SHA-256, filename, timestamp, model version, protocol hash).
  2. Extracted 256x256 bicubic face thumbnail PNG (`thumbnail_png` BLOB).
  3. Occlusion sensitivity map PNG (`heatmap_png` BLOB).
- **Temporary File Cleanup:** Any transient heatmap files generated during patch occlusion testing are immediately read into memory and removed from disk.

### 3.2 Defensive Ingestion & Sanitization
- **File Extension Filter:** Restricted exclusively to `.jpg`, `.jpeg`, `.png`, and `.webp`.
- **Magic Byte Validation:** Direct header byte inspection (`FF D8 FF` for JPEG, `89 50 4E 47` for PNG, `RIFF...WEBP` for WEBP) rejects disguised binaries or renamed executables.
- **Decompression Bomb Protection:** PIL max pixel threshold is capped at 50,000,000 pixels (`Image.MAX_IMAGE_PIXELS = 50_000_000`) to neutralize pixel flood attacks.
- **Payload Size Restriction:** Strict 10MB maximum payload limit enforced before memory allocation.
- **Thread Safety:** GPU/CPU forward inference passes are serialized under `threading.Lock()` to prevent race conditions across concurrent web requests.

### 3.3 Access Control & IDOR Defense
- **Enumeration Protection:** If a user attempts to view, export, download, or delete an analysis record owned by another investigator, the application returns HTTP 404 (redirecting to dashboard with "The requested resource was not found") rather than HTTP 403 Forbidden. This prevents unauthorized attackers from enumerating valid investigation IDs.

---

## 4. Evidentiary Standards & Verdict Vocabulary

In compliance with forensic pre-registration and negative result protocols, conclusions are restricted to four standardized states:

1. **NOT FLAGGED ($p \le 0.8682$):**
   - The image does not exhibit statistical artifacts characteristic of StyleGAN-family synthesis.
   - **Crucial Rule:** The interface, JSON export, and PDF dossier **never** declare an image "authentic", "real", or "human". Absence of StyleGAN artifacts is not proof of authenticity.
2. **LIKELY SYNTHETIC (StyleGAN-family) ($p \ge 0.9156$):**
   - Latent space and high-frequency spectral artifacts characteristic of StyleGAN architectures were detected with high statistical confidence.
3. **UNCERTAIN ($0.8682 < p < 0.9156$):**
   - The calibrated probability falls within the decision margin. Neither synthetic attribution nor negative clearance is statistically defensible.
4. **REJECTED:**
   - The uploaded media failed ingestion requirements (no face detected, face resolution $< 40\text{px}$, or corrupt image structure).

### Generator Scope Limitation
Every report and user interface view displays the mandatory scope banner:
> *"Validated only for StyleGAN-family synthetic faces. Modern generators (diffusion/closed APIs) are not validated; a NOT FLAGGED result is not proof of authenticity."*
Empirical recall on StyleGAN is $\sim 70\%$ at a $1\%$ false positive rate. On modern diffusion architectures (Midjourney, DALL-E 3, SDXL, Flux), empirical recall drops to $\sim 2\%$.

---

## 5. Visual Evidence & Sensitivity Mapping

- **Face Thumbnail:** 256x256 bicubic crop centered on the headline face bounding box.
- **Occlusion Sensitivity Map:** Generated via sliding window patch occlusion across the 224x224 crop ($32\times 32$ patch, stride 16, 169 patches). The turbo colormap visualization highlights facial regions exerting the strongest influence on model score reduction.
- **Mandatory Disclaimer:** Labeled in-canvas and in UI as *"sensitivity map, not proof; shows regions influencing the score, not pixel-level authenticity"*.

---

## 6. Multi-Channel Forensic Architecture & Synthesis Policy

To address modern generative models without compromising calibration on StyleGAN faces, Forenix Module 3 implements a dual-channel architecture:

### 6.1 Channel 1: Digital Provenance & Metadata
- **Checks Performed:** Cryptographic C2PA manifests (`c2pa` JUMBF boxes), IPTC/XMP generative AI metadata (`digitalSourceType: trainedAlgorithmicMedia`, generation software markers), PNG chunk analysis (`caBX`), and corner watermark template matching.
- **Scope & Independence:** Runs across the entire file's container bytes before face detection. Operates even when no face exists in the image.
- **Reporting Standard:** C2PA signature status is strictly reported as `"present, signature NOT verified"` (parsed without verification against a root trust list).
- **Watermark Threshold:** Watermark alone produces `"UNCERTAIN - possible AI mark"`, never a definitive positive attribution.
- **Blind Spot:** Stripped metadata, screenshots, compressed re-saves, or social media uploads strip container provenance without altering the visual image content.

### 6.2 Channel 2: StyleGAN Facial Artifact Detector
- **Checks Performed:** BlazeFace face detection, harmonized 128px face normalization, CLIP ViT-B/16 `concat_last4` representation, PCA dimensionality reduction, and calibrated logistic regression probe.
- **Calibrated Thresholds:** $t_{\text{low}} = 0.8682$, $t_{\text{high}} = 0.9156$.
- **Blind Spot:** Validated exclusively on StyleGAN-family facial artifacts (~77% recall on `test_indist`). Modern diffusion models (SD, Midjourney, FLUX) and closed APIs (Gemini, DALL-E) pass as `NOT FLAGGED` because their artifact distributions lie outside StyleGAN feature space.

### 6.3 Executive Verdict Synthesis Hierarchy
```
If C2PA or Generative AI Metadata found:
    -> "AI PROVENANCE FOUND"
Elif Corner Visible Watermark detected:
    -> "UNCERTAIN - possible AI mark"
Else:
    -> Face Detector Verdict:
       - LIKELY SYNTHETIC (StyleGAN-family)  [if p >= t_high]
       - UNCERTAIN                          [if t_low < p < t_high or degraded input]
       - NOT FLAGGED                        [if p <= t_low]
       - REJECTED                           [if no face, face < 40px, or invalid input]
```

### 6.4 Mandatory Negative Result Disclaimer
Whenever `NOT FLAGGED` is rendered in HTML, JSON, or PDF, the following disclaimer is displayed:
> *"No channel flagged this image. This is not proof of authenticity: modern AI generators, manual editing, and novel synthesis methods leave no trace on these detectors."*

---

## 7. Database Migration & Schema

### Schema Definition (`schema.sql`)
```sql
CREATE TABLE IF NOT EXISTS deepfake_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    verdict TEXT NOT NULL,
    calibrated_probability REAL,
    raw_score REAL,
    thresholds_json TEXT NOT NULL,
    reject_reason TEXT,
    per_face_json TEXT,
    quality_json TEXT,
    thumbnail_png BLOB,
    heatmap_png BLOB,
    model_version TEXT NOT NULL,
    protocol_hash TEXT NOT NULL,
    scope_text TEXT NOT NULL,
    channel_results_json TEXT,
    provenance_json TEXT,
    overall_verdict TEXT,
    FOREIGN KEY(user_id) REFERENCES User(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_deepfake_analyses_user ON deepfake_analyses(user_id);
```

### Non-Destructive Migration & Verification
- Prior to migration, `usb_forensics.db` was backed up to `C:\Backups\usb_forensics_pre_fix3.db` ($19,591,168$ bytes).
- Non-destructive `ALTER TABLE` checks added to `database.setup_database()`.
- Backward compatibility: Legacy database rows with `NULL` in `channel_results_json` render smoothly with fallback defaults in HTML, JSON, and PDF views.

---

## 8. Verification & Automated Test Coverage

The integration is verified by `test_module3_web.py` (23 tests):
- Authentication & CSRF enforcement across all routes.
- Input defenses: disallowed extensions, magic byte tampering, decompression bombs, 10MB limit.
- Rate limiting: HTTP 429 after 20 analyses in 1 hour.
- Ownership isolation: HTTP 404 on cross-user IDOR access attempts.
- Rejection triage: distinct explanations for `NO_FACE`, `FACE_TOO_SMALL`, and `INVALID`.
- Multi-face breakdown: per-face cards and calibrated scores.
- Scope & verdict language: mandatory scope statement and absolute prohibition of "authentic" or "real" as conclusions.
- Multi-channel tests:
  - Provenance-positive synthetic PNG yields "AI PROVENANCE FOUND" across HTML, JSON, and PDF.
  - Image with NO face still executes provenance channel.
  - Mandatory NOT FLAGGED disclaimer presence.
  - Prohibited terms audit across all serialized outputs.
  - Legacy DB row safe rendering with backward-compatible defaults.
  - Formal PDF dossier multi-channel forensic breakdown table.


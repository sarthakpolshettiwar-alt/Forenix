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

Step 9 integrates Module 3 into the Forenix forensic analysis platform. The integration delivers a scope-first web interface, secure in-memory ingestion, calibrated probability scoring, visual sensitivity heatmaps, and formal court-admissible PDF dossier export.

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

## 6. Database Migration & Schema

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
    FOREIGN KEY(user_id) REFERENCES User(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_deepfake_analyses_user ON deepfake_analyses(user_id);
```

### Non-Destructive Migration & Verification
- Prior to migration, `usb_forensics.db` was backed up to `C:\Backups\usb_forensics.db.bak_step9` ($15,564,800$ bytes).
- Migration applied cleanly via `database.setup_database()`.
- Cascading delete verified: Deleting a `User` record automatically purges all associated `deepfake_analyses` records.

---

## 7. Verification & Automated Test Coverage

The integration is verified by `test_module3_web.py` (13 tests):
- `test_anonymous_redirected_to_login`: Validates anonymous redirection on all 8 routes.
- `test_csrf_enforcement_on_mutating_endpoints`: Rejects unauthenticated mutating POSTs with HTTP 400.
- `test_decompression_bomb_defense`: Rejects oversized dimension bombs safely.
- `test_ownership_isolation_returns_404`: Verifies IDOR defense (User Beta cannot read/delete User Alpha records).
- `test_record_deletion_and_account_cascade`: Verifies record deletion and cascading removal on account deletion.
- `test_rejection_pipeline_no_face`: Flat gray image returns `REJECTED` (`NO_FACE`).
- `test_successful_face_analysis`: End-to-end inference on real face crop generates valid probability and visual blobs.
- `test_upload_rejects_disallowed_extension`: Rejects non-image files (`.exe`).
- `test_upload_rejects_fake_magic_bytes`: Rejects renamed binaries with fake `.jpg` extensions.
- `test_upload_rejects_oversized_file`: Rejects uploads $> 10\text{MB}$.
- `test_zero_raw_byte_retention`: Asserts no raw image columns or residual upload files exist.
- `test_scope_and_verdict_language`: Confirms mandatory scope statement and absence of "authentic" or "real" conclusions.
- `test_json_and_pdf_export`: Validates complete JSON payload and valid `%PDF-` document structure.


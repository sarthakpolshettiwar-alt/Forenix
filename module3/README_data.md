# Module 3: Deepfake Detection — Data Preparation Pipeline

This directory contains the data preparation, audit, deduplication, and leakage-safe dataset splitting pipeline for Forenix Module 3 (Deepfake Detection).

---

## 1. Environment & Prerequisites

Execution requires the Python 3.12 GPU environment configured with CUDA PyTorch:

```powershell
# Active virtual environment
C:\envs\forenix_gpu\Scripts\python.exe
```

### Required Source Archives (Read-Only)
- `C:\Dataset\140k real and fake.zip`
- `C:\Dataset\ffhq faces.zip`
- `C:\Dataset\StyleGAN3.zip`

---

## 2. Pipeline Execution Commands

### Inspection / Dry-Run Mode
Inspects zip headers, directory hierarchies, non-image files, and label mappings without writing or extracting files:

```powershell
C:\envs\forenix_gpu\Scripts\python.exe module3\data_prep.py --dry-run
```

### Full End-to-End Pipeline
Executes Phases 0 through 7:
1. **Phase 0:** Pre-check & hardware validation.
2. **Phase 1:** Zip inspection.
3. **Phase 2:** Deterministic sampling (`seed=42`) and safe zip extraction to `C:\Dataset\raw\<source>\<label>\` with zip-slip safety.
4. **Phase 3:** Per-image PIL decode verification, metadata collection, and SHA256 / pHash calculation.
5. **Phase 4:** Shortcut audit and predictability modeling with DecisionTree and LogisticRegression.
6. **Phase 5:** Exact + Near-duplicate detection (Hamming distance $\le 4$) via 5-band pigeonhole trick, brute-force validation on 2,000 samples, contact sheet generation, Union-Find clustering, label conflict filtering, and representative selection.
7. **Phase 6:** Leakage-safe stratified splits (train, val, test_indist, test_xgen) with real image capping at 20,000.
8. **Phase 7:** Manifest export (`manifest.csv`, `dropped.csv`, `data_report.json`).

```powershell
C:\envs\forenix_gpu\Scripts\python.exe module3\data_prep.py
```

---

## 3. Automated Integrity Verification

To run the automated split leakage and integrity test suite:

```powershell
C:\envs\forenix_gpu\Scripts\python.exe -m pytest -v test_module3_split_integrity.py
```

---

## 4. Output Artifacts

- **Manifest:** `C:\Dataset\manifests\manifest.csv`
- **Dropped Records:** `C:\Dataset\manifests\dropped.csv`
- **Telemetry JSON:** `C:\Dataset\manifests\data_report.json`
- **Duplicate Visual Contact Sheets:**
  - `C:\Dataset\manifests\dup_checks\dup_dist_0.png`
  - `C:\Dataset\manifests\dup_checks\dup_dist_2.png`
  - `C:\Dataset\manifests\dup_checks\dup_dist_4.png`
  - `C:\Dataset\manifests\dup_checks\dup_dist_6.png`
- **Comprehensive Report:** `docs\module3\DATA_REPORT.md`

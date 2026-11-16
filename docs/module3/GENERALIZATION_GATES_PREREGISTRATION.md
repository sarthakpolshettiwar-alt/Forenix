# Module 3 Generalized Model Adoption Decision Gates (Pre-Registration)

**Document ID:** FORENIX-M3-GATE-PREREG-2026-11  
**Module:** Module 3 — Deepfake & Synthetic Face Detection  
**Status:** Pre-Registered Mandatory Adoption Gates  
**Date:** November 16, 2026  

To prevent premature, confounded, or biased adoption of any generalized deepfake detection model into Forenix Module 3, the following strict forensic acceptance gates are formally pre-registered before further evaluation:

---

## Pre-Registered Adoption Gates

### Gate 1: Non-Visual Shortcut Control (AUC <= 0.70)
- **Requirement:** Every non-visual metadata shortcut baseline (models trained strictly on non-semantic features: upscale factor `224 / crop_side_px`, original image width, height, format/JPEG container, Laplacian blur variance, and brightness) must achieve an ROC-AUC <= 0.70 across all generator vs. real evaluation pairs on the train-to-validation split.
- **Fail Condition:** If any generator pair achieves ROC-AUC > 0.70 on shortcut features alone, the model training distribution is confounded by non-visual artifact cues and the generalized model CANNOT be adopted without resolution/format neutralization.

### Gate 2: True Unseen Generator Generalization (Lower 95% CI > 0.85)
- **Requirement:** On a generator family completely disjoint from all model choices, feature selection, and hyperparameter tuning (a generator never evaluated or inspected during development), the lower bound of the 95% bootstrap confidence interval for ROC-AUC must strictly exceed 0.85 (`lower_CI > 0.85`).
- **Fail Condition:** If the lower 95% CI is <= 0.85, the model fails to demonstrate verified out-of-distribution general synthetic face awareness.

### Gate 3: In-the-Wild Real False Positive Rate Protection (FPR <= 2.0%)
- **Requirement:** On unconstrained outside web real human photographs (`outside/real`), the calibrated False Positive Rate (FPR) at the operating threshold $t_{\text{high}}$ must remain <= 2.0%.
- **Fail Condition:** If the real FPR on outside authentic photos exceeds 2.0%, the detector creates an unacceptable forensic false accusation risk in production casework.

### Gate 4: In-Domain Legacy Retention (StyleGAN AUC Drop <= 0.01)
- **Requirement:** Evaluated on identical test sets (`test_indist` and `test_xgen`), the generalized model must not degrade ROC-AUC by more than 0.01 compared to the frozen baseline model (`delta_AUC >= -0.01`).
- **Fail Condition:** If StyleGAN detection degrades by > 0.01 AUC, legacy in-domain capability is compromised.

---

## Governance Commitment
- The baseline model remains the production default (`FORENIX_MODEL_MODE=baseline`).
- The generalized model shall be classified strictly as experimental/candidate and shall NOT be described as validated or promoted to production unless all four pre-registered gates are definitively satisfied with verifiable, non-hallucinated empirical evidence.

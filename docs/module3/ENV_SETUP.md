# Forenix Module 3: Deepfake Detection — Environment Setup & Hardware Specification

**Document Version:** 1.0  
**Environment Path:** `C:\envs\forenix_gpu\Scripts\python.exe`  
**Execution Platform:** Windows 11 (PowerShell)  

---

## 1. Verified Software Environment

Derived directly from active environment queries (`python -c` and `pip freeze`):

| Component | Verified Version | Notes |
| :--- | :--- | :--- |
| **Python** | 3.12.10 (AMD64) | Active binary: `C:\envs\forenix_gpu\Scripts\python.exe` |
| **PyTorch** | 2.6.0+cu124 | Compiled with CUDA 12.4 support |
| **CUDA Runtime** | 12.4 | Driver/Toolkit runtime |
| **Transformers** | 5.19.0 | HuggingFace Transformers |
| **MediaPipe** | 1.1.1 | Face detection & landmarking |
| **Scikit-Learn** | 1.6.0 | Classifier training, metrics & evaluation |
| **Pillow** | 11.0.0 | Image decoding and variant transformations |
| **OpenCV** | 4.10.0 | Fast image array operations |

A full frozen snapshot of all installed packages is preserved in `requirements-module3.txt`.

---

## 2. Hardware Specification & Benchmark

| Parameter | Measured Value | Operational Guidance |
| :--- | :--- | :--- |
| **GPU Model** | NVIDIA GeForce RTX 3050 A Laptop GPU | Single dedicated GPU device |
| **Total VRAM** | 4.00 GB (4,096 MB) | Hardware memory capacity |
| **Baseline Free VRAM** | 3.17 GB (3,246 MB) | Available before model allocation |
| **CLIP Batch Size** | **64** | Measured peak VRAM: **799.3 MB** |
| **Inference Precision** | `float16` on CUDA | Maximizes throughput and prevents OOM |
| **DataLoader Workers** | **`num_workers = 0`** | Windows multiprocessing spawn child process worker failures; 0 is required for reliable execution on Windows |
| **Extraction Throughput** | $\approx 137.7\text{ images/second}$ | Measured on Step 4 face crops |

---

## 3. Directory Layout & Dataset Anchors

- **Manifests:** `C:\Dataset\manifests\manifest_faces.csv`
- **Extracted Crops:** `C:\Dataset\faces\{harm128, harm, raw}\`
- **Frozen Embeddings:** `C:\Dataset\embeddings\{harm128, harm, raw}\`
- **Trained Artifacts:** `C:\Dataset\trained\`
- **Augmentation Working Dir:** `C:\Dataset\faces_aug\`

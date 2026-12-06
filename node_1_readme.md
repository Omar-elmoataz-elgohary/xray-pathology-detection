# Node 1: DenseNet-121 Fracture Classification & Grad-CAM Interpretability

**Branch:** `node1-densenet`  
**Role:** Primary global fracture probability estimator, clinical triage threshold benchmark, and visual saliency (Grad-CAM) anchor for the four-node X-ray fracture detection pipeline.

---

## 1. Overview & Architecture

Node 1 trains a **DenseNet-121** backbone (`timm`) on deduplicated musculoskeletal radiographs from the **FracAtlas** dataset (`4,083` total scans across hand, wrist, forearm, elbow, shoulder, and lower-limb extremities). 

### Key Design Decisions
* **Dense Feature Reuse (`DenseNet-121`):** Intra-block channel concatenation preserves low-level high-frequency edge filters (cortical discontinuities and non-displaced hairline fracture lines) alongside deep semantic joint representations.
* **Leakage-Free Stratified Splits:** Uses the repository's static, deduplicated `70% / 15% / 15%` manifests (`splits/train.csv`, `splits/val.csv`, `splits/test.csv`). `splits/test.csv` (`602` scans: `96` fracture-positive, `506` healthy) remains strictly quarantined during training and threshold calibration.
* **Aspect-Preserved $512 \times 512$ CLAHE Normalization (`dataset.py`):**
  * Scales the longest image edge to `512` pixels and applies symmetric zero-padding to prevent geometric warping of fracture lines.
  * Applies **CLAHE** (`clip_limit=2.0`, `tile_grid_size=(8, 8)`) to normalize local trabecular bone contrast across heterogeneous X-ray scanners without amplifying background noise.
  * Applies scanner-invariant geometric and photometric augmentations during training (`is_train=True`) and deterministic inference during validation/testing (`is_train=False`).
* **Training Protocol (`2_train_classifier.py`):** `20` epochs, batch size `16`, `AdamW` (`lr=1e-4`), `CosineAnnealingLR`, `BCEWithLogitsLoss`, and FP16/FP32 Automatic Mixed Precision (`AMP`), checkpointed strictly on validation AUROC (`weights/densenet121_baseline_best.pth`).

---

## 2. Locked Benchmark Performance

Evaluated deterministically using `weights/densenet121_baseline_best.pth`:

| Split / Audit Subset | Sample Count | AUROC | PR-AUC | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Validation (`splits/val.csv`)** | 601 | **0.9602** | **0.8908** | Model selection & triage threshold calibration |
| **Locked Test (`splits/test.csv`)** | 602 | **0.9507** | **0.8643** | Quarantined final benchmark (`96` pos / `506` neg) |
| **Implant-Free Test Subset** | 591 | **0.9447** | — | Confirms zero reliance on surgical plates/screws/casts |

### Clinical Operating Thresholds (`splits/test.csv`)

| Operating Mode | Threshold ($\tau$) | Sensitivity (Recall) | Specificity | Accuracy | Clinical Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default Cutoff** | `0.500` | `85.42%` (`82/96`) | `93.08%` (`471/506`) | `91.86%` | Balanced precision/recall |
| **Emergency Triage Cutoff** | `0.190` | **`90.62%` (`87/96`)** | `87.15%` (`441/506`) | `87.71%` | Cuts false negatives by `35.7%` |

---

## 3. Repository Structure (Node 1 Files)

```text
xray-pathology-detection/
├── dataset.py                   # XRayDataset: 512x512 aspect padding, CLAHE, augmentations
├── 2_train_classifier.py        # DenseNet-121 training loop (AdamW, CosineAnnealing, AMP)
├── 3_evaluate_node1.py          # Locked test evaluation, operating cutoffs & implant-free audit
├── 4_gradcam_audit.py           # Native PyTorch forward/backward hooks for Grad-CAM overlays
├── export_node1_val.py          # Deterministic export of baseline val & test probability CSVs
├── splits/
│   ├── train.csv                # 70% training split
│   ├── val.csv                  # 15% validation split (601 scans)
│   └── test.csv                 # 15% locked test split (602 scans)
├── weights/
│   └── densenet121_baseline_best.pth  # Locked baseline checkpoint (ignored by Git)
├── predictions/
│   ├── node1_val_preds.csv      # Validation probabilities for Node 4 ensemble tuning
│   └── node1_test_preds.csv     # Locked test probabilities for Node 4 final evaluation
└── outputs/
    └── gradcam/                 # Side-by-side CLAHE + JET Grad-CAM saliency panels
```

---

## 4. Setup & Reproduction

### 4.1 Environment & Dataset Setup
1. Activate the virtual environment and install dependencies (online or via the offline `wheelhouse/` bundle):
   ```powershell
   .\venv\Scripts\activate
   pip install --no-index --find-links=wheelhouse -r requirements.txt
   ```
2. Place the unsplit **FracAtlas** dataset (`mahmudulhasantasin/fracatlas-original-dataset`) directly inside `data/fracatlas/` so `Annotations/`, `images/`, `Utilities/`, and `dataset.csv` sit at the root of `data/fracatlas/`.

### 4.2 Training, Evaluation & Exporting Predictions
* **Train DenseNet-121 from scratch (optional — locked weights already exist):**
  ```powershell
  python 2_train_classifier.py --model_name densenet121 --epochs 20 --batch_size 16 --lr 1e-4
  ```
* **Export Locked Validation & Test Probabilities (for Node 4 Ensemble):**
  ```powershell
  python export_node1_val.py
  ```
* **Run Clinical Threshold & Implant-Free Shortcut Audit:**
  ```powershell
  python 3_evaluate_node1.py
  ```
* **Generate Grad-CAM Saliency Overlays:**
  ```powershell
  python 4_gradcam_audit.py
  ```

---

## 5. Downstream Integration Contract (Node 4)

Node 1 exposes three artifacts for Phase 4 ensemble fusion and clinical UI integration:
1. **`predictions/node1_val_preds.csv` & `predictions/node1_test_preds.csv`:** Standardized CSV schema (`image_path, label, densenet121_prob`) aligned 1-to-1 with `splits/val.csv` and `splits/test.csv` for convex probability blending with Node 2 (`ConvNeXt-Tiny`).
2. **`weights/densenet121_baseline_best.pth`:** Loaded by the clinical UI inference backend for live single-image scoring and real-time Grad-CAM heatmap rendering alongside Node 3's (`YOLOv11`) fracture bounding boxes.
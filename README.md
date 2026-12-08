# Multi-Node X-Ray Fracture Diagnostic & Triage Suite

Calibrated 3-node ensemble (**DenseNet121**, **ConvNeXt-Tiny**, and **YOLOv11s**) with Grad-CAM / bounding-box spatial overlays, single-image diagnosis, multi-view patient study aggregation, batch triage queuing, and automated PDF clinical reporting.

## Quickstart (Run Locally)

1. **Clone and create a virtual environment:**
   - `git clone https://github.com/Omar-elmoataz-elgohary/xray-pathology-detection.git`
   - `cd xray-pathology-detection`
   - `python -m venv .venv`
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - Linux/macOS: `source .venv/bin/activate`

2. **Install dependencies:**
   - `pip install -r requirements.txt`

3. **Download trained weights:**
   - Download `xray_weights_v1.zip` from the **Releases** page of this repository and extract `convnext_tiny_best.pth`, `densenet121_best.pth`, and `yolo11s_best.pt` into `weights/` alongside `weights/ensemble_config.json`.

4. **Launch the Gradio UI:**
   - `python app.py`
   - Open `http://127.0.0.1:7860` in your browser. Four sample X-rays are included in `sample_xrays/` for immediate testing.

## Retraining & Calibration Pipeline
Download the **FracAtlas** dataset into `data/fracatlas/` and run:
1. `0_build_metadata.py` -> `1_prepare_data.py` -> `2_train_classifier.py`
2. `3_evaluate_node1.py` / `3_evaluate_node2.py` / `export_boxes.py`
3. `4_ensemble_calibrate.py` -> `5_plot_predictions.py`

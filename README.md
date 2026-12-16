# Calibrated 3-Node X-Ray Fracture Triage Workstation

Zero-cloud clinical triage suite combining **DenseNet-121**, **ConvNeXt-Tiny**, and **YOLOv11s** with **Platt calibration**, per-node Grad-CAM and bounding-box overlays, DICOM parsing, multi-view patient study aggregation, and automated PDF audit reports.

## System Architecture & Team Contributions

| Node / Module | Architecture / Role | Key Responsibilities | Contributor |
| :--- | :--- | :--- | :--- |
| **Node 1** | **DenseNet-121 + Grad-CAM** | FracAtlas patient-grouped curation, 512×512 aspect-preserved padding + CLAHE preprocessing, binary fracture classification, and Grad-CAM explainability | Omar Elmoataz Elgohary ([@Omar-elmoataz-elgohary](https://github.com/Omar-elmoataz-elgohary)) |
| **Node 2** | **ConvNeXt-Tiny & Ensemble** | Complementary modern ConvNet classification branch and Platt-calibrated soft-voting ensemble | Saif Elrefaie ([@Saif-Wael-Elrefaie](https://github.com/Saif-Wael-Elrefaie)) |
| **Node 3** | **YOLOv11s** | Spatial bounding-box fracture localization and region-level detection | Hassan Samy ([@enghassan-samy](https://github.com/enghassan-samy)) |
| **Node 4** | **PACS Gradio Workstation** | Interactive diagnostic workstation (`workstation_ui.py`), multi-view patient study aggregation (`multiview_study.py`), DICOM strip, demo presets, and PDF audit reports | Omar Al-Adly ([@engomar-aladly](https://github.com/engomar-aladly)) |

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
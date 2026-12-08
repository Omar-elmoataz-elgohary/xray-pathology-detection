from multiview_study import run_multiview_ui
import datetime
import json
import os
import tempfile
import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import pydicom
import timm
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from scipy.special import logit, expit
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from dataset import get_transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VAL_TRANSFORMS = get_transforms(is_train=False)


def norm_path(p: str) -> str:
    return str(p).replace("\\", "/").strip()


def load_ensemble_config() -> dict:
    cfg_path = "weights/ensemble_config.json"
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "active_nodes": ["node2_convnext"],
        "weights": {"node2_convnext": 1.0},
        "threshold": 0.50,
        "calibrators": {},
    }


def apply_calibrator(score: float, node_name: str, config: dict) -> float:
    cal = config.get("calibrators", {}).get(node_name)
    if not cal:
        return float(score)
    eps = 1e-6
    clipped = float(np.clip(score, eps, 1.0 - eps))
    x = logit(np.sqrt(clipped)) if cal.get("is_detector", False) else logit(clipped)
    return float(expit(cal["coef"] * x + cal["intercept"]))


def read_xray_rgb(file_path: str) -> np.ndarray:
    if file_path.lower().endswith(".dcm"):
        dcm = pydicom.dcmread(file_path)
        img = dcm.pixel_array.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-6) * 255.0
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    bgr = cv2.imread(file_path)
    if bgr is None:
        raise ValueError(f"Could not read image file: {file_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_clahe_512_display(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = 512.0 / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_top = (512 - nh) // 2
    pad_bottom = 512 - nh - pad_top
    pad_left = (512 - nw) // 2
    pad_right = 512 - nw - pad_left
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    lab = cv2.cvtColor(padded, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2RGB)


def boxes_to_512_heatmap(boxes_xyxy_conf: list[tuple], orig_hw: tuple[int, int]) -> np.ndarray:
    heatmap = np.zeros((512, 512), dtype=np.float32)
    if not boxes_xyxy_conf:
        return heatmap
    h, w = orig_hw
    scale = 512.0 / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    pad_top = (512 - nh) // 2
    pad_left = (512 - nw) // 2

    yy, xx = np.mgrid[0:512, 0:512]
    for x1, y1, x2, y2, conf in boxes_xyxy_conf:
        bx1 = x1 * scale + pad_left
        by1 = y1 * scale + pad_top
        bx2 = x2 * scale + pad_left
        by2 = y2 * scale + pad_top
        cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        sx = max((bx2 - bx1) * 0.35, 12.0)
        sy = max((by2 - by1) * 0.35, 12.0)
        gauss = np.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2) + ((yy - cy) ** 2) / (2.0 * sy ** 2)))
        heatmap = np.maximum(heatmap, gauss * float(conf))

    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap


class EnsembleDiagnosticEngine:
    def __init__(self):
        self.config = load_ensemble_config()
        self.models = {}
        self.cams = {}
        self.yolo_model = None
        self.offline_boxes = {}
        self.known_split_images = set()
        for sp in ["splits/val.csv", "splits/test.csv"]:
            if os.path.exists(sp):
                for p in pd.read_csv(sp)["image_path"]:
                    self.known_split_images.add(os.path.basename(norm_path(p)))

        n1_w = "weights/densenet121_best.pth"
        if os.path.exists(n1_w):
            m1 = timm.create_model("densenet121", pretrained=False, num_classes=1)
            m1.load_state_dict(torch.load(n1_w, map_location=DEVICE, weights_only=True))
            for mod in m1.modules():
                if hasattr(mod, "inplace"):
                    mod.inplace = False
            m1.to(DEVICE).eval()
            self.models["node1_densenet"] = m1
            self.cams["node1_densenet"] = GradCAM(model=m1, target_layers=[m1.features.norm5])

        n2_w = "weights/convnext_tiny_best.pth"
        if os.path.exists(n2_w):
            m2 = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
            m2.load_state_dict(torch.load(n2_w, map_location=DEVICE, weights_only=True))
            m2.to(DEVICE).eval()
            self.models["node2_convnext"] = m2
            self.cams["node2_convnext"] = GradCAM(model=m2, target_layers=[m2.stages[-1].blocks[-1]])

        for y_path in ["weights/yolo11s_best.pt", "weights/best.pt", "runs/detect/node3_yolo11s/weights/best.pt"]:
            if os.path.exists(y_path):
                from ultralytics import YOLO
                self.yolo_model = YOLO(y_path)
                break

        for csv_p in ["predictions/node3_val_boxes.csv", "predictions/node3_yolo_boxes.csv"]:
            if os.path.exists(csv_p):
                df_b = pd.read_csv(csv_p)
                for _, r in df_b.iterrows():
                    key = os.path.basename(norm_path(r["image_path"]))
                    self.offline_boxes.setdefault(key, []).append(
                        (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["confidence"]))
                    )

    def predict_single(self, file_path: str) -> dict:
        rgb = read_xray_rgb(file_path)
        orig_hw = rgb.shape[:2]
        disp_512 = make_clahe_512_display(rgb)
        disp_float = disp_512.astype(np.float32) / 255.0

        tensor = VAL_TRANSFORMS(image=rgb)["image"].unsqueeze(0).to(DEVICE)

        raw_scores = {}
        cal_scores = {}
        heatmaps = {}

        for node_key, model in self.models.items():
            try:
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                dev = next(model.parameters()).device
                inp = tensor.to(dev)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    prob = float(torch.sigmoid(model(inp).float()).item())
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    cam_map = self.cams[node_key](input_tensor=inp, targets=None)[0]
            except torch.OutOfMemoryError:
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                model.to("cpu")
                target_layer = [model.features.norm5] if node_key == "node1_densenet" else [model.stages[-1].blocks[-1]]
                self.cams[node_key] = GradCAM(model=model, target_layers=target_layer)
                inp_cpu = tensor.to("cpu")
                with torch.no_grad():
                    prob = float(torch.sigmoid(model(inp_cpu).float()).item())
                cam_map = self.cams[node_key](input_tensor=inp_cpu, targets=None)[0]
            finally:
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

            raw_scores[node_key] = prob
            cal_scores[node_key] = apply_calibrator(prob, node_key, self.config)
            heatmaps[node_key] = np.clip(cam_map, 0.0, 1.0)

        boxes = []
        bname = os.path.basename(norm_path(file_path))
        if self.yolo_model is not None:
            res = self.yolo_model.predict(file_path, imgsz=512, conf=0.001, verbose=False)[0]
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                boxes.append((x1, y1, x2, y2, float(b.conf[0].item())))
        elif bname in self.offline_boxes:
            boxes = self.offline_boxes[bname]

        if self.yolo_model is not None or bname in self.offline_boxes or bname in self.known_split_images:
            yolo_raw = max([b[4] for b in boxes], default=0.0)
            raw_scores["node3_yolo"] = yolo_raw
            cal_scores["node3_yolo"] = apply_calibrator(yolo_raw, "node3_yolo", self.config)
            heatmaps["node3_yolo"] = boxes_to_512_heatmap(boxes, orig_hw)

        w_cfg = self.config.get("weights", {})
        avail = list(cal_scores.keys())
        raw_w = np.array([w_cfg.get(k, 1.0) for k in avail], dtype=np.float64)
        norm_w = raw_w / np.sum(raw_w)

        ens_prob = float(sum(cal_scores[k] * w for k, w in zip(avail, norm_w)))
        threshold = float(self.config.get("threshold", 0.50))
        is_fracture = ens_prob >= threshold

        vals = np.array([cal_scores[k] for k in avail])
        spread = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
        std = float(np.std(vals)) if len(vals) > 1 else 0.0
        pos_votes = int(np.sum(vals >= threshold))
        n_nodes = len(avail)
        flagged = (spread >= 0.35) or (0 < pos_votes < n_nodes)

        fused_cam = np.zeros((512, 512), dtype=np.float32)
        for k, w in zip(avail, norm_w):
            if k in heatmaps:
                fused_cam += float(w) * heatmaps[k]
        if fused_cam.max() > 0:
            fused_cam = fused_cam / fused_cam.max()

        fused_overlay = show_cam_on_image(disp_float, fused_cam, use_rgb=True)
        node_overlays = {
            k: show_cam_on_image(disp_float, heatmaps[k], use_rgb=True)
            for k in avail if k in heatmaps
        }

        return {
            "file_name": os.path.basename(file_path),
            "disp_512": disp_512,
            "fused_overlay": fused_overlay,
            "node_overlays": node_overlays,
            "raw_scores": raw_scores,
            "cal_scores": cal_scores,
            "weights_used": {k: round(float(w), 4) for k, w in zip(avail, norm_w)},
            "ensemble_prob": ens_prob,
            "threshold": threshold,
            "diagnosis": "FRACTURE DETECTED" if is_fracture else "NO FRACTURE (NORMAL)",
            "disagreement_spread": spread,
            "disagreement_std": std,
            "vote_summary": f"{pos_votes}/{n_nodes} Nodes Positive",
            "flagged_review": flagged,
            "boxes_count": len([b for b in boxes if b[4] >= 0.10]),
        }


ENGINE = EnsembleDiagnosticEngine()
def generate_pdf_report(res: dict) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix="fracture_report_")
    pdf_path = tmp.name
    tmp.close()

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11.0))
        fig.patch.set_facecolor("white")

        fig.text(0.06, 0.94, "AUTOMATED X-RAY FRACTURE DIAGNOSTIC REPORT", fontsize=15, fontweight="bold", color="#0f172a")
        fig.text(0.06, 0.915, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Sample: {res['file_name']}", fontsize=9.5, color="#475569")

        verdict_color = "#b91c1c" if "DETECTED" in res["diagnosis"] else "#15803d"
        fig.text(0.06, 0.865, f"DIAGNOSIS: {res['diagnosis']}", fontsize=13, fontweight="bold", color=verdict_color)
        fig.text(
            0.06, 0.84,
            f"Calibrated Ensemble Fracture Probability: {res['ensemble_prob']*100:.2f}%   "
            f"(Decision Threshold: {res['threshold']*100:.1f}%)",
            fontsize=10.5, color="#1e293b",
        )

        ax1 = fig.add_axes([0.06, 0.46, 0.41, 0.34])
        ax1.imshow(res["disp_512"])
        ax1.set_title("Preprocessed X-Ray (512x512 CLAHE)", fontsize=10, fontweight="bold")
        ax1.axis("off")

        ax2 = fig.add_axes([0.53, 0.46, 0.41, 0.34])
        ax2.imshow(res["fused_overlay"])
        ax2.set_title("Fused Multi-Node Attention Heatmap", fontsize=10, fontweight="bold")
        ax2.axis("off")

        y_cursor = 0.40
        fig.text(0.06, y_cursor, "1. Calibrated Soft-Voting Breakdown", fontsize=11, fontweight="bold", color="#0f172a")
        y_cursor -= 0.028
        for node_k in res["cal_scores"]:
            raw_v = res["raw_scores"][node_k]
            cal_v = res["cal_scores"][node_k]
            w_v = res["weights_used"][node_k]
            fig.text(
                0.08, y_cursor,
                f"- {node_k:<18} | Raw Score: {raw_v:.4f} | Calibrated Prob: {cal_v*100:.2f}% | Weight: {w_v:.2f}",
                fontsize=9.5, family="monospace", color="#1e293b",
            )
            y_cursor -= 0.024

        y_cursor -= 0.02
        fig.text(0.06, y_cursor, "2. Model Disagreement & Uncertainty Audit", fontsize=11, fontweight="bold", color="#0f172a")
        y_cursor -= 0.028
        review_txt = "YES -- High inter-model variance; radiologist review recommended." if res["flagged_review"] else "NO -- Models in consensus."
        fig.text(0.08, y_cursor, f"- Vote Consensus      : {res['vote_summary']}", fontsize=9.5, color="#1e293b")
        y_cursor -= 0.023
        fig.text(0.08, y_cursor, f"- Probability Spread  : {res['disagreement_spread']:.4f} (Std Dev: {res['disagreement_std']:.4f})", fontsize=9.5, color="#1e293b")
        y_cursor -= 0.023
        fig.text(0.08, y_cursor, f"- Review Flag         : {review_txt}", fontsize=9.5, fontweight="bold", color="#b45309" if res["flagged_review"] else "#15803d")

        fig.text(
            0.06, 0.05,
            "Clinical Decision Support Notice: Research prototype output. Must be verified by a licensed radiologist.",
            fontsize=8.5, color="#64748b",
        )
        pdf.savefig(fig)
        plt.close(fig)

    return pdf_path


def run_single_diagnosis(image_path: str):
    if not image_path:
        raise gr.Error("Upload an X-ray image (.jpg, .png, or .dcm) first.")
    res = ENGINE.predict_single(image_path)

    verdict_md = (
        f"### {res['diagnosis']}\n"
        f"- **Final Calibrated Fracture Probability:** `{res['ensemble_prob']*100:.2f}%` "
        f"(Threshold: `{res['threshold']*100:.1f}%`)\n"
        f"- **Consensus:** `{res['vote_summary']}` | "
        f"**Disagreement Spread:** `{res['disagreement_spread']:.4f}` | "
        f"**Std Dev:** `{res['disagreement_std']:.4f}`\n"
        f"- **Radiologist Review Flag:** `{'FLAGGED (Disagreement / Split Vote)' if res['flagged_review'] else 'CLEAR (Consensus)'}`"
    )

    rows = []
    for k in res["cal_scores"]:
        rows.append([
            k,
            round(res["raw_scores"][k], 4),
            f"{res['cal_scores'][k]*100:.2f}%",
            res["weights_used"][k],
            "Positive" if res["cal_scores"][k] >= res["threshold"] else "Negative",
        ])
    breakdown_df = pd.DataFrame(rows, columns=["Node", "Raw Output", "Calibrated Prob", "Vote Weight", "Node Verdict"])

    n1_img = res["node_overlays"].get("node1_densenet", None)
    n2_img = res["node_overlays"].get("node2_convnext", None)
    n3_img = res["node_overlays"].get("node3_yolo", None)
    pdf_file = generate_pdf_report(res)

    return (
        verdict_md,
        breakdown_df,
        res["disp_512"],
        res["fused_overlay"],
        n1_img,
        n2_img,
        n3_img,
        pdf_file,
    )


def run_batch_triage(files, use_test_split: bool):
    paths = []
    if use_test_split and os.path.exists("splits/test.csv"):
        df_test = pd.read_csv("splits/test.csv")
        paths = df_test["image_path"].tolist()[:60]
    elif files:
        paths = [f.name if hasattr(f, "name") else str(f) for f in files]
    else:
        raise gr.Error("Upload X-ray files or check 'Audit First 60 Locked Test Images'.")

    records = []
    for p in paths:
        if not os.path.exists(p):
            continue
        r = ENGINE.predict_single(p)
        if r["flagged_review"]:
            tier = "1 - URGENT REVIEW (Disagreement)"
        elif r["ensemble_prob"] >= r["threshold"]:
            tier = "2 - HIGH RISK (Fracture)"
        else:
            tier = "3 - ROUTINE (Normal)"
        records.append({
            "Triage Priority": tier,
            "Image": r["file_name"],
            "Ensemble Prob": round(r["ensemble_prob"], 4),
            "Diagnosis": r["diagnosis"],
            "Vote Consensus": r["vote_summary"],
            "Spread": round(r["disagreement_spread"], 4),
        })

    out_df = pd.DataFrame(records).sort_values(by=["Triage Priority", "Ensemble Prob"], ascending=[True, False])
    tmp_csv = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="batch_triage_")
    out_df.to_csv(tmp_csv.name, index=False)
    tmp_csv.close()
    return out_df, tmp_csv.name


with gr.Blocks(title="Multi-Node X-Ray Fracture Diagnostic Suite") as demo:
    gr.Markdown(
        "# Multi-Node X-Ray Fracture Diagnostic & Triage Suite\n"
        f"**Loaded Live Models:** `{list(ENGINE.models.keys())}` | "
        f"**YOLO Live:** `{ENGINE.yolo_model is not None}` | "
        f"**Configured Ensemble Weights:** `{ENGINE.config.get('weights')}`"
    )

    with gr.Tabs():
        with gr.Tab("Single X-Ray Diagnosis & Heatmap"):
            with gr.Row():
                with gr.Column(scale=1):
                    sample_choices = []
                    if os.path.exists("splits/test.csv"):
                        sample_choices = pd.read_csv("splits/test.csv")["image_path"].head(15).tolist()
                    default_sample = sample_choices[0] if sample_choices and os.path.exists(sample_choices[0]) else None
                    img_input = gr.File(label="Upload X-Ray (.jpg, .png, .dcm)", file_types=[".jpg", ".jpeg", ".png", ".dcm"], value=default_sample)
                    sample_dd = gr.Dropdown(choices=sample_choices, label="Or Pick a Locked Test X-Ray", value=default_sample)
                    run_btn = gr.Button("Run Ensemble Diagnosis", variant="primary")
                    pdf_out = gr.File(label="Download Clinical PDF Report")

                with gr.Column(scale=2):
                    verdict_out = gr.Markdown("Upload or select an X-ray and click **Run Ensemble Diagnosis**.")
                    table_out = gr.Dataframe(label="Calibrated Soft-Voting & Node Breakdown")

            with gr.Row():
                orig_out = gr.Image(label="Preprocessed X-Ray (512x512 CLAHE)")
                fused_out = gr.Image(label="Fused Multi-Node Heatmap")

            with gr.Row():
                n1_out = gr.Image(label="Node 1: DenseNet121 Grad-CAM")
                n2_out = gr.Image(label="Node 2: ConvNeXt-Tiny Grad-CAM")
                n3_out = gr.Image(label="Node 3: YOLOv11s Spatial Map")

            sample_dd.change(fn=lambda p: p, inputs=sample_dd, outputs=img_input)
            run_btn.click(
                fn=run_single_diagnosis,
                inputs=[img_input],
                outputs=[verdict_out, table_out, orig_out, fused_out, n1_out, n2_out, n3_out, pdf_out],
            )

        with gr.Tab("Multi-View Patient Study"):
            gr.Markdown(
                "Upload multiple X-ray projections (**AP, Lateral, Oblique**) of the same patient limb. "
                "Uses **Peak-Anchored Damped Corroboration** and sensitivity-favored thresholds to catch occult single-view fractures."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    mv_patient_id = gr.Textbox(label="Patient / Study ID", value="Patient_001")
                    mv_files = gr.File(
                        label="Upload Limb Projections (2-8 X-Rays: .jpg, .png, .dcm)",
                        file_count="multiple",
                        file_types=[".jpg", ".jpeg", ".png", ".dcm"],
                    )
                    mv_run_btn = gr.Button("Compile Multi-View Patient Diagnosis", variant="primary")
                    mv_pdf_out = gr.File(label="Download Multi-View Study PDF Report")

                with gr.Column(scale=2):
                    mv_verdict_out = gr.Markdown("Upload 2 or more projections of the limb and click **Compile Multi-View Patient Diagnosis**.")
                    mv_table_out = gr.Dataframe(label="Per-Projection Breakdown (Ranked Highest to Lowest Suspicion)")

            mv_gallery_out = gr.Gallery(
                label="Fused Multi-Node Attention Heatmaps Across All Projections",
                columns=3,
                height="auto",
            )

            mv_run_btn.click(
                fn=lambda files, pid: run_multiview_ui(ENGINE, files, pid),
                inputs=[mv_files, mv_patient_id],
                outputs=[mv_verdict_out, mv_table_out, mv_gallery_out, mv_pdf_out],
            )

        with gr.Tab("Batch Triage Queue"):
            gr.Markdown("Prioritize multi-image studies by **Model Disagreement** and **Calibrated Fracture Probability**.")
            batch_files = gr.File(label="Upload Multiple X-Rays", file_count="multiple")
            use_test_chk = gr.Checkbox(label="Audit First 60 Locked Test Images (splits/test.csv)", value=True)
            triage_btn = gr.Button("Run Batch Triage", variant="primary")
            triage_table = gr.Dataframe(label="Prioritized Triage Worklist")
            triage_csv = gr.File(label="Download Triage CSV")

            triage_btn.click(
                fn=run_batch_triage,
                inputs=[batch_files, use_test_chk],
                outputs=[triage_table, triage_csv],
            )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)


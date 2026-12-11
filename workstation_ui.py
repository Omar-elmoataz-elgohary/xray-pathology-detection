import os
import json
import time
import inspect
import tempfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import timm
import pydicom
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO
import gradio as gr
from PIL import Image, ImageDraw, ImageFont

import multiview_study

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
CONFIG_PATH = os.path.join(WEIGHTS_DIR, "ensemble_config.json")

CUSTOM_CSS = """
body, .gradio-container { background-color: #0B1117 !important; color: #E6EDF3 !important; font-family: 'Inter', -apple-system, sans-serif; }
.workstation-header { background: linear-gradient(90deg, #0F292E 0%, #131C26 100%); border: 1px solid #1F3A44; border-radius: 10px; padding: 12px 18px; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }
.panel-card { background-color: #131C26 !important; border: 1px solid #22303F !important; border-radius: 10px !important; padding: 12px !important; }
.dicom-strip { background: #0F172A; border: 1px solid #1E293B; border-radius: 8px; padding: 7px 12px; margin-bottom: 8px; font-size: 12px; color: #CBD5E1; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
.triage-banner-high { background: rgba(220,38,38,0.16); border: 1px solid #EF4444; border-left: 6px solid #EF4444; border-radius: 8px; padding: 12px; color: #FCA5A5; }
.triage-banner-low { background: rgba(16,185,129,0.14); border: 1px solid #10B981; border-left: 6px solid #10B981; border-radius: 8px; padding: 12px; color: #6EE7B7; }
.disagreement-pill { display: inline-block; margin-top: 6px; padding: 3px 9px; border-radius: 999px; background: rgba(245,158,11,0.18); border: 1px solid #F59E0B; color: #FCD34D; font-size: 11px; font-weight: 600; }
.telemetry-pill { display: inline-block; margin-top: 6px; padding: 2px 8px; border-radius: 6px; background: rgba(15,23,42,0.85); border: 1px solid #334155; color: #94A3B8; font-size: 11px; }
.node-bar-wrap { margin-top: 8px; font-size: 12px; }
.node-bar-bg { background: #1E293B; border-radius: 6px; height: 7px; overflow: hidden; margin: 3px 0 8px 0; }
.primary-run-btn { background: #0D9488 !important; border: none !important; color: #FFFFFF !important; font-weight: 600 !important; }
"""


def get_torch_device() -> tuple[torch.device, str]:
    if torch.cuda.is_available():
        return torch.device("cuda"), f"{torch.cuda.get_device_name(0)} (CUDA)"
    return torch.device("cpu"), "Local Workstation CPU"


TORCH_DEVICE, DEVICE_LABEL = get_torch_device()

def read_raw_rgb_and_meta(filepath: str) -> tuple[np.ndarray, dict]:
    ext = os.path.splitext(filepath)[1].lower()
    fname = os.path.basename(filepath)
    if ext in (".dcm", ".dicom"):
        ds = pydicom.dcmread(filepath)
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255.0
        rgb = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        raw_date = str(getattr(ds, "StudyDate", "")).strip()
        fmt_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}" if len(raw_date) == 8 and raw_date.isdigit() else (raw_date or "N/A")
        meta = {
            "is_dicom": True,
            "patient_id": str(getattr(ds, "PatientID", "")).strip() or "N/A",
            "body_part": str(getattr(ds, "BodyPartExamined", "")).strip() or "N/A",
            "view_pos": str(getattr(ds, "ViewPosition", "")).strip() or "N/A",
            "study_date": fmt_date,
            "modality": str(getattr(ds, "Modality", "DX")).strip() or "DX",
            "shape": f"{rgb.shape[1]}x{rgb.shape[0]}",
        }
        return rgb, meta

    bgr = cv2.imread(filepath, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.array(Image.open(filepath).convert("RGB"), dtype=np.uint8)
    meta = {
        "is_dicom": False,
        "patient_id": os.path.splitext(fname)[0],
        "body_part": "N/A",
        "view_pos": "N/A",
        "study_date": "N/A",
        "modality": ext.lstrip(".").upper() or "IMG",
        "shape": f"{rgb.shape[1]}x{rgb.shape[0]}",
    }
    return rgb, meta


def format_dicom_strip_html(meta: dict | None) -> str:
    if not meta:
        return '<div class="dicom-strip"><span style="color:#64748B;">No radiograph loaded &bull; Supports PNG, JPG, Clipboard Paste, and DICOM (.dcm)</span></div>'
    if meta.get("is_dicom"):
        return (
            f'<div class="dicom-strip">'
            f'<span style="color:#2DD4BF;font-weight:700;">DICOM HEADER</span>'
            f'<span>Patient ID: <b>{meta["patient_id"]}</b></span>'
            f'<span>Body Part: <b>{meta["body_part"]}</b></span>'
            f'<span>View: <b>{meta["view_pos"]}</b></span>'
            f'<span>Study Date: <b>{meta["study_date"]}</b></span>'
            f'<span>Matrix: <b>{meta["shape"]} ({meta["modality"]})</b></span></div>'
        )
    return (
        f'<div class="dicom-strip">'
        f'<span style="color:#38BDF8;font-weight:700;">STANDARD RADIOGRAPH</span>'
        f'<span>File ID: <b>{meta["patient_id"]}</b></span>'
        f'<span>Format: <b>{meta["modality"]}</b></span>'
        f'<span>Native Matrix: <b>{meta["shape"]}</b> &rarr; Conditioned <b>512x512</b></span></div>'
    )


def apply_platt_calibration(raw_score: float, cal_params: dict) -> float:
    eps = 1e-6
    clipped = float(np.clip(raw_score, eps, 1.0 - eps))
    x = np.log(np.sqrt(clipped) / (1.0 - np.sqrt(clipped))) if cal_params.get("is_detector", False) else np.log(clipped / (1.0 - clipped))
    z = float(cal_params["coef"]) * x + float(cal_params["intercept"])
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))

def filter_yolo_boxes(state: dict, box_conf: float, cutoff: float) -> list[list]:
    all_boxes = state.get("all_boxes", [])
    shown = [b for b in all_boxes if b[4] >= float(box_conf)]
    if not shown and all_boxes and float(box_conf) <= 0.15 and all_boxes[0][4] >= 0.05:
        if state["cal_scores"]["node3_yolo"] >= float(cutoff):
            shown = [all_boxes[0]]
    return shown


def render_overlays(state: dict | None, layers: list[str], cam_source: str, alpha: float, cond_mode: str, contrast: float, brightness: float, invert_bone: bool, box_conf: float = 0.15, cutoff: float = 0.215):
    if state is None:
        return None, None
    src_key = "raw_gray" if cond_mode == "Raw Unprocessed" else "clahe_gray"
    gray = state[src_key].astype(np.float32)
    gray = np.clip(128.0 + float(contrast) * (gray - 128.0) + float(brightness), 0, 255)
    if invert_bone:
        gray = 255.0 - gray

    cond_rgb = np.stack([gray.astype(np.uint8)] * 3, axis=-1)
    overlay_rgb = cond_rgb.astype(np.float32)
    cam = state["cams"].get(cam_source, state["cams"]["Fused CAM"])

    if "Grad-CAM Heatmap" in layers and alpha > 0:
        heat = np.zeros_like(overlay_rgb)
        heat[..., 0] = np.clip(cam * 255.0 * 1.45, 0, 255)
        heat[..., 1] = np.clip((1.0 - np.abs(cam - 0.5) * 2.0) * 220.0, 0, 255)
        heat[..., 2] = np.clip((1.0 - cam) * 180.0, 0, 255)
        mask = (cam > 0.22)[..., None] * float(alpha)
        overlay_rgb = overlay_rgb * (1.0 - mask) + heat * mask

    img = Image.fromarray(np.clip(overlay_rgb, 0, 255).astype(np.uint8))
    boxes = filter_yolo_boxes(state, box_conf, cutoff)
    if "YOLOv11s Bounding Boxes" in layers and boxes:
        draw = ImageDraw.Draw(img)
        for idx, (x, y, w, h, conf) in enumerate(boxes, start=1):
            draw.rectangle([x, y, x + w, y + h], outline="#F59E0B", width=3)
            label_y = max(0, y - 18)
            draw.rectangle([x, label_y, min(511, x + 115), label_y + 18], fill="#F59E0B")
            draw.text((x + 4, label_y + 3), f"FX #{idx} {conf:.2f}", fill="#0B1117")
    return cond_rgb, np.array(img)

class FractureEnsembleEngine:
    def __init__(self, config_path: str, weights_dir: str, device: torch.device):
        self.device = device
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.weights = self.config["weights"]
        self.threshold = float(self.config["threshold"])
        self.calibrators = self.config["calibrators"]

        self.spatial_pad = A.Compose([
            A.LongestMaxSize(max_size=512),
            A.PadIfNeeded(min_height=512, min_width=512, border_mode=cv2.BORDER_CONSTANT),
        ])
        self.clahe_only = A.Compose([A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)])
        self.tensor_norm = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        self.node1 = timm.create_model("densenet121", pretrained=False, num_classes=1)
        self.node1.load_state_dict(torch.load(os.path.join(weights_dir, "densenet121_best.pth"), map_location="cpu", weights_only=True))
        self.node1.to(self.device).eval()

        self.node2 = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
        self.node2.load_state_dict(torch.load(os.path.join(weights_dir, "convnext_tiny_best.pth"), map_location="cpu", weights_only=True))
        self.node2.to(self.device).eval()

        self.node3 = YOLO(os.path.join(weights_dir, "yolo11s_best.pt"))

    def _forward_with_gradcam(self, model: torch.nn.Module, target_layer: torch.nn.Module, tensor_in: torch.Tensor) -> tuple[float, np.ndarray]:
        activations, gradients = {}, {}

        def fwd_hook(_m, _i, out):
            activations["val"] = out

        def bwd_hook(_m, _gi, grad_out):
            gradients["val"] = grad_out[0]

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(bwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            x = tensor_in.detach().clone().requires_grad_(True)
            logit = model(x)
            raw_prob = float(torch.sigmoid(logit.detach().float()).item())
            logit.sum().backward()

            act = activations["val"].detach().float()
            grad = gradients["val"].detach().float()
            if act.ndim == 4 and act.shape[1] not in (768, 1024) and act.shape[-1] in (768, 1024):
                act = act.permute(0, 3, 1, 2)
                grad = grad.permute(0, 3, 1, 2)

            alpha_w = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((alpha_w * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(512, 512), mode="bilinear", align_corners=False)
            cam_np = cam.squeeze().cpu().numpy()
            c_min, c_max = float(cam_np.min()), float(cam_np.max())
            cam_np = (cam_np - c_min) / (c_max - c_min) if (c_max - c_min) > 1e-6 else np.zeros((512, 512), dtype=np.float32)
            return raw_prob, cam_np.astype(np.float32)
        finally:
            h_fwd.remove()
            h_bwd.remove()
            model.zero_grad(set_to_none=True)

    def _run_yolo(self, orig_rgb: np.ndarray) -> tuple[float, list[list]]:
        orig_h, orig_w = orig_rgb.shape[:2]
        scale = 512.0 / max(orig_w, orig_h)
        pad_x = (512 - int(round(orig_w * scale))) // 2
        pad_y = (512 - int(round(orig_h * scale))) // 2

        yolo_dev = 0 if self.device.type == "cuda" else "cpu"
        orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
        results = self.node3.predict(orig_bgr, imgsz=512, conf=0.001, device=yolo_dev, verbose=False)

        all_boxes, max_conf = [], 0.0
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                conf = float(box.conf[0].item())
                if conf > max_conf:
                    max_conf = conf
                if conf < 0.01:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bx1 = int(np.clip(round(x1 * scale + pad_x), 0, 511))
                by1 = int(np.clip(round(y1 * scale + pad_y), 0, 511))
                bx2 = int(np.clip(round(x2 * scale + pad_x), 0, 511))
                by2 = int(np.clip(round(y2 * scale + pad_y), 0, 511))
                all_boxes.append([bx1, by1, max(4, bx2 - bx1), max(4, by2 - by1), round(conf, 4)])

        all_boxes.sort(key=lambda b: b[4], reverse=True)
        return max_conf, all_boxes[:25]

    def predict_single(self, img_path: str) -> dict:
        t0 = time.perf_counter()
        orig_rgb, meta = read_raw_rgb_and_meta(img_path)

        padded_rgb = self.spatial_pad(image=orig_rgb)["image"]
        raw_gray = cv2.cvtColor(padded_rgb, cv2.COLOR_RGB2GRAY)
        cond_rgb = self.clahe_only(image=padded_rgb)["image"]
        clahe_gray = cv2.cvtColor(cond_rgb, cv2.COLOR_RGB2GRAY)
        tensor_in = self.tensor_norm(image=cond_rgb)["image"].unsqueeze(0).to(self.device)

        raw_n1, cam_n1_spatial = self._forward_with_gradcam(self.node1, self.node1.features.norm5, tensor_in)
        raw_n2, cam_n2_spatial = self._forward_with_gradcam(self.node2, self.node2.stages[-1].blocks[-1], tensor_in)
        raw_n3, all_boxes = self._run_yolo(orig_rgb)

        cal_n1 = apply_platt_calibration(raw_n1, self.calibrators["node1_densenet"])
        cal_n2 = apply_platt_calibration(raw_n2, self.calibrators["node2_convnext"])
        cal_n3 = apply_platt_calibration(raw_n3, self.calibrators["node3_yolo"])

        w1, w2, w3 = float(self.weights["node1_densenet"]), float(self.weights["node2_convnext"]), float(self.weights["node3_yolo"])
        ensemble_prob = float(w1 * cal_n1 + w2 * cal_n2 + w3 * cal_n3)

        cal_vals = [cal_n1, cal_n2, cal_n3]
        spread = max(cal_vals) - min(cal_vals)
        pos_votes = sum(1 for v in cal_vals if v >= self.threshold)
        flagged_review = bool((spread >= 0.35) or (0 < pos_votes < len(cal_vals)))

        cam_n1 = cam_n1_spatial * float(np.clip(cal_n1 * 2.2, 0.20, 1.0))
        cam_n2 = cam_n2_spatial * float(np.clip(cal_n2 * 2.2, 0.20, 1.0))
        w_cam_sum = max(w1 + w2, 1e-6)
        cam_fused = np.clip((w1 / w_cam_sum) * cam_n1 + (w2 / w_cam_sum) * cam_n2, 0.0, 1.0)

        cams = {"Fused CAM": cam_fused, "Node 1: DenseNet-121": cam_n1, "Node 2: ConvNeXt-Tiny": cam_n2}
        cal_scores = {"node1_densenet": cal_n1, "node2_convnext": cal_n2, "node3_yolo": cal_n3}
        state_stub = {"clahe_gray": clahe_gray, "raw_gray": raw_gray, "cams": cams, "all_boxes": all_boxes, "cal_scores": cal_scores}
        default_boxes = filter_yolo_boxes(state_stub, 0.15, self.threshold)
        _, default_overlay = render_overlays(state_stub, ["Grad-CAM Heatmap", "YOLOv11s Bounding Boxes"], "Fused CAM", 0.40, "CLAHE Enhanced", 1.0, 0.0, False, 0.15, self.threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "img_path": img_path, "file_name": os.path.basename(img_path), "dicom_meta": meta,
            "clahe_gray": clahe_gray, "raw_gray": raw_gray, "cams": cams,
            "all_boxes": all_boxes, "boxes": default_boxes, "boxes_count": len(default_boxes),
            "fused_overlay": default_overlay,
            "raw_scores": {"node1_densenet": raw_n1, "node2_convnext": raw_n2, "node3_yolo": raw_n3},
            "cal_scores": cal_scores, "ensemble_prob": ensemble_prob,
            "flagged_review": flagged_review, "latency_ms": latency_ms,
        }


ENGINE = FractureEnsembleEngine(CONFIG_PATH, WEIGHTS_DIR, TORCH_DEVICE)

def format_triage_html(prob: float, cutoff: float, disagreed: bool, p1: float, p2: float, p3: float, latency_ms: float | None = None) -> str:
    is_high = prob >= cutoff
    banner_cls = "triage-banner-high" if is_high else "triage-banner-low"
    status_label = "PRIORITY ESCALATION &mdash; FRACTURE SUSPECTED" if is_high else "ROUTINE QUEUE &mdash; NO FRACTURE DETECTED"
    flag_html = (
        '<div class="disagreement-pill">&#9888; DISAGREEMENT AUDIT &mdash; RADIOLOGIST REVIEW</div>'
        if disagreed else
        '<div style="margin-top:6px;font-size:11px;color:#94A3B8;">&#10003; Inter-Node Consensus Reached</div>'
    )
    lat_html = f'<div class="telemetry-pill">&#9889; {latency_ms:.1f} ms &bull; {DEVICE_LABEL}</div>' if latency_ms is not None else ""
    w1, w2, w3 = ENGINE.weights["node1_densenet"], ENGINE.weights["node2_convnext"], ENGINE.weights["node3_yolo"]

    def bar(name, weight, val, color):
        pct = max(0.0, min(100.0, val * 100))
        return (
            f'<div style="display:flex;justify-content:space-between;">'
            f'<span><b>{name}</b> <span style="color:#64748B;">({weight})</span></span>'
            f'<span><b>{pct:.1f}%</b></span></div>'
            f'<div class="node-bar-bg"><div style="width:{pct:.1f}%;height:100%;background:{color};"></div></div>'
        )

    return (
        f'<div class="{banner_cls}">'
        f'<div style="font-size:10px;letter-spacing:0.08em;opacity:0.85;">CALIBRATED ENSEMBLE TRIAGE (CUTOFF {cutoff:.3f})</div>'
        f'<div style="font-size:26px;font-weight:700;margin:2px 0;">{prob * 100:.1f}% Risk</div>'
        f'<div style="font-size:12px;font-weight:600;">{status_label}</div>'
        f'{flag_html} {lat_html}</div>'
        f'<div class="node-bar-wrap">'
        f'<div style="font-size:10px;letter-spacing:0.06em;color:#94A3B8;margin:8px 0 4px 0;">CALIBRATED NODE CONTRIBUTIONS</div>'
        f'{bar("Node 1 &bull; DenseNet-121", f"w={w1:.3f}", p1, "#14B8A6")}'
        f'{bar("Node 2 &bull; ConvNeXt-Tiny", f"w={w2:.3f}", p2, "#38BDF8")}'
        f'{bar("Node 3 &bull; YOLOv11s", f"w={w3:.3f}", p3, "#F59E0B")}</div>'
    )


def _load_pdf_font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        candidates = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
    elif bold:
        candidates = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    else:
        candidates = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _box_region_hint(bx: int, by: int, bw: int, bh: int) -> str:
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    v = "Upper" if cy < 170 else ("Lower" if cy > 341 else "Mid")
    h = "Left" if cx < 170 else ("Right" if cx > 341 else "Central")
    return f"{v}-{h} Zone"

def generate_audit_pdf(scan_name, cond_rgb, overlay_rgb, prob, cutoff, disagreed, cal_probs, raw_probs, boxes, latency_ms, meta=None) -> str:
    W, H = 1654, 2339
    page = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(page)
    f_title, f_sub, f_h2 = _load_pdf_font(32, True), _load_pdf_font(19), _load_pdf_font(22, True)
    f_card_lbl, f_verdict, f_big_pct = _load_pdf_font(18, True), _load_pdf_font(28, True), _load_pdf_font(44, True)
    f_body, f_body_b, f_small, f_mono = _load_pdf_font(19), _load_pdf_font(19, True), _load_pdf_font(16), _load_pdf_font(18, mono=True)

    draw.rectangle([0, 0, W, 148], fill="#0F172A")
    draw.rectangle([0, 140, W, 148], fill="#0D9488")
    draw.text((70, 32), "RADIOLOGY AI TRIAGE — DIAGNOSTIC AUDIT REPORT", fill="#F8FAFC", font=f_title)
    sub_hdr = f"Study File: {scan_name}   |   Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}   |   Inference: {latency_ms:.1f} ms"
    if meta and meta.get("is_dicom"):
        sub_hdr = f"Patient: {meta['patient_id']}  |  Part/View: {meta['body_part']} ({meta['view_pos']})  |  Date: {meta['study_date']}  |  File: {scan_name}"
    draw.text((70, 86), sub_hdr, fill="#94A3B8", font=f_sub)

    is_high = prob >= cutoff
    card_bg, card_border, accent = ("#FEF2F2", "#FCA5A5", "#DC2626") if is_high else ("#ECFDF5", "#6EE7B7", "#059669")
    verdict_txt = "PRIORITY ESCALATION — FRACTURE SUSPECTED" if is_high else "ROUTINE QUEUE — NO FRACTURE DETECTED"
    draw.rounded_rectangle([70, 178, W - 70, 362], radius=12, fill=card_bg, outline=card_border, width=2)
    draw.rectangle([70, 178, 86, 362], fill=accent)
    draw.text((112, 196), "CALIBRATED ENSEMBLE TRIAGE ASSESSMENT", fill=accent, font=f_card_lbl)
    draw.text((112, 232), verdict_txt, fill="#0F172A", font=f_verdict)
    draw.text((112, 294), "AUDIT FLAG: INTER-NODE DISAGREEMENT — RADIOLOGIST REVIEW REQUIRED" if disagreed else "AUDIT STATUS: INTER-NODE CONSENSUS REACHED", fill="#B45309" if disagreed else "#047857", font=f_body_b)

    draw.rounded_rectangle([W - 410, 198, W - 96, 342], radius=10, fill="#FFFFFF", outline=card_border, width=2)
    draw.text((W - 386, 208), "ENSEMBLE RISK", fill="#64748B", font=f_small)
    draw.text((W - 386, 234), f"{prob * 100:.1f}%", fill=accent, font=f_big_pct)
    draw.text((W - 386, 298), f"Triage Cutoff: {cutoff * 100:.1f}% ({cutoff:.3f})", fill="#334155", font=f_small)

    for x0, x1, title_txt, sub_txt in [
        (70, 807, "1. CONDITIONED RADIOGRAPH (512x512)", "Active window/level & conditioning view"),
        (847, W - 70, "2. EXPLAINABILITY OVERLAY (GRAD-CAM + YOLO)", "Heatmap: Attention intensity  |  Amber Box: YOLOv11s ROI"),
    ]:
        draw.rounded_rectangle([x0, 392, x1, 1182], radius=10, fill="#F8FAFC", outline="#CBD5E1", width=2)
        draw.rectangle([x0 + 2, 394, x1 - 2, 442], fill="#E2E8F0")
        draw.text((x0 + 18, 406), title_txt, fill="#0F172A", font=f_card_lbl)
        draw.text((x0 + 18, 1148), sub_txt, fill="#475569", font=f_small)

    page.paste(Image.fromarray(cond_rgb).resize((676, 676)), (100, 454))
    draw.rectangle([99, 453, 776, 1130], outline="#94A3B8", width=2)
    page.paste(Image.fromarray(overlay_rgb).resize((676, 676)), (877, 454))
    draw.rectangle([876, 453, 1553, 1130], outline="#94A3B8", width=2)

    y, tbl_x0, tbl_x1 = 1212, 70, W - 70
    draw.text((70, y), "3. CALIBRATED ENSEMBLE & NODE TELEMETRY", fill="#0F172A", font=f_h2)
    y += 40
    draw.rectangle([tbl_x0, y, tbl_x1, y + 48], fill="#1E293B")
    for cx, label in [(90, "Model Backbone"), (510, "Vote Weight"), (710, "Raw Output"), (900, "Platt Calibrated"), (1110, "Probability vs. Cutoff"), (1435, "Node Vote")]:
        draw.text((cx, y + 13), label, fill="#F8FAFC", font=f_card_lbl)
    y += 48

    w1, w2, w3 = ENGINE.weights["node1_densenet"], ENGINE.weights["node2_convnext"], ENGINE.weights["node3_yolo"]
    for idx, (n_name, w_str, r_val, c_val, bar_col) in enumerate([
        ("Node 1: DenseNet-121", f"{w1:.3f}", raw_probs[0], cal_probs[0], "#0D9488"),
        ("Node 2: ConvNeXt-Tiny", f"{w2:.3f}", raw_probs[1], cal_probs[1], "#0284C7"),
        ("Node 3: YOLOv11s Max-Box", f"{w3:.3f}", raw_probs[2], cal_probs[2], "#D97706"),
    ]):
        draw.rectangle([tbl_x0, y, tbl_x1, y + 66], fill="#FFFFFF" if idx % 2 == 0 else "#F8FAFC", outline="#E2E8F0", width=1)
        draw.text((90, y + 21), n_name, fill="#0F172A", font=f_body_b)
        draw.text((510, y + 21), w_str, fill="#475569", font=f_mono)
        draw.text((710, y + 21), f"{r_val * 100:5.1f}%", fill="#475569", font=f_mono)
        draw.text((900, y + 21), f"{c_val * 100:5.1f}%", fill="#0F172A", font=f_body_b)
        draw.rounded_rectangle([1110, y + 23, 1380, y + 43], radius=5, fill="#E2E8F0")
        fill_w = int(round(max(0.0, min(1.0, c_val)) * 270))
        if fill_w > 0:
            draw.rounded_rectangle([1110, y + 23, 1110 + max(8, fill_w), y + 43], radius=5, fill=bar_col)
        cut_x = 1110 + int(round(max(0.0, min(1.0, cutoff)) * 270))
        draw.line([(cut_x, y + 18), (cut_x, y + 48)], fill="#0F172A", width=3)
        v_pos = c_val >= cutoff
        draw.text((1435, y + 21), "POSITIVE" if v_pos else "NEGATIVE", fill="#DC2626" if v_pos else "#059669", font=f_card_lbl)
        y += 66

    y += 52
    draw.text((70, y), f"4. YOLOv11s LOCALIZED FRACTURE REGIONS ({len(boxes)} DETECTED)", fill="#0F172A", font=f_h2)
    y += 40
    draw.rectangle([tbl_x0, y, tbl_x1, y + 48], fill="#1E293B")
    for cx, label in [(90, "Region ID"), (330, "Detector Confidence"), (630, "512x512 ROI [x, y, w, h]"), (1050, "Frame Orientation Hint")]:
        draw.text((cx, y + 13), label, fill="#F8FAFC", font=f_card_lbl)
    y += 48
    if boxes:
        for idx, (bx, by, bw, bh, bconf) in enumerate(boxes[:5], start=1):
            draw.rectangle([tbl_x0, y, tbl_x1, y + 54], fill="#FFFFFF" if idx % 2 == 1 else "#F8FAFC", outline="#E2E8F0", width=1)
            draw.text((90, y + 16), f"FX #{idx}", fill="#B45309", font=f_body_b)
            draw.text((330, y + 16), f"{bconf * 100:.1f}%  ({bconf:.3f})", fill="#0F172A", font=f_mono)
            draw.text((630, y + 16), f"[{bx}, {by}, {bw}, {bh}] px", fill="#334155", font=f_mono)
            draw.text((1050, y + 16), _box_region_hint(bx, by, bw, bh), fill="#334155", font=f_body)
            y += 54
    else:
        draw.rectangle([tbl_x0, y, tbl_x1, y + 58], fill="#F8FAFC", outline="#E2E8F0", width=1)
        draw.text((90, y + 18), "No localized fracture bounding boxes exceeded the active confidence threshold.", fill="#64748B", font=f_body)

    draw.rounded_rectangle([70, 2030, W - 70, 2215], radius=10, fill="#F8FAFC", outline="#CBD5E1", width=2)
    draw.text((94, 2048), "5. RADIOLOGIST CLINICAL REVIEW & SIGN-OFF", fill="#0F172A", font=f_card_lbl)
    draw.text((94, 2096), "Clinical Impression: ___________________________________________________________________________________________", fill="#334155", font=f_body)
    draw.text((94, 2154), "Radiologist Signature: _______________________________     License / ID: ___________________     Date: ______________", fill="#334155", font=f_body)
    draw.text((70, 2242), "CLINICAL DECISION SUPPORT ONLY — Calibrated via Platt Scaling. Requires formal interpretation and sign-off by a licensed radiologist.", fill="#64748B", font=f_small)

    pdf_path = os.path.join(tempfile.gettempdir(), f"fracture_audit_{int(time.time())}.pdf")
    page.save(pdf_path, "PDF", resolution=200.0)
    return pdf_path

def build_single_outputs(res: dict, layers: list[str], cam_source: str, alpha: float, cond_mode: str, contrast: float, brightness: float, invert_bone: bool, box_conf: float, cutoff: float):
    cutoff = float(cutoff)
    raw_p = (res["raw_scores"]["node1_densenet"], res["raw_scores"]["node2_convnext"], res["raw_scores"]["node3_yolo"])
    cal_p = (res["cal_scores"]["node1_densenet"], res["cal_scores"]["node2_convnext"], res["cal_scores"]["node3_yolo"])
    p1, p2, p3 = cal_p
    prob = res["ensemble_prob"]
    disagreed = bool(((max(cal_p) - min(cal_p)) >= 0.35) or (0 < sum(1 for v in cal_p if v >= cutoff) < len(cal_p)))
    boxes = filter_yolo_boxes(res, box_conf, cutoff)
    cond_rgb, overlay_rgb = render_overlays(res, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff)
    rows = [[f"Box #{i+1}", f"{b[4]:.3f}", f"[{b[0]}, {b[1]}, {b[2]}, {b[3]}]"] for i, b in enumerate(boxes)]
    w1, w2, w3 = ENGINE.weights["node1_densenet"], ENGINE.weights["node2_convnext"], ENGINE.weights["node3_yolo"]
    telemetry_html = (
        f'<table style="width:100%;font-size:12px;border-collapse:collapse;color:#CBD5E1;">'
        f'<tr style="border-bottom:1px solid #22303F;color:#94A3B8;"><th align="left">Node</th><th align="right">Raw</th><th align="right">Calibrated</th><th align="right">Weight</th></tr>'
        f'<tr><td>DenseNet-121</td><td align="right">{raw_p[0]*100:.1f}%</td><td align="right"><b>{p1*100:.1f}%</b></td><td align="right">{w1:.3f}</td></tr>'
        f'<tr><td>ConvNeXt-Tiny</td><td align="right">{raw_p[1]*100:.1f}%</td><td align="right"><b>{p2*100:.1f}%</b></td><td align="right">{w2:.3f}</td></tr>'
        f'<tr><td>YOLOv11s</td><td align="right">{raw_p[2]*100:.1f}%</td><td align="right"><b>{p3*100:.1f}%</b></td><td align="right">{w3:.3f}</td></tr></table>'
        f'<div style="margin-top:6px;font-size:11px;color:#64748B;">Platt Scaling removes pos_weight inflation (Active Cutoff {cutoff:.3f}).</div>'
    )
    pdf_path = generate_audit_pdf(res["file_name"], cond_rgb, overlay_rgb, prob, cutoff, disagreed, cal_p, raw_p, boxes, res["latency_ms"], res.get("dicom_meta"))
    return format_dicom_strip_html(res.get("dicom_meta")), cond_rgb, overlay_rgb, format_triage_html(prob, cutoff, disagreed, p1, p2, p3, res["latency_ms"]), telemetry_html, rows, pdf_path, res


def run_single(img_path, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff, cached_state=None, force_rerun=False):
    cutoff = float(cutoff)
    if not img_path or not os.path.exists(img_path):
        return format_dicom_strip_html(None), None, None, format_triage_html(0.0, cutoff, False, 0.0, 0.0, 0.0), "<div style='color:#94A3B8;font-size:12px;'>Upload or paste an X-ray to inspect telemetry.</div>", [], None, None
    res = cached_state if (not force_rerun and cached_state is not None and cached_state.get("img_path") == img_path) else ENGINE.predict_single(img_path)
    return build_single_outputs(res, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff)


def refresh_single_controls(state, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff):
    return run_single(state["img_path"] if state else None, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff, cached_state=state, force_rerun=False)


def autofill_mv_patient_id(files, current_id):
    if files:
        fp = files[0].name if hasattr(files[0], "name") else str(files[0])
        if fp and os.path.exists(fp):
            _, meta = read_raw_rgb_and_meta(fp)
            if meta.get("is_dicom") and meta["patient_id"] not in ("", "N/A"):
                return meta["patient_id"]
    return current_id


def _format_batch_rows(results_list: list[dict], cutoff: float):
    cutoff = float(cutoff)
    sorted_res = sorted(results_list, key=lambda r: r["ensemble_prob"], reverse=True)
    rows = []
    for r in sorted_res:
        cal_vals = list(r["cal_scores"].values())
        disagreed = ((max(cal_vals) - min(cal_vals)) >= 0.35) or (0 < sum(1 for v in cal_vals if v >= cutoff) < len(cal_vals))
        meta = r.get("dicom_meta", {})
        view_tag = f"{meta.get('body_part', 'N/A')} / {meta.get('view_pos', 'N/A')}" if meta.get("is_dicom") else meta.get("modality", "IMG")
        rows.append([r["file_name"], view_tag, f"{r['ensemble_prob']*100:.1f}%", f"PRIORITY (>={cutoff:.3f})" if r["ensemble_prob"] >= cutoff else "ROUTINE", "REVIEW" if disagreed else "CONSENSUS"])
    csv_path = os.path.join(tempfile.gettempdir(), "triage_worklist.csv")
    with open(csv_path, "w", encoding="utf-8") as out:
        out.write("Scan ID,Study Info,Ensemble Risk,Triage Status,Disagreement Flag\n")
        for row in rows:
            out.write(",".join(row) + "\n")
    return rows, csv_path, sorted_res


def run_batch(files, cutoff):
    if not files:
        return [], None, []
    return _format_batch_rows([ENGINE.predict_single(f.name if hasattr(f, "name") else str(f)) for f in files if os.path.exists(f.name if hasattr(f, "name") else str(f))], cutoff)


def inspect_batch_row(evt: gr.SelectData, batch_results, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff):
    row_idx = evt.index[0] if (evt and isinstance(evt.index, (list, tuple))) else (int(evt.index) if evt else -1)
    if not batch_results or row_idx < 0 or row_idx >= len(batch_results):
        return (gr.update(), gr.update(), *refresh_single_controls(None, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff))
    res = batch_results[row_idx]
    return (gr.Tabs(selected=0), res["img_path"], *build_single_outputs(res, layers, cam_source, alpha, cond_mode, contrast, brightness, invert_bone, box_conf, cutoff))

theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate").set(body_background_fill="#0B1117", block_background_fill="#131C26", block_border_color="#22303F", input_background_fill="#0F172A")
blocks_kwargs = {"title": "Calibrated 3-Node Fracture Triage"}
launch_kwargs = {"server_name": "127.0.0.1", "server_port": 7860}
if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs.update({"theme": theme, "css": CUSTOM_CSS})
else:
    launch_kwargs.update({"theme": theme, "css": CUSTOM_CSS})

single_cutoff, mv_suspect_cutoff = ENGINE.threshold, round(ENGINE.threshold * 0.85, 3)
img_kw = {"value": None, "label": "Upload or Paste Radiograph (PNG / JPG / DICOM)", "type": "filepath", "height": 220}
if "sources" in inspect.signature(gr.Image.__init__).parameters:
    img_kw["sources"] = ["upload", "clipboard"]
tab_supports_id = "id" in inspect.signature(gr.Tab.__init__).parameters

with gr.Blocks(**blocks_kwargs) as demo:
    cached_state, batch_state = gr.State(None), gr.State([])
    gr.HTML(f'<div class="workstation-header"><div><div style="font-size:11px;letter-spacing:0.1em;color:#2DD4BF;font-weight:600;">ZERO-CLOUD CLINICAL WORKSTATION &bull; {DEVICE_LABEL}</div><div style="font-size:19px;font-weight:700;color:#F8FAFC;">Calibrated 3-Node X-Ray Fracture Triage Suite</div></div><div style="text-align:right;font-size:12px;color:#94A3B8;"><div>Backbones: <b style="color:#E2E8F0;">DenseNet-121 &bull; ConvNeXt-Tiny &bull; YOLOv11s</b></div><div>Calibration: <b style="color:#2DD4BF;">Platt Scaling</b> | Default Single: <b>{single_cutoff:.3f}</b> | Multi-View: <b>{mv_suspect_cutoff:.3f}</b></div></div></div>')
    with gr.Tabs() as main_tabs:
        with gr.Tab("1. Single Radiograph Triage", **({"id": 0} if tab_supports_id else {})):
            with gr.Row():
                with gr.Column(scale=3, elem_classes="panel-card"):
                    single_input = gr.Image(**img_kw)
                    overlay_layers = gr.CheckboxGroup(choices=["Grad-CAM Heatmap", "YOLOv11s Bounding Boxes"], value=["Grad-CAM Heatmap", "YOLOv11s Bounding Boxes"], label="Overlay Layers")
                    cam_source = gr.Radio(choices=["Fused CAM", "Node 1: DenseNet-121", "Node 2: ConvNeXt-Tiny"], value="Fused CAM", label="Grad-CAM Source")
                    with gr.Row():
                        cam_alpha = gr.Slider(0.0, 0.85, value=0.40, step=0.05, label="CAM Opacity")
                        box_conf_slider = gr.Slider(0.05, 0.90, value=0.15, step=0.01, label="YOLO Box Conf Min")
                    cond_mode = gr.Radio(choices=["CLAHE Enhanced", "Raw Unprocessed"], value="CLAHE Enhanced", label="Image Conditioning")
                    with gr.Row():
                        contrast_slider = gr.Slider(0.7, 1.8, value=1.0, step=0.1, label="Window Width (Contrast)")
                        brightness_slider = gr.Slider(-60, 60, value=0, step=2, label="Window Level (Brightness)")
                    invert_bone = gr.Checkbox(value=False, label="Invert Bone Polarity (Dark Bone Mode)")
                    run_single_btn = gr.Button("Re-Run Inference", elem_classes="primary-run-btn")
                with gr.Column(scale=6, elem_classes="panel-card"):
                    dicom_banner = gr.HTML(value=format_dicom_strip_html(None))
                    with gr.Row():
                        raw_view = gr.Image(label="Conditioned Input (512x512)", height=445, interactive=False)
                        overlay_view = gr.Image(label="Explainability Overlay", height=445, interactive=False)
                with gr.Column(scale=3, elem_classes="panel-card"):
                    triage_card = gr.HTML(value=format_triage_html(0.0, single_cutoff, False, 0.0, 0.0, 0.0))
                    cutoff_slider = gr.Slider(0.05, 0.80, value=single_cutoff, step=0.005, label="Live Triage Operating Cutoff")
                    with gr.Row():
                        preset_sens = gr.Button("Screen 0.150", size="sm")
                        preset_opt = gr.Button(f"Optimal {single_cutoff:.3f}", size="sm")
                        preset_spec = gr.Button("Rule-In 0.500", size="sm")
                    with gr.Accordion("Calibration & Node Telemetry", open=False):
                        telemetry_panel = gr.HTML("<div style='color:#94A3B8;font-size:12px;'>Upload or paste an X-ray to inspect raw vs. Platt probabilities.</div>")
                    det_table = gr.Dataframe(headers=["Box ID", "Conf", "Coords [x, y, w, h]"], interactive=False)
                    pdf_btn = gr.DownloadButton("Download 1-Page PDF Audit Report")
        with gr.Tab("2. Multi-View Study", **({"id": 1} if tab_supports_id else {})):
            with gr.Row():
                with gr.Column(scale=4, elem_classes="panel-card"):
                    mv_patient_id = gr.Textbox(value="Patient_Study_001", label="Study / Patient ID (Auto-fills from DICOM)")
                    mv_files = gr.File(file_count="multiple", label="Upload Study Projections (2-4 Views)")
                    run_mv_btn = gr.Button(f"Aggregate Multi-View Study (Cutoff {mv_suspect_cutoff:.3f})", elem_classes="primary-run-btn")
                    mv_summary = gr.Markdown()
                    mv_pdf_btn = gr.DownloadButton("Download Multi-View Study PDF Report")
                with gr.Column(scale=8, elem_classes="panel-card"):
                    mv_gallery = gr.Gallery(label="Study Projections (Ranked by Suspicion)", columns=2, height=380)
                    mv_table = gr.Dataframe(interactive=False)
        with gr.Tab("3. Batch Worklist Triage", **({"id": 2} if tab_supports_id else {})):
            with gr.Column(elem_classes="panel-card"):
                with gr.Row():
                    batch_files = gr.File(file_count="multiple", label="Upload Batch Study Files")
                    run_batch_btn = gr.Button("Process & Sort Triage Queue", elem_classes="primary-run-btn")
                gr.Markdown("*Click any row below to inspect its Grad-CAM heatmaps, bounding boxes, and 1-page PDF report in Tab 1.*")
                batch_table = gr.Dataframe(headers=["Scan ID", "Study Info", "Ensemble Risk", "Triage Status", "Disagreement Flag"], interactive=False)
                csv_btn = gr.DownloadButton("Export Sorted Worklist CSV")

    live_ctrls = [overlay_layers, cam_source, cam_alpha, cond_mode, contrast_slider, brightness_slider, invert_bone, box_conf_slider, cutoff_slider]
    infer_outputs = [dicom_banner, raw_view, overlay_view, triage_card, telemetry_panel, det_table, pdf_btn, cached_state]

    single_input.change(lambda p, *a: run_single(p, *a[:-1], cached_state=a[-1], force_rerun=False), [single_input] + live_ctrls + [cached_state], infer_outputs)
    run_single_btn.click(lambda p, *a: run_single(p, *a, cached_state=None, force_rerun=True), [single_input] + live_ctrls, infer_outputs)
    preset_sens.click(lambda: 0.150, None, cutoff_slider)
    preset_opt.click(lambda: single_cutoff, None, cutoff_slider)
    preset_spec.click(lambda: 0.500, None, cutoff_slider)
    for ctrl in live_ctrls:
        ctrl.change(refresh_single_controls, [cached_state] + live_ctrls, infer_outputs)
    cutoff_slider.change(lambda r, c: _format_batch_rows(r, c) if r else ([], None, []), [batch_state, cutoff_slider], [batch_table, csv_btn, batch_state])
    mv_files.change(autofill_mv_patient_id, [mv_files, mv_patient_id], mv_patient_id)
    run_mv_btn.click(lambda f, pid: multiview_study.run_multiview_ui(ENGINE, f, pid), [mv_files, mv_patient_id], [mv_summary, mv_table, mv_gallery, mv_pdf_btn])
    run_batch_btn.click(run_batch, [batch_files, cutoff_slider], [batch_table, csv_btn, batch_state])
    batch_table.select(inspect_batch_row, [batch_state] + live_ctrls, [main_tabs, single_input] + infer_outputs)

if __name__ == "__main__":
    if "allowed_paths" in inspect.signature(demo.launch).parameters:
        launch_kwargs["allowed_paths"] = [tempfile.gettempdir()]
    demo.launch(**launch_kwargs)

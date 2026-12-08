import os
import datetime
import tempfile
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import gradio as gr


def compute_multiview_study(engine, file_paths: list, patient_id: str = "Patient_Study") -> dict:
    valid_paths = [fp for fp in file_paths if fp and os.path.exists(fp)]
    if not valid_paths:
        raise ValueError("No valid X-ray image files found.")

    view_results = [engine.predict_single(fp) for fp in valid_paths]
    view_results.sort(key=lambda r: r["ensemble_prob"], reverse=True)

    base_thresh = float(engine.config.get("threshold", 0.50))
    noise_floor = min(0.20, round(0.45 * base_thresh, 4))
    damping = 0.40

    probs = [r["ensemble_prob"] for r in view_results]
    peak_prob = probs[0]
    complement = 1.0 - peak_prob
    for p_sec in probs[1:]:
        excess = max(0.0, (p_sec - noise_floor) / max(1e-6, 1.0 - noise_floor))
        complement *= (1.0 - damping * excess)

    patient_prob = float(1.0 - complement)
    corroboration_boost = float(patient_prob - peak_prob)

    suspect_thresh = round(base_thresh * 0.85, 4)
    review_thresh = round(base_thresh * 0.65, 4)

    any_node_spike = any(
        max(r["cal_scores"].values(), default=0.0) >= 0.65
        for r in view_results
    )
    any_view_flagged = any(r["flagged_review"] for r in view_results)

    if patient_prob >= suspect_thresh:
        diagnosis = "FRACTURE SUSPECTED (MULTI-VIEW TRIAGE)"
        triage_level = "HIGH"
    elif patient_prob >= review_thresh or any_node_spike:
        diagnosis = "BORDERLINE / OCCULT SUSPICION -- RADIOLOGIST REVIEW"
        triage_level = "BORDERLINE"
    else:
        diagnosis = "NO FRACTURE DETECTED ACROSS VIEWS"
        triage_level = "NORMAL"

    return {
        "patient_id": patient_id.strip() or "Patient_Study",
        "num_views": len(view_results),
        "views": view_results,
        "peak_view": view_results[0],
        "peak_prob": peak_prob,
        "corroboration_boost": corroboration_boost,
        "patient_prob": patient_prob,
        "base_threshold": base_thresh,
        "suspect_threshold": suspect_thresh,
        "review_threshold": review_thresh,
        "any_node_spike": any_node_spike,
        "any_view_flagged": any_view_flagged,
        "diagnosis": diagnosis,
        "triage_level": triage_level,
    }


def generate_multiview_pdf(study: dict) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix="multiview_study_")
    pdf_path = tmp.name
    tmp.close()

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11.0))
        fig.patch.set_facecolor("white")

        fig.text(0.06, 0.94, "MULTI-VIEW PATIENT FRACTURE DIAGNOSTIC REPORT", fontsize=14.5, fontweight="bold", color="#0f172a")
        fig.text(
            0.06, 0.915,
            f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Study ID: {study['patient_id']}  |  Views: {study['num_views']}",
            fontsize=9.5, color="#475569",
        )

        color_map = {"HIGH": "#b91c1c", "BORDERLINE": "#b45309", "NORMAL": "#15803d"}
        verdict_color = color_map.get(study["triage_level"], "#0f172a")
        fig.text(0.06, 0.87, f"STUDY VERDICT: {study['diagnosis']}", fontsize=12.5, fontweight="bold", color=verdict_color)
        fig.text(
            0.06, 0.842,
            f"Compiled Patient Fracture Probability: {study['patient_prob']*100:.2f}%  "
            f"(Peak View: {study['peak_prob']*100:.2f}%, Corroboration Boost: +{study['corroboration_boost']*100:.2f}%)",
            fontsize=10, color="#1e293b",
        )
        fig.text(
            0.06, 0.818,
            f"High-Sensitivity Suspect Cutoff: {study['suspect_threshold']*100:.1f}%  |  "
            f"Borderline Review Cutoff: {study['review_threshold']*100:.1f}%  |  "
            f"Primary Suspect View: {study['peak_view']['file_name']}",
            fontsize=9.2, color="#334155",
        )

        n_show = min(4, study["num_views"])
        gap = 0.02
        total_w = 0.88 - gap * (n_show - 1)
        ax_w = total_w / n_show
        for idx in range(n_show):
            v = study["views"][idx]
            ax = fig.add_axes([0.06 + idx * (ax_w + gap), 0.56, ax_w, 0.22])
            ax.imshow(v["fused_overlay"])
            ax.set_title(f"#{idx+1}: {v['file_name'][:16]}\nProb: {v['ensemble_prob']*100:.1f}%", fontsize=8.5, fontweight="bold")
            ax.axis("off")

        y_cursor = 0.51
        fig.text(0.06, y_cursor, "Per-Projection Calibrated Ensemble Breakdown (Ranked by Suspicion)", fontsize=10.5, fontweight="bold", color="#0f172a")
        y_cursor -= 0.026
        for idx, v in enumerate(study["views"][:14], start=1):
            cs = v["cal_scores"]
            n1 = f"{cs['node1_densenet']*100:.1f}%" if "node1_densenet" in cs else "N/A"
            n2 = f"{cs['node2_convnext']*100:.1f}%" if "node2_convnext" in cs else "N/A"
            n3 = f"{cs['node3_yolo']*100:.1f}%" if "node3_yolo" in cs else "N/A"
            fig.text(
                0.06, y_cursor,
                f"#{idx:<2} {v['file_name'][:24]:<24} | Ens: {v['ensemble_prob']*100:5.1f}% | N1:{n1:>6} | N2:{n2:>6} | N3:{n3:>6} | Boxes:{v['boxes_count']}",
                fontsize=8.5, family="monospace", color="#1e293b",
            )
            y_cursor -= 0.023

        fig.text(
            0.06, 0.05,
            "Clinical Decision Support Notice: Sensitivity-biased multi-view aggregation. Must be verified by a licensed radiologist.",
            fontsize=8.5, color="#64748b",
        )
        pdf.savefig(fig)
        plt.close(fig)

    return pdf_path


def run_multiview_ui(engine, files, patient_id: str):
    if not files:
        raise gr.Error("Upload 2 or more X-ray viewpoints (.jpg, .png, or .dcm) of the patient's limb first.")
    paths = [f.name if hasattr(f, "name") else str(f) for f in files]
    study = compute_multiview_study(engine, paths, patient_id=patient_id)

    verdict_md = (
        f"### {study['diagnosis']}\n"
        f"- **Compiled Patient Fracture Probability:** `{study['patient_prob']*100:.2f}%` "
        f"(High-Sensitivity Cutoff: `{study['suspect_threshold']*100:.1f}%` | Borderline Cutoff: `{study['review_threshold']*100:.1f}%`)\n"
        f"- **Peak Projection:** `{study['peak_view']['file_name']}` at `{study['peak_prob']*100:.2f}%` "
        f"(Multi-View Corroboration Boost: `+{study['corroboration_boost']*100:.2f}%` across `{study['num_views']}` views)\n"
        f"- **Sensitivity Audit:** Single-Node Spike (>=65%): `{'YES' if study['any_node_spike'] else 'NO'}` | "
        f"Inter-Model Disagreement on Any View: `{'YES' if study['any_view_flagged'] else 'NO'}`"
    )

    rows = []
    gallery_items = []
    for idx, v in enumerate(study["views"], start=1):
        cs = v["cal_scores"]
        if v["ensemble_prob"] >= study["suspect_threshold"]:
            status = "Suspect View"
        elif v["ensemble_prob"] >= study["review_threshold"] or max(cs.values(), default=0.0) >= 0.65:
            status = "Borderline / Spike"
        else:
            status = "Clear"

        rows.append([
            f"#{idx}",
            v["file_name"],
            f"{v['ensemble_prob']*100:.2f}%",
            f"{cs['node1_densenet']*100:.2f}%" if "node1_densenet" in cs else "N/A",
            f"{cs['node2_convnext']*100:.2f}%" if "node2_convnext" in cs else "N/A",
            f"{cs['node3_yolo']*100:.2f}%" if "node3_yolo" in cs else "N/A",
            v["boxes_count"],
            status,
        ])
        gallery_items.append((v["fused_overlay"], f"#{idx} {v['file_name']} ({v['ensemble_prob']*100:.1f}%)"))

    views_df = pd.DataFrame(
        rows,
        columns=["Rank", "Projection File", "View Prob", "Node 1 (DenseNet)", "Node 2 (ConvNeXt)", "Node 3 (YOLOv11s)", "YOLO Boxes", "View Status"],
    )
    pdf_file = generate_multiview_pdf(study)
    return verdict_md, views_df, gallery_items, pdf_file

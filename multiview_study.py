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
    from matplotlib.patches import FancyBboxPatch

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix="multiview_study_")
    pdf_path = tmp.name
    tmp.close()

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("#FFFFFF")

        hdr = FancyBboxPatch((0.0, 0.915), 1.0, 0.085, boxstyle="square,pad=0", transform=fig.transFigure, facecolor="#0F172A", edgecolor="none")
        acc = FancyBboxPatch((0.0, 0.910), 1.0, 0.005, boxstyle="square,pad=0", transform=fig.transFigure, facecolor="#0D9488", edgecolor="none")
        fig.patches.extend([hdr, acc])

        fig.text(0.05, 0.958, "RADIOLOGY AI TRIAGE — MULTI-VIEW STUDY REPORT", fontsize=14, fontweight="bold", color="#F8FAFC")
        fig.text(
            0.05, 0.930,
            f"Study ID: {study['patient_id']}   |   Projections: {study['num_views']}   |   Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            fontsize=8.8, color="#94A3B8",
        )

        palette = {
            "HIGH": ("#FEF2F2", "#FCA5A5", "#DC2626"),
            "BORDERLINE": ("#FFFBEB", "#FCD34D", "#D97706"),
            "NORMAL": ("#ECFDF5", "#6EE7B7", "#059669"),
        }
        bg_c, bd_c, fg_c = palette.get(study["triage_level"], ("#F8FAFC", "#CBD5E1", "#0F172A"))
        card = FancyBboxPatch((0.05, 0.785), 0.90, 0.105, boxstyle="round,pad=0.008,rounding_size=0.012", transform=fig.transFigure, facecolor=bg_c, edgecolor=bd_c, linewidth=1.2)
        stripe = FancyBboxPatch((0.05, 0.785), 0.010, 0.105, boxstyle="square,pad=0", transform=fig.transFigure, facecolor=fg_c, edgecolor="none")
        fig.patches.extend([card, stripe])

        fig.text(0.075, 0.865, "MULTI-VIEW AGGREGATED TRIAGE VERDICT", fontsize=8.5, fontweight="bold", color=fg_c)
        fig.text(0.075, 0.835, study["diagnosis"], fontsize=12, fontweight="bold", color="#0F172A")
        fig.text(
            0.075, 0.803,
            f"Compiled Patient Risk: {study['patient_prob']*100:.1f}%   |   Peak View ({study['peak_view']['file_name'][:20]}): {study['peak_prob']*100:.1f}% "
            f"(+{study['corroboration_boost']*100:.1f}% boost)   |   Suspect Cutoff: {study['suspect_threshold']*100:.1f}%",
            fontsize=8.3, color="#334155",
        )

        fig.text(0.05, 0.752, "1. RANKED STUDY PROJECTIONS (EXPLAINABILITY OVERLAYS)", fontsize=10, fontweight="bold", color="#0F172A")
        n_show = min(4, study["num_views"])
        gap = 0.02
        ax_w = (0.90 - gap * (n_show - 1)) / n_show
        for idx in range(n_show):
            v = study["views"][idx]
            ax = fig.add_axes([0.05 + idx * (ax_w + gap), 0.535, ax_w, 0.195])
            ax.imshow(v["fused_overlay"])
            role = "PEAK ANCHOR" if idx == 0 else f"RANK #{idx+1}"
            ax.set_title(f"{role}: {v['file_name'][:15]}\nRisk: {v['ensemble_prob']*100:.1f}%", fontsize=8, fontweight="bold", color="#0F172A", pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#DC2626" if idx == 0 and study["triage_level"] != "NORMAL" else "#CBD5E1")
                spine.set_linewidth(1.5 if idx == 0 else 1.0)
        fig.text(0.05, 0.495, "2. PER-PROJECTION CALIBRATED ENSEMBLE BREAKDOWN", fontsize=10, fontweight="bold", color="#0F172A")
        table_rows = []
        for idx, v in enumerate(study["views"][:10], start=1):
            cs = v["cal_scores"]
            n1 = f"{cs['node1_densenet']*100:.1f}%" if "node1_densenet" in cs else "N/A"
            n2 = f"{cs['node2_convnext']*100:.1f}%" if "node2_convnext" in cs else "N/A"
            n3 = f"{cs['node3_yolo']*100:.1f}%" if "node3_yolo" in cs else "N/A"
            flag = "REVIEW" if v["flagged_review"] else "CONSENSUS"
            table_rows.append([f"#{idx}", v["file_name"][:24], f"{v['ensemble_prob']*100:.1f}%", n1, n2, n3, str(v["boxes_count"]), flag])

        ax_tbl = fig.add_axes([0.05, 0.205, 0.90, 0.275])
        ax_tbl.axis("off")
        tbl = ax_tbl.table(
            cellText=table_rows,
            colLabels=["Rank", "Projection File", "View Risk", "DenseNet", "ConvNeXt", "YOLOv11s", "Boxes", "Audit"],
            colWidths=[0.07, 0.30, 0.11, 0.11, 0.11, 0.11, 0.08, 0.11],
            loc="upper center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.0)
        tbl.scale(1.0, 1.38)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#E2E8F0")
            if r == 0:
                cell.set_facecolor("#1E293B")
                cell.get_text().set_color("#F8FAFC")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FAFC")
                if c == 1:
                    cell.get_text().set_ha("left")
                if c == 2:
                    cell.get_text().set_weight("bold")

        sign_box = FancyBboxPatch((0.05, 0.075), 0.90, 0.105, boxstyle="round,pad=0.008,rounding_size=0.01", transform=fig.transFigure, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0)
        fig.patches.append(sign_box)
        fig.text(0.068, 0.158, "3. RADIOLOGIST CLINICAL REVIEW & SIGN-OFF", fontsize=8.8, fontweight="bold", color="#0F172A")
        fig.text(0.068, 0.125, "Clinical Impression: ____________________________________________________________________________", fontsize=8.3, color="#334155")
        fig.text(0.068, 0.092, "Radiologist Signature: ___________________________    License / ID: _______________    Date: ___________", fontsize=8.3, color="#334155")
        fig.text(0.05, 0.042, "CLINICAL DECISION SUPPORT ONLY — Peak-anchored damped corroboration across calibrated nodes. Requires radiologist sign-off.", fontsize=7.8, color="#64748B")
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

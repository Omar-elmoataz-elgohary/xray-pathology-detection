import os, gc, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix,
)
from app import ENGINE

def resolve_label(row, img_path):
    for col in ("label", "target", "fractured", "y", "class"):
        if col in row and pd.notna(row[col]):
            v = str(row[col]).strip().lower()
            if v in ("1", "1.0", "true", "fractured", "positive", "yes"): return 1
            if v in ("0", "0.0", "false", "non_fractured", "non-fractured", "normal", "negative", "no"): return 0
    norm = img_path.replace("\\", "/").lower()
    if "/non_fractured/" in norm or "/non-fractured/" in norm: return 0
    if "/fractured/" in norm: return 1
    raise ValueError(f"Unknown label for {img_path}")
def evaluate_split(split_name, csv_path):
    df = pd.read_csv(csv_path)
    pcol = next((c for c in ("image_path", "path", "file_path") if c in df.columns), df.columns[0])
    recs, total, t0 = [], len(df), time.time()
    print(f"\n[{split_name.upper()}] Evaluating {total} images from {csv_path}...")
    for _, row in df.iterrows():
        p = os.path.normpath(str(row[pcol]))
        if not os.path.exists(p): continue
        yt = resolve_label(row, p)
        r = ENGINE.predict_single(p)
        prob, th = float(r["ensemble_prob"]), float(r["threshold"])
        yp = int(prob >= th)
        raw, cal = r["raw_scores"], r["cal_scores"]
        recs.append({
            "split": split_name, "image_path": p, "file_name": r["file_name"],
            "y_true": yt, "ensemble_prob": round(prob, 6), "threshold": th,
            "y_pred": yp, "triage_catch": int(yp == 1 or r["flagged_review"]),
            "node1_raw": round(float(raw.get("node1_densenet", np.nan)), 6),
            "node1_cal": round(float(cal.get("node1_densenet", np.nan)), 6),
            "node2_raw": round(float(raw.get("node2_convnext", np.nan)), 6),
            "node2_cal": round(float(cal.get("node2_convnext", np.nan)), 6),
            "node3_raw": round(float(raw.get("node3_yolo", np.nan)), 6),
            "node3_cal": round(float(cal.get("node3_yolo", np.nan)), 6),
            "boxes_count": int(r["boxes_count"]), "vote_summary": r["vote_summary"],
            "disagreement_spread": round(float(r["disagreement_spread"]), 6),
            "flagged_review": bool(r["flagged_review"]),
        })
        if len(recs) % 50 == 0 or len(recs) == total:
            print(f"  Progress: {len(recs)}/{total} ({len(recs)/max(time.time()-t0,1e-6):.1f} img/s)")
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    out = pd.DataFrame(recs)
    yt, yp, ys = out["y_true"].values, out["y_pred"].values, out["ensemble_prob"].values
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "Split": split_name.upper(), "Images": len(out),
        "Fractured": int(np.sum(yt == 1)), "Normal": int(np.sum(yt == 0)),
        "ROC-AUC": round(float(roc_auc_score(yt, ys)), 4),
        "PR-AUC": round(float(average_precision_score(yt, ys)), 4),
        "Accuracy": round(float(accuracy_score(yt, yp)), 4),
        "Sensitivity": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "Specificity": round(float(tn / max(1, tn + fp)), 4),
        "Precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "F1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
        "Flagged%": round(float(out["flagged_review"].mean() * 100), 2),
        "TriageSens": round(float(recall_score(yt, out["triage_catch"].values, zero_division=0)), 4),
    }, out

def main():
    os.makedirs("predictions", exist_ok=True)
    summary = []
    for name, paths in [("val", ["splits/val.csv", "splits/valid.csv"]), ("test", ["splits/test.csv"])]:
        cp = next((p for p in paths if os.path.exists(p)), None)
        if not cp: continue
        m, df_out = evaluate_split(name, cp)
        summary.append(m)
        df_out.to_csv(f"predictions/ensemble_{name}_results.csv", index=False)
    if summary:
        sdf = pd.DataFrame(summary)
        sdf.to_csv("predictions/ensemble_val_test_summary.csv", index=False)
        print("\n=== ENSEMBLE VALIDATION & TEST SUMMARY ===")
        print(sdf.to_string(index=False))

if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
)
from sklearn.calibration import calibration_curve

LABEL_CANDIDATES = ["label", "target", "y_true", "fracture", "fractured", "gt"]
IGNORE_COLS = set(
    LABEL_CANDIDATES
    + [
        "image_path", "path", "filename", "image", "id",
        "pred_label", "binary_pred", "triage", "basename",
        "ensemble_pred", "disagreement_spread", "disagreement_std",
        "vote_consensus", "flag_radiologist_review",
    ]
)

DISPLAY_NAMES = {
    "node1": "Node 1 (DenseNet121)",
    "node1_densenet": "Node 1 (DenseNet121)",
    "densenet": "Node 1 (DenseNet121)",
    "densenet121": "Node 1 (DenseNet121)",
    "node2": "Node 2 (ConvNeXt-Tiny)",
    "node2_convnext": "Node 2 (ConvNeXt-Tiny)",
    "convnext": "Node 2 (ConvNeXt-Tiny)",
    "node3": "Node 3 (YOLOv11s)",
    "node3_yolo": "Node 3 (YOLOv11s)",
    "yolo": "Node 3 (YOLOv11s)",
    "yolo11s": "Node 3 (YOLOv11s)",
    "ensemble": "Calibrated Ensemble",
}

COLORS = {
    "Node 1 (DenseNet121)": "#2563eb",
    "Node 2 (ConvNeXt-Tiny)": "#16a34a",
    "Node 3 (YOLOv11s)": "#d97706",
    "Calibrated Ensemble": "#dc2626",
}


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    return next((lower_map[cand] for cand in candidates if cand in lower_map), None)


def prettify_name(raw: str, split: str) -> str:
    clean = raw.lower()
    for tok in [f"_{split}_preds", "_preds", f"_{split}", "_prob", "_score"]:
        clean = clean.replace(tok, "")
    return DISPLAY_NAMES.get(clean, clean.replace("_", " ").title())


def load_ground_truth(split_path: Path) -> pd.DataFrame | None:
    if not split_path.exists():
        return None
    df = pd.read_csv(split_path)
    label_col = find_col(df, LABEL_CANDIDATES)
    path_col = find_col(df, ["image_path", "path", "filename", "image"])
    if label_col is None or path_col is None:
        return None
    return pd.DataFrame({
        "basename": df[path_col].astype(str).apply(lambda p: Path(p).name),
        "y_true": df[label_col].astype(int),
    }).drop_duplicates(subset=["basename"])


def load_yolo_box_scores(boxes_csv: Path, gt_df: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray] | None:
    if not boxes_csv.exists() or gt_df is None:
        return None
    boxes = pd.read_csv(boxes_csv)
    path_col = find_col(boxes, ["image_path", "path", "filename", "image"])
    conf_col = find_col(boxes, ["confidence", "conf", "score", "prob"])
    if path_col is None or conf_col is None:
        return None
    boxes["basename"] = boxes[path_col].astype(str).apply(lambda p: Path(p).name)
    agg = boxes.groupby("basename", as_index=False)[conf_col].max()
    merged = gt_df.merge(agg, on="basename", how="left")
    y_true = merged["y_true"].astype(int).to_numpy()
    y_prob = np.clip(merged[conf_col].fillna(0.0).astype(float).to_numpy(), 0.0, 1.0)
    return y_true, y_prob


def load_models(pred_dir: Path, split: str, gt_df: pd.DataFrame | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted(pred_dir.glob(f"*{split}*.csv")):
        df = pd.read_csv(f)
        label_col = find_col(df, LABEL_CANDIDATES)
        if label_col is None:
            path_col = find_col(df, ["image_path", "path", "filename", "image"])
            if path_col is None or gt_df is None:
                continue
            df["basename"] = df[path_col].astype(str).apply(lambda p: Path(p).name)
            df = df.merge(gt_df, on="basename", how="inner")
            label_col = "y_true"

        y_true = df[label_col].astype(int).to_numpy()

        if "ensemble" in f.stem.lower() and "ensemble_prob" in df.columns:
            models["Calibrated Ensemble"] = (y_true, np.clip(df["ensemble_prob"].astype(float).to_numpy(), 0.0, 1.0))
            continue

        prob_cols = [
            c for c in df.columns
            if c.lower() not in IGNORE_COLS
            and not c.lower().endswith("_raw")
            and not c.lower().endswith("_cal")
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        if prob_cols:
            col = prob_cols[0]
            models[prettify_name(f.stem, split)] = (y_true, np.clip(df[col].astype(float).to_numpy(), 0.0, 1.0))

    yolo_boxes_path = pred_dir / ("node3_val_boxes.csv" if split == "val" else "node3_yolo_boxes.csv")
    yolo_scores = load_yolo_box_scores(yolo_boxes_path, gt_df)
    if yolo_scores is not None:
        models["Node 3 (YOLOv11s)"] = yolo_scores

    ordered = {}
    for name in ["Node 1 (DenseNet121)", "Node 2 (ConvNeXt-Tiny)", "Node 3 (YOLOv11s)", "Calibrated Ensemble"]:
        if name in models:
            ordered[name] = models.pop(name)
    ordered.update(models)
    return ordered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold", type=float, default=0.46)
    parser.add_argument("--pred-dir", default="predictions")
    parser.add_argument("--out-dir", default="plots")
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_df = load_ground_truth(Path("splits") / f"{args.split}.csv")
    models = load_models(pred_dir, args.split, gt_df)
    if not models:
        raise RuntimeError(f"No valid *{args.split}*.csv prediction files found in {pred_dir}")

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    summary_rows = []
    pal = plt.cm.tab10.colors

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5.5))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 5.5))
    fig_cal, ax_cal = plt.subplots(figsize=(7, 5.5))

    for idx, (name, (y_true, y_prob)) in enumerate(models.items()):
        color = COLORS.get(name, pal[idx % len(pal)])
        lw = 2.6 if "Ensemble" in name else 1.8

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUROC = {roc_auc:.4f})", color=color, linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        ax_pr.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.4f})", color=color, linewidth=lw)

        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_true, y_prob)
        ax_cal.plot(prob_pred, prob_true, marker="o", label=f"{name} (Brier = {brier:.4f})", color=color, linewidth=lw)

        y_pred = (y_prob >= args.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = f1_score(y_true, y_pred, zero_division=0)
        summary_rows.append({
            "Model": name,
            "AUROC": roc_auc,
            "PR-AUC": pr_auc,
            "Brier": brier,
            "Sensitivity": sens,
            "Specificity": spec,
            "F1": f1,
        })

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Baseline (0.5000)")
    ax_roc.set(title=f"ROC Curve Comparison ({args.split.upper()} Split)", xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Sensitivity)")
    ax_roc.legend(loc="lower right", frameon=True)
    fig_roc.tight_layout()
    fig_roc.savefig(out_dir / f"{args.split}_roc_curves.png")
    plt.close(fig_roc)

    prevalence = next(iter(models.values()))[0].mean()
    ax_pr.axhline(prevalence, color="k", linestyle="--", alpha=0.4, label=f"Positive Prevalence ({prevalence:.3f})")
    ax_pr.set(title=f"Precision-Recall Curve Comparison ({args.split.upper()} Split)", xlabel="Recall (Sensitivity)", ylabel="Precision (PPV)")
    ax_pr.legend(loc="lower left", frameon=True)
    fig_pr.tight_layout()
    fig_pr.savefig(out_dir / f"{args.split}_pr_curves.png")
    plt.close(fig_pr)

    ax_cal.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect Calibration")
    ax_cal.set(title=f"Probability Calibration ({args.split.upper()} Split)", xlabel="Mean Predicted Fracture Probability", ylabel="Observed Fracture Fraction")
    ax_cal.legend(loc="upper left", frameon=True)
    fig_cal.tight_layout()
    fig_cal.savefig(out_dir / f"{args.split}_calibration.png")
    plt.close(fig_cal)

    summary_df = pd.DataFrame(summary_rows)
    metrics_to_plot = ["AUROC", "PR-AUC", "Sensitivity", "Specificity", "F1"]
    x = np.arange(len(metrics_to_plot))
    n_models = len(summary_df)
    width = 0.8 / max(n_models, 1)

    fig_bar, ax_bar = plt.subplots(figsize=(9, 5))
    for idx, row in summary_df.iterrows():
        color = COLORS.get(row["Model"], pal[idx % len(pal)])
        offset = (idx - (n_models - 1) / 2) * width
        vals = [row[m] for m in metrics_to_plot]
        bars = ax_bar.bar(x + offset, vals, width * 0.92, label=row["Model"], color=color)
        for bar, v in zip(bars, vals):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax_bar.set(ylim=(0, 1.12), xticks=x, xticklabels=metrics_to_plot, ylabel="Score", title=f"Model Performance Summary ({args.split.upper()} Split @ Threshold {args.threshold:.2f})")
    ax_bar.legend(loc="lower right", frameon=True)
    fig_bar.tight_layout()
    fig_bar.savefig(out_dir / f"{args.split}_metrics_summary.png")
    plt.close(fig_bar)

    print(f"\n=== {args.split.upper()} SET METRICS (@ threshold {args.threshold:.2f}) ===")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

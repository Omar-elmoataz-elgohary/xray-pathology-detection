import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
    f1_score,
)


def norm_path(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace("\\", "/", regex=False).str.strip()


def load_node3_image_scores(boxes_csv: str, base_df: pd.DataFrame) -> np.ndarray:
    boxes = pd.read_csv(boxes_csv)
    boxes["image_path"] = norm_path(boxes["image_path"])
    agg = boxes.groupby("image_path")["confidence"].max().reset_index()
    merged = base_df[["image_path"]].merge(agg, on="image_path", how="left")
    return merged["confidence"].fillna(0.0).to_numpy(dtype=np.float64)


def load_split_features(split_name: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    split_csv = f"splits/{split_name}.csv"
    base_df = pd.read_csv(split_csv)
    base_df["image_path"] = norm_path(base_df["image_path"])
    base_df["label"] = base_df["label"].astype(int)

    raw_scores: dict[str, np.ndarray] = {}

    n1_csv = f"predictions/node1_{split_name}_preds.csv"
    if os.path.exists(n1_csv):
        df1 = pd.read_csv(n1_csv)
        df1["image_path"] = norm_path(df1["image_path"])
        prob_col = [c for c in df1.columns if "prob" in c][0]
        m1 = base_df[["image_path"]].merge(df1[["image_path", prob_col]], on="image_path", how="left")
        raw_scores["node1_densenet"] = m1[prob_col].to_numpy(dtype=np.float64)

    n2_csv = f"predictions/node2_{split_name}_preds.csv"
    if os.path.exists(n2_csv):
        df2 = pd.read_csv(n2_csv)
        df2["image_path"] = norm_path(df2["image_path"])
        prob_col = [c for c in df2.columns if "prob" in c][0]
        m2 = base_df[["image_path"]].merge(df2[["image_path", prob_col]], on="image_path", how="left")
        raw_scores["node2_convnext"] = m2[prob_col].to_numpy(dtype=np.float64)

    n3_csv = "predictions/node3_val_boxes.csv" if split_name == "val" else "predictions/node3_yolo_boxes.csv"
    if os.path.exists(n3_csv):
        raw_scores["node3_yolo"] = load_node3_image_scores(n3_csv, base_df)

    return base_df, raw_scores


def to_feature_space(scores: np.ndarray, is_detector: bool) -> np.ndarray:
    eps = 1e-6
    clipped = np.clip(scores, eps, 1.0 - eps)
    return logit(np.sqrt(clipped)) if is_detector else logit(clipped)


def fit_platt_calibrator(val_scores: np.ndarray, y_val: np.ndarray, is_detector: bool) -> dict:
    X = to_feature_space(val_scores, is_detector).reshape(-1, 1)
    clf = LogisticRegression(C=1.0, solver="lbfgs")
    clf.fit(X, y_val)
    return {
        "coef": float(clf.coef_[0][0]),
        "intercept": float(clf.intercept_[0]),
        "is_detector": is_detector,
    }


def apply_platt_calibrator(scores: np.ndarray, params: dict) -> np.ndarray:
    X = to_feature_space(scores, params["is_detector"])
    return expit(params["coef"] * X + params["intercept"])


def optimize_soft_voting_weights(cal_matrix: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    n_models = cal_matrix.shape[1]
    if n_models == 1:
        return np.array([1.0])

    def loss_fn(weights):
        w = np.array(weights)
        w = w / np.sum(w)
        ens_prob = np.clip(cal_matrix @ w, 1e-6, 1.0 - 1e-6)
        return log_loss(y_val, ens_prob)

    init_w = np.ones(n_models) / n_models
    bounds = [(0.05, 1.0) for _ in range(n_models)]
    res = minimize(loss_fn, init_w, method="SLSQP", bounds=bounds)
    return res.x / np.sum(res.x)


def find_optimal_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.20, 0.80, 121):
        score = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 4)


def compute_disagreement(cal_dict: dict[str, np.ndarray], threshold: float) -> pd.DataFrame:
    mat = np.column_stack(list(cal_dict.values()))
    spread = np.max(mat, axis=1) - np.min(mat, axis=1)
    std = np.std(mat, axis=1)
    pos_votes = np.sum(mat >= threshold, axis=1)
    n_nodes = mat.shape[1]

    consensus = []
    for v in pos_votes:
        if v == n_nodes:
            consensus.append(f"Unanimous Positive ({v}/{n_nodes})")
        elif v == 0:
            consensus.append(f"Unanimous Negative (0/{n_nodes})")
        else:
            consensus.append(f"Split Vote ({v}/{n_nodes} Positive)")

    needs_review = (spread >= 0.35) | ((pos_votes > 0) & (pos_votes < n_nodes))
    return pd.DataFrame({
        "disagreement_spread": np.round(spread, 4),
        "disagreement_std": np.round(std, 4),
        "vote_consensus": consensus,
        "flag_radiologist_review": needs_review,
    })


def print_metrics(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float):
    auroc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)
    brier = brier_score_loss(y_true, probs)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    print(f"{name:<24} | AUROC: {auroc:.4f} | PR-AUC: {pr_auc:.4f} | "
          f"Brier: {brier:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f}")


def main():
    val_df, val_raw = load_split_features("val")
    test_df, test_raw = load_split_features("test")

    active_nodes = [k for k in ["node1_densenet", "node2_convnext", "node3_yolo"] if k in val_raw and k in test_raw]
    print(f"Active Ensemble Nodes ({len(active_nodes)}): {active_nodes}")

    calibrators = {}
    val_cal, test_cal = {}, {}

    for node in active_nodes:
        is_det = node == "node3_yolo"
        cal = fit_platt_calibrator(val_raw[node], val_df["label"].values, is_detector=is_det)
        calibrators[node] = cal
        val_cal[node] = apply_platt_calibrator(val_raw[node], cal)
        test_cal[node] = apply_platt_calibrator(test_raw[node], cal)

    val_mat = np.column_stack([val_cal[n] for n in active_nodes])
    test_mat = np.column_stack([test_cal[n] for n in active_nodes])

    weights = optimize_soft_voting_weights(val_mat, val_df["label"].values)
    weight_map = {n: round(float(w), 4) for n, w in zip(active_nodes, weights)}

    val_ens = val_mat @ weights
    test_ens = test_mat @ weights
    opt_thresh = find_optimal_threshold(val_ens, val_df["label"].values)

    print(f"\nLearned Soft-Voting Weights: {weight_map}")
    print(f"Optimal Decision Threshold  : {opt_thresh:.4f}\n")

    print("=== VALIDATION SET BENCHMARKS ===")
    for n in active_nodes:
        print_metrics(f"{n} (cal)", val_df["label"].values, val_cal[n], opt_thresh)
    print_metrics("ENSEMBLE (SOFT VOTE)", val_df["label"].values, val_ens, opt_thresh)

    print("\n=== LOCKED TEST SET BENCHMARKS ===")
    for n in active_nodes:
        print_metrics(f"{n} (cal)", test_df["label"].values, test_cal[n], opt_thresh)
    print_metrics("ENSEMBLE (SOFT VOTE)", test_df["label"].values, test_ens, opt_thresh)

    for split_name, base_df, raw_d, cal_d, ens_p in [
        ("val", val_df, val_raw, val_cal, val_ens),
        ("test", test_df, test_raw, test_cal, test_ens),
    ]:
        out = base_df[["image_path", "label"]].copy()
        for n in active_nodes:
            out[f"{n}_raw"] = np.round(raw_d[n], 6)
            out[f"{n}_cal"] = np.round(cal_d[n], 6)
        out["ensemble_prob"] = np.round(ens_p, 6)
        out["ensemble_pred"] = (ens_p >= opt_thresh).astype(int)
        disagree_df = compute_disagreement(cal_d, opt_thresh)
        out = pd.concat([out, disagree_df], axis=1)
        out_path = f"predictions/ensemble_{split_name}_preds.csv"
        out.to_csv(out_path, index=False)
        flagged = int(out["flag_radiologist_review"].sum())
        print(f"Saved {out_path} ({len(out)} rows | Flagged for Disagreement Review: {flagged})")

    os.makedirs("weights", exist_ok=True)
    config = {
        "active_nodes": active_nodes,
        "weights": weight_map,
        "threshold": opt_thresh,
        "calibrators": calibrators,
    }
    with open("weights/ensemble_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print("Saved calibration & voting config -> weights/ensemble_config.json")


if __name__ == "__main__":
    main()

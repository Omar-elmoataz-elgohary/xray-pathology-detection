import os
import torch
import pandas as pd
import numpy as np
import timm
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from dataset import XRayDataset


def evaluate_split(model, csv_path, output_csv, device, batch_size=16):
    ds = XRayDataset(csv_path, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    probs_list = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            with torch.amp.autocast("cuda"):
                logits = model(images).float()
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
            probs_list.extend(probs)

    probs_arr = np.array(probs_list)
    labels_arr = ds.df["label"].astype(int).values

    auroc = roc_auc_score(labels_arr, probs_arr)
    pr_auc = average_precision_score(labels_arr, probs_arr)

    preds_bin = (probs_arr >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels_arr, preds_bin, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out_df = pd.DataFrame({
        "image_path": ds.df["image_path"],
        "label": labels_arr,
        "convnext_prob": probs_arr,
    })
    out_df.to_csv(output_csv, index=False)

    print(f"\n=== Results for {csv_path} ===")
    print(f"Samples     : {len(out_df)} (Positives: {labels_arr.sum()}, Negatives: {(1 - labels_arr).sum()})")
    print(f"AUROC       : {auroc:.4f}")
    print(f"PR-AUC      : {pr_auc:.4f}")
    print(f"Sensitivity : {sensitivity:.4f} (threshold=0.50)")
    print(f"Specificity : {specificity:.4f} (threshold=0.50)")
    print(f"Saved CSV   : {output_csv}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = "weights/convnext_tiny_best.pth"

    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    evaluate_split(model, "splits/val.csv", "predictions/node2_val_preds.csv", device)
    evaluate_split(model, "splits/test.csv", "predictions/node2_test_preds.csv", device)


if __name__ == "__main__":
    main()

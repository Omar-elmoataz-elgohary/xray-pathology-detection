import os, torch, timm
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from dataset import XRayDataset

def evaluate_split(model, csv_path, output_csv, device, batch_size=16):
    ds = XRayDataset(csv_path, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    probs_list = []
    with torch.no_grad():
        for images, _ in loader:
            probs = torch.sigmoid(model(images.to(device)).float()).cpu().numpy().flatten()
            probs_list.extend(probs)
    probs_arr = np.array(probs_list)
    labels_arr = ds.df["label"].astype(int).values
    tn, fp, fn, tp = confusion_matrix(labels_arr, (probs_arr >= 0.5).astype(int), labels=[0, 1]).ravel()
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    pd.DataFrame({"image_path": ds.df["image_path"], "label": labels_arr, "densenet_prob": probs_arr}).to_csv(output_csv, index=False)
    print(f"{csv_path} -> AUROC: {roc_auc_score(labels_arr, probs_arr):.4f} | PR-AUC: {average_precision_score(labels_arr, probs_arr):.4f} | Sens: {tp/max(tp+fn,1):.4f} | Spec: {tn/max(tn+fp,1):.4f}", flush=True)

def main():
    device = torch.device("cpu")
    model = timm.create_model("densenet121", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load("weights/densenet121_best.pth", map_location="cpu", weights_only=True))
    model.to(device).eval()
    evaluate_split(model, "splits/val.csv", "predictions/node1_val_preds.csv", device)
    evaluate_split(model, "splits/test.csv", "predictions/node1_test_preds.csv", device)

if __name__ == "__main__":
    main()

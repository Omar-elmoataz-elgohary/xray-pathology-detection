import os
import torch
import timm
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from dataset import XRayDataset

def predict_split(model, csv_path, device):
    df = pd.read_csv(csv_path)
    ds = XRayDataset(csv_path, is_train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    probs = []
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(device)
            logits = model(imgs).squeeze(-1)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return pd.DataFrame({
        "image_path": df["image_path"],
        "label": df["label"],
        "densenet121_prob": probs,
    })

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = "weights/densenet121_baseline_best.pth"

    model = timm.create_model("densenet121", pretrained=False, num_classes=1)
    ckpt = torch.load(weights_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()

    os.makedirs("predictions", exist_ok=True)

    # 1. Export validation predictions
    val_df = predict_split(model, "splits/val.csv", device)
    val_df.to_csv("predictions/node1_val_preds.csv", index=False)
    print(f"[VAL]  Saved {len(val_df)} rows -> predictions/node1_val_preds.csv | AUROC: {roc_auc_score(val_df['label'], val_df['densenet121_prob']):.4f} | PR-AUC: {average_precision_score(val_df['label'], val_df['densenet121_prob']):.4f}")

    # 2. Export locked baseline test predictions
    test_df = predict_split(model, "splits/test.csv", device)
    test_df.to_csv("predictions/node1_test_preds.csv", index=False)
    print(f"[TEST] Saved {len(test_df)} rows -> predictions/node1_test_preds.csv | AUROC: {roc_auc_score(test_df['label'], test_df['densenet121_prob']):.4f} | PR-AUC: {average_precision_score(test_df['label'], test_df['densenet121_prob']):.4f}")

if __name__ == "__main__":
    main()

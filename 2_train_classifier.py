import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm
from sklearn.metrics import roc_auc_score, recall_score
from dataset import XRayDataset

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = XRayDataset("splits/train.csv", is_train=True)
    val_ds = XRayDataset("splits/val.csv", is_train=False)

    # Calculate positive class weight for class imbalance (Negatives / Positives)
    num_pos = (train_ds.df["label"] == 1).sum()
    num_neg = (train_ds.df["label"] == 0).sum()
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32).to(device)
    print(f"Using Weighted BCE pos_weight: {pos_weight.item():.2f}")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = timm.create_model(args.model_name, pretrained=True, num_classes=1)
    model.set_grad_checkpointing(True)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda")
    accum_steps = 2

    # Phase A: Freeze trunk for 3 warm-up epochs
    for name, param in model.named_parameters():
        if "head" not in name and "classifier" not in name and "fc" not in name:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    best_auroc = 0.0

    for epoch in range(args.epochs):
        # Phase B: Unfreeze full network at Epoch 3
        if epoch == 3:
            print("Unfreezing full backbone for Phase B...")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(args.epochs - 3))

        model.train()
        optimizer.zero_grad()

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels) / accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        if epoch >= 3:
            scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                with torch.amp.autocast("cuda"):
                    probs = torch.sigmoid(model(images).float()).cpu().numpy().flatten()
                val_preds.extend(probs)
                val_targets.extend(labels.numpy())

        auroc = roc_auc_score(val_targets, val_preds)
        recall = recall_score(val_targets, [1 if p >= 0.5 else 0 for p in val_preds])
        print(f"Epoch [{epoch+1}/{args.epochs}] - Val AUROC: {auroc:.4f} | Sensitivity: {recall:.4f}")

        if auroc > best_auroc:
            best_auroc = auroc
            os.makedirs("weights", exist_ok=True)
            torch.save(model.state_dict(), f"weights/{args.model_name}_best.pth")
            print(f"  -> Saved new best model: weights/{args.model_name}_best.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="densenet121")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train(args)

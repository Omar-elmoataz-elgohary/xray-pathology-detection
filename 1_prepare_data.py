import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/raw_metadata.csv")

# Audit: verify every image opens cleanly
valid_rows = []
for _, row in df.iterrows():
    try:
        with Image.open(row["image_path"]) as img:
            img.verify()
        valid_rows.append(row)
    except Exception as e:
        print(f"Skipping corrupt file: {row['image_path']} ({e})")

clean_df = pd.DataFrame(valid_rows)
print(f"\nValid images: {len(clean_df)}")
print("Class distribution (0 = Non-fractured, 1 = Fractured):")
print(clean_df["label"].value_counts())

# Patient-Level Split (70% Train / 15% Val / 15% Test)
gss_1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(gss_1.split(clean_df, clean_df["label"], groups=clean_df["patient_id"]))
train_df, temp_df = clean_df.iloc[train_idx], clean_df.iloc[temp_idx]

gss_2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_idx, test_idx = next(gss_2.split(temp_df, temp_df["label"], groups=temp_df["patient_id"]))
val_df, test_df = temp_df.iloc[val_idx], temp_df.iloc[test_idx]

os.makedirs("splits", exist_ok=True)
train_df.to_csv("splits/train.csv", index=False)
val_df.to_csv("splits/val.csv", index=False)
test_df.to_csv("splits/test.csv", index=False)
print(f"\nSplits saved! Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
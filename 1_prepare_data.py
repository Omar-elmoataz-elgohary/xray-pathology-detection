import os
import hashlib
import pandas as pd
from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit

# Strictly reject truncated JPEGs so no partially gray images enter training
ImageFile.LOAD_TRUNCATED_IMAGES = False

df = pd.read_csv("data/raw_metadata.csv")

valid_rows = []
for _, row in df.iterrows():
    try:
        with Image.open(row["image_path"]) as img:
            img.load()  # Forces full pixel decoding
        with open(row["image_path"], "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        row_dict = row.to_dict()
        row_dict["md5_hash"] = file_hash
        valid_rows.append(row_dict)
    except Exception:
        pass

clean_df = pd.DataFrame(valid_rows)
before_dedup = len(clean_df)
clean_df = clean_df.drop_duplicates(subset=["md5_hash"]).reset_index(drop=True)

print(f"Removed {len(df) - before_dedup} truncated/corrupt images.")
print(f"Removed {before_dedup - len(clean_df)} exact duplicate images.")
print(f"Clean unique dataset size: {len(clean_df)}")
print(clean_df["label"].value_counts())

# Group by md5_hash (70% Train / 15% Val / 15% Test)
gss_1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(gss_1.split(clean_df, clean_df["label"], groups=clean_df["md5_hash"]))
train_df, temp_df = clean_df.iloc[train_idx], clean_df.iloc[temp_idx]

gss_2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_idx, test_idx = next(gss_2.split(temp_df, temp_df["label"], groups=temp_df["md5_hash"]))
val_df, test_df = temp_df.iloc[val_idx], temp_df.iloc[test_idx]

os.makedirs("splits", exist_ok=True)
train_df.to_csv("splits/train.csv", index=False)
val_df.to_csv("splits/val.csv", index=False)
test_df.to_csv("splits/test.csv", index=False)
print(f"\nClean splits saved! Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
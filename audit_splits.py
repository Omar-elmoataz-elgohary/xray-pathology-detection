import os
import hashlib
import pandas as pd
from PIL import Image, ImageFile

# 1. Inspect FracAtlas dataset.csv columns to see if real patient IDs exist
for root, _, files in os.walk("data/fracatlas"):
    if "dataset.csv" in files:
        meta = pd.read_csv(os.path.join(root, "dataset.csv"))
        print("FracAtlas dataset.csv columns:", list(meta.columns))
        print(meta.head(3), "\n")
        break

tr = pd.read_csv("splits/train.csv")
va = pd.read_csv("splits/val.csv")
te = pd.read_csv("splits/test.csv")

# 2. Check exact path & group ID overlap across splits
print("--- 1. SPLIT OVERLAP CHECK ---")
print("Path overlap (Train & Val):", len(set(tr.image_path) & set(va.image_path)))
print("Path overlap (Train & Test):", len(set(tr.image_path) & set(te.image_path)))
print("Path overlap (Val & Test):", len(set(va.image_path) & set(te.image_path)))
print("Group ID overlap (Train & Val):", len(set(tr.patient_id) & set(va.patient_id)))
print("Group ID overlap (Train & Test):", len(set(tr.patient_id) & set(te.patient_id)))

# 3. Check for byte-identical duplicate images hiding under different filenames
def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

tr_hashes = set(tr.image_path.apply(file_md5))
va_hashes = set(va.image_path.apply(file_md5))
te_hashes = set(te.image_path.apply(file_md5))

print("\n--- 2. DUPLICATE FILE HASH CHECK ---")
print("Identical files (Train & Val):", len(tr_hashes & va_hashes))
print("Identical files (Train & Test):", len(tr_hashes & te_hashes))
print("Identical files (Val & Test):", len(va_hashes & te_hashes))

# 4. Strict pixel-decoding audit to catch truncated JPEGs
ImageFile.LOAD_TRUNCATED_IMAGES = False
print("\n--- 3. TRUNCATED / CORRUPT JPEG CHECK ---")
for name, df in [("Train", tr), ("Val", va), ("Test", te)]:
    bad = 0
    for p in df.image_path:
        try:
            with Image.open(p) as img:
                img.load()
        except Exception:
            bad += 1
    print(f"{name}: {bad} truncated/corrupt images out of {len(df)}")
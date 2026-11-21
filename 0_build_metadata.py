import os
import pandas as pd

base_dir = "data/fracatlas"

# 1. Locate dataset.csv if present (to extract patient/study IDs if available)
id_map = {}
for root, _, files in os.walk(base_dir):
    if "dataset.csv" in files:
        df_meta = pd.read_csv(os.path.join(root, "dataset.csv"))
        if "image_id" in df_meta.columns:
            group_col = "patient_id" if "patient_id" in df_meta.columns else "image_id"
            id_map = dict(zip(df_meta["image_id"], df_meta[group_col]))
        break

# 2. Walk folders to find Fractured (1) and Non_fractured (0) images
rows = []
for root, dirs, files in os.walk(base_dir):
    folder_name = os.path.basename(root)
    if folder_name in ("Non_fractured", "Fractured"):
        label_val = 1 if folder_name == "Fractured" else 0
        for fname in files:
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                full_path = os.path.join(root, fname).replace("\\", "/")
                rows.append({
                    "image_path": full_path,
                    "patient_id": id_map.get(fname, fname.split("_")[0]),
                    "label": label_val
                })

if not rows:
    raise FileNotFoundError("No images found! Check that the zip is extracted inside data/fracatlas/")

os.makedirs("data", exist_ok=True)
pd.DataFrame(rows).to_csv("data/raw_metadata.csv", index=False)
print(f"Success! Saved data/raw_metadata.csv with {len(rows)} total images.")
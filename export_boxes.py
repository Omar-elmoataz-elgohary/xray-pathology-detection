import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODEL = ROOT / "runs" / "detect" / "node3_yolo11s" / "weights" / "best.pt"
OUT_DIR = ROOT / "predictions"

JOBS = [
    ("val", OUT_DIR / "node3_val_boxes.csv"),
    ("test", OUT_DIR / "node3_yolo_boxes.csv"),
]


def main():
    OUT_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODEL))

    for split, out_path in JOBS:
        rows = []
        with open(ROOT / "splits" / f"{split}.csv", newline="", encoding="utf-8") as f:
            image_paths = [r["image_path"] for r in csv.DictReader(f)]

        for i in range(0, len(image_paths), 16):
            batch = image_paths[i:i + 16]
            files = [str(ROOT / p) for p in batch]
            results = model.predict(files, imgsz=512, conf=0.001, device=0, verbose=False)
            for rel_path, res in zip(batch, results):
                for box in res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    rows.append([rel_path, round(float(box.conf[0]), 6),
                                 round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "confidence", "x1", "y1", "x2", "y2"])
            w.writerows(rows)
        print(split, "->", out_path.name, "boxes:", len(rows))


if __name__ == "__main__":
    main()
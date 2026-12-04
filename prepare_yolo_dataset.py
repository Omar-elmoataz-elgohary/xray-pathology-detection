import csv
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parent
SPLITS_DIR = ROOT / "splits"
FRAC_DIR = ROOT / "data" / "fracatlas"
XML_DIR = FRAC_DIR / "Annotations" / "PASCAL VOC"
OUT_DIR = ROOT / "data" / "yolo_fracatlas"

SPLIT_NAMES = ["train", "val", "test"]


def voc_to_yolo_lines(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)
        xc = ((xmin + xmax) / 2) / w
        yc = ((ymin + ymax) / 2) / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    for split in SPLIT_NAMES:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    missing = []
    counts = {}

    for split in SPLIT_NAMES:
        csv_path = SPLITS_DIR / f"{split}.csv"
        n = 0
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                img_src = ROOT / row["image_path"]
                label = int(row["label"])
                stem = img_src.stem

                if not img_src.exists():
                    missing.append(str(img_src))
                    continue

                shutil.copy2(img_src, OUT_DIR / "images" / split / img_src.name)

                txt_path = OUT_DIR / "labels" / split / f"{stem}.txt"
                if label == 1:
                    xml_path = XML_DIR / f"{stem}.xml"
                    if xml_path.exists():
                        lines = voc_to_yolo_lines(xml_path)
                    else:
                        lines = []
                        missing.append(str(xml_path))
                    txt_path.write_text("\n".join(lines), encoding="utf-8")
                else:
                    txt_path.write_text("", encoding="utf-8")
                n += 1
        counts[split] = n

    yaml_text = (
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: fracture\n"
    )
    (OUT_DIR / "fracatlas_yolo.yaml").write_text(yaml_text, encoding="utf-8")

    print("Done. Images per split:", counts)
    print("Missing files:", len(missing))
    for m in missing[:10]:
        print("  missing:", m)


if __name__ == "__main__":
    main()
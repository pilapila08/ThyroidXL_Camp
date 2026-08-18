"""
将 TN5000 数据集转换为 train_cls.py 可用的 CSV 格式
===============================================
TN5000 结构: VOC 格式
  - JPEGImages/*.jpg   (5000 张)
  - Annotations/*.xml  (<name>0=benign, 1=malignant</name>)
  - ImageSets/Main/{train,val,test}.txt

输出: data/ptc_external.csv
  列: image, ptc, patient_id, source
  - image: 绝对路径
  - ptc: ptc / non_ptc_pathology  (malignant→ptc, benign→non_ptc_pathology)
  - patient_id: TN5000_{编号}
  - source: TN5000
"""

import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

# ── 路径配置 ──
TN5000_ROOT = Path(r"C:\Users\250030320\OneDrive - GE HealthCare\Desktop\ThyroidXL"
                   r"\28455641\TN5000_forReview\TN5000_forReview")
JPEG_DIR = TN5000_ROOT / "JPEGImages"
ANN_DIR = TN5000_ROOT / "Annotations"
IMGSET_DIR = TN5000_ROOT / "ImageSets" / "Main"
OUTPUT_CSV = Path(r"C:\Users\250030320\OneDrive - GE HealthCare\Desktop\ThyroidXL"
                  r"\ThyroidXL_Camp\src\data\ptc_external.csv")

# ── 标签映射 ──
LABEL_MAP = {"0": "non_ptc_pathology", "1": "ptc"}


def parse_annotation(xml_path):
    """从 VOC XML 中提取标签"""
    tree = ET.parse(xml_path)
    name = tree.find(".//object/name").text.strip()
    return LABEL_MAP.get(name, name)


def load_split(split_name):
    """读取 ImageSets 中的划分文件"""
    txt = IMGSET_DIR / f"{split_name}.txt"
    if not txt.exists():
        return set()
    ids = set()
    for line in txt.read_text().strip().splitlines():
        # VOC 格式: "000001 1" 或 "000001"
        img_id = line.strip().split()[0]
        ids.add(img_id)
    return ids


def main():
    rows = []
    train_ids = load_split("train")
    val_ids = load_split("val")
    test_ids = load_split("test")

    for xml_file in sorted(ANN_DIR.glob("*.xml")):
        stem = xml_file.stem  # e.g. "000001"
        jpg_path = JPEG_DIR / f"{stem}.jpg"

        if not jpg_path.exists():
            print(f"[WARN] missing image: {jpg_path}")
            continue

        label = parse_annotation(xml_file)

        # 确定划分
        if stem in train_ids:
            split = "train"
        elif stem in val_ids:
            split = "val"
        elif stem in test_ids:
            split = "test"
        else:
            split = "unspecified"

        rows.append({
            "image": str(jpg_path.resolve()),
            "ptc": label,
            "patient_id": f"TN5000_{stem}",
            "source": "TN5000",
            "split": split,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_CSV}")
    print(f"\nLabel distribution:")
    print(df["ptc"].value_counts())
    print(f"\nSplit distribution:")
    print(df["split"].value_counts())
    print(f"\nSample rows:")
    print(df.head())


if __name__ == "__main__":
    main()

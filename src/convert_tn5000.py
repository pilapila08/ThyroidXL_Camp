"""
将 TN5000 数据集转换为 train_cls.py 可用的 CSV 格式
===============================================
TN5000 结构: VOC 格式
  - JPEGImages/*.jpg   (5000 张)
  - Annotations/*.xml  (<name>0=benign, 1=malignant</name>)
  - ImageSets/Main/{train,val,test}.txt

输出: data/ptc_external.csv
  列: image, ptc, patient_id, source, split
  - image: 绝对路径
  - ptc: ptc / non_ptc_pathology  (malignant→ptc, benign→non_ptc_pathology)
  - patient_id: TN5000_{编号}
  - source: TN5000

用法:
  python convert_tn5000.py --root /path/to/tn5000 --out data/ptc_external.csv
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

# ── 标签映射 ──
LABEL_MAP = {"0": "non_ptc_pathology", "1": "ptc"}


def find_dir(root, name):
    """在 root 及其子目录中定位指定名称的目录（兼容多层嵌套解压）。"""
    root = Path(root)
    if (root / name).is_dir():
        return root / name
    for p in root.rglob(name):
        if p.is_dir():
            return p
    return None


def parse_annotation(xml_path):
    """从 VOC XML 中提取标签"""
    tree = ET.parse(xml_path)
    name = tree.find(".//object/name").text.strip()
    return LABEL_MAP.get(name, name)


def load_split(imgsets_dir, split_name):
    """读取 ImageSets 中的划分文件"""
    if imgsets_dir is None:
        return set()
    main = imgsets_dir / "Main"
    txt = (main / f"{split_name}.txt") if main.is_dir() else (imgsets_dir / f"{split_name}.txt")
    if not txt.exists():
        return set()
    ids = set()
    for line in txt.read_text().strip().splitlines():
        # VOC 格式: "000001 1" 或 "000001"
        ids.add(line.strip().split()[0])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="TN5000 解压目录")
    ap.add_argument("--out", default="data/ptc_external.csv")
    ap.add_argument("--keep", default=None,
                    help="只保留指定标签（逗号分隔），如 non_ptc_pathology；默认全部")
    args = ap.parse_args()

    jpeg_dir = find_dir(args.root, "JPEGImages")
    ann_dir = find_dir(args.root, "Annotations")
    imgsets_dir = find_dir(args.root, "ImageSets")
    if jpeg_dir is None or ann_dir is None:
        raise SystemExit(f"未找到 VOC 目录结构 (JPEGImages/Annotations)，请检查 --root={args.root}")

    train_ids = load_split(imgsets_dir, "train")
    val_ids = load_split(imgsets_dir, "val")
    test_ids = load_split(imgsets_dir, "test")

    rows = []
    for xml_file in sorted(ann_dir.glob("*.xml")):
        stem = xml_file.stem  # e.g. "000001"
        jpg_path = jpeg_dir / f"{stem}.jpg"

        if not jpg_path.exists():
            print(f"[WARN] missing image: {jpg_path}")
            continue

        label = parse_annotation(xml_file)

        # 确定划分（仅信息列，训练时全部作为外部数据使用）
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
    if args.keep:
        keep = {s.strip() for s in args.keep.split(",")}
        df = df[df["ptc"].isin(keep)].reset_index(drop=True)
        print(f"[keep] 只保留标签 {keep}: {len(df)} 行")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(f"\nLabel distribution:")
    print(df["ptc"].value_counts())
    print(f"\nSplit distribution:")
    print(df["split"].value_counts())
    print(f"\nSample rows:")
    print(df.head())


if __name__ == "__main__":
    main()

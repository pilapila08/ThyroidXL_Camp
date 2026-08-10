"""
将 ThyroidXL 的 id2info_eng.json + 图像/mask 目录 转换为训练脚本所需的 metadata.csv

用法:
    python prepare_metadata.py --root ../ThyroidXL --out_dir data

输出:
    data/train_metadata.csv  (训练集，每行一张图)
    data/test_metadata.csv   (测试集，每行一张图)

CSV 列:
    image, mask, patient_id, fnac, ptc, benign_malignant, ti_rads, age, gender
"""

import argparse
import json
import os

import pandas as pd


# ---- FNAC 映射: 原始值 -> 3 类分组 ----
# Bethesda I=1, II=2, III=3, IV=4, V=5, VI=6
# 任务 B 要求: II / III-IV / V-VI
def map_fnac_group(val):
    """FNAC 原始值 -> 3 类分组名"""
    if val is None:
        return None
    s = str(val).strip()
    if s in ("?", "", "nan", "NaN", "None"):
        return None
    try:
        v = int(float(s))
    except ValueError:
        return None
    if v == 2:
        return "Bethesda_II"
    elif v in (3, 4):
        return "Bethesda_III_IV"
    elif v in (5, 6):
        return "Bethesda_V_VI"
    else:
        # Bethesda I (v=1) 不在任务 B 的 3 类中
        return None


# ---- PTC 映射 ----
def map_ptc(histopathology):
    """组织病理学 -> ptc / non_ptc_pathology"""
    if histopathology is None:
        return None
    s = str(histopathology).strip()
    if s in ("", "nan", "NaN", "None", "null"):
        return None
    # 检查是否包含 "Papillary thyroid carcinoma" 或缩写 PTC
    low = s.lower()
    if "papillary" in low or "ptc" in low:
        return "ptc"
    else:
        return "non_ptc_pathology"


# ---- 良恶性映射 ----
def map_benign_malignant(conclusion):
    """conclusion: 1=malignant(histopathology), 2=malignant(FNAC), 3=benign(FNAC)"""
    if conclusion is None:
        return None
    try:
        v = int(conclusion)
    except (ValueError, TypeError):
        return None
    if v in (1, 2):
        return "malignant"
    elif v == 3:
        return "benign"
    return None


def build_metadata(id2info, split_dir, split_name):
    """为一组患者构建 metadata 行列表"""
    rows = []
    for patient_id, info in id2info.items():
        images = info.get("images", [])
        if not images:
            continue

        nodule = info.get("nodule_1") or {}
        tirads_raw = nodule.get("TIRADS")
        fnac_raw = nodule.get("FNAC")
        histopathology = nodule.get("Histopathology")
        conclusion = info.get("conclusion")
        age = info.get("age")
        gender = info.get("gender")

        # 任务标签
        fnac_group = map_fnac_group(fnac_raw)
        ptc_label = map_ptc(histopathology)
        bm_label = map_benign_malignant(conclusion)
        ti_rads = int(tirads_raw) if tirads_raw is not None and str(tirads_raw) not in ("", "?") else None

        for img_name in images:
            img_path = os.path.join(split_dir, "images", img_name)
            mask_name = img_name  # mask 文件名与 image 相同
            mask_path = os.path.join(split_dir, "masks", mask_name)

            # 只加入有对应 mask 的样本
            if not os.path.exists(mask_path):
                continue

            rows.append({
                "image": img_path,
                "mask": mask_path,
                "patient_id": patient_id,
                "fnac": fnac_group,
                "ptc": ptc_label,
                "benign_malignant": bm_label,
                "ti_rads": ti_rads,
                "age": age,
                "gender": gender,
            })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ThyroidXL 数据集根目录")
    ap.add_argument("--out_dir", default="data", help="输出 CSV 目录")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    meta_path = os.path.join(root, "stats", "id2info_eng.json")
    train_pat_path = os.path.join(root, "stats", "train_patients.txt")
    test_pat_path = os.path.join(root, "stats", "test_patients.txt")

    print(f"[1] 加载元数据: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        id2info = json.load(f)

    with open(train_pat_path, "r") as f:
        train_pats = [l.strip() for l in f if l.strip()]
    with open(test_pat_path, "r") as f:
        test_pats = [l.strip() for l in f if l.strip()]

    print(f"    总患者: {len(id2info)}  训练: {len(train_pats)}  测试: {len(test_pats)}")

    # 构建训练集/测试集的患者子集
    train_info = {pid: id2info[pid] for pid in train_pats if pid in id2info}
    test_info = {pid: id2info[pid] for pid in test_pats if pid in id2info}

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- 训练集 ----
    train_dir = os.path.join(root, "train")
    print(f"\n[2] 构建训练集 metadata (目录: {train_dir})")
    train_df = build_metadata(train_info, train_dir, "train")
    train_csv = os.path.join(args.out_dir, "train_metadata.csv")
    train_df.to_csv(train_csv, index=False)
    print(f"    训练集: {len(train_df)} 张图, {train_df['patient_id'].nunique()} 患者")
    print(f"    -> {train_csv}")

    # ---- 测试集 ----
    test_dir = os.path.join(root, "test")
    print(f"\n[3] 构建测试集 metadata (目录: {test_dir})")
    test_df = build_metadata(test_info, test_dir, "test")
    test_csv = os.path.join(args.out_dir, "test_metadata.csv")
    test_df.to_csv(test_csv, index=False)
    print(f"    测试集: {len(test_df)} 张图, {test_df['patient_id'].nunique()} 患者")
    print(f"    -> {test_csv}")

    # ---- 统计摘要 ----
    print(f"\n{'='*60}")
    print("标签分布摘要:")
    for df, name in [(train_df, "训练集"), (test_df, "测试集")]:
        print(f"\n  --- {name} ({len(df)} 样本) ---")
        for col in ["fnac", "ptc", "benign_malignant", "ti_rads"]:
            valid = df[col].dropna()
            print(f"  {col}: {len(valid)} 有效 / {len(df)-len(valid)} 缺失")
            if len(valid) > 0:
                vc = valid.value_counts().sort_index()
                for k, v in vc.items():
                    print(f"    {str(k):<20} {v:>6}  ({v/len(valid):.1%})")

    print(f"\n[完成] 下一步:")
    print(f"  1) 切分验证集: python split_dataset.py --csv {train_csv}")
    print(f"  2) 冒烟测试分割: python train_seg.py --limit 20 --epochs 2")
    print(f"  3) 冒烟测试分类: python train_cls.py --task_col benign_malignant --num_classes 2 --limit 40 --epochs 2")


if __name__ == "__main__":
    main()

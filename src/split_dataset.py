"""
ThyroidXL Summer Camp — 按患者(或病灶)划分训练/验证集

防止数据泄露：同一患者/病灶的多个超声图像必须落在同一集合，
绝不能一张进 train、另一张进 val。

用法:
    python split_dataset.py \
        --csv data/metadata.csv \
        --patient_col patient_id \
        --out_dir data/splits \
        --val_ratio 0.15

要求 metadata.csv 至少包含:
    image         图像相对/绝对路径
    patient_id    患者唯一标识（用于 group split）
    (其余列为各任务标签: fnac / ptc / benign_malignant / ti_rads ...)
"""

import argparse
import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="元数据 CSV 路径")
    ap.add_argument("--patient_col", default="patient_id")
    ap.add_argument("--out_dir", default="data/splits")
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    assert args.patient_col in df.columns, f"缺少列 {args.patient_col}"

    gss = GroupShuffleSplit(
        n_splits=1, test_size=args.val_ratio, random_state=args.seed
    )
    train_idx, val_idx = next(
        gss.split(df, groups=df[args.patient_col].values)
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    os.makedirs(args.out_dir, exist_ok=True)
    train_df.to_csv(os.path.join(args.out_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(args.out_dir, "val.csv"), index=False)

    n_pat_train = train_df[args.patient_col].nunique()
    n_pat_val = val_df[args.patient_col].nunique()
    print(f"[split] train 样本={len(train_df)} 患者={n_pat_train}")
    print(f"[split] val   样本={len(val_df)} 患者={n_pat_val}")
    print(f"[split] 写到 {args.out_dir}/train.csv, val.csv")


if __name__ == "__main__":
    main()

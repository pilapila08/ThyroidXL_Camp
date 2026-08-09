"""
ThyroidXL Summer Camp — Step 1: 数据探查脚本
================================================
拿到数据集后的第一件事，不是写模型，是搞清楚数据长什么样。

这个脚本做 4 件事：
  1. 扫描数据根目录，统计目录结构与文件类型分布
  2. 如果有元数据表(csv/xlsx/json)，打印所有列、类型、缺失率、标签分布
  3. 抽样读取若干图像/mask，报告尺寸、通道数、位深、mask 前景占比
  4. 统计"一个患者对应几张图" —— 这个数字决定了你们必须按患者切分验证集

用法：
    python inspect_data.py --root /path/to/ThyroidXL
    python inspect_data.py --root /path/to/ThyroidXL --meta /path/to/metadata.csv
    python inspect_data.py --root ... --meta ... --patient_col patient_id --sample 30

输出：终端打印 + 可选写入 report.txt
"""

import argparse
import os
import sys
import json
from collections import Counter, defaultdict


# ---------------------------------------------------------------- 目录扫描

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy",
           ".nii", ".gz", ".dcm", ".mha", ".nrrd"}


def scan_tree(root, max_depth=3):
    """打印目录树（限制深度），并统计各层文件数与扩展名分布。"""
    print(f"\n{'='*70}\n[1] 目录结构 (深度<={max_depth})\n{'='*70}")
    ext_counter = Counter()
    dir_file_count = defaultdict(int)

    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > max_depth:
            dirnames[:] = []          # 不再往下递归
            continue
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            ext_counter[ext] += 1
            dir_file_count[rel] += 1
        indent = "  " * depth
        print(f"{indent}{rel if rel != '.' else os.path.basename(root)}/  "
              f"[{len(filenames)} files, {len(dirnames)} dirs]")

    print(f"\n--- 扩展名分布 ---")
    for ext, n in ext_counter.most_common(20):
        flag = " <- 图像类" if ext in IMG_EXT else ""
        print(f"  {ext or '(无扩展名)':<12} {n:>8}{flag}")
    return ext_counter


# ---------------------------------------------------------------- 元数据分析

def analyse_meta(meta_path, patient_col=None, label_hint=None):
    """打印元数据表的列、缺失率、标签分布、患者-图像对应关系。"""
    import pandas as pd

    print(f"\n{'='*70}\n[2] 元数据分析: {meta_path}\n{'='*70}")
    ext = os.path.splitext(meta_path)[1].lower()
    if ext in (".csv", ".txt"):
        df = pd.read_csv(meta_path)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(meta_path)
    elif ext == ".json":
        df = pd.read_json(meta_path)
    else:
        print(f"  [!] 不认识的格式 {ext}，跳过")
        return None

    print(f"  形状: {df.shape[0]} 行 x {df.shape[1]} 列\n")
    print(f"  {'列名':<28}{'类型':<12}{'非空':<10}{'缺失率':<10}{'唯一值':<10}")
    print(f"  {'-'*70}")
    for c in df.columns:
        miss = df[c].isna().mean()
        print(f"  {str(c):<28}{str(df[c].dtype):<12}{df[c].notna().sum():<10}"
              f"{miss:>7.1%}   {df[c].nunique():<10}")

    # ---- 标签列分布：唯一值少于 20 的列都当候选标签列打印
    print(f"\n--- 候选标签列的取值分布 (nunique<=20) ---")
    for c in df.columns:
        nu = df[c].nunique(dropna=True)
        if 1 < nu <= 20:
            vc = df[c].value_counts(dropna=False)
            ratio = vc / vc.sum()
            imbalance = vc.max() / max(vc.min(), 1)
            print(f"\n  [{c}]  类别数={nu}  不平衡比(最多/最少)={imbalance:.1f}x")
            for k, v in vc.items():
                bar = "#" * int(ratio[k] * 40)
                print(f"    {str(k):<24}{v:>6}  {ratio[k]:>6.1%}  {bar}")
            if imbalance > 5:
                print(f"    [!] 严重不平衡 -> 训练必须用 class weight / 采样均衡，"
                      f"评测必须看 Macro F1 而非 Accuracy")

    # ---- 患者维度统计（决定切分方式）
    if patient_col and patient_col in df.columns:
        print(f"\n--- 患者维度统计 (列: {patient_col}) ---")
        per = df.groupby(patient_col).size()
        print(f"  患者总数        : {per.shape[0]}")
        print(f"  图像总数        : {len(df)}")
        print(f"  每患者图像数    : min={per.min()} median={per.median():.0f} "
              f"max={per.max()} mean={per.mean():.2f}")
        multi = (per > 1).sum()
        print(f"  多图患者数      : {multi} ({multi/per.shape[0]:.1%})")
        if multi > 0:
            print(f"  [!] 存在一患者多图 -> 验证集【必须】按患者分组切分，"
                  f"否则同一患者跨集导致数据泄露，验证分数虚高")
    elif patient_col:
        print(f"\n  [!] 未找到列 '{patient_col}'。请从上面列名中挑出患者/病灶 ID 列，"
              f"用 --patient_col 重新指定。")

    return df


# ---------------------------------------------------------------- 图像抽样

def sample_images(paths, tag="image", n=20, is_mask=False):
    """抽样读取图像，报告尺寸/通道/取值范围；mask 额外报告前景占比。"""
    import numpy as np
    print(f"\n{'='*70}\n[3] {tag} 抽样检查 (n={min(n, len(paths))})\n{'='*70}")
    if not paths:
        print("  (无样本)")
        return

    shapes, dtypes, fg_ratios, vmins, vmaxs, uniq_counts = [], [], [], [], [], []
    ok, fail = 0, 0
    step = max(1, len(paths) // n)
    for p in paths[::step][:n]:
        try:
            arr = _read_any(p)
        except Exception as e:
            fail += 1
            print(f"  [读取失败] {p}: {e}")
            continue
        ok += 1
        shapes.append(arr.shape)
        dtypes.append(str(arr.dtype))
        vmins.append(float(arr.min()))
        vmaxs.append(float(arr.max()))
        if is_mask:
            u = np.unique(arr)
            uniq_counts.append(len(u))
            fg = (arr > (arr.max() / 2 if arr.max() > 0 else 0.5)).mean()
            fg_ratios.append(float(fg))

    print(f"  成功 {ok} / 失败 {fail}")
    print(f"  尺寸分布 (top5): ")
    for s, c in Counter(shapes).most_common(5):
        print(f"    {str(s):<24} x{c}")
    print(f"  dtype: {dict(Counter(dtypes))}")
    if vmins:
        print(f"  取值范围: min∈[{min(vmins)}, {max(vmins)}]  "
              f"max∈[{min(vmaxs)}, {max(vmaxs)}]")
    if is_mask and fg_ratios:
        import statistics
        print(f"  mask 唯一值个数分布: {dict(Counter(uniq_counts))}  "
              f"(=2 表示标准二值图)")
        print(f"  前景占比: min={min(fg_ratios):.4f} "
              f"median={statistics.median(fg_ratios):.4f} "
              f"max={max(fg_ratios):.4f}")
        med = statistics.median(fg_ratios)
        if med < 0.05:
            print(f"  [!] 前景占比中位数 {med:.2%} 很小 -> 前景/背景极不平衡，"
                  f"用 DiceCE / DiceFocal loss，不要用纯 BCE")
        empty = sum(1 for r in fg_ratios if r == 0)
        if empty:
            print(f"  [!] 有 {empty} 张全黑 mask（空标注），训练前需确认是否剔除")


def _read_any(path):
    """通用图像读取：npy / 常见图片 / nifti。返回 numpy 数组。"""
    import numpy as np
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path)
    if ext in (".nii", ".gz", ".mha", ".nrrd", ".dcm"):
        import SimpleITK as sitk       # pip install SimpleITK
        return sitk.GetArrayFromImage(sitk.ReadImage(path))
    from PIL import Image
    return np.array(Image.open(path))


def collect_paths(root, keywords, limit=5000):
    """按关键字在路径中筛选图像文件（如 'mask'/'label' 找标注）。"""
    out = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if os.path.splitext(f)[1].lower() not in IMG_EXT:
                continue
            full = os.path.join(dirpath, f)
            low = full.lower()
            if keywords is None:
                out.append(full)
            elif any(k in low for k in keywords):
                out.append(full)
            if len(out) >= limit:
                return out
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据集根目录")
    ap.add_argument("--meta", default=None, help="元数据表 csv/xlsx/json")
    ap.add_argument("--patient_col", default="patient_id")
    ap.add_argument("--sample", type=int, default=20, help="抽样图像数")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--out", default=None, help="同时写入文本报告")
    args = ap.parse_args()

    if args.out:
        # 简单双写：同时输出到终端和文件
        class Tee:
            def __init__(self, *fs): self.fs = fs
            def write(self, s):
                for f in self.fs: f.write(s)
            def flush(self):
                for f in self.fs: f.flush()
        fh = open(args.out, "w", encoding="utf-8")
        sys.stdout = Tee(sys.__stdout__, fh)

    print(f"数据根目录: {os.path.abspath(args.root)}")
    scan_tree(args.root, args.depth)

    if args.meta:
        analyse_meta(args.meta, args.patient_col)

    mask_paths = collect_paths(args.root, ["mask", "label", "seg", "gt", "annot"])
    all_paths = collect_paths(args.root, None)
    mask_set = set(mask_paths)
    img_paths = [p for p in all_paths if p not in mask_set]

    sample_images(img_paths, "原图 image", args.sample, is_mask=False)
    sample_images(mask_paths, "标注 mask", args.sample, is_mask=True)

    print(f"\n{'='*70}\n[4] 下一步建议\n{'='*70}")
    print("  1) 确认患者 ID 列名，填进 split_dataset.py 的 --patient_col")
    print("  2) 把 image / mask / 各任务标签整理成一张 metadata.csv")
    print("  3) 运行 split_dataset.py 生成 train.csv / val.csv（按患者分组）")
    print("  4) 用 --limit 20 跑一次冒烟测试，确认 pipeline 通了再开正式训练")


if __name__ == "__main__":
    main()

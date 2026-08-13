"""
任务 B/C/D/E：分类 (ResNet/EfficientNet/ConvNeXt) —— 可直接跑的训练脚本
==========================================================================
覆盖：FNAC(3类) / PTC(2类) / 良恶性(2类) / TI-RADS(5类)

相比第一版模板的关键修正与升级：
  [修正1] torchvision 新版 weights= API（pretrained= 已弃用，新版直接报错）
  [修正2] 训练集加数据增强（原版训练/验证用同一套变换，等于没增强）
  [修正3] 类别不平衡处理：class-weighted CE + 可选均衡采样
          FNAC/TI-RADS 少数类占比可能不到 5%，不处理 Macro F1 会直接崩
  [升级 ] AMP、CosineLR、按 Macro F1 早停并保存每折最佳权重、
          水平翻转 TTA、输出 OOF 预测与逐类 F1/混淆矩阵、
          --limit 冒烟测试、--eval_ckpt 测试集评估（支持多折集成）

用法：
  # 冒烟测试
  python train_cls.py --task_col benign_malignant --num_classes 2 --limit 40 --epochs 2

  # 正式训练（分组五折）
  python train_cls.py --task_col fnac --num_classes 3 --arch resnet50 --epochs 30

  # 测试集评估（多折集成，逗号分隔权重）
  python train_cls.py --task_col fnac --num_classes 3 --test_csv data/test.csv \
      --eval_ckpt checkpoints/cls/fnac/fold0_best.pt,checkpoints/cls/fnac/fold1_best.pt
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix, classification_report

from metrics import cls_metrics, mean_of_dicts


# ============================================================ Mixup

class Mixup:
    """Mixup 正则化：随机混合两张图的像素和标签，提升泛化能力。
    论文：Zhang et al. "mixup: Beyond Empirical Risk Minimization" ICLR 2018
    在不平衡数据上特别有效，防止模型过拟合多数类。
    """
    def __init__(self, alpha=0.3):
        self.dist = torch.distributions.Beta(alpha, alpha)

    def __call__(self, x, y, num_classes):
        lam = self.dist.sample().item()
        idx = torch.randperm(x.size(0), device=x.device)
        mixed_x = lam * x + (1 - lam) * x[idx]
        # 返回混合后的输入和两个 (label, weight) 对
        return mixed_x, y, y[idx], lam


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================ 数据

def read_image(path):
    """通用读图 -> uint8 RGB (H,W,3)。超声是单通道，复制成 3 通道以复用 ImageNet 权重。"""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        from PIL import Image
        arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def build_tf(img_size, train):
    if train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0),
                                         ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.3),       # 超声无自然方向
            transforms.RandomRotation(20),              # 加大旋转范围
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),  # 模拟不同清晰度
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),  # 加大擦除概率
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ClsDataset(Dataset):
    def __init__(self, df, image_col, task_col, class_to_idx, img_size, train):
        self.df = df.reset_index(drop=True)
        self.image_col = image_col
        self.task_col = task_col
        self.c2i = class_to_idx
        self.tf = build_tf(img_size, train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = read_image(row[self.image_col])
        x = self.tf(img)
        y = self.c2i[row[self.task_col]]
        return x, y


# ============================================================ 模型

def build_model(arch, num_classes, pretrained, device):
    """torchvision 新旧 API 兼容。"""
    def _get(name, weights_enum_name):
        fn = getattr(models, name)
        try:
            enum = getattr(models, weights_enum_name)
            w = enum.DEFAULT if pretrained else None
            return fn(weights=w)
        except (AttributeError, TypeError):
            return fn(pretrained=pretrained)   # 老版本 torchvision

    if arch == "resnet50":
        m = _get("resnet50", "ResNet50_Weights")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet34":
        m = _get("resnet34", "ResNet34_Weights")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = _get("efficientnet_b0", "EfficientNet_B0_Weights")
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b3":
        m = _get("efficientnet_b3", "EfficientNet_B3_Weights")
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "convnext_tiny":
        m = _get("convnext_tiny", "ConvNeXt_Tiny_Weights")
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"未知 arch: {arch}")
    return m.to(device)


# ============================================================ 不平衡处理

def class_weights_from(labels, num_classes, device):
    """逆频率类别权重，喂给 CrossEntropyLoss。少数类被放大，防止模型全预测多数类。"""
    cnt = np.bincount(labels, minlength=num_classes).astype(np.float64)
    cnt[cnt == 0] = 1.0
    w = cnt.sum() / (num_classes * cnt)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def balanced_sampler(labels, num_classes):
    cnt = np.bincount(labels, minlength=num_classes).astype(np.float64)
    cnt[cnt == 0] = 1.0
    per_sample = (1.0 / cnt)[labels]
    return WeightedRandomSampler(torch.as_tensor(per_sample, dtype=torch.double),
                                 num_samples=len(labels), replacement=True)


# ============================================================ 推理

@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logit = model(x)
            if tta:
                logit = (logit + model(torch.flip(x, [-1]))) / 2
        P.append(torch.softmax(logit.float(), 1).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P, 0), np.concatenate(Y, 0)


# ============================================================ 单折训练

def train_fold(tr_df, va_df, args, class_to_idx, device, fold, ckpt_dir):
    nc = args.num_classes
    tr_ds = ClsDataset(tr_df, args.image_col, args.task_col, class_to_idx,
                       args.img_size, train=True)
    va_ds = ClsDataset(va_df, args.image_col, args.task_col, class_to_idx,
                       args.img_size, train=False)

    tr_labels = np.array([class_to_idx[v] for v in tr_df[args.task_col]])
    if args.balanced_sampler:
        tr_dl = DataLoader(tr_ds, batch_size=args.batch_size,
                           sampler=balanced_sampler(tr_labels, nc),
                           num_workers=args.num_workers, pin_memory=True, drop_last=True)
    else:
        tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size,
                       num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.arch, nc, args.pretrained, device)
    w = class_weights_from(tr_labels, nc, device) if args.class_weight else None
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing,
                                  reduction="none")  # reduction=none 用于 Mixup
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # Mixup 初始化
    mixup = Mixup(alpha=args.mixup_alpha) if args.mixup_alpha > 0 else None
    if mixup:
        print(f"  [Mixup] alpha={args.mixup_alpha}")

    best_f1, best_ep, bad = -1.0, 0, 0
    best_path = os.path.join(ckpt_dir, f"fold{fold}_best.pt")

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                if mixup:
                    mixed_x, y_a, y_b, lam = mixup(x, y, nc)
                    out = model(mixed_x)
                    loss = lam * loss_fn(out, y_a) + (1 - lam) * loss_fn(out, y_b)
                    loss = loss.mean()
                else:
                    loss = loss_fn(model(x), y).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)  # 梯度裁剪
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        sched.step()

        probs, yt = predict_probs(model, va_dl, device)
        yp = probs.argmax(1)
        f1 = f1_score(yt, yp, average="macro", zero_division=0)
        print(f"  fold{fold} ep{ep:03d} | loss {tot/max(nb,1):.4f} | "
              f"macroF1 {f1:.4f} | {time.time()-t0:.0f}s")

        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  fold{fold} [early stop] @ep{ep}")
                break

    # 用最佳权重 + TTA 出该折的最终验证预测（用于 OOF 汇总）
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    probs, yt = predict_probs(model, va_dl, device, tta=args.tta)
    m = cls_metrics(yt, probs.argmax(1))
    print(f"  fold{fold} 最佳 macroF1={best_f1:.4f} @ep{best_ep} | "
          f"TTA后 {m}")
    return m, probs, yt, va_df.index.values


# ============================================================ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="data/splits/train.csv")
    ap.add_argument("--test_csv", default=None)
    ap.add_argument("--image_col", default="image")
    ap.add_argument("--patient_col", default="patient_id")
    ap.add_argument("--task_col", required=True,
                    help="标签列名: fnac / ptc / benign_malignant / ti_rads")
    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--arch", default="resnet50",
                    choices=["resnet34", "resnet50", "efficientnet_b0",
                             "efficientnet_b3", "convnext_tiny"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--class_weight", type=int, default=1)
    ap.add_argument("--balanced_sampler", type=int, default=0)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval_ckpt", default=None, help="逗号分隔的权重，多折集成")
    ap.add_argument("--ckpt_root", default="checkpoints/cls")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mixup_alpha", type=float, default=0.3,
                    help="Mixup Beta 分布参数，0=关闭，>0 启用正则化")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(args.ckpt_root, args.task_col)
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"[env] device={device} task={args.task_col} K={args.num_classes} "
          f"arch={args.arch}")

    # ---------------- 纯评估模式 ----------------
    if args.eval_ckpt:
        assert args.test_csv, "--eval_ckpt 需配合 --test_csv"
        te_df = pd.read_csv(args.test_csv)
        classes = json.load(open(os.path.join(ckpt_dir, "classes.json"),
                                 encoding="utf-8"))
        c2i = {c: i for i, c in enumerate(classes)}
        ds = ClsDataset(te_df, args.image_col, args.task_col, c2i,
                        args.img_size, train=False)
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)

        acc_probs, yt = None, None
        for ck in args.eval_ckpt.split(","):
            model = build_model(args.arch, args.num_classes, False, device)
            model.load_state_dict(torch.load(ck.strip(), map_location=device, weights_only=True))
            p, yt = predict_probs(model, dl, device, tta=args.tta)
            acc_probs = p if acc_probs is None else acc_probs + p
        yp = (acc_probs / len(args.eval_ckpt.split(","))).argmax(1)

        print(f"\n=== 官方测试集结果 [{args.task_col}] ===")
        print(json.dumps(cls_metrics(yt, yp), indent=2))
        print("\n逐类报告:")
        print(classification_report(yt, yp, target_names=[str(c) for c in classes],
                                    zero_division=0, digits=4))
        print("混淆矩阵 (行=真值, 列=预测):")
        print(confusion_matrix(yt, yp))
        return

    # ---------------- 训练 ----------------
    df = pd.read_csv(args.train_csv)
    df = df[df[args.task_col].notna()].reset_index(drop=True)   # 丢掉该任务无标签的样本
    if args.limit:
        df = df.head(args.limit)
        print(f"[smoke] 冒烟模式: n={len(df)}")

    classes = sorted(df[args.task_col].unique().tolist())
    assert len(classes) == args.num_classes, \
        f"实际类别 {classes}（{len(classes)}类）与 --num_classes {args.num_classes} 不符"
    c2i = {c: i for i, c in enumerate(classes)}
    classes_path = os.path.join(ckpt_dir, "classes.json")
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False)

    y_all = np.array([c2i[v] for v in df[args.task_col]])
    g_all = df[args.patient_col].values
    print(f"[data] n={len(df)} 类别={classes} 分布={np.bincount(y_all).tolist()}")

    # StratifiedGroupKFold：同时保证「同患者不跨折」+「每折类别分布一致」
    try:
        splitter = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True,
                                        random_state=args.seed)
        folds = list(splitter.split(df, y_all, groups=g_all))
    except Exception as e:
        from sklearn.model_selection import GroupKFold
        print(f"[warn] StratifiedGroupKFold 不可用({e})，退回 GroupKFold")
        folds = list(GroupKFold(n_splits=args.n_folds).split(df, y_all, groups=g_all))

    fold_ms, oof_pred, oof_true = [], np.zeros(len(df), dtype=int), y_all.copy()
    for k, (tr_i, va_i) in enumerate(folds):
        print(f"\n--- fold {k} | train={len(tr_i)} val={len(va_i)} ---")
        m, probs, yt, idx = train_fold(df.iloc[tr_i], df.iloc[va_i], args,
                                       c2i, device, k, ckpt_dir)
        fold_ms.append(m)
        oof_pred[va_i] = probs.argmax(1)

    print(f"\n{'='*60}\n=== {args.n_folds} 折 CV 均值 ===")
    print(json.dumps(mean_of_dicts(fold_ms), indent=2))
    print(f"\n=== OOF 整体（更可信的单一数字）===")
    print(json.dumps(cls_metrics(oof_true, oof_pred), indent=2))
    print("\n逐类报告:")
    print(classification_report(oof_true, oof_pred,
                                target_names=[str(c) for c in classes],
                                zero_division=0, digits=4))
    print("混淆矩阵 (行=真值, 列=预测):")
    print(confusion_matrix(oof_true, oof_pred))

    out = df.copy()
    out["_oof_pred"] = [classes[i] for i in oof_pred]
    out.to_csv(os.path.join(ckpt_dir, "oof_predictions.csv"), index=False)
    print(f"\n[saved] {ckpt_dir}/oof_predictions.csv  (拿去做错例分析)")


if __name__ == "__main__":
    main()

"""
任务 A：甲状腺结节分割 —— 可直接跑的训练脚本 v3
=========================================================
支持两套后端：
  1) MONAI 原生（unet / segresnet / unetpp）—— 从头训练，单通道输入
  2) segmentation-models-pytorch（smp_unet / smp_fpn / smp_deeplabv3p）
     —— ImageNet 预训练 encoder，3 通道输入，小数据集效果显著更好

改进点（v3 — 突破 0.90 Dice）：
  - img_size=512（更高分辨率，保留边界细节）
  - efficientnet-b3 encoder（ImageNet 81.6%）
  - DiceFocal Loss（关注难样本）
  - 梯度累积（batch=4 × accum=2 = 有效 batch=8）
  - 多尺度 TTA（0.75x + 1.0x + 1.25x × 翻转 = 6 次平均）
  - EMA 指数滑动平均
  - Cosine warmup（前 5 轮线性预热）
  - 上下翻转增强

用法：
  # 冒烟测试
  python train_seg.py --limit 20 --epochs 2 --num_workers 0

  # 正式训练
  python train_seg.py --epochs 80 --num_workers 4

  # 测试集评估
  python train_seg.py --eval_ckpt checkpoints/seg/best.pt --test_csv data/test.csv

CSV 需含两列：image(原图路径)、mask(标注路径)
"""

import argparse
import csv
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from monai.data import Dataset as MonaiDataset
from monai.networks.nets import UNet, SegResNet, BasicUNetPlusPlus
from monai.losses import DiceCELoss, DiceFocalLoss
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd, Resized,
    RandFlipd, RandRotated, RandZoomd, RandGaussianNoised,
    RandAdjustContrastd, RandGaussianSmoothd, Lambdad, EnsureTyped,
    RepeatChanneld,
)

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False

from metrics import seg_metrics, mean_of_dicts


# ============================================================ 变换

def _first_channel(x):
    """有些 mask 存成 RGB 三通道，只取第一个通道。"""
    return x[:1] if x.shape[0] > 1 else x


def _binarize(x):
    """mask 二值化：>0.5 -> 1。兼容 numpy 与 torch。"""
    if isinstance(x, np.ndarray):
        return (x > 0.5).astype(np.float32)
    return (x > 0.5).float()


SMP_ARCHS = {"smp_unet", "smp_fpn", "smp_deeplabv3p"}


def build_transforms(img_size, train=True, use_smp=False):
    K = ["image", "mask"]
    common_head = [
        LoadImaged(keys=K, image_only=True),
        EnsureChannelFirstd(keys=K),
        Lambdad(keys=K, func=_first_channel),
        ScaleIntensityd(keys=["image"]),                 # 归一到 [0,1]
        ScaleIntensityd(keys=["mask"]),
    ]

    # SMP 预训练 encoder 需要 3 通道 RGB 输入
    if use_smp:
        common_head.append(RepeatChanneld(keys=["image"], repeats=3))

    common_head += [
        Resized(keys=["image"], spatial_size=(img_size, img_size), mode="bilinear"),
        Resized(keys=["mask"], spatial_size=(img_size, img_size), mode="nearest"),
    ]

    aug = []
    if train:
        aug = [
            RandFlipd(keys=K, spatial_axis=1, prob=0.5),                 # 左右翻转
            RandFlipd(keys=K, spatial_axis=0, prob=0.3),                 # 上下翻转
            RandRotated(keys=K, range_x=0.26, prob=0.5,
                        mode=["bilinear", "nearest"], padding_mode="zeros"),
            RandZoomd(keys=K, min_zoom=0.85, max_zoom=1.15, prob=0.3,
                      mode=["area", "nearest"]),
            RandGaussianNoised(keys=["image"], prob=0.25, std=0.03),
            RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5)),
            RandGaussianSmoothd(keys=["image"], prob=0.2,
                                sigma_x=(0.3, 1.0), sigma_y=(0.3, 1.0)),
        ]

    tail = [
        Lambdad(keys=["mask"], func=_binarize),
        EnsureTyped(keys=K, dtype=torch.float32),
    ]
    return Compose(common_head + aug + tail)


def make_data_list(df, image_col="image", mask_col="mask"):
    return [{"image": r[image_col], "mask": r[mask_col]}
            for _, r in df.iterrows()]


# ============================================================ 模型

def _is_smp(arch):
    return arch in SMP_ARCHS


def build_model(arch, device, encoder="efficientnet-b3", encoder_weights="imagenet"):
    """构建分割模型。MONAI 系列从头训练；SMP 系列用 ImageNet 预训练 encoder。"""
    if arch == "unet":
        m = UNet(spatial_dims=2, in_channels=1, out_channels=1,
                 channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
                 num_res_units=2, dropout=0.1)
    elif arch == "segresnet":
        m = SegResNet(spatial_dims=2, in_channels=1, out_channels=1,
                      init_filters=32, blocks_down=(1, 2, 2, 4),
                      blocks_up=(1, 1, 1), dropout_prob=0.1)
    elif arch == "unetpp":
        m = BasicUNetPlusPlus(spatial_dims=2, in_channels=1, out_channels=1,
                              features=(32, 32, 64, 128, 256, 32))
    elif _is_smp(arch):
        if not SMP_AVAILABLE:
            raise ImportError("需要安装 segmentation-models-pytorch: pip install segmentation-models-pytorch")
        smp_map = {
            "smp_unet": smp.Unet,
            "smp_fpn": smp.FPN,
            "smp_deeplabv3p": smp.DeepLabV3Plus,
        }
        m = smp_map[arch](
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,
        )
        print(f"[model] SMP {arch} encoder={encoder} weights={encoder_weights}")
    else:
        raise ValueError(f"未知 arch: {arch}")
    return m.to(device)


def forward_logits(model, x, arch):
    """UNet++ 返回 list（深监督），取最后一个输出。"""
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[-1]
    return out


# ============================================================ 评估（多尺度 TTA）

@torch.no_grad()
def predict_prob(model, x, arch):
    """单次前向 + sigmoid，返回概率图。"""
    return torch.sigmoid(forward_logits(model, x, arch))


@torch.no_grad()
def evaluate(model, loader, device, arch, thresh=0.5, tta=False,
             tta_scales=(1.0,), tta_flip=True):
    """
    评估分割模型。
    tta=True 时启用多尺度 TTA：
      - 每个 scale 做原图 + 水平翻转 = 2 次推理
      - 所有预测平均后取最终概率
      - 默认 scales=[0.75, 1.0, 1.25] → 共 6 次推理/张图
    """
    model.eval()
    outs = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].numpy().astype(bool)
        B, C, H, W = x.shape

        if tta and len(tta_scales) > 0:
            prob_accum = torch.zeros(B, 1, H, W, device=device)
            n_avg = 0
            for sc in tta_scales:
                if sc == 1.0:
                    x_sc = x
                else:
                    new_h, new_w = int(H * sc), int(W * sc)
                    x_sc = F.interpolate(x, size=(new_h, new_w), mode="bilinear",
                                         align_corners=False)
                p = predict_prob(model, x_sc, arch)
                if sc != 1.0:
                    p = F.interpolate(p, size=(H, W), mode="bilinear",
                                      align_corners=False)
                prob_accum += p
                n_avg += 1

                if tta_flip:
                    p_f = predict_prob(model, torch.flip(x_sc, [-1]), arch)
                    p_f = torch.flip(p_f, [-1])
                    if sc != 1.0:
                        p_f = F.interpolate(p_f, size=(H, W), mode="bilinear",
                                            align_corners=False)
                    prob_accum += p_f
                    n_avg += 1

            prob = prob_accum / n_avg
        else:
            prob = predict_prob(model, x, arch)

        p = (prob > thresh).cpu().numpy().astype(bool)
        for j in range(p.shape[0]):
            outs.append(seg_metrics(p[j, 0], y[j, 0]))
    return mean_of_dicts(outs)


@torch.no_grad()
def search_threshold(model, loader, device, arch,
                     grid=(0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)):
    """在验证集上搜最佳二值化阈值。"""
    model.eval()
    probs, gts = [], []
    for batch in loader:
        x = batch["image"].to(device)
        probs.append(predict_prob(model, x, arch).cpu().numpy())
        gts.append(batch["mask"].numpy().astype(bool))
    probs = np.concatenate(probs, 0)
    gts = np.concatenate(gts, 0)

    best_t, best_d = 0.5, -1.0
    for t in grid:
        pred = probs > t
        d = np.mean([seg_metrics(pred[i, 0], gts[i, 0])["dice"]
                     for i in range(pred.shape[0])])
        print(f"    thresh={t:.2f}  dice={d:.4f}")
        if d > best_d:
            best_t, best_d = t, d
    return best_t, best_d


# ============================================================ 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="data/splits/train.csv")
    ap.add_argument("--val_csv", default="data/splits/val.csv")
    ap.add_argument("--test_csv", default=None)
    ap.add_argument("--image_col", default="image")
    ap.add_argument("--mask_col", default="mask")
    ap.add_argument("--arch", default="smp_unet",
                    choices=["unet", "segresnet", "unetpp",
                             "smp_unet", "smp_fpn", "smp_deeplabv3p"])
    ap.add_argument("--encoder", default="efficientnet-b3",
                    help="SMP encoder 名称 (仅 SMP arch 有效)")
    ap.add_argument("--encoder_weights", default="imagenet",
                    choices=["imagenet", "none"])
    ap.add_argument("--loss", default="dicefocal", choices=["dicece", "dicefocal"])
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2,
                    help="梯度累积步数，有效 batch = batch_size × grad_accum")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--warmup_epochs", type=int, default=5,
                    help="学习率线性预热轮数")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--ckpt_dir", default="checkpoints/seg")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval_ckpt", default=None)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--resume", default=None,
                    help="断点续训: 权重路径 (如 checkpoints/seg/best.pt)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_smp = _is_smp(args.arch)
    weights = args.encoder_weights if args.encoder_weights != "none" else None
    eff_bs = args.batch_size * args.grad_accum
    print(f"[env] device={device} arch={args.arch} img_size={args.img_size}"
          + (f" encoder={args.encoder} weights={weights}" if use_smp else ""))
    print(f"[train] batch_size={args.batch_size} × grad_accum={args.grad_accum}"
          f" = effective {eff_bs}")
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ---------------- 纯评估模式 ----------------
    if args.eval_ckpt:
        assert args.test_csv, "--eval_ckpt 需配合 --test_csv"
        df = pd.read_csv(args.test_csv)
        ds = MonaiDataset(make_data_list(df, args.image_col, args.mask_col),
                          build_transforms(args.img_size, train=False, use_smp=use_smp))
        dl = DataLoader(ds, batch_size=args.batch_size,
                        num_workers=args.num_workers)
        model = build_model(args.arch, device, args.encoder, weights)
        model.load_state_dict(torch.load(args.eval_ckpt, map_location=device, weights_only=True))
        tta_scales = (0.75, 1.0, 1.25) if args.tta else (1.0,)
        m = evaluate(model, dl, device, args.arch, args.thresh,
                     tta=args.tta, tta_scales=tta_scales)
        print(f"\n=== 官方测试集结果 (thresh={args.thresh}, tta={args.tta}) ===")
        print(f"  Dice = {m['dice']:.4f}")
        print(f"  IoU  = {m['iou']:.4f}")
        print(f"  HD95 = {m['hd95']:.2f} px")
        return

    # ---------------- 数据 ----------------
    tr_df = pd.read_csv(args.train_csv)
    va_df = pd.read_csv(args.val_csv)
    if args.limit:
        tr_df, va_df = tr_df.head(args.limit), va_df.head(max(4, args.limit // 4))
        print(f"[smoke] 冒烟模式: train={len(tr_df)} val={len(va_df)}")

    tr_ds = MonaiDataset(make_data_list(tr_df, args.image_col, args.mask_col),
                         build_transforms(args.img_size, train=True, use_smp=use_smp))
    va_ds = MonaiDataset(make_data_list(va_df, args.image_col, args.mask_col),
                         build_transforms(args.img_size, train=False, use_smp=use_smp))
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch_size,
                       num_workers=args.num_workers, pin_memory=True)
    print(f"[data] train={len(tr_ds)} val={len(va_ds)}")

    # ---------------- 模型 / 损失 / 优化器 ----------------
    model = build_model(args.arch, device, args.encoder, weights)
    loss_fn = (DiceCELoss(sigmoid=True) if args.loss == "dicece"
               else DiceFocalLoss(sigmoid=True, gamma=2.0))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    # ---- Cosine warmup：前 N 轮线性升温，之后余弦衰减 ----
    def lr_lambda(step):
        warmup_steps = args.warmup_epochs * len(tr_dl)
        total_steps = args.epochs * len(tr_dl)
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    # 用 step-level scheduler 替代 epoch-level，更精细控制
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    # ---- EMA ----
    ema_model = None
    if args.ema_decay > 0 and device == "cuda":
        from torch.optim.swa_utils import AveragedModel
        ema_model = AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema_decay))
        print(f"[EMA] enabled, decay={args.ema_decay}")

    log_path = os.path.join(args.ckpt_dir, "train_log.csv")

    best_dice, best_ep, bad = -1.0, 0, 0
    start_ep = 1

    # ---- 断点续训 ----
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt)
        # 从 log 推断已训轮数和最佳 dice
        if os.path.exists(log_path):
            import csv as _csv
            with open(log_path, "r", encoding="utf-8") as f:
                rows = list(_csv.reader(f))
            if len(rows) > 1:
                last = rows[-1]
                start_ep = int(last[0]) + 1
                best_dice = float(last[2])
                best_ep = int(last[0])
                print(f"[resume] 从 epoch {start_ep} 续训, 历史 best_dice={best_dice:.4f} @ ep{best_ep}")

    if start_ep == 1:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_dice",
                                    "val_iou", "val_hd95", "lr", "sec"])

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(tr_dl):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                loss = loss_fn(forward_logits(model, x, args.arch), y) / args.grad_accum
            scaler.scale(loss).backward()

            # 每 grad_accum 步更新一次权重
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(tr_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if ema_model is not None:
                    ema_model.update_parameters(model)

            tot += loss.item() * args.grad_accum; nb += 1

        vm = evaluate(model, va_dl, device, args.arch, args.thresh)
        dt = time.time() - t0
        cur_lr = opt.param_groups[0]["lr"]
        print(f"ep {ep:03d}/{args.epochs} | loss {tot/max(nb,1):.4f} | "
              f"dice {vm['dice']:.4f} iou {vm['iou']:.4f} hd95 {vm['hd95']:.1f} | "
              f"lr {cur_lr:.2e} | {dt:.0f}s")
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, round(tot/max(nb,1), 5),
                                    round(vm["dice"], 5), round(vm["iou"], 5),
                                    round(vm["hd95"], 3), cur_lr, round(dt, 1)])

        if vm["dice"] > best_dice:
            best_dice, best_ep, bad = vm["dice"], ep, 0
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "best.pt"))
            print(f"    -> 新最佳，已保存 best.pt (dice={best_dice:.4f})")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[early stop] 连续 {bad} 轮无提升，停止于 ep{ep}")
                break

    print(f"\n[done] 最佳 dice={best_dice:.4f} @ epoch {best_ep}")

    # 用最佳权重搜阈值 + 多尺度 TTA
    if ema_model is not None:
        torch.save(ema_model.module.state_dict(), os.path.join(args.ckpt_dir, "best_ema.pt"))
        print("[EMA] 已保存 EMA 权重 best_ema.pt")
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "best.pt"), weights_only=True))
    print("\n[阈值搜索]")
    bt, bd = search_threshold(model, va_dl, device, args.arch)
    print(f"  最佳阈值={bt} dice={bd:.4f}（正式评测时用 --thresh {bt}）")
    tta_scales = (0.75, 1.0, 1.25)
    print(f"\n[多尺度 TTA] scales={tta_scales} + hflip")
    m_tta = evaluate(model, va_dl, device, args.arch, bt,
                     tta=True, tta_scales=tta_scales)
    print(f"[+multi-scale TTA] dice={m_tta['dice']:.4f} iou={m_tta['iou']:.4f} "
          f"hd95={m_tta['hd95']:.1f}")


if __name__ == "__main__":
    main()

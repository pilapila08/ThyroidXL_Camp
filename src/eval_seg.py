"""用 best.pt 跑阈值搜索 + 多尺度 TTA，获取最终分数。"""
import sys, torch, numpy as np, pandas as pd
sys.path.insert(0, '.')
from train_seg import (build_model, build_transforms, evaluate,
                        search_threshold)
from monai.data import Dataset as MD
from torch.utils.data import DataLoader

device = "cuda"
img_size = 512

tf = build_transforms(img_size, train=False, use_smp=True)
va_df = pd.read_csv("data/splits/val.csv")
ds = MD([{"image": r["image"], "mask": r["mask"]} for _, r in va_df.iterrows()], tf)
dl = DataLoader(ds, batch_size=4, num_workers=4)

model = build_model("smp_unet", device, "efficientnet-b3", "imagenet")
model.load_state_dict(torch.load("checkpoints/seg/best.pt", weights_only=True))
print("Loaded best.pt")

print("\n[Threshold search]")
bt, bd = search_threshold(model, dl, device, "smp_unet")
print(f"Best thresh={bt} dice={bd:.4f}")

print("\n[Multi-scale TTA: 0.75, 1.0, 1.25 + hflip]")
m = evaluate(model, dl, device, "smp_unet", bt, tta=True, tta_scales=(0.75, 1.0, 1.25))
print(f"Dice={m['dice']:.4f} IoU={m['iou']:.4f} HD95={m['hd95']:.1f}")

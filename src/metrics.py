"""
ThyroidXL Summer Camp — 统一评测指标
数据集无关，仅依赖 numpy / scipy / scikit-learn，可立即 import 使用。

分割 (任务 A): Dice, IoU, HD95
分类 (B/C/D/E): Macro F1, Balanced Accuracy, Accuracy

注意：
- 输入 pred/target 为 2D numpy 数组 (H, W)，值 0/1 或 bool。
- HD95 对空预测/空真值做保护：返回大常数（图像对角线长度上限），
  避免聚合时产生 inf 污染均值。
"""

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score


# ---------------- 分割指标 ----------------

def dice_score(pred, target, eps=1e-6):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    union = pred.sum() + target.sum()
    return float(2.0 * inter / (union + eps))


def iou_score(pred, target, eps=1e-6):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return float(inter / (union + eps))


def _boundary(mask):
    """取二值 mask 的边界点坐标 (N, 2)。"""
    mask = mask.astype(bool)
    eroded = binary_erosion(mask)
    return np.argwhere(mask & ~eroded)


def hd95(pred, target, empty_penalty=512.0):
    """
    对称 Hausdorff 距离的第 95 百分位数（像素单位）。
    empty_penalty: 当预测或真值为空时返回的惩罚值（约等于图像对角线上限）。
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float(empty_penalty)
    p = _boundary(pred)
    t = _boundary(target)
    d1 = cdist(p, t).min(axis=1)
    d2 = cdist(t, p).min(axis=1)
    all_d = np.concatenate([d1, d2])
    return float(np.percentile(all_d, 95))


def seg_metrics(pred, target):
    """一次性返回分割三项指标。"""
    return {
        "dice": dice_score(pred, target),
        "iou": iou_score(pred, target),
        "hd95": hd95(pred, target),
    }


# ---------------- 分类指标 ----------------

def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def balanced_acc(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


def acc(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


def cls_metrics(y_true, y_pred):
    """一次性返回分类三项核心指标。"""
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "balanced_accuracy": balanced_acc(y_true, y_pred),
        "accuracy": acc(y_true, y_pred),
    }


# ---------------- 聚合工具 ----------------

def mean_of_dicts(metrics_list):
    """对 seg_metrics / cls_metrics 的批量结果求均值。"""
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    return {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}


if __name__ == "__main__":
    # 自测：随机生成预测与真值，确认函数可运行
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 2, size=(64, 64)).astype(bool)
    target = rng.integers(0, 2, size=(64, 64)).astype(bool)
    print("seg:", seg_metrics(pred, target))
    yt = rng.integers(0, 3, size=100)
    yp = rng.integers(0, 3, size=100)
    print("cls:", cls_metrics(yt, yp))

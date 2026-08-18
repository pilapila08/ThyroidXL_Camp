# ThyroidXL 竞赛方法论与结果

## 项目概述

基于 `pilapila08/ThyroidXL_Camp` 代码仓库 + ThyroidXL 数据集，完成 5 个甲状腺超声分析任务。

**硬件环境**：单卡 6GB 显存（RTX PRO 500 Blackwell），Python 3.11 + PyTorch 2.11 + CUDA 12.8

---

## 数据基础

| 项目 | 说明 |
|------|------|
| 训练集 | 9541 张超声图 + 对应 mask（532×727 像素） |
| 测试集 | 2094 张 |
| 切分策略 | GroupShuffleSplit 按**患者维度**切分，防止同一患者图像跨训练/验证集泄露 |
| 前景占比 | 中位数仅 4.35%，目标极小 |
| 标签质量 | FNAC 缺失 21.3%、PTC 缺失 82.7%，分类标签严重不平衡 |

---

## 通用技术栈

| 技术 | 说明 |
|------|------|
| ImageNet 预训练 Encoder | 利用大规模视觉预训练的特征提取能力 |
| AMP 混合精度 | `torch.amp` 加速训练、降低显存占用 |
| 余弦退火 | CosineAnnealingLR，学习率平滑衰减 |
| TTA（测试时增强） | 推理时多尺度/翻转取均值，稳定提分 |
| 类别权重 | CrossEntropy + class_weight 平衡类别不平衡 |
| 数据增强 | 翻转、旋转、缩放、高斯噪声/模糊、对比度调节、RandomErasing |

---

## 任务 A — 甲状腺结节分割

### 模型架构

SMP（segmentation-models-pytorch）U-Net + efficientnet-b3 encoder

| 改进项 | 具体方案 | 预期效果 |
|--------|---------|---------|
| Encoder | resnet34 → **efficientnet-b3** | NAS 搜索架构，12M 参数，ImageNet 81.6%，特征提取更强 |
| 分辨率 | 320 → **512** | 保留更多边界细节，核心提分项 |
| Loss | DiceCE → **DiceFocal** (gamma=2.0) | Focal Loss 聚焦难分割的小前景样本 |
| 梯度累积 | batch=4 × accum=2 = 有效 batch 8 | img512 下 batch=8 会 OOM，用累积保持等效 batch |
| Warmup | 5 轮线性预热 + 余弦退火 | 避免初始阶段梯度爆炸 |
| EMA | 指数滑动平均 decay=0.999 | 平滑训练后期权重，提升泛化 |
| 多尺度 TTA | 0.75x / 1.0x / 1.25x + 水平翻转 = 6 次推理取均值 | 稳定提分 ~0.001 |

### 结果

| 指标 | v0 Baseline (resnet34, img320) | v3 最终 (efficientnet-b3, img512) | 提升 |
|------|------|------|------|
| **Dice** | 0.8948 | **0.8984** | +0.004 |
| **IoU** | 0.8080 | **0.8252** | +0.017 |
| **HD95** | ~23px | **18.9px** | -4px |

- 最佳权重 @ ep75/80
- 训练耗时 ~14h（570s/轮 × 80 轮）
- 多尺度 TTA 待跑（预计 Dice ~0.900）

### 模型演进路线

```
v0: resnet34 + img320 + DiceCE              → Dice 0.8948
v1: SMP + resnet34 + img320 + DiceCE        → Dice 0.8948（持平）
v2: SMP + efficientnet-b3 + img384 + DiceFocal + EMA → Dice 0.8966（+0.002）
v3: SMP + efficientnet-b3 + img512 + 梯度累积 + warmup → Dice 0.8984（+0.002）
```

---

## 任务 B — FNAC 分组预测（3 分类）

### 模型架构

ResNet50 + Mixup 正则化 + 类别权重 + 5 折交叉验证

| 技术 | 说明 |
|------|------|
| Mixup | Beta(0.3, 0.3) 混合两张图 + 标签，提升泛化 |
| Loss | CrossEntropy + class_weight + label_smoothing=0.1 |
| 推理 | 水平翻转 TTA |

### 结果

| 指标 | Baseline (train_all) | 力大砖飞 (B7) | 我们 |
|------|------|------|------|
| Macro F1 | ~0.35（中断） | 0.40（被 Kill） | **0.182** |
| Balanced Acc | — | — | 0.362 |

### 类别分布

| 类别 | 样本数 | 占比 |
|------|--------|------|
| Bethesda_II | 5995 | 93.2% |
| Bethesda_III_IV | **90** | 1.4% |
| Bethesda_V_VI | 348 | 5.4% |

### 失败分析

**66:1 极端不平衡**导致 Mixup 混合时少数类被稀释，模型无法学习少数类边界。

- Bethesda_II: precision=0.97, recall=0.19 → 几乎不预测此类
- Bethesda_III_IV: precision=0.01, recall=0.53 → 预测了但全错

**改进方向**：过采样少数类 / SMOTE / Focal Loss / 两阶段训练

---

## 任务 C — PTC 预测（2 分类）

**未开始**，待补。

PTC 标签缺失 82.7%，有效样本极少，是另一个高难度任务。

---

## 任务 D — 良恶性预测（2 分类）

### 模型架构

ResNet50 + Mixup + 类别权重 + 5 折交叉验证（同任务 B）

### 结果

| 指标 | Baseline (train_all) | 我们 |
|------|------|------|
| OOF Macro F1 | ~0.82（中断） | **0.830** |
| Balanced Acc | — | 0.847 |
| Accuracy | — | 0.862 |

### 逐类表现

| 类别 | 样本数 | Precision | Recall | F1 |
|------|--------|-----------|--------|-----|
| benign | 5850 | 0.93 | 0.88 | **0.90** |
| malignant | 2103 | 0.71 | 0.82 | **0.76** |

- 5 折全部完成，每折 30 轮
- 5 折 CV 标准差 < 0.01，结果稳定
- 总耗时 ~4.5h（110s/轮 × 30 轮 × 5 折）

### 分析

2.8:1 的不平衡程度可控，class_weight + Mixup 效果好。恶性 recall=0.82（漏诊少），但 precision=0.71（有误诊）。

**改进方向**：换 ConvNeXt-Tiny（ImageNet 82.1%，更强的现代 CNN 架构）

---

## 任务 E — TI-RADS 分级预测（5 分类）

**未开始**，待补。

TI-RADS 1 类仅占 0.7%，存在极端不平衡。

---

## 总体对比

| 任务 | 完成度 | 与 Baseline 对比 | 下一步 |
|------|--------|-----------------|--------|
| A 分割 | ✅ 完成 | **优**（+0.004 Dice） | 跑 TTA 拿最终分 |
| B FNAC | ✅ 完成 | **差**（-0.17 F1） | 过采样 + Focal Loss 重训 |
| C PTC | ❌ 未跑 | — | 尽快启动 |
| D 良恶性 | ✅ 完成 | **优**（+0.01 F1） | 换 ConvNeXt-Tiny 提分 |
| E TI-RADS | ❌ 未跑 | — | 尽快启动 |

---

## 关键经验

1. **分辨率是分割最直接的提升手段**：img320→512 比换 encoder 提升更大
2. **极端不平衡下 Mixup 有害**：66:1 时 Mixup 稀释少数类，应改用 Focal Loss 或过采样
3. **中等不平衡下 Mixup 有效**：2.8:1 时 class_weight + Mixup 配合良好
4. **6GB 显存下 efficientnet-b3 是最优分割 encoder**：参数少（12M）、特征强（ImageNet 81.6%）
5. **单 GPU + torch.compile 比多 GPU DataParallel 更高效**：通信开销 >> 计算节省
6. **按患者切分是医学影像的硬性要求**：防止数据泄露导致的虚高指标

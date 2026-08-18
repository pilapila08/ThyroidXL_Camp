# PTC 分类训练与外部数据增强总结

> 任务 C：PTC 预测（二分类）。代码基于 `branch1` 分支（Mixup / warmup / 外部数据支持版）。
> 生成日期：2026-08-18

---

## 1. 任务概述

| 项 | 内容 |
|---|---|
| 任务 | 输入甲状腺超声图像，预测结节是否为 PTC（甲状腺乳头状癌） |
| 类别 | `ptc` / `non_ptc_pathology`（二分类） |
| 评价指标 | **Macro F1**（主办方指标）、Balanced Accuracy、Accuracy |
| 标签来源 | 患者 `nodule_1.Histopathology` 字段：含 "papillary"/"ptc" → `ptc`，其余 → `non_ptc_pathology` |
| 有效训练样本 | ThyroidXL 训练集 9541 张图中 **1652 张**有病理标签：216 non_ptc / 1436 ptc（少数类仅 13.1%，严重不平衡） |
| 官方测试样本 | 测试集 2094 张图中 **578 张**有 PTC 标签：41 non_ptc / 537 ptc |

---

## 2. 环境与代码

### 环境

| 组件 | 版本 |
|---|---|
| conda 环境 `thyroid` | Python 3.10.20 |
| PyTorch | 2.5.1+cu124（匹配驱动 CUDA 12.4，清华镜像安装） |
| torchvision | 0.20.1 |
| 其他 | MONAI 1.5.2、scikit-learn 1.7.2、pandas 2.3.3 等 |
| 硬件 | 8× RTX 3090（24GB），本任务并行使用 GPU 0/1/2 |

### 训练脚本关键机制（`src/train_cls.py`）

- **防泄露切分**：`StratifiedGroupKFold`（5 折，按 `patient_id` 分组）——同一患者的所有图像不会同时出现在训练折和验证折；每折类别分布保持一致
- **类别不平衡处理**：逆频率 `class_weight` + `label_smoothing 0.05`
- **正则化**：Mixup（alpha=0.3）、训练增强（RandomResizedCrop / 翻转 / 旋转 ±20° / ColorJitter / 高斯模糊 / RandomErasing）
- **优化**：AdamW（lr 3e-4，weight_decay 1e-4）、5 epoch 线性 warmup + 余弦退火、梯度裁剪 3.0、AMP 混合精度
- **早停**：按验证集 Macro F1，patience 12；每折只保存最佳权重
- **评估**：水平翻转 TTA；测试集用 5 折权重**概率平均集成**


### 训练配置

| 超参 | resnet50 | efficientnet_b7 |
|---|---|---|
| img_size | 224 | 224 |
| batch_size | 32 | 16 |
| epochs（早停上限） | 30 | 30 |
| 单 epoch 耗时（本地 SSD） | 8s（+外部后 13s） | 17s（+外部后 30s） |

---

## 3. 数据准备流程

```bash
# 1. 解压官方数据（train.rar 3.7GB / test.rar）
# 2. 由注释 JSON 生成扁平 metadata（每行一张图）
python prepare_metadata.py --root ../data --out_dir data
#    → data/train_metadata.csv (9541 行 / 3354 患者)
#    → data/test_metadata.csv  (2094 行 / 739 患者)

# 3. 筛出有 PTC 标签的测试行（578 行，评估用）
#    data/test_metadata_ptc.csv
```

核对要点：训练集图片 9541 张、患者 3354 名与官方 README 一致；PTC 有效样本 1652 张；所有 image/mask 路径存在性校验通过。

---

## 4. 外部数据（TN5000）的添加方式

### 数据来源与原始标注

- 来源：figshare 文章 28455641（TN5000，甲状腺超声公开数据集）
- 格式：VOC 格式，5000 张 JPEG + 5000 个 XML（含边界框）
- **原始标注只有二值**：`<name>0</name>` = benign（良性，1426 张）/ `<name>1</name>` = malignant（恶性，3574 张），**没有任何 PTC / 病理类型字段**

### 标签映射决策：只用 benign 补充少数类

| TN5000 标签 | 若映射为 | 合理性 |
|---|---|---|
| malignant → `ptc` | 假设"恶性 ≈ PTC" | **有噪声**：甲状腺恶性中约 85–90% 是 PTC，其余为滤泡癌、髓样癌等 |
| benign → `non_ptc_pathology` | 良性结节不可能是 PTC（PTC 本质是恶性病变） | **无歧义**，方向安全 |

**决策**：只取 benign 1426 张作为 `non_ptc_pathology` 外部样本，绕开 malignant→ptc 的标签噪声。

**语义注意**（报告/答辩时需要说明）：ThyroidXL 中 `non_ptc_pathology` 意为"有病理证实、非 PTC"；TN5000 的 benign 是临床/影像诊断的良性，未必有病理切片。作为"非 PTC"负样本使用是安全的，但两者标签语义存在细微差异。

### 加入机制（代码层面）

```bash
# 1. 转换：解析 VOC XML → CSV（--keep 只保留 benign）
python convert_tn5000.py --root ../data/TN5000_forReview \
    --out data/ptc_external.csv --keep non_ptc_pathology
#    → 1426 行，列: image, ptc, patient_id, source, split

# 2. 训练时通过 --external_csv 引入，--external_weight 0.3 对
#    外部样本的 loss 逐样本降权（0.3 = 每个外部样本的 loss 贡献打 3 折）
python train_cls.py --task_col ptc --num_classes 2 \
    --external_csv data/ptc_external.csv --external_weight 0.3 ...
```

三个设计要点：

1. **外部样本只进训练折**：折划分只在主数据（1652 张）上进行，外部 1426 张全部追加到每折训练集；验证折保持纯主数据 → 早停与折分数和基线**可直接对比**
2. **类别计算只基于主数据**：`classes.json` 与 OOF 汇总不受外部样本影响
3. **loss 降权 0.3**：抑制外部数据的域差异（不同采集设备/标注标准）影响

### 均衡效果

| | 训练集组成 | 少数类占比 |
|---|---|---|
| 不加外部 | 216 non_ptc / 1436 ptc | 13.1% |
| **加 1426 张 benign** | **1642 non_ptc / 1436 ptc** | **53.4%（接近均衡）** |

---

## 5. 训练结果（验证集）

| 模型 | 5 折 CV 均值 Macro F1 | OOF Macro F1 | OOF non_ptc F1 | OOF ptc F1 | OOF Balanced Acc |
|---|---|---|---|---|---|
| resnet50 | 0.7511 | 0.7471 | 0.5558 | 0.9383 | 0.7331 |
| efficientnet_b7 | 0.7724 | 0.7703 | 0.5949 | 0.9458 | 0.7483 |
| resnet50 + 外部 | 0.7650 | 0.7636 | 0.5799 | 0.9472 | 0.7317 |
| **B7 + 外部** | **0.7995** | **0.7966** | **0.6358** | **0.9574** | **0.7477** |

> OOF = Out-Of-Fold：每个样本由"未见过的折模型"预测一次，无集成，是评估模型真实能力最诚实的指标。
> 逐折最佳 Macro F1 详见各 `checkpoints/*/ptc/train_*.log`。

---

## 6. 官方测试集结果（5 折概率平均集成 + TTA）

| 模型 | **Macro F1** | Balanced Acc | Accuracy | non_ptc F1 (P/R) | ptc F1 (P/R) |
|---|---|---|---|---|---|
| resnet50 | 0.8618 | 0.8781 | 0.9619 | 0.7442 (0.711/0.780) | 0.9794 (0.983/0.976) |
| efficientnet_b7 | 0.8618 | 0.8781 | 0.9619 | 0.7442 (0.711/0.780) | 0.9794 (0.983/0.976) |
| **resnet50 + 外部** | **0.9038** | **0.8856** | **0.9758** | **0.8205** (0.865/0.780) | **0.9870** (0.983/0.991) |
| B7 + 外部 | 0.8936 | 0.8405 | 0.9758 | 0.8000 (0.966/0.683) | 0.9871 (0.976/0.998) |

混淆矩阵（行=真值，列=预测；样本数 578）：

| 模型 | 矩阵 | 解读 |
|---|---|---|
| resnet50 / B7 | `[[32 9] [13 524]]` | 9 个良性误判为 PTC，13 个 PTC 漏检 |
| resnet50 + 外部 | `[[32 9] [5 532]]` | 良性误判不变，PTC 漏检 13→**5** |
| B7 + 外部 | `[[28 13] [1 536]]` | 良性误判 9→**13**（但 precision 升到 0.966），PTC 漏检仅 **1** |

**最佳模型：resnet50 + 外部数据，官方测试集 Macro F1 = 0.904。**

评估命令与完整输出已存档：`checkpoints/{cls,cls_b7,cls_ext,cls_b7_ext}/ptc/test_eval.log`。

---

## 7. 外部数据的帮助（定量）

以 resnet50 为例（加外部前后对比）：

| 指标 | 无外部 | 加外部 | 变化 |
|---|---|---|---|
| 测试 Macro F1 | 0.862 | 0.904 | **+4.2 点** |
| 测试 Accuracy | 0.962 | 0.976 | +1.4 点 |
| 少数类 precision | 0.711 | 0.865 | **+15.4 点**（误报良性为 PTC 大幅减少） |
| 少数类 recall | 0.780 | 0.780 | 持平 |
| PTC 漏检数 | 13 | 5 | -8 |
| OOF Macro F1 | 0.747 | 0.764 | +1.7 点（验证集上同样提升，非测试集偶然） |

B7 加外部后同样提升（0.862 → 0.894），且 PTC 漏检降至仅 1 例、少数类 precision 达 0.966——代价是少数类 recall 下降（0.780 → 0.683），即漏掉了一部分良性结节（13 个），属于 precision-recall 权衡的偏移。

**结论**：给严重不平衡的少数类补充高质量负样本（良性超声图），是本任务单次改动中收益最大的操作；loss 降权机制保证了外部数据"补充而不主导"。

---

## 8. 后续建议

1. **双模型混合集成**：resnet50+ext（均衡型，0.904）与 B7+ext（高 precision 型）概率平均，两者在少数类上的 precision/recall 权衡互补，可能再提升 0.5–1.5 点
2. **malignant 部分低权重加入**：3574 张 malignant 以 `--external_weight 0.1` 级别加入，为 PTC 类增加形态多样性（接受 ~10% 标签噪声，靠低权重压制）
3. **阈值搜索**：分类脚本目前固定 0.5 阈值；对"宁可漏检也不误报"的临床场景可在验证集上搜最优阈值
4. **balanced_sampler 对照**：`--balanced_sampler 1` 与外部数据方案做消融对比，确认哪种不平衡处理更优
5. **ROI 裁剪**：用分割 mask 裁出结节区域再分类（GUIDE 做法 A），去掉超声图大量无关背景，二分类经验可再涨 3–5 点

---

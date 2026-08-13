# 方法论总结

## 一、整体技术路线

```
原始数据 (id2info_eng.json + images/masks)
    │
    ▼
数据准备 ─── prepare_metadata.py ───▶ train_metadata.csv / test_metadata.csv
    │
    ▼
数据切分 ─── split_dataset.py ───────▶ train.csv / val.csv (按患者分组)
    │
    ├──▶ 任务 A 分割 ─── train_seg.py (SMP U-Net + ResNet34)
    │
    └──▶ 任务 B/C/D/E 分类 ─── train_cls.py (ResNet50/34 + 5折交叉验证)
```

---

## 二、数据处理方法

### 2.1 患者级分组切分

**方法**：GroupShuffleSplit

**问题**：数据集中 94.8% 的患者拥有多张图像（中位数 3 张/患者，最多 10 张）。如果按图像随机切分，同一患者的不同图像可能同时出现在训练集和验证集中，导致数据泄露——模型"见过"该患者的其他图像，验证分数虚高，但测试集上表现大幅下降。

**解决**：使用 `GroupShuffleSplit`，以 `patient_id` 为分组键，保证同一患者的所有图像只出现在训练集或验证集中的一个。

**论文**：scikit-learn 内置实现，概念源自交叉验证中的 group-aware splitting。

### 2.2 分层分组 K 折交叉验证

**方法**：StratifiedGroupKFold（K=5）

**问题**：分类任务需要 5 折交叉验证以获得稳健的评估指标。但普通 KFold 既不保证患者不泄露，也不保证每折的类别比例一致。

**解决**：`StratifiedGroupKFold` 同时满足两个约束：
1. 同一患者的所有样本在同一折（防泄露）
2. 每折的类别分布与全局一致（保证代表性）

**论文**：scikit-learn 1.0+ 内置（2021），基于 Kaggle 竞赛社区实践。

### 2.3 标签映射

**方法**：将原始元数据中的临床标签映射为模型训练所需的类别标签。

| 任务 | 原始字段 | 映射规则 | 类别 |
|---|---|---|---|
| B FNAC | Bethesda I-VI | I→排除, II→0, III-IV→1, V-VI→2 | 3 类 |
| C PTC | Histopathology | Papillary thyroid carcinoma→1, 其他→0 | 2 类 |
| D 良恶性 | conclusion | 1,2→malignant, 3→benign | 2 类 |
| E TI-RADS | TIRADS | 1→0, 2→1, 3→2, 4→3, 5→4 | 5 类 |

---

## 三、模型架构

### 3.1 分割模型：SMP U-Net + ResNet-34

**架构**：Encoder-Decoder 结构

- **Encoder**：ResNet-34，在 ImageNet（120 万张自然图像）上预训练。已具备边缘检测、纹理识别、形状提取等通用视觉特征。
- **Decoder**：U-Net 的跳跃连接结构，将 encoder 不同层级的特征图与 decoder 对应层级拼接，保留多尺度细节。
- **输入**：灰度超声图复制为 3 通道 RGB，适配预训练 encoder。

**为什么不用 MONAI 原生模型**：MONAI 的 UNet/SegResNet/UNet++ 从头训练，所有权重随机初始化。在 9541 张的小数据集上，模型需要同时学习"什么是视觉特征"和"什么是结节"，收敛慢且上限低。预训练 encoder 已经会"看图"，只需训练 decoder 学习"画 mask"，Dice 从 0.12 跳到 0.74（第一轮）。

**论文**：
- U-Net: Ronneberger et al., *"U-Net: Convolutional Networks for Biomedical Image Segmentation"*, MICCAI 2015
- ResNet: He et al., *"Deep Residual Learning for Image Recognition"*, CVPR 2016
- SMP: Yakubovskiy et al., *Segmentation Models PyTorch*, 2019

### 3.2 分类模型：ResNet-50 / ResNet-34

**架构**：标准 ResNet + 替换最后全连接层

- **Backbone**：ResNet-50（25M 参数）或 ResNet-34（22M 参数），ImageNet 预训练
- **分类头**：将原始 1000 类输出替换为任务类别数（2/3/5 类）
- **输入**：3 通道 224×224（原图 resize）

**模型选择策略**：
- 数据充足的任务（D/E/B，>7000 样本）→ ResNet-50（更强特征）
- 数据少的任务（C PTC，仅 1652 样本）→ ResNet-34（更轻，抗过拟合）

---

## 四、训练策略

### 4.1 DiceCE 联合损失（分割）

**方法**：Loss = Dice Loss + Cross Entropy Loss

**问题**：结节区域仅占图像面积的 4.4%（中位数），前景/背景极度不平衡。
- 纯 BCE Loss：模型会倾向于全预测为背景（因为 95.6% 的像素都是背景），Dice 很低
- 纯 Dice Loss：梯度不够精细，小目标边界学不好

**解决**：两者联合。Dice Loss 保证前景被关注，CE Loss 提供像素级精细梯度。

**论文**：
- Dice Loss: Milletari et al., *"V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation"*, 3DV 2016
- Combo Loss: Taghanaki et al., *"Combo Loss: Handling Input and Output Imbalance Using Multi-Organ Segmentation"*, 2019

### 4.2 逆频率类别权重（分类）

**方法**：根据训练集中各类别样本数量的倒数计算权重，喂给 CrossEntropyLoss。

$$w_c = \frac{N}{K \times n_c}$$

其中 N 为总样本数，K 为类别数，n_c 为类别 c 的样本数。少数类的权重被放大，多数类的权重被缩小。

**问题**：数据严重不平衡（如 TI-RADS 1 类仅 70 例 vs 3 类 3050 例），模型会倾向于全预测多数类。

**论文**：经典方法，参见 scikit-learn `class_weight='balanced'` 文档。

### 4.3 AMP 混合精度训练

**方法**：前向和反向传播使用 FP16（半精度），参数更新使用 FP32（全精度），配合 `GradScaler` 缩放梯度防止 FP16 下溢。

**作用**：
- 训练速度提升约 40%
- 显存占用减少约 30%
- 在 Blackwell GPU 上效果尤为显著

**论文**：Micikevicius et al., *"Mixed Precision Training"*, ICLR 2018

### 4.4 余弦退火学习率

**方法**：学习率按余弦函数从初始值（1e-3）平滑衰减到接近 0。

$$lr_t = lr_{min} + \frac{1}{2}(lr_{max} - lr_{min})\left(1 + \cos\left(\frac{\pi \cdot t}{T}\right)\right)$$

**优势**：相比阶梯衰减（step decay），余弦衰减没有突变点，训练更稳定，后期不会出现学习率跳变导致的 loss 震荡。

**论文**：Loshchilov & Hutter, *"SGDR: Stochastic Gradient Descent with Warm Restarts"*, ICLR 2017

### 4.5 AdamW 优化器

**方法**：Adam 优化器 + 解耦权重衰减（weight decay 与梯度更新分离）。

**优势**：标准 Adam 的 L2 正则化会影响自适应学习率的计算，AdamW 将两者解耦，正则化效果更好。

**论文**：Loshchilov & Hutter, *"Decoupled Weight Decay Regularization"*, ICLR 2019

### 4.6 标签平滑

**方法**：将 one-hot 标签从 [0, 1] 软化为 [ε/K, 1-ε+ε/K]，其中 ε=0.05。

**问题**：标准交叉熵训练会让模型对预测结果过于自信（输出概率趋近 0 或 1），导致过拟合。

**解决**：标签平滑让模型学习"不那么确定"的预测，提升泛化能力。

**论文**：Szegedy et al., *"Rethinking the Inception Architecture for Computer Vision"*, CVPR 2016

### 4.7 早停

**方法**：监控验证集指标，连续 patience 轮（分割 15 轮，分类 10 轮）无提升则停止训练，保留最佳权重。

**作用**：
- 防止过拟合（训练 loss 继续下降但验证 loss 开始上升）
- 自动确定最优训练轮数，无需手动调参

**论文**：Prechelt, *"Early Stopping — But When?"*, Neural Networks: Tricks of the Trade, 1998

### 4.8 梯度裁剪

**方法**：限制梯度的 L2 范数不超过阈值（max_norm=5.0）。

**作用**：防止个别异常样本产生过大的梯度，导致模型参数剧烈更新（梯度爆炸）。

---

## 五、数据增强

### 5.1 几何增强（image + mask 同步施加）

| 方法 | 参数 | 作用 |
|---|---|---|
| 随机水平翻转 | p=0.5 | 模拟超声探头左右方向 |
| 随机旋转 | ±15°, p=0.5 | 模拟探头拍摄角度差异 |
| 随机缩放 | 0.85~1.15×, p=0.3 | 模拟不同拍摄距离 |

> **关键约束**：几何增强必须对 image 和 mask **同步**施加（相同变换矩阵），否则图像和标注会错位，模型学到的就是错误的对应关系。

### 5.2 灰度增强（仅作用于 image）

| 方法 | 参数 | 作用 |
|---|---|---|
| 高斯噪声 | σ=0.03, p=0.25 | 模拟不同超声机的成像噪声 |
| 对比度调整 | γ=0.7~1.5, p=0.3 | 模拟不同设备的亮度和对比度差异 |
| 高斯平滑 | σ=0.3~1.0, p=0.2 | 模拟低分辨率成像 |

> 灰度增强只改变像素值，不改变图像几何结构，因此只作用于 image，不影响 mask。

---

## 六、推理优化

### 6.1 阈值搜索

**方法**：训练结束后，在验证集上搜索最优二值化阈值（默认 0.5）。在 [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7] 中选取 Dice 最高的阈值。

**问题**：模型输出的是 [0, 1] 的概率图，默认以 0.5 为界分为前景/背景。但 0.5 不一定是最优阈值。

**效果**：通常可白捡 1~2 个 Dice 点。

### 6.2 TTA（Test Time Augmentation）

**方法**：对每张测试图做两次预测——原图和水平翻转图——取两次预测的平均值作为最终结果。

**作用**：
- 消除单次预测中因翻转方向带来的偏差
- 边界更平滑，HD95 通常降低 0.5~1 px
- Dice 稳定提升 0.5~1.5 点

**论文**：Wang et al., *"Double U-Net: A Deep Convolutional Neural Network for Medical Image Segmentation"*, 2020 等多篇 TTA 相关工作。

---

## 七、评估指标

### 7.1 分割指标

| 指标 | 公式 | 含义 |
|---|---|---|
| **Dice** | $\frac{2 \times TP}{2 \times TP + FP + FN}$ | 预测区域与真实区域的重叠度，范围 [0, 1] |
| **IoU** | $\frac{TP}{TP + FP + FN}$ | 交并比，比 Dice 更严格，IoU ≤ Dice |
| **HD95** | $P_{95}(\{d(p, S_{pred}) : p \in \partial S_{gt}\})$ | 真实边界上的点到预测边界的距离的第 95 百分位，单位像素，越小越好 |

**Dice 与 IoU 的换算**：$Dice = \frac{2 \times IoU}{1 + IoU}$

### 7.2 分类指标

| 指标 | 公式 | 说明 |
|---|---|---|
| **Macro F1** | $\frac{1}{K}\sum_{k=1}^{K} F1_k$ | 每类 F1 取算术平均，**竞赛主指标**，对少数类敏感 |
| **Balanced Accuracy** | $\frac{1}{K}\sum_{k=1}^{K} Recall_k$ | 每类 Recall 取平均 |
| **Accuracy** | $\frac{TP+TN}{TP+TN+FP+FN}$ | 整体正确率，在不平衡数据下不推荐使用 |

---

## 八、参考文献

1. Ronneberger O, Fischer P, Brox T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
2. He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*. CVPR 2016.
3. Milletari F, Navab N, Ahmadi SA. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*. 3DV 2016.
4. Micikevicius P, et al. *Mixed Precision Training*. ICLR 2018.
5. Loshchilov I, Hutter F. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017.
6. Loshchilov I, Hutter F. *Decoupled Weight Decay Regularization*. ICLR 2019.
7. Szegedy C, et al. *Rethinking the Inception Architecture for Computer Vision*. CVPR 2016.
8. Taghanaki S, et al. *Combo Loss: Handling Input and Output Imbalance Using Multi-Organ Segmentation*. 2019.
9. Prechelt L. *Early Stopping — But When?* Neural Networks: Tricks of the Trade. 1998.
10. Yakubovskiy P. *Segmentation Models PyTorch*. 2019.

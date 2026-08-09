# ThyroidXL 训练实操指南

> 面向零基础上手：代码在干什么 → 拿到数据怎么跑 → 怎么把分数提上去
> 配套代码目录：`ThyroidXL_Camp/src/`

---

## 目录

- [一、代码地图：每个文件在干什么](#一代码地图每个文件在干什么)
  - [1.1 metrics.py — 评测尺子](#11-metricspy--评测尺子)
  - [1.2 inspect_data.py — 数据体检](#12-inspect_datapy--数据体检)
  - [1.3 split_dataset.py — 防泄露切分](#13-split_datasetpy--防泄露切分)
  - [1.4 train_seg.py — 分割训练（任务 A）](#14-train_segpy--分割训练任务-a)
  - [1.5 train_cls.py — 分类训练（任务 B/C/D/E）](#15-train_clspy--分类训练任务-bcde)
  - [1.6 一次训练里数据是怎么流动的](#16-一次训练里数据是怎么流动的)
- [二、拿到数据集后的 8 步流程](#二拿到数据集后的-8-步流程)
- [三、训练质量提升：按投入产出比排序](#三训练质量提升按投入产出比排序)
  - [3.1 第一梯队：必做，收益最大](#31-第一梯队必做收益最大)
  - [3.2 第二梯队：有时间就做](#32-第二梯队有时间就做)
  - [3.3 第三梯队：冲分/加分项](#33-第三梯队冲分加分项)
- [四、超参速查表](#四超参速查表)
- [五、故障排查手册](#五故障排查手册)
- [六、实验记录模板](#六实验记录模板)
- [七、10 天里最容易犯的 5 个错](#七10-天里最容易犯的-5-个错)

---

## 一、代码地图：每个文件在干什么

先建立一个总体认知：**这套代码分成"尺子、体检、切菜、两口锅"五个部分**。

| 文件 | 角色 | 什么时候用 | 依赖数据集吗 |
|---|---|---|---|
| `metrics.py` | 评测尺子 | 全程 | 否，通用 |
| `inspect_data.py` | 数据体检 | 拿到数据第一天 | 是 |
| `split_dataset.py` | 切训练/验证集 | 体检之后 | 是 |
| `train_seg.py` | 任务 A 训练锅 | Day3 起 | 是 |
| `train_cls.py` | 任务 B/C/D/E 训练锅 | Day3 起 | 是 |

---

### 1.1 metrics.py — 评测尺子

**它解决什么问题**：主办方规定了统一指标，你们所有实验的分数必须用同一把尺子量，否则组内 A 同学说"我 Dice 0.85"、B 同学说"我 0.82"，其实两人算法不同，根本没法比。

**核心函数**：

| 函数 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `dice_score(pred, target)` | 两个 2D bool 数组 | float | `2·交集 / (|A|+|B|)`，分割主指标 |
| `iou_score(pred, target)` | 同上 | float | `交集 / 并集`，比 Dice 更严格 |
| `hd95(pred, target)` | 同上 | float（像素） | 边界距离的 95 分位，衡量**轮廓贴合度**，越小越好 |
| `seg_metrics(pred, target)` | 同上 | dict | 一次性返回上面三个 |
| `cls_metrics(y_true, y_pred)` | 两个 1D 整数数组 | dict | Macro F1 / Balanced Acc / Accuracy |
| `mean_of_dicts([...])` | dict 列表 | dict | 把每张图/每折的分数求平均 |

**几个必须理解的点**：

1. **Dice 和 IoU 是什么关系**
   同一件事的两种表述，单调相关。`Dice = 2·IoU / (1+IoU)`。Dice 数值总是比 IoU 好看，所以论文喜欢报 Dice。两个都得报，因为主办方要求了。

2. **HD95 为什么重要**
   Dice 只看"重叠多少像素"，不看形状。一个模型可能 Dice 0.85 但边界锯齿严重、或者多分割出一小坨在旁边——Dice 掉不了多少，HD95 会暴涨。**HD95 是体现临床可用性的指标**，展示时重点讲这个能加分。

3. **空 mask 的保护逻辑**
   `hd95()` 里有一段：预测和真值都为空 → 返回 0（完全正确）；只有一个为空 → 返回 `empty_penalty=512`。
   为什么要这样？如果不处理，`cdist` 对空点集会报错或返回 `inf`，一张图的 `inf` 会把整个数据集的平均值污染成 `inf`。这个 512 应当**约等于图像对角线长度**——如果你们最终用 320×320 训练，把它改成 `452`（=320×√2）更合理。

4. **为什么必须看 Macro F1 而不是 Accuracy**
   假设 TI-RADS 五级的分布是 `[5%, 10%, 40%, 35%, 10%]`。一个啥也没学会、永远输出"3 级"的模型能拿 40% Accuracy，但 Macro F1 只有约 0.11。
   - `Accuracy` = 猜对的样本数 / 总样本数 → **被多数类主导**
   - `Macro F1` = 每一类单独算 F1 再取算术平均 → **每一类权重相同，少数类崩了立刻暴露**
   - `Balanced Accuracy` = 每一类的召回率取平均 → 同理

   **组内定规矩：所有模型选择、调参决策，一律以 Macro F1 为准。**

---

### 1.2 inspect_data.py — 数据体检

**它解决什么问题**：新手拿到数据集最常见的错误是——直接开始写模型。结果训到第三天发现"哦原来 mask 是 RGB 三通道的"、"哦原来有 200 张图没有标签"、"哦原来一个患者有 8 张图"。

这个脚本让你在**半小时内**把数据摸清楚。

**它输出 4 段信息**：

| 段落 | 内容 | 你要从中得到什么决策 |
|---|---|---|
| `[1] 目录结构` | 目录树 + 扩展名分布 | 图和 mask 分别放在哪、什么格式 |
| `[2] 元数据分析` | 每列的类型/缺失率/唯一值 + 标签分布直方图 + 患者统计 | ① 哪一列是患者 ID ② 各任务标签列叫什么 ③ 类别有多不平衡 ④ 是否一患者多图 |
| `[3] 图像抽样` | 尺寸/dtype/取值范围；mask 额外报前景占比 | `img_size` 设多大、要不要 `ScaleIntensity`、mask 是不是标准二值 |
| `[4] 下一步建议` | 固定提示 | — |

**运行**：

```bash
python src/inspect_data.py \
    --root /path/to/ThyroidXL \
    --meta /path/to/metadata.csv \
    --patient_col patient_id \
    --sample 30 \
    --out data_report.txt
```

**重点看这三行输出**：

```
多图患者数      : 312 (43.5%)          <- 一患者多图 → 必须按患者切分
[fnac]  类别数=3  不平衡比=12.4x        <- 严重不平衡 → 开 class_weight
前景占比: median=0.031                  <- 结节只占 3% 像素 → 用 DiceCE，别用纯 BCE
```

---

### 1.3 split_dataset.py — 防泄露切分

**它解决什么问题**：这是本次任务**最容易翻车、也最容易被评委抓住**的点。

**什么是数据泄露（这次的具体形态）**：
患者 P001 做了 5 次超声，产生 5 张图，病理结果都是"恶性"。如果你按图像随机切分，很可能 4 张进训练集、1 张进验证集。模型在训练时见过这个患者的解剖结构、这台机器的成像风格、甚至这个结节本身，验证时当然认得出来。

**后果**：验证集 Macro F1 = 0.91，官方测试集 = 0.63。你们会在 Day 9 那天当场傻眼，而且没时间补救了。

**脚本怎么做的**：

```python
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_idx, val_idx = next(gss.split(df, groups=df[patient_col].values))
```

`groups=` 这个参数是关键——它保证**同一个 group（患者）的所有样本要么全在 train、要么全在 val**。

**运行**：

```bash
python src/split_dataset.py \
    --csv data/metadata.csv \
    --patient_col patient_id \
    --out_dir data/splits \
    --val_ratio 0.15
```

**输出检查**（务必核对这两行，患者数加起来必须等于总患者数，且无重叠）：

```
[split] train 样本=2841 患者=612
[split] val   样本=498  患者=108
```

> **补充**：`train_cls.py` 内部用的是更强的 `StratifiedGroupKFold`——既保证同患者不跨折，又保证每折的类别分布一致。分类任务直接用它做五折即可，不必依赖这个脚本的单次切分。

---

### 1.4 train_seg.py — 分割训练（任务 A）

**任务目标**：输入一张超声图 → 输出一张同尺寸的二值 mask，1 表示结节，0 表示背景。

**代码结构**：

```
build_transforms()   构建数据变换流水线（读图 → 归一化 → resize → 增强 → 转张量）
make_data_list()     把 DataFrame 转成 MONAI 要的 [{"image":路径, "mask":路径}, ...]
build_model()        造网络：unet / segresnet / unetpp
forward_logits()     统一前向（UNet++ 返回 list，这里取最后一个）
evaluate()           验证集推理 + 算 Dice/IoU/HD95，支持翻转 TTA
search_threshold()   在验证集上搜最优二值化阈值
main()               训练主循环 + 早停 + 存最佳权重 + 日志落 CSV
```

**训练循环在做什么（一句话版）**：

```
拿一批图 → 网络输出 logits → 和真值 mask 算 DiceCE loss
→ 反向传播算梯度 → 优化器更新权重 → 重复
→ 每轮结束在验证集上算 Dice → 比历史最好更好就存 best.pt
→ 连续 15 轮不涨就早停
```

**这一版修掉的两个致命 bug**（原模板有，你们千万别用旧版）：

| Bug | 原版写法 | 后果 | 现在的写法 |
|---|---|---|---|
| **增强不同步** | `x_tf` 里有 `RandRotate`，`y_tf` 里没有 | 图转了 15°，mask 没转 → 图和标注错位 → 模型学到噪声，Dice 卡在 0.3 上不去 | 用字典式变换 `RandRotated(keys=["image","mask"])`，一次操作同时作用于两者，且随机参数共享 |
| **mask 用双线性插值** | `Resize()` 默认 bilinear | mask 边缘出现 0.37、0.68 这类中间值，二值化后边界抖动 | `Resized(keys=["mask"], mode="nearest")` |

**新增的实用能力**：

| 参数 | 作用 | 为什么加 |
|---|---|---|
| `--limit 20 --epochs 2` | 冒烟测试 | 20 张图跑 2 轮，2 分钟内确认 pipeline 通不通。**永远先跑这个再开正式训练**，别拿 8 小时去试错 |
| AMP 混合精度 | `autocast` + `GradScaler` | 显存省 40%，速度快 1.5–2 倍，精度基本无损。10 天时间里这等于白送你半天 |
| 只存 `best.pt` | 按验证 Dice 择优 | 原版每轮都存，80 轮 = 80 个 200MB 文件，磁盘直接爆 |
| 早停 `--patience 15` | 15 轮不涨就停 | 省时间，也避免过拟合后期的权重被误用 |
| `search_threshold()` | 阈值网格搜索 | 默认 0.5 往往不是最优，换成 0.4 或 0.6 常能白捡 1–2 个 Dice 点 |
| `--tta` | 水平翻转测试时增强 | 推理两次取平均，稳定提 0.5–1.5 个点，零训练成本 |
| `--eval_ckpt` | 只评估不训练 | Day 9 在官方测试集上跑最终结果专用 |
| `train_log.csv` | 逐轮日志 | 画训练曲线、做展示 PPT 直接用 |

---

### 1.5 train_cls.py — 分类训练（任务 B/C/D/E）

**任务目标**：输入一张超声图 → 输出它属于哪一类。四个任务共用这一个脚本，靠 `--task_col` 和 `--num_classes` 切换。

| 任务 | 命令 |
|---|---|
| B FNAC (3类) | `--task_col fnac --num_classes 3` |
| C PTC (2类) | `--task_col ptc --num_classes 2` |
| D 良恶性 (2类) | `--task_col benign_malignant --num_classes 2` |
| E TI-RADS (5类) | `--task_col ti_rads --num_classes 5` |

**为什么用五折交叉验证而不是单次划分**：
ThyroidXL 的少数类可能只有几十个样本。单次划分时，验证集里某个类可能只有 3 个样本，F1 完全由运气决定，今天 0.67 明天 0.33，你根本没法判断改动是否有效。五折 CV 让**每个样本都被验证一次**，得到的 OOF（Out-Of-Fold）分数方差小得多，是可信的决策依据。

**代码结构**：

```
read_image()          通用读图 → uint8 RGB（单通道复制成3通道，复用ImageNet权重）
build_tf()            训练/验证两套不同的变换（关键：训练才增强）
ClsDataset            标准 PyTorch Dataset
build_model()         resnet34/50, efficientnet_b0/b3, convnext_tiny，新旧API兼容
class_weights_from()  逆频率类别权重
balanced_sampler()    均衡采样器（另一种平衡手段）
predict_probs()       推理出概率，支持翻转 TTA
train_fold()          单折训练：早停按 Macro F1，存 foldK_best.pt
main()                StratifiedGroupKFold 五折 + OOF 汇总 + 逐类报告 + 混淆矩阵
```

**这一版修掉的三个问题**：

| 问题 | 原版 | 后果 | 现在 |
|---|---|---|---|
| **API 弃用** | `models.resnet50(pretrained=True)` | torchvision ≥0.15 报错或警告，新版直接 `TypeError` | `weights=ResNet50_Weights.DEFAULT`，带老版本 fallback |
| **训练无增强** | 训练和验证用同一套 `transforms` | 小数据集上 3 轮就过拟合，训练 loss 掉到 0.01，验证纹丝不动 | 训练用 `RandomResizedCrop + Flip + Rotation + ColorJitter + RandomErasing` |
| **不处理不平衡** | 裸 `CrossEntropyLoss()` | 模型全预测多数类，Macro F1 惨不忍睹 | 默认开 `class_weight`（逆频率），可选 `balanced_sampler` |

**新增的关键输出**：脚本跑完会打印

```
=== OOF 整体（更可信的单一数字）===
{"macro_f1": 0.7241, "balanced_accuracy": 0.7108, "accuracy": 0.8332}

逐类报告:
              precision  recall  f1-score  support
  Bethesda_II    0.8912  0.9203    0.9055      452
 Bethesda_III    0.5124  0.4310    0.4682      116     <- 少数类崩了，重点攻这个
  Bethesda_V     0.7431  0.7020    0.7220      198

混淆矩阵 (行=真值, 列=预测):
[[416  28   8]
 [ 41  50  25]
 [ 10  49 139]]
```

**这三段输出就是你们后面所有优化的抓手**——不要只盯着总分，要看**哪一类在崩、被误判成了什么**。上面这个例子中 III 类大量被误判成 II 和 V，说明模型对"不确定类"缺乏判别能力，可以针对性做 focal loss 或类别重采样。

还会保存 `oof_predictions.csv`，把预测错的样本挑出来肉眼看图——**错例分析是提分最快的手段之一**，也是展示环节的高分素材。

---

### 1.6 一次训练里数据是怎么流动的

```
metadata.csv
    │
    ├─ split_dataset.py (按患者分组)
    │       ├──> train.csv ──┐
    │       └──> val.csv ────┤
    │                        ▼
    │              ┌──────────────────┐
    │              │  Dataset 读一行  │  {"image": "a.png", "mask": "a_m.png"}
    │              └────────┬─────────┘
    │                       ▼
    │              ┌──────────────────┐
    │              │  Transforms      │  读图→归一化→resize→【增强】→张量
    │              └────────┬─────────┘   (image 和 mask 同步！)
    │                       ▼
    │              ┌──────────────────┐
    │              │  DataLoader      │  攒成一个 batch (B,1,256,256)
    │              └────────┬─────────┘
    │                       ▼
    │              ┌──────────────────┐
    │              │  Model (UNet)    │  → logits (B,1,256,256)
    │              └────────┬─────────┘
    │                       ▼
    │         ┌─────────────┴──────────────┐
    │         ▼                            ▼
    │   训练：算 loss → 反传 → 更新    验证：sigmoid→阈值→算Dice
    │                                       │
    └────────────────────────────────────  ▼
                                      比历史最优好？→ 存 best.pt
```

---

## 二、拿到数据集后的 8 步流程

> 每一步都给了可直接复制的命令。**严格按顺序做，不要跳步。**

### Step 0 — 环境准备（30 分钟，Day 1 上午）

```bash
# 建独立环境，别污染系统 Python
conda create -n thyroid python=3.10 -y
conda activate thyroid

# 先装 PyTorch（去官网选对应 CUDA 版本，这里以 cu121 为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 再装其他
pip install -r requirements.txt

# 验证 GPU 可用 —— 输出必须是 True
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 验证指标代码
cd src && python metrics.py
```

**如果 `CUDA: False`**：先解决这个再往下走。CPU 训练一轮可能要 40 分钟，10 天根本跑不完。没有本地 GPU 就立刻去申请 AutoDL / 阿里云 / Colab Pro，这是 Day 1 的最高优先级。

---

### Step 1 — 数据体检（1 小时，Day 1 下午）

```bash
python src/inspect_data.py --root /data/ThyroidXL --meta /data/ThyroidXL/metadata.csv \
       --patient_col patient_id --sample 30 --out data_report.txt
```

**把 `data_report.txt` 发到组内群里**，全组一起看，当场确认这 5 件事：

| # | 要确认的 | 填进哪里 |
|---|---|---|
| 1 | 患者 ID 列的真实列名 | `--patient_col` |
| 2 | 图像路径列 / mask 路径列的列名 | `--image_col` / `--mask_col` |
| 3 | 四个任务的标签列名 + 各自类别数 | `--task_col` / `--num_classes` |
| 4 | 图像典型尺寸 | `--img_size`（建议取接近的 2 的幂：224/256/320） |
| 5 | 各任务的类别不平衡程度 | 决定是否开 `--class_weight 1` |

---

### Step 2 — 整理 metadata.csv（1–2 小时，Day 1 晚）

不管官方给的是什么格式，**统一整理成一张扁平的 CSV**，一行一张图：

```csv
image,mask,patient_id,fnac,ptc,benign_malignant,ti_rads
/data/img/001_1.png,/data/mask/001_1.png,P001,Bethesda_II,non_ptc,benign,3
/data/img/001_2.png,/data/mask/001_2.png,P001,Bethesda_II,non_ptc,benign,3
/data/img/002_1.png,/data/mask/002_1.png,P002,Bethesda_V,ptc,malignant,5
```

**规则**：
- 路径写**绝对路径**，省得后面被工作目录坑
- 某个任务没有标签就留空，`train_cls.py` 会自动 `dropna` 掉
- **先做一次路径存在性校验**，别等训练到第 500 个 batch 才崩：

```python
import pandas as pd, os
df = pd.read_csv("data/metadata.csv")
for col in ["image", "mask"]:
    miss = df[~df[col].apply(os.path.exists)]
    print(f"{col}: 缺失 {len(miss)} 条")
    if len(miss): print(miss[col].head().tolist())
```

---

### Step 3 — 切分训练/验证集（10 分钟，Day 2 上午）

```bash
python src/split_dataset.py --csv data/metadata.csv --patient_col patient_id \
       --out_dir data/splits --val_ratio 0.15
```

**验证切分正确性**（务必跑，这是防泄露的最后一道闸）：

```python
import pandas as pd
tr = pd.read_csv("data/splits/train.csv"); va = pd.read_csv("data/splits/val.csv")
overlap = set(tr.patient_id) & set(va.patient_id)
print("重叠患者数:", len(overlap))     # 必须是 0
assert len(overlap) == 0, "数据泄露！切分有问题"
```

---

### Step 4 — 冒烟测试（20 分钟，Day 2 上午）⚠️ 最重要的一步

**不要跳过这一步。** 目的是用 2 分钟发现所有低级错误，而不是用 8 小时。

```bash
cd src

# 分割：20 张图跑 2 轮
python train_seg.py --limit 20 --epochs 2 --batch_size 2 --num_workers 0

# 分类：40 张图跑 2 轮（先拿最简单的二分类试）
python train_cls.py --task_col benign_malignant --num_classes 2 \
       --limit 40 --epochs 2 --batch_size 4 --n_folds 2 --num_workers 0
```

**通过标准**：能跑完、能打印出 Dice 和 Macro F1 数字、不报错。**分数多难看都无所谓**（20 张图 2 轮，Dice 0.1 很正常）。

> `--num_workers 0` 是 Windows 上的保险做法，多进程 DataLoader 在 Windows 容易出奇怪的错。正式训练时 Linux 可以开到 4–8。

---

### Step 5 — 分割 baseline 正式训练（Day 3）

```bash
python train_seg.py --arch unet --img_size 256 --batch_size 8 \
       --epochs 60 --lr 1e-3 --patience 15
```

**边跑边看**，健康的曲线长这样：

```
ep 001 | loss 0.8912 | dice 0.1204 ...     <- 开局很低，正常
ep 005 | loss 0.4521 | dice 0.5533 ...     <- 快速爬升
ep 020 | loss 0.2103 | dice 0.7812 ...     <- 增速放缓
ep 045 | loss 0.1521 | dice 0.8203 ...     <- 进入平台期
```

**Baseline 的合理预期**：超声结节分割 Dice 落在 **0.75–0.85** 是正常水平。低于 0.6 说明有问题（见第五节排查）。

---

### Step 6 — 分类 baseline 正式训练（Day 3–4，与 Step 5 并行）

**注意任务难度差异巨大，按这个顺序做**：

```bash
# 先做最简单的（二分类，类别相对均衡，最容易出结果、建立信心）
python train_cls.py --task_col benign_malignant --num_classes 2 --arch resnet50 --epochs 30 --tta

# 再做 PTC 二分类
python train_cls.py --task_col ptc --num_classes 2 --arch resnet50 --epochs 30 --tta

# 然后 TI-RADS 五分类
python train_cls.py --task_col ti_rads --num_classes 5 --arch resnet50 --epochs 35 --tta

# 最后攻最难的 FNAC 三分类
python train_cls.py --task_col fnac --num_classes 3 --arch resnet50 --epochs 35 --tta
```

**各任务的合理预期**（Macro F1）：

| 任务 | Baseline 合理区间 | 难度说明 |
|---|---|---|
| D 良恶性 | 0.75 – 0.85 | 最容易，超声征象与良恶性相关性强 |
| C PTC | 0.72 – 0.82 | 与良恶性高度相关，难度接近 |
| E TI-RADS | 0.45 – 0.60 | 五类且相邻级别本身就模糊，人类医生一致性也不高 |
| B FNAC | 0.40 – 0.58 | **最难**。FNAC 是细胞学结果，超声图像与它的相关性本来就弱 |

> 这个预期很重要：**如果 FNAC 只有 0.45，那不是你们做错了，而是任务本身的天花板就低。** 展示时把这一点讲清楚，比硬吹分数更专业。

---

### Step 7 — 提点循环（Day 5–8）

参照第三节，**一次只改一个变量**，改完记录到实验表。

---

### Step 8 — 测试集封板（Day 9）⚠️ 只能跑一次

```bash
# 分割：用验证集搜出来的最佳阈值
python train_seg.py --eval_ckpt checkpoints/seg/best.pt \
       --test_csv data/test.csv --thresh 0.45 --tta

# 分类：五折权重集成
python train_cls.py --task_col fnac --num_classes 3 --test_csv data/test.csv \
       --eval_ckpt checkpoints/cls/fnac/fold0_best.pt,checkpoints/cls/fnac/fold1_best.pt,checkpoints/cls/fnac/fold2_best.pt,checkpoints/cls/fnac/fold3_best.pt,checkpoints/cls/fnac/fold4_best.pt \
       --tta
```

**铁律**：
- 跑之前，所有超参、阈值、模型选择**必须已经全部在验证集上定死**
- 跑完的数字**直接写进报告**，不管好看不好看
- 觉得不满意想回去改参数再跑一次？**这就是测试集污染**，违反须知，也是学术诚信问题

**把命令和输出原样截图存档**，展示时作为可复现性证据。

---

## 三、训练质量提升：按投入产出比排序

> 时间只剩 10 天。**严格按这个顺序做**，第一梯队没做完不要碰第三梯队。

### 3.1 第一梯队：必做，收益最大

#### ① 确认没有数据泄露（收益：避免 -0.2 的灾难）

不是提分，是**避免灾难**。做 Step 3 里的重叠校验，5 分钟，一劳永逸。

#### ② 输入分辨率：256 → 320/384（收益：Dice +0.02~0.05）

医学影像里**分辨率经常比模型架构更重要**。甲状腺结节的关键征象——微钙化、边缘毛刺——在 224×224 下可能只有几个像素，直接被抹掉了。

```bash
python train_seg.py --img_size 384 --batch_size 4   # 分辨率翻倍要减小 batch
```

显存不够就减 batch_size，用**梯度累积**补回等效 batch。这是 ROI 最高的单项改动。

#### ③ 类别不平衡处理（收益：Macro F1 +0.05~0.15，少数类任务尤其明显）

三个手段，从轻到重：

| 手段 | 命令 | 说明 |
|---|---|---|
| 逆频率类别权重 | `--class_weight 1`（默认已开） | 最温和，先用这个 |
| 均衡采样 | `--balanced_sampler 1` | 更激进，少数类被重复采样。**和 class_weight 别同时全开**，容易过度补偿 |
| Focal Loss | 需改代码 | 让模型专注于难分样本 |

**判断方法**：看逐类 F1 报告。如果少数类 F1 < 0.3 而多数类 > 0.8，说明补偿不够，往激进方向调。

#### ④ 数据增强（收益：Macro F1/Dice +0.03~0.08）

ThyroidXL 的规模对深度学习来说不算大，**过拟合几乎必然发生**。新版脚本里已经默认开好了：

| 增强 | 分割 | 分类 | 医学意义 |
|---|---|---|---|
| 水平翻转 | ✅ | ✅ | 甲状腺左右叶对称，翻转合理 |
| 旋转 ±15° | ✅ | ✅ | 模拟探头角度差异 |
| 缩放 0.85–1.15 | ✅ | ✅ | 模拟不同深度设置 |
| 亮度/对比度抖动 | ✅ | ✅ | 模拟不同超声机、不同增益 |
| 高斯噪声/模糊 | ✅ | — | 模拟超声散斑噪声 |
| RandomErasing | — | ✅ | 防止模型死盯某个局部特征 |

⚠️ **不要做垂直翻转**。超声图像有固定的上下方向（皮肤在上、气管在下），垂直翻转会产生解剖学上不存在的图像，反而伤害性能。

#### ⑤ 阈值搜索 + TTA（收益：Dice +0.01~0.03，零成本）

已经内置了。`train_seg.py` 训练结束会自动搜阈值，记下输出的最佳阈值，评测时用 `--thresh` 传进去。分类加 `--tta` 即可。

**这是纯白捡的分**，没有任何理由不做。

#### ⑥ 五折集成（收益：Macro F1 +0.02~0.04）

`train_cls.py` 本来就训了 5 个模型，评测时把 5 个权重都传进 `--eval_ckpt`（逗号分隔），脚本会自动做概率平均。**同样是白捡的分**。

---

### 3.2 第二梯队：有时间就做

#### ⑦ 换更强的骨干网络（收益：+0.01~0.04）

```bash
# 分割
python train_seg.py --arch segresnet     # 通常比 unet 强一点
python train_seg.py --arch unetpp        # 参数多，小数据集上不一定更好

# 分类
python train_cls.py --arch efficientnet_b3 --img_size 300 ...
python train_cls.py --arch convnext_tiny ...
```

**注意**：数据量不大时，**更大的模型不一定更好**。ResNet50 往往就是甜点位。别一上来就 ViT-Large。

#### ⑧ 用分割结果辅助分类（收益：+0.03~0.08，且是展示亮点）

这正好命中须知里鼓励的"**分割与分类联合建模**"，性价比很高。三种做法，从简单到复杂：

**做法 A（最简单，2 小时可完成）**：用预测的 mask 把结节区域裁出来，只把 ROI 喂给分类器。
> 好处：去掉大量无关背景，分类器不用自己学"结节在哪"。经验上二分类任务能涨 3–5 个点。
> 实现：在 `ClsDataset.__getitem__` 里，读 mask → 取 bbox → 外扩 20% → crop → resize。

**做法 B（半天）**：原图 + mask 拼成双通道输入分类网络。
> 需要把 ResNet 第一层 conv 从 3 通道改成 4 通道（原 3 通道权重保留，新通道初始化为 0）。

**做法 C（1–2 天，展示最亮眼）**：共享 encoder 的多任务网络。
> 一个 encoder + 一个分割 decoder + 四个分类 head，联合训练，loss 加权求和。
> 好处：四个分类任务互相当正则，分割任务提供的定位信息直接反哺分类。**这是须知明确鼓励的方向，展示时是最大加分项。**
> 风险：调 loss 权重比较费时间。**建议 Day 6–7 有余力再上，不要拿它当主线。**

#### ⑨ 错例分析驱动改进（收益：不确定，但信息量最大）

拿 `oof_predictions.csv`，把预测错的样本按类别筛出来，**打开图片肉眼看**：

- 错的是不是集中在某台机器/某个中心的图像？→ 加针对性增强
- 错的是不是都是小结节？→ 提高分辨率或做 ROI 裁剪
- 错的是不是标注本身就有争议？→ 这是任务上限，报告里说明

这一步产出的洞察，是展示环节最能体现"你们真的在做研究"的部分。

---

### 3.3 第三梯队：冲分/加分项

| 手段 | 收益 | 成本 | 说明 |
|---|---|---|---|
| 外部数据预训练 | +0.02~0.06 | 1–2 天 | 用 DDTI / TN3K / TNSCUI 等公开甲状腺超声数据集做预训练再迁移。**须知明确允许，但展示时必须说明来源与用法** |
| nnU-Net | +0.02~0.05 | 1 天（含配置） | 医学分割的强 baseline，自动配置。但学习成本和训练时长都高，**10 天里不建议当主线** |
| Grad-CAM 可视化 | 0（不提分） | 2 小时 | **展示强加分**。证明模型关注的是结节而不是图像角落的文字标注 |
| 模型集成（不同架构） | +0.01~0.03 | 看时间 | ResNet + EfficientNet 概率平均 |
| 自监督预训练 | 不确定 | 3 天+ | 10 天里**不建议**，风险太高 |

**关于 Grad-CAM 我要特别强调**：它虽然不提分，但成本极低、展示效果极好。如果热力图显示模型在看结节区域，说明模型学对了；如果在看图像角落——那说明它学到了"某台机器的标注水印和恶性相关"这种捷径特征，这个发现本身就是一个很有价值的汇报点。

---

## 四、超参速查表

| 超参 | 分割推荐 | 分类推荐 | 调整逻辑 |
|---|---|---|---|
| `img_size` | 256 → 320 → 384 | 224 → 288 → 320 | 越大越好但受显存限制；**优先级最高** |
| `batch_size` | 8（256时）/ 4（384时） | 32（224时）/ 16（320时） | 塞满显存的 80%；太小 BN 不稳 |
| `lr` | 1e-3（从头训） | 3e-4（预训练微调） | 微调必须比从头训小一个量级 |
| `epochs` | 60–100 | 25–40 | 有早停兜底，可以设大点 |
| `weight_decay` | 1e-5 | 1e-4 | 过拟合就往大调 |
| `patience` | 15 | 8 | 分割收敛慢，耐心给足 |
| `label_smoothing` | — | 0.05–0.1 | 标签有噪声时（FNAC/TI-RADS）建议开 |
| 优化器 | AdamW | AdamW | 医学影像上基本是默认选择 |
| 调度器 | CosineAnnealing | CosineAnnealing | 简单有效，不用调 |

**调参三原则**：
1. **一次只改一个变量**，否则涨了跌了你都不知道是谁干的
2. **固定随机种子**（脚本已固定 42），不然波动会被误认为是改进
3. **改动带来的提升 < 0.01 就当作噪声**，不要为此浪费时间

---

## 五、故障排查手册

### Q1 Dice 一直是 0 或接近 0

按顺序排查：

| 检查 | 方法 |
|---|---|
| mask 是不是全黑 | `inspect_data.py` 的前景占比输出，看是不是 0 |
| mask 取值范围 | 有的 mask 是 0/255，有的是 0/1。脚本用 `ScaleIntensity` + `>0.5` 处理，但如果 mask 是 0/1 且被归一化后全变 0/1 之外的值，就会出问题 |
| image 和 mask 是否配对 | **随机抽 5 组，画在一起肉眼看**。这是最直接的验证 |
| 前景太小 | 前景占比 <1% 时，模型全预测背景 loss 也很低。改用 `--loss dicefocal` |

**可视化验证代码**（强烈建议 Day 2 就跑一次）：

```python
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
df = pd.read_csv("data/splits/train.csv")
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i in range(5):
    img = Image.open(df.iloc[i]["image"]).convert("L")
    msk = Image.open(df.iloc[i]["mask"]).convert("L")
    axes[0, i].imshow(img, cmap="gray"); axes[0, i].axis("off")
    axes[1, i].imshow(img, cmap="gray")
    axes[1, i].imshow(msk, alpha=0.4, cmap="Reds"); axes[1, i].axis("off")
plt.tight_layout(); plt.savefig("check_pairs.png", dpi=100)
```

**红色区域必须正好盖在结节上**。盖歪了 = 图文件和 mask 文件配对错了，回去检查 metadata.csv。

---

### Q2 训练 loss 一直降，验证指标不动或下降

**典型过拟合**。按顺序处理：

1. 加强增强（`ColorJitter` 幅度调大、`RandomErasing` 概率调高）
2. 加大 `weight_decay`（1e-4 → 5e-4）
3. 换小一点的模型（resnet50 → resnet34）
4. 检查是不是数据量太小（某个任务筛完 `dropna` 只剩几百条？）

---

### Q3 CUDA out of memory

按这个顺序减：

```
batch_size 减半  →  img_size 降一档  →  换小模型  →  梯度累积
```

**梯度累积**（保持等效 batch 不变）：

```python
accum = 4
for i, batch in enumerate(loader):
    with autocast():
        loss = loss_fn(model(x), y) / accum
    scaler.scale(loss).backward()
    if (i + 1) % accum == 0:
        scaler.step(opt); scaler.update(); opt.zero_grad()
```

---

### Q4 Macro F1 远低于 Accuracy

说明**少数类完全没学会**。看混淆矩阵——如果某一行几乎全部落到别的列上，就是那一类崩了。

处理：开 `--balanced_sampler 1`，或改 Focal Loss，或考虑把极少数类合并（**但要在报告里明确说明**）。

---

### Q5 五折之间分数差异很大（比如 0.72 / 0.51 / 0.68 / 0.75 / 0.55）

三种可能：
1. **数据量太小**，每折验证集只有几十个样本 → 正常现象，看 OOF 整体分数即可
2. **某些患者是离群点** → 错例分析看看
3. **训练不稳定** → 降低学习率，或增加 `epochs` + 早停耐心

---

### Q6 Windows 上 DataLoader 报奇怪的错

设 `--num_workers 0`。Windows 的多进程 spawn 机制和 PyTorch DataLoader 配合经常出问题。慢一点但稳。

---

## 六、实验记录模板

**组内共享一张表格（腾讯文档/飞书），每次实验必须填。** 这既是调参依据，也是最后写报告的原始素材。

| ID | 日期 | 负责人 | 任务 | 模型 | img_size | 改动点 | 验证分数 | 结论 |
|---|---|---|---|---|---|---|---|---|
| S01 | 8/10 | 张三 | A分割 | UNet | 256 | baseline | Dice 0.781 | 基线 |
| S02 | 8/11 | 张三 | A分割 | UNet | 384 | 提分辨率 | Dice 0.812 | ✅ 采纳 +0.031 |
| S03 | 8/11 | 张三 | A分割 | SegResNet | 384 | 换架构 | Dice 0.819 | ✅ 采纳 +0.007 |
| S04 | 8/12 | 张三 | A分割 | SegResNet | 384 | +阈值0.45+TTA | Dice 0.834 | ✅ 采纳 +0.015 |
| C01 | 8/10 | 李四 | D良恶性 | R50 | 224 | baseline | F1 0.762 | 基线 |
| C02 | 8/11 | 李四 | D良恶性 | R50 | 224 | +class_weight | F1 0.791 | ✅ 采纳 |
| C03 | 8/12 | 李四 | D良恶性 | R50 | 320 | +ROI裁剪 | F1 0.845 | ✅ 采纳 +0.054 |

**填表纪律**：
- 一行只对应**一个改动**
- "结论"列只写 ✅采纳 / ❌放弃 / ⏸待定
- 提升 <0.01 的一律标 ❌，不要自欺欺人

---

## 七、10 天里最容易犯的 5 个错

| # | 错误 | 后果 | 预防 |
|---|---|---|---|
| 1 | 跳过冒烟测试，直接开大训练 | 8 小时后发现路径写错 | `--limit 20 --epochs 2` 永远先跑 |
| 2 | 按图像随机切验证集 | 验证 0.91 → 测试 0.63，Day9 当场崩溃 | 按患者分组 + 重叠校验 |
| 3 | 只看 Accuracy | 少数类全崩还以为自己很强 | 一切决策以 Macro F1 为准 |
| 4 | 五个任务同时铺开、都做一半 | Day10 没有一个能完整展示 | **先把良恶性这条最容易的线端到端做完整**，包括训练+评测+可视化+PPT，建立模板后复制到其他任务 |
| 5 | Day8 才想起来做展示材料 | 结果再好也讲不清楚 | 从 Day3 开始，每天顺手截图存曲线和可视化 |

---

## 附：最小可行路径（如果时间真的不够）

万一进度落后，**保底目标**按这个优先级砍：

1. ✅ 任务 A 分割 UNet baseline + Dice/IoU/HD95 → **必须有**
2. ✅ 任务 D 良恶性分类 ResNet50 baseline + Macro F1 → **必须有**
3. ✅ 任务 C / E / B 用同一套代码换个 `--task_col` 跑一遍 → **命令都一样，成本极低，一定要跑**
4. ⭕ 数据分析与错例分析 → 有它才像"研究"而不是"跑代码"
5. ⭕ Grad-CAM 可视化 → 2 小时成本，展示效果最好
6. ⏸ 多任务联合建模 → 有余力才做

**一个完整跑通、指标规范、分析扎实的 baseline，评价远高于一个分数虚高但有数据泄露的花架子。**

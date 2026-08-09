# ThyroidXL Summer Camp — 10 天作战计划

> 适用场景：零进度、剩 10 天、4–5 人小组、医学影像深度学习（多数成员非 DL 专家）
> 核心策略：**先跑通端到端 baseline，再谈刷分；分割与分类并行；多任务联合是加分项不是必选项**

---

## 一、铁律（每天开工前默念）

1. 只用 **ThyroidXL 官方数据集 + 官方 train/test 划分**。
2. 验证集若自己划，**必须按患者/病灶划分**（group split），禁止按图像随机划分（会数据泄露）。
3. **官方测试集严禁**用于训练 / 人工标注 / 伪标签 / 反复调参。
4. 评测口径以须知为准：分割报 `Dice / IoU / HD95`；分类报 `Macro F1 / Balanced Accuracy / Accuracy`。
5. 外部数据可用，但展示时必须说明来源、用法、标签映射、剔除原因。

---

## 二、10 天日程

### Day 1（今天）— 环境与数据到位
- [ ] 组长建 git 仓库 + `requirements.txt` + 统一目录结构
- [ ] 确认数据集获取渠道并下载到本地（如官方提供/公开发表版本）
- [ ] 全员跑通：`import torch, monai, sklearn` 无误，确认 GPU 可用
- 产出：env ready + 数据落地

### Day 2 — 数据探查 + 切分
- [ ] 写数据探查脚本：图像尺寸分布、mask 覆盖率、各标签样本数/类别平衡、患者↔图像映射
- [ ] 用 `split_dataset.py` 按患者划分 val（如 85/15）
- [ ] 统一目录：`data/`, `src/`, `checkpoints/`, `results/`, `notebooks/`
- 产出：data_report + train/val 切分文件

### Day 3–4（并行两路）— baseline 跑通
- [ ] 分割线（2 人）：`train_seg.py` MONAI UNet，能 forward + 出 mask + 算 Dice/IoU/HD95
- [ ] 分类线（2 人）：`train_cls.py` ResNet，覆盖 B/C/D/E 四个任务，能 forward + 出 Macro F1
- 目标：**先能跑，不追求精度**
- 产出：两条可运行 pipeline

### Day 5 — 锁定基线数值
- [ ] 分割：val 上 Dice/IoU/HD95 基线
- [ ] 分类：五折 CV 的 Macro F1 / Balanced Acc / Acc 基线
- [ ] 固定评测脚本（与须知指标完全一致），之后所有结果都走同一脚本
- 产出：baseline 数值表

### Day 6–7（进阶，二选一/并行）— 提点
- [ ] 数据增强：亮度/对比度/弹性形变/噪声（超声常用）
- [ ] 外部数据预训练：ImageNet 权重迁移 或 公开超声数据自监督
- [ ] 分割几何特征（纵横比/边界）喂分类，多任务雏形
- 产出：≥1 个改进点 + 与 baseline 的对比

### Day 8 — 联合建模 or 单任务冲分
- [ ] 若 baseline 稳：尝试共享 encoder + 分割头 + 多分类头
- [ ] 若时间紧：聚焦把 1–2 个任务刷高
- 产出：改进版结果

### Day 9 — 最终评估（关键日）
- [ ] 在**官方测试集**上跑最终评估（跑完即锁，禁止再调参）
- [ ] 汇总 5 任务指标表（分割 3 项 + 分类 3 项 ×4 任务）
- [ ] 跑可解释性：如 Grad-CAM 热力图（展示加分）
- 产出：final metrics 表

### Day 10 — 展示材料
- [ ] 写报告/PPT：方法、实验、指标、外部数据说明、可解释性
- [ ] 组内彩排，确认口径一致
- 产出：展示材料

---

## 三、团队分工（4–5 人建议）

| 角色 | 人数 | 职责 |
|---|---|---|
| 组长/统筹 | 1 | 仓库、进度、统一评测脚本、对外沟通 |
| 数据/预处理 | 1 | 下载、探查、切分、增强、外部数据整理 |
| 分割线 | 1–2 | 任务 A（UNet/nnU-Net） |
| 分类线 | 1–2 | 任务 B/C/D/E（ResNet/ViT + 五折 CV） |
| 实验/展示 | 1（可兼任） | 指标汇总、可视化、PPT |

---

## 四、风险预案（按优先级砍）

- 第 5 天 baseline 没跑通 → **砍多任务**，保 5 个独立任务全部跑通端到端
- 外部数据整理卡住 → 可省，先用 ImageNet 预训练权重
- 指标不理想 → 展示重"方法合理性 + 误差分析"，轻"绝对分数"
- GPU 不够 → 缩小图像分辨率（如 256×256）、减小 batch、用混合精度

---

## 五、统一指标速查

| 任务 | 必报 | 可选 |
|---|---|---|
| A 分割 | Dice, IoU, HD95 | — |
| B FNAC | Macro F1, Balanced Acc, Acc | AUROC, AP, 混淆矩阵 |
| C PTC | Macro F1, Balanced Acc, Acc | AUROC, Sensitivity, Specificity |
| D 良恶性 | Macro F1, Balanced Acc, Acc | AUROC, 混淆矩阵 |
| E TI-RADS | Macro F1, Balanced Acc, Acc | 各类别 F1, 推理时间 |

# 视触觉多模态学习实验项目

> 基于偏信息分解（PID）理论的视触觉协同表征学习研究

## 📋 项目概述

本项目实现了三个视触觉多模态学习模型（MVitAC, CoMM, Masked_CoMM）在 Calandra 机器人抓取数据集上的完整实验流程，包括：

- **PID 探测实验**：量化冗余项 R、唯一项 U_v/U_t、协同项 S
- **视觉遮挡鲁棒性实验**：评估模型在视觉信息缺失下的性能
- **CKA 相似度分析**：对比不同模型的表征结构
- **跨物体泛化实验**：验证模型对未见物体的泛化能力

---

## 🏗️ 项目结构

```
multi/
├── CoMM/                          # CoMM 基准模型
│   ├── dataset/                   # 数据集加载
│   ├── models/                    # 模型架构
│   ├── pl_modules/                # PyTorch Lightning 模块
│   ├── evaluation/                # 评估工具
│   ├── probe_u_tac.py            # 材质分类（U_t）
│   ├── probe_synergy.py.fixed    # 抓取成功预测（S）
│   └── main_calandra.py          # 训练脚本
│
├── Masked_CoMM/                   # Masked_CoMM 改进模型
│   ├── [结构同 CoMM]
│   ├── linear_probe.py           # 线性探测评估
│   └── [渐进式掩码相关代码]
│
├── mvitac/                        # MVitAC 对比基线
│   ├── data_aug/                 # 数据增强
│   ├── model.py                  # 模型定义
│   ├── linear_probe.py           # 线性探测
│   ├── probe_synergy.py          # 协同项探测
│   ├── evaluate_visual_occlusion.py              # 视觉遮挡实验
│   └── evaluate_visual_occlusion_grasping.py     # 抓取遮挡实验
│
├── docs/                          # 实验文档与分析
│   ├── grasping_occlusion_analysis.md            # 抓取遮挡分析
│   ├── multi_occlusion_analysis_final.md         # 多比例遮挡分析
│   ├── robustness_experiments_design.md          # 鲁棒性实验设计
│   ├── MVITAC_GRASPING_BUG_FIX.md               # Bug修复文档
│   └── RECOVERY_SUMMARY.md                       # 文件恢复记录
│
├── cka_results/                   # CKA 分析结果
│   ├── cka_matrix_*.png          # CKA 相似度矩阵
│   └── cka_diagonal_*.png        # CKA 对角线图
│
├── cka_analysis_pairwise.py      # CKA 分析脚本
├── R_U_S.md                       # PID 理论说明
└── README.md                      # 本文件
```

---

## 🔬 核心理论：偏信息分解（PID）

### 理论背景

传统的多模态学习方法（如 CLIP, MViTac）主要学习模态间的**共享信息**（冗余项 R），而忽略了多模态交互的其他方式。本项目基于 **偏信息分解（Partial Information Decomposition, PID）** 理论，将两个模态 X_v（视觉）和 X_t（触觉）关于任务 Y 的互信息分解为四个独立项：

```
I(X_v, X_t; Y) = R + U_v + U_t + S
```

其中：
- **R (Redundancy)**: 冗余项 - 两个模态共享的信息（如物体形状）
- **U_v (Uniqueness_visual)**: 视觉唯一项 - 仅视觉可感知的信息（如颜色）
- **U_t (Uniqueness_tactile)**: 触觉唯一项 - 仅触觉可感知的信息（如材质）
- **S (Synergy)**: 协同项 - 仅在两个模态联合时才能提取的信息（如抓取成功预测）

### 三个模型的对比

| 模型 | 架构 | 训练策略 | 理论优势 | 理论劣势 |
|------|------|---------|---------|---------|
| **MVitAC** | 双分支 ResNet18 + 对齐损失 | 模态内对比 + 模态间对比 | 保留 U_v, U_t | 忽略 S，对齐损失刚性 |
| **CoMM** | 双分支 ResNet18 + Fusion Transformer | 融合后对比学习 | 理论上保留 R+U_v+U_t+S | 缺少信息瓶颈，易过拟合 |
| **Masked_CoMM** | CoMM + 渐进式掩码 | 融合后对比 + 30%-60%掩码 | 激活 S，提升鲁棒性 | 训练复杂度高 |

---

## 📊 实验设计

### 1. PID 探测实验

通过四个线性探测任务量化 PID 四个分量：

| 任务 | PID分量 | 标签 | 评估模态 | 预期结果 |
|------|---------|------|---------|---------|
| **物理类别识别** | R | Form (cube/sphere/cylinder) | 视觉、触觉、融合 | 融合 > 单模态 |
| **颜色分类** | U_v | Color (6类) | 视觉、触觉、融合 | 视觉 >> 触觉 |
| **材质分类** | U_t | Material (plastic/metal/soft) | 视觉、触觉、融合 | 触觉 >> 视觉 |
| **抓取成功预测** | S | Success/Failure | 视觉、触觉、融合 | 融合 >> 单模态 |

**评估协议**: 测试集线性探测（Test-set Linear Probing）
- 冻结预训练的特征提取器
- 在测试集上划分 train/val (80%/20%)
- 仅训练线性分类器（60 epochs, lr=1e-3）

### 2. 视觉遮挡鲁棒性实验

评估模型在视觉信息缺失下的性能：

- **遮挡方式**: Patch级别随机遮挡（16×16 patch）
- **遮挡比例**: 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%
- **遮挡对象**: 仅视觉模态（RGB图像）
- **评估任务**: 抓取成功/失败二分类

### 3. CKA 相似度分析

使用 Centered Kernel Alignment (CKA) 分析不同模型的表征相似度：

- **对比组合**:
  - MVitAC vs CoMM
  - MVitAC vs Masked_CoMM
  - CoMM vs Masked_CoMM
- **分析维度**: 逐层 CKA 相似度矩阵

---

## 🚀 快速开始

### 环境配置

```bash
# 创建 conda 环境
conda create -n multi python=3.8
conda activate multi

# 安装依赖（以 CoMM 为例）
cd CoMM
pip install -r requirements.txt
```

### 数据集准备

```bash
# Calandra 数据集路径
DATA_ROOT=/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise

# 数据集结构
calandra_objects_split_object_wise/
├── train/          # 32个物体类别
└── test/           # 8个未见物体类别
```

### 运行实验

#### 1. PID 探测实验

```bash
# CoMM - 材质分类（U_t）
cd CoMM
python probe_u_tac.py

# MVitAC - 抓取成功预测（S）
cd mvitac
python probe_synergy.py
```

#### 2. 视觉遮挡实验

```bash
# MVitAC - 多比例遮挡
cd mvitac
python evaluate_visual_occlusion.py

# MVitAC - 抓取成功遮挡（50%）
python evaluate_visual_occlusion_grasping.py
```

#### 3. CKA 分析

```bash
# 成对模型对比
python cka_analysis_pairwise.py
```

---

## 📈 主要实验结果

### 1. PID 探测结果

| 模型 | R (Form) | U_v (Color) | U_t (Material) | S (Grasp) |
|------|----------|-------------|----------------|-----------|
| MVitAC | **81.36%** | 52.04% | 57.14% | 59.18% |
| CoMM | 64.80% | 72.96% | 76.53% | 70.92% |
| Masked_CoMM | 94.90% | **93.37%** | **96.43%** | **78.57%** |

**关键发现**:
- ✅ Masked_CoMM 在所有 PID 分量上均表现最佳
- ⚠️ CoMM 的冗余项 R 下降 16.56%（表征坍塌）
- ✅ Masked_CoMM 的渐进式掩码解决了 CoMM 的过拟合问题

### 2. 视觉遮挡鲁棒性结果

#### 无遮挡基准性能

| 模型 | Accuracy | F1-Score |
|------|----------|----------|
| MVitAC | 69.39% | 72.73% |
| Masked_CoMM | **75.51%** | **80.65%** |

#### 中度遮挡（30%-60%）

| 遮挡比例 | MVitAC F1 | Masked_CoMM F1 | 差距 |
|---------|-----------|----------------|------|
| 30% | 70.20% | **75.95%** | +5.75% |
| 40% | 74.02% | **75.95%** | +1.93% |
| 50% | 73.88% | **75.95%** | +2.07% |
| 60% | 70.83% | **75.95%** | +5.12% |

**关键发现**:
- ✅ Masked_CoMM 在 30%-60% 遮挡下性能**完全稳定**（F1=75.95%）
- ✅ 这正是训练时的掩码范围，验证了渐进式掩码的有效性

#### 极端遮挡（80%-90%）

| 遮挡比例 | MVitAC F1 | Masked_CoMM F1 | 差距 |
|---------|-----------|----------------|------|
| 80% | 1.87% | **27.40%** | +25.53% |
| 90% | 0.00% | **57.56%** | +57.56% |

**关键发现**:
- ⚠️ MVitAC 在 80%+ 遮挡下**完全崩溃**（F1→0%）
- ✅ Masked_CoMM 在 90% 遮挡下仍能维持 57.56% F1
- ✅ 证明了跨模态注意力的**触觉补偿能力**

### 3. CKA 相似度分析

详见 `cka_results/` 目录中的可视化结果。

---

## 📝 重要文档

### 实验分析文档

1. **[抓取遮挡分析](docs/grasping_occlusion_analysis.md)**
   - 50% 视觉遮挡下的详细性能分析
   - 混淆矩阵与分类指标解读

2. **[多比例遮挡最终分析](docs/multi_occlusion_analysis_final.md)**
   - 9个遮挡比例的完整性能曲线
   - 三个性能区间的深度分析
   - 模态依赖模式推断

3. **[鲁棒性实验设计](docs/robustness_experiments_design.md)**
   - 10种鲁棒性实验方案
   - 实验优先级与时间估算

4. **[MVitAC Bug修复](docs/MVITAC_GRASPING_BUG_FIX.md)**
   - random_split vs train_test_split 的关键差异
   - 特征-标签错位问题的诊断与修复

### 理论文档

5. **[PID理论说明](R_U_S.md)**
   - 偏信息分解的数学定义
   - Trifeatures 受控实验逻辑
   - Calandra 数据集迁移方案

---

## 🐛 已知问题与修复

### 问题 1: MVitAC 抓取实验异常指标（已修复 ✅）

**症状**: Precision=100%, Recall=0.83%, F1=1.65%

**原因**: 使用 `random_split` 导致特征-标签索引错位

**修复**: 改用 `train_test_split` 创建有序索引

详见: [MVITAC_GRASPING_BUG_FIX.md](docs/MVITAC_GRASPING_BUG_FIX.md)

### 问题 2: CoMM 探测文件 mask_prob 错误（已修复 ✅）

**症状**: `Key 'mask_prob' is not in struct`

**原因**: CoMM 不使用 mask 参数，但代码从 Masked_CoMM 复制时未删除

**修复**: 移除 mask 参数读取和使用

详见: `CoMM/PROBE_FIX_FINAL.md`

---

## 📚 模型 Checkpoint

### CoMM
```
/data1/czz/szh/CoMM_ckpt/2026-01-29-17:01/checkpoint-loss-epoch=94-val_loss=0.27.ckpt
```

### Masked_CoMM
```
/data1/czz/szh/Masked_CoMM_ckpt/2026-02-10-17-42/checkpoint-loss-epoch=79-val_loss=0.33.ckpt
```

### MVitAC
```
/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth
```

---

## 🎯 论文贡献总结

### 1. 理论贡献

- ✅ 提出渐进式掩码机制作为**显式信息瓶颈**
- ✅ 验证了 PID 理论在视触觉学习中的适用性
- ✅ 揭示了 CoMM 的表征坍塌问题及解决方案

### 2. 实验贡献

- ✅ 系统性的 PID 探测实验（R, U_v, U_t, S）
- ✅ 9个遮挡比例的鲁棒性评估
- ✅ 跨物体泛化实验（Object-wise Split）

### 3. 实际应用价值

- ✅ 真实机器人场景中视觉遮挡常见（30%-50%）
- ✅ Masked_CoMM 在这个范围内性能稳定
- ✅ 触觉补偿机制在极端遮挡下仍能发挥作用

---

## 📖 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@article{masked_comm_2026,
  title={Masked Communication-based Multimodal Learning for Visuo-Tactile Representation},
  author={Your Name},
  journal={Your Journal},
  year={2026}
}
```

---

## 🤝 贡献者

- 主要开发者: [Your Name]
- 指导教师: [Advisor Name]

---

## 📧 联系方式

如有问题或建议，请联系：
- Email: your.email@example.com
- GitHub Issues: [项目链接]

---

## 📄 许可证

本项目仅用于学术研究，未经许可不得用于商业用途。

---

**最后更新**: 2026年3月4日

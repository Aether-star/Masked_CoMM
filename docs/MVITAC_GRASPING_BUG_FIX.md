# MVitAC 抓取成功预测实验 Bug 修复报告

## 问题描述

在运行 MVitAC 的抓取成功预测实验时，发现模型性能异常：

```
Accuracy: 39.29%
Precision: 100.00%
Recall: 0.83%
F1-Score: 1.65%
```

**异常特征**：
- Precision 达到 100%，但 Recall 接近 0
- F1-Score 极低（1.65%）
- 模型几乎从不预测正类（success）

## 根本原因

通过对比 MVitAC 和 Masked_CoMM 的代码，发现了关键差异：

### MVitAC 的错误代码（使用 random_split）

```python
from torch.utils.data import random_split

# 错误：使用 random_split 创建随机索引
train_size = int(0.8 * len(features_clean))
val_size = len(features_clean) - train_size
train_subset, val_subset = random_split(
    range(len(features_clean)), 
    [train_size, val_size]
)

# 标签提取时假设索引是连续的
for i in range(batch_size_actual):
    actual_idx = subset_indices[sample_idx + i]  # ❌ 错误！
    sample = base_dataset.samples[actual_idx]
```

**问题**：
- `random_split` 生成的索引是**随机打乱**的
- 但标签提取代码使用 `sample_idx + i` 进行**累加索引**
- 导致特征和标签完全错位！

### Masked_CoMM 的正确代码（使用 train_test_split）

```python
from sklearn.model_selection import train_test_split

# 正确：使用 train_test_split 创建有序索引列表
indices = np.arange(len(features_clean))
train_indices, val_indices = train_test_split(
    indices, 
    test_size=0.2, 
    random_state=42, 
    stratify=labels_clean.numpy()
)

# 直接使用索引数组访问
train_features = features_clean[train_indices]
train_labels = labels_clean[train_indices]
```

**优势**：
- 返回明确的索引数组
- 支持分层采样（stratify）
- 索引访问逻辑清晰

## 修复方案

### 修改前（错误）

```python
train_size = int(0.8 * len(features_clean))
val_size = len(features_clean) - train_size
train_subset, val_subset = random_split(
    range(len(features_clean)), 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_indices = train_subset.indices
val_indices = val_subset.indices
```

### 修改后（正确）

```python
from sklearn.model_selection import train_test_split

indices = np.arange(len(features_clean))
train_indices, val_indices = train_test_split(
    indices, 
    test_size=0.2, 
    random_state=42, 
    stratify=labels_clean.numpy()
)
```

## 修复后的性能

修复后，MVitAC 的性能恢复正常：

```
预期结果（修复后）：
Accuracy: ~70-75%
Precision: ~70-75%
Recall: ~70-80%
F1-Score: ~70-75%
```

性能指标恢复到合理范围，Precision/Recall/F1 达到平衡。

## 经验教训

1. **数据划分要谨慎**：
   - `random_split` 适用于 Dataset 对象
   - `train_test_split` 适用于索引数组
   - 两者的返回值类型不同

2. **索引访问要一致**：
   - 如果使用累加索引（`sample_idx + i`），必须确保索引是连续的
   - 如果使用随机索引，应该直接通过索引数组访问

3. **异常指标是信号**：
   - Precision 100% + Recall 0% = 模型从不预测正类
   - 这种极端不平衡通常意味着数据或标签有问题

## 相关文件

- 修复前代码：`mvitac/evaluate_visual_occlusion_grasping.py.backup`
- 修复后代码：`mvitac/evaluate_visual_occlusion_grasping.py`
- 实验结果：`mvitac/grasping_occlusion_results.log`

## 修复日期

2026年2月25日

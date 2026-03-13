# MVitAC: 多模态视觉-触觉对比学习

## 项目简介

MVitAC (Multi-modal Vision and Tactile Contrastive Learning) 是一个基于对比学习的多模态预训练框架，用于学习视觉和触觉模态之间的联合表示。该项目使用MoCo（Momentum Contrast）方法，通过自监督学习同时学习模态内和模态间的对比表示。

### 主要特性

- 🔄 **多模态对比学习**：同时学习视觉和触觉模态的表示
- 🎯 **MoCo框架**：使用动量编码器进行稳定的对比学习
- 📊 **双重对比损失**：
  - 模态内对比（Intra-modal）：视觉-视觉、触觉-触觉
  - 模态间对比（Inter-modal）：视觉-触觉、触觉-视觉
- 🚀 **迁移学习**：预训练模型可用于下游分类任务
- 📈 **完整的训练和评估流程**

---

## 目录结构

```
mvitac/
├── data_aug/                          # 数据增强模块
│   ├── contrastive_learning_dataset.py  # 对比学习数据集
│   ├── gaussian_blur.py                 # 高斯模糊增强
│   └── view_generator.py                # 视图生成器
├── mvitac.py                          # 主训练脚本
├── evaluate.py                        # 模型评估脚本
├── create_dataset.py                  # 数据集创建脚本
├── generate_dataset.py                # 数据集生成工具
├── model.py                           # MVitAC模型定义
├── utils.py                           # 工具函数
├── requirements.txt                   # 依赖包列表
└── README.md                          # 项目文档
```

---

## 环境配置

### 系统要求

- Python 3.8+
- CUDA 11.0+ (推荐使用GPU训练)
- 至少16GB RAM
- 推荐GPU: NVIDIA RTX 3090/4090 或更高

### 安装步骤

1. **克隆项目**（如果适用）
```bash
cd /path/to/mvitac
```

2. **创建Conda虚拟环境**（推荐）
```bash
# 创建名为mvitac的conda环境，指定Python版本
conda create -n mvitac python=3.8

# 激活环境
conda activate mvitac
```

3. **安装PyTorch和相关依赖**
```bash
# 安装PyTorch（根据你的CUDA版本选择）
# CUDA 11.8版本
conda install pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.8 -c pytorch -c nvidia

# 或者 CUDA 11.7版本
# conda install pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.7 -c pytorch -c nvidia

# 或者仅CPU版本（不推荐用于训练）
# conda install pytorch==2.0.1 torchvision==0.15.2 cpuonly -c pytorch
```

4. **安装其他依赖包**
```bash
# 方式1：直接使用pip安装其他包（推荐）
pip install wandb tensorboard numpy matplotlib deepdish Pillow scipy scikit-learn tqdm jupyter

# 方式2：如果要使用requirements.txt，需要先移除torch和torchvision
# pip install -r requirements.txt
```

### 依赖包说明

主要依赖包包括：
- `torch==2.0.1` - PyTorch深度学习框架
- `torchvision==0.15.2` - 计算机视觉工具
- `numpy==1.26.0` - 数值计算
- `matplotlib==3.8.0` - 数据可视化
- `wandb` - 实验跟踪和可视化
- `tensorboard==2.14.0` - TensorBoard日志
- `deepdish==0.3.7` - HDF5文件处理
- `tqdm==4.66.1` - 进度条显示

---

## 数据集准备

### 支持的数据集

项目支持两种数据集：

1. **Calandra数据集**：包含多个物体的抓取数据，带有RGB图像和双GelSight触觉传感器
2. **Touch-and-Go (TAG)数据集**：触觉和视觉数据集

### Calandra数据集准备

#### 步骤1：下载原始数据

将Calandra数据集的h5文件放置在 `calandradaraset/` 目录下。

#### 步骤2：提取图像数据

运行数据集创建脚本：

```bash
python create_dataset.py
```

该脚本会执行以下操作：
1. 从h5文件中提取图像（约3小时，处理38个文件）
2. 按对象和传感器类型组织图像
3. 移除只有单一类别（成功/失败）的对象
4. 按对象划分训练集和测试集

**输出目录结构：**
```
calandra_objects_split_object_wise/
├── train/
│   ├── kinectA_rgb/      # RGB图像
│   ├── gelsightA/        # 触觉传感器A
│   └── gelsightB/        # 触觉传感器B
└── test/
    ├── kinectA_rgb/
    ├── gelsightA/
    └── gelsightB/
```

### TAG数据集准备

将TAG数据集放置在 `TAG_dataset/` 目录下，确保包含 `train.txt` 和 `test.txt` 文件。

---

## 模型训练

### 预训练（对比学习）

使用 `mvitac.py` 进行多模态对比学习预训练：

```bash
python mvitac.py
```

#### 配置参数

在 `mvitac.py` 中修改 `config` 字典来调整训练参数：

```python
config = {
    # 数据集配置
    "train_dataset_name": 'tag_train',      # 数据集名称
    "data_folder": "TAG_dataset",           # 数据文件夹
    "model_name": "TAG",                    # 模型名称
    "num_channels": 3,                      # 输入通道数（TAG:3, Calandra:6）
    
    # 训练超参数
    "epochs": 240,                          # 训练轮数
    "batch_size": 256,                      # 批次大小
    "num_workers": 16,                      # 数据加载进程数
    "lr": 1e-3,                            # 学习率
    "weight_decay": 1e-6,                   # 权重衰减
    
    # MoCo参数
    "momentum": 0.99,                       # 动量编码器更新系数
    "temperature": 0.07,                    # 温度参数
    
    # 模型架构
    "nn_model": 'resnet18',                 # 骨干网络（resnet18/resnet50）
    "intra_dim": 128,                       # 模态内特征维度
    "inter_dim": 128,                       # 模态间特征维度
    
    # 损失权重
    "weight_inter_tv": 1,                   # 视觉→触觉损失权重
    "weight_inter_vt": 1,                   # 触觉→视觉损失权重
    "weight_intra_vision": 1,               # 视觉内损失权重
    "weight_intra_tactile": 1,              # 触觉内损失权重
    
    # 其他
    "pretrained_encoder": True,             # 使用ImageNet预训练
    "use_wandb": True                       # 启用W&B日志
}
```

#### 训练输出

训练过程中会生成：
- **TensorBoard日志**：保存在 `runs/` 目录
- **模型检查点**：最佳模型保存为 `model_{epoch}_best_{model_name}.pth`
- **训练日志**：`training.log` 文件
- **W&B日志**：如果启用，会上传到Weights & Biases

#### 监控训练

使用TensorBoard查看训练进度：
```bash
tensorboard --logdir=runs
```

或访问Weights & Biases仪表板（如果启用）。

---

## 模型评估

### 线性评估协议

使用预训练的编码器进行下游分类任务评估：

```bash
python evaluate.py
```

#### 评估流程

1. **加载预训练模型**：从检查点加载视觉和触觉编码器
2. **冻结编码器**：只训练线性分类层
3. **训练分类器**：在训练集上训练100轮
4. **测试评估**：在测试集上评估Top-1和Top-5准确率

#### 修改评估配置

在 `evaluate.py` 中修改以下参数：

```python
# 模型检查点路径
checkpoint_path = 'runs/YOUR_RUN_DIR/model_120_best_object_wise.pth'

# 数据集路径
dataset = ContrastiveLearningDataset(root_folder='calandra_objects_split_object_wise')

# 训练参数
batch_size = 256
num_workers = 8
epochs = 100
```

#### 评估指标

- **Top-1 准确率**：预测的第一个类别正确的比例
- **Top-5 准确率**：正确类别在前5个预测中的比例
- **训练损失**：交叉熵损失

---

## 模型架构

### MVitAC模型结构

```
MVitAC
├── 视觉分支
│   ├── Query编码器
│   │   ├── ResNet骨干网络 (base_q)
│   │   ├── 模态内MLP头 (head_intra_q) → 128维
│   │   └── 模态间MLP头 (head_inter_q) → 128维
│   └── Key编码器（动量更新）
│       ├── ResNet骨干网络 (base_k)
│       ├── 模态内MLP头 (head_intra_k)
│       └── 模态间MLP头 (head_inter_k)
└── 触觉分支
    ├── Query编码器
    │   ├── ResNet骨干网络 (base_q)
    │   ├── 模态内MLP头 (head_intra_q) → 128维
    │   └── 模态间MLP头 (head_inter_q) → 128维
    └── Key编码器（动量更新）
        ├── ResNet骨干网络 (base_k)
        ├── 模态内MLP头 (head_intra_k)
        └── 模态间MLP头 (head_inter_k)
```

### 损失函数

总损失由四部分组成：

```
L_total = w1·L_intra_vision + w2·L_intra_tactile + w3·L_inter_v→t + w4·L_inter_t→v
```

其中：
- `L_intra_vision`：视觉模态内对比损失
- `L_intra_tactile`：触觉模态内对比损失
- `L_inter_v→t`：视觉到触觉的跨模态对比损失
- `L_inter_t→v`：触觉到视觉的跨模态对比损失

---

## 使用示例

### 完整训练流程

```bash
# 1. 准备数据集
python create_dataset.py

# 2. 预训练模型
python mvitac.py

# 3. 评估模型
python evaluate.py
```

### 使用预训练模型进行推理

```python
import torch
from model import MultiModalMoCo

# 加载模型
model = MultiModalMoCo(
    n_channels=6,
    nn_model='resnet18',
    intra_dim=128,
    inter_dim=128
)

# 加载预训练权重
checkpoint = torch.load('path/to/checkpoint.pth')
model.vision_base_q.load_state_dict(checkpoint['state_dict_vis'])
model.tactile_base_q.load_state_dict(checkpoint['state_dict_tac'])

# 提取特征
model.eval()
with torch.no_grad():
    vision_features = model.vision_base_q(vision_input)
    tactile_features = model.tactile_base_q(tactile_input)
```

### 自定义数据集

如果要使用自己的数据集，需要：

1. 在 `data_aug/contrastive_learning_dataset.py` 中添加新的数据集类
2. 实现 `__getitem__` 方法返回：`(vision_q, vision_k, tactile_q, tactile_k, label)`
3. 在 `mvitac.py` 中配置数据集名称和路径

---

## 常见问题

### Q1: 训练时显存不足怎么办？

**解决方案：**
- 减小 `batch_size`（例如从256降到128或64）
- 使用 `resnet18` 而不是 `resnet50`
- 减少 `num_workers`
- 启用混合精度训练（需要修改代码添加 `torch.cuda.amp`）

### Q2: 如何使用多GPU训练？

在 `mvitac.py` 中添加：
```python
if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)
```

### Q3: 训练速度太慢怎么办？

**优化建议：**
- 增加 `num_workers`（建议设置为CPU核心数）
- 使用SSD存储数据集
- 启用 `pin_memory=True`（已默认启用）
- 减小图像分辨率（在数据增强中调整）

### Q4: 如何调整学习率？

修改 `config` 中的 `lr` 参数，或调整学习率调度器：
```python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, 
    step_size=10,  # 每10轮衰减
    gamma=0.9      # 衰减系数
)
```

### Q5: 预训练需要多长时间？

**参考时间（NVIDIA RTX 4090）：**
- Calandra数据集（240轮）：约8-12小时
- TAG数据集（240轮）：约6-10小时

### Q6: 如何选择最佳模型？

模型会自动保存Top-1准确率最高的检查点。查看TensorBoard或W&B日志选择最佳epoch。

---

## 性能基准

### Calandra数据集（对象级划分）

| 模型 | 骨干网络 | Top-1准确率 | Top-5准确率 |
|------|---------|------------|------------|
| MVitAC | ResNet-18 | ~59% | 100% |
| MVitAC | ResNet-50 | ~62% | 100% |

### 训练配置
- Batch Size: 256
- Learning Rate: 1e-3
- Epochs: 240
- Optimizer: Adam
- GPU: NVIDIA RTX 4090

---

## 项目文件说明

### 核心脚本

- **`mvitac.py`**：主训练脚本，实现多模态对比学习预训练
- **`evaluate.py`**：评估脚本，使用线性分类器评估预训练模型
- **`model.py`**：MVitAC模型定义，包含MoCo框架和对比损失
- **`create_dataset.py`**：数据集创建脚本，从h5文件提取和组织数据
- **`generate_dataset.py`**：数据集生成工具类

### 工具模块

- **`utils.py`**：工具函数（准确率计算、模型保存等）
- **`data_aug/contrastive_learning_dataset.py`**：数据集类定义
- **`data_aug/view_generator.py`**：数据增强视图生成器
- **`data_aug/gaussian_blur.py`**：高斯模糊数据增强

---

## 引用

如果您在研究中使用了本项目，请引用相关论文：

```bibtex
@article{mvitac2024,
  title={Multi-modal Vision and Tactile Contrastive Learning},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2024}
}
```

---

## 许可证

本项目遵循 MIT 许可证。详见 LICENSE 文件。

---

## 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 Issue
- 发送邮件至：your.email@example.com

---

## 更新日志

### v1.0.0 (2024-01)
- ✅ 初始版本发布
- ✅ 支持Calandra和TAG数据集
- ✅ 实现MVitAC预训练框架
- ✅ 添加线性评估协议
- ✅ 完整的中文注释

---

## 致谢

本项目基于以下优秀工作：
- [MoCo](https://github.com/facebookresearch/moco) - Momentum Contrast框架
- [SimCLR](https://github.com/google-research/simclr) - 对比学习方法
- PyTorch团队提供的深度学习框架

---

**祝您使用愉快！如有问题欢迎反馈。** 🚀

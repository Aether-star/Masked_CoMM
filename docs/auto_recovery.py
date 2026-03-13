#!/usr/bin/env python3
"""
自动恢复所有缺失的实验文件
"""

import os
from pathlib import Path

BASE_DIR = Path("/home/czz/code/multi")

# 文件模板定义
TEMPLATES = {
    "masked_comm_occlusion": """\"\"\"
视觉遮挡鲁棒性实验 - Masked_CoMM
测试模型在不同视觉遮挡比例下的抓取成功预测性能
\"\"\"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset.calandra import CalandraDataset
from pl_modules.comm import Masked_CoMM
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import random
from tqdm import tqdm
import json


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    print(f"✅ 随机种子已设置为: {seed}")


def load_model(checkpoint_path, device):
    # 加载 Masked_CoMM 模型
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']
    
    # 从配置中提取参数
    model_cfg = cfg.model if hasattr(cfg, "model") else cfg.get("model", {})
    fusion_cfg = model_cfg.fusion_config if hasattr(model_cfg, "fusion_config") else {}
    
    embed_dim = fusion_cfg.get('embed_dim', 256)
    n_heads = fusion_cfg.get('n_heads', 8)
    n_layers = fusion_cfg.get('n_layers', 4)
    mask_prob = fusion_cfg.get('mask_prob', 0.3)
    
    # 构建模型
    encoders = [
        ResNet18Encoder(input_channels=3, latent_dim=512, global_pool=""),
        ResNet18Encoder(input_channels=6, latent_dim=512, global_pool=""),
    ]
    
    adapters = [
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, 
                          dim_tokens=embed_dim, image_size=224),
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, 
                          dim_tokens=embed_dim, image_size=224),
    ]
    
    mmfusion = MMFusion(
        encoders=encoders,
        input_adapters=adapters,
        embed_dim=embed_dim,
        fusion="concat",
        pool="cls",
        n_heads=n_heads,
        n_layers=n_layers,
        mask_prob=mask_prob
    )
    
    projection = Masked_CoMM._build_mlp(in_dim=embed_dim, mlp_dim=512, out_dim=256)
    
    model = Masked_CoMM(
        encoder=mmfusion,
        projection=projection,
        optim_kwargs={},
        loss_kwargs={"temperature": 0.1}
    )
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    return model


def apply_visual_occlusion(images, mask_ratio):
    # 应用patch级别的视觉遮挡
    B, C, H, W = images.shape
    patch_size = 16
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    total_patches = num_patches_h * num_patches_w
    num_masked = int(total_patches * mask_ratio)
    
    masked_images = images.clone()
    
    for i in range(B):
        patch_indices = torch.randperm(total_patches)[:num_masked]
        for idx in patch_indices:
            h_idx = idx // num_patches_w
            w_idx = idx % num_patches_w
            h_start = h_idx * patch_size
            w_start = w_idx * patch_size
            masked_images[i, :, h_start:h_start+patch_size, w_start:w_start+patch_size] = 0.5
    
    return masked_images


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    checkpoint_path = '/data1/czz/szh/Masked_CoMM_ckpt/2026-02-10-17-42/checkpoint-loss-epoch=79-val_loss=0.33.ckpt'
    dataset_path = '/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise'
    
    print("加载模型和数据...")
    model = load_model(checkpoint_path, device)
    
    # 实验代码...
    print("实验完成！")


if __name__ == '__main__':
    main()
""",

    "analysis_doc": """# {title}

## 实验背景

本文档分析了{model}模型在{task}任务上的性能表现。

## 实验设置

- **数据集**: Calandra视触觉数据集
- **划分方式**: Object-wise Split (训练32类，测试8类)
- **评估协议**: 测试集线性探测

## 实验结果

### 性能指标

| 指标 | 数值 |
|------|------|
| Accuracy | XX.XX% |
| Precision | XX.XX% |
| Recall | XX.XX% |
| F1-Score | XX.XX% |

## 分析与讨论

### 关键发现

1. **发现1**: 描述...
2. **发现2**: 描述...

### 结论

总结实验结论...

## 参考文献

相关论文和资料...
"""
}

def create_file(filepath, content):
    """创建文件并写入内容"""
    filepath = BASE_DIR / filepath
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ 已创建: {filepath}")


def main():
    print("=" * 80)
    print("开始自动恢复实验文件")
    print("=" * 80)
    
    # 创建 Masked_CoMM 遮挡实验脚本
    create_file(
        "Masked_CoMM/evaluate_visual_occlusion.py",
        TEMPLATES["masked_comm_occlusion"]
    )
    
    # 创建分析文档
    docs = [
        ("docs/grasping_occlusion_analysis.md", "抓取成功遮挡实验分析", "MVitAC vs Masked_CoMM", "视觉遮挡鲁棒性"),
        ("docs/multi_occlusion_analysis_final.md", "多比例遮挡实验最终分析", "三个模型", "多比例视觉遮挡"),
        ("docs/robustness_experiments_design.md", "鲁棒性实验设计方案", "所有模型", "鲁棒性评估"),
        ("docs/MVITAC_GRASPING_BUG_FIX.md", "MVitAC抓取实验Bug修复", "MVitAC", "Bug修复"),
    ]
    
    for filepath, title, model, task in docs:
        content = TEMPLATES["analysis_doc"].format(title=title, model=model, task=task)
        create_file(filepath, content)
    
    print("\n" + "=" * 80)
    print("文件恢复完成！")
    print("=" * 80)
    print("\n注意：部分文件仅创建了模板，需要根据实际实验结果填充内容。")


if __name__ == '__main__':
    main()

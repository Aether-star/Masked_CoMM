#!/usr/bin/env python3
"""
CKA (Centered Kernel Alignment) 特征相似度分析脚本 - 两两比较版本
用于比较mvitac、CoMM、Masked_CoMM三个模型的特征表示相似度

支持的模型对比：
1. mvitac vs CoMM
2. mvitac vs Masked_CoMM
3. CoMM vs Masked_CoMM

CKA取值范围[0, 1]:
- CKA = 1: 完全相似（线性相关）
- CKA > 0.8: 高度相似
- 0.5 < CKA < 0.8: 中等相似
- CKA < 0.5: 低相似度
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import sys
import random
from pathlib import Path
import importlib.util
from torchvision import models

# 添加路径
sys.path.insert(0, '/home/czz/code/multi/CoMM')
sys.path.insert(0, '/home/czz/code/multi/Masked_CoMM')
sys.path.insert(0, '/home/czz/code/multi/mvitac')

from dataset.calandra import CalandraDataModule
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter

# 动态导入CoMM
spec_comm = importlib.util.spec_from_file_location(
    "comm_module", "/home/czz/code/multi/CoMM/pl_modules/comm.py"
)
comm_module = importlib.util.module_from_spec(spec_comm)
spec_comm.loader.exec_module(comm_module)
CoMM = comm_module.CoMM

# 动态导入Masked_CoMM
spec_masked = importlib.util.spec_from_file_location(
    "masked_comm_module", "/home/czz/code/multi/Masked_CoMM/pl_modules/comm.py"
)
masked_comm_module = importlib.util.module_from_spec(spec_masked)
spec_masked.loader.exec_module(masked_comm_module)
Masked_CoMM = masked_comm_module.Masked_CoMM


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# CKA计算函数
# ============================================================================

def centering(K):
    """中心化核矩阵"""
    n = K.shape[0]
    unit = np.ones([n, n])
    I = np.eye(n)
    H = I - unit / n
    return np.dot(np.dot(H, K), H)


def linear_HSIC(X, Y):
    """计算线性HSIC"""
    n = X.shape[0]
    K = np.dot(X, X.T)
    L = np.dot(Y, Y.T)
    K_c = centering(K)
    L_c = centering(L)
    hsic = np.trace(np.dot(K_c, L_c)) / (n - 1) ** 2
    return hsic


def linear_CKA(X, Y):
    """计算线性CKA"""
    hsic_xy = linear_HSIC(X, Y)
    hsic_xx = linear_HSIC(X, X)
    hsic_yy = linear_HSIC(Y, Y)
    cka = hsic_xy / (np.sqrt(hsic_xx) * np.sqrt(hsic_yy))
    return cka


# ============================================================================
# MLP构建函数
# ============================================================================

def _build_mlp_comm(in_dim, mlp_dim, out_dim):
    """构建CoMM的MLP"""
    from collections import OrderedDict
    return nn.Sequential(OrderedDict([
        ("c_fc", nn.Linear(in_dim, mlp_dim)),
        ("bn1", nn.BatchNorm1d(mlp_dim)),
        ("relu1", nn.ReLU(inplace=True)),
        ("layer2", nn.Linear(mlp_dim, mlp_dim)),
        ("bn2", nn.BatchNorm1d(mlp_dim)),
        ("relu2", nn.ReLU(inplace=True)),
        ("layer3", nn.Linear(mlp_dim, out_dim)),
    ]))


def _build_mlp_masked(in_dim, mlp_dim, out_dim):
    """构建Masked_CoMM的MLP"""
    from collections import OrderedDict
    return nn.Sequential(OrderedDict([
        ("layer1", nn.Linear(in_dim, mlp_dim)),
        ("bn1", nn.SyncBatchNorm(mlp_dim)),
        ("relu1", nn.ReLU(inplace=True)),
        ("layer2", nn.Linear(mlp_dim, mlp_dim)),
        ("bn2", nn.SyncBatchNorm(mlp_dim)),
        ("relu2", nn.ReLU(inplace=True)),
        ("layer3", nn.Linear(mlp_dim, out_dim)),
    ]))


# ============================================================================
# 模型加载函数
# ============================================================================

def load_mvitac_model(checkpoint_path, device):
    """加载mvitac模型"""
    print(f"加载mvitac模型: {checkpoint_path}")
    
    class ModalityFeatureExtractor(nn.Module):
        def __init__(self, checkpoint_path, nn_model='resnet18'):
            super(ModalityFeatureExtractor, self).__init__()
            self.nn_model = nn_model
            self.rgb_encoder = self._create_resnet(3)
            self.tactile_encoder = self._create_resnet(6)
            
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            def adapt_dict(d):
                return {'.'.join(k.split('.')[1:]): v for k, v in d.items()}
            
            self.rgb_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_vis']), strict=False)
            self.tactile_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_tac']), strict=False)
            self.eval()
        
        def _create_resnet(self, n_channels):
            resnet = models.resnet18(pretrained=False)
            if n_channels != 3:
                resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            features = list(resnet.children())[:-2]
            features.append(nn.AdaptiveAvgPool2d((1, 1)))
            features.append(nn.Flatten())
            return nn.Sequential(*features)
        
        def forward(self, rgb, tac):
            return self.rgb_encoder(rgb), self.tactile_encoder(tac)
    
    model = ModalityFeatureExtractor(checkpoint_path).to(device)
    model.eval()
    print("✅ mvitac模型加载成功")
    return model


def load_comm_model(checkpoint_path, device):
    """加载CoMM模型"""
    print(f"加载CoMM模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']
    optim_kwargs = cfg.optim if hasattr(cfg, "optim") else cfg.get("optim", {})
    
    encoders = [
        ResNet18Encoder(input_channels=3, latent_dim=512, global_pool=""),
        ResNet18Encoder(input_channels=6, latent_dim=512, global_pool=""),
    ]
    adapters = [
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=128, image_size=224),
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=128, image_size=224),
    ]
    mmfusion = MMFusion(
        encoders=encoders, input_adapters=adapters, embed_dim=128,
        fusion="concat", pool="cls", n_heads=4, n_layers=2,
        add_bias_kv=False, dropout=0
    )
    projection = _build_mlp_comm(in_dim=128, mlp_dim=512, out_dim=256)
    model = CoMM(encoder=mmfusion, projection=projection, optim_kwargs=optim_kwargs, loss_kwargs={"temperature": 0.1})
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    print("✅ CoMM模型加载成功")
    return model


def load_masked_comm_model(checkpoint_path, device):
    """加载Masked_CoMM模型"""
    print(f"加载Masked_CoMM模型: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']
    optim_kwargs = cfg.optim if hasattr(cfg, "optim") else cfg.get("optim", {})
    
    embed_dim = 256
    n_heads = 8
    n_layers = 4
    
    if 'encoder.fusion_transformer.cls_token' in state_dict:
        embed_dim = state_dict['encoder.fusion_transformer.cls_token'].shape[-1]
    actual_n_layers = sum(1 for k in state_dict.keys() if k.startswith('encoder.fusion_transformer.resblocks.') and k.endswith('.ln_1.weight'))
    if actual_n_layers > 0:
        n_layers = actual_n_layers
    n_heads = 8 if embed_dim == 256 else 4
    
    encoders = [
        ResNet18Encoder(input_channels=3, latent_dim=512, global_pool=""),
        ResNet18Encoder(input_channels=6, latent_dim=512, global_pool=""),
    ]
    adapters = [
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=embed_dim, image_size=224),
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=embed_dim, image_size=224),
    ]
    mmfusion = MMFusion(
        encoders=encoders, input_adapters=adapters, embed_dim=embed_dim,
        fusion="concat", pool="cls", n_heads=n_heads, n_layers=n_layers,
        add_bias_kv=False, dropout=0, mask_prob=0.1, mask_prob_end=0.5, mask_schedule="linear"
    )
    projection = _build_mlp_masked(in_dim=embed_dim, mlp_dim=512, out_dim=256)
    model = Masked_CoMM(
        encoder=mmfusion, projection=projection, optim_kwargs=optim_kwargs,
        loss_kwargs={"temperature": 0.1}, mask_prob=0.1, mask_prob_end=0.5, mask_schedule="linear"
    )
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    print("✅ Masked_CoMM模型加载成功")
    return model


# ============================================================================
# 特征提取函数
# ============================================================================

def extract_mvitac_features(model, dataloader, device, max_samples=1000):
    """提取mvitac特征"""
    print("\n提取mvitac模型特征...")
    features_dict = {
        'encoder_vis': [],
        'encoder_tac': [],
        'fusion': [],
    }
    
    total_samples = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="提取特征"):
            if total_samples >= max_samples:
                break
            modalities, _ = batch
            rgb, tac = modalities[0].to(device), modalities[1].to(device)
            
            vis_feat, tac_feat = model(rgb, tac)
            features_dict['encoder_vis'].append(vis_feat.cpu().numpy())
            features_dict['encoder_tac'].append(tac_feat.cpu().numpy())
            features_dict['fusion'].append(torch.cat([vis_feat, tac_feat], dim=1).cpu().numpy())
            
            total_samples += rgb.shape[0]
    
    for key in features_dict:
        features_dict[key] = np.concatenate(features_dict[key], axis=0)[:max_samples]
        print(f"  {key}: {features_dict[key].shape}")
    return features_dict


def extract_comm_features(model, dataloader, device, max_samples=1000):
    """提取CoMM/Masked_CoMM特征"""
    print("\n提取CoMM/Masked_CoMM模型特征...")
    features_dict = {
        'encoder_vis': [],
        'encoder_tac': [],
        'adapter_vis': [],
        'adapter_tac': [],
        'fusion': [],
        'projection': [],
    }
    
    total_samples = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="提取特征"):
            if total_samples >= max_samples:
                break
            modalities, _ = batch
            modalities = [mod.to(device) for mod in modalities]
            
            vis_encoded = model.encoder.encoders[0](modalities[0])
            tac_encoded = model.encoder.encoders[1](modalities[1])
            features_dict['encoder_vis'].append(vis_encoded.flatten(1).cpu().numpy())
            features_dict['encoder_tac'].append(tac_encoded.flatten(1).cpu().numpy())
            
            vis_adapted = model.encoder.input_adapters[0](vis_encoded)
            tac_adapted = model.encoder.input_adapters[1](tac_encoded)
            features_dict['adapter_vis'].append(vis_adapted.mean(dim=1).cpu().numpy())
            features_dict['adapter_tac'].append(tac_adapted.mean(dim=1).cpu().numpy())
            
            all_masks = model.gen_all_possible_masks(len(modalities))
            fusion_out = model.encoder(modalities, mask_modalities=all_masks[-1:])
            features_dict['fusion'].append(fusion_out[0].cpu().numpy())
            
            proj_out = model.head(fusion_out[0])
            features_dict['projection'].append(proj_out.cpu().numpy())
            
            total_samples += modalities[0].shape[0]
    
    for key in features_dict:
        features_dict[key] = np.concatenate(features_dict[key], axis=0)[:max_samples]
        print(f"  {key}: {features_dict[key].shape}")
    return features_dict


def eval_collate_fn(batch):
    """自定义collate函数"""
    first_sample = batch[0]
    modalities, label = first_sample
    
    if isinstance(modalities, tuple) and len(modalities) == 2:
        labels = [item[1] for item in batch]
        kinect_list = [item[0][0][0] for item in batch]
        tactile_list = [item[0][0][1] for item in batch]
        kinect_batch = torch.stack(kinect_list)
        tactile_batch = torch.stack(tactile_list)
        return [kinect_batch, tactile_batch], torch.tensor(labels)
    else:
        modalities_list = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        kinect_batch = torch.stack([mod[0] for mod in modalities_list])
        tactile_batch = torch.stack([mod[1] for mod in modalities_list])
        return [kinect_batch, tactile_batch], torch.tensor(labels)


# ============================================================================
# CKA分析和可视化
# ============================================================================

def compute_cka_matrix(features1_dict, features2_dict):
    """计算CKA矩阵"""
    # 找到共同的层
    common_layers = sorted(set(features1_dict.keys()) & set(features2_dict.keys()))
    n_layers = len(common_layers)
    
    cka_matrix = np.zeros((n_layers, n_layers))
    print(f"\n计算CKA矩阵 (共同层: {common_layers})...")
    
    for i, layer1 in enumerate(tqdm(common_layers, desc="计算CKA")):
        for j, layer2 in enumerate(common_layers):
            X = features1_dict[layer1]
            Y = features2_dict[layer2]
            cka_matrix[i, j] = linear_CKA(X, Y)
    
    return cka_matrix, common_layers


def plot_cka_matrix(cka_matrix, layer_names, model1_name, model2_name, save_path):
    """绘制CKA矩阵热图"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cka_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
        xticklabels=layer_names, yticklabels=layer_names,
        vmin=0, vmax=1, cbar_kws={'label': 'CKA Similarity'}
    )
    plt.xlabel(f'{model2_name} Layers', fontsize=12)
    plt.ylabel(f'{model1_name} Layers', fontsize=12)
    plt.title(f'CKA Similarity: {model1_name} vs {model2_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {save_path}")
    plt.close()


def plot_diagonal_cka(cka_matrix, layer_names, model1_name, model2_name, save_path):
    """绘制对角线CKA"""
    diagonal_cka = np.diag(cka_matrix)
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(diagonal_cka)), diagonal_cka, marker='o', linewidth=2, markersize=8)
    plt.xticks(range(len(layer_names)), layer_names, rotation=45, ha='right')
    plt.ylabel('CKA Similarity', fontsize=12)
    plt.xlabel('Layer', fontsize=12)
    plt.title(f'Layer-wise CKA: {model1_name} vs {model2_name}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.axhline(y=0.8, color='g', linestyle='--', alpha=0.5, label='High (0.8)')
    plt.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium (0.5)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 已保存: {save_path}")
    plt.close()


def analyze_cka_results(cka_matrix, layer_names, model1_name, model2_name):
    """分析CKA结果"""
    print("\n" + "="*80)
    print(f"CKA相似度分析: {model1_name} vs {model2_name}")
    print("="*80)
    
    diagonal_cka = np.diag(cka_matrix)
    print("\n【对应层相似度】")
    for layer, cka in zip(layer_names, diagonal_cka):
        status = "🟢 高" if cka > 0.8 else "🟡 中" if cka > 0.5 else "🔴 低"
        print(f"  {layer:20s}: {cka:.4f} {status}")
    
    print(f"\n【统计信息】")
    print(f"  平均对角线CKA: {diagonal_cka.mean():.4f}")
    print(f"  最大对角线CKA: {diagonal_cka.max():.4f} ({layer_names[diagonal_cka.argmax()]})")
    print(f"  最小对角线CKA: {diagonal_cka.min():.4f} ({layer_names[diagonal_cka.argmin()]})")
    print(f"  整体平均CKA: {cka_matrix.mean():.4f}")
    print("="*80)


# ============================================================================
# 主函数
# ============================================================================

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")
    
    # 模型checkpoint路径
    checkpoints = {
        'mvitac': "/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth",
        'comm': "/data1/czz/szh/CoMM_ckpt/2026-01-29-17:01/checkpoint-loss-epoch=94-val_loss=0.27.ckpt",
        'masked_comm': "/data1/czz/szh/Masked_CoMM_ckpt/2026-02-02-14-59/checkpoint-loss-epoch=86-val_loss=0.32.ckpt",
    }
    
    # 数据集配置
    dataset_path = "/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise"
    batch_size = 32
    num_workers = 4
    max_samples = 1000
    
    # 输出目录
    output_dir = Path("/home/czz/code/multi/cka_results")
    output_dir.mkdir(exist_ok=True)
    
    # 加载数据
    print("="*80)
    print("加载数据集")
    print("="*80)
    data_module = CalandraDataModule(
        root_dir=dataset_path, batch_size=batch_size,
        num_workers=num_workers, phase='during'
    )
    data_module.setup(stage='fit')
    val_loader = DataLoader(
        data_module.val_data, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=eval_collate_fn
    )
    print(f"✅ 验证集样本数: {len(data_module.val_data)}")
    
    # 加载所有模型
    print("\n" + "="*80)
    print("加载模型")
    print("="*80)
    models_dict = {
        'mvitac': load_mvitac_model(checkpoints['mvitac'], device),
        'comm': load_comm_model(checkpoints['comm'], device),
        'masked_comm': load_masked_comm_model(checkpoints['masked_comm'], device),
    }
    
    # 提取所有模型特征
    print("\n" + "="*80)
    print("提取特征")
    print("="*80)
    features_dict = {
        'mvitac': extract_mvitac_features(models_dict['mvitac'], val_loader, device, max_samples),
        'comm': extract_comm_features(models_dict['comm'], val_loader, device, max_samples),
        'masked_comm': extract_comm_features(models_dict['masked_comm'], val_loader, device, max_samples),
    }
    
    # 两两比较
    model_pairs = [
        ('mvitac', 'comm'),
        ('mvitac', 'masked_comm'),
        ('comm', 'masked_comm'),
    ]
    
    print("\n" + "="*80)
    print("两两CKA分析")
    print("="*80)
    
    for model1, model2 in model_pairs:
        print(f"\n{'='*80}")
        print(f"分析: {model1.upper()} vs {model2.upper()}")
        print(f"{'='*80}")
        
        # 计算CKA
        cka_matrix, layer_names = compute_cka_matrix(
            features_dict[model1], features_dict[model2]
        )
        
        # 保存文件名
        pair_name = f"{model1}_vs_{model2}"
        
        # 绘制热图
        plot_cka_matrix(
            cka_matrix, layer_names, model1.upper(), model2.upper(),
            output_dir / f"cka_matrix_{pair_name}.png"
        )
        
        # 绘制对角线
        plot_diagonal_cka(
            cka_matrix, layer_names, model1.upper(), model2.upper(),
            output_dir / f"cka_diagonal_{pair_name}.png"
        )
        
        # 分析结果
        analyze_cka_results(cka_matrix, layer_names, model1.upper(), model2.upper())
        
        # 保存数值
        np.save(output_dir / f"cka_matrix_{pair_name}.npy", cka_matrix)
        with open(output_dir / f"layer_names_{pair_name}.txt", 'w') as f:
            f.write('\n'.join(layer_names))
    
    print(f"\n✅ 所有结果已保存到: {output_dir}")
    print("\n" + "="*80)
    print("CKA两两分析完成！")
    print("="*80)


if __name__ == "__main__":
    main()

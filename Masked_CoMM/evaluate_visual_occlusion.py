"""
视觉遮挡鲁棒性实验 - Masked_CoMM
测试模型在不同视觉遮挡比例下的抓取成功预测性能

实验设计：
1. 基准测试：无遮挡情况下的性能
2. 遮挡测试：10%-90%的视觉patch随机遮挡
3. 评估指标：Accuracy, Precision, Recall, F1-Score
"""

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
import re
import json


def set_seed(seed=42):
    """设置随机种子确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✅ 随机种子已设置为: {seed}")


def load_model(checkpoint_path, device):
    """加载Masked_CoMM模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']

    optim_kwargs = cfg.optim if hasattr(cfg, "optim") else cfg.get("optim", {})
    model_cfg = cfg.model if hasattr(cfg, "model") else cfg.get("model", {})
    
    if hasattr(model_cfg, "fusion_config"):
        fusion_cfg = model_cfg.fusion_config
        embed_dim = fusion_cfg.embed_dim
        n_heads = fusion_cfg.n_heads
        n_layers = fusion_cfg.n_layers
        mask_prob = fusion_cfg.mask_prob
        mask_prob_end = fusion_cfg.mask_prob_end
        mask_schedule = fusion_cfg.mask_schedule
    else:
        embed_dim = 256
        n_heads = 8
        n_layers = 4
        mask_prob = 0.3
        mask_prob_end = 0.6
        mask_schedule = "linear"
    
    if hasattr(model_cfg, "adapters"):
        dim_tokens = model_cfg.adapters[0].dim_tokens
    else:
        dim_tokens = embed_dim
    
    if hasattr(model_cfg, "projection"):
        proj_cfg = model_cfg.projection
        in_dim = proj_cfg.in_dim
        mlp_dim = proj_cfg.mlp_dim
        out_dim = proj_cfg.out_dim
    else:
        in_dim = embed_dim
        mlp_dim = 512
        out_dim = 256
    
    # 从实际权重推断参数
    if 'encoder.fusion_transformer.cls_token' in state_dict:
        actual_embed_dim = state_dict['encoder.fusion_transformer.cls_token'].shape[-1]
        if actual_embed_dim != embed_dim:
            embed_dim = actual_embed_dim
            dim_tokens = actual_embed_dim
            in_dim = actual_embed_dim
    
    actual_n_layers = sum(1 for k in state_dict.keys() if k.startswith('encoder.fusion_transformer.resblocks.') and k.endswith('.ln_1.weight'))
    if actual_n_layers != n_layers:
        n_layers = actual_n_layers
    
    if embed_dim == 256:
        expected_n_heads = 8
    elif embed_dim == 128:
        expected_n_heads = 4
    else:
        expected_n_heads = embed_dim // 32
    
    if n_heads != expected_n_heads:
        n_heads = expected_n_heads

    print(f"重建模型: embed_dim={embed_dim}, n_heads={n_heads}, n_layers={n_layers}")
    
    encoders = [
        ResNet18Encoder(input_channels=3, latent_dim=512, global_pool=""),
        ResNet18Encoder(input_channels=6, latent_dim=512, global_pool=""),
    ]
    
    adapters = [
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=dim_tokens, image_size=224),
        PatchedInputAdapter(num_channels=512, stride_level=1, patch_size_full=1, dim_tokens=dim_tokens, image_size=224),
    ]
    
    mmfusion = MMFusion(
        encoders=encoders,
        input_adapters=adapters,
        embed_dim=embed_dim,
        fusion="concat",
        pool="cls",
        n_heads=n_heads,
        n_layers=n_layers,
        add_bias_kv=False,
        dropout=0,
        mask_prob=mask_prob,
        mask_prob_end=mask_prob_end,
        mask_schedule=mask_schedule
    )
    
    projection = Masked_CoMM._build_mlp(in_dim=in_dim, mlp_dim=mlp_dim, out_dim=out_dim)
    
    model = Masked_CoMM(
        encoder=mmfusion,
        projection=projection,
        optim_kwargs=optim_kwargs,
        loss_kwargs={"temperature": 0.1}
    )
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    return model


def apply_visual_occlusion(images, mask_ratio):
    """
    对图像应用patch级别的遮挡
    images: [B, C, H, W]
    mask_ratio: 遮挡比例
    """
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


def extract_features_and_labels(model, dataset, device, mask_ratio=0.0, batch_size=32, num_workers=4):
    """提取特征和success/failure标签"""
    all_features = []
    all_labels = []
    
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        subset_indices = dataset.indices
    else:
        base_dataset = dataset
        subset_indices = None
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                       num_workers=num_workers, pin_memory=True, collate_fn=eval_collate_fn)
    
    sample_idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"提取特征 (mask={mask_ratio:.0%})"):
            modalities, _ = batch
            
            # 应用视觉遮挡
            if mask_ratio > 0:
                modalities[0] = apply_visual_occlusion(modalities[0], mask_ratio)
            
            modalities = [mod.to(device) for mod in modalities]
            
            # 提取特征
            z = model.encoder(modalities, mask_modalities=[[True, True]])
            feat = model.head(z[0])
            
            all_features.append(feat.cpu())
            
            # 从文件名提取success/failure标签
            batch_size_actual = modalities[0].shape[0]
            batch_labels = []
            for i in range(batch_size_actual):
                if subset_indices is not None:
                    actual_idx = subset_indices[sample_idx + i]
                    sample = base_dataset.samples[actual_idx]
                else:
                    sample = base_dataset.samples[sample_idx + i]
                
                # 从路径提取标签
                kinect_path = sample[0]
                filename = kinect_path.name
                
                match = re.search(r'_(success|failure)_', filename)
                if match:
                    success_label = 1 if match.group(1) == 'success' else 0
                    batch_labels.append(success_label)
                else:
                    batch_labels.append(-1)
            
            all_labels.append(torch.tensor(batch_labels, dtype=torch.long))
            sample_idx += batch_size_actual
    
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    valid_mask = labels != -1
    features = features[valid_mask]
    labels = labels[valid_mask]
    
    return features, labels


class LinearClassifier(nn.Module):
    """线性分类器"""
    def __init__(self, num_classes, feature_dim=256):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def train_classifier(train_features, train_labels, val_features, val_labels, num_classes, device, epochs=60):
    """训练线性分类器"""
    feature_dim = train_features.shape[1]
    classifier = LinearClassifier(num_classes, feature_dim=feature_dim).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    
    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    
    best_val_acc = 0
    best_state = None
    
    for epoch in range(epochs):
        classifier.train()
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
        
        classifier.eval()
        with torch.no_grad():
            val_outputs = classifier(val_features.to(device))
            val_preds = torch.argmax(val_outputs, dim=1).cpu()
            val_acc = accuracy_score(val_labels.numpy(), val_preds.numpy())
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = classifier.state_dict().copy()
    
    classifier.load_state_dict(best_state)
    return classifier


def evaluate_classifier(classifier, features, labels, device):
    """评估分类器"""
    classifier.eval()
    with torch.no_grad():
        outputs = classifier(features.to(device))
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
    
    labels_np = labels.numpy()
    
    acc = accuracy_score(labels_np, preds)
    prec = precision_score(labels_np, preds, average='binary', zero_division=0)
    rec = recall_score(labels_np, preds, average='binary', zero_division=0)
    f1 = f1_score(labels_np, preds, average='binary', zero_division=0)
    
    return acc, prec, rec, f1


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}\n")
    
    # 配置
    checkpoint_path = '/data1/czz/szh/Masked_CoMM_ckpt/2026-02-10-17-42/checkpoint-loss-epoch=79-val_loss=0.33.ckpt'
    dataset_path = '/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise'
    
    # 加载测试集
    print("📊 加载测试集数据（Unseen Objects）...")
    dataset = CalandraDataset(
        root_dir=dataset_path,
        split='test',
        phase='during',
        usage='test'
    )
    print(f"测试集样本数: {len(dataset)}\n")
    
    # 加载模型
    print(f"🔧 加载模型: {checkpoint_path}\n")
    model = load_model(checkpoint_path, device)
    
    # ========== 基准测试：无遮挡 ==========
    print("=" * 80)
    print("提取无遮挡特征（基准性能）")
    print("=" * 80)
    
    print("提取训练集特征...")
    features_clean, labels_clean = extract_features_and_labels(model, dataset, device, mask_ratio=0.0)
    
    # 划分训练/验证集
    indices = np.arange(len(features_clean))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels_clean.numpy())
    
    train_features = features_clean[train_indices]
    train_labels = labels_clean[train_indices]
    val_features = features_clean[val_indices]
    val_labels = labels_clean[val_indices]
    
    print("\n训练二分类器（无遮挡）...\n")
    classifier = train_classifier(train_features, train_labels, val_features, val_labels, num_classes=2, device=device)
    
    acc_clean, prec_clean, rec_clean, f1_clean = evaluate_classifier(classifier, val_features, val_labels, device)
    
    print(f"\n📈 无遮挡性能:")
    print(f"  Accuracy: {acc_clean*100:.2f}%")
    print(f"  Precision: {prec_clean*100:.2f}%")
    print(f"  Recall: {rec_clean*100:.2f}%")
    print(f"  F1-Score: {f1_clean*100:.2f}%")
    
    # ========== 遮挡测试 ==========
    print("\n" + "=" * 80)
    print("测试多个遮挡比例（10%-90%）")
    print("=" * 80)
    
    results = {
        'clean': {
            'accuracy': float(acc_clean),
            'precision': float(prec_clean),
            'recall': float(rec_clean),
            'f1': float(f1_clean)
        },
        'occluded': {}
    }
    
    mask_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    for mask_ratio in mask_ratios:
        print(f"\n" + "=" * 80)
        print(f"遮挡比例: {mask_ratio*100:.0f}%")
        print("=" * 80)
        
        print(f"提取 {mask_ratio*100:.0f}% 遮挡特征...")
        features_masked, labels_masked = extract_features_and_labels(model, dataset, device, mask_ratio=mask_ratio)
        
        # 使用相同的划分
        val_features_masked = features_masked[val_indices]
        val_labels_masked = labels_masked[val_indices]
        
        print("评估...\n")
        acc, prec, rec, f1 = evaluate_classifier(classifier, val_features_masked, val_labels_masked, device)
        
        print(f"📉 {mask_ratio*100:.0f}% 遮挡性能:")
        print(f"  Accuracy: {acc*100:.2f}% (下降 {(acc_clean-acc)*100:.2f}%)")
        print(f"  Precision: {prec*100:.2f}%")
        print(f"  Recall: {rec*100:.2f}%")
        print(f"  F1-Score: {f1*100:.2f}% (下降 {(f1_clean-f1)*100:.2f}%)")
        
        results['occluded'][f'{int(mask_ratio*100)}%'] = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1)
        }
    
    # 保存结果
    output_file = 'masked_comm_multi_occlusion_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ 结果已保存到: {output_file}")


if __name__ == '__main__':
    main()

"""
视觉遮挡鲁棒性实验 - MVitAC
测试模型在不同视觉遮挡比例下的抓取成功预测性能

实验设计：
1. 基准测试：无遮挡情况下的性能
2. 遮挡测试：10%-90%的视觉patch随机遮挡
3. 评估指标：Accuracy, Precision, Recall, F1-Score
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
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


class ModalityFeatureExtractor(nn.Module):
    """多模态特征提取器（支持视觉遮挡）"""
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
        resnet = models.resnet18(pretrained=False) if self.nn_model == 'resnet18' else models.resnet50(pretrained=False)
        if n_channels != 3:
            resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        features = list(resnet.children())[:-2]
        features.append(nn.AdaptiveAvgPool2d((1, 1)))
        features.append(nn.Flatten())
        return nn.Sequential(*features)

    @torch.no_grad()
    def forward(self, rgb, tac, mask_ratio=0.0):
        """
        提取融合特征，支持视觉遮挡
        mask_ratio: 视觉遮挡比例 (0.0-1.0)
        """
        # 应用视觉遮挡
        if mask_ratio > 0:
            rgb = self.apply_patch_masking(rgb, mask_ratio)
        
        f_v = self.rgb_encoder(rgb)
        f_t = self.tactile_encoder(tac)
        return torch.cat((f_v, f_t), dim=1)
    
    def apply_patch_masking(self, images, mask_ratio):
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
            # 随机选择要遮挡的patch
            patch_indices = torch.randperm(total_patches)[:num_masked]
            
            for idx in patch_indices:
                h_idx = idx // num_patches_w
                w_idx = idx % num_patches_w
                h_start = h_idx * patch_size
                w_start = w_idx * patch_size
                
                # 用灰色遮挡
                masked_images[i, :, h_start:h_start+patch_size, w_start:w_start+patch_size] = 0.5
        
        return masked_images


class LinearClassifier(nn.Module):
    """线性分类器"""
    def __init__(self, num_classes, feature_dim=1024):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def extract_features_and_labels(model, dataset, device, mask_ratio=0.0, batch_size=256, num_workers=16):
    """提取特征和success/failure标签"""
    model.to(device)
    model.eval()
    all_features = []
    all_labels = []
    
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        subset_indices = dataset.indices
    else:
        base_dataset = dataset
        subset_indices = None
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                       num_workers=num_workers, pin_memory=True)
    
    sample_idx = 0
    with torch.no_grad():
        for data in tqdm(loader, desc=f"提取特征 (mask={mask_ratio:.0%})"):
            rgb_q, _, tac_q, _, _ = data
            
            feat = model(rgb_q.to(device), tac_q.to(device), mask_ratio=mask_ratio)
            all_features.append(feat.cpu())
            
            batch_size_actual = rgb_q.shape[0]
            batch_labels = []
            for i in range(batch_size_actual):
                if subset_indices is not None:
                    actual_idx = subset_indices[sample_idx + i]
                    sample = base_dataset.samples[actual_idx]
                else:
                    sample = base_dataset.samples[sample_idx + i]
                gelA_path = sample[0]
                filename = gelA_path.name
                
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
        
        # 验证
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
    checkpoint_path = '/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth'
    data_root = '/data1/czz/szh/calandra_dataset'
    
    # 加载测试集
    print("📊 加载测试集数据（Unseen Objects）...")
    dataset = ContrastiveLearningDataset(data_root).get_dataset('calandra', n_views=2, split='test')
    print(f"测试集样本数: {len(dataset)}\n")
    
    # 加载模型
    print(f"🔧 加载模型: {checkpoint_path}\n")
    model = ModalityFeatureExtractor(checkpoint_path)
    
    # ========== 基准测试：无遮挡 ==========
    print("=" * 80)
    print("提取无遮挡特征（基准性能）")
    print("=" * 80)
    
    features_clean, labels_clean = extract_features_and_labels(model, dataset, device, mask_ratio=0.0)
    
    # 划分训练/验证集
    indices = np.arange(len(features_clean))
    train_indices, val_indices = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels_clean.numpy())
    
    train_features = features_clean[train_indices]
    train_labels = labels_clean[train_indices]
    val_features = features_clean[val_indices]
    val_labels = labels_clean[val_indices]
    
    print("\n训练二分类器（无遮挡）...")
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
            'accuracy': acc_clean,
            'precision': prec_clean,
            'recall': rec_clean,
            'f1': f1_clean
        },
        'occluded': {}
    }
    
    mask_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    for mask_ratio in mask_ratios:
        print(f"\n" + "=" * 80)
        print(f"遮挡比例: {mask_ratio*100:.0f}%")
        print("=" * 80)
        
        features_masked, labels_masked = extract_features_and_labels(model, dataset, device, mask_ratio=mask_ratio)
        
        # 使用相同的划分
        val_features_masked = features_masked[val_indices]
        val_labels_masked = labels_masked[val_indices]
        
        print("评估...")
        acc, prec, rec, f1 = evaluate_classifier(classifier, val_features_masked, val_labels_masked, device)
        
        print(f"\n📉 {mask_ratio*100:.0f}% 遮挡性能:")
        print(f"  Accuracy: {acc*100:.2f}% (下降 {(acc_clean-acc)*100:.2f}%)")
        print(f"  Precision: {prec*100:.2f}%")
        print(f"  Recall: {rec*100:.2f}%")
        print(f"  F1-Score: {f1*100:.2f}% (下降 {(f1_clean-f1)*100:.2f}%)")
        
        results['occluded'][f'{int(mask_ratio*100)}%'] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
    
    # 保存结果
    output_file = 'mvitac_multi_occlusion_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ 结果已保存到: {output_file}")


if __name__ == '__main__':
    main()

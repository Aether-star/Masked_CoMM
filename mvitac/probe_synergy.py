"""
任务 S (协同性): 抓取成功预测 - 测试集线性探测评估

目标：验证模型能否学习需要视觉和触觉协同才能完成的任务。
预期：融合分支准确率 >> 单模态分支准确率

评估方法：
1. 冻结预训练的特征提取器
2. 在测试集上划分 train/val (80%/20%)
3. 分别使用视觉、触觉、融合三种模态提取特征
4. 仅训练线性分类器进行抓取成功预测
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
import numpy as np
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, confusion_matrix
import random
from tqdm import tqdm
import re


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
    """单模态特征提取器"""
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
    def forward(self, rgb, tac, modality='fusion'):
        if modality == 'visual':
            return self.rgb_encoder(rgb)
        elif modality == 'tactile':
            return self.tactile_encoder(tac)
        elif modality == 'fusion':
            f_v = self.rgb_encoder(rgb)
            f_t = self.tactile_encoder(tac)
            return torch.cat((f_v, f_t), dim=1)
        else:
            raise ValueError(f"Unknown modality: {modality}")


class LinearClassifier(nn.Module):
    """线性分类器"""
    def __init__(self, num_classes, feature_dim=512):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def extract_features_and_labels(model, dataset, modality, device, batch_size=256, num_workers=16):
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
    
    print(f"正在提取 {modality} 特征...")
    sample_idx = 0
    with torch.no_grad():
        for data in tqdm(loader):
            rgb_q, _, tac_q, _, _ = data
            
            feat = model(rgb_q.to(device), tac_q.to(device), modality=modality)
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
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    val_features = val_features.to(device)
    val_labels = val_labels.to(device)
    
    best_val_acc = 0
    for epoch in range(epochs):
        classifier.train()
        optimizer.zero_grad()
        logits = classifier(train_features)
        loss = criterion(logits, train_labels)
        loss.backward()
        optimizer.step()
        
        train_acc = (logits.argmax(dim=1) == train_labels).float().mean().item()
        
        if (epoch + 1) % 10 == 0:
            classifier.eval()
            with torch.no_grad():
                val_logits = classifier(val_features)
                val_acc = (val_logits.argmax(dim=1) == val_labels).float().mean().item()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            print(f"  Epoch {epoch+1}: Train Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    
    classifier.eval()
    with torch.no_grad():
        val_logits = classifier(val_features)
        val_preds = val_logits.argmax(dim=1).cpu().numpy()
        val_acc = (val_logits.argmax(dim=1) == val_labels).float().mean().item()
    
    return val_preds, val_acc


def calculate_metrics(y_true, y_pred):
    """计算分类指标"""
    accuracy = np.mean(y_true == y_pred)
    f1 = f1_score(y_true, y_pred, average='binary')
    precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
    recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")
    
    checkpoint_path = '/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth'
    batch_size = 256
    num_workers = 16
    epochs = 60
    
    print("="*80)
    print("任务 S (协同性): 抓取成功预测 - 测试集线性探测评估")
    print("="*80)
    print("\n=== 加载测试集 ===")
    
    dataset = ContrastiveLearningDataset(
        root_folder='/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise'
    )
    test_ds = dataset.get_dataset('calandra_label_test', 2)
    print(f"测试集样本数: {len(test_ds)}")
    
    print("\n=== 在测试集上进行 train/val 划分 (80%/20%) ===")
    test_train_size = int(len(test_ds) * 0.8)
    test_val_size = len(test_ds) - test_train_size
    
    indices = list(range(len(test_ds)))
    np.random.shuffle(indices)
    train_indices = indices[:test_train_size]
    val_indices = indices[test_train_size:]
    
    test_train_subset = Subset(test_ds, train_indices)
    test_val_subset = Subset(test_ds, val_indices)
    
    print(f"测试集训练子集: {len(test_train_subset)} 样本")
    print(f"测试集验证子集: {len(test_val_subset)} 样本")
    
    print(f"\n=== 加载模型 ===")
    print(f"加载模型: {checkpoint_path}")
    model = ModalityFeatureExtractor(checkpoint_path)
    
    num_classes = 2
    class_names = ['failure', 'success']
    
    modalities = ['visual', 'tactile', 'fusion']
    results = {}
    
    for modality in modalities:
        print(f"\n{'='*80}")
        print(f"评估 {modality.upper()} 分支")
        print(f"{'='*80}")
        
        train_features, train_labels = extract_features_and_labels(
            model, test_train_subset, modality, device, batch_size, num_workers
        )
        val_features, val_labels = extract_features_and_labels(
            model, test_val_subset, modality, device, batch_size, num_workers
        )
        
        print(f"训练集标签分布: Success={np.sum(train_labels.numpy())}, Failure={len(train_labels)-np.sum(train_labels.numpy())}")
        print(f"验证集标签分布: Success={np.sum(val_labels.numpy())}, Failure={len(val_labels)-np.sum(val_labels.numpy())}")
        
        print(f"训练线性分类器 ({modality})...")
        val_preds, val_acc = train_classifier(
            train_features, train_labels,
            val_features, val_labels,
            num_classes, device, epochs
        )
        
        metrics = calculate_metrics(val_labels.numpy(), val_preds)
        
        results[modality] = {
            'predictions': val_preds,
            'true_labels': val_labels.cpu().numpy(),
            **metrics
        }
        
        print(f"\n{modality.upper()} 分支抓取成功预测:")
        print(f"  准确率 (Accuracy):  {metrics['accuracy'] * 100:.2f}%")
        print(f"  F1-score:          {metrics['f1']:.4f}")
        print(f"  精确率 (Precision): {metrics['precision']:.4f}")
        print(f"  召回率 (Recall):    {metrics['recall']:.4f}")
    
    del model
    torch.cuda.empty_cache()
    
    print(f"\n{'='*80}")
    print("最终评估结果")
    print(f"{'='*80}")
    print(f"\n{'模态':<15} {'准确率':<12} {'F1-score':<12} {'Precision':<12} {'Recall':<12}")
    print(f"{'-'*60}")
    for modality_name in ['visual', 'tactile', 'fusion']:
        metrics = results[modality_name]
        print(f"{modality_name.capitalize():<15} "
              f"{metrics['accuracy']*100:>6.2f}%     "
              f"{metrics['f1']:>8.4f}     "
              f"{metrics['precision']:>8.4f}     "
              f"{metrics['recall']:>8.4f}")
    
    print(f"\n预期: 融合 >> 视觉, 融合 >> 触觉")
    print(f"实际: 融合 {'>' if results['fusion']['accuracy'] > results['visual']['accuracy'] else '<'} 视觉, "
          f"融合 {'>' if results['fusion']['accuracy'] > results['tactile']['accuracy'] else '<'} 触觉")
    
    for modality_name in ['visual', 'tactile', 'fusion']:
        print(f"\n{'='*80}")
        print(f"{modality_name.upper()} 分支详细分类报告:")
        print(f"{'='*80}")
        print(classification_report(
            results[modality_name]['true_labels'],
            results[modality_name]['predictions'],
            target_names=class_names,
            zero_division=0
        ))
        
        cm = confusion_matrix(
            results[modality_name]['true_labels'],
            results[modality_name]['predictions']
        )
        print(f"混淆矩阵:")
        print(f"              预测Failure  预测Success")
        print(f"真实Failure   {cm[0,0]:<12}  {cm[0,1]:<12}")
        print(f"真实Success   {cm[1,0]:<12}  {cm[1,1]:<12}")


if __name__ == "__main__":
    main()

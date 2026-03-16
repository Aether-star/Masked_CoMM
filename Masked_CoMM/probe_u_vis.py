"""
任务 U_vis (视觉唯一性): 物体颜色分类 - 测试集线性探测评估

目标：验证模型能否提取仅存在于视觉模态的颜色信息。
预期：视觉分支准确率 >> 触觉分支准确率 ≈ 融合分支准确率

评估方法：
1. 冻结预训练的特征提取器
2. 在测试集上划分 train/val (80%/20%)
3. 分别使用视觉、触觉、融合三种模态提取特征
4. 仅训练线性分类器进行颜色分类
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
import numpy as np
from sklearn.metrics import classification_report
import random
from tqdm import tqdm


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


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path=None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表
        title: 图表标题
        save_path: 保存路径（可选）
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 归一化到百分比
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # 创建图表
    plt.figure(figsize=(12, 10))
    
    # 使用seaborn绘制热图
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})
    
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('True Color', fontsize=12)
    plt.xlabel('Predicted Color', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ 混淆矩阵已保存到: {save_path}")
    
    plt.close()
    
    return cm, cm_normalized


def analyze_tactile_confusion(y_true, y_pred, class_names):
    """
    分析触觉分支的混淆模式，判断是否在"猜"颜色
    
    重点关注：
    1. 颜色相似的类别之间的混淆（如银色vs灰色、白色vs银色）
    2. 高混淆率表明触觉无法真正感知颜色，而是通过物体身份关联
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    print(f"{'='*80}")
    print("触觉分支混淆模式分析")
    print(f"{'='*80}")
    
    # 定义颜色相似对（容易混淆的颜色）
    similar_color_pairs = [
        ('silver', 'white'),
        ('silver', 'black'),
        ('white', 'brown'),
        ('blue', 'black'),
        ('red', 'brown'),
        ('yellow', 'orange'),
        ('green', 'blue'),
    ]
    
    # 创建颜色名称到索引的映射
    color_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    print("🔍 颜色相似对混淆分析:")
    print("-" * 80)
    
    high_confusion_found = False
    for color1, color2 in similar_color_pairs:
        if color1 in color_to_idx and color2 in color_to_idx:
            idx1 = color_to_idx[color1]
            idx2 = color_to_idx[color2]
            
            # 计算双向混淆率
            confusion_1_to_2 = cm_normalized[idx1, idx2] if cm[idx1].sum() > 0 else 0
            confusion_2_to_1 = cm_normalized[idx2, idx1] if cm[idx2].sum() > 0 else 0
            
            if confusion_1_to_2 > 10 or confusion_2_to_1 > 10:  # 混淆率超过10%
                high_confusion_found = True
                print(f"⚠️  {color1:10s} ↔ {color2:10s}: "
                      f"{color1}→{color2}: {confusion_1_to_2:5.1f}%, "
                      f"{color2}→{color1}: {confusion_2_to_1:5.1f}%")
    
    if not high_confusion_found:
        print("✅ 未发现显著的颜色相似混淆（所有混淆率 < 10%）")
    
    # 找出最容易混淆的颜色对
    print("🔝 Top-5 最容易混淆的颜色对:")
    print("-" * 80)
    
    confusion_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i].sum() > 0:
                confusion_rate = cm_normalized[i, j]
                if confusion_rate > 5:  # 只考虑混淆率>5%的
                    confusion_pairs.append((class_names[i], class_names[j], confusion_rate))
    
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    
    for rank, (true_color, pred_color, rate) in enumerate(confusion_pairs[:5], 1):
        print(f"{rank}. {true_color:10s} → {pred_color:10s}: {rate:5.1f}%")
    
    # 计算对角线准确率（正确分类率）
    print("📊 各颜色分类准确率:")
    print("-" * 80)
    
    accuracies = []
    for i, color in enumerate(class_names):
        if cm[i].sum() > 0:
            acc = cm_normalized[i, i]
            accuracies.append((color, acc))
    
    accuracies.sort(key=lambda x: x[1])
    
    for color, acc in accuracies:
        status = "❌" if acc < 50 else "⚠️" if acc < 70 else "✅"
        print(f"{status} {color:10s}: {acc:5.1f}%")
    
    # 结论
    print(f"{'='*80}")
    print("💡 结论:")
    print(f"{'='*80}")
    
    avg_acc = np.mean([acc for _, acc in accuracies])
    
    if high_confusion_found:
        print("⚠️  触觉分支在颜色相似的物体上存在显著混淆")
        print("   这表明触觉模态无法直接感知颜色信息")
        print("   而是通过学习到的物体身份关联来'猜测'颜色")
    
    if avg_acc < 50:
        print("⚠️  触觉分支整体准确率较低 (< 50%)")
        print("   证明触觉模态在颜色分类任务上能力有限")
    elif avg_acc < 70:
        print("⚠️  触觉分支准确率中等 (50-70%)")
        print("   可能通过物体身份关联获得了部分颜色信息")
    else:
        print("✅ 触觉分支准确率较高 (> 70%)")
        print("   可能通过强物体身份关联学习到了颜色模式")
    
    print(f"平均准确率: {avg_acc:.1f}%")



def get_color_labels():
    """定义物体到颜色的映射关系"""
    return {
        '3d_printed_blue_connector': 'blue',
        '3d_printed_white_ball': 'white',
        'brown_paper_cup_2_upside': 'brown',
        'red_apple': 'red',
        'red_bull': 'silver',
        'red_turtle': 'red',
        'soft_blue_hexagon': 'blue',
        'soft_red_cube': 'red',
        'aspirin': 'white',
        'bandaid_box': 'red',
        'chocolate_shake': 'white',
        'cinnamon': 'brown',
        'dog_toy_ice_cream_cone': 'multicolor',
        'emergency_stop_button_for_sawyer': 'red',
        'fake_flower_in_pot': 'multicolor',
        'fox_head': 'orange',
        'french_dip': 'white',
        'happy_fall_stone': 'white',
        'international_travel_adapter': 'black',
        'lemon': 'yellow',
        'lime': 'green',
        'mentos_gum_can': 'blue',
        'metal_can': 'silver',
        'metal_cylinder_with_holes': 'silver',
        'monster_truck': 'multicolor',
        'muffin': 'brown',
        'ogx_shampoo': 'blue',
        'onion': 'white',
        'peanut_butter': 'brown',
        'plastic_cow': 'white',
        'plastic_duck': 'yellow',
        'playdoh_container': 'yellow',
        'potato': 'brown',
        'purple_small_plastic_fruit': 'purple',
        'rubics_cube': 'multicolor',
        'set_small_plastic_men_police_man': 'black',
        'small_coffe_cup': 'white',
        'soft_beer_bottle_holder': 'red',
        'soft_zebra': 'multicolor',
        'webcam_box': 'green',
    }


def get_color_to_idx():
    """创建颜色到索引的映射"""
    colors = sorted(set(get_color_labels().values()))
    return {color: idx for idx, color in enumerate(colors)}


class ModalityFeatureExtractor(nn.Module):
    """单模态特征提取器"""
    def __init__(self, checkpoint_path, nn_model='resnet18'):
        super(ModalityFeatureExtractor, self).__init__()
        self.nn_model = nn_model
        
        # 创建编码器
        self.rgb_encoder = self._create_resnet(3)
        self.tactile_encoder = self._create_resnet(6)
        
        # 加载预训练权重
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        def adapt_dict(d):
            return {'.'.join(k.split('.')[1:]): v for k, v in d.items()}
            
        self.rgb_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_vis']), strict=False)
        self.tactile_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_tac']), strict=False)
        
        self.eval()

    def _create_resnet(self, n_channels):
        """创建ResNet编码器"""
        resnet = models.resnet18(pretrained=False) if self.nn_model == 'resnet18' else models.resnet50(pretrained=False)
        if n_channels != 3:
            resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        features = list(resnet.children())[:-2]
        features.append(nn.AdaptiveAvgPool2d((1, 1)))
        features.append(nn.Flatten())
        return nn.Sequential(*features)

    @torch.no_grad()
    def forward(self, rgb, tac, modality='fusion'):
        """
        提取特征
        modality: 'visual', 'tactile', 'fusion'
        """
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
    """提取特征和颜色标签"""
    model.to(device)
    model.eval()
    all_features = []
    all_labels = []
    
    # 处理 Subset 对象
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        subset_indices = dataset.indices
    else:
        base_dataset = dataset
        subset_indices = None
    
    # 从文件名提取物体类别
    color_mapping = get_color_labels()
    color_to_idx = get_color_to_idx()
    
    # 创建数据加载器
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                       num_workers=num_workers, pin_memory=True)
    
    print(f"正在提取 {modality} 特征...")
    sample_idx = 0
    with torch.no_grad():
        for data in tqdm(loader):
            rgb_q, _, tac_q, _, _ = data
            
            # 提取特征
            feat = model(rgb_q.to(device), tac_q.to(device), modality=modality)
            all_features.append(feat.cpu())
            
            # 从文件名提取颜色标签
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
                parts = filename.replace('.png', '').split('_')
                
                try:
                    success_idx = parts.index('success') if 'success' in parts else parts.index('failure')
                    object_name = '_'.join(parts[:success_idx])
                    color_name = color_mapping[object_name]
                    color_idx = color_to_idx[color_name]
                    batch_labels.append(color_idx)
                except (ValueError, KeyError):
                    batch_labels.append(-1)
            
            all_labels.append(torch.tensor(batch_labels, dtype=torch.long))
            sample_idx += batch_size_actual

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    # 过滤无效标签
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


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")
    
    checkpoint_path = '/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth'
    batch_size = 256
    num_workers = 16
    epochs = 60
    
    print("="*80)
    print("任务 U_vis (视觉唯一性): 物体颜色分类 - 测试集线性探测评估")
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
    
    color_to_idx = get_color_to_idx()
    num_color_classes = len(color_to_idx)
    idx_to_color = {v: k for k, v in color_to_idx.items()}
    print(f"\n颜色类别数量: {num_color_classes}")
    print(f"颜色类别: {list(color_to_idx.keys())}")
    
    # 定义三种模态
    modalities = ['visual', 'tactile', 'fusion']
    results = {}
    
    for modality in modalities:
        print(f"\n{'='*80}")
        print(f"评估 {modality.upper()} 分支")
        print(f"{'='*80}")
        
        # 提取特征
        train_features, train_labels = extract_features_and_labels(
            model, test_train_subset, modality, device, batch_size, num_workers
        )
        val_features, val_labels = extract_features_and_labels(
            model, test_val_subset, modality, device, batch_size, num_workers
        )
        
        print(f"训练线性分类器 ({modality})...")
        val_preds, val_acc = train_classifier(
            train_features, train_labels,
            val_features, val_labels,
            num_color_classes, device, epochs
        )
        
        results[modality] = {
            'accuracy': val_acc,
            'predictions': val_preds,
            'true_labels': val_labels.cpu().numpy()
        }
        
        print(f"\n{modality.upper()} 分支颜色分类准确率: {val_acc * 100:.2f}%")
    
    del model
    torch.cuda.empty_cache()
    
    print(f"\n{'='*80}")
    print("最终评估结果")
    print(f"{'='*80}")
    print(f"视觉分支准确率:   {results['visual']['accuracy'] * 100:.2f}%")
    print(f"触觉分支准确率:   {results['tactile']['accuracy'] * 100:.2f}%")
    print(f"融合分支准确率:   {results['fusion']['accuracy'] * 100:.2f}%")
    print(f"\n预期: 视觉 >> 触觉 ≈ 融合")
    print(f"实际: 视觉 {'>' if results['visual']['accuracy'] > results['tactile']['accuracy'] else '<'} 触觉")

    # ========== 添加触觉分支混淆矩阵分析 ==========
    print(f"\n{'='*80}")
    print("触觉分支混淆矩阵分析")
    print(f"{'='*80}")
    print("\n目的: 分析触觉分支是否通过物体身份关联来'猜测'颜色")
    print("如果触觉在颜色相似的物体上出错，则证明它无法真正感知颜色\n")
    
    # 获取实际出现的颜色
    actual_colors = sorted(set(results['tactile']['true_labels']))
    actual_color_names = [idx_to_color[i] for i in actual_colors]
    
    # 绘制触觉分支混淆矩阵
    cm_save_path = "tactile_confusion_matrix.png"
    plot_confusion_matrix(
        results['tactile']['true_labels'],
        results['tactile']['predictions'],
        actual_color_names,
        "Tactile Branch - Color Classification Confusion Matrix",
        save_path=cm_save_path
    )
    
    # 分析混淆模式
    analyze_tactile_confusion(
        results['tactile']['true_labels'],
        results['tactile']['predictions'],
        actual_color_names
    )
    
    # 对比：绘制视觉分支混淆矩阵作为参考
    print(f"\n{'='*80}")
    print("视觉分支混淆矩阵（作为对比参考）")
    print(f"{'='*80}")
    
    cm_visual_save_path = "visual_confusion_matrix.png"
    plot_confusion_matrix(
        results['visual']['true_labels'],
        results['visual']['predictions'],
        actual_color_names,
        "Visual Branch - Color Classification Confusion Matrix",
        save_path=cm_visual_save_path
    )
    
    print(f"\n{'='*80}")
    print("视觉分支详细分类报告:")
    print(f"{'='*80}")
    # 只使用实际出现的颜色类别
    actual_colors = sorted(set(results['visual']['true_labels']))
    actual_color_names = [idx_to_color[i] for i in actual_colors]
    print(classification_report(
        results['visual']['true_labels'],
        results['visual']['predictions'],
        labels=actual_colors,
        target_names=actual_color_names,
        zero_division=0
    ))


if __name__ == "__main__":
    main()

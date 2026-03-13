"""
测试集线性探测评估脚本
用于评估预训练模型在测试集物体上的分类性能（Linear Probing）

评估方法：
1. 冻结预训练的特征提取器
2. 在测试集上划分 train/val (80%/20%)
3. 仅训练线性分类器（8类物体）
4. 报告：Category Accuracy, Hard/Soft Accuracy, Rough/Smooth Accuracy
"""

import torch
from torchvision import models
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
from tqdm import tqdm
import numpy as np
import random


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


def get_object_attributes():
    """物体物理属性映射"""
    return {
        '3d_printed_blue_connector': ('hard', 'smooth'),
        '3d_printed_white_ball': ('hard', 'smooth'),
        'aspirin': ('hard', 'smooth'),
        'bandaid_box': ('hard', 'smooth'),
        'brown_paper_cup_2_upside': ('soft', 'rough'),
        'chocolate_shake': ('soft', 'smooth'),
        'cinnamon': ('hard', 'rough'),
        'dog_toy_ice_cream_cone': ('soft', 'rough'),
        'emergency_stop_button_for_sawyer': ('hard', 'smooth'),
        'fake_flower_in_pot': ('soft', 'smooth'),
        'fox_head': ('hard', 'smooth'),
        'french_dip': ('soft', 'rough'),
        'happy_fall_stone': ('hard', 'rough'),
        'international_travel_adapter': ('hard', 'smooth'),
        'lemon': ('hard', 'rough'),
        'lime': ('hard', 'rough'),
        'mentos_gum_can': ('hard', 'smooth'),
        'metal_can': ('hard', 'smooth'),
        'metal_cylinder_with_holes': ('hard', 'smooth'),
        'monster_truck': ('hard', 'smooth'),
        'muffin': ('soft', 'rough'),
        'ogx_shampoo': ('hard', 'smooth'),
        'onion': ('hard', 'rough'),
        'peanut_butter': ('soft', 'smooth'),
        'plastic_cow': ('hard', 'smooth'),
        'plastic_duck': ('hard', 'smooth'),
        'playdoh_container': ('hard', 'smooth'),
        'potato': ('soft', 'rough'),
        'purple_small_plastic_fruit': ('hard', 'smooth'),
        'red_apple': ('hard', 'smooth'),
        'red_bull': ('hard', 'smooth'),
        'red_turtle': ('hard', 'smooth'),
        'rubics_cube': ('hard', 'smooth'),
        'set_small_plastic_men_police_man': ('hard', 'smooth'),
        'small_coffe_cup': ('hard', 'smooth'),
        'soft_beer_bottle_holder': ('soft', 'smooth'),
        'soft_blue_hexagon': ('soft', 'smooth'),
        'soft_red_cube': ('soft', 'smooth'),
        'soft_zebra': ('soft', 'smooth'),
        'webcam_box': ('hard', 'smooth')
    }


class FeatureExtractor(nn.Module):
    """特征提取器（冻结的预训练编码器）"""
    def __init__(self, checkpoint_path, nn_model='resnet18'):
        super(FeatureExtractor, self).__init__()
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
        
        print("✅ 使用base encoder的512维特征（不使用projection head）")
        self.eval()

    def _create_resnet(self, n_channels):
        """创建ResNet编码器"""
        resnet = models.resnet18(pretrained=False) if self.nn_model == 'resnet18' else models.resnet50(pretrained=False)
        if n_channels != 3:
            resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return nn.Sequential(*list(resnet.children())[:-2], nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())

    @torch.no_grad()
    def forward(self, rgb, tac):
        """提取1024维特征（512 RGB + 512 Tactile）"""
        f_v = self.rgb_encoder(rgb)
        f_t = self.tactile_encoder(tac)
        return torch.cat((f_v, f_t), dim=1)


class SimpleLinearHead(nn.Module):
    """线性分类器"""
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
        
    def forward(self, x):
        return self.fc(x)


def get_offline_features_and_labels(model, dataset, device, batch_size=256, num_workers=16):
    """
    离线提取特征和物体类别标签
    从文件名提取物体类别（而非success/failure标签）
    """
    model.to(device)
    model.eval()
    all_features = []
    all_labels = []
    
    # 处理 Subset 对象
    from torch.utils.data import Subset
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
        subset_indices = dataset.indices
    else:
        base_dataset = dataset
        subset_indices = None
    
    # 从文件名提取类别映射
    print("从文件名提取物体类别...")
    classes = set()
    samples_to_check = base_dataset.samples if subset_indices is None else [base_dataset.samples[i] for i in subset_indices]
    for sample in samples_to_check:
        gelA_path = sample[0]
        filename = gelA_path.name
        parts = filename.replace('.png', '').split('_')
        
        try:
            success_idx = parts.index('success') if 'success' in parts else parts.index('failure')
            object_name = '_'.join(parts[:success_idx])
            classes.add(object_name)
        except ValueError:
            continue
    
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted(classes))}
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    print(f"发现 {len(class_to_idx)} 个物体类别")
    
    # 创建数据加载器
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                       num_workers=num_workers, pin_memory=True)
    
    print("正在提取特征...")
    sample_idx = 0
    with torch.no_grad():
        for data in tqdm(loader):
            rgb_q, _, tac_q, _, _ = data
            
            # 提取特征
            feat = model(rgb_q.to(device), tac_q.to(device))
            all_features.append(feat.cpu())
            
            # 从文件名提取物体类别标签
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
                    label = class_to_idx[object_name]
                    batch_labels.append(label)
                except (ValueError, KeyError):
                    batch_labels.append(-1)
            
            all_labels.append(torch.tensor(batch_labels, dtype=torch.long))
            sample_idx += batch_size_actual
    
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    return features, labels, class_to_idx, idx_to_class


def calculate_attributes_accuracy(preds, true_labels, idx_to_class):
    """
    计算物理属性准确率
    
    返回:
        hard_soft_acc: 软硬属性准确率
        rough_smooth_acc: 粗糙/光滑属性准确率
    """
    object_attrs = get_object_attributes()
    
    # 将索引转换为类别名称
    pred_classes = [idx_to_class[pred] for pred in preds]
    true_classes = [idx_to_class[label] for label in true_labels]
    
    # 计算准确率
    hard_soft_correct = 0
    rough_smooth_correct = 0
    total = len(preds)
    
    for pred, true in zip(pred_classes, true_classes):
        if pred not in object_attrs or true not in object_attrs:
            continue
            
        true_attrs = object_attrs[true]
        pred_attrs = object_attrs[pred]
        
        if pred_attrs[0] == true_attrs[0]:
            hard_soft_correct += 1
        if pred_attrs[1] == true_attrs[1]:
            rough_smooth_correct += 1
    
    hard_soft_acc = hard_soft_correct / total
    rough_smooth_acc = rough_smooth_correct / total
    
    return hard_soft_acc, rough_smooth_acc


def main():
    # ============================================================================
    # 配置参数
    # ============================================================================
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")
    
    checkpoint_path = '/data1/czz/szh/mvitac_ckpt/2026-02-10_15-24-01/model_epoch_0230_loss_4.0361.pth'
    batch_size = 128
    num_workers = 16
    epochs = 60
    
    # ============================================================================
    # 1. 加载测试集
    # ============================================================================
    print("="*80)
    print("测试集线性探测评估（Linear Probing on Test Set）")
    print("="*80)
    print("\n=== 加载测试集 ===")
    
    dataset = ContrastiveLearningDataset(
        root_folder='/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise'
    )
    test_ds = dataset.get_dataset('calandra_label_test', 2)
    print(f"测试集样本数: {len(test_ds)}")
    
    # ============================================================================
    # 2. 在测试集上划分 train/val
    # ============================================================================
    print("\n=== 在测试集上进行 train/val 划分 (80%/20%) ===")
    test_train_size = int(len(test_ds) * 0.8)
    test_val_size = len(test_ds) - test_train_size
    test_train_subset, test_val_subset = random_split(test_ds, [test_train_size, test_val_size])
    
    print(f"测试集训练子集: {len(test_train_subset)} 样本")
    print(f"测试集验证子集: {len(test_val_subset)} 样本")
    
    # ============================================================================
    # 3. 提取特征
    # ============================================================================
    print(f"\n=== 提取特征 ===")
    print(f"加载模型: {checkpoint_path}")
    extractor = FeatureExtractor(checkpoint_path)
    
    test_train_X, test_train_Y, test_train_class_to_idx, test_train_idx_to_class = get_offline_features_and_labels(
        extractor, test_train_subset, device, batch_size, num_workers
    )
    test_val_X, test_val_Y, test_val_class_to_idx, test_val_idx_to_class = get_offline_features_and_labels(
        extractor, test_val_subset, device, batch_size, num_workers
    )
    
    # 验证标签空间一致性
    if test_train_class_to_idx != test_val_class_to_idx:
        print("⚠️  重新映射验证集标签...")
        test_val_Y_remapped = []
        for label in test_val_Y.numpy():
            val_class_name = test_val_idx_to_class[label]
            if val_class_name in test_train_class_to_idx:
                test_val_Y_remapped.append(test_train_class_to_idx[val_class_name])
            else:
                test_val_Y_remapped.append(-1)
        test_val_Y = torch.tensor(test_val_Y_remapped, dtype=torch.long)
        
        # 过滤无效标签
        valid_mask = test_val_Y != -1
        test_val_X = test_val_X[valid_mask]
        test_val_Y = test_val_Y[valid_mask]
    
    num_test_classes = len(test_train_class_to_idx)
    print(f"\n测试集类别数: {num_test_classes}")
    print(f"测试集类别: {list(test_train_class_to_idx.keys())}")
    
    # 清理内存
    del extractor
    torch.cuda.empty_cache()
    
    # ============================================================================
    # 4. 训练线性分类器
    # ============================================================================
    print("\n=== 训练线性分类器 ===")
    classifier = SimpleLinearHead(in_dim=1024, num_classes=num_test_classes).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(
        TensorDataset(test_train_X, test_train_Y), 
        batch_size=batch_size, 
        shuffle=True
    )
    
    best_val_acc = 0
    for epoch in range(epochs):
        classifier.train()
        total_loss = 0
        correct = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            logits = classifier(batch_x)
            loss = criterion(logits, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            correct += (logits.argmax(1) == batch_y).sum().item()
        
        train_acc = correct / len(test_train_X)
        
        # 验证集评估
        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(test_val_X.to(device))
            val_acc = (val_logits.argmax(1) == test_val_Y.to(device)).float().mean().item()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train Loss: {total_loss/len(train_loader):.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    
    # ============================================================================
    # 5. 最终评估
    # ============================================================================
    print("\n" + "="*80)
    print("最终评估结果")
    print("="*80)
    
    classifier.eval()
    with torch.no_grad():
        # 训练子集
        train_logits = classifier(test_train_X.to(device))
        train_preds = train_logits.argmax(1).cpu().numpy()
        train_acc = (train_logits.argmax(1) == test_train_Y.to(device)).float().mean().item()
        
        # 验证子集
        val_logits = classifier(test_val_X.to(device))
        val_preds = val_logits.argmax(1).cpu().numpy()
        val_acc = (val_logits.argmax(1) == test_val_Y.to(device)).float().mean().item()
    
    print(f"\n【Category Accuracy】")
    print(f"  训练子集: {train_acc * 100:.2f}%")
    print(f"  验证子集: {val_acc * 100:.2f}%")
    
    # 计算物理属性准确率
    print(f"\n【Physical Attributes Accuracy】")
    try:
        # 训练子集
        train_hard_soft_acc, train_rough_smooth_acc = calculate_attributes_accuracy(
            train_preds, test_train_Y.numpy(), test_train_idx_to_class
        )
        print(f"  训练子集 Hard/Soft: {train_hard_soft_acc * 100:.2f}%")
        print(f"  训练子集 Rough/Smooth: {train_rough_smooth_acc * 100:.2f}%")
        
        # 验证子集
        val_hard_soft_acc, val_rough_smooth_acc = calculate_attributes_accuracy(
            val_preds, test_val_Y.numpy(), test_train_idx_to_class
        )
        print(f"  验证子集 Hard/Soft: {val_hard_soft_acc * 100:.2f}%")
        print(f"  验证子集 Rough/Smooth: {val_rough_smooth_acc * 100:.2f}%")
    except Exception as e:
        print(f"  属性评估失败: {e}")
    
    # ============================================================================
    # 6. 论文报告指标
    # ============================================================================
    print("\n" + "="*80)
    print("📊 论文报告指标（测试集验证子集）")
    print("="*80)
    print(f"Category Accuracy:      {val_acc * 100:.2f}%")
    try:
        print(f"Hard/Soft Accuracy:     {val_hard_soft_acc * 100:.2f}%")
        print(f"Rough/Smooth Accuracy:  {val_rough_smooth_acc * 100:.2f}%")
    except:
        pass
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

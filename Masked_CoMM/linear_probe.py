"""
Masked_CoMM 测试集线性探测评估脚本
用于评估预训练模型在测试集物体上的分类性能（Linear Probing）

评估方法：
1. 冻结预训练的特征提取器
2. 在测试集上划分 train/val (80%/20%)
3. 仅训练线性分类器（8类物体）
4. 报告：Category Accuracy, Hard/Soft Accuracy, Rough/Smooth Accuracy
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset.calandra import CalandraDataset, CalandraDataModule
from pl_modules.comm import Masked_CoMM
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter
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


class LinearClassifier(nn.Module):
    """线性分类器"""
    def __init__(self, num_classes, feature_dim=256):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def load_model(checkpoint_path, device):
    """加载Masked_CoMM模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['hyper_parameters']
    state_dict = checkpoint['state_dict']

    optim_kwargs = cfg.optim if hasattr(cfg, "optim") else cfg.get("optim", {})
    model_cfg = cfg.model if hasattr(cfg, "model") else cfg.get("model", {})
    
    # 获取配置参数
    if hasattr(model_cfg, "fusion_config"):
        fusion_cfg = model_cfg.fusion_config
        embed_dim = fusion_cfg.embed_dim
        n_heads = fusion_cfg.n_heads
        n_layers = fusion_cfg.n_layers
        mask_prob = fusion_cfg.mask_prob
        mask_prob_end = fusion_cfg.mask_prob_end
        mask_schedule = fusion_cfg.mask_schedule
    else:
        try:
            encoder_cfg = model_cfg.model.encoder
            embed_dim = encoder_cfg.embed_dim
            n_heads = encoder_cfg.n_heads
            n_layers = encoder_cfg.n_layers
            mask_prob = encoder_cfg.mask_prob
            mask_prob_end = encoder_cfg.mask_prob_end
            mask_schedule = encoder_cfg.mask_schedule
        except:
            embed_dim = 256
            n_heads = 8
            n_layers = 4
            mask_prob = 0.5
            mask_prob_end = 0.8
            mask_schedule = "linear"
    
    if hasattr(model_cfg, "adapters"):
        dim_tokens = model_cfg.adapters[0].dim_tokens
    elif hasattr(model_cfg, "model") and hasattr(model_cfg.model.encoder, "input_adapters"):
        dim_tokens = model_cfg.model.encoder.input_adapters[0].dim_tokens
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
            print(f"⚠️  配置不一致：配置 embed_dim={embed_dim}，实际 embed_dim={actual_embed_dim}")
            embed_dim = actual_embed_dim
            dim_tokens = actual_embed_dim
            in_dim = actual_embed_dim
    
    actual_n_layers = sum(1 for k in state_dict.keys() if k.startswith('encoder.fusion_transformer.resblocks.') and k.endswith('.ln_1.weight'))
    if actual_n_layers != n_layers:
        print(f"⚠️  配置不一致：配置 n_layers={n_layers}，实际 n_layers={actual_n_layers}")
        n_layers = actual_n_layers
    
    if embed_dim == 256:
        expected_n_heads = 8
    elif embed_dim == 128:
        expected_n_heads = 4
    else:
        expected_n_heads = embed_dim // 32
    
    if n_heads != expected_n_heads:
        print(f"⚠️  配置不一致：配置 n_heads={n_heads}，推断 n_heads={expected_n_heads}")
        n_heads = expected_n_heads

    print(f"重建模型: embed_dim={embed_dim}, n_heads={n_heads}, n_layers={n_layers}")
    
    # 重建模型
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
        loss_kwargs={"temperature": 0.1},
        mask_prob=mask_prob,
        mask_prob_end=mask_prob_end,
        mask_schedule=mask_schedule
    )
    
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    return model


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


def extract_features(model, dataloader, device):
    """提取特征"""
    features = []
    labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            modalities, y = batch
            modalities = [mod.to(device) for mod in modalities]
            
            all_masks = model.gen_all_possible_masks(len(modalities))
            z = model.encoder(modalities, mask_modalities=all_masks[-1:])
            z = model.head(z[0])
            
            features.append(z.cpu().numpy())
            labels.append(y.cpu().numpy())
    
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    return features, labels


def train_classifier(train_features, train_labels, val_features, val_labels, num_classes, device, epochs=60):
    """训练线性分类器"""
    classifier = LinearClassifier(num_classes, feature_dim=train_features.shape[1]).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    train_features = torch.tensor(train_features).to(device)
    train_labels = torch.tensor(train_labels).to(device)
    val_features = torch.tensor(val_features).to(device)
    val_labels = torch.tensor(val_labels).to(device)
    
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
                val_loss = criterion(val_logits, val_labels)
                val_acc = (val_logits.argmax(dim=1) == val_labels).float().mean().item()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            print(f"Epoch {epoch+1}: Train Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
    
    classifier.eval()
    with torch.no_grad():
        train_logits = classifier(train_features)
        train_preds = train_logits.argmax(dim=1).cpu().numpy()
        train_acc = (train_logits.argmax(dim=1) == train_labels).float().mean().item()
        
        val_logits = classifier(val_features)
        val_preds = val_logits.argmax(dim=1).cpu().numpy()
        val_acc = (val_logits.argmax(dim=1) == val_labels).float().mean().item()
    
    return train_preds, train_acc, val_preds, val_acc


def calculate_attributes_accuracy(preds, true_labels, idx_to_class):
    """计算物理属性准确率"""
    object_attrs = get_object_attributes()
    
    pred_classes = [idx_to_class[pred] for pred in preds]
    true_classes = [idx_to_class[label] for label in true_labels]
    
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
    
    checkpoint_path = "/data1/czz/szh/Masked_CoMM_ckpt/2026-02-10-17-42/checkpoint-loss-epoch=79-val_loss=0.33.ckpt"
    dataset_path = "/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise"
    batch_size = 32
    num_workers = 4
    epochs = 60
    
    # ============================================================================
    # 1. 加载测试集
    # ============================================================================
    print("="*80)
    print("Masked_CoMM 测试集线性探测评估（Linear Probing on Test Set）")
    print("="*80)
    print("\n=== 加载测试集 ===")
    
    # 创建测试集数据集
    test_dataset = CalandraDataset(
        root_dir=dataset_path,
        split='test',
        phase='during',
        usage="test"
    )
    print(f"测试集样本数: {len(test_dataset)}")
    print(f"测试集类别数: {len(test_dataset.class_to_idx)}")
    print(f"测试集类别: {list(test_dataset.class_to_idx.keys())}")
    
    # ============================================================================
    # 2. 在测试集上划分 train/val
    # ============================================================================
    print("\n=== 在测试集上进行 train/val 划分 (80%/20%) ===")
    test_train_size = int(len(test_dataset) * 0.8)
    test_val_size = len(test_dataset) - test_train_size
    
    indices = list(range(len(test_dataset)))
    np.random.shuffle(indices)
    train_indices = indices[:test_train_size]
    val_indices = indices[test_train_size:]
    
    test_train_subset = Subset(test_dataset, train_indices)
    test_val_subset = Subset(test_dataset, val_indices)
    
    print(f"测试集训练子集: {len(test_train_subset)} 样本")
    print(f"测试集验证子集: {len(test_val_subset)} 样本")
    
    # 创建数据加载器
    train_loader = DataLoader(
        test_train_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=eval_collate_fn
    )
    
    val_loader = DataLoader(
        test_val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=eval_collate_fn
    )
    
    # ============================================================================
    # 3. 加载模型并提取特征
    # ============================================================================
    print(f"\n=== 加载模型并提取特征 ===")
    print(f"加载模型: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    
    print("提取训练子集特征...")
    train_features, train_labels = extract_features(model, train_loader, device)
    
    print("提取验证子集特征...")
    val_features, val_labels = extract_features(model, val_loader, device)
    
    num_classes = len(test_dataset.class_to_idx)
    idx_to_class = test_dataset.idx_to_class
    
    print(f"\n特征维度: {train_features.shape[1]}")
    print(f"类别数: {num_classes}")
    
    # 清理内存
    del model
    torch.cuda.empty_cache()
    
    # ============================================================================
    # 4. 训练线性分类器
    # ============================================================================
    print("\n=== 训练线性分类器 ===")
    train_preds, train_acc, val_preds, val_acc = train_classifier(
        train_features, train_labels, val_features, val_labels, num_classes, device, epochs
    )
    
    # ============================================================================
    # 5. 最终评估
    # ============================================================================
    print("\n" + "="*80)
    print("最终评估结果")
    print("="*80)
    
    print(f"\n【Category Accuracy】")
    print(f"  训练子集: {train_acc * 100:.2f}%")
    print(f"  验证子集: {val_acc * 100:.2f}%")
    
    # 计算物理属性准确率
    print(f"\n【Physical Attributes Accuracy】")
    try:
        train_hard_soft_acc, train_rough_smooth_acc = calculate_attributes_accuracy(
            train_preds, train_labels, idx_to_class
        )
        print(f"  训练子集 Hard/Soft: {train_hard_soft_acc * 100:.2f}%")
        print(f"  训练子集 Rough/Smooth: {train_rough_smooth_acc * 100:.2f}%")
        
        val_hard_soft_acc, val_rough_smooth_acc = calculate_attributes_accuracy(
            val_preds, val_labels, idx_to_class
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

"""
任务 R (冗余项): 物理类别识别 - 测试集线性探测评估

目标：验证模型能否提取视觉和触觉共享的物理属性信息（形状、硬度）。
预期：融合分支准确率 > 单模态分支准确率

物理类别分类（基于 Form 和硬度）：
- 硬质几何体 (hard_geometric): cube, sphere, cylinder 等硬质规则形状
- 软质物体 (soft): 柔软、可变形的物体
- 自然物体 (natural): 水果、蔬菜等自然形状

评估方法：
1. 冻结预训练的特征提取器
2. 在测试集上划分 train/val (80%/20%)
3. 分别使用视觉、触觉、融合三种模态提取特征
4. 仅训练线性分类器进行物理类别分类
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset.calandra import CalandraDataset
from pl_modules.comm import CoMM
from models.mmfusion import MMFusion
from models.resnet import ResNet18Encoder
from models.input_adapters import PatchedInputAdapter
import numpy as np
from sklearn.metrics import classification_report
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


def get_form_labels():
    """
    定义物体到物理类别的映射关系
    0: 硬质几何体 (hard_geometric) - 规则形状、坚硬
    1: 软质物体 (soft) - 柔软、可变形
    2: 自然物体 (natural) - 水果、蔬菜等自然形状
    """
    return {
        # 0 - 硬质几何体 (hard_geometric)
        '3d_printed_blue_connector': 0,
        '3d_printed_white_ball': 0,
        'aspirin': 0,
        'bandaid_box': 0,
        'emergency_stop_button_for_sawyer': 0,
        'international_travel_adapter': 0,
        'mentos_gum_can': 0,
        'metal_can': 0,
        'metal_cylinder_with_holes': 0,
        'monster_truck': 0,
        'playdoh_container': 0,
        'plastic_cow': 0,
        'plastic_duck': 0,
        'red_bull': 0,
        'rubics_cube': 0,
        'set_small_plastic_men_police_man': 0,
        'small_coffe_cup': 0,
        'webcam_box': 0,
        'ogx_shampoo': 0,
        'peanut_butter': 0,
        'fox_head': 0,
        
        # 1 - 软质物体 (soft)
        'brown_paper_cup_2_upside': 1,
        'chocolate_shake': 1,
        'dog_toy_ice_cream_cone': 1,
        'fake_flower_in_pot': 1,
        'french_dip': 1,
        'muffin': 1,
        'red_turtle': 1,
        'soft_beer_bottle_holder': 1,
        'soft_blue_hexagon': 1,
        'soft_red_cube': 1,
        'soft_zebra': 1,
        
        # 2 - 自然物体 (natural)
        'cinnamon': 2,
        'happy_fall_stone': 2,
        'lemon': 2,
        'lime': 2,
        'onion': 2,
        'potato': 2,
        'purple_small_plastic_fruit': 2,
        'red_apple': 2,
    }


def get_form_to_idx():
    """创建物理类别到索引的映射"""
    return {
        'hard_geometric': 0,
        'soft': 1,
        'natural': 2
    }


class LinearClassifier(nn.Module):
    """线性分类器"""
    def __init__(self, num_classes, feature_dim=256):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def load_model(checkpoint_path, device):
    """加载CoMM模型"""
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
    else:
        embed_dim = 256
        n_heads = 8
        n_layers = 4
    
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
        dropout=0
    )
    
    projection = CoMM._build_mlp(in_dim=in_dim, mlp_dim=mlp_dim, out_dim=out_dim)
    
    model = CoMM(
        encoder=mmfusion,
        projection=projection,
        optim_kwargs=optim_kwargs,
        loss_kwargs={"temperature": 0.1}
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


def extract_features(model, dataloader, modality_mask, device):
    """提取特征"""
    features = []
    labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            modalities, y = batch
            modalities = [mod.to(device) for mod in modalities]
            
            z = model.encoder(modalities, mask_modalities=modality_mask)
            z = model.head(z[0])
            
            features.append(z.cpu().numpy())
            labels.append(y.cpu().numpy())
    
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    return features, labels


def convert_object_labels_to_form_labels(object_labels, idx_to_class):
    """将物体类别标签转换为物理类别标签"""
    form_mapping = get_form_labels()
    
    form_labels = []
    for obj_idx in object_labels:
        obj_name = idx_to_class[int(obj_idx)]
        if obj_name in form_mapping:
            form_type = form_mapping[obj_name]
            form_labels.append(form_type)
        else:
            # 未知物体默认为硬质几何体
            form_labels.append(0)
    
    return np.array(form_labels)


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
    
    checkpoint_path = "/data1/czz/szh/CoMM_ckpt/2026-01-29-17:01/checkpoint-loss-epoch=94-val_loss=0.27.ckpt"
    dataset_path = "/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise"
    batch_size = 32
    num_workers = 4
    epochs = 60
    
    print("="*80)
    print("任务 R (冗余项): 物理类别识别 - 测试集线性探测评估")
    print("="*80)
    print("\n=== 加载测试集 ===")
    
    test_dataset = CalandraDataset(
        root_dir=dataset_path,
        split='test',
        phase='during',
        usage='test'
    )
    print(f"测试集样本数: {len(test_dataset)}")
    print(f"测试集类别数: {len(test_dataset.class_to_idx)}")
    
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
    
    print(f"\n=== 加载模型 ===")
    print(f"加载模型: {checkpoint_path}")
    model = load_model(checkpoint_path, device)
    
    idx_to_class = test_dataset.idx_to_class
    form_to_idx = get_form_to_idx()
    num_form_classes = len(form_to_idx)
    idx_to_form = {v: k for k, v in form_to_idx.items()}
    print(f"\n物理类别数量: {num_form_classes}")
    print(f"物理类别: {list(form_to_idx.keys())}")
    
    # 定义三种模态掩码
    modality_masks = {
        'visual': [[True, False]],
        'tactile': [[False, True]],
        'fusion': [[True, True]]
    }
    
    results = {}
    
    for modality_name, mask in modality_masks.items():
        print(f"\n{'='*80}")
        print(f"评估 {modality_name.upper()} 分支")
        print(f"{'='*80}")
        
        print("提取训练子集特征...")
        train_features, train_object_labels = extract_features(model, train_loader, mask, device)
        print("提取验证子集特征...")
        val_features, val_object_labels = extract_features(model, val_loader, mask, device)
        
        train_form_labels = convert_object_labels_to_form_labels(train_object_labels, idx_to_class)
        val_form_labels = convert_object_labels_to_form_labels(val_object_labels, idx_to_class)
        
        print(f"训练线性分类器 ({modality_name})...")
        val_preds, val_acc = train_classifier(
            train_features, train_form_labels,
            val_features, val_form_labels,
            num_form_classes, device, epochs
        )
        
        results[modality_name] = {
            'accuracy': val_acc,
            'predictions': val_preds,
            'true_labels': val_form_labels
        }
        
        print(f"\n{modality_name.upper()} 分支物理类别分类准确率: {val_acc * 100:.2f}%")
    
    del model
    torch.cuda.empty_cache()
    
    print(f"\n{'='*80}")
    print("最终评估结果")
    print(f"{'='*80}")
    print(f"视觉分支准确率:   {results['visual']['accuracy'] * 100:.2f}%")
    print(f"触觉分支准确率:   {results['tactile']['accuracy'] * 100:.2f}%")
    print(f"融合分支准确率:   {results['fusion']['accuracy'] * 100:.2f}%")
    print(f"\n预期: 融合 > 单模态")
    print(f"实际: 融合 {'>' if results['fusion']['accuracy'] > max(results['visual']['accuracy'], results['tactile']['accuracy']) else '<'} 单模态")
    
    print(f"\n{'='*80}")
    print("融合分支详细物理类别分类报告:")
    print(f"{'='*80}")
    print(classification_report(
        results['fusion']['true_labels'],
        results['fusion']['predictions'],
        target_names=[idx_to_form[i] for i in range(num_form_classes)],
        zero_division=0
    ))


if __name__ == "__main__":
    main()

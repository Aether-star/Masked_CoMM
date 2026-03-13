"""
模型评估脚本
该脚本用于评估预训练的MVitAC模型在下游分类任务上的性能
使用线性分类器在冻结的特征提取器上进行训练和测试
"""

# import torch
# from torchvision import models
# from torch import nn
# from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
# from tqdm import tqdm
# from utils import accuracy
# import os
# import wandb

# # ============================================================================
# # 辅助函数和模型定义
# # ============================================================================

# def adapt_state_dict(state_dict):
#     """
#     调整状态字典的键名以匹配ResNet模型的预期键名
    
#     参数:
#         state_dict: 原始状态字典
    
#     返回:
#         adapted_state_dict: 调整后的状态字典
#     """
#     adapted_state_dict = {}
#     for k, v in state_dict.items():
#         # 移除键名中的前缀数字
#         new_key = '.'.join(k.split('.')[1:])
#         adapted_state_dict[new_key] = v
#     return adapted_state_dict


# class LinearClassifier(nn.Module):
#     """
#     线性分类器模型
#     使用预训练的ResNet编码器提取RGB和触觉特征，然后通过线性层进行分类
#     """
    
#     def __init__(self, num_classes, checkpoint_path, nn_model='resnet18', pretrained=True):
#         """
#         初始化线性分类器
        
#         参数:
#             num_classes: 分类类别数
#             checkpoint_path: 预训练模型检查点路径
#             nn_model: 骨干网络类型（'resnet18'或'resnet50'）
#             pretrained: 是否加载预训练权重
#         """
#         super(LinearClassifier, self).__init__()
#         self.nn_model = nn_model
        
#         # 创建RGB图像编码器（3通道输入）
#         self.rgb_encoder = self.create_resnet_encoder(3)
        
#         # 创建触觉图像编码器（6通道输入，两个GelSight传感器）
#         self.tactile_encoder = self.create_resnet_encoder(6)
        
#         if pretrained:
#             # 加载预训练检查点
#             checkpoint = torch.load(checkpoint_path)
            
#             # 调整状态字典的键名
#             adapted_rgb_state_dict = adapt_state_dict(checkpoint['state_dict_vis'])
#             adapted_tactile_state_dict = adapt_state_dict(checkpoint['state_dict_tac'])
            
#             # 加载视觉和触觉编码器的权重
#             self.rgb_encoder.load_state_dict(adapted_rgb_state_dict, strict=False)
#             self.tactile_encoder.load_state_dict(adapted_tactile_state_dict, strict=False)
            
#             # 冻结编码器的权重（只训练线性分类层）
#             for param in self.rgb_encoder.parameters():
#                 param.requires_grad = False
#             for param in self.tactile_encoder.parameters():
#                 param.requires_grad = False
        
#         # 线性分类层（输入为两个编码器的特征拼接，ResNet-18输出512维特征）
#         self.linear_layer = nn.Linear(512 * 2, num_classes)
    
#     def create_resnet_encoder(self, n_channels):
#         """
#         创建ResNet编码器
        
#         参数:
#             n_channels: 输入通道数
        
#         返回:
#             encoder: ResNet编码器（不包含分类层）
#         """
#         if self.nn_model == 'resnet18':
#             resnet = models.resnet18(pretrained=False)
#         elif self.nn_model == 'resnet50':
#             resnet = models.resnet50(pretrained=False)
        
#         # 如果输入通道数不是3，修改第一个卷积层
#         if n_channels != 3:
#             resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
#         # 移除平均池化层和全连接层
#         features = list(resnet.children())[:-2]
#         # 添加自适应平均池化和展平层
#         features.append(nn.AdaptiveAvgPool2d((1, 1)))
#         features.append(nn.Flatten())
        
#         return nn.Sequential(*features)

#     def forward(self, rgb_input, tactile_input):
#         """
#         前向传播
        
#         参数:
#             rgb_input: RGB图像输入
#             tactile_input: 触觉图像输入
        
#         返回:
#             分类logits
#         """
#         # 提取RGB特征
#         rgb_features = self.rgb_encoder(rgb_input)
#         # 提取触觉特征
#         tactile_features = self.tactile_encoder(tactile_input)
        
#         # 拼接两个模态的特征
#         combined_features = torch.cat((rgb_features, tactile_features), dim=1)
        
#         # 通过线性层得到分类结果
#         return self.linear_layer(combined_features)


# # ============================================================================
# # 设备和模型初始化
# # ============================================================================

# # 确定计算设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")

# # 预训练模型检查点路径
# checkpoint_path = 'runs/Feb03_13-47-45_GPUserver/model_20_best_Calandra.pth'

# # 创建线性分类器（10个类别）
# linear_classifier = LinearClassifier(
#     num_classes=10, 
#     checkpoint_path=checkpoint_path, 
#     nn_model='resnet18', 
#     pretrained=True
# )

# # 将模型移动到设备
# linear_classifier = linear_classifier.to(device)

# # ============================================================================
# # 数据集准备
# # ============================================================================

# # 训练配置
# batch_size = 256  # 批次大小
# num_workers = 16  # 数据加载工作进程数
# use_wandb = True  # 是否使用Weights & Biases记录

# # 创建数据集实例
# dataset = ContrastiveLearningDataset(root_folder='/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise')

# # 获取训练集和测试集
# train_dataset = dataset.get_dataset('calandra_label_train', 2)
# test_dataset = dataset.get_dataset('calandra_label_test', 2)

# # 创建数据加载器
# train_loader = torch.utils.data.DataLoader(
#     train_dataset, 
#     batch_size=batch_size, 
#     shuffle=True,  # 训练时打乱数据
#     num_workers=num_workers, 
#     drop_last=False, 
#     pin_memory=True
# )

# test_loader = torch.utils.data.DataLoader(
#     test_dataset, 
#     batch_size=batch_size, 
#     shuffle=False,  # 测试时不打乱
#     num_workers=num_workers, 
#     drop_last=False, 
#     pin_memory=True
# )

# # ============================================================================
# # 优化器和损失函数
# # ============================================================================

# # Adam优化器
# optimizer = torch.optim.Adam(
#     linear_classifier.parameters(), 
#     lr=1e-3,  # 学习率
#     weight_decay=1e-6  # 权重衰减
# )

# # 学习率调度器（每10轮衰减0.9倍）
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

# # 交叉熵损失函数
# criterion = torch.nn.CrossEntropyLoss().to(device)

# # ============================================================================
# # Weights & Biases初始化
# # ============================================================================

# epochs = 60  # 训练轮数

# if use_wandb:
#     # 初始化wandb
#     wandb.init(project="calandra_object_wise_linear_classifier", name="resnet18_pretrained")
#     # 创建保存目录
#     if not os.path.exists(f"runs/{wandb.run.name}"):
#         os.makedirs(f"runs/{wandb.run.name}")
#     subfolder = wandb.run.name
# else:
#     subfolder = "test"

# # ============================================================================
# # 训练和评估循环
# # ============================================================================

# best_accuracy = 0  # 记录最佳测试准确率

# for epoch in range(epochs):
#     # ========== 训练阶段 ==========
#     top1_train_accuracy = 0  # 训练准确率累加器
#     epoch_loss = 0  # 损失累加器
    
#     # 设置模型为训练模式
#     linear_classifier.train()
    
#     # 创建训练进度条
#     pbar = tqdm(train_loader)
    
#     for counter, data in enumerate(pbar):
#         # 解包数据：RGB图像query、触觉图像query、标签
#         rgb_image_q, _, stacked_gelsight_images_q, _, label = data
        
#         # 将数据移动到设备
#         rgb_image_q = rgb_image_q.to(device)
#         stacked_gelsight_images_q = stacked_gelsight_images_q.to(device)
#         label = label.to(device)
        
#         # 前向传播
#         logits = linear_classifier(rgb_image_q, stacked_gelsight_images_q)
        
#         # 计算损失
#         loss = criterion(logits, label)
#         epoch_loss += loss.item()
        
#         # 计算Top-1准确率
#         top1 = accuracy(logits, label, topk=(1,))
#         top1_train_accuracy += top1[0]
        
#         # 反向传播和优化
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
        
#         # 更新进度条信息
#         pbar.set_description(
#             f"Epoch {epoch}: Loss: {epoch_loss / (counter + 1):.2f}\t"
#             f"Train Accuracy: {top1_train_accuracy.item() / (counter + 1):.2f}"
#         )
    
#     # 更新学习率
#     scheduler.step()
    
#     # 计算平均损失和准确率
#     epoch_loss /= len(train_loader)
#     top1_train_accuracy /= len(train_loader)
    
#     # ========== 测试阶段 ==========
#     top1_accuracy = 0  # Top-1准确率累加器
#     top5_accuracy = 0  # Top-5准确率累加器
    
#     # 设置模型为评估模式
#     linear_classifier.eval()
    
#     # 创建测试进度条
#     pbar = tqdm(test_loader)
    
#     with torch.no_grad():  # 测试时不计算梯度
#         for counter, data in enumerate(pbar):
#             # 解包数据
#             rgb_image_q, _, stacked_gelsight_images_q, _, label = data
            
#             # 将数据移动到设备
#             rgb_image_q = rgb_image_q.to(device)
#             stacked_gelsight_images_q = stacked_gelsight_images_q.to(device)
#             label = label.to(device)
            
#             # 前向传播
#             logits = linear_classifier(rgb_image_q, stacked_gelsight_images_q)
            
#             # 计算Top-1和Top-5准确率
#             top1, top5 = accuracy(logits, label, topk=(1, 5))
#             top1_accuracy += top1[0]
#             top5_accuracy += top5[0]
            
#             # 更新进度条信息
#             pbar.set_description(
#                 f"Epoch {epoch}:\tTrain Accuracy: {top1_train_accuracy.item():.2f}\t"
#                 f"Test Accuracy: {top1_accuracy.item() / (counter + 1):.2f}\t"
#                 f"Test Top-5 Accuracy: {top5_accuracy.item() / (counter + 1):.2f}"
#             )
    
#     # 计算平均准确率
#     top1_accuracy /= len(test_loader)
#     top5_accuracy /= len(test_loader)
    
#     # ========== 保存最佳模型 ==========
#     if top1_accuracy > best_accuracy:
#         torch.save(
#             linear_classifier.state_dict(), 
#             f"runs/{subfolder}/linear_classifier_{epoch}_best_object_wise.pth"
#         )
#         best_accuracy = top1_accuracy
    
#     # ========== 记录到Weights & Biases ==========
#     if use_wandb:
#         wandb.log({
#             "train_accuracy": top1_train_accuracy,
#             "test_accuracy": top1_accuracy,
#             "test_top5_accuracy": top5_accuracy,
#             "epoch_loss": epoch_loss
#         })
    
#     # 打印当前轮次的结果
#     print(
#         f"Epoch {epoch}:\tEpoch Loss: {epoch_loss:.2f}\t"
#         f"Train Accuracy: {top1_train_accuracy.item():.2f}\t"
#         f"Test Accuracy: {top1_accuracy.item():.2f}\t"
#         f"Test Top-5 Accuracy: {top5_accuracy.item():.2f}"
#     )

# print(f"\n训练完成！最佳测试准确率: {best_accuracy:.2f}%")


import torch
from torchvision import models
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from data_aug.contrastive_learning_dataset import ContrastiveLearningDataset
from tqdm import tqdm
import numpy as np
import os
import wandb

# ============================================================================
# 1. 专门用于提取特征的编码器类
# ============================================================================
class FeatureExtractor(nn.Module):
    def __init__(self, checkpoint_path, nn_model='resnet18'):
        super(FeatureExtractor, self).__init__()
        self.nn_model = nn_model
        
        # 创建编码器
        self.rgb_encoder = self._create_resnet(3)
        self.tactile_encoder = self._create_resnet(6)
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        def adapt_dict(d):
            return {'.'.join(k.split('.')[1:]): v for k, v in d.items()}
            
        self.rgb_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_vis']), strict=False)
        self.tactile_encoder.load_state_dict(adapt_dict(checkpoint['state_dict_tac']), strict=False)
        
        self.eval() # 提取特征时必须是 eval 模式

    def _create_resnet(self, n_channels):
        resnet = models.resnet18(pretrained=False) if self.nn_model == 'resnet18' else models.resnet50(pretrained=False)
        if n_channels != 3:
            resnet.conv1 = nn.Conv2d(n_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return nn.Sequential(*list(resnet.children())[:-2], nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())

    @torch.no_grad()
    def forward(self, rgb, tac):
        f_v = self.rgb_encoder(rgb)
        f_t = self.tactile_encoder(tac)
        return torch.cat((f_v, f_t), dim=1) # 拼接特征 [Batch, 1024]

# ============================================================================
# 2. 离线提取函数
# ============================================================================
def get_offline_features(model, loader, device):
    model.to(device)
    all_features = []
    all_labels = []
    
    print("正在提取离线特征...")
    for data in tqdm(loader):
        # 对应第二段代码的数据解包格式
        rgb_q, _, tac_q, _, label = data
        
        feat = model(rgb_q.to(device), tac_q.to(device))
        
        all_features.append(feat.cpu())
        all_labels.append(label.cpu())
        
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)

# ============================================================================
# 3. 超轻量线性分类器
# ============================================================================
class SimpleLinearHead(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
        
    def forward(self, x):
        return self.fc(x)

# ============================================================================
# 4. 主程序
# ============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = '/data1/czz/szh/mvitac_ckpt/2026-02-04_15-57-42/model_epoch_0230_loss_3.8339.pth'
    
    # --- 数据准备 ---
    dataset = ContrastiveLearningDataset(root_folder='/data1/czz/szh/Calandra_data/calandra_objects_split_object_wise')
    train_ds = dataset.get_dataset('calandra_label_train', 2)
    test_ds = dataset.get_dataset('calandra_label_test', 2)
    
    # 提取特征时 batch 可以开大点
    loader_args = {'batch_size': 256, 'num_workers': 16, 'pin_memory': True}
    train_loader = DataLoader(train_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)
    
    # --- 步骤 1: 提取特征 ---
    extractor = FeatureExtractor(checkpoint_path)
    train_X, train_Y = get_offline_features(extractor, train_loader, device)
    test_X, test_Y = get_offline_features(extractor, test_loader, device)
    
    # 清理内存释放显存
    del extractor
    torch.cuda.empty_cache()
    
    # --- 步骤 2: 线性训练 ---
    if True: # 使用 wandb
        wandb.init(project="calandra_offline_eval", name="resnet18_offline")
    
    classifier = SimpleLinearHead(in_dim=1024, num_classes=10).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=1e-6)
    criterion = nn.CrossEntropyLoss()
    
    # 使用 TensorDataset 加速特征读取
    offline_train_loader = DataLoader(TensorDataset(train_X, train_Y), batch_size=256, shuffle=True)
    
    epochs = 60
    best_acc = 0
    
    for epoch in range(epochs):
        classifier.train()
        total_loss = 0
        correct = 0
        
        for batch_x, batch_y in offline_train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            logits = classifier(batch_x)
            loss = criterion(logits, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            correct += (logits.argmax(1) == batch_y).sum().item()
            
        train_acc = correct / len(train_X)
        
        # --- 验证 ---
        classifier.eval()
        with torch.no_grad():
            test_logits = classifier(test_X.to(device))
            test_acc = (test_logits.argmax(1) == test_Y.to(device)).float().mean().item()
            
        if test_acc > best_acc:
            best_acc = test_acc
            
        print(f"Epoch {epoch}: Loss: {total_loss/len(offline_train_loader):.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
        wandb.log({"loss": total_loss, "train_acc": train_acc, "test_acc": test_acc})

    print(f"训练完成，最高准确率: {best_acc:.4f}")

if __name__ == "__main__":
    main()
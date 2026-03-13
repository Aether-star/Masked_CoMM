from torch import nn
import torch
from collections import OrderedDict
from typing import Dict, List
import torchmetrics
# Local imports
from pl_modules.base import BaseModel
from losses.comm_loss import CoMMLoss
from models.mmfusion import MMFusion

class CoMM(BaseModel):
    """ Contrastive MultiModal learning allowing the communication between modalities 
    in a single multimodal space [1].
    
    It encodes a pair of mulitmodal data and outputs a pair of representations through
    a single multimodal encoder.

    [1] What to align in multimodal contrastive learning, Dufumier & Castillo-Navarro et al., ICLR 2025
    """

    def __init__(self,
                 encoder: MMFusion,
                 projection: nn.Module,
                 optim_kwargs: Dict,
                 loss_kwargs: Dict):
        """
        Args:
            encoder: Multi-modal fusion encoder
            projection: MLP projector to the latent space
            optim_kwargs: Optimization hyper-parameters
            loss_kwargs: Hyper-parameters for the CoMM loss.
        """
        super(CoMM, self).__init__(optim_kwargs)

        # create the encoder
        self.encoder = encoder

        # build a 3-layers projector
        self.head = projection

        # Build the loss
        self.loss = CoMMLoss(**loss_kwargs)
        
        # Metrics for validation
        self.val_loss = torchmetrics.MeanMetric()
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=40)  # Calandra数据集有40个类别
        
        # Best metrics tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
        # 定义数据增强变换
        from torchvision.transforms import Compose, Resize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ToTensor, Normalize
        self.transform = Compose([
            Resize((224, 224)),
            RandomHorizontalFlip(),
            RandomVerticalFlip(),
            RandomRotation(10),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


class Masked_CoMM(CoMM):
    """ Masked Contrastive MultiModal learning with dynamic feature masking.
    
    It extends CoMM by adding random feature masking after the encoder,
    with a dynamic mask rate that adjusts during training according to a schedule.
    """

    def __init__(self,
                 encoder: MMFusion,
                 projection: nn.Module,
                 optim_kwargs: Dict,
                 loss_kwargs: Dict,
                 mask_prob: float = 0.5,
                 mask_prob_end: float = 0.8,
                 mask_schedule: str = "linear"):
        """
        Args:
            encoder: Multi-modal fusion encoder
            projection: MLP projector to the latent space
            optim_kwargs: Optimization hyper-parameters
            loss_kwargs: Hyper-parameters for the CoMM loss.
            mask_prob: Initial probability of masking a feature during training.
            mask_prob_end: Final probability of masking a feature during training.
            mask_schedule: Schedule for mask probability adjustment (linear or cosine).
        """
        super(Masked_CoMM, self).__init__(encoder, projection, optim_kwargs, loss_kwargs)
        
        # Masking parameters
        self.mask_prob = mask_prob
        self.mask_prob_end = mask_prob_end
        self.mask_schedule = mask_schedule
        
        # Log the masking parameters
        self.save_hyperparameters({
            'mask_prob': mask_prob,
            'mask_prob_end': mask_prob_end,
            'mask_schedule': mask_schedule
        })


    @staticmethod
    def _build_mlp(in_dim, mlp_dim, out_dim):
        return nn.Sequential(OrderedDict([
            ("layer1", nn.Linear(in_dim, mlp_dim)),
            ("bn1", nn.SyncBatchNorm(mlp_dim)),
            ("relu1", nn.ReLU(inplace=True)),
            ("layer2", nn.Linear(mlp_dim, mlp_dim)),
            ("bn2", nn.SyncBatchNorm(mlp_dim)),
            ("relu2", nn.ReLU(inplace=True)),
            ("layer3", nn.Linear(mlp_dim, out_dim)),
        ]))


    def forward(self, x1: List[torch.Tensor], x2: List[torch.Tensor]):
        # compute features for all modalities
        all_masks = self.gen_all_possible_masks(len(x1))
        z1 = self.encoder(x1, mask_modalities=all_masks)
        z2 = self.encoder(x2, mask_modalities=all_masks)
        z1 = [self.head(z) for z in z1]
        z2 = [self.head(z) for z in z2]
        return {'aug1_embed': z1,
                'aug2_embed': z2,
                "prototype": -1}
    

    def gen_all_possible_masks(self, n_mod: int):
        """
        :param n_mod: int
        :return: a list of `n_mod` + 1 boolean masks [Mi] such that all but one bool are False.
            A last bool mask is added where all bool are True
        Examples:
        *   For n_mod==2:
            masks == [[True, False], [False, True], [True, True]]
        *   For n_mod == 3:
            masks == [[True, False, False], [False, True, False], [False, False, True], [True, True, True]]
        """
        masks = []
        for L in range(n_mod):
            mask = [s == L for s in range(n_mod)]
            masks.append(mask)
        masks.append([True for _ in range(n_mod)])
        return masks
    
    
    def _apply_transforms(self, batch_dict, seed):
        """
        对一批样本应用变换，使用指定的随机种子
        
        Args:
            batch_dict: 包含图像路径的字典，每个键对应一个样本列表
            seed: 随机种子
        
        Returns:
            应用变换后的模态列表
        """
        # 获取batch大小
        batch_size = len(batch_dict['kinect_path'])
        
        # 分别存储视觉和触觉模态
        visual_modalities = []
        tactile_modalities = []
        
        for i in range(batch_size):
            # 保存当前随机状态
            original_rng_state = torch.random.get_rng_state()
            
            # 设置随机种子
            torch.manual_seed(seed + i)  # 为每个样本使用不同的种子，确保多样性
            
            # 加载并变换kinectA_rgb图像（3通道视觉输入）
            kinect_path = batch_dict['kinect_path'][i]
            from PIL import Image
            kinect_image = Image.open(kinect_path).convert('RGB')
            kinect_transformed = self.transform(kinect_image)
            
            # 设置相同的随机种子，确保两个触觉传感器图像应用相同的变换
            torch.manual_seed(seed + i + 1)
            
            # 加载并变换gelsightA和gelsightB图像
            gelsightA_path = batch_dict['gelsightA_path'][i]
            gelsightA_image = Image.open(gelsightA_path).convert('RGB')
            gelsightA_transformed = self.transform(gelsightA_image)
            
            gelsightB_path = batch_dict['gelsightB_path'][i]
            gelsightB_image = Image.open(gelsightB_path).convert('RGB')
            gelsightB_transformed = self.transform(gelsightB_image)
            
            # 在通道维度堆叠gelsightA和gelsightB，形成6通道触觉输入
            tactile_transformed = torch.cat([gelsightA_transformed, gelsightB_transformed], dim=0)
            
            # 恢复原始随机状态
            torch.random.set_rng_state(original_rng_state)
            
            # 将变换后的模态添加到列表
            visual_modalities.append(kinect_transformed)
            tactile_modalities.append(tactile_transformed)
        
        # 转换为模型期望的格式：[ [vis1, vis2, ...], [tac1, tac2, ...] ]
        modalities = [
            torch.stack(visual_modalities, dim=0),
            torch.stack(tactile_modalities, dim=0)
        ]
        
        return modalities
    
    def training_step(self, batch, batch_idx):
        # CoMM模型的训练步骤
        (aug1, aug2), y = batch  # batch包含两个增强视图和标签
        
        # 将标签移到GPU上
        y = y.to(self.device)
        
        # 使用两个不同的增强视图进行对比学习
        x1 = aug1
        x2 = aug2
        
        # 添加额外的随机增强（例如，调整亮度、对比度等）
        # 这里我们使用简单的复制，因为主要的增强已经在数据集类中完成
        
        output = self(x1, x2)
        loss_dict = self.loss(output)  # 将output作为一个字典传递给loss函数
        loss = loss_dict['loss']
        # 分别记录step和epoch指标，使用不同的名称，以便在进度条上清晰显示
        self.log('train_loss_step', loss, on_step=True, prog_bar=True, on_epoch=False)
        self.log('train_loss_epoch', loss, on_step=False, prog_bar=True, on_epoch=True)
        self.log('ssl_acc_step', loss_dict['ssl_acc'], on_step=True, prog_bar=True, on_epoch=False)
        self.log('ssl_acc_epoch', loss_dict['ssl_acc'], on_step=False, prog_bar=True, on_epoch=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        # CoMM模型的验证步骤
        # 简化处理：直接检查batch[0]的类型
        # batch格式：(modalities, labels)
        modalities, y = batch
        
        # 直接使用模态数据，不进行任何随机增强
        # 生成两个视图，但不使用数据增强（直接复制）
        x1 = modalities
        x2 = modalities
        
        output = self(x1, x2)
        loss_dict = self.loss(output)  # 将output作为一个字典传递给loss函数
        loss = loss_dict['loss']
        
        # 使用融合后的特征进行分类
        all_masks = self.gen_all_possible_masks(len(x1))
        z = self.encoder(x1, mask_modalities=all_masks[-1:])  # 仅使用完整模态掩码
        z = self.head(z[0])
        
        # 简单的线性分类头（用于验证，不参与训练）
        classifier = nn.Linear(z.shape[-1], 40).to(self.device)  # 注意：类别数应该是40，不是32
        logits = classifier(z)
        
        # 先更新指标
        self.val_loss(loss)
        self.val_acc(logits, y)
        
        # 记录日志 - 先记录step级别的损失，再记录epoch级别的指标
        self.log('val_loss_step', loss, on_step=True, on_epoch=False, prog_bar=True)
        self.log('val_loss', self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log('ssl_acc', loss_dict['ssl_acc'], on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
    
    def on_validation_epoch_end(self):
        # 在验证 epoch 结束时更新最佳指标
        current_val_loss = self.val_loss.compute()
        current_val_acc = self.val_acc.compute()
        
        if current_val_loss < self.best_val_loss:
            self.best_val_loss = current_val_loss
            self.log('best_val_loss', self.best_val_loss, prog_bar=True)
        
        if current_val_acc > self.best_val_acc:
            self.best_val_acc = current_val_acc
            self.log('best_val_acc', self.best_val_acc, prog_bar=True)
        
        # 重置指标
        self.val_loss.reset()
        self.val_acc.reset()
    
    def extract_features(self, loader: torch.utils.data.DataLoader, **kwargs):
        """
           Extract multimodal features from the encoder.
           Args:
                loader: Dataset loader to serve `(X, y)` tuples.
                kwargs: given to `encoder.forward()`
           Returns: 
                Pair (Z,y) corresponding to extracted features and corresponding labels
        """
        X, y = [], []
        for X_, y_ in loader:
            if isinstance(X_, torch.Tensor): # needs to cast it as list of one modality
                X_ = [X_]
            X_ = [x.to(self.device) if isinstance(x, torch.Tensor) else x for x in X_]
            y_ = y_.to(self.device)
            with torch.inference_mode():
                # compute output
                output = self.encoder(X_, **kwargs)
                X.extend(output.view(len(output), -1).detach().cpu())
                y.extend(y_.detach().cpu())
        torch.cuda.empty_cache()
        return torch.stack(X, dim=0).to(self.device), torch.stack(y, dim=0).to(self.device)
    
    def on_train_epoch_start(self):
        """
        Hook function called at the start of each training epoch.
        Update the encoder's epoch information for dynamic mask rate adjustment.
        """
        super().on_train_epoch_start()
        
        # Update the encoder with the current epoch and total epochs
        current_epoch = self.trainer.current_epoch
        total_epochs = self.trainer.max_epochs
        self.encoder.update_epoch(current_epoch, total_epochs)

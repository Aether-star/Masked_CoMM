from omegaconf import DictConfig
import hydra
from hydra.utils import instantiate
import numpy as np
import os
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from datetime import datetime


@hydra.main(version_base=None, config_name="train_calandra", config_path="./configs")
def main(cfg: DictConfig):
    """Training/test of Multi-Modal models on Calandra dataset with
    visual (kinectA_rgb) and tactile (gelsightA+B) modalities.
    """

    # fix the seed for repro
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # create model + save hyper-parameters
    kwargs = dict()

    # 实例化MMFusion模型 (使用配置文件参数，与 Masked_CoMM 保持一致)
    encoder = instantiate(
        {"_target_": "models.mmfusion.MMFusion"},
        encoders=instantiate(cfg.model.encoders),
        input_adapters=instantiate(cfg.model.adapters),
        embed_dim=cfg.model.fusion_config.embed_dim,
        fusion=cfg.model.fusion_config.fusion,
        pool=cfg.model.fusion_config.pool,
        n_heads=cfg.model.fusion_config.n_heads,
        n_layers=cfg.model.fusion_config.n_layers,
        add_bias_kv=cfg.model.fusion_config.add_bias_kv,
        dropout=cfg.model.fusion_config.dropout
    )

    # 实例化CoMM模型
    model = instantiate(
        {"_target_": "pl_modules.comm.CoMM"},
        optim_kwargs=cfg.optim,
        encoder=encoder,
        projection=instantiate(cfg.model.projection),
        loss_kwargs=cfg.model.loss_kwargs
    )

    model.save_hyperparameters(cfg)

    # Data loading code
    data_module = instantiate(cfg.data.data_module)

    # Create checkpoint callbacks - 保存5个最佳checkpoint
    checkpoint_callback_loss = ModelCheckpoint(
        monitor='val_loss',
        dirpath=build_root_dir(cfg),
        filename='checkpoint-loss-{epoch:02d}-{val_loss:.2f}',
        save_top_k=5,  # 修改: 1 → 5，保存5个最佳checkpoint
        mode='min',
        save_last=True  # 同时保存最后一个epoch的ckpt
    )
    
    # Trainer + fit
    trainer = instantiate(
        cfg.trainer,
        default_root_dir=build_root_dir(cfg),
        logger=[TensorBoardLogger(build_root_dir(cfg), name="logs")],
        callbacks=[checkpoint_callback_loss],
        log_every_n_steps=5,  # 每5个step记录一次日志，确保进度条更新
        enable_progress_bar=True  # 确保启用进度条
    )

    if cfg.mode == "train":
        trainer.fit(model, datamodule=data_module)
    else:
        trainer.test(model, datamodule=data_module, ckpt_path=getattr(cfg, "ckpt_path", None))


def build_root_dir(cfg: DictConfig):
    # 添加时间戳目录
    timestamp = datetime.now().strftime("%Y-%m-%d-%H:%M")
    root_dir = os.path.join("/data1", "czz", "szh", "CoMM_ckpt", timestamp)

    # modify `root_dir` if in test mode to match pre-trained model's path
    if cfg.mode == "test":
        if cfg.ckpt_path is None:
            print(UserWarning("`ckpt_path` is not set during testing."))
        else:
            # 确保测试目录也是绝对路径
            test_dir = os.path.join(os.path.dirname(cfg.ckpt_path), "test")
            root_dir = os.path.abspath(test_dir)  # 转换为绝对路径

    if getattr(cfg, "exp_name", None) is not None:
        root_dir = os.path.join(root_dir, cfg.exp_name)

    # 创建目录（如果不存在）
    os.makedirs(root_dir, exist_ok=True)
    
    print(f"Checkpoints will be saved to: {root_dir}")  # 添加日志确认路径
    return root_dir


if __name__ == '__main__':
    main()

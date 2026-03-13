from torchvision.models import AlexNet
import torch.nn as nn
import torch

class AlexNetEncoder(AlexNet):
    """AlexNet backbone for features representation learning."""
    def __init__(self, latent_dim: int = 512, dropout: float = 0.5, global_pool: str = "avg", input_channels: int = 3):
        assert global_pool in {"avg", ""}
        super().__init__(dropout=dropout)
        # 修改第一层卷积层以支持自定义输入通道数
        if input_channels != 3:
            self.features[0] = nn.Conv2d(input_channels, 64, kernel_size=11, stride=4, padding=2)
        self.classifier = nn.Linear(256 * 6 * 6, latent_dim)
        self.global_pool = global_pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.global_pool == "avg":
            return super().forward(x)
        return self.features(x)
from torchvision.models import AlexNet
import torch.nn as nn
import torch

class AlexNetEncoder(AlexNet):
    """AlexNet backbone for features representation learning."""
    def __init__(self, latent_dim: int = 512, dropout: float = 0.5, global_pool: str = "avg", input_channels: int = 3):
        assert global_pool in {"avg", ""}
        super().__init__(dropout=dropout)
        self.classifier = nn.Linear(256 * 6 * 6, latent_dim)
        self.global_pool = global_pool
        
        # Modify the first convolutional layer to accept different input channels
        if input_channels != 3:
            original_conv = self.features[0]
            self.features[0] = nn.Conv2d(
                input_channels, original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.global_pool == "avg":
            return super().forward(x)
        return self.features(x)
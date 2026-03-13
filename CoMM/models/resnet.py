from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
import torch

class ResNet18Encoder(nn.Module):
    """ResNet18 backbone for features representation learning.
    Supports custom input channels and returns feature maps.
    """
    def __init__(self, latent_dim: int = 512, dropout: float = 0.5, global_pool: str = "", input_channels: int = 3):
        """
        Args:
            latent_dim: Output dimension of the classifier
            dropout: Dropout probability (not used in this implementation)
            global_pool: Global pooling strategy ("avg" or "")
            input_channels: Number of input channels
        """
        super().__init__()
        # Load pretrained ResNet18
        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        
        # Modify the first convolutional layer to support custom input channels
        if input_channels != 3:
            # Get the original first conv layer parameters
            original_conv = self.resnet.conv1
            # Create a new conv layer with the desired input channels
            self.resnet.conv1 = nn.Conv2d(
                input_channels, 
                original_conv.out_channels, 
                kernel_size=original_conv.kernel_size, 
                stride=original_conv.stride, 
                padding=original_conv.padding, 
                bias=original_conv.bias
            )
            # Initialize the new conv layer weights
            if input_channels > 3:
                # Copy weights for the first 3 channels
                self.resnet.conv1.weight.data[:, :3, :, :] = original_conv.weight.data
                # Initialize remaining channels with Xavier uniform
                nn.init.xavier_uniform_(self.resnet.conv1.weight.data[:, 3:, :, :])
            else:
                # For less than 3 channels, use only the first N channels of the pretrained weights
                self.resnet.conv1.weight.data = original_conv.weight.data[:, :input_channels, :, :]
        
        # Replace the classifier with a linear layer
        self.classifier = nn.Linear(self.resnet.fc.in_features, latent_dim)
        # Remove the original fully connected layer
        self.resnet.fc = nn.Identity()
        
        self.global_pool = global_pool
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder
        
        Args:
            x: Input tensor of shape (batch_size, input_channels, height, width)
            
        Returns:
            If global_pool == "avg": Tensor of shape (batch_size, latent_dim)
            Else: Tensor of shape (batch_size, 512, height/32, width/32)
        """
        if self.global_pool == "avg":
            # Get features from ResNet backbone
            features = self.resnet(x)
            # Apply classifier
            return self.classifier(features)
        else:
            # Return feature maps before global pooling
            x = self.resnet.conv1(x)
            x = self.resnet.bn1(x)
            x = self.resnet.relu(x)
            x = self.resnet.maxpool(x)

            x = self.resnet.layer1(x)
            x = self.resnet.layer2(x)
            x = self.resnet.layer3(x)
            x = self.resnet.layer4(x)

            return x

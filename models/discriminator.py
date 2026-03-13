"""
Discriminator Network for DCGAN
Classifies images as real or fake
"""

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """
    DCGAN Discriminator Network
    
    Architecture:
    - Input: Image (3 x 64 x 64)
    - Output: Probability of being real (single value)
    - Uses convolutional layers for downsampling
    - LeakyReLU activation
    - Dropout for regularization
    - Sigmoid output for binary classification
    """
    
    def __init__(self, image_channels=3, feature_map_size=64, dropout_rate=0.3):
        """
        Initialize Discriminator
        
        Args:
            image_channels (int): Number of input image channels (3 for RGB)
            feature_map_size (int): Size of feature maps (controls network capacity)
            dropout_rate (float): Dropout probability for regularization
        """
        super(Discriminator, self).__init__()
        
        self.image_channels = image_channels
        self.feature_map_size = feature_map_size
        self.dropout_rate = dropout_rate
        
        # Discriminator architecture
        # Input: 3 x 64 x 64
        # Output: 1 (probability)
        
        self.model = nn.Sequential(
            # Layer 1: 3 x 64 x 64 -> feature_map_size x 32 x 32
            nn.Conv2d(
                in_channels=image_channels,
                out_channels=feature_map_size,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),
            
            # Layer 2: feature_map_size x 32 x 32 -> feature_map_size*2 x 16 x 16
            nn.Conv2d(
                in_channels=feature_map_size,
                out_channels=feature_map_size * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),
            
            # Layer 3: feature_map_size*2 x 16 x 16 -> feature_map_size*4 x 8 x 8
            nn.Conv2d(
                in_channels=feature_map_size * 2,
                out_channels=feature_map_size * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),
            
            # Layer 4: feature_map_size*4 x 8 x 8 -> feature_map_size*8 x 4 x 4
            nn.Conv2d(
                in_channels=feature_map_size * 4,
                out_channels=feature_map_size * 8,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),
            
            # Layer 5: feature_map_size*8 x 4 x 4 -> 1 x 1 x 1
            nn.Conv2d(
                in_channels=feature_map_size * 8,
                out_channels=1,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.Sigmoid()  # Output probability in range [0, 1]
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        """
        Initialize network weights
        Uses normal distribution with mean=0, std=0.02 for conv layers
        """
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input images (batch_size, image_channels, 64, 64)
            
        Returns:
            torch.Tensor: Probability of being real (batch_size, 1, 1, 1)
        """
        output = self.model(x)
        return output.view(-1, 1).squeeze(1)  # Flatten to (batch_size,)


def test_discriminator():
    """Test Discriminator network"""
    print("Testing Discriminator Network")
    print("-" * 50)
    
    # Create discriminator
    batch_size = 4
    discriminator = Discriminator(
        image_channels=3,
        feature_map_size=64,
        dropout_rate=0.3
    )
    
    # Create random input (fake images)
    images = torch.randn(batch_size, 3, 64, 64)
    
    # Forward pass
    output = discriminator(images)
    
    print(f"Input shape: {images.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"Sample outputs: {output.detach().numpy()}")
    
    # Count parameters
    num_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")
    
    print("-" * 50)
    print("Discriminator test passed!")


if __name__ == "__main__":
    test_discriminator()

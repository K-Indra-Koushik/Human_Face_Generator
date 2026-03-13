"""
Generator Network for DCGAN
Generates synthetic face images from random noise
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    DCGAN Generator Network
    
    Architecture:
    - Input: Random noise vector (latent_dim)
    - Output: Generated image (3 x 64 x 64)
    - Uses transposed convolutions for upsampling
    - Batch normalization for stable training
    - ReLU activation (Tanh for output)
    """
    
    def __init__(self, latent_dim=100, feature_map_size=64, image_channels=3):
        """
        Initialize Generator
        
        Args:
            latent_dim (int): Dimension of latent noise vector
            feature_map_size (int): Size of feature maps (controls network capacity)
            image_channels (int): Number of output image channels (3 for RGB)
        """
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim
        self.feature_map_size = feature_map_size
        self.image_channels = image_channels
        
        # Generator architecture
        # Input: latent_dim x 1 x 1
        # Output: 3 x 64 x 64
        
        self.model = nn.Sequential(
            # Layer 1: latent_dim x 1 x 1 -> feature_map_size*8 x 4 x 4
            nn.ConvTranspose2d(
                in_channels=latent_dim,
                out_channels=feature_map_size * 8,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.ReLU(True),
            
            # Layer 2: feature_map_size*8 x 4 x 4 -> feature_map_size*4 x 8 x 8
            nn.ConvTranspose2d(
                in_channels=feature_map_size * 8,
                out_channels=feature_map_size * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.ReLU(True),
            
            # Layer 3: feature_map_size*4 x 8 x 8 -> feature_map_size*2 x 16 x 16
            nn.ConvTranspose2d(
                in_channels=feature_map_size * 4,
                out_channels=feature_map_size * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.ReLU(True),
            
            # Layer 4: feature_map_size*2 x 16 x 16 -> feature_map_size x 32 x 32
            nn.ConvTranspose2d(
                in_channels=feature_map_size * 2,
                out_channels=feature_map_size,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(feature_map_size),
            nn.ReLU(True),
            
            # Layer 5: feature_map_size x 32 x 32 -> image_channels x 64 x 64
            nn.ConvTranspose2d(
                in_channels=feature_map_size,
                out_channels=image_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.Tanh()  # Output in range [-1, 1]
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
    
    def forward(self, z):
        """
        Forward pass
        
        Args:
            z (torch.Tensor): Random noise vector (batch_size, latent_dim, 1, 1)
            
        Returns:
            torch.Tensor: Generated images (batch_size, image_channels, 64, 64)
        """
        return self.model(z)
    
    def generate_samples(self, num_samples, device='cpu'):
        """
        Generate sample images
        
        Args:
            num_samples (int): Number of images to generate
            device (str or torch.device): Device to generate on
            
        Returns:
            torch.Tensor: Generated images
        """
        # Generate random noise
        z = torch.randn(num_samples, self.latent_dim, 1, 1, device=device)
        
        # Generate images
        with torch.no_grad():
            fake_images = self.forward(z)
        
        return fake_images


def test_generator():
    """Test Generator network"""
    print("Testing Generator Network")
    print("-" * 50)
    
    # Create generator
    latent_dim = 100
    batch_size = 4
    generator = Generator(latent_dim=latent_dim, feature_map_size=64, image_channels=3)
    
    # Create random input
    z = torch.randn(batch_size, latent_dim, 1, 1)
    
    # Forward pass
    output = generator(z)
    
    print(f"Input shape: {z.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Count parameters
    num_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")
    
    print("-" * 50)
    print("Generator test passed!")


if __name__ == "__main__":
    test_generator()

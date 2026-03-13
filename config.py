"""
Configuration file for DCGAN training
Contains all hyperparameters and settings
"""

import torch

class Config:
    """Configuration class for DCGAN model and training"""
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data parameters
    image_size = 64  # Size of generated images (64x64)
    image_channels = 3  # RGB images
    dataset_path = r'c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\img_align_celeba'  # Path to CelebA dataset
    num_workers = 4  # Number of workers for data loading
    
    # Model architecture parameters
    latent_dim = 100  # Size of latent noise vector (z)
    feature_map_size_g = 64  # Size of feature maps in generator
    feature_map_size_d = 64  # Size of feature maps in discriminator
    
    # Training hyperparameters
    batch_size = 128
    num_epochs = 50
    learning_rate = 0.0002
    beta1 = 0.5  # Beta1 parameter for Adam optimizer
    beta2 = 0.999  # Beta2 parameter for Adam optimizer
    
    # Regularization
    dropout_rate = 0.3
    
    # Training settings
    real_label = 1.0
    fake_label = 0.0
    
    # Checkpoint and output settings
    checkpoint_dir = './checkpoints'
    output_dir = './outputs'
    log_dir = './logs'
    save_interval = 1  # Save checkpoint every N epochs
    sample_interval = 1  # Generate sample images every N epochs
    num_samples = 64  # Number of sample images to generate
    
    # Evaluation
    fid_batch_size = 50
    inception_batch_size = 32
    
    @classmethod
    def get_config_dict(cls):
        """Return configuration as dictionary"""
        return {
            'device': str(cls.device),
            'image_size': cls.image_size,
            'image_channels': cls.image_channels,
            'latent_dim': cls.latent_dim,
            'feature_map_g': cls.feature_map_size_g,
            'feature_map_d': cls.feature_map_size_d,
            'batch_size': cls.batch_size,
            'num_epochs': cls.num_epochs,
            'learning_rate': cls.learning_rate,
            'beta1': cls.beta1,
            'beta2': cls.beta2,
        }
    
    @classmethod
    def print_config(cls):
        """Print configuration settings"""
        print("=" * 50)
        print("DCGAN Configuration")
        print("=" * 50)
        for key, value in cls.get_config_dict().items():
            print(f"{key:20s}: {value}")
        print("=" * 50)

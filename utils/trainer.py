"""
Training utilities for DCGAN
Contains training loop and helper functions
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class DCGANTrainer:
    """
    DCGAN Trainer class
    Handles the adversarial training process
    """
    
    def __init__(self, generator, discriminator, config, dataloader):
        """
        Initialize trainer
        
        Args:
            generator (nn.Module): Generator network
            discriminator (nn.Module): Discriminator network
            config: Configuration object
            dataloader: DataLoader for training data
        """
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.dataloader = dataloader
        self.device = config.device
        
        # Move models to device
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            self.generator.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2)
        )
        
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2)
        )
        
        # Training history
        self.history = {
            'g_losses': [],
            'd_losses': [],
            'epochs': []
        }
        
        # Fixed noise for visualization
        self.fixed_noise = torch.randn(
            config.num_samples,
            config.latent_dim,
            1, 1,
            device=self.device
        )
        
        # Start epoch
        self.start_epoch = 0
    
    def train_epoch(self, epoch):
        """
        Train for one epoch
        
        Args:
            epoch (int): Current epoch number
            
        Returns:
            tuple: Average generator loss, average discriminator loss
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        num_batches = 0
        
        # Progress bar
        pbar = tqdm(self.dataloader, desc=f"Epoch {epoch}/{self.config.num_epochs}")
        
        for batch_idx, (real_images, _) in enumerate(pbar):
            batch_size = real_images.size(0)
            real_images = real_images.to(self.device)
            
            # Create labels
            real_labels = torch.full((batch_size,), self.config.real_label, 
                                    device=self.device, dtype=torch.float)
            fake_labels = torch.full((batch_size,), self.config.fake_label,
                                    device=self.device, dtype=torch.float)
            
            ###########################
            # (1) Update Discriminator
            ###########################
            self.discriminator.zero_grad()
            
            # Train with real images
            output_real = self.discriminator(real_images)
            loss_d_real = self.criterion(output_real, real_labels)
            loss_d_real.backward()
            d_x = output_real.mean().item()
            
            # Train with fake images
            noise = torch.randn(batch_size, self.config.latent_dim, 1, 1,
                              device=self.device)
            fake_images = self.generator(noise)
            output_fake = self.discriminator(fake_images.detach())
            loss_d_fake = self.criterion(output_fake, fake_labels)
            loss_d_fake.backward()
            d_g_z1 = output_fake.mean().item()
            
            # Total discriminator loss
            loss_d = loss_d_real + loss_d_fake
            self.optimizer_D.step()
            
            ###########################
            # (2) Update Generator
            ###########################
            self.generator.zero_grad()
            
            # Generator tries to fool discriminator
            output_fake = self.discriminator(fake_images)
            loss_g = self.criterion(output_fake, real_labels)
            loss_g.backward()
            d_g_z2 = output_fake.mean().item()
            
            self.optimizer_G.step()
            
            # Track losses
            epoch_g_loss += loss_g.item()
            epoch_d_loss += loss_d.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'D_loss': f'{loss_d.item():.4f}',
                'G_loss': f'{loss_g.item():.4f}',
                'D(x)': f'{d_x:.4f}',
                'D(G(z))': f'{d_g_z2:.4f}'
            })
        
        # Calculate average losses
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_loss = epoch_d_loss / num_batches
        
        return avg_g_loss, avg_d_loss
    
    def train(self):
        """
        Main training loop
        """
        print("Starting training...")
        print(f"Device: {self.device}")
        print(f"Number of epochs: {self.config.num_epochs}")
        print(f"Batch size: {self.config.batch_size}")
        print("-" * 70)
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch + 1, self.config.num_epochs + 1):
            # Train for one epoch
            avg_g_loss, avg_d_loss = self.train_epoch(epoch)
            
            # Save history
            self.history['epochs'].append(epoch)
            self.history['g_losses'].append(avg_g_loss)
            self.history['d_losses'].append(avg_d_loss)
            
            # Print epoch summary
            print(f"\nEpoch [{epoch}/{self.config.num_epochs}] "
                  f"G_loss: {avg_g_loss:.4f}, D_loss: {avg_d_loss:.4f}")
            
            # Generate and save sample images
            if epoch % self.config.sample_interval == 0:
                self.generate_samples(epoch)
            
            # Save checkpoint
            if epoch % self.config.save_interval == 0:
                self.save_checkpoint(epoch)
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("Training complete!")
        print(f"Total training time: {total_time/3600:.2f} hours")
        print("=" * 70)
        
        # Save final model
        self.save_checkpoint('final')
    
    def generate_samples(self, epoch):
        """
        Generate and save sample images
        
        Args:
            epoch (int or str): Current epoch number or 'final'
        """
        from utils.visualization import save_generated_images
        
        self.generator.eval()
        with torch.no_grad():
            fake_images = self.generator(self.fixed_noise)
        
        # Save images
        save_path = os.path.join(self.config.output_dir, f'epoch_{epoch}.png')
        save_generated_images(fake_images, save_path, nrow=8)
        
        self.generator.train()
    
    def save_checkpoint(self, epoch):
        """
        Save model checkpoint
        
        Args:
            epoch (int or str): Current epoch number or identifier
        """
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'history': self.history
        }
        
        checkpoint_path = os.path.join(
            self.config.checkpoint_dir,
            f'checkpoint_epoch_{epoch}.pth'
        )
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path (str): Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.history = checkpoint['history']
        self.start_epoch = checkpoint['epoch']
        
        print(f"Checkpoint loaded: {checkpoint_path}")
        print(f"Resuming from epoch: {self.start_epoch}")


def initialize_models(config):
    """
    Initialize Generator and Discriminator models
    
    Args:
        config: Configuration object
        
    Returns:
        tuple: Generator and Discriminator models
    """
    from models import Generator, Discriminator
    
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    discriminator = Discriminator(
        image_channels=config.image_channels,
        feature_map_size=config.feature_map_size_d,
        dropout_rate=config.dropout_rate
    )
    
    return generator, discriminator

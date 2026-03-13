"""
Visualization utilities for DCGAN
Functions for saving and displaying generated images and training metrics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import torch


def denormalize(tensor):
    """
    Denormalize tensor from [-1, 1] to [0, 1]
    
    Args:
        tensor (torch.Tensor): Normalized tensor
        
    Returns:
        torch.Tensor: Denormalized tensor
    """
    return (tensor + 1) / 2


def save_generated_images(images, save_path, nrow=8, normalize=True):
    """
    Save a grid of generated images
    
    Args:
        images (torch.Tensor): Generated images tensor (N, C, H, W)
        save_path (str): Path to save the image
        nrow (int): Number of images per row in the grid
        normalize (bool): Whether to normalize images
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Denormalize if needed
    if normalize:
        images = denormalize(images)
    
    # Create grid
    grid = vutils.make_grid(images, nrow=nrow, padding=2, normalize=False)
    
    # Convert to numpy and transpose for matplotlib
    grid_np = grid.cpu().numpy().transpose((1, 2, 0))
    grid_np = np.clip(grid_np, 0, 1)
    
    # Plot and save
    plt.figure(figsize=(15, 15))
    plt.imshow(grid_np)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Images saved to: {save_path}")


def plot_losses(history, save_path='./outputs/training_losses.png'):
    """
    Plot training losses for Generator and Discriminator
    
    Args:
        history (dict): Dictionary containing training history
        save_path (str): Path to save the plot
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    epochs = history['epochs']
    g_losses = history['g_losses']
    d_losses = history['d_losses']
    
    plt.figure(figsize=(12, 6))
    
    # Plot losses
    plt.plot(epochs, g_losses, label='Generator Loss', linewidth=2, color='blue')
    plt.plot(epochs, d_losses, label='Discriminator Loss', linewidth=2, color='red')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('DCGAN Training Losses', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Loss plot saved to: {save_path}")


def plot_loss_comparison(history, save_path='./outputs/loss_comparison.png'):
    """
    Create comprehensive loss comparison plots
    
    Args:
        history (dict): Dictionary containing training history
        save_path (str): Path to save the plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    epochs = history['epochs']
    g_losses = history['g_losses']
    d_losses = history['d_losses']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Plot 1: Both losses on same plot
    axes[0].plot(epochs, g_losses, label='Generator', linewidth=2, color='blue')
    axes[0].plot(epochs, d_losses, label='Discriminator', linewidth=2, color='red')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Losses', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Moving average
    window = min(5, len(epochs) // 10) if len(epochs) > 10 else 1
    if window > 1:
        g_losses_smooth = np.convolve(g_losses, np.ones(window)/window, mode='valid')
        d_losses_smooth = np.convolve(d_losses, np.ones(window)/window, mode='valid')
        epochs_smooth = epochs[window-1:]
        
        axes[1].plot(epochs_smooth, g_losses_smooth, label='Generator (smoothed)',
                    linewidth=2, color='blue')
        axes[1].plot(epochs_smooth, d_losses_smooth, label='Discriminator (smoothed)',
                    linewidth=2, color='red')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].set_title(f'Smoothed Losses (window={window})', 
                         fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'Not enough epochs for smoothing',
                    ha='center', va='center', fontsize=12)
        axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Comparison plot saved to: {save_path}")


def create_comparison_grid(real_images, fake_images, save_path, num_images=8):
    """
    Create a comparison grid of real vs generated images
    
    Args:
        real_images (torch.Tensor): Real images
        fake_images (torch.Tensor): Generated images
        save_path (str): Path to save the comparison
        num_images (int): Number of images to compare
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Select subset
    real_images = real_images[:num_images]
    fake_images = fake_images[:num_images]
    
    # Denormalize
    real_images = denormalize(real_images)
    fake_images = denormalize(fake_images)
    
    # Create figure
    fig, axes = plt.subplots(2, num_images, figsize=(num_images * 2, 4))
    
    for i in range(num_images):
        # Real images
        real_img = real_images[i].cpu().numpy().transpose((1, 2, 0))
        real_img = np.clip(real_img, 0, 1)
        axes[0, i].imshow(real_img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Real', fontsize=12, fontweight='bold')
        
        # Fake images
        fake_img = fake_images[i].cpu().numpy().transpose((1, 2, 0))
        fake_img = np.clip(fake_img, 0, 1)
        axes[1, i].imshow(fake_img)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Generated', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Comparison grid saved to: {save_path}")


def visualize_training_progress(output_dir, num_epochs_to_show=None):
    """
    Create a visualization showing training progress across epochs
    
    Args:
        output_dir (str): Directory containing epoch images
        num_epochs_to_show (int): Number of epochs to display (None for all)
    """
    import glob
    from PIL import Image
    
    # Get all epoch images
    image_files = sorted(glob.glob(os.path.join(output_dir, 'epoch_*.png')))
    
    if len(image_files) == 0:
        print("No epoch images found for visualization")
        return
    
    # Select subset if specified
    if num_epochs_to_show is not None:
        step = max(1, len(image_files) // num_epochs_to_show)
        image_files = image_files[::step]
    
    # Create visualization
    num_images = len(image_files)
    cols = min(4, num_images)
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if num_images == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, img_path in enumerate(image_files):
        img = Image.open(img_path)
        axes[idx].imshow(img)
        
        # Extract epoch number from filename
        epoch = os.path.basename(img_path).replace('epoch_', '').replace('.png', '')
        axes[idx].set_title(f'Epoch {epoch}', fontsize=11, fontweight='bold')
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'training_progress.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Training progress visualization saved to: {save_path}")


def save_model_architecture_summary(generator, discriminator, save_path='./model_summary.txt'):
    """
    Save model architecture summary to text file
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        save_path (str): Path to save the summary
    """
    with open(save_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DCGAN MODEL ARCHITECTURE SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        # Generator
        f.write("GENERATOR\n")
        f.write("-" * 80 + "\n")
        f.write(str(generator))
        f.write("\n\n")
        
        # Generator parameters
        g_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
        f.write(f"Total trainable parameters: {g_params:,}\n")
        f.write("\n" + "=" * 80 + "\n\n")
        
        # Discriminator
        f.write("DISCRIMINATOR\n")
        f.write("-" * 80 + "\n")
        f.write(str(discriminator))
        f.write("\n\n")
        
        # Discriminator parameters
        d_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
        f.write(f"Total trainable parameters: {d_params:,}\n")
        f.write("\n" + "=" * 80 + "\n\n")
        
        # Total
        f.write(f"TOTAL PARAMETERS: {g_params + d_params:,}\n")
        f.write("=" * 80 + "\n")
    
    print(f"Model summary saved to: {save_path}")

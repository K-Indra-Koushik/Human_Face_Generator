"""
Demo: Generate faces with the current model state
This creates a quick visualization of what the generator can produce
"""

import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from models.generator import Generator
from config import Config
import os


def demo_generate_faces(num_images=16, save_path='./outputs/demo_generation.png'):
    """
    Generate faces using a freshly initialized generator (or trained if available)
    
    Args:
        num_images (int): Number of faces to generate
        save_path (str): Path to save the generated image grid
    """
    print("="*70)
    print("DCGAN Face Generation Demo")
    print("="*70)
    
    # Initialize configuration
    config = Config()
    device = config.device
    
    print(f"Device: {device}")
    print(f"Generating {num_images} faces...")
    
    # Create generator
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    ).to(device)
    
    # Try to load checkpoint if available
    checkpoint_dir = './checkpoints'
    checkpoint_loaded = False
    
    if os.path.exists(checkpoint_dir):
        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')])
        if checkpoints:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
            print(f"\nLoading checkpoint: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                generator.load_state_dict(checkpoint['generator_state_dict'])
                epoch = checkpoint.get('epoch', 'unknown')
                print(f"✓ Loaded trained model from epoch {epoch}")
                checkpoint_loaded = True
            except Exception as e:
                print(f"Could not load checkpoint: {e}")
                print("Using untrained model for demo...")
    
    if not checkpoint_loaded:
        print("\nNo checkpoint found - using untrained generator")
        print("(Images will be random noise until training completes)")
    
    # Set to evaluation mode
    generator.eval()
    
    # Generate random latent vectors
    with torch.no_grad():
        latent_vectors = torch.randn(num_images, config.latent_dim, 1, 1, device=device)
        
        # Generate images
        print("\nGenerating images...")
        fake_images = generator(latent_vectors)
        
        # Denormalize from [-1, 1] to [0, 1]
        fake_images = (fake_images + 1) / 2.0
        
        # Create image grid
        grid = vutils.make_grid(fake_images, nrow=4, padding=2, normalize=False)
        
        # Convert to numpy for plotting
        grid_np = grid.cpu().permute(1, 2, 0).numpy()
        
        # Save the image
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Plot and save
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(grid_np)
        ax.axis('off')
        
        if checkpoint_loaded:
            ax.set_title(f'Generated Faces (Trained Model - Epoch {epoch})', 
                        fontsize=16, pad=20)
        else:
            ax.set_title('Generated Faces (Untrained Model - Random Noise)', 
                        fontsize=16, pad=20)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved generated images to: {save_path}")
        
        # Also save as individual images
        output_dir = os.path.dirname(save_path)
        individual_dir = os.path.join(output_dir, 'demo_faces')
        os.makedirs(individual_dir, exist_ok=True)
        
        for i, img in enumerate(fake_images):
            img_np = img.cpu().permute(1, 2, 0).numpy()
            plt.imsave(
                os.path.join(individual_dir, f'face_{i+1:02d}.png'),
                img_np
            )
        
        print(f"✓ Saved {num_images} individual faces to: {individual_dir}")
    
    print("\n" + "="*70)
    print("Demo Complete!")
    print("="*70)
    print(f"\nGenerated files:")
    print(f"  - Grid view: {save_path}")
    print(f"  - Individual faces: {individual_dir}/")
    
    if not checkpoint_loaded:
        print("\nNote: These are random noise images from an untrained model.")
        print("Once training completes, generated faces will look realistic!")
    
    return save_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Demo face generation')
    parser.add_argument('--num-images', type=int, default=16,
                        help='Number of faces to generate (default: 16)')
    parser.add_argument('--output', type=str, default='./outputs/demo_generation.png',
                        help='Output path for generated image grid')
    
    args = parser.parse_args()
    
    demo_generate_faces(num_images=args.num_images, save_path=args.output)

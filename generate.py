"""
Generate synthetic face images using trained DCGAN model
"""

import os
import argparse
import torch
from models import Generator
from utils.visualization import save_generated_images
from config import Config


def generate_faces(checkpoint_path, num_images=64, output_path='./generated_faces.png', device=None):
    """
    Generate synthetic face images
    
    Args:
        checkpoint_path (str): Path to trained model checkpoint
        num_images (int): Number of images to generate
        output_path (str): Path to save generated images
        device: Device to use for generation
    """
    print("=" * 70)
    print("DCGAN Face Generation")
    print("=" * 70)
    
    # Load config
    config = Config()
    
    if device is None:
        device = config.device
    
    print(f"\nDevice: {device}")
    print(f"Generating {num_images} face images...")
    
    # Initialize generator
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(device)
    generator.eval()
    
    print(f"Checkpoint loaded from epoch: {checkpoint['epoch']}")
    
    # Generate images
    print(f"\nGenerating images...")
    with torch.no_grad():
        # Create random noise
        z = torch.randn(num_images, config.latent_dim, 1, 1, device=device)
        
        # Generate faces
        fake_images = generator(z)
    
    # Save images
    nrow = int(num_images ** 0.5)
    save_generated_images(fake_images, output_path, nrow=nrow, normalize=True)
    
    print(f"\n{num_images} faces generated successfully!")
    print(f"Saved to: {output_path}")
    print("=" * 70)


def generate_interpolation(checkpoint_path, num_steps=10, output_dir='./interpolations', device=None):
    """
    Generate interpolation between two random faces
    
    Args:
        checkpoint_path (str): Path to trained model checkpoint
        num_steps (int): Number of interpolation steps
        output_dir (str): Directory to save interpolation images
        device: Device to use
    """
    print("=" * 70)
    print("DCGAN Face Interpolation")
    print("=" * 70)
    
    config = Config()
    
    if device is None:
        device = config.device
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize generator
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(device)
    generator.eval()
    
    # Generate two random noise vectors
    z1 = torch.randn(1, config.latent_dim, 1, 1, device=device)
    z2 = torch.randn(1, config.latent_dim, 1, 1, device=device)
    
    print(f"\nGenerating {num_steps} interpolation steps...")
    
    # Interpolate
    interpolations = []
    for i in range(num_steps):
        alpha = i / (num_steps - 1)
        z_interp = (1 - alpha) * z1 + alpha * z2
        
        with torch.no_grad():
            fake_image = generator(z_interp)
        
        interpolations.append(fake_image)
    
    # Concatenate all interpolations
    all_images = torch.cat(interpolations, dim=0)
    
    # Save
    output_path = os.path.join(output_dir, 'interpolation.png')
    save_generated_images(all_images, output_path, nrow=num_steps, normalize=True)
    
    print(f"Interpolation saved to: {output_path}")
    print("=" * 70)


def main():
    """Main generation function"""
    parser = argparse.ArgumentParser(
        description='Generate faces using trained DCGAN model'
    )
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num-images', type=int, default=64,
                       help='Number of images to generate (default: 64)')
    parser.add_argument('--output', type=str, default='./generated_faces.png',
                       help='Output path for generated images')
    parser.add_argument('--interpolate', action='store_true',
                       help='Generate interpolation between faces')
    parser.add_argument('--num-steps', type=int, default=10,
                       help='Number of interpolation steps (default: 10)')
    parser.add_argument('--output-dir', type=str, default='./interpolations',
                       help='Output directory for interpolations')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu, default: auto-detect)')
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.interpolate:
        # Generate interpolation
        generate_interpolation(
            checkpoint_path=args.checkpoint,
            num_steps=args.num_steps,
            output_dir=args.output_dir,
            device=device
        )
    else:
        # Generate faces
        generate_faces(
            checkpoint_path=args.checkpoint,
            num_images=args.num_images,
            output_path=args.output,
            device=device
        )


if __name__ == "__main__":
    main()

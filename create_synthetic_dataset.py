"""
Create synthetic dataset for testing DCGAN face generation
Generates random face-like images without needing to download CelebA
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import random
from tqdm import tqdm


def generate_synthetic_face(size=178):
    """
    Generate a synthetic face-like image
    
    Args:
        size (int): Size of the image
        
    Returns:
        PIL.Image: Generated synthetic face image
    """
    # Create base image with skin-tone color
    skin_tones = [
        (255, 220, 177),  # Light skin
        (241, 194, 125),  # Medium light
        (224, 172, 105),  # Medium
        (198, 134, 66),   # Medium dark
        (141, 85, 36),    # Dark
    ]
    
    base_color = random.choice(skin_tones)
    # Add some variation to the base color
    base_color = tuple(max(0, min(255, c + random.randint(-20, 20))) for c in base_color)
    
    img = Image.new('RGB', (size, size), base_color)
    draw = ImageDraw.Draw(img)
    
    # Add some random ellipses to simulate facial features
    center_x, center_y = size // 2, size // 2
    
    # Face oval (darker shade)
    face_color = tuple(max(0, c - random.randint(10, 30)) for c in base_color)
    draw.ellipse([20, 20, size-20, size-20], fill=face_color)
    
    # Eyes (two dark ellipses)
    eye_color = (random.randint(50, 100), random.randint(40, 80), random.randint(40, 70))
    eye_y = size // 3
    eye_spacing = size // 5
    
    # Left eye
    draw.ellipse([center_x - eye_spacing - 15, eye_y - 8, 
                  center_x - eye_spacing + 15, eye_y + 8], fill=eye_color)
    
    # Right eye
    draw.ellipse([center_x + eye_spacing - 15, eye_y - 8, 
                  center_x + eye_spacing + 15, eye_y + 8], fill=eye_color)
    
    # Nose (small triangle/ellipse)
    nose_color = tuple(max(0, c - random.randint(5, 15)) for c in base_color)
    draw.ellipse([center_x - 8, center_y - 5, 
                  center_x + 8, center_y + 15], fill=nose_color)
    
    # Mouth (ellipse)
    mouth_color = (random.randint(150, 200), random.randint(80, 120), random.randint(80, 120))
    mouth_y = int(size * 0.65)
    draw.ellipse([center_x - 25, mouth_y - 8, 
                  center_x + 25, mouth_y + 8], fill=mouth_color)
    
    # Hair (top ellipse)
    hair_colors = [(50, 40, 30), (100, 80, 50), (150, 100, 50), (200, 150, 100), (30, 20, 10)]
    hair_color = random.choice(hair_colors)
    draw.ellipse([10, 10, size-10, size//2], fill=hair_color)
    
    # Add some random noise/texture
    pixels = np.array(img)
    noise = np.random.randint(-15, 15, pixels.shape, dtype=np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)
    
    return img


def create_synthetic_dataset(output_dir, num_images=5000, image_size=178):
    """
    Create a synthetic dataset of face-like images
    
    Args:
        output_dir (str): Directory to save images
        num_images (int): Number of images to generate
        image_size (int): Size of each image
    """
    print(f"Creating synthetic dataset with {num_images} images...")
    print(f"Output directory: {output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate images
    for i in tqdm(range(num_images), desc="Generating synthetic faces"):
        img = generate_synthetic_face(size=image_size)
        
        # Save image with CelebA-like naming convention
        filename = f"{i+1:06d}.jpg"
        filepath = os.path.join(output_dir, filename)
        img.save(filepath, quality=95)
    
    print(f"\n✓ Successfully created {num_images} synthetic face images!")
    print(f"  Location: {output_dir}")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"\nYou can now run: python train.py")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create synthetic face dataset')
    parser.add_argument('--num-images', type=int, default=5000,
                        help='Number of images to generate (default: 5000)')
    parser.add_argument('--output-dir', type=str, 
                        default='./dataset/img_align_celeba',
                        help='Output directory for images')
    parser.add_argument('--image-size', type=int, default=178,
                        help='Size of generated images (default: 178)')
    
    args = parser.parse_args()
    
    create_synthetic_dataset(
        output_dir=args.output_dir,
        num_images=args.num_images,
        image_size=args.image_size
    )

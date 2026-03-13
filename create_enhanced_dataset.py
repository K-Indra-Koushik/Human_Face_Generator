"""
Enhanced Synthetic Dataset Creator with More Realistic Features
Uses advanced patterns to simulate more realistic human faces
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random
from tqdm import tqdm


def add_gradient(img, start_color, end_color, direction='vertical'):
    """Add gradient to image"""
    width, height = img.size
    gradient = Image.new('RGB', (width, height), start_color)
    draw = ImageDraw.Draw(gradient)
    
    if direction == 'vertical':
        for i in range(height):
            ratio = i / height
            r = int(start_color[0] * (1 - ratio) + end_color[0] * ratio)
            g = int(start_color[1] * (1 - ratio) + end_color[1] * ratio)
            b = int(start_color[2] * (1 - ratio) + end_color[2] * ratio)
            draw.line([(0, i), (width, i)], fill=(r, g, b))
    
    return Image.blend(img, gradient, 0.3)


def generate_realistic_face(size=178):
    """
    Generate more realistic synthetic face
    """
    img = Image.new('RGB', (size, size), (240, 220, 200))
    
    # Create base with more natural color variation
    pixels = np.array(img)
    
    # Skin tone variations
    skin_tones = [
        (255, 224, 189),  # Fair
        (241, 194, 125),  # Light
        (224, 172, 105),  # Medium
        (198, 134, 66),   # Tan
        (161, 102, 94),   # Brown
    ]
    
    base_tone = random.choice(skin_tones)
    
    # Add natural color variation
    for i in range(size):
        for j in range(size):
            noise = np.random.randint(-15, 15, 3)
            pixels[i, j] = np.clip(np.array(base_tone) + noise, 0, 255)
    
    img = Image.fromarray(pixels.astype('uint8'))
    
    # Apply subtle blur for skin texture
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    
    draw = ImageDraw.Draw(img)
    
    center_x, center_y = size // 2, size // 2
    
    # Face shape (oval with better proportions)
    face_margin = int(size * 0.15)
    face_color = tuple(max(0, c - random.randint(5, 20)) for c in base_tone)
    
    # Main face oval
    draw.ellipse([face_margin, face_margin, size - face_margin, int(size * 0.95)], 
                 fill=face_color)
    
    # Forehead/hairline shadow
    shadow_color = tuple(max(0, c - 30) for c in base_tone)
    draw.ellipse([face_margin, face_margin, size - face_margin, int(size * 0.4)], 
                 fill=shadow_color)
    
    # Hair (more realistic coverage)
    hair_colors = [
        (20, 10, 5),      # Black
        (50, 30, 20),     # Dark brown
        (80, 50, 30),     # Brown
        (120, 80, 40),    # Light brown
        (180, 140, 80),   # Blonde
        (150, 50, 30),    # Red
    ]
    hair_color = random.choice(hair_colors)
    
    # Top of head hair
    draw.ellipse([int(size * 0.1), int(size * 0.05), 
                  int(size * 0.9), int(size * 0.45)], fill=hair_color)
    
    # Side hair patches
    draw.ellipse([int(size * 0.05), int(size * 0.2), 
                  int(size * 0.3), int(size * 0.6)], fill=hair_color)
    draw.ellipse([int(size * 0.7), int(size * 0.2), 
                  int(size * 0.95), int(size * 0.6)], fill=hair_color)
    
    # Eyes (more detailed)
    eye_y = int(size * 0.4)
    eye_spacing = int(size * 0.15)
    eye_width, eye_height = 25, 15
    
    # Eye whites
    white_color = (255, 255, 250)
    draw.ellipse([center_x - eye_spacing - eye_width, eye_y - eye_height//2,
                  center_x - eye_spacing + eye_width, eye_y + eye_height//2], 
                 fill=white_color, outline=(200, 180, 180))
    draw.ellipse([center_x + eye_spacing - eye_width, eye_y - eye_height//2,
                  center_x + eye_spacing + eye_width, eye_y + eye_height//2], 
                 fill=white_color, outline=(200, 180, 180))
    
    # Iris colors
    iris_colors = [(70, 50, 30), (100, 80, 50), (50, 100, 150), (60, 120, 100), (40, 80, 60)]
    iris_color = random.choice(iris_colors)
    iris_size = 12
    
    # Left iris and pupil
    draw.ellipse([center_x - eye_spacing - iris_size, eye_y - iris_size,
                  center_x - eye_spacing + iris_size, eye_y + iris_size], 
                 fill=iris_color)
    draw.ellipse([center_x - eye_spacing - 6, eye_y - 6,
                  center_x - eye_spacing + 6, eye_y + 6], fill=(10, 10, 10))
    
    # Right iris and pupil
    draw.ellipse([center_x + eye_spacing - iris_size, eye_y - iris_size,
                  center_x + eye_spacing + iris_size, eye_y + iris_size], 
                 fill=iris_color)
    draw.ellipse([center_x + eye_spacing - 6, eye_y - 6,
                  center_x + eye_spacing + 6, eye_y + 6], fill=(10, 10, 10))
    
    # Eyebrows
    eyebrow_color = tuple(max(0, c + 20) for c in hair_color)
    eyebrow_y = eye_y - 20
    draw.ellipse([center_x - eye_spacing - 30, eyebrow_y - 5,
                  center_x - eye_spacing + 30, eyebrow_y + 5], fill=eyebrow_color)
    draw.ellipse([center_x + eye_spacing - 30, eyebrow_y - 5,
                  center_x + eye_spacing + 30, eyebrow_y + 5], fill=eyebrow_color)
    
    # Nose (more defined)
    nose_y = int(size * 0.55)
    nose_color = tuple(max(0, c - 10) for c in base_tone)
    nose_shadow = tuple(max(0, c - 25) for c in base_tone)
    
    # Nose bridge
    draw.ellipse([center_x - 8, eye_y + 15, center_x + 8, nose_y], fill=nose_color)
    # Nostrils
    draw.ellipse([center_x - 15, nose_y - 8, center_x - 5, nose_y + 2], fill=nose_shadow)
    draw.ellipse([center_x + 5, nose_y - 8, center_x + 15, nose_y + 2], fill=nose_shadow)
    
    # Mouth (more realistic)
    mouth_y = int(size * 0.7)
    mouth_colors = [(180, 80, 80), (200, 100, 100), (160, 70, 70), (190, 90, 90)]
    mouth_color = random.choice(mouth_colors)
    
    # Upper lip
    draw.ellipse([center_x - 30, mouth_y - 6, center_x + 30, mouth_y + 2], 
                 fill=mouth_color)
    # Lower lip (slightly larger)
    draw.ellipse([center_x - 28, mouth_y, center_x + 28, mouth_y + 8], 
                 fill=tuple(min(255, c + 20) for c in mouth_color))
    
    # Add subtle facial contours
    cheek_color = tuple(min(255, c + 15) for c in base_tone)
    # Left cheek
    draw.ellipse([int(size * 0.2), int(size * 0.5), 
                  int(size * 0.4), int(size * 0.7)], fill=cheek_color)
    # Right cheek
    draw.ellipse([int(size * 0.6), int(size * 0.5), 
                  int(size * 0.8), int(size * 0.7)], fill=cheek_color)
    
    # Apply final blur for smoother appearance
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    
    # Add subtle noise for texture
    pixels = np.array(img)
    noise = np.random.normal(0, 8, pixels.shape)
    pixels = np.clip(pixels + noise, 0, 255).astype('uint8')
    img = Image.fromarray(pixels)
    
    return img


def create_enhanced_dataset(output_dir, num_images=5000, image_size=178):
    """Create enhanced synthetic dataset"""
    print("="*70)
    print("Creating ENHANCED Realistic Synthetic Face Dataset")
    print("="*70)
    print(f"Number of images: {num_images}")
    print(f"Output directory: {output_dir}")
    print(f"Image size: {image_size}x{image_size}")
    print()
    
    # Backup old dataset
    if os.path.exists(output_dir):
        backup_dir = output_dir + "_simple_backup"
        if not os.path.exists(backup_dir):
            print(f"Backing up old dataset to: {backup_dir}")
            import shutil
            shutil.move(output_dir, backup_dir)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate enhanced faces
    print("\nGenerating enhanced realistic faces...")
    for i in tqdm(range(num_images), desc="Progress"):
        img = generate_realistic_face(size=image_size)
        
        filename = f"{i+1:06d}.jpg"
        filepath = os.path.join(output_dir, filename)
        img.save(filepath, quality=95)
    
    print(f"\n{'='*70}")
    print("✓ Enhanced dataset created successfully!")
    print(f"{'='*70}")
    print(f"Location: {output_dir}")
    print(f"Images: {num_images} realistic synthetic faces")
    print(f"\nNext steps:")
    print("1. Train with new dataset: python train.py --epochs 25")
    print("2. More epochs = better quality (try 25-50 epochs)")
    print("3. For best results: Download real CelebA dataset")
    print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create enhanced realistic synthetic faces')
    parser.add_argument('--num-images', type=int, default=5000,
                        help='Number of images to generate (default: 5000)')
    parser.add_argument('--output-dir', type=str, 
                        default='./dataset/img_align_celeba',
                        help='Output directory')
    parser.add_argument('--size', type=int, default=178,
                        help='Image size (default: 178)')
    
    args = parser.parse_args()
    
    create_enhanced_dataset(
        output_dir=args.output_dir,
        num_images=args.num_images,
        image_size=args.size
    )

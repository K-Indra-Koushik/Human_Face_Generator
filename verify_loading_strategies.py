import torch
import torchvision.utils as vutils
from models.generator import Generator
from config import Config
import os

def test_loading():
    config = Config()
    device = torch.device('cpu')
    
    # Initialize generator
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    ).to(device)
    
    checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"
    
    if not os.path.exists(checkpoint_path):
        print("Checkpoint not found")
        return
        
    print(f"Loading {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Try different loading strategies
    strategies = [
        # Strategy 1: Direct load (if fixed properly)
        lambda: ckpt.get('generator_state_dict', ckpt),
        # Strategy 2: Deep nested (double wrapped)
        lambda: ckpt.get('generator_state_dict', {}).get('netG', {}).state_dict() if hasattr(ckpt.get('generator_state_dict', {}).get('netG'), 'state_dict') else ckpt.get('generator_state_dict', {}).get('netG'),
        # Strategy 3: Just netG if it was top level
        lambda: ckpt.get('netG', {}).state_dict() if hasattr(ckpt.get('netG'), 'state_dict') else ckpt.get('netG'),
    ]
    
    for i, strategy_fn in enumerate(strategies):
        print(f"\n--- Strategy {i+1} ---")
        try:
            sd = strategy_fn()
            if sd is None or not isinstance(sd, dict):
                print("Strategy returned invalid state dict type")
                continue
            
            # Fix keys if necessary (add 'main.')
            fixed_sd = {}
            for k, v in sd.items():
                if not k.startswith('main.'):
                    fixed_sd[f'main.{k}'] = v
                else:
                    fixed_sd[k] = v
            
            # Try to load
            generator.load_state_dict(fixed_sd, strict=True)
            print("✓ SUCCESS! Model loaded with strict=True")
            
            # Generate sample
            z = torch.randn(1, config.latent_dim, 1, 1, device=device)
            with torch.no_grad():
                fake = generator(z)
            
            print(f"Output range: [{fake.min().item():.4f}, {fake.max().item():.4f}]")
            print(f"Output mean: {fake.mean().item():.4f}, std: {fake.std().item():.4f}")
            
            # Save a test image
            vutils.save_image(fake, "test_strat_face.png", normalize=True)
            print(f"✓ Saved test image to test_strat_face.png")
            return # Stop after first success
            
        except Exception as e:
            print(f"✗ Strategy {i+1} failed: {e}")

if __name__ == "__main__":
    test_loading()

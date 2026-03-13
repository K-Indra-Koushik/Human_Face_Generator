import torch
from models.generator import Generator
from config import Config
import os

def fix_it():
    config = Config()
    device = torch.device('cpu')
    
    # Target model
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    target_keys = set(generator.state_dict().keys())
    print(f"Model has {len(target_keys)} keys. Sample: {list(target_keys)[:3]}")
    
    checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"
    if not os.path.exists(checkpoint_path):
        print("Checkpoint not found")
        return
        
    print(f"Loading {checkpoint_path}...")
    data = torch.load(checkpoint_path, map_location=device)
    
    # Resolve the actually source state dict
    if isinstance(data, dict):
        if 'netG' in data:
            src_sd = data['netG']
        elif 'generator_state_dict' in data:
            src_sd = data['generator_state_dict']
        else:
            src_sd = data
    else:
        # It's the model object itself
        print(f"Checkpoint is a {type(data)}")
        src_sd = data.state_dict() if hasattr(data, 'state_dict') else data

    if not isinstance(src_sd, dict):
        print("Could not find a valid state dict.")
        return

    print(f"Source has {len(src_sd)} keys. Sample: {list(src_sd.keys())[:3]}")

    # Map keys
    new_sd = {}
    for k, v in src_sd.items():
        k_clean = k.replace('module.', '')
        if not k_clean.startswith('main.'):
            k_target = f"main.{k_clean}"
        else:
            k_target = k_clean
        
        if k_target in target_keys:
            new_sd[k_target] = v
        else:
            # Maybe there's a numbering mismatch?
            # Standard DCGAN: Conv, BN, ReLU, Conv, BN, ReLU...
            # The indices should be 0, 1, 2, 3, 4, 5...
            new_sd[k_target] = v # Let it try anyway
            
    # Try loading
    print(f"Attempting to load {len(new_sd)} keys...")
    try:
        generator.load_state_dict(new_sd, strict=True)
        print("✓ LOADED SUCCESSFULLY!")
        
        # Save clean version for app.py
        final_ckpt = {
            'generator_state_dict': new_sd,
            'epoch': 'pre-trained-fixed-final'
        }
        torch.save(final_ckpt, checkpoint_path)
        print(f"✓ Saved fixed checkpoint to {checkpoint_path}")
    except Exception as e:
        print(f"✗ Load failed: {e}")
        # Print actual required keys
        print("\nRequired keys:", sorted(list(target_keys)))
        print("\nProvided keys:", sorted(list(new_sd.keys())))

if __name__ == "__main__":
    fix_it()

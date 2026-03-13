import os
import subprocess
import torch
from models.generator import Generator
from config import Config

def setup_realistic_weights():
    config = Config()
    checkpoint_dir = config.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # URL for pre-trained DCGAN weights on CelebA
    weights_url = "https://huggingface.co/hussamalafandi/DCGAN_CelebA/resolve/main/dcgan_celeba.pth"
    target_path = os.path.join(checkpoint_dir, "checkpoint_celeba_realistic.pth")
    
    # Remove the corrupted file if it exists
    if os.path.exists(target_path) and os.path.getsize(target_path) < 1000:
        os.remove(target_path)
    
    if not os.path.exists(target_path):
        print(f"Downloading realistic weights from {weights_url} using curl...")
        try:
            # Using -L to follow redirects
            subprocess.run(["curl", "-L", "-o", target_path, weights_url], check=True)
            print(f"✓ Downloaded weights to {target_path}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to download weights with curl: {e}")
            return False
    else:
        print(f"✓ Realistic weights already exist at {target_path}")
        
    return target_path

def verify_and_format_weights(weight_path):
    config = Config()
    device = config.device
    
    print(f"Verifying weights at {weight_path}...")
    try:
        # Check size first
        if os.path.getsize(weight_path) < 1000000: # Should be at least ~1MB
            print(f"✗ File is too small ({os.path.getsize(weight_path)} bytes), likely corrupted.")
            return False
            
        state_dict = torch.load(weight_path, map_location=device)
        
        # Check if it has the expected keys
        if not isinstance(state_dict, dict) or 'generator_state_dict' not in state_dict:
            # It might just be the raw state dict
            print("Wrapping raw state dict into checkpoint format...")
            checkpoint = {
                'generator_state_dict': state_dict if isinstance(state_dict, dict) else state_dict.state_dict(),
                'epoch': 'pre-trained'
            }
            torch.save(checkpoint, weight_path)
            print("✓ Weights formatted and saved.")
        else:
            print("✓ Weights already in correct checkpoint format.")
            
        return True
    except Exception as e:
        print(f"✗ Error verifying weights: {e}")
        return False

if __name__ == "__main__":
    path = setup_realistic_weights()
    if path:
        verify_and_format_weights(path)

import torch
import os
import subprocess
from models.generator import Generator

def main():
    checkpoint_dir = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints"
    target_path = os.path.join(checkpoint_dir, "checkpoint_celeba_realistic.pth")
    url = "https://github.com/Natsu6767/DCGAN-PyTorch/raw/master/model/model_final.pth"
    
    print(f"1. Downloading fresh weights from {url}...")
    subprocess.run(["curl.exe", "-L", "-o", target_path, url], check=True)
    
    print(f"2. Loading {target_path}...")
    data = torch.load(target_path, map_location='cpu')
    
    # We know its structure: ['netG', 'netD', ...]
    if 'netG' in data:
        print("✓ Found 'netG'.")
        netG_model = data['netG']
        # If it's a module, get its state dict
        src_sd = netG_model.state_dict() if hasattr(netG_model, 'state_dict') else netG_model
        
        # New state dict with 'main.' prefix
        new_sd = {f"main.{k.replace('module.', '')}": v for k, v in src_sd.items()}
        
        # Save final version
        final_ckpt = {
            'generator_state_dict': new_sd,
            'epoch': 'pre-trained-fixed-final'
        }
        torch.save(final_ckpt, target_path)
        print("✓ FIXED WEIGHTS SAVED.")
        
        # Verify
        gen = Generator(100, 64, 3)
        gen.load_state_dict(new_sd, strict=True)
        print("✓ VERIFIED: Weights load perfectly.")
        
        # Generate one test image range
        z = torch.randn(1, 100, 1, 1)
        with torch.no_grad():
            fake = gen(z)
        print(f"✓ GENERATION TEST: Range [{fake.min().item():.4f}, {fake.max().item():.4f}]")
        
    else:
        print(f"✗ 'netG' NOT FOUND. Keys: {data.keys()}")

if __name__ == "__main__":
    main()

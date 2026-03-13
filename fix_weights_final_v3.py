import torch
import os
from models.generator import Generator

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    print(f"Opening {checkpoint_path}...")
    data = torch.load(checkpoint_path, map_location='cpu')
    
    # We know netG is a Sequential model object
    netG_model = data['netG']
    src_sd = netG_model.state_dict()
    
    print(f"Found {len(src_sd)} source keys.")
    
    # Map to our Generator class which has a 'main' Sequential block
    new_sd = {}
    for k, v in src_sd.items():
        new_sd[f'main.{k}'] = v
        
    # Create final checkpoint
    final_ckpt = {
        'generator_state_dict': new_sd,
        'epoch': 'pre-trained-natsu6767-fixed'
    }
    
    torch.save(final_ckpt, checkpoint_path)
    print("✓ SUCCESSFULLY FIXED WEIGHTS FOR DCGAN!")
    print("New keys sample:", list(new_sd.keys())[:5])
    
    # Verify by loading into a temp generator
    try:
        from config import Config
        config = Config()
        generator = Generator(100, 64, 3)
        generator.load_state_dict(new_sd, strict=True)
        print("✓ VERIFIED: Weights load perfectly into project's Generator model.")
    except Exception as e:
        print(f"✗ VERIFICATION FAILED: {e}")
else:
    print("Checkpoint not found")

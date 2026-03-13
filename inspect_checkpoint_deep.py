import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print("Top-level keys in checkpoint:", checkpoint.keys())
    
    # If it was wrapped by my setup script
    if 'generator_state_dict' in checkpoint:
        inner = checkpoint['generator_state_dict']
        if isinstance(inner, dict):
            print("\nKeys in 'generator_state_dict':", inner.keys())
            # Check for common names like 'state_dict', 'netG', 'gen'
            for key in inner.keys():
                if 'G' in key or 'gen' in key or 'state' in key:
                    val = inner[key]
                    if isinstance(val, dict):
                        print(f"Found potential generator state dict in key: {key}")
                        # Print some sample keys from it
                        sample_keys = list(val.keys())[:5]
                        print(f"Sample keys in {key}: {sample_keys}")
        else:
            print("\n'generator_state_dict' is not a dict, it is:", type(inner))
    else:
        # Check top level
        for key in checkpoint.keys():
            if 'G' in key or 'gen' in key or 'state' in key:
                val = checkpoint[key]
                if isinstance(val, dict):
                    print(f"Found potential generator state dict in key: {key}")
                    sample_keys = list(val.keys())[:5]
                    print(f"Sample keys in {key}: {sample_keys}")

else:
    print("Checkpoint not found")

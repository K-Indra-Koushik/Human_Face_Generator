import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print("Keys in checkpoint:", checkpoint.keys())
    
    sd = checkpoint.get('generator_state_dict', checkpoint)
    
    print("\nModel parameters:")
    if isinstance(sd, dict):
        for k, v in sd.items():
            if hasattr(v, 'shape'):
                print(f"{k}: {v.shape}")
            else:
                print(f"{k}: {type(v)}")
    else:
        print("State dict is not a dictionary:", type(sd))
else:
    print("Checkpoint not found")

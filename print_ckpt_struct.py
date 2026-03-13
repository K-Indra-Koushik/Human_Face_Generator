import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

def print_structure(d, indent=0):
    if not isinstance(d, dict):
        return
    for k, v in d.items():
        print("  " * indent + str(k), type(v))
        if indent < 2: # Limit depth
            print_structure(v, indent + 1)

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print_structure(checkpoint)
else:
    print("Checkpoint not found")

import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    print("--- RAW INSPECTION ---")
    data = torch.load(checkpoint_path, map_location='cpu')
    print(f"File contents type: {type(data)}")
    
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k in data.keys():
            print(f"Key '{k}' type: {type(data[k])}")
            if hasattr(data[k], 'state_dict'):
                print(f"  Key '{k}' has state_dict. Keys: {list(data[k].state_dict().keys())[:5]}")
            elif isinstance(data[k], dict):
                print(f"  Key '{k}' is dict. Keys: {list(data[k].keys())[:5]}")
    else:
        if hasattr(data, 'state_dict'):
            print(f"Model keys: {list(data.state_dict().keys())[:5]}")
else:
    print("File not found")

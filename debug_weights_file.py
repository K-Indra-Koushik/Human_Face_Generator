import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"
output_file = "debug_keys.txt"

with open(output_file, "w") as f:
    if os.path.exists(checkpoint_path):
        f.write(f"Loading {checkpoint_path}\n")
        data = torch.load(checkpoint_path, map_location='cpu')
        f.write(f"Data type: {type(data)}\n")
        
        if isinstance(data, dict):
            keys = list(data.keys())
            f.write(f"Keys: {keys}\n")
            for k in keys:
                f.write(f"Key '{k}' (type {type(k)})\n")
                if k == 'netG' or k == b'netG':
                    f.write(f"  FOUND NETG!\n")
                    inner = data[k]
                    f.write(f"  Inner type: {type(inner)}\n")
                    if hasattr(inner, 'state_dict'):
                        f.write(f"  Has state_dict: {list(inner.state_dict().keys())[:5]}\n")
        else:
            f.write("Data is not a dict\n")
    else:
        f.write("File not found\n")

print("Done writing debug_keys.txt")

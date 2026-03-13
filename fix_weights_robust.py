import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

def find_gen_sd(data):
    """Recursively search for something that looks like a generator state dict."""
    if isinstance(data, dict):
        # A generator state dict for DCGAN typically has weights like "0.weight" or "main.0.weight"
        # and has ~25-50 keys.
        has_layer_keys = any('0.weight' in k or 'main.0' in k for k in data.keys())
        if has_layer_keys and len(data) > 5:
            return data
        
        # Search deeper
        for k, v in data.items():
            # Prioritize keys with 'G', 'gen', 'state'
            if any(x in k.lower() for x in ['g', 'gen', 'state']):
                res = find_gen_sd(v)
                if res: return res
        
        # Search all keys if not found in prioritized
        for k, v in data.items():
            if not any(x in k.lower() for x in ['g', 'gen', 'state']):
                res = find_gen_sd(v)
                if res: return res
                
    elif hasattr(data, 'state_dict'):
        return find_gen_sd(data.state_dict())
        
    return None

if os.path.exists(checkpoint_path):
    print(f"Loading {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    gen_sd = find_gen_sd(checkpoint)
    
    if gen_sd:
        print("✓ Found potential generator state dict.")
        
        # Fix keys: ensure they start with 'main.'
        new_sd = {}
        for k, v in gen_sd.items():
            if not k.startswith('main.'):
                # If it's something like 'module.0.weight', might need more cleaning
                clean_k = k.replace('module.', '')
                new_sd[f'main.{clean_k}'] = v
            else:
                new_sd[k] = v
        
        # Save clean version
        final_checkpoint = {
            'generator_state_dict': new_sd,
            'epoch': 'pre-trained-final'
        }
        torch.save(final_checkpoint, checkpoint_path)
        print(f"✓ SUCCESSFULLY RE-RE-FORMATTED CHECKPOINT.")
        print("Sample keys:", list(new_sd.keys())[:5])
    else:
        print("✗ Could not find generator state dict in checkpoint structure.")
        # Debug: print top level keys
        if isinstance(checkpoint, dict):
            print("Top-level keys:", checkpoint.keys())
else:
    print("Checkpoint not found")

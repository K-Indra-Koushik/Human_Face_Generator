import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    print(f"Loading fresh {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    # We know Natsu6767's model_final.pth has 'netG', 'netD', etc.
    if 'netG' in ckpt:
        print("Found 'netG' in checkpoint.")
        netG_obj = ckpt['netG']
        
        # If it was saved as a model object, get its state_dict
        if hasattr(netG_obj, 'state_dict'):
            src_sd = netG_obj.state_dict()
        else:
            src_sd = netG_obj
            
        print(f"Source state dict has {len(src_sd)} keys.")
        
        # Convert to our format: prepend 'main.' to all keys
        new_sd = {}
        for k, v in src_sd.items():
            # Standard DCGAN layers are numbered 0, 1, 2...
            # We wrap them in self.main
            if not k.startswith('main.'):
                # If there's a 'module.' prefix from DataParallel, remove it
                clean_k = k.replace('module.', '')
                new_sd[f'main.{clean_k}'] = v
            else:
                new_sd[k] = v
        
        # Save in the format app.py expects
        final_ckpt = {
            'generator_state_dict': new_sd,
            'epoch': 'pre-trained-v2'
        }
        torch.save(final_ckpt, checkpoint_path)
        print("✓ SUCCESS! Re-formatted weights for Generator.")
        print("Sample fixed keys:", list(new_sd.keys())[:5])
    else:
        print("✗ 'netG' not found in checkpoint. Keys available:", ckpt.keys())
else:
    print("Checkpoint not found")

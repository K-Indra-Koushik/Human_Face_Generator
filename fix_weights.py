import torch
import os

checkpoint_path = r"c:\Users\K_Indra\OneDrive\Desktop\VEC\Human_Face_Generater\checkpoints\checkpoint_celeba_realistic.pth"

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # We know generator_state_dict exists because of previous script
    sd = checkpoint['generator_state_dict']
    
    # If it's the full thing containing 'netG'
    if 'netG' in sd:
        inner_sd = sd['netG']
        if hasattr(inner_sd, 'state_dict'):
            actual_sd = inner_sd.state_dict()
        else:
            actual_sd = inner_sd
    else:
        actual_sd = sd

    # Now fix keys: prepend 'main.' if they don't have it
    new_sd = {}
    for k, v in actual_sd.items():
        if not k.startswith('main.'):
            new_sd[f'main.{k}'] = v
        else:
            new_sd[k] = v
            
    # Save a clean version
    final_checkpoint = {
        'generator_state_dict': new_sd,
        'epoch': 'pre-trained-fixed'
    }
    torch.save(final_checkpoint, checkpoint_path)
    print("✓ Weights fixed and saved with 'main.' prefix.")
    
    # Verify first 5 keys
    print("New Keys (sample):", list(new_sd.keys())[:5])
else:
    print("Checkpoint not found")

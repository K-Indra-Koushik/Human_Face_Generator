from flask import Flask, render_template, jsonify, send_from_directory
import torch
import torch.nn as nn
import torchvision.utils as vutils
import os
import io
import base64
from PIL import Image
from models.generator import Generator
from config import Config

app = Flask(__name__)

# Load configuration
config = Config()
device = config.device

# Initialize generator
generator = Generator(
    latent_dim=config.latent_dim,
    feature_map_size=config.feature_map_size_g,
    image_channels=config.image_channels
).to(device)

def load_latest_checkpoint():
    checkpoint_dir = config.checkpoint_dir
    # Prioritize realistic weights if available
    realistic_path = os.path.join(checkpoint_dir, "checkpoint_celeba_realistic.pth")
    
    if os.path.exists(realistic_path):
        checkpoint_path = realistic_path
    elif os.path.exists(checkpoint_dir):
        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')])
        if not checkpoints:
            return False
        checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
    else:
        return False

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'generator_state_dict' in checkpoint:
            generator.load_state_dict(checkpoint['generator_state_dict'])
        else:
            generator.load_state_dict(checkpoint)
            
        generator.eval()
        print(f"✓ SUCCESSFULLY LOADED WEIGHTS FROM: {checkpoint_path}")
        
        # Verify if weights are non-zero
        for name, param in generator.named_parameters():
            if 'weight' in name:
                print(f"DEBUG: {name} mean: {param.data.mean().item():.6f}, std: {param.data.std().item():.6f}")
                break
        return True
    except Exception as e:
        print(f"✗ ERROR LOADING CHECKPOINT {checkpoint_path}: {e}")
    return False

# Initial load
print("--- STARTING INITIAL MODEL LOAD ---")
load_latest_checkpoint()
print("--- INITIAL MODEL LOAD COMPLETE ---")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate')
def generate():
    print("DEBUG: Received generate request")
    # Generate random latent vector
    z = torch.randn(1, config.latent_dim, 1, 1, device=device)
    print(f"DEBUG: Latent z shape: {z.shape}, mean: {z.mean().item():.4f}, std: {z.std().item():.4f}")
    
    with torch.no_grad():
        fake_image = generator(z)
    
    print(f"DEBUG: Output shape: {fake_image.shape}")
    print(f"DEBUG: Output range: [{fake_image.min().item():.4f}, {fake_image.max().item():.4f}]")
        
    # Denormalize from [-1, 1] to [0, 1]
    fake_image = (fake_image + 1) / 2.0
    
    # Convert to PIL Image
    grid = vutils.make_grid(fake_image, normalize=False)
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    im = Image.fromarray(ndarr)
    
    # Save to buffer
    buffered = io.BytesIO()
    im.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return jsonify({'image': img_str})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

"""
Monitor training and automatically run face generation when complete
"""

import os
import time
import subprocess
import sys


def check_for_checkpoint():
    """Check if training has completed and checkpoint exists"""
    checkpoint_dir = './checkpoints'
    
    # Look for final checkpoint
    final_checkpoint = os.path.join(checkpoint_dir, 'checkpoint_epoch_final.pth')
    if os.path.exists(final_checkpoint):
        return final_checkpoint
    
    # Look for any checkpoint files (e.g., checkpoint_epoch_10.pth)
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
        if checkpoints:
            # Sort to get the latest checkpoint
            checkpoints.sort()
            return os.path.join(checkpoint_dir, checkpoints[-1])
    
    return None


def run_face_generation(checkpoint_path, num_images=64):
    """Run face generation with the trained model"""
    print("\n" + "="*70)
    print("Training Complete! Starting Face Generation...")
    print("="*70)
    print(f"\nUsing checkpoint: {checkpoint_path}")
    print(f"Generating {num_images} faces...\n")
    
    # Run generate.py
    cmd = [sys.executable, 'generate.py', '--checkpoint', checkpoint_path, '--num-images', str(num_images)]
    subprocess.run(cmd)
    
    print("\n" + "="*70)
    print("Face Generation Complete!")
    print("Check the outputs/ folder for generated images")
    print("="*70)


def monitor_training(check_interval=30):
    """Monitor training progress and run generation when complete"""
    print("="*70)
    print("Monitoring Training Progress...")
    print("="*70)
    print(f"Checking for completed checkpoint every {check_interval} seconds")
    print("Press Ctrl+C to stop monitoring\n")
    
    try:
        while True:
            checkpoint = check_for_checkpoint()
            
            if checkpoint:
                print(f"\n✓ Checkpoint found: {checkpoint}")
                run_face_generation(checkpoint)
                break
            else:
                # Count epochs completed by checking output images
                output_dir = './outputs'
                if os.path.exists(output_dir):
                    epoch_images = [f for f in os.listdir(output_dir) if f.startswith('epoch_') and f.endswith('.png')]
                    num_epochs = len(epoch_images)
                    print(f"Training in progress... ({num_epochs} epochs completed)", end='\r')
                
                time.sleep(check_interval)
    
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
        checkpoint = check_for_checkpoint()
        if checkpoint:
            user_input = input(f"\nCheckpoint found: {checkpoint}\nGenerate faces now? (y/n): ")
            if user_input.lower() == 'y':
                run_face_generation(checkpoint)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor training and run generation')
    parser.add_argument('--interval', type=int, default=30,
                        help='Check interval in seconds (default: 30)')
    parser.add_argument('--num-images', type=int, default=64,
                        help='Number of images to generate (default: 64)')
    parser.add_argument('--run-now', action='store_true',
                        help='Run generation immediately if checkpoint exists')
    
    args = parser.parse_args()
    
    if args.run_now:
        checkpoint = check_for_checkpoint()
        if checkpoint:
            run_face_generation(checkpoint, args.num_images)
        else:
            print("No checkpoint found. Training may still be in progress.")
    else:
        monitor_training(args.interval)

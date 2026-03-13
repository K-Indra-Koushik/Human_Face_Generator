"""
Main training script for DCGAN Face Generation
"""

import os
import sys
import argparse
import torch

from config import Config
from models import Generator, Discriminator
from utils.data_loader import get_data_loader
from utils.trainer import DCGANTrainer
from utils.visualization import (
    plot_losses, 
    save_model_architecture_summary,
    visualize_training_progress
)
from utils.metrics import evaluate_model


def create_directories(config):
    """Create necessary directories for outputs and checkpoints"""
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    print(f"Created directories:")
    print(f"  - Checkpoints: {config.checkpoint_dir}")
    print(f"  - Outputs: {config.output_dir}")
    print(f"  - Logs: {config.log_dir}")


def main(args):
    """Main training function"""
    
    print("\n" + "=" * 70)
    print("DCGAN - Human Face Generation")
    print("Deep Convolutional Generative Adversarial Network")
    print("=" * 70 + "\n")
    
    # Load configuration
    config = Config()
    
    # Override config with command line arguments if provided
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.epochs:
        config.num_epochs = args.epochs
    if args.lr:
        config.learning_rate = args.lr
    if args.latent_dim:
        config.latent_dim = args.latent_dim
    
    # Print configuration
    config.print_config()
    print()
    
    # Create directories
    create_directories(config)
    print()
    
    # Load dataset
    print("Loading dataset...")
    print("-" * 70)
    dataloader = get_data_loader(
        dataset_path=config.dataset_path,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers
    )
    
    if dataloader is None:
        print("\n" + "=" * 70)
        print("ERROR: Could not load dataset!")
        print("=" * 70)
        print("\nPlease follow these steps:")
        print("1. Download the CelebA dataset from:")
        print("   https://www.kaggle.com/datasets/jessicali9530/celeba-dataset")
        print("2. Extract the dataset")
        print("3. Place images in one of these locations:")
        print(f"   - {config.dataset_path}")
        print(f"   - {config.dataset_path}/img_align_celeba")
        print(f"   - {config.dataset_path}/celeba")
        print("\nAlternatively, update the 'dataset_path' in config.py")
        print("=" * 70)
        sys.exit(1)
    
    print(f"Dataset loaded successfully!")
    print(f"Total batches per epoch: {len(dataloader)}")
    print("-" * 70)
    print()
    
    # Initialize models
    print("Initializing models...")
    print("-" * 70)
    
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    discriminator = Discriminator(
        image_channels=config.image_channels,
        feature_map_size=config.feature_map_size_d,
        dropout_rate=config.dropout_rate
    )
    
    # Count parameters
    g_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    d_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    
    print(f"Generator parameters: {g_params:,}")
    print(f"Discriminator parameters: {d_params:,}")
    print(f"Total parameters: {g_params + d_params:,}")
    print("-" * 70)
    print()
    
    # Save model architecture
    save_model_architecture_summary(
        generator, 
        discriminator, 
        save_path=os.path.join(config.output_dir, 'model_summary.txt')
    )
    print()
    
    # Initialize trainer
    trainer = DCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        config=config,
        dataloader=dataloader
    )
    
    # Load checkpoint if specified
    if args.resume:
        if os.path.exists(args.resume):
            trainer.load_checkpoint(args.resume)
            print()
        else:
            print(f"Warning: Checkpoint '{args.resume}' not found. Starting from scratch.")
            print()
    
    # Train the model
    print("=" * 70)
    trainer.train()
    
    # Plot training losses
    print("\nCreating loss visualizations...")
    plot_losses(
        trainer.history,
        save_path=os.path.join(config.output_dir, 'training_losses.png')
    )
    
    # Visualize training progress
    print("\nCreating training progress visualization...")
    visualize_training_progress(config.output_dir, num_epochs_to_show=8)
    
    # Evaluate model (if requested)
    if args.evaluate:
        print("\n" + "=" * 70)
        print("Starting model evaluation...")
        print("=" * 70)
        
        metrics = evaluate_model(
            generator=generator,
            real_dataloader=dataloader,
            config=config,
            num_samples=args.eval_samples
        )
        
        # Save metrics
        import json
        metrics_path = os.path.join(config.output_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"\nMetrics saved to: {metrics_path}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nOutputs saved to: {config.output_dir}")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")
    print("\nTo generate new faces, use the generate.py script:")
    print(f"  python generate.py --checkpoint {config.checkpoint_dir}/checkpoint_epoch_final.pth")
    print("=" * 70 + "\n")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train DCGAN for Human Face Generation'
    )
    
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size for training (default: from config)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs (default: from config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (default: from config)')
    parser.add_argument('--latent-dim', type=int, default=None,
                       help='Latent dimension size (default: from config)')
    
    # Checkpoint
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    # Evaluation
    parser.add_argument('--evaluate', action='store_true',
                       help='Evaluate model after training')
    parser.add_argument('--eval-samples', type=int, default=5000,
                       help='Number of samples for evaluation (default: 5000)')
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    main(args)

"""
Evaluate a trained DCGAN model
Calculates FID and Inception Score
"""

import argparse
import torch
from config import Config
from models import Generator
from utils.data_loader import get_data_loader
from utils.metrics import evaluate_model
import json
import os


def main():
    """Evaluate trained model"""
    parser = argparse.ArgumentParser(
        description='Evaluate trained DCGAN model'
    )
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num-samples', type=int, default=5000,
                       help='Number of samples for evaluation (default: 5000)')
    parser.add_argument('--output', type=str, default='./evaluation_results.json',
                       help='Output path for evaluation results')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("DCGAN MODEL EVALUATION")
    print("=" * 70)
    
    # Load config
    config = Config()
    
    # Load data
    print("\nLoading dataset...")
    dataloader = get_data_loader(
        dataset_path=config.dataset_path,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers
    )
    
    if dataloader is None:
        print("Error: Could not load dataset!")
        return
    
    # Load model
    print("\nLoading model...")
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    checkpoint = torch.load(args.checkpoint, map_location=config.device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(config.device)
    
    print(f"Checkpoint loaded from epoch: {checkpoint['epoch']}")
    
    # Evaluate
    metrics = evaluate_model(
        generator=generator,
        real_dataloader=dataloader,
        config=config,
        num_samples=args.num_samples
    )
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"\nResults saved to: {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
Test script to verify model architectures
Run this to ensure Generator and Discriminator are working correctly
"""

import torch
from models import Generator, Discriminator
from config import Config


def test_generator():
    """Test Generator network"""
    print("\n" + "=" * 70)
    print("TESTING GENERATOR")
    print("=" * 70)
    
    config = Config()
    
    # Create generator
    generator = Generator(
        latent_dim=config.latent_dim,
        feature_map_size=config.feature_map_size_g,
        image_channels=config.image_channels
    )
    
    # Test input
    batch_size = 8
    z = torch.randn(batch_size, config.latent_dim, 1, 1)
    
    print(f"\nInput shape: {z.shape}")
    print(f"Expected output: ({batch_size}, {config.image_channels}, {config.image_size}, {config.image_size})")
    
    # Forward pass
    try:
        output = generator(z)
        print(f"Actual output: {output.shape}")
        print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
        
        # Count parameters
        num_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
        print(f"Trainable parameters: {num_params:,}")
        
        print("\n✓ Generator test PASSED!")
        return True
    except Exception as e:
        print(f"\n✗ Generator test FAILED!")
        print(f"Error: {e}")
        return False


def test_discriminator():
    """Test Discriminator network"""
    print("\n" + "=" * 70)
    print("TESTING DISCRIMINATOR")
    print("=" * 70)
    
    config = Config()
    
    # Create discriminator
    discriminator = Discriminator(
        image_channels=config.image_channels,
        feature_map_size=config.feature_map_size_d,
        dropout_rate=config.dropout_rate
    )
    
    # Test input
    batch_size = 8
    images = torch.randn(batch_size, config.image_channels, config.image_size, config.image_size)
    
    print(f"\nInput shape: {images.shape}")
    print(f"Expected output: ({batch_size},)")
    
    # Forward pass
    try:
        output = discriminator(images)
        print(f"Actual output: {output.shape}")
        print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
        print(f"Sample predictions: {output[:5].detach().numpy()}")
        
        # Count parameters
        num_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
        print(f"Trainable parameters: {num_params:,}")
        
        print("\n✓ Discriminator test PASSED!")
        return True
    except Exception as e:
        print(f"\n✗ Discriminator test FAILED!")
        print(f"Error: {e}")
        return False


def test_adversarial_training_step():
    """Test a single training step"""
    print("\n" + "=" * 70)
    print("TESTING ADVERSARIAL TRAINING STEP")
    print("=" * 70)
    
    config = Config()
    
    try:
        # Create models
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
        
        # Create optimizers
        optimizer_G = torch.optim.Adam(
            generator.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2)
        )
        
        optimizer_D = torch.optim.Adam(
            discriminator.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2)
        )
        
        criterion = torch.nn.BCELoss()
        
        # Simulate training step
        batch_size = 16
        
        # Real images (random for testing)
        real_images = torch.randn(batch_size, config.image_channels, 
                                  config.image_size, config.image_size)
        
        # Labels
        real_labels = torch.ones(batch_size)
        fake_labels = torch.zeros(batch_size)
        
        # Train Discriminator
        discriminator.zero_grad()
        
        output_real = discriminator(real_images)
        loss_d_real = criterion(output_real, real_labels)
        
        z = torch.randn(batch_size, config.latent_dim, 1, 1)
        fake_images = generator(z)
        output_fake = discriminator(fake_images.detach())
        loss_d_fake = criterion(output_fake, fake_labels)
        
        loss_d = loss_d_real + loss_d_fake
        loss_d.backward()
        optimizer_D.step()
        
        # Train Generator
        generator.zero_grad()
        output_fake = discriminator(fake_images)
        loss_g = criterion(output_fake, real_labels)
        loss_g.backward()
        optimizer_G.step()
        
        print(f"\nDiscriminator loss: {loss_d.item():.4f}")
        print(f"Generator loss: {loss_g.item():.4f}")
        print(f"D(real): {output_real.mean().item():.4f}")
        print(f"D(fake): {output_fake.mean().item():.4f}")
        
        print("\n✓ Training step test PASSED!")
        return True
        
    except Exception as e:
        print(f"\n✗ Training step test FAILED!")
        print(f"Error: {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("DCGAN MODEL TESTS")
    print("=" * 70)
    
    results = []
    
    # Test Generator
    results.append(("Generator", test_generator()))
    
    # Test Discriminator
    results.append(("Discriminator", test_discriminator()))
    
    # Test training step
    results.append(("Training Step", test_adversarial_training_step()))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name:20s}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED! ✓")
        print("The models are ready for training.")
        print("=" * 70 + "\n")
    else:
        print("\n" + "=" * 70)
        print("SOME TESTS FAILED! ✗")
        print("Please check the errors above.")
        print("=" * 70 + "\n")
    
    return all_passed


if __name__ == "__main__":
    main()

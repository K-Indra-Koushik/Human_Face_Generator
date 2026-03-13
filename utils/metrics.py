"""
Evaluation metrics for DCGAN
Includes FID (Frechet Inception Distance) and Inception Score
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import inception_v3
from scipy import linalg
from tqdm import tqdm


class InceptionV3Features(nn.Module):
    """
    Pretrained InceptionV3 network for extracting features
    Used for calculating FID and Inception Score
    """
    
    def __init__(self, device='cpu'):
        super(InceptionV3Features, self).__init__()
        
        # Load pretrained Inception model
        self.inception = inception_v3(pretrained=True, transform_input=False)
        self.inception.fc = nn.Identity()  # Remove final classification layer
        self.inception.eval()
        self.inception.to(device)
        
        self.device = device
    
    def forward(self, x):
        """
        Extract features from images
        
        Args:
            x (torch.Tensor): Input images (N, 3, 299, 299)
            
        Returns:
            torch.Tensor: Features (N, 2048)
        """
        # Resize to 299x299 for Inception
        if x.shape[-1] != 299:
            x = nn.functional.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
        
        with torch.no_grad():
            features = self.inception(x)
        
        return features


def calculate_fid_score(real_images, fake_images, batch_size=50, device='cpu'):
    """
    Calculate Frechet Inception Distance (FID) between real and generated images
    
    Lower FID = better quality and diversity of generated images
    
    Args:
        real_images (torch.Tensor): Real images (N, C, H, W) in range [-1, 1]
        fake_images (torch.Tensor): Generated images (N, C, H, W) in range [-1, 1]
        batch_size (int): Batch size for feature extraction
        device (str or torch.device): Device to use
        
    Returns:
        float: FID score
    """
    print("Calculating FID score...")
    
    # Denormalize from [-1, 1] to [0, 1]
    real_images = (real_images + 1) / 2
    fake_images = (fake_images + 1) / 2
    
    # Initialize feature extractor
    feature_extractor = InceptionV3Features(device=device)
    
    # Extract features for real images
    real_features = extract_features(real_images, feature_extractor, batch_size, device)
    
    # Extract features for fake images
    fake_features = extract_features(fake_images, feature_extractor, batch_size, device)
    
    # Calculate statistics
    mu_real = np.mean(real_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    
    mu_fake = np.mean(fake_features, axis=0)
    sigma_fake = np.cov(fake_features, rowvar=False)
    
    # Calculate FID
    fid = calculate_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
    
    print(f"FID Score: {fid:.2f}")
    return fid


def extract_features(images, feature_extractor, batch_size, device):
    """
    Extract Inception features from a batch of images
    
    Args:
        images (torch.Tensor): Images tensor
        feature_extractor: Feature extraction model
        batch_size (int): Batch size
        device: Device to use
        
    Returns:
        np.ndarray: Extracted features
    """
    dataset = TensorDataset(images)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    features_list = []
    
    for (batch,) in tqdm(dataloader, desc="Extracting features"):
        batch = batch.to(device)
        features = feature_extractor(batch)
        features_list.append(features.cpu().numpy())
    
    features = np.concatenate(features_list, axis=0)
    return features


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Calculate Frechet distance between two multivariate Gaussians
    
    Args:
        mu1, mu2: Mean vectors
        sigma1, sigma2: Covariance matrices
        eps: Small value for numerical stability
        
    Returns:
        float: Frechet distance
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f'Imaginary component {m}')
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    return fid


def calculate_inception_score(fake_images, batch_size=32, splits=10, device='cpu'):
    """
    Calculate Inception Score for generated images
    
    Higher IS = better quality and diversity
    
    Args:
        fake_images (torch.Tensor): Generated images (N, C, H, W) in range [-1, 1]
        batch_size (int): Batch size for evaluation
        splits (int): Number of splits for computing mean and std
        device (str or torch.device): Device to use
        
    Returns:
        tuple: Mean and std of Inception Score
    """
    print("Calculating Inception Score...")
    
    # Denormalize from [-1, 1] to [0, 1]
    fake_images = (fake_images + 1) / 2
    
    # Load Inception model
    inception_model = inception_v3(pretrained=True, transform_input=False)
    inception_model.eval()
    inception_model.to(device)
    
    # Get predictions
    dataset = TensorDataset(fake_images)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    preds = []
    for (batch,) in tqdm(dataloader, desc="Computing predictions"):
        batch = batch.to(device)
        
        # Resize to 299x299
        if batch.shape[-1] != 299:
            batch = nn.functional.interpolate(batch, size=(299, 299), 
                                             mode='bilinear', align_corners=False)
        
        with torch.no_grad():
            pred = inception_model(batch)
            pred = nn.functional.softmax(pred, dim=1)
        
        preds.append(pred.cpu().numpy())
    
    preds = np.concatenate(preds, axis=0)
    
    # Calculate Inception Score
    split_scores = []
    split_size = preds.shape[0] // splits
    
    for k in range(splits):
        part = preds[k * split_size: (k + 1) * split_size, :]
        
        # p(y)
        py = np.mean(part, axis=0)
        
        # KL divergence
        scores = []
        for i in range(part.shape[0]):
            pyx = part[i, :]
            scores.append(entropy(pyx, py))
        
        split_scores.append(np.exp(np.mean(scores)))
    
    inception_mean = np.mean(split_scores)
    inception_std = np.std(split_scores)
    
    print(f"Inception Score: {inception_mean:.2f} ± {inception_std:.2f}")
    
    return inception_mean, inception_std


def entropy(p, q):
    """
    Calculate KL divergence between two distributions
    
    Args:
        p, q: Probability distributions
        
    Returns:
        float: KL divergence
    """
    return np.sum(p * np.log(p / q + 1e-8))


def evaluate_model(generator, real_dataloader, config, num_samples=5000):
    """
    Comprehensive model evaluation
    
    Args:
        generator: Trained generator model
        real_dataloader: DataLoader for real images
        config: Configuration object
        num_samples (int): Number of samples for evaluation
        
    Returns:
        dict: Evaluation metrics
    """
    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    
    generator.eval()
    device = config.device
    
    # Generate fake images
    print(f"\nGenerating {num_samples} fake images...")
    fake_images_list = []
    num_batches = (num_samples + config.batch_size - 1) // config.batch_size
    
    for _ in tqdm(range(num_batches), desc="Generating"):
        z = torch.randn(config.batch_size, config.latent_dim, 1, 1, device=device)
        with torch.no_grad():
            fake_batch = generator(z)
        fake_images_list.append(fake_batch.cpu())
    
    fake_images = torch.cat(fake_images_list, dim=0)[:num_samples]
    
    # Collect real images
    print(f"\nCollecting {num_samples} real images...")
    real_images_list = []
    for images, _ in tqdm(real_dataloader, desc="Loading real images"):
        real_images_list.append(images)
        if len(torch.cat(real_images_list, dim=0)) >= num_samples:
            break
    
    real_images = torch.cat(real_images_list, dim=0)[:num_samples]
    
    # Calculate metrics
    metrics = {}
    
    try:
        fid = calculate_fid_score(
            real_images, fake_images,
            batch_size=config.fid_batch_size,
            device=device
        )
        metrics['fid'] = fid
    except Exception as e:
        print(f"Error calculating FID: {e}")
        metrics['fid'] = None
    
    try:
        is_mean, is_std = calculate_inception_score(
            fake_images,
            batch_size=config.inception_batch_size,
            device=device
        )
        metrics['inception_score_mean'] = is_mean
        metrics['inception_score_std'] = is_std
    except Exception as e:
        print(f"Error calculating Inception Score: {e}")
        metrics['inception_score_mean'] = None
        metrics['inception_score_std'] = None
    
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    for key, value in metrics.items():
        if value is not None:
            if 'std' in key:
                continue
            if 'inception_score_mean' in key:
                print(f"{key}: {value:.2f} ± {metrics['inception_score_std']:.2f}")
            else:
                print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: N/A")
    print("=" * 70)
    
    return metrics

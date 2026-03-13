"""
Data loading and preprocessing utilities for CelebA dataset
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image


def get_celeba_transforms(image_size=64):
    """
    Get transformation pipeline for CelebA dataset
    
    Args:
        image_size (int): Target size for images
        
    Returns:
        torchvision.transforms.Compose: Composed transformations
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], 
                           std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
    ])


def get_data_loader(dataset_path, batch_size=128, image_size=64, num_workers=4):
    """
    Create data loader for face dataset
    
    Args:
        dataset_path (str): Path to dataset directory
        batch_size (int): Batch size for training
        image_size (int): Size to resize images to
        num_workers (int): Number of worker processes for data loading
        
    Returns:
        DataLoader: PyTorch DataLoader object
    """
    # Define transformations
    transform = get_celeba_transforms(image_size)
    
    # Check if dataset path exists
    if not os.path.exists(dataset_path):
        print(f"Warning: Dataset path {dataset_path} does not exist!")
        print("Please download the CelebA dataset and place it in the dataset folder.")
        print("\nTo download CelebA dataset:")
        print("1. Visit: https://www.kaggle.com/datasets/jessicali9530/celeba-dataset")
        print("2. Download and extract to './dataset' folder")
        print("3. Ensure images are in './dataset/img_align_celeba' or './dataset/celeba'")
        
        # Return None to indicate dataset not found
        return None
    
    # Try different common CelebA folder structures
    possible_paths = [
        dataset_path,
        os.path.join(dataset_path, 'img_align_celeba'),
        os.path.join(dataset_path, 'celeba'),
        os.path.join(dataset_path, 'images'),
    ]
    
    dataset = None
    for path in possible_paths:
        if os.path.exists(path):
            try:
                dataset = datasets.ImageFolder(
                    root=path,
                    transform=transform
                )
                print(f"Dataset loaded from: {path}")
                print(f"Number of images: {len(dataset)}")
                break
            except:
                # Try loading as a folder of images directly
                try:
                    dataset = ImageDataset(path, transform)
                    print(f"Dataset loaded from: {path}")
                    print(f"Number of images: {len(dataset)}")
                    break
                except:
                    continue
    
    if dataset is None:
        print("Could not load dataset from any common path structure.")
        return None
    
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch
    )
    
    return dataloader


class ImageDataset(torch.utils.data.Dataset):
    """
    Custom Dataset class for loading images from a folder
    """
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Directory with all the images
            transform (callable, optional): Optional transform to be applied on images
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Get all image files
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        self.image_files = []
        
        for file in os.listdir(root_dir):
            if any(file.lower().endswith(ext) for ext in valid_extensions):
                self.image_files.append(os.path.join(root_dir, file))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {root_dir}")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, 0  # Return dummy label for compatibility


def denormalize(tensor):
    """
    Denormalize tensor from [-1, 1] to [0, 1]
    
    Args:
        tensor (torch.Tensor): Normalized tensor
        
    Returns:
        torch.Tensor: Denormalized tensor
    """
    return (tensor + 1) / 2


def save_sample_images(dataloader, num_samples=5, save_path='./sample_real_images.png'):
    """
    Save sample real images from the dataset
    
    Args:
        dataloader (DataLoader): DataLoader object
        num_samples (int): Number of sample images to save
        save_path (str): Path to save the image
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Get a batch
    images, _ = next(iter(dataloader))
    images = images[:num_samples]
    
    # Denormalize
    images = denormalize(images)
    
    # Plot
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    for idx, ax in enumerate(axes):
        img = images[idx].permute(1, 2, 0).cpu().numpy()
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Sample images saved to {save_path}")

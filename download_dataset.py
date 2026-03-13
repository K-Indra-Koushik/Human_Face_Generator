"""
Download CelebA Dataset from Kaggle

This script helps download the CelebA dataset using the Kaggle API.
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

def check_kaggle_api():
    """Check if kaggle API is installed and configured."""
    try:
        import kaggle
        print("✓ Kaggle API is installed")
        return True
    except ImportError:
        print("✗ Kaggle API is not installed")
        return False

def install_kaggle_api():
    """Install the Kaggle API."""
    print("\nInstalling Kaggle API...")
    os.system("pip install kaggle")
    print("✓ Kaggle API installed")

def check_kaggle_credentials():
    """Check if Kaggle credentials exist."""
    kaggle_json_path = Path.home() / '.kaggle' / 'kaggle.json'
    if kaggle_json_path.exists():
        print(f"✓ Kaggle credentials found at: {kaggle_json_path}")
        return True
    else:
        print(f"✗ Kaggle credentials not found")
        return False

def setup_kaggle_credentials():
    """Guide user to set up Kaggle credentials."""
    print("\n" + "="*70)
    print("SETUP KAGGLE API CREDENTIALS")
    print("="*70)
    print("\nFollow these steps:")
    print("\n1. Go to: https://www.kaggle.com/")
    print("2. Log in (or create an account if you don't have one)")
    print("3. Click on your profile picture (top right)")
    print("4. Select 'Settings'")
    print("5. Scroll to 'API' section")
    print("6. Click 'Create New Token'")
    print("7. This will download 'kaggle.json' file")
    print(f"\n8. Place 'kaggle.json' in: {Path.home() / '.kaggle' / 'kaggle.json'}")
    print("   (Create the .kaggle folder if it doesn't exist)")
    print("\nOn Windows, run this command to create the folder:")
    print(f"   mkdir {Path.home() / '.kaggle'}")
    print("\nThen move the downloaded kaggle.json file there.")
    print("="*70)

def download_dataset():
    """Download CelebA dataset from Kaggle."""
    print("\n" + "="*70)
    print("DOWNLOADING CELEBA DATASET")
    print("="*70)
    print("\nDataset: CelebA (Celebrity Faces)")
    print("Source: Kaggle - jessicali9530/celeba-dataset")
    print("Size: ~1.3 GB")
    print("\nThis will take several minutes depending on your internet speed...")
    print("="*70 + "\n")
    
    try:
        import kaggle
        
        # Create dataset directory
        dataset_dir = Path("./dataset")
        dataset_dir.mkdir(exist_ok=True)
        
        # Download dataset
        print("Downloading...")
        kaggle.api.dataset_download_files(
            'jessicali9530/celeba-dataset',
            path=str(dataset_dir),
            unzip=False
        )
        
        print("✓ Download complete!")
        return True
        
    except Exception as e:
        print(f"✗ Error downloading dataset: {e}")
        return False

def extract_dataset():
    """Extract the downloaded dataset."""
    print("\n" + "="*70)
    print("EXTRACTING DATASET")
    print("="*70)
    
    dataset_dir = Path("./dataset")
    zip_files = list(dataset_dir.glob("*.zip"))
    
    if not zip_files:
        print("✗ No ZIP file found in dataset directory")
        return False
    
    zip_file = zip_files[0]
    print(f"\nExtracting: {zip_file.name}")
    print("This may take several minutes...")
    
    try:
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(dataset_dir)
        
        print("✓ Extraction complete!")
        
        # Clean up zip file
        print("\nCleaning up ZIP file...")
        zip_file.unlink()
        print("✓ ZIP file removed")
        
        return True
        
    except Exception as e:
        print(f"✗ Error extracting dataset: {e}")
        return False

def organize_dataset():
    """Organize dataset into the correct structure."""
    print("\n" + "="*70)
    print("ORGANIZING DATASET")
    print("="*70)
    
    dataset_dir = Path("./dataset")
    
    # Check for img_align_celeba folder
    celeba_folder = dataset_dir / "img_align_celeba"
    
    if celeba_folder.exists():
        image_count = len(list(celeba_folder.glob("*.jpg")))
        print(f"\n✓ Found img_align_celeba folder with {image_count:,} images")
        print(f"✓ Dataset is properly organized at: {celeba_folder}")
        return True
    
    # Check if images are in a celeba subfolder
    celeba_alt = dataset_dir / "celeba"
    if celeba_alt.exists():
        image_count = len(list(celeba_alt.glob("*.jpg")))
        print(f"\n✓ Found celeba folder with {image_count:,} images")
        print(f"✓ Dataset is properly organized at: {celeba_alt}")
        return True
    
    # Check if images are directly in dataset folder
    images = list(dataset_dir.glob("*.jpg"))
    if images:
        print(f"\n✓ Found {len(images):,} images directly in dataset folder")
        print(f"✓ Dataset is ready at: {dataset_dir}")
        return True
    
    print("\n✗ Could not find images in expected locations")
    print("Please check the dataset directory structure.")
    return False

def verify_dataset():
    """Verify that dataset is ready for training."""
    print("\n" + "="*70)
    print("VERIFYING DATASET")
    print("="*70)
    
    try:
        from utils.data_loader import get_data_loader
        from config import Config
        
        config = Config()
        loader = get_data_loader(config.dataset_path, config.batch_size, config.image_size)
        
        if loader:
            print("\n✓ Dataset loaded successfully!")
            print(f"✓ Batch size: {config.batch_size}")
            print(f"✓ Image size: {config.image_size}x{config.image_size}")
            print("\n" + "="*70)
            print("READY TO TRAIN!")
            print("="*70)
            print("\nRun this command to start training:")
            print("  python train.py")
            return True
        else:
            print("\n✗ Could not load dataset")
            return False
            
    except Exception as e:
        print(f"\n✗ Error verifying dataset: {e}")
        return False

def main():
    """Main download workflow."""
    print("\n" + "="*70)
    print("CELEBA DATASET DOWNLOADER")
    print("="*70)
    
    # Step 1: Check Kaggle API
    if not check_kaggle_api():
        print("\nStep 1: Installing Kaggle API...")
        install_kaggle_api()
    
    # Step 2: Check credentials
    if not check_kaggle_credentials():
        setup_kaggle_credentials()
        print("\n" + "="*70)
        print("After setting up credentials, run this script again:")
        print("  python download_dataset.py")
        print("="*70)
        return
    
    # Step 3: Download dataset
    if not download_dataset():
        print("\n✗ Download failed. Please check your internet connection and try again.")
        return
    
    # Step 4: Extract dataset
    if not extract_dataset():
        print("\n✗ Extraction failed. You may need to extract manually.")
        return
    
    # Step 5: Organize dataset
    if not organize_dataset():
        print("\n✗ Dataset organization failed.")
        return
    
    # Step 6: Verify dataset
    verify_dataset()

if __name__ == "__main__":
    main()

# Human Face Generation using DCGAN

A complete deep learning project that generates realistic human face images using **Deep Convolutional Generative Adversarial Networks (DCGAN)**.

## 📋 Project Overview

This project implements a DCGAN architecture to generate synthetic human faces. The system consists of two competing neural networks:

- **Generator**: Creates synthetic face images from random noise
- **Discriminator**: Distinguishes between real and generated images

Through adversarial training, both networks improve until the generator produces highly realistic human faces.

## 🎯 Features

- Complete DCGAN implementation in PyTorch
- Flexible configuration system
- Comprehensive training pipeline with checkpointing
- Real-time training visualization
- Multiple evaluation metrics (FID, Inception Score)
- Face generation and interpolation tools
- Detailed logging and progress tracking

## 🛠️ Technology Stack

- **Language**: Python 3.8+
- **Framework**: PyTorch
- **Libraries**: NumPy, OpenCV, Matplotlib, Pandas, torchvision, PIL
- **Visualization**: Matplotlib, TensorBoard (optional)

## 📁 Project Structure

```
Human_Face_Generater/
├── models/
│   ├── __init__.py
│   ├── generator.py          # Generator network
│   └── discriminator.py      # Discriminator network
├── utils/
│   ├── __init__.py
│   ├── data_loader.py        # Data loading utilities
│   ├── trainer.py            # Training pipeline
│   ├── visualization.py      # Visualization tools
│   └── metrics.py            # Evaluation metrics
├── dataset/                   # Place CelebA dataset here
├── checkpoints/               # Saved model checkpoints
├── outputs/                   # Generated images and plots
├── logs/                      # Training logs
├── config.py                  # Configuration settings
├── train.py                   # Main training script
├── generate.py                # Face generation script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM
- 10GB+ free disk space

### Installation

1. **Clone or download the project**

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Download the CelebA Dataset**

Download from one of these sources:
- [Kaggle CelebA Dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
- [Official CelebA Website](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

4. **Prepare the dataset**

Extract the dataset and place images in one of these locations:
- `./dataset/`
- `./dataset/img_align_celeba/`
- `./dataset/celeba/`

## 📚 Usage

### Training the Model

**Basic training:**
```bash
python train.py
```

**Custom training parameters:**
```bash
python train.py --batch-size 128 --epochs 50 --lr 0.0002
```

**Resume from checkpoint:**
```bash
python train.py --resume ./checkpoints/checkpoint_epoch_20.pth
```

**Train with evaluation:**
```bash
python train.py --evaluate --eval-samples 5000
```

### Generating Faces

**Generate 64 random faces:**
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth
```

**Generate custom number of faces:**
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth --num-images 100 --output ./my_faces.png
```

**Generate face interpolation:**
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth --interpolate --num-steps 10
```

## ⚙️ Configuration

Edit `config.py` to customize:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_size` | 64 | Size of generated images |
| `latent_dim` | 100 | Dimension of noise vector |
| `batch_size` | 128 | Training batch size |
| `num_epochs` | 50 | Number of training epochs |
| `learning_rate` | 0.0002 | Learning rate for optimizers |
| `beta1` | 0.5 | Adam optimizer beta1 |
| `feature_map_size_g` | 64 | Generator feature map size |
| `feature_map_size_d` | 64 | Discriminator feature map size |

## 🏗️ Model Architecture

### Generator

```
Input: Random noise (100,)
↓
Dense + Reshape → (512, 4, 4)
↓
ConvTranspose2d → BatchNorm → ReLU → (256, 8, 8)
↓
ConvTranspose2d → BatchNorm → ReLU → (128, 16, 16)
↓
ConvTranspose2d → BatchNorm → ReLU → (64, 32, 32)
↓
ConvTranspose2d → Tanh → (3, 64, 64)
↓
Output: RGB Image
```

### Discriminator

```
Input: RGB Image (3, 64, 64)
↓
Conv2d → LeakyReLU → Dropout → (64, 32, 32)
↓
Conv2d → BatchNorm → LeakyReLU → Dropout → (128, 16, 16)
↓
Conv2d → BatchNorm → LeakyReLU → Dropout → (256, 8, 8)
↓
Conv2d → BatchNorm → LeakyReLU → Dropout → (512, 4, 4)
↓
Conv2d → Sigmoid → (1,)
↓
Output: Real/Fake probability
```

## 📊 Evaluation Metrics

The project includes two standard GAN evaluation metrics:

1. **Fréchet Inception Distance (FID)**
   - Measures quality and diversity of generated images
   - Lower is better
   - Typical range: 10-100

2. **Inception Score (IS)**
   - Measures both quality and diversity
   - Higher is better
   - Typical range: 2-10

## 📈 Training Tips

1. **Monitor loss curves**: Both generator and discriminator losses should stabilize
2. **Check generated samples**: Visual quality improves gradually over epochs
3. **GPU usage**: Training on GPU is highly recommended (50-100x faster)
4. **Training time**: Expect 2-4 hours on modern GPU for 50 epochs
5. **Checkpoint frequency**: Save checkpoints every 5 epochs for safety

## 🎨 Sample Results

After training, you'll find:
- Generated face samples in `./outputs/`
- Training loss curves in `./outputs/training_losses.png`
- Training progress visualization in `./outputs/training_progress.png`
- Model checkpoints in `./checkpoints/`

## 🔧 Troubleshooting

**Problem**: Out of memory error
- **Solution**: Reduce `batch_size` in config.py (try 64 or 32)

**Problem**: Dataset not loading
- **Solution**: Check dataset path and folder structure

**Problem**: Poor quality faces
- **Solution**: Train for more epochs (try 75-100 epochs)

**Problem**: Mode collapse (all faces look similar)
- **Solution**: Adjust learning rate, add noise to discriminator inputs

## 📄 License

This project is for educational purposes. Please respect the CelebA dataset license terms.

## 🙏 Acknowledgments

- CelebA Dataset creators
- DCGAN paper authors (Radford et al., 2015)
- PyTorch team

## 📖 References

1. Radford, A., Metz, L., & Chintala, S. (2015). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks. arXiv:1511.06434
2. Goodfellow, I. J., et al. (2014). Generative Adversarial Networks. arXiv:1406.2661

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 📧 Contact

For questions or issues, please open an issue on the project repository.

---

**Happy Face Generating! 🎭**

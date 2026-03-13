# Quick Start Guide - DCGAN Face Generation

This guide will help you get started with training and generating faces in **under 10 minutes**!

## ⚡ Quick Setup (5 minutes)

### Step 1: Install Dependencies

**Windows:**
```bash
pip install -r requirements.txt
```

**Linux/Mac:**
```bash
pip3 install -r requirements.txt
```

Or use the setup script:
```bash
# Windows
setup.bat

# Linux/Mac
chmod +x setup.sh
./setup.sh
```

### Step 2: Download Dataset

1. Visit: https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
2. Download the dataset (1.3 GB)
3. Extract to `./dataset/img_align_celeba/`

📖 Detailed instructions: See [DATASET_INSTRUCTIONS.md](DATASET_INSTRUCTIONS.md)

### Step 3: Verify Setup

```bash
python test_models.py
```

You should see: **"ALL TESTS PASSED! ✓"**

## 🚀 Training (2 minutes to start)

### Basic Training

```bash
python train.py
```

This will:
- Load the CelebA dataset
- Train for 50 epochs (default)
- Save checkpoints every 5 epochs
- Generate sample faces every epoch

### Custom Training

```bash
# Quick test (10 epochs)
python train.py --epochs 10 --batch-size 64

# High quality (100 epochs)
python train.py --epochs 100 --batch-size 128

# Resume from checkpoint
python train.py --resume ./checkpoints/checkpoint_epoch_20.pth
```

## 🎨 Generate Faces (1 minute)

### After Training

Generate 64 random faces:
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth
```

Generate 100 faces:
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth --num-images 100
```

Create face interpolation:
```bash
python generate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth --interpolate --num-steps 10
```

## 📊 Expected Results

### Training Time
- **GPU (NVIDIA RTX 3060)**: ~2-3 hours for 50 epochs
- **GPU (NVIDIA GTX 1080)**: ~4-5 hours for 50 epochs  
- **CPU**: Not recommended (50+ hours)

### Output Files

After training, you'll find:

```
outputs/
├── epoch_1.png          # Generated faces after epoch 1
├── epoch_5.png          # Generated faces after epoch 5
├── ...
├── epoch_50.png         # Generated faces after epoch 50
├── training_losses.png  # Loss curves
└── training_progress.png # Training visualization

checkpoints/
├── checkpoint_epoch_5.pth
├── checkpoint_epoch_10.pth
└── checkpoint_epoch_final.pth
```

## 🎯 Quality Milestones

| Epoch | What to Expect |
|-------|----------------|
| 1-5   | Random blobs, basic shapes |
| 10-15 | Vague face-like structures |
| 20-30 | Recognizable faces, some blur |
| 40-50 | Clear, realistic faces |
| 75+   | High quality, diverse faces |

## 🔧 Common Issues

### Issue: "No module named 'torch'"
```bash
pip install torch torchvision
```

### Issue: "CUDA out of memory"
Edit `config.py`:
```python
batch_size = 64  # or 32
```

### Issue: "Dataset not found"
Check:
- Dataset is in `./dataset/img_align_celeba/`
- Images are `.jpg` files
- See DATASET_INSTRUCTIONS.md

## 📈 Monitoring Training

Watch the console output:
```
Epoch [10/50] G_loss: 2.1234, D_loss: 0.6789
```

**Good signs:**
- ✓ Both losses stabilize (not increasing)
- ✓ D_loss between 0.3 and 0.8
- ✓ G_loss decreasing over time

**Bad signs:**
- ✗ D_loss near 0 (discriminator too strong)
- ✗ G_loss exploding (>10)
- ✗ Generated images all look the same (mode collapse)

## 🎓 Next Steps

1. **Experiment with hyperparameters** (edit `config.py`)
2. **Train for more epochs** for better quality
3. **Evaluate your model**: 
   ```bash
   python evaluate.py --checkpoint ./checkpoints/checkpoint_epoch_final.pth
   ```
4. **Try different datasets** (see DATASET_INSTRUCTIONS.md)

## 💡 Pro Tips

1. **Use a GPU** - Training on CPU is extremely slow
2. **Start small** - Test with 10 epochs first
3. **Monitor visually** - Check generated samples regularly
4. **Save checkpoints** - Don't lose progress!
5. **Be patient** - Good results take 30+ epochs

## 📚 Learn More

- [README.md](README.md) - Full documentation
- [DATASET_INSTRUCTIONS.md](DATASET_INSTRUCTIONS.md) - Dataset setup
- `config.py` - All configuration options

## 🆘 Need Help?

1. Run tests: `python test_models.py`
2. Check README.md troubleshooting section
3. Review error messages carefully
4. Open an issue on the repository

---

**Ready? Let's generate some faces! 🎭**

```bash
python train.py
```

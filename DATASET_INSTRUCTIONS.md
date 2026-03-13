# Dataset Instructions for DCGAN Face Generation

## CelebA Dataset Setup

This project requires the **CelebA (Celebrity Faces Attributes) Dataset** for training.

### Option 1: Download from Kaggle (Recommended)

1. **Create a Kaggle account** (if you don't have one)
   - Visit: https://www.kaggle.com/

2. **Download the dataset**
   - Go to: https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
   - Click "Download" button
   - You'll get a file: `archive.zip` or `celeba-dataset.zip`

3. **Extract the dataset**
   - Extract the downloaded ZIP file
   - You should see a folder named `img_align_celeba` containing ~202,599 face images

4. **Place in project directory**
   
   Choose one of these folder structures:
   
   **Option A** (Recommended):
   ```
   Human_Face_Generater/
   └── dataset/
       └── img_align_celeba/
           ├── 000001.jpg
           ├── 000002.jpg
           └── ... (all images)
   ```
   
   **Option B**:
   ```
   Human_Face_Generater/
   └── dataset/
       └── celeba/
           ├── 000001.jpg
           ├── 000002.jpg
           └── ... (all images)
   ```
   
   **Option C** (Direct):
   ```
   Human_Face_Generater/
   └── dataset/
       ├── 000001.jpg
       ├── 000002.jpg
       └── ... (all images)
   ```

### Option 2: Download from Official Source

1. **Visit the official CelebA page**
   - URL: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

2. **Download "Align&Cropped Images"**
   - File: `img_align_celeba.zip` (1.3 GB)

3. **Follow the same extraction and placement steps as Option 1**

### Option 3: Use Google Drive

1. **Access Google Drive link**
   - Drive ID: 0B7EVK8r0v71pZjFTYXZWM3FlRnM

2. **Download and extract**

3. **Place in project following the structure above**

## Verifying Dataset Setup

After placing the dataset, run this command to verify:

```bash
python -c "from utils.data_loader import get_data_loader; from config import Config; config = Config(); loader = get_data_loader(config.dataset_path, config.batch_size, config.image_size); print('Dataset loaded successfully!' if loader else 'Dataset not found')"
```

Or simply start training and it will tell you if the dataset is found:

```bash
python train.py
```

## Dataset Information

- **Number of images**: 202,599
- **Image format**: JPG
- **Original size**: 178 x 218 pixels
- **Preprocessed size**: 64 x 64 (resized during loading)
- **Type**: Aligned and cropped celebrity faces
- **Total size**: ~1.3 GB

## Troubleshooting

### Issue: "Dataset path does not exist"
**Solution**: Make sure you've created the `dataset` folder and placed images inside it.

### Issue: "No images found"
**Solution**: Check that:
- Images are in `.jpg` format
- Images are directly in one of the supported folder structures
- You've extracted the ZIP file completely

### Issue: "Could not load dataset"
**Solution**: 
- Verify folder structure matches one of the options above
- Check file permissions
- Ensure images are not corrupted

### Issue: Using a different dataset
**Solution**: 
- Place your face images in the `dataset` folder
- Images should be in JPG/PNG format
- Preferably use aligned/cropped face images
- Update `dataset_path` in `config.py` if needed

## Alternative Datasets

If you want to use a different face dataset:

1. **FFHQ (Flickr-Faces-HQ)**
   - Higher quality: 1024x1024
   - 70,000 images
   - Download: https://github.com/NVlabs/ffhq-dataset

2. **UTKFace**
   - 20,000+ face images
   - Diverse age, gender, ethnicity
   - Download: https://susanqq.github.io/UTKFace/

3. **Custom Dataset**
   - Use your own face images
   - Recommended: at least 10,000 images
   - Images should be aligned and cropped

## Dataset Preprocessing

The project automatically applies:
- Resize to 64x64 pixels
- Center crop
- Normalization to [-1, 1] range
- Random shuffling

No manual preprocessing needed!

## Need Help?

If you have issues with the dataset:
1. Check the folder structure carefully
2. Verify image format (JPG/PNG)
3. Ensure sufficient disk space (~2 GB free)
4. Check file permissions
5. Open an issue on the project repository

---

**Happy Training! 🚀**

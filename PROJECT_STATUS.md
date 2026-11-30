# Flower Disease Classification - 2000 Augmented Images

## Project Status
**Dataset Creation**: COMPLETE ✓
- Total Images: 2000 (1000 Diseased + 1000 Healthy)
- Augmentation Methods: Rotation, Brightness, Contrast, Blur, Scale, HSV shifts, Flips
- Preprocessing: Masking + Bilateral Filtering for Noise Removal
- Image Size: 480x480 (resized to 224x224 for models)

**Model Training**: IN PROGRESS...
- CustomCNN: Training (30 epochs)
- MobileNetV2: Training (30 epochs)
- EfficientNetB0: Training (30 epochs)

## Pipeline Steps Completed

### 1. Data Augmentation (create_dataset.py)
✓ Loaded ALL 126 diseased + 195 healthy images from Euphorbia_Dataset
✓ Applied 19+ augmentation techniques per image
✓ Generated 2000 total images (masking applied to each)

### 2. Image Masking
✓ HSV-based color segmentation for pink/red flowers
✓ Morphological operations for mask refinement
✓ Bilateral filtering for noise removal
✓ Applied to all augmented images

### 3. Model Training (train.py)
Currently training:
1. **CustomCNN** - 4 Conv layers with BatchNorm + Dropout
2. **MobileNetV2** - Lightweight transfer learning (ImageNet weights)
3. **EfficientNetB0** - Efficient transfer learning (ImageNet weights)

Training Config:
- Epochs: 30 per model
- Batch Size: 16
- Optimizer: Adam (lr=0.001)
- Loss: Binary Crossentropy
- Data Split: 85/15 Train/Test
- Early Stopping: Enabled (patience=5)

### 4. Visualizations (Being Generated)
Expected outputs:
- 01_accuracy.png - Model accuracy comparison
- 02_confusion_matrices.png - Performance heatmaps
- 03_training_history.png - Loss/accuracy curves
- 04_roc_curves.png - ROC curves for all models
- 05_detailed_report.png - Comprehensive metrics

## Expected Accuracy
With 2000 augmented images and proper preprocessing, accuracy should exceed 85% across all models.

## Timeline
- Data Augmentation: ~15 minutes ✓
- Model Training: ~2-2.5 hours (in progress)
- Total: ~2.5 hours

## Files Generated
```
augmented_dataset/
  ├── Diseased/    (1000 masked images)
  └── Healthy/     (1000 masked images)

01_accuracy.png
02_confusion_matrices.png
03_training_history.png
04_roc_curves.png
05_detailed_report.png
```

---
**Last Updated**: 2026-10-25 21:51 IST
**Status**: Training in progress - Check back for complete results!

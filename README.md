# 🌸 Euphorbia milii Disease Detection

Deep-learning pipeline for classifying **Euphorbia milii** (Crown of Thorns) flower images as **Healthy** or **Diseased**. The project covers the full workflow: HEIC/JPEG image loading, HSV-based flower segmentation, noise removal, data augmentation to 2,000 images, and a comparison of three CNN architectures (CustomCNN, MobileNetV2, EfficientNetB0).

![Accuracy comparison](accuracy_comparison.png)

---

## Table of Contents

- [Results](#results)
- [Pipeline Overview](#pipeline-overview)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Models](#models)
- [Preprocessing Details](#preprocessing-details)
- [Generated Outputs](#generated-outputs)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Results

Trained on **2,000 augmented, masked images** (1,000 Healthy / 1,000 Diseased), 85/15 stratified train/test split, 30 epochs, Adam (lr = 0.001), batch size 16, early stopping (patience 5). Pass threshold: ≥ 85 % accuracy.

| Model | Accuracy | Precision | Recall | F1-Score | Status |
|---|---:|---:|---:|---:|:---:|
| **MobileNetV2** (ImageNet transfer) | **86.15 %** | 88.12 % | 83.57 % | 0.8578 | ✅ PASS |
| CustomCNN (4× Conv + BN + Dropout) | 73.00 % | 69.60 % | 81.69 % | 0.7516 | ❌ |
| EfficientNetB0 (ImageNet transfer) | 50.00 % | 50.00 % | 100.00 % | 0.6667 | ❌ |

**Takeaways**

- **MobileNetV2** is the recommended model — best accuracy, balanced precision/recall, and small enough (~13 MB) for mobile/edge deployment.
- **CustomCNN** underfits on this dataset size; it is useful only as a baseline.
- **EfficientNetB0** collapsed to predicting a single class (recall 100 %, precision 50 %). This is a known failure mode when the frozen EfficientNet base is fed `[0, 1]`-normalised inputs instead of the raw `[0, 255]` range it expects, or when the base is frozen with too low a learning rate for the head. See [Troubleshooting](#troubleshooting).

| Confusion matrices | Training history |
|---|---|
| ![](confusion_matrices.png) | ![](training_history.png) |

---

## Pipeline Overview

```
Raw images (HEIC / JPG / PNG …)   Euphorbia_Dataset/{Diseased,Healthy}
            │
            ▼
   Load + convert to RGB           (Pillow + pillow-heif)
            │
            ▼
   Resize → HSV mask               isolate red/pink flower regions
            │
            ▼
   Bilateral filter + morphology   remove noise, fill holes
            │
            ▼
   Augmentation (×~8 per image)    rotation, flips, brightness, contrast,
            │                       blur, scale, HSV shift → 2,000 images
            ▼
   augmented_dataset/{Diseased,Healthy}
            │
            ▼
   Train CustomCNN / MobileNetV2 / EfficientNetB0  (224×224 input)
            │
            ▼
   Evaluate + plot                 accuracy, confusion matrices, ROC, history
```

---

## Project Structure

```
.
├── Pbl.ipynb                          # Jupyter notebook: preprocessing walkthrough + visualisation
│
│  ── Preprocessing ──────────────────────────────────────────────────────────
├── data_preprocessing.py              # FlowerImageProcessor: load, HSV mask, denoise, tile (256×256)
│
│  ── Dataset creation / augmentation ─────────────────────────────────────────
├── create_dataset.py                  # Build the 2,000-image masked dataset from raw images (used for results)
├── fast_augment.py                    # Faster OpenCV-only augmentation variant
├── augment_dataset.py                 # Albumentations-based augmentation variant
│
│  ── Training ─────────────────────────────────────────────────────────────────
├── train.py                           # Main trainer: CustomCNN + MobileNetV2 + EfficientNetB0 on augmented_dataset/
├── train_augmented.py                 # Earlier trainer variant on augmented data
├── train_models.py                    # Earlier multi-model experiment
├── quick_train.py                     # Fast smoke-test trainer (small CNN)
├── updated_flower_disease_detection.py# Single-file end-to-end pipeline (preprocess → tiles → train → compare)
│
│  ── Visualisation / reporting ────────────────────────────────────────────────
├── visualization_2000_images.py       # Final result charts from the 2,000-image run
├── visualization_complete.py          # Accuracy / CM / ROC plots
├── visualization_jupyter.py           # Same plots, notebook-friendly
├── advanced_visualizations.py         # Extra model-comparison plots
│
│  ── Outputs (committed) ──────────────────────────────────────────────────────
├── accuracy_comparison.png
├── confusion_matrices.png
├── training_history.png
│
│  ── Docs ─────────────────────────────────────────────────────────────────────
├── ANALYSIS_REPORT.md                 # Dataset + preprocessing analysis
├── MODEL_COMPARISON_SUMMARY.md        # Architecture details for the three models
├── COMPLETE_GUIDE.md                  # Step-by-step walkthrough
├── QUICK_REFERENCE.md                 # Command cheat-sheet
├── PROJECT_STATUS.md                  # Status log
│
├── requirements.txt
└── .gitignore
```

> **Not in the repo:** `augmented_dataset/` (~2,840 images, ~117 MB) and the raw `Euphorbia_Dataset/` are git-ignored. Regenerate `augmented_dataset/` with `create_dataset.py` (see below).

---

## Getting Started

### Prerequisites

- Python 3.9 – 3.11 (TensorFlow 2.14+)
- A GPU is optional but strongly recommended for training (~2–2.5 h for all three models on CPU)

### Installation

```bash
git clone https://github.com/Tanmayman0896/Euporbia--mili-disease-detection.git
cd Euporbia--mili-disease-detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`augment_dataset.py` additionally needs `pip install albumentations` (the other augmenters are OpenCV-only).

### Dataset layout

Place the raw images in a folder with two class sub-directories. Any of `.heic .heif .jpg .jpeg .png .bmp .tif .tiff .webp` are accepted — iPhone HEIC photos work out of the box via `pillow-heif`.

```
Euphorbia_Dataset/
├── Diseased/     # 126 raw images in the original run
└── Healthy/      # 195 raw images in the original run
```

---

## Usage

> ⚠️ The scripts currently use **hard-coded absolute paths** in their `if __name__ == "__main__":` blocks (e.g. `C:\Users\tanma\OneDrive\Desktop\...`). Edit the `dataset_path` / `data_path` / `output_path` variables at the bottom of each script to match your machine before running.

### 1. Preview the preprocessing pipeline

```bash
python data_preprocessing.py
```

Loads 20 + 20 sample images, applies the HSV mask, bilateral filter and tiling, and saves `preprocessing_visualization.png` showing *Original → Mask → Filtered → Masked → First tile*. The same walkthrough is available interactively in [`Pbl.ipynb`](Pbl.ipynb).

### 2. Build the augmented dataset

```bash
python create_dataset.py
```

Reads every image in `Euphorbia_Dataset/`, applies masking + denoising, and generates augmented variants until each class has 1,000 images in `augmented_dataset/`. Takes ~15 minutes.

### 3. Train and evaluate all three models

```bash
python train.py
```

Trains CustomCNN, MobileNetV2 and EfficientNetB0 for 30 epochs each, evaluates on the held-out 15 %, and writes:

```
01_accuracy.png
02_confusion_matrices.png
03_training_history.png
04_roc_curves.png
05_detailed_report.png
```

### 4. Re-plot the final results

```bash
python visualization_2000_images.py
```

Regenerates the comparison charts from the recorded metrics without retraining.

### Quick smoke test

```bash
python quick_train.py
```

Trains a tiny CNN for a few epochs to confirm the environment works.

---

## Models

All models take **224×224×3** inputs and end in a single sigmoid unit (binary cross-entropy).

| Model | Backbone | Head | Trainable params | Size |
|---|---|---|---|---|
| **CustomCNN** | 4 × [Conv2D → BatchNorm → MaxPool] | Flatten → Dense → Dropout(0.5) → Dense(1) | ~2 M | ~8 MB |
| **MobileNetV2** | ImageNet-pretrained, frozen | GlobalAvgPool → Dense(128) → Dropout(0.5) → Dense(1) | head only | ~13 MB |
| **EfficientNetB0** | ImageNet-pretrained, frozen | GlobalAvgPool → Dense(128) → Dropout(0.5) → Dense(1) | head only | ~20 MB |

Training configuration (`train.py`):

| Setting | Value |
|---|---|
| Optimiser | Adam, lr = 0.001 |
| Loss | Binary cross-entropy |
| Epochs | 30 (early stopping, patience 5) |
| Batch size | 16 |
| Split | 85 % train / 15 % test, stratified, `random_state=42` |
| Online augmentation | Keras `ImageDataGenerator` (rotation, shift, flip, zoom) |

Full architecture diagrams are in [`MODEL_COMPARISON_SUMMARY.md`](MODEL_COMPARISON_SUMMARY.md).

---

## Preprocessing Details

Implemented in `FlowerImageProcessor` ([`data_preprocessing.py`](data_preprocessing.py) / [`Pbl.ipynb`](Pbl.ipynb)).

**HSV colour mask** — isolates the red/pink Euphorbia bracts from leaves and background:

| Range | Hue | Saturation | Value |
|---|---|---|---|
| Red (low) | 0 – 10 | 40 – 255 | 40 – 255 |
| Red (high) | 160 – 180 | 40 – 255 | 40 – 255 |
| Pink | 140 – 170 | 30 – 255 | 50 – 255 |

The three masks are OR-ed, then cleaned with a 5×5 elliptical **closing** (fill holes) and **opening** (remove specks).

**Noise removal** — `cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)` smooths texture while preserving edges; a second 2-iteration closing is applied to the mask before `bitwise_and`.

**Tiling** (notebook / `data_preprocessing.py` only) — the 512×512 masked image is cut into 256×256 tiles with a 128-px stride (50 % overlap), yielding 9 tiles per image.

**Offline augmentation** (`create_dataset.py`) — per source image: rotations (±15/30/45°), horizontal & vertical flips, brightness ±, contrast ±, Gaussian blur, scale/crop, HSV hue/saturation shifts.

---

## Generated Outputs

| File | Produced by | Contents |
|---|---|---|
| `accuracy_comparison.png` | `visualization_2000_images.py` | Bar chart of accuracy / precision / recall / F1 for the three models |
| `confusion_matrices.png` | `visualization_2000_images.py` | Side-by-side confusion matrices |
| `training_history.png` | `train.py` | Train/val loss and accuracy curves |
| `01_…05_*.png` | `train.py` | Full evaluation set (accuracy, CMs, history, ROC, text report) |
| `preprocessing_visualization.png` | `data_preprocessing.py` / notebook | Preprocessing stage comparison |

---

## Troubleshooting

**`UnidentifiedImageError` / cannot open `.HEIC`**
`pillow-heif` must be installed *and* registered: `pillow_heif.register_heif_opener()` is called at the top of each loader. Reinstall with `pip install --upgrade pillow-heif`.

**EfficientNetB0 stuck at 50 % accuracy**
Keras' `EfficientNetB0` includes its own rescaling layer and expects inputs in `[0, 255]`. If images are divided by 255 before the model (as they are for CustomCNN/MobileNetV2), the network sees near-black inputs and predicts a constant class. Fix by feeding un-normalised pixels to EfficientNet, or by unfreezing the top blocks with a lower learning rate (e.g. 1e-4).

**Out-of-memory on GPU**
Reduce `batch_size` in `train.py` (default 16) or set `os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"`.

**`FileNotFoundError` for the dataset**
Update the hard-coded path at the bottom of the script you are running (see [Usage](#usage)).

---

## Roadmap

- [ ] Replace hard-coded paths with CLI arguments (`argparse`)
- [ ] Fix EfficientNetB0 input scaling and fine-tune the top blocks
- [ ] Add k-fold cross-validation for more reliable metrics
- [ ] Export the MobileNetV2 model to TFLite for on-device inference
- [ ] Grad-CAM visualisations to show which regions drive the "Diseased" prediction

---

## License

No license has been specified yet. All rights reserved by the author until one is added.

## Author

**Tanmay Mandal** — [@Tanmayman0896](https://github.com/Tanmayman0896)

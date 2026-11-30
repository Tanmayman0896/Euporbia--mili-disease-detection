"""
Flower Disease Detection - Updated ML Pipeline
Preprocessing + Model Training with CustomCNN, MobileNetV2, EfficientNetB0
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
import warnings
import pillow_heif
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import seaborn as sns

warnings.filterwarnings("ignore")
pillow_heif.register_heif_opener()

# ============================================================================
# PART 1: IMAGE PREPROCESSING PIPELINE
# ============================================================================

class FlowerImageProcessor:
    """Handles loading, preprocessing, and tiling of flower images"""

    def __init__(self, dataset_path, num_diseased=20, num_healthy=20):
        self.dataset_path = dataset_path
        self.num_diseased = num_diseased
        self.num_healthy = num_healthy
        self.diseased_images = []
        self.healthy_images = []
        self.processed_diseased = []
        self.processed_healthy = []

    def load_image(self, file_path):
        try:
            with Image.open(file_path) as img:
                return np.array(img.convert("RGB"))
        except (OSError, ValueError, UnidentifiedImageError) as e:
            print(f"Could not load {os.path.basename(file_path)}: {e}")
            return None

    def load_heic_images(self):
        diseased_path = os.path.join(self.dataset_path, "Diseased")
        healthy_path = os.path.join(self.dataset_path, "Healthy")

        if not os.path.isdir(diseased_path):
            print(f"Diseased directory not found: {diseased_path}")
            return False

        if not os.path.isdir(healthy_path):
            print(f"Healthy directory not found: {healthy_path}")
            return False

        valid_extensions = (
            ".heic", ".heif", ".jpg", ".jpeg",
            ".png", ".bmp", ".tif", ".tiff", ".webp"
        )

        print("Loading diseased images...")
        diseased_files = sorted(
            f for f in os.listdir(diseased_path)
            if f.lower().endswith(valid_extensions)
        )[:self.num_diseased]

        for file in diseased_files:
            file_path = os.path.join(diseased_path, file)
            img = self.load_image(file_path)
            if img is not None:
                self.diseased_images.append(img)

        print("\nLoading healthy images...")
        healthy_files = sorted(
            f for f in os.listdir(healthy_path)
            if f.lower().endswith(valid_extensions)
        )[:self.num_healthy]

        for file in healthy_files:
            file_path = os.path.join(healthy_path, file)
            img = self.load_image(file_path)
            if img is not None:
                self.healthy_images.append(img)

        print("\n" + "="*50)
        print("IMAGE LOADING REPORT")
        print("="*50)
        print(f"Diseased images: {len(self.diseased_images)}/{len(diseased_files)}")
        print(f"Healthy images: {len(self.healthy_images)}/{len(healthy_files)}")

        return bool(self.diseased_images and self.healthy_images)

    def create_mask(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        lower_red1 = np.array([0, 40, 40])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([160, 40, 40])
        upper_red2 = np.array([180, 255, 255])

        lower_pink = np.array([140, 30, 50])
        upper_pink = np.array([170, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask3 = cv2.inRange(hsv, lower_pink, upper_pink)

        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.bitwise_or(mask, mask3)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def remove_noise(self, image, mask):
        filtered = cv2.bilateralFilter(image, 9, 75, 75)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        result = cv2.bitwise_and(filtered, filtered, mask=mask)

        return result, filtered, mask

    def tile_image(self, image, tile_size=256):
        h, w = image.shape[:2]
        tiles = []
        stride = tile_size // 2

        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                tile = image[y:y + tile_size, x:x + tile_size]
                if tile.shape[:2] == (tile_size, tile_size):
                    tiles.append(tile)

        return tiles

    def process_single_image(self, image):
        img_resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
        mask = self.create_mask(img_resized)
        masked_img, filtered_img, final_mask = self.remove_noise(img_resized, mask)
        tiles = self.tile_image(masked_img, tile_size=256)

        return {
            "original": img_resized,
            "masked": masked_img,
            "filtered": filtered_img,
            "mask": final_mask,
            "tiles": tiles
        }

    def process_images(self):
        print("\nProcessing diseased images...")
        for i, img in enumerate(self.diseased_images):
            self.processed_diseased.append(self.process_single_image(img))
            if (i + 1) % 5 == 0:
                print(f"Processed {i + 1} diseased images")

        print("\nProcessing healthy images...")
        for i, img in enumerate(self.healthy_images):
            self.processed_healthy.append(self.process_single_image(img))
            if (i + 1) % 5 == 0:
                print(f"Processed {i + 1} healthy images")

        total_tiles = sum(
            len(data["tiles"])
            for data in self.processed_diseased + self.processed_healthy
        )

        print("\n" + "="*50)
        print("PREPROCESSING COMPLETE")
        print("="*50)
        print(f"Diseased images processed: {len(self.processed_diseased)}")
        print(f"Healthy images processed: {len(self.processed_healthy)}")
        print(f"Total image tiles: {total_tiles}")

    def visualize_preprocessing(self, num_samples=4):
        available_samples = min(num_samples, len(self.processed_diseased))

        if available_samples == 0:
            print("No processed diseased images to visualize.")
            return

        fig, axes = plt.subplots(
            available_samples, 5, figsize=(20, 4 * available_samples), squeeze=False
        )

        for i in range(available_samples):
            data = self.processed_diseased[i]

            axes[i, 0].imshow(data["original"])
            axes[i, 0].set_title("Original Image")

            axes[i, 1].imshow(data["mask"], cmap="gray")
            axes[i, 1].set_title("HSV Mask")

            axes[i, 2].imshow(data["filtered"])
            axes[i, 2].set_title("Bilateral Filter")

            axes[i, 3].imshow(data["masked"])
            axes[i, 3].set_title("Masked Flower")

            if data["tiles"]:
                axes[i, 4].imshow(data["tiles"][0])
            axes[i, 4].set_title("First Tile (256x256)")

            for j in range(5):
                axes[i, j].axis("off")

        plt.tight_layout()
        output_path = os.path.join(self.dataset_path, "preprocessing_visualization.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Visualization saved to: {output_path}")

# ============================================================================
# PART 2: DATASET PREPARATION
# ============================================================================

class DatasetPreparer:
    """Prepares data for model training"""

    def __init__(self, processed_diseased, processed_healthy):
        self.processed_diseased = processed_diseased
        self.processed_healthy = processed_healthy
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None

    def extract_tiles_and_labels(self):
        """Extract all tiles and create labels"""
        tiles = []
        labels = []

        for data in self.processed_diseased:
            for tile in data["tiles"]:
                tiles.append(tile)
                labels.append(1)

        for data in self.processed_healthy:
            for tile in data["tiles"]:
                tiles.append(tile)
                labels.append(0)

        tiles = np.array(tiles, dtype=np.float32) / 255.0
        labels = np.array(labels, dtype=np.int32)

        print(f"\nTotal tiles extracted: {len(tiles)}")
        print(f"Diseased tiles: {sum(labels)}")
        print(f"Healthy tiles: {len(labels) - sum(labels)}")

        return tiles, labels

    def split_dataset(self, tiles, labels, test_size=0.15, val_size=0.15):
        """Split data into train/val/test"""
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            tiles, labels, test_size=test_size, random_state=42, stratify=labels
        )

        val_split = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_split, random_state=42, stratify=y_temp
        )

        print("\n" + "="*50)
        print("DATASET SPLIT")
        print("="*50)
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Validation set: {len(self.X_val)} samples")
        print(f"Test set: {len(self.X_test)} samples")

        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test

# ============================================================================
# PART 3: MODEL DEFINITIONS
# ============================================================================

class ModelBuilder:
    """Builds and trains ML models"""

    @staticmethod
    def build_custom_cnn(input_shape=(256, 256, 3)):
        """Custom CNN - Simple baseline model"""
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )

        return model

    @staticmethod
    def build_mobilenetv2(input_shape=(256, 256, 3)):
        """MobileNetV2 - Efficient transfer learning model"""
        base_model = MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )

        base_model.trainable = False

        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )

        return model

    @staticmethod
    def build_efficientnetb0(input_shape=(256, 256, 3)):
        """EfficientNetB0 - State-of-the-art efficient model"""
        base_model = EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )

        base_model.trainable = False

        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )

        return model

# ============================================================================
# PART 4: MODEL TRAINING & EVALUATION
# ============================================================================

class ModelTrainer:
    """Trains and evaluates models"""

    def __init__(self, X_train, X_val, X_test, y_train, y_val, y_test):
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        self.results = {}

    def train_model(self, model, model_name, epochs=20, batch_size=32):
        """Train a model and store results"""
        print(f"\n{'='*50}")
        print(f"Training {model_name}")
        print(f"{'='*50}")

        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

        return history, model

    def evaluate_model(self, model, model_name):
        """Evaluate model on test set"""
        y_pred_proba = model.predict(self.X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()

        accuracy = accuracy_score(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_pred_proba)

        print(f"\n{'='*50}")
        print(f"Evaluation Results - {model_name}")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred, target_names=['Healthy', 'Diseased']))

        self.results[model_name] = {
            'accuracy': accuracy,
            'auc': auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred)
        }

        return accuracy, auc

    def plot_comparison(self):
        """Compare all models"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        models = list(self.results.keys())
        accuracies = [self.results[m]['accuracy'] for m in models]
        aucs = [self.results[m]['auc'] for m in models]

        axes[0].bar(models, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy Comparison')
        axes[0].set_ylim([0, 1])
        for i, v in enumerate(accuracies):
            axes[0].text(i, v + 0.02, f'{v:.3f}', ha='center')

        axes[1].bar(models, aucs, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1].set_ylabel('AUC Score')
        axes[1].set_title('Model AUC Comparison')
        axes[1].set_ylim([0, 1])
        for i, v in enumerate(aucs):
            axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center')

        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        num_models = len(self.results)
        fig, axes = plt.subplots(1, num_models, figsize=(5*num_models, 4))

        if num_models == 1:
            axes = [axes]

        for idx, (model_name, result) in enumerate(self.results.items()):
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
            axes[idx].set_title(f'{model_name}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')

        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Step 1: Load and preprocess images
    dataset_path = r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset"

    processor = FlowerImageProcessor(
        dataset_path=dataset_path,
        num_diseased=20,
        num_healthy=20
    )

    if processor.load_heic_images():
        processor.process_images()
        processor.visualize_preprocessing(num_samples=4)

        # Step 2: Prepare dataset
        preparer = DatasetPreparer(processor.processed_diseased, processor.processed_healthy)
        tiles, labels = preparer.extract_tiles_and_labels()
        X_train, X_val, X_test, y_train, y_val, y_test = preparer.split_dataset(tiles, labels)

        # Step 3: Build and train models
        trainer = ModelTrainer(X_train, X_val, X_test, y_train, y_val, y_test)

        # Train Custom CNN
        model_cnn = ModelBuilder.build_custom_cnn()
        history_cnn, model_cnn = trainer.train_model(model_cnn, "Custom CNN", epochs=20)
        acc_cnn, auc_cnn = trainer.evaluate_model(model_cnn, "Custom CNN")

        # Train MobileNetV2
        model_mobilenet = ModelBuilder.build_mobilenetv2()
        history_mobilenet, model_mobilenet = trainer.train_model(model_mobilenet, "MobileNetV2", epochs=15)
        acc_mobilenet, auc_mobilenet = trainer.evaluate_model(model_mobilenet, "MobileNetV2")

        # Train EfficientNetB0
        model_efficientnet = ModelBuilder.build_efficientnetb0()
        history_efficientnet, model_efficientnet = trainer.train_model(model_efficientnet, "EfficientNetB0", epochs=15)
        acc_efficientnet, auc_efficientnet = trainer.evaluate_model(model_efficientnet, "EfficientNetB0")

        # Step 4: Visualize results
        trainer.plot_comparison()
        trainer.plot_confusion_matrices()

        print("\n" + "="*50)
        print("TRAINING COMPLETE - ALL MODELS EVALUATED")
        print("="*50)
    else:
        print(
            "Could not load images from both classes. "
            "Check the dataset path, image formats, and folder contents."
        )

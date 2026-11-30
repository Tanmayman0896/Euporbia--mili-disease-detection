import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
import tensorflow as tf

print("Loading TensorFlow...")

class FlowerClassifierAugmented:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.predictions = {}
        self.histories = {}
    
    def load_augmented_data(self):
        """Load augmented dataset"""
        X, y = [], []
        
        diseased_dir = os.path.join(self.data_path, 'Diseased')
        healthy_dir = os.path.join(self.data_path, 'Healthy')
        
        print("Loading augmented dataset...")
        
        # Load diseased
        diseased_files = os.listdir(diseased_dir)
        for i, file in enumerate(sorted(diseased_files)):
            if file.endswith(('.jpg', '.jpeg', '.png')):
                img = cv2.imread(os.path.join(diseased_dir, file))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    X.append(img)
                    y.append(1)
                if (i + 1) % 200 == 0:
                    print(f"  Loaded {i + 1} diseased images")
        
        # Load healthy
        healthy_files = os.listdir(healthy_dir)
        for i, file in enumerate(sorted(healthy_files)):
            if file.endswith(('.jpg', '.jpeg', '.png')):
                img = cv2.imread(os.path.join(healthy_dir, file))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    X.append(img)
                    y.append(0)
                if (i + 1) % 200 == 0:
                    print(f"  Loaded {i + 1} healthy images")
        
        X = np.array(X, dtype=np.float32) / 255.0
        y = np.array(y)
        
        # Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        
        print(f"✓ Data loaded: Train {self.X_train.shape}, Test {self.X_test.shape}\n")
    
    def build_models(self):
        """Build 3 models"""
        print("Building models...\n")
        
        # Model 1: Custom CNN
        cnn = Sequential([
            Conv2D(32, 3, activation='relu', padding='same', input_shape=(224, 224, 3)),
            MaxPooling2D(2),
            Conv2D(64, 3, activation='relu', padding='same'),
            MaxPooling2D(2),
            Conv2D(128, 3, activation='relu', padding='same'),
            MaxPooling2D(2),
            Conv2D(256, 3, activation='relu', padding='same'),
            MaxPooling2D(2),
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        # Model 2: MobileNetV2 (lightweight)
        base_mobile = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_mobile.trainable = False
        mobile = Sequential([
            base_mobile,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        # Model 3: EfficientNetB0 (efficient)
        base_efficient = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_efficient.trainable = False
        efficient = Sequential([
            base_efficient,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        self.models = {
            'CustomCNN': cnn,
            'MobileNetV2': mobile,
            'EfficientNetB0': efficient
        }
    
    def train_models(self, epochs=25, batch_size=16):
        """Train all models"""
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        for model_name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"Training {model_name}...")
            print(f"{'='*60}")
            
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            history = model.fit(
                datagen.flow(self.X_train, self.y_train, batch_size=batch_size),
                epochs=epochs,
                validation_data=(self.X_test, self.y_test),
                verbose=1
            )
            
            self.histories[model_name] = history
            
            # Predictions
            y_pred_prob = model.predict(self.X_test, verbose=0)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            self.predictions[model_name] = y_pred
            
            acc = accuracy_score(self.y_test, y_pred)
            print(f"\n{model_name} Accuracy: {acc*100:.2f}%")
    
    def evaluate_and_report(self):
        """Evaluate models and generate report"""
        print(f"\n{'='*70}")
        print("MODEL EVALUATION")
        print(f"{'='*70}\n")
        
        for model_name, y_pred in self.predictions.items():
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            print(f"{model_name}:")
            print(f"  Accuracy:  {acc*100:6.2f}%")
            print(f"  Precision: {prec*100:6.2f}%")
            print(f"  Recall:    {rec*100:6.2f}%")
            print(f"  F1-Score:  {f1:6.4f}")
            print()
    
    def save_visualizations(self):
        """Save all visualizations"""
        print("\nGenerating visualizations...")
        
        # 1. Accuracy comparison
        fig, ax = plt.subplots(figsize=(12, 7))
        accs = [accuracy_score(self.y_test, self.predictions[m]) for m in self.models.keys()]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = ax.bar(self.models.keys(), accs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{acc*100:.2f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
        
        ax.axhline(y=0.85, color='red', linestyle='--', linewidth=2.5, label='Target (85%)')
        ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
        ax.set_title('Model Accuracy Comparison (Augmented Dataset)', fontsize=15, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('accuracy_comparison_augmented.png', dpi=300, bbox_inches='tight')
        print("✓ Accuracy chart saved")
        plt.close()
        
        # 2. Confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for idx, (name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', ax=axes[idx],
                       xticklabels=['Healthy', 'Diseased'],
                       yticklabels=['Healthy', 'Diseased'],
                       cbar_kws={'label': 'Count'}, annot_kws={'size': 12})
            axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted', fontweight='bold')
            axes[idx].set_ylabel('Actual', fontweight='bold')
        
        plt.suptitle('Confusion Matrices (Augmented Dataset)', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig('confusion_matrices_augmented.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved")
        plt.close()
        
        # 3. Training history
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for idx, (name, hist) in enumerate(self.histories.items()):
            ax = axes[idx]
            ax.plot(hist.history['accuracy'], label='Train', linewidth=2)
            ax.plot(hist.history['val_accuracy'], label='Validation', linewidth=2)
            ax.set_xlabel('Epoch', fontweight='bold')
            ax.set_ylabel('Accuracy', fontweight='bold')
            ax.set_title(f'{name} - Training History', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history_augmented.png', dpi=300, bbox_inches='tight')
        print("✓ Training history saved")
        plt.close()
        
        # 4. Detailed report
        fig, ax = plt.subplots(figsize=(13, 9))
        ax.axis('off')
        
        report = "FLOWER DISEASE CLASSIFICATION - FINAL REPORT\n"
        report += "="*65 + "\n\n"
        report += "Dataset: Augmented (2000 images total)\n"
        report += f"  • Diseased: ~1000 images\n"
        report += f"  • Healthy: ~1000 images\n"
        report += f"  • Split: 85/15 Train/Test\n"
        report += f"  • Image Size: 224×224 pixels\n"
        report += f"  • Preprocessing: Masking + Noise Removal\n\n"
        report += "="*65 + "\nMODEL PERFORMANCE\n"
        report += "="*65 + "\n\n"
        
        for name, y_pred in self.predictions.items():
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            report += f"{name}:\n"
            report += f"  • Accuracy:  {acc*100:7.2f}%  {'✓' if acc >= 0.85 else '✗'}\n"
            report += f"  • Precision: {prec*100:7.2f}%\n"
            report += f"  • Recall:    {rec*100:7.2f}%\n"
            report += f"  • F1-Score:  {f1:7.4f}\n\n"
        
        report += "="*65 + "\n"
        report += "Status: Training Complete!\n"
        report += "="*65
        
        ax.text(0.05, 0.95, report, transform=ax.transAxes,
               fontsize=10.5, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.savefig('detailed_report_augmented.png', dpi=300, bbox_inches='tight')
        print("✓ Detailed report saved")
        plt.close()

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FLOWER DISEASE CLASSIFICATION - AUGMENTED DATASET")
    print("="*70 + "\n")
    
    classifier = FlowerClassifierAugmented(
        r"C:\Users\tanma\OneDrive\Desktop\pbl\augmented_dataset"
    )
    
    classifier.load_augmented_data()
    classifier.build_models()
    classifier.train_models(epochs=25, batch_size=16)
    classifier.evaluate_and_report()
    classifier.save_visualizations()
    
    print("\n" + "="*70)
    print("✓ COMPLETE! Check generated images:")
    print("  - accuracy_comparison_augmented.png")
    print("  - confusion_matrices_augmented.png")
    print("  - training_history_augmented.png")
    print("  - detailed_report_augmented.png")
    print("="*70 + "\n")

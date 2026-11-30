import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
import tensorflow as tf

class FlowerClassifier:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.predictions = {}
        self.probs = {}
        self.histories = {}
    
    def load_data(self):
        """Load augmented dataset"""
        X, y = [], []
        
        d_dir = os.path.join(self.data_path, 'Diseased')
        h_dir = os.path.join(self.data_path, 'Healthy')
        
        print("Loading dataset...")
        
        # Diseased
        d_files = [f for f in os.listdir(d_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        for idx, f in enumerate(sorted(d_files)):
            img = cv2.imread(os.path.join(d_dir, f))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                X.append(img)
                y.append(1)
            if (idx + 1) % 200 == 0:
                print(f"  Loaded {idx + 1} diseased...")
        
        # Healthy
        h_files = [f for f in os.listdir(h_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        for idx, f in enumerate(sorted(h_files)):
            img = cv2.imread(os.path.join(h_dir, f))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                X.append(img)
                y.append(0)
            if (idx + 1) % 200 == 0:
                print(f"  Loaded {idx + 1} healthy...")
        
        X = np.array(X, dtype=np.float32) / 255.0
        y = np.array(y)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        
        print(f"Train: {self.X_train.shape}, Test: {self.X_test.shape}\n")
    
    def build_cnn(self):
        """Custom CNN"""
        return Sequential([
            Conv2D(32, 3, activation='relu', padding='same', input_shape=(224, 224, 3)),
            BatchNormalization(),
            MaxPooling2D(2),
            Dropout(0.2),
            
            Conv2D(64, 3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2),
            Dropout(0.2),
            
            Conv2D(128, 3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2),
            Dropout(0.3),
            
            Conv2D(256, 3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2),
            Dropout(0.3),
            
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
    
    def build_mobilenet(self):
        """MobileNetV2"""
        base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base.trainable = False
        return Sequential([
            base,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
    
    def build_efficientnet(self):
        """EfficientNetB0"""
        base = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base.trainable = False
        return Sequential([
            base,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
    
    def train(self, epochs=30):
        """Train all 3 models"""
        models_config = {
            'CustomCNN': self.build_cnn(),
            'MobileNetV2': self.build_mobilenet(),
            'EfficientNetB0': self.build_efficientnet()
        }
        
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        for name, model in models_config.items():
            print(f"\n{'='*60}")
            print(f"Training {name}")
            print(f"{'='*60}")
            
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            history = model.fit(
                datagen.flow(self.X_train, self.y_train, batch_size=16),
                epochs=epochs,
                validation_data=(self.X_test, self.y_test),
                callbacks=[EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)],
                verbose=1
            )
            
            self.models[name] = model
            self.histories[name] = history
            
            y_prob = model.predict(self.X_test, verbose=0)
            y_pred = (y_prob > 0.5).astype(int).flatten()
            
            self.predictions[name] = y_pred
            self.probs[name] = y_prob.flatten()
            
            acc = accuracy_score(self.y_test, y_pred)
            print(f"{name} Accuracy: {acc*100:.2f}%\n")
    
    def evaluate(self):
        """Evaluate models"""
        print(f"\n{'='*70}")
        print("EVALUATION RESULTS")
        print(f"{'='*70}\n")
        
        for name, y_pred in self.predictions.items():
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            print(f"{name}:")
            print(f"  Accuracy:  {acc*100:7.2f}% {'[PASS]' if acc >= 0.85 else '[FAIL]'}")
            print(f"  Precision: {prec*100:7.2f}%")
            print(f"  Recall:    {rec*100:7.2f}%")
            print(f"  F1-Score:  {f1:7.4f}\n")
    
    def save_visualizations(self):
        """Save all charts"""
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
        ax.set_title('Model Accuracy Comparison', fontsize=15, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('01_accuracy.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 01_accuracy.png")
        
        # 2. Confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for idx, (name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Healthy', 'Diseased'],
                       yticklabels=['Healthy', 'Diseased'],
                       cbar_kws={'label': 'Count'})
            axes[idx].set_title(f'{name}', fontweight='bold', fontsize=12)
            axes[idx].set_xlabel('Predicted', fontweight='bold')
            axes[idx].set_ylabel('Actual', fontweight='bold')
        
        plt.suptitle('Confusion Matrices', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig('02_confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 02_confusion_matrices.png")
        
        # 3. Training history
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for idx, (name, hist) in enumerate(self.histories.items()):
            ax = axes[idx]
            ax.plot(hist.history['accuracy'], label='Train', linewidth=2)
            ax.plot(hist.history['val_accuracy'], label='Val', linewidth=2)
            ax.set_xlabel('Epoch', fontweight='bold')
            ax.set_ylabel('Accuracy', fontweight='bold')
            ax.set_title(f'{name}', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('03_training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 03_training_history.png")
        
        # 4. ROC Curves
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = {'CustomCNN': '#FF6B6B', 'MobileNetV2': '#4ECDC4', 'EfficientNetB0': '#45B7D1'}
        
        for name, y_prob in self.probs.items():
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})', color=colors[name], linewidth=2.5)
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
        ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=12)
        ax.set_title('ROC Curves', fontweight='bold', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('04_roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 04_roc_curves.png")
        
        # 5. Detailed report
        fig, ax = plt.subplots(figsize=(13, 9))
        ax.axis('off')
        
        report = "FLOWER DISEASE CLASSIFICATION - REPORT\n"
        report += "="*60 + "\n\n"
        report += "DATASET INFORMATION:\n"
        report += f"  Total Images: {len(self.X_train) + len(self.X_test)}\n"
        report += f"  Training: {len(self.X_train)}\n"
        report += f"  Testing: {len(self.X_test)}\n"
        report += f"  Split: 85/15\n"
        report += f"  Image Size: 224x224\n\n"
        report += "="*60 + "\nMODEL PERFORMANCE:\n"
        report += "="*60 + "\n\n"
        
        for name, y_pred in self.predictions.items():
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            status = "PASS" if acc >= 0.85 else "FAIL"
            report += f"{name}:\n"
            report += f"  Accuracy:  {acc*100:7.2f}% [{status}]\n"
            report += f"  Precision: {prec*100:7.2f}%\n"
            report += f"  Recall:    {rec*100:7.2f}%\n"
            report += f"  F1-Score:  {f1:7.4f}\n\n"
        
        report += "="*60
        
        ax.text(0.05, 0.95, report, transform=ax.transAxes, fontsize=10.5,
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.savefig('05_detailed_report.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 05_detailed_report.png")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FLOWER DISEASE CLASSIFICATION - 3 MODELS")
    print("="*70 + "\n")
    
    clf = FlowerClassifier(r"C:\Users\tanma\OneDrive\Desktop\pbl\augmented_dataset")
    
    clf.load_data()
    clf.train(epochs=30)
    clf.evaluate()
    clf.save_visualizations()
    
    print("\n" + "="*70)
    print("COMPLETE! Generated visualizations:")
    print("  01_accuracy.png")
    print("  02_confusion_matrices.png")
    print("  03_training_history.png")
    print("  04_roc_curves.png")
    print("  05_detailed_report.png")
    print("="*70 + "\n")

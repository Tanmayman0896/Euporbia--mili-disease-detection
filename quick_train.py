import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2, ResNet50
import tensorflow as tf

class QuickFlowerClassifier:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.predictions = {}
        
    def load_heic_image(self, file_path):
        """Load HEIC image"""
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            from PIL import Image
            img = Image.open(file_path).convert('RGB')
            return np.array(img)
        except:
            return None
    
    def load_data(self, num_diseased=20, num_healthy=20):
        """Load and preprocess images"""
        diseased_path = os.path.join(self.data_path, "Diseased")
        healthy_path = os.path.join(self.data_path, "Healthy")
        
        X, y = [], []
        
        print("Loading diseased images...")
        files = sorted([f for f in os.listdir(diseased_path) 
                       if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_diseased]
        
        for f in files:
            try:
                img = self.load_heic_image(os.path.join(diseased_path, f))
                if img is not None:
                    img = cv2.resize(img, (224, 224)) / 255.0
                    X.append(img)
                    y.append(1)
            except: pass
        
        print("Loading healthy images...")
        files = sorted([f for f in os.listdir(healthy_path) 
                       if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_healthy]
        
        for f in files:
            try:
                img = self.load_heic_image(os.path.join(healthy_path, f))
                if img is not None:
                    img = cv2.resize(img, (224, 224)) / 255.0
                    X.append(img)
                    y.append(0)
            except: pass
        
        X, y = np.array(X), np.array(y)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)
        
        print(f"Loaded: Train {self.X_train.shape}, Test {self.X_test.shape}")
        return len(X) > 0
    
    def build_models(self):
        """Build three models"""
        # Custom CNN
        cnn = Sequential([
            Conv2D(32, 3, activation='relu', input_shape=(224,224,3)),
            MaxPooling2D(2),
            Conv2D(64, 3, activation='relu'),
            MaxPooling2D(2),
            Conv2D(128, 3, activation='relu'),
            MaxPooling2D(2),
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        # MobileNetV2
        base_m = MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
        base_m.trainable = False
        mobile = Sequential([base_m, Flatten(), Dense(256, activation='relu'), 
                           Dropout(0.5), Dense(1, activation='sigmoid')])
        
        # ResNet50  
        base_r = ResNet50(input_shape=(224,224,3), include_top=False, weights='imagenet')
        base_r.trainable = False
        resnet = Sequential([base_r, Flatten(), Dense(256, activation='relu'),
                           Dropout(0.5), Dense(1, activation='sigmoid')])
        
        self.models = {'CustomCNN': cnn, 'MobileNetV2': mobile, 'ResNet50': resnet}
    
    def train(self):
        """Train all models"""
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', 
                         metrics=['accuracy'])
            model.fit(self.X_train, self.y_train, epochs=20, batch_size=4, 
                     validation_data=(self.X_test, self.y_test), verbose=0)
            
            y_pred = (model.predict(self.X_test, verbose=0) > 0.5).astype(int).flatten()
            acc = accuracy_score(self.y_test, y_pred)
            self.predictions[name] = y_pred
            print(f"{name} Accuracy: {acc*100:.2f}%")
    
    def visualize(self):
        """Create visualizations"""
        # Accuracy comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        models = list(self.predictions.keys())
        accs = [accuracy_score(self.y_test, self.predictions[m]) for m in models]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = ax.bar(models, accs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.axhline(y=0.85, color='red', linestyle='--', linewidth=2, label='Target (85%)')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig('model_accuracy.png', dpi=300, bbox_inches='tight')
        print("\n✓ Accuracy chart saved")
        plt.close()
        
        # Confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, (name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['Healthy', 'Diseased'],
                       yticklabels=['Healthy', 'Diseased'],
                       cbar_kws={'label': 'Count'})
            axes[i].set_title(f'{name}', fontweight='bold')
            axes[i].set_xlabel('Predicted', fontweight='bold')
            axes[i].set_ylabel('Actual', fontweight='bold')
        plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved")
        plt.close()
        
        # Heatmap with metrics
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('off')
        
        text = "FLOWER DISEASE CLASSIFICATION REPORT\n"
        text += "="*60 + "\n\n"
        text += f"Dataset: 20 Diseased + 20 Healthy Images\n"
        text += f"Train/Test Split: 80/20\n"
        text += f"Image Size: 224×224 pixels\n\n"
        text += "="*60 + "\nMODEL PERFORMANCE\n"
        text += "="*60 + "\n\n"
        
        for name, y_pred in self.predictions.items():
            from sklearn.metrics import precision_score, recall_score, f1_score
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            text += f"{name}:\n"
            text += f"  Accuracy:  {acc*100:6.2f}%\n"
            text += f"  Precision: {prec*100:6.2f}%\n"
            text += f"  Recall:    {rec*100:6.2f}%\n"
            text += f"  F1-Score:  {f1:6.4f}\n\n"
        
        ax.text(0.05, 0.95, text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
        
        plt.savefig('metrics_report.png', dpi=300, bbox_inches='tight')
        print("✓ Metrics report saved")
        plt.close()

if __name__ == "__main__":
    clf = QuickFlowerClassifier(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset"
    )
    
    if clf.load_data():
        clf.build_models()
        clf.train()
        clf.visualize()
        print("\n✓ Training complete!")
    else:
        print("No images loaded!")

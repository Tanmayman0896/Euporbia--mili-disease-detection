import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0
import tensorflow as tf

class FlowerDiseaseClassifier:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.histories = {}
        self.predictions = {}
        
    def load_heic_image(self, file_path):
        """Load HEIC image with fallback"""
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            from PIL import Image
            img = Image.open(file_path).convert('RGB')
            return np.array(img)
        except:
            try:
                from PIL import Image
                img = Image.open(file_path).convert('RGB')
                return np.array(img)
            except:
                return None
    
    def load_and_prepare_data(self, num_diseased=20, num_healthy=20):
        """Load images and prepare dataset"""
        diseased_path = os.path.join(self.data_path, "Diseased")
        healthy_path = os.path.join(self.data_path, "Healthy")
        
        X = []
        y = []
        
        print("Loading diseased images...")
        diseased_files = sorted([f for f in os.listdir(diseased_path) 
                                if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_diseased]
        
        for file in diseased_files:
            try:
                file_path = os.path.join(diseased_path, file)
                if file.lower().endswith('.heic'):
                    img = self.load_heic_image(file_path)
                    if img is None:
                        continue
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                img = cv2.resize(img, (224, 224))
                
                # Apply preprocessing
                img = self.preprocess_image(img)
                X.append(img)
                y.append(1)  # Diseased
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        print("Loading healthy images...")
        healthy_files = sorted([f for f in os.listdir(healthy_path) 
                               if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_healthy]
        
        for file in healthy_files:
            try:
                file_path = os.path.join(healthy_path, file)
                if file.lower().endswith('.heic'):
                    img = self.load_heic_image(file_path)
                    if img is None:
                        continue
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                img = cv2.resize(img, (224, 224))
                img = self.preprocess_image(img)
                X.append(img)
                y.append(0)  # Healthy
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        X = np.array(X, dtype=np.float32) / 255.0
        y = np.array(y)
        
        if len(X) == 0:
            print("ERROR: No images loaded! Check HEIC format support.")
            return False
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {self.X_train.shape}, Test set: {self.X_test.shape}")
        return True
    
    def preprocess_image(self, img):
        """Apply noise removal and masking"""
        # Convert to HSV for flower detection
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Create mask for pink/red flowers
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
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Bilateral filter for noise removal
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        
        # Apply mask
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        
        # Fill small gaps
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return result
    
    def build_cnn_model(self):
        """Build custom CNN model"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        return model
    
    def build_mobilenet_model(self):
        """Build MobileNetV2 transfer learning model"""
        base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        return model
    
    def build_resnet_model(self):
        """Build ResNet50 transfer learning model"""
        base_model = ResNet50(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_model.trainable = False
        
        model = Sequential([
            base_model,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        return model
    
    def train_models(self, epochs=30, batch_size=8):
        """Train all three models"""
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        models_config = {
            'CustomCNN': self.build_cnn_model(),
            'MobileNetV2': self.build_mobilenet_model(),
            'ResNet50': self.build_resnet_model()
        }
        
        for model_name, model in models_config.items():
            print(f"\n{'='*50}")
            print(f"Training {model_name}...")
            print(f"{'='*50}")
            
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
            
            self.models[model_name] = model
            self.histories[model_name] = history
            
            # Make predictions
            y_pred_prob = model.predict(self.X_test)
            y_pred = (y_pred_prob > 0.5).astype(int).flatten()
            self.predictions[model_name] = y_pred
            
            accuracy = accuracy_score(self.y_test, y_pred)
            print(f"\n{model_name} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    def evaluate_models(self):
        """Evaluate all models"""
        print(f"\n{'='*70}")
        print("MODEL EVALUATION SUMMARY")
        print(f"{'='*70}\n")
        
        results = {}
        for model_name, y_pred in self.predictions.items():
            accuracy = accuracy_score(self.y_test, y_pred)
            results[model_name] = accuracy
            print(f"{model_name}:")
            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"\n  Classification Report:")
            print(classification_report(self.y_test, y_pred, 
                                       target_names=['Healthy', 'Diseased']))
            print()
        
        return results
    
    def plot_training_history(self):
        """Plot training history for all models"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, history) in enumerate(self.histories.items()):
            ax = axes[idx]
            
            ax.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
            ax.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel('Accuracy', fontsize=12)
            ax.set_title(f'{model_name} - Training History', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("Training history saved!")
        plt.close()
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred)
            
            ax = axes[idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Healthy', 'Diseased'],
                       yticklabels=['Healthy', 'Diseased'],
                       cbar_kws={'label': 'Count'})
            
            ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
            ax.set_ylabel('Actual', fontsize=12, fontweight='bold')
            ax.set_title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("Confusion matrices saved!")
        plt.close()
    
    def plot_accuracy_comparison(self):
        """Plot accuracy comparison"""
        accuracies = {}
        for model_name, y_pred in self.predictions.items():
            accuracies[model_name] = accuracy_score(self.y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = list(accuracies.keys())
        accs = list(accuracies.values())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        bars = ax.bar(models, accs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{acc*100:.2f}%',
                   ha='center', va='bottom', fontsize=14, fontweight='bold')
        
        ax.axhline(y=0.85, color='red', linestyle='--', linewidth=2, label='Target (85%)')
        ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
        ax.set_title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')
        print("Accuracy comparison saved!")
        plt.close()

if __name__ == "__main__":
    classifier = FlowerDiseaseClassifier(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset"
    )
    
    print("Loading and preparing data...")
    classifier.load_and_prepare_data(num_diseased=20, num_healthy=20)
    
    print("\nTraining models...")
    classifier.train_models(epochs=30, batch_size=8)
    
    print("\nEvaluating models...")
    classifier.evaluate_models()
    
    print("\nGenerating visualizations...")
    classifier.plot_training_history()
    classifier.plot_confusion_matrices()
    classifier.plot_accuracy_comparison()
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE! All visualizations saved.")
    print("="*70)

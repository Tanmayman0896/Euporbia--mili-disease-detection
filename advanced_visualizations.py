import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class AdvancedVisualization:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.y_pred_probs = {}
        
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
                img = self.preprocess_image(img)
                X.append(img)
                y.append(1)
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
                y.append(0)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        X = np.array(X, dtype=np.float32) / 255.0
        y = np.array(y)
        
        if len(X) == 0:
            print("ERROR: No images loaded! Check HEIC format support.")
            return
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Data prepared: Train {self.X_train.shape}, Test {self.X_test.shape}")
    
    def preprocess_image(self, img):
        """Apply noise removal and masking"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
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
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return result
    
    def build_models(self):
        """Build the three models"""
        # MobileNetV2
        base_mobile = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_mobile.trainable = False
        mobilenet = Sequential([
            base_mobile,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        # ResNet50
        base_resnet = ResNet50(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
        base_resnet.trainable = False
        resnet = Sequential([
            base_resnet,
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        # Custom CNN
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Conv2D, MaxPooling2D
        cnn = Sequential([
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
        
        self.models = {'MobileNetV2': mobilenet, 'ResNet50': resnet, 'CustomCNN': cnn}
    
    def train_models(self, epochs=30):
        """Train models and get probability predictions"""
        datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        
        from tensorflow.keras.optimizers import Adam
        
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            model.compile(optimizer=Adam(learning_rate=0.001),
                         loss='binary_crossentropy', metrics=['accuracy'])
            
            model.fit(datagen.flow(self.X_train, self.y_train, batch_size=8),
                     epochs=epochs, validation_data=(self.X_test, self.y_test), verbose=0)
            
            # Get probability predictions for ROC curves
            self.y_pred_probs[model_name] = model.predict(self.X_test, verbose=0).flatten()
    
    def plot_roc_curves(self):
        """Plot ROC curves for all models"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = {'MobileNetV2': '#FF6B6B', 'ResNet50': '#4ECDC4', 'CustomCNN': '#45B7D1'}
        
        for model_name, y_prob in self.y_pred_probs.items():
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})',
                   color=colors[model_name], linewidth=3)
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        print("ROC curves saved!")
        plt.close()
    
    def plot_prediction_distribution(self):
        """Plot distribution of predictions"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, y_prob) in enumerate(self.y_pred_probs.items()):
            ax = axes[idx]
            
            healthy_probs = y_prob[self.y_test == 0]
            diseased_probs = y_prob[self.y_test == 1]
            
            ax.hist(healthy_probs, bins=10, alpha=0.6, label='Healthy', color='green', edgecolor='black')
            ax.hist(diseased_probs, bins=10, alpha=0.6, label='Diseased', color='red', edgecolor='black')
            ax.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
            
            ax.set_xlabel('Prediction Probability', fontsize=11, fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name} - Prediction Distribution', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('prediction_distribution.png', dpi=300, bbox_inches='tight')
        print("Prediction distribution saved!")
        plt.close()
    
    def plot_heatmap_analysis(self):
        """Create heatmap of model confidence"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, y_prob) in enumerate(self.y_pred_probs.items()):
            ax = axes[idx]
            
            y_pred = (y_prob > 0.5).astype(int)
            cm = confusion_matrix(self.y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=ax, cbar=True,
                       xticklabels=['Healthy', 'Diseased'],
                       yticklabels=['Healthy', 'Diseased'])
            
            ax.set_xlabel('Predicted', fontsize=11, fontweight='bold')
            ax.set_ylabel('Actual', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
        
        plt.suptitle('Confusion Matrix Heatmaps', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('heatmap_analysis.png', dpi=300, bbox_inches='tight')
        print("Heatmap analysis saved!")
        plt.close()
    
    def create_detailed_report(self):
        """Create detailed metrics report"""
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('off')
        
        report_text = "FLOWER DISEASE CLASSIFICATION - DETAILED REPORT\n"
        report_text += "="*60 + "\n\n"
        report_text += "Dataset Information:\n"
        report_text += f"  • Total Samples: {len(self.y_test) + len(self.y_train)}\n"
        report_text += f"  • Training Samples: {len(self.y_train)}\n"
        report_text += f"  • Testing Samples: {len(self.y_test)}\n"
        report_text += f"  • Classes: Healthy, Diseased\n\n"
        
        report_text += "="*60 + "\nMODEL PERFORMANCE METRICS\n"
        report_text += "="*60 + "\n\n"
        
        for model_name, y_prob in self.y_pred_probs.items():
            y_pred = (y_prob > 0.5).astype(int)
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_prob)
            
            report_text += f"{model_name}:\n"
            report_text += f"  • Accuracy:  {accuracy*100:>6.2f}%\n"
            report_text += f"  • Precision: {precision*100:>6.2f}%\n"
            report_text += f"  • Recall:    {recall*100:>6.2f}%\n"
            report_text += f"  • F1-Score:  {f1:>6.4f}\n"
            report_text += f"  • ROC-AUC:   {roc_auc:>6.4f}\n\n"
        
        ax.text(0.05, 0.95, report_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig('detailed_metrics_report.png', dpi=300, bbox_inches='tight')
        print("Detailed metrics report saved!")
        plt.close()

if __name__ == "__main__":
    viz = AdvancedVisualization(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset"
    )
    
    print("Preparing data...")
    viz.load_and_prepare_data(num_diseased=20, num_healthy=20)
    
    print("Building models...")
    viz.build_models()
    
    print("Training models...")
    viz.train_models(epochs=30)
    
    print("\nGenerating advanced visualizations...")
    viz.plot_roc_curves()
    viz.plot_prediction_distribution()
    viz.plot_heatmap_analysis()
    viz.create_detailed_report()
    
    print("\n" + "="*60)
    print("ALL VISUALIZATIONS COMPLETE!")
    print("="*60)

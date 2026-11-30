import os
import cv2
import numpy as np
from PIL import Image
import albumentations as A
import warnings
warnings.filterwarnings('ignore')

class ImageAugmentor:
    def __init__(self, data_path, output_path):
        self.data_path = data_path
        self.output_path = output_path
        self.create_output_dirs()
        
    def create_output_dirs(self):
        """Create output directories"""
        os.makedirs(os.path.join(self.output_path, 'Diseased'), exist_ok=True)
        os.makedirs(os.path.join(self.output_path, 'Healthy'), exist_ok=True)
    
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
    
    def load_images(self, category, num_limit=20):
        """Load images from a category"""
        images = []
        path = os.path.join(self.data_path, category)
        
        files = sorted([f for f in os.listdir(path) 
                       if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_limit]
        
        print(f"Loading {len(files)} {category} images...")
        
        for file in files:
            try:
                file_path = os.path.join(path, file)
                if file.lower().endswith('.heic'):
                    img = self.load_heic_image(file_path)
                    if img is None:
                        continue
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                if img is not None:
                    img = cv2.resize(img, (512, 512))
                    images.append(img)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        return images
    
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
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        
        return result
    
    def create_augmentations(self, num_augmentations=100):
        """Create augmentation pipeline"""
        augmentations = [
            # Geometric transformations
            A.Compose([
                A.Rotate(limit=45, p=1),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Affine(shear=(-20, 20), p=0.5),
            ]),
            # Color transformations
            A.Compose([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1),
                A.Hue(hue_shift_limit=20, p=0.5),
                A.Saturation(sat_shift_limit=30, p=0.5),
            ]),
            # Advanced transformations
            A.Compose([
                A.Perspective(scale=(0.05, 0.1), p=0.5),
                A.ElasticTransform(p=0.3),
                A.GridDistortion(p=0.2),
            ]),
            # Noise and blur
            A.Compose([
                A.GaussNoise(p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.2),
                A.MedianBlur(blur_limit=3, p=0.2),
            ]),
            # Cropping and scaling
            A.Compose([
                A.RandomScale(scale_limit=0.2, p=0.5),
                A.RandomCrop(height=400, width=400, p=0.5),
                A.PadIfNeeded(min_height=512, min_width=512),
            ]),
        ]
        
        return augmentations
    
    def augment_and_save(self, images, category, target_count=1000):
        """Augment images and save them"""
        output_dir = os.path.join(self.output_path, category)
        augmentations = self.create_augmentations()
        
        print(f"\nAugmenting {category} images to {target_count}...")
        
        if len(images) == 0:
            print(f"No images loaded for {category}")
            return 0
        
        saved_count = 0
        augmentation_idx = 0
        
        for idx, img in enumerate(images):
            # Save original
            original_preprocessed = self.preprocess_image(img)
            cv2.imwrite(
                os.path.join(output_dir, f'{category}_000_{saved_count:04d}.jpg'),
                cv2.cvtColor(original_preprocessed, cv2.COLOR_RGB2BGR)
            )
            saved_count += 1
            
            # Generate augmented images
            augmentations_per_image = (target_count - len(images)) // len(images)
            
            for aug_num in range(augmentations_per_image):
                aug_pipeline = augmentations[augmentation_idx % len(augmentations)]
                augmentation_idx += 1
                
                try:
                    augmented = aug_pipeline(image=img)['image']
                    preprocessed = self.preprocess_image(augmented)
                    
                    cv2.imwrite(
                        os.path.join(output_dir, f'{category}_{aug_num + 1:03d}_{saved_count:04d}.jpg'),
                        cv2.cvtColor(preprocessed, cv2.COLOR_RGB2BGR)
                    )
                    saved_count += 1
                except Exception as e:
                    print(f"Augmentation error for {category} image {idx}: {e}")
                
                if saved_count >= target_count:
                    break
            
            if saved_count >= target_count:
                break
            
            print(f"  Processed image {idx + 1}/{len(images)}, Generated {saved_count} images")
        
        print(f"✓ {category}: Generated {saved_count} images")
        return saved_count
    
    def run(self, target_count=2000):
        """Run full augmentation pipeline"""
        print("="*70)
        print("IMAGE AUGMENTATION PIPELINE")
        print("="*70)
        
        diseased_images = self.load_images('Diseased', num_limit=20)
        healthy_images = self.load_images('Healthy', num_limit=20)
        
        diseased_count = self.augment_and_save(diseased_images, 'Diseased', target_count // 2)
        healthy_count = self.augment_and_save(healthy_images, 'Healthy', target_count // 2)
        
        print("\n" + "="*70)
        print(f"AUGMENTATION COMPLETE")
        print(f"Total diseased: {diseased_count}")
        print(f"Total healthy: {healthy_count}")
        print(f"Total dataset: {diseased_count + healthy_count}")
        print("="*70)

if __name__ == "__main__":
    augmentor = ImageAugmentor(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset",
        r"C:\Users\tanma\OneDrive\Desktop\pbl\augmented_dataset"
    )
    
    augmentor.run(target_count=2000)

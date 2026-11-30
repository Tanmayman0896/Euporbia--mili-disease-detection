import os
import cv2
import numpy as np
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class DatasetAugmentation:
    def __init__(self, data_path, output_path):
        self.data_path = data_path
        self.output_path = output_path
        os.makedirs(os.path.join(output_path, 'Diseased'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'Healthy'), exist_ok=True)
    
    def load_heic(self, file_path):
        """Load HEIC image"""
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            img = Image.open(file_path).convert('RGB')
            return np.array(img)
        except:
            return None
    
    def load_all_images(self, category):
        """Load ALL images from category"""
        images = []
        path = os.path.join(self.data_path, category)
        
        files = [f for f in os.listdir(path) if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))]
        print(f"Found {len(files)} {category} images")
        
        for idx, file in enumerate(sorted(files)):
            try:
                filepath = os.path.join(path, file)
                
                if file.lower().endswith('.heic'):
                    img = self.load_heic(filepath)
                    if img is None:
                        continue
                else:
                    img = cv2.imread(filepath)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                if img is not None:
                    img = cv2.resize(img, (480, 480))
                    images.append(img)
                    if (idx + 1) % 20 == 0:
                        print(f"  Loaded {idx + 1} images...")
            except Exception as e:
                pass
        
        print(f"Successfully loaded {len(images)} {category} images\n")
        return images
    
    def apply_mask(self, img):
        """Apply flower masking"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Pink/red flower detection
        mask1 = cv2.inRange(hsv, np.array([0, 40, 40]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 40, 40]), np.array([180, 255, 255]))
        mask3 = cv2.inRange(hsv, np.array([140, 30, 50]), np.array([170, 255, 255]))
        
        mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Apply bilateral filter
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        
        # Extract flower region
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        
        return result
    
    def augment(self, img):
        """Generate augmented versions"""
        augmented = [img]
        h, w = img.shape[:2]
        
        # Rotations
        for angle in [15, 30, 45, -15, -30, -45]:
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
            rot = cv2.warpAffine(img, M, (w, h))
            augmented.append(rot)
        
        # Brightness
        for factor in [0.7, 0.85, 1.15, 1.3]:
            bright = cv2.convertScaleAbs(img, alpha=factor, beta=0)
            augmented.append(bright)
        
        # Flips
        augmented.append(cv2.flip(img, 1))
        augmented.append(cv2.flip(img, 0))
        
        # Blur
        for ksize in [3, 5, 7]:
            blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
            augmented.append(blurred)
        
        # Scale
        for scale in [0.8, 1.2]:
            h_new, w_new = int(h*scale), int(w*scale)
            scaled = cv2.resize(img, (w_new, h_new))
            if scale < 1:
                result = np.ones_like(img) * 128
                y_offset = (h - h_new) // 2
                x_offset = (w - w_new) // 2
                result[y_offset:y_offset+h_new, x_offset:x_offset+w_new] = scaled
                augmented.append(result)
            else:
                augmented.append(scaled[:h, :w])
        
        # HSV
        for shift in [15, 30, -15, -30]:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:,:,0] = np.mod(hsv[:,:,0] + shift, 180)
            hsv_img = cv2.cvtColor(np.uint8(hsv), cv2.COLOR_HSV2RGB)
            augmented.append(hsv_img)
        
        return augmented
    
    def process_category(self, images, category, target=1000):
        """Generate augmented masked images"""
        out_dir = os.path.join(self.output_path, category)
        saved = 0
        
        if not images:
            return 0
        
        print(f"Generating augmented {category} images...")
        
        for img_idx, img in enumerate(images):
            # Generate augmentations
            augmented_imgs = self.augment(img)
            
            for aug_idx, aug_img in enumerate(augmented_imgs):
                if saved >= target:
                    break
                
                # Apply masking
                masked = self.apply_mask(aug_img)
                
                # Save
                fname = os.path.join(out_dir, f'{category}_{img_idx:04d}_{aug_idx:02d}.jpg')
                cv2.imwrite(fname, cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
                saved += 1
            
            if (img_idx + 1) % 10 == 0:
                print(f"  Processed {img_idx + 1} images, saved {saved} augmented versions...")
            
            if saved >= target:
                break
        
        print(f"[DONE] {category}: {saved} images saved\n")
        return saved
    
    def run(self):
        """Main pipeline"""
        print("="*70)
        print("DATASET AUGMENTATION + MASKING PIPELINE")
        print("="*70 + "\n")
        
        # Load all images
        diseased = self.load_all_images('Diseased')
        healthy = self.load_all_images('Healthy')
        
        # Augment
        diseased_count = self.process_category(diseased, 'Diseased', 1000)
        healthy_count = self.process_category(healthy, 'Healthy', 1000)
        
        print("="*70)
        print(f"COMPLETE")
        print(f"Diseased: {diseased_count} images")
        print(f"Healthy: {healthy_count} images")
        print(f"Total: {diseased_count + healthy_count} images")
        print("="*70)

if __name__ == "__main__":
    aug = DatasetAugmentation(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset",
        r"C:\Users\tanma\OneDrive\Desktop\pbl\augmented_dataset"
    )
    aug.run()

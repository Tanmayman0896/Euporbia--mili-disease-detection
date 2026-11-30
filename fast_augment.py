import os
import cv2
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class FastAugmentor:
    def __init__(self, data_path, output_path):
        self.data_path = data_path
        self.output_path = output_path
        os.makedirs(os.path.join(output_path, 'Diseased'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'Healthy'), exist_ok=True)
    
    def load_heic_image(self, file_path):
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            from PIL import Image
            img = Image.open(file_path).convert('RGB')
            return np.array(img)
        except:
            return None
    
    def load_images(self, category, num_limit=20):
        images = []
        path = os.path.join(self.data_path, category)
        files = sorted([f for f in os.listdir(path) 
                       if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:num_limit]
        
        for file in files:
            try:
                file_path = os.path.join(path, file)
                if file.lower().endswith('.heic'):
                    img = self.load_heic_image(file_path)
                    if img is None: continue
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                if img is not None:
                    img = cv2.resize(img, (480, 480))
                    images.append(img)
            except: pass
        
        return images
    
    def mask_image(self, img):
        """Apply masking only"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Red/pink flower colors
        mask1 = cv2.inRange(hsv, np.array([0, 40, 40]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 40, 40]), np.array([180, 255, 255]))
        mask3 = cv2.inRange(hsv, np.array([140, 30, 50]), np.array([170, 255, 255]))
        
        mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Bilateral filter for noise removal
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        
        return result
    
    def augment_image_fast(self, img):
        """Fast augmentation without external libraries"""
        augmented_list = [img]  # Original
        
        # Rotation
        h, w = img.shape[:2]
        for angle in [15, 30, -15, -30]:
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
            rot = cv2.warpAffine(img, M, (w, h))
            augmented_list.append(rot)
        
        # Flips
        augmented_list.append(cv2.flip(img, 1))  # Horizontal
        augmented_list.append(cv2.flip(img, 0))  # Vertical
        
        # Brightness adjustments
        for factor in [0.7, 0.85, 1.15, 1.3]:
            bright = cv2.convertScaleAbs(img, alpha=factor, beta=0)
            augmented_list.append(bright)
        
        # Contrast adjustments
        for factor in [0.5, 0.75, 1.25, 1.5]:
            contrast = cv2.convertScaleAbs(img, alpha=factor, beta=10)
            augmented_list.append(contrast)
        
        # Gaussian blur variations
        for ksize in [3, 5]:
            blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
            augmented_list.append(blurred)
        
        # Affine transformations
        pts1 = np.float32([[0, 0], [w-1, 0], [0, h-1]])
        pts2 = np.float32([[0, h*0.1], [w*0.9, 0], [w*0.1, h*0.9]])
        M = cv2.getAffineTransform(pts1, pts2)
        affine = cv2.warpAffine(img, M, (w, h))
        augmented_list.append(affine)
        
        # Scale variations
        for scale in [0.8, 1.2]:
            h_new, w_new = int(h*scale), int(w*scale)
            scaled = cv2.resize(img, (w_new, h_new))
            if scale < 1:
                result = np.ones_like(img) * 255
                result[(h-h_new)//2:(h-h_new)//2+h_new, (w-w_new)//2:(w-w_new)//2+w_new] = scaled
                augmented_list.append(result)
            else:
                augmented_list.append(scaled[:h, :w])
        
        # HSV shifts
        hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_img[:,:,0] = np.mod(hsv_img[:,:,0] + 20, 180)
        hsv_shifted = cv2.cvtColor(np.uint8(hsv_img), cv2.COLOR_HSV2RGB)
        augmented_list.append(hsv_shifted)
        
        return augmented_list
    
    def run(self, target_count=2000):
        print("="*70)
        print("FAST AUGMENTATION PIPELINE (No Tiling)")
        print("="*70)
        
        diseased = self.load_images('Diseased', 20)
        healthy = self.load_images('Healthy', 20)
        
        print(f"Loaded: {len(diseased)} diseased, {len(healthy)} healthy\n")
        
        saved_d = self.process_category(diseased, 'Diseased', target_count // 2)
        saved_h = self.process_category(healthy, 'Healthy', target_count // 2)
        
        print("\n" + "="*70)
        print(f"[COMPLETE]: {saved_d} diseased + {saved_h} healthy = {saved_d + saved_h} total")
        print("="*70)
    
    def process_category(self, images, category, target):
        """Process category with augmentation and masking"""
        out_dir = os.path.join(self.output_path, category)
        saved = 0
        
        if not images:
            print(f"No images for {category}")
            return 0
        
        # Calculate augmentations per image
        aug_per_img = target // len(images)
        
        for img_idx, img in enumerate(images):
            print(f"Processing {category} image {img_idx + 1}/{len(images)}...")
            
            # Generate augmentations
            augmented = self.augment_image_fast(img)
            
            for aug_idx, aug_img in enumerate(augmented):
                if saved >= target:
                    break
                
                # Apply masking
                masked = self.mask_image(aug_img)
                
                # Save
                fname = os.path.join(out_dir, f'{category}_{img_idx:02d}_{aug_idx:02d}.jpg')
                cv2.imwrite(fname, cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))
                saved += 1
            
            if saved >= target:
                break
        
        print(f"[DONE] {category}: Saved {saved} images\n")
        return saved

if __name__ == "__main__":
    augmentor = FastAugmentor(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset",
        r"C:\Users\tanma\OneDrive\Desktop\pbl\augmented_dataset"
    )
    augmentor.run(target_count=2000)

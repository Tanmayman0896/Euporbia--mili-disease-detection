import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

class FlowerImageProcessor:
    def __init__(self, dataset_path, num_diseased=20, num_healthy=20):
        self.dataset_path = dataset_path
        self.num_diseased = num_diseased
        self.num_healthy = num_healthy
        self.diseased_images = []
        self.healthy_images = []
        self.processed_diseased = []
        self.processed_healthy = []
        
    def load_heic_images(self):
        """Load HEIC images and convert to RGB"""
        diseased_path = os.path.join(self.dataset_path, "Diseased")
        healthy_path = os.path.join(self.dataset_path, "Healthy")
        
        print("Loading diseased images...")
        diseased_files = sorted([f for f in os.listdir(diseased_path) if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:self.num_diseased]
        
        for file in diseased_files:
            try:
                file_path = os.path.join(diseased_path, file)
                if file.lower().endswith('.heic'):
                    from PIL import Image
                    img = Image.open(file_path).convert('RGB')
                    img = np.array(img)
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.diseased_images.append(img)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        print("Loading healthy images...")
        healthy_files = sorted([f for f in os.listdir(healthy_path) if f.lower().endswith(('.heic', '.jpg', '.jpeg', '.png'))])[:self.num_healthy]
        
        for file in healthy_files:
            try:
                file_path = os.path.join(healthy_path, file)
                if file.lower().endswith('.heic'):
                    from PIL import Image
                    img = Image.open(file_path).convert('RGB')
                    img = np.array(img)
                else:
                    img = cv2.imread(file_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.healthy_images.append(img)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        
        print(f"Loaded {len(self.diseased_images)} diseased and {len(self.healthy_images)} healthy images")
        return len(self.diseased_images) > 0 and len(self.healthy_images) > 0
    
    def create_mask(self, image):
        """Create mask for flower region using HSV color space"""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Target pink/red flowers in HSV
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
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask
    
    def remove_noise(self, image, mask):
        """Remove noise and extract flower region"""
        # Apply bilateral filter for noise removal
        filtered = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Apply mask to extract flower
        result = cv2.bitwise_and(filtered, filtered, mask=mask)
        
        return result, filtered, mask
    
    def tile_image(self, image, tile_size=128):
        """Create tiles from image"""
        h, w = image.shape[:2]
        tiles = []
        
        for y in range(0, h - tile_size + 1, tile_size // 2):
            for x in range(0, w - tile_size + 1, tile_size // 2):
                tile = image[y:y + tile_size, x:x + tile_size]
                if tile.shape[:2] == (tile_size, tile_size):
                    tiles.append(tile)
        
        return tiles
    
    def process_images(self):
        """Process all images with tiling and masking"""
        print("\nProcessing images...")
        
        for i, img in enumerate(self.diseased_images):
            # Resize to standard size
            img_resized = cv2.resize(img, (512, 512))
            
            # Create mask and remove noise
            mask = self.create_mask(img_resized)
            masked_img, filtered_img, final_mask = self.remove_noise(img_resized, mask)
            
            # Tile the image
            tiles = self.tile_image(masked_img, tile_size=256)
            
            if tiles:
                self.processed_diseased.append({
                    'original': img_resized,
                    'masked': masked_img,
                    'filtered': filtered_img,
                    'mask': final_mask,
                    'tiles': tiles
                })
            
            if (i + 1) % 5 == 0:
                print(f"Processed {i + 1} diseased images")
        
        for i, img in enumerate(self.healthy_images):
            img_resized = cv2.resize(img, (512, 512))
            mask = self.create_mask(img_resized)
            masked_img, filtered_img, final_mask = self.remove_noise(img_resized, mask)
            tiles = self.tile_image(masked_img, tile_size=256)
            
            if tiles:
                self.processed_healthy.append({
                    'original': img_resized,
                    'masked': masked_img,
                    'filtered': filtered_img,
                    'mask': final_mask,
                    'tiles': tiles
                })
            
            if (i + 1) % 5 == 0:
                print(f"Processed {i + 1} healthy images")
        
        print(f"Total processed: {len(self.processed_diseased)} diseased, {len(self.processed_healthy)} healthy")
    
    def visualize_preprocessing(self, num_samples=4):
        """Visualize preprocessing steps"""
        fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4*num_samples))
        
        for i in range(min(num_samples, len(self.processed_diseased))):
            data = self.processed_diseased[i]
            
            axes[i, 0].imshow(data['original'])
            axes[i, 0].set_title(f"Diseased {i+1} - Original")
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(data['mask'], cmap='gray')
            axes[i, 1].set_title("Mask (HSV)")
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(data['filtered'])
            axes[i, 2].set_title("Filtered (Bilateral)")
            axes[i, 2].axis('off')
            
            axes[i, 3].imshow(data['masked'])
            axes[i, 3].set_title("Masked & Extracted")
            axes[i, 3].axis('off')
            
            if data['tiles']:
                axes[i, 4].imshow(data['tiles'][0])
                axes[i, 4].set_title(f"Tile 1 (256x256)")
            axes[i, 4].axis('off')
        
        plt.tight_layout()
        plt.savefig('preprocessing_visualization.png', dpi=150, bbox_inches='tight')
        print("Preprocessing visualization saved!")
        plt.close()

if __name__ == "__main__":
    processor = FlowerImageProcessor(
        r"C:\Users\tanma\OneDrive\Desktop\Euphorbia_Dataset\Euphorbia_Dataset",
        num_diseased=20,
        num_healthy=20
    )
    
    if processor.load_heic_images():
        processor.process_images()
        processor.visualize_preprocessing()

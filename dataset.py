# dataset.py

import os
from PIL import Image
from torch.utils.data import Dataset
import glob

class QualityInspectionDataset(Dataset):
    """
    Custom dataset for the industrial quality inspection task.
    Reads images from 'perfect' and 'defective' subfolders.
    """
    def __init__(self, data_dir, transform=None):
        # Store the transform function (for resizing, converting to tensor, etc.)
        self.transform = transform
        
        # Find all image paths and create a list of (image_path, label) tuples
        # Label 0: defective, Label 1: perfect
        defective_paths = glob.glob(os.path.join(data_dir, 'defective', '*'))
        perfect_paths = glob.glob(os.path.join(data_dir, 'perfect', '*'))
        
        self.image_paths = [(path, 0) for path in defective_paths] + [(path, 1) for path in perfect_paths]

    def __len__(self):
        # Returns the total number of images in the dataset
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Fetches a single image and its label from the dataset
        
        # Get the image path and label for the given index
        img_path, label = self.image_paths[idx]
        
        # Load the image using the PIL library
        # 'RGB' conversion handles grayscale or images with alpha channels
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations if they exist
        if self.transform:
            image = self.transform(image)
            
        return image, label
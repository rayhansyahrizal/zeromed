import os
import json
import shutil
import random
from PIL import Image
from tqdm import tqdm

def preprocess_dataset(source_dir, target_dir, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    Preprocess the PubMed dataset and split into train/val/test sets.
    
    Args:
        source_dir: Directory containing original dataset
        target_dir: Directory to save processed dataset
        train_ratio: Ratio of data to use for training (default: 0.7)
        val_ratio: Ratio of data to use for validation (default: 0.15)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Load captions
    with open(os.path.join(source_dir, 'captions.json'), 'r') as f:
        captions_data = json.load(f)
    
    # Get all valid image files
    image_files = []
    for entry in captions_data.values():
        img_file = entry['uuid'] + '.jpg'
        img_path = os.path.join(source_dir, 'images', img_file)
        if os.path.exists(img_path):
            try:
                # Verify image can be opened
                with Image.open(img_path) as img:
                    img.verify()
                image_files.append(img_file)
            except:
                print(f"Skipping corrupted image: {img_file}")
    
    # Shuffle and split
    random.shuffle(image_files)
    train_split = int(len(image_files) * train_ratio)
    val_split = int(len(image_files) * (train_ratio + val_ratio))
    
    train_files = image_files[:train_split]
    val_files = image_files[train_split:val_split]
    test_files = image_files[val_split:]
    
    # Create validation directory
    os.makedirs(os.path.join(target_dir, 'val', 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'val', 'captions'), exist_ok=True)
    
    # Process train set
    train_captions = {}
    print("Processing training set...")
    for img_file in tqdm(train_files):
        uuid = img_file.replace('.jpg', '')
        for idx, entry in captions_data.items():
            if entry['uuid'] == uuid:
                # Copy image
                src_img = os.path.join(source_dir, 'images', img_file)
                dst_img = os.path.join(target_dir, 'train', 'images', img_file)
                shutil.copy2(src_img, dst_img)
                
                # Add caption
                train_captions[idx] = entry
                break
    
    # Save train captions
    with open(os.path.join(target_dir, 'train', 'captions', 'captions.json'), 'w') as f:
        json.dump(train_captions, f, indent=2)
    
    # Process validation set
    val_captions = {}
    print("Processing validation set...")
    for img_file in tqdm(val_files):
        uuid = img_file.replace('.jpg', '')
        for idx, entry in captions_data.items():
            if entry['uuid'] == uuid:
                # Copy image
                src_img = os.path.join(source_dir, 'images', img_file)
                dst_img = os.path.join(target_dir, 'val', 'images', img_file)
                shutil.copy2(src_img, dst_img)
                
                # Add caption
                val_captions[idx] = entry
                break
    
    # Save validation captions
    with open(os.path.join(target_dir, 'val', 'captions', 'captions.json'), 'w') as f:
        json.dump(val_captions, f, indent=2)
    
    # Process test set
    test_captions = {}
    print("Processing test set...")
    for img_file in tqdm(test_files):
        uuid = img_file.replace('.jpg', '')
        for idx, entry in captions_data.items():
            if entry['uuid'] == uuid:
                # Copy image
                src_img = os.path.join(source_dir, 'images', img_file)
                dst_img = os.path.join(target_dir, 'test', 'images', img_file)
                shutil.copy2(src_img, dst_img)
                
                # Add caption
                test_captions[idx] = entry
                break
    
    # Save test captions
    with open(os.path.join(target_dir, 'test', 'captions', 'captions.json'), 'w') as f:
        json.dump(test_captions, f, indent=2)
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"Total images: {len(image_files)}")
    print(f"Training set: {len(train_files)} images")
    print(f"Validation set: {len(val_files)} images")
    print(f"Test set: {len(test_files)} images")

if __name__ == "__main__":
    source_dir = "/home/rayhan/zero-med/Datasets/pubmed_set"
    target_dir = "/home/rayhan/zero-med/Datasets/pubmed_processed_with_val"
    
    # Create main directory structure
    os.makedirs(os.path.join(target_dir, 'train', 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'train', 'captions'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'test', 'images'), exist_ok=True)
    os.makedirs(os.path.join(target_dir, 'test', 'captions'), exist_ok=True)
    
    print("Starting dataset preprocessing...")
    preprocess_dataset(source_dir, target_dir)
    print("Done!")

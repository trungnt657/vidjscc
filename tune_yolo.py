import os
import shutil
import glob
import cv2
import pandas as pd
import yaml
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from pathlib import Path

# --- CONFIGURATION ---
DATASET_ROOT = "BrackishMOT"  # Path to your downloaded BrackishMOT folder
OUTPUT_DIR = "yolo_brackish_dataset" # Where to create the YOLO-ready data
IMG_SIZE = 640
BATCH_SIZE = 16
EPOCHS = 50
MODEL_WEIGHTS = "yolo11n.pt" # Start with Nano, use 'yolov8s.pt' for better accuracy

# Class mapping: MOT GT usually uses arbitrary numbers.
# BrackishMOT typically: 1=fish, 2=crab, etc.
# This will be populated automatically by scanning the dataset
TARGET_CLASS_MAPPING = {}
CLASS_NAMES = []

def discover_classes():
    """
    Scans all gt.txt files in the dataset to find unique class IDs.
    Returns a mapping from original ID to YOLO ID (0-indexed) and a list of class names.
    """
    print(f"--- Scanning dataset to discover classes ---")
    unique_classes = set()
    
    # Check both train and test folders
    for split in ['train', 'test']:
        split_path = os.path.join(DATASET_ROOT, split)
        if not os.path.exists(split_path):
            continue
            
        sequences = [f.path for f in os.scandir(split_path) if f.is_dir()]
        for seq_dir in sequences:
            gt_file = os.path.join(seq_dir, 'gt', 'gt.txt')
            if not os.path.exists(gt_file):
                continue
                
            try:
                # Read only the class column (index 7) to save memory/time
                # Format: frame, id, x1, y1, w, h, conf, cls, vis
                df = pd.read_csv(gt_file, header=None)
                if df.shape[1] >= 8:
                    unique_classes.update(df.iloc[:, 7].unique())
            except Exception:
                continue
    
    sorted_classes = sorted(list(unique_classes))
    mapping = {cls_id: idx for idx, cls_id in enumerate(sorted_classes)}
    names = [f"Class_{cls_id}" for cls_id in sorted_classes]
    
    print(f"Discovered {len(sorted_classes)} classes: {sorted_classes}")
    print(f"Auto-generated mapping: {mapping}")
    
    return mapping, names

def convert_mot_to_yolo():
    global TARGET_CLASS_MAPPING, CLASS_NAMES
    
    # Auto-discover classes if not manually set
    if not TARGET_CLASS_MAPPING:
        TARGET_CLASS_MAPPING, CLASS_NAMES = discover_classes()

    print(f"--- Converting {DATASET_ROOT} to YOLO format in {OUTPUT_DIR} ---")
    
    # 1. Setup Directories
    for split in ['train', 'val']: # We'll use 'test' folder as 'val'
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    # 2. Map Brackish splits to YOLO splits
    # Brackish structure usually: train/ and test/
    split_mapping = {
        'train': 'train',
        'test': 'val' # We use the Brackish test set as validation
    }

    for mot_split, yolo_split in split_mapping.items():
        split_path = os.path.join(DATASET_ROOT, mot_split)
        if not os.path.exists(split_path):
            print(f"Warning: {split_path} not found, skipping.")
            continue

        sequences = [f.path for f in os.scandir(split_path) if f.is_dir()]
        
        for seq_dir in sequences:
            seq_name = os.path.basename(seq_dir)
            img_dir = os.path.join(seq_dir, 'img1')
            gt_file = os.path.join(seq_dir, 'gt', 'gt.txt')
            
            if not os.path.exists(gt_file): 
                # Some test sequences might not have GT public, skip them
                continue

            # Read GT
            # Format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, vis
            try:
                df = pd.read_csv(gt_file, header=None)
            except Exception:
                continue
                
            # Rename columns for clarity
            df.columns = ['frame', 'id', 'x1', 'y1', 'w', 'h', 'conf', 'cls', 'vis']
            
            # Get image dimensions (read first image)
            first_img = glob.glob(os.path.join(img_dir, '*.jpg'))[0]
            img = cv2.imread(first_img)
            img_h, img_w = img.shape[:2]

            # Group by frame
            grouped = df.groupby('frame')
            
            images = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
            
            print(f"Processing {seq_name} ({len(images)} frames)...")
            
            for img_path in tqdm(images, leave=False):
                frame_name = os.path.basename(img_path)
                frame_id = int(os.path.splitext(frame_name)[0]) # e.g., 000001 -> 1
                
                # Define Output Paths (Flattening structure: SeqName_FrameName)
                out_name = f"{seq_name}_{frame_name}"
                out_img_path = os.path.join(OUTPUT_DIR, 'images', yolo_split, out_name)
                out_lbl_path = os.path.join(OUTPUT_DIR, 'labels', yolo_split, out_name.replace('.jpg', '.txt'))
                
                # Copy Image
                shutil.copy(img_path, out_img_path)
                
                # Create Label File
                if frame_id in grouped.groups:
                    frame_data = grouped.get_group(frame_id)
                    
                    with open(out_lbl_path, 'w') as f:
                        for _, row in frame_data.iterrows():
                            # Filter: You can add logic here to skip specific classes
                            # row['cls'] in Brackish is usually 1, 2...
                            brackish_class_id = int(row['cls'])
                            
                            if brackish_class_id not in TARGET_CLASS_MAPPING:
                                continue
                                
                            yolo_class_id = TARGET_CLASS_MAPPING[brackish_class_id]
                            
                            # Convert MOT (TopLeft XYWH) to YOLO (Center XYWH Normalized)
                            x1, y1, w, h = row['x1'], row['y1'], row['w'], row['h']
                            
                            # Normalize
                            x_center = (x1 + w / 2) / img_w
                            y_center = (y1 + h / 2) / img_h
                            norm_w = w / img_w
                            norm_h = h / img_h
                            
                            # Clip to [0, 1] to prevent errors
                            x_center = max(0.0, min(1.0, x_center))
                            y_center = max(0.0, min(1.0, y_center))
                            norm_w = max(0.0, min(1.0, norm_w))
                            norm_h = max(0.0, min(1.0, norm_h))
                            
                            # Write line
                            f.write(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")
                else:
                    # Create empty file for frames with no objects (Important for YOLO background learning)
                    open(out_lbl_path, 'w').close()

    print("conversion Complete.")

def create_dataset_yaml():
    """Creates the yaml file required by Ultralytics"""
    global CLASS_NAMES
    
    # Ensure we have class names
    if not CLASS_NAMES:
        # Try to discover them
        _, CLASS_NAMES = discover_classes()
        
    # Fallback if discovery failed or returned nothing
    if not CLASS_NAMES:
        CLASS_NAMES = ['fish']
    
    yaml_content = {
        'path': os.path.abspath(OUTPUT_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(CLASS_NAMES),
        'names': CLASS_NAMES
    }
    
    yaml_path = os.path.join(OUTPUT_DIR, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    return yaml_path

def train_yolo():
    # 1. Check if data needs conversion
    if not os.path.exists(OUTPUT_DIR) or not os.listdir(OUTPUT_DIR):
        convert_mot_to_yolo()
    
    yaml_path = create_dataset_yaml()
    
    print("\n--- Starting YOLO Fine-Tuning ---")
    # 2. Load Model
    model = YOLO(MODEL_WEIGHTS)
    
    # 3. Train
    results = model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=10,      # Stop if no improvement for 10 epochs
        name='yolo_brackish_finetune', # Name of the run folder
        device=0,         # Use GPU 0
        verbose=True,
        augment=True,     # Use standard YOLO augmentations (Mosaic, etc.)
        lr0=0.01          # Initial Learning Rate
    )
    
    print(f"Training Complete. Best model saved at: {results.save_dir}/weights/best.pt")
    return f"{results.save_dir}/weights/best.pt"

if __name__ == "__main__":
    # Step 1 & 2: Convert Data and Train
    best_weights_path = train_yolo()
    
    print("\n" + "="*50)
    print("INTEGRATION INSTRUCTIONS")
    print("="*50)
    print(f"Update your SemanticEncoder config with:")
    print(f"yolo_weights='{best_weights_path}'")
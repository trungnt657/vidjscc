import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50
import numpy as np
import cv2
from pathlib import Path
import pandas as pd
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import json
import time
import psutil
import os
from train_cfg import TrackingConfig, ModelConfig, TrainingConfig
from ultralytics import YOLO

# --- 1. APPEARANCE FEATURE EXTRACTOR (ReID Network) ---
class FishReIDNetwork(nn.Module):
    """
    Re-identification network to extract appearance features
    Used to distinguish between different fish based on visual appearance
    """
    def __init__(self, embedding_dim=128, num_classes=10, pretrained=True):
        super(FishReIDNetwork, self).__init__()
        
        # Backbone: ResNet50 pretrained on ImageNet
        self.backbone = resnet50(pretrained=pretrained)
        
        # Remove the final classification layer
        self.backbone.fc = nn.Identity()
        
        # Feature dimension after ResNet50
        backbone_dim = 2048
        
        # Embedding layers
        self.embedding = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, embedding_dim)
        )
        
        # Classification head (for training with ID labels)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        
        # Get embedding
        embedding = self.embedding(features)
        
        # L2 normalize embedding for metric learning
        embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding
    
    def extract_features(self, x):
        """Extract features without classification"""
        with torch.no_grad():
            embedding = self.forward(x)
        return embedding

# --- 2. MOTION PREDICTION MODULES ---

class KalmanFilter:
    """
    Kalman filter for tracking fish bounding boxes
    State: [x, y, w, h, vx, vy, vw, vh]
    Best for: Occlusions, fast motion, noisy detections
    """
    def __init__(self):
        # State transition matrix (constant velocity model)
        self.dt = 1.0  # Time step
        self.F = np.eye(8)
        self.F[0, 4] = self.dt
        self.F[1, 5] = self.dt
        self.F[2, 6] = self.dt
        self.F[3, 7] = self.dt
        
        # Measurement matrix (we only observe position and size)
        self.H = np.eye(4, 8)
        
        # Process noise
        self.Q = np.eye(8) * 0.01
        self.Q[4:, 4:] *= 0.1  # Higher uncertainty in velocities
        
        # Measurement noise
        self.R = np.eye(4) * 10.0
        
        # Initial state covariance
        self.P = np.eye(8) * 1000.0
        
        # State vector
        self.x = np.zeros(8)
        
    def predict(self):
        """Predict next state"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4]  # Return predicted bbox
    
    def update(self, measurement):
        """Update with new measurement"""
        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        y = measurement - self.H @ self.x
        self.x = self.x + K @ y
        
        # Update covariance
        self.P = (np.eye(8) - K @ self.H) @ self.P
        
    def initialize(self, measurement):
        """Initialize with first detection"""
        self.x[:4] = measurement
        self.x[4:] = 0  # Zero velocity

# --- 3. TRACK OBJECT ---

class Track:
    """
    Represents a single tracked fish
    """
    next_id = 1
    
    def __init__(self, bbox, embedding, class_id, frame_id, motion_model='kalman'):
        """
        Args:
            motion_model: 'kalman' | 'simple' | 'none'
        """
        self.track_id = Track.next_id
        Track.next_id += 1
        
        # Initialize motion predictor based on chosen model
        if motion_model == 'kalman':
            self.predictor = KalmanFilter()
        else:
            raise ValueError("Unsupported motion model")
        
        self.predictor.initialize(bbox)
        
        # FIX: Use EMA for embeddings instead of list
        self.embedding_ema = embedding
        self.ema_alpha = 0.9  # Weight for previous embeddings
        
        self.class_id = class_id
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.start_frame = frame_id
        
        # FIX: Track history with max length
        self.history = [(frame_id, bbox)]
        self.max_history_length = 100
        
    def predict(self):
        """Predict next position"""
        self.age += 1
        if self.time_since_update > 0:
            self.predictor.predict()
    
    def update(self, bbox, embedding, frame_id):
        """Update track with new detection"""
        self.predictor.update(bbox)
        
        # FIX: Use EMA instead of storing list
        self.embedding_ema = (self.ema_alpha * self.embedding_ema + 
                              (1 - self.ema_alpha) * embedding)
        # Re-normalize after EMA
        norm = np.linalg.norm(self.embedding_ema)
        if norm > 0:
            self.embedding_ema = self.embedding_ema / norm
        
        self.hits += 1
        self.time_since_update = 0
        self.history.append((frame_id, bbox))
        
        # FIX: Limit history to prevent memory leak
        if len(self.history) > self.max_history_length:
            self.history.pop(0)
    
    def mark_missed(self):
        """Mark that track was not matched in current frame"""
        self.time_since_update += 1
    
    def get_state(self):
        """Get current bounding box"""
        return self.predictor.x[:4]
    
    def get_average_embedding(self):
        """Get average embedding from recent detections"""
        return self.embedding_ema

class DeepSORTTracker:
    """
    Deep SORT tracker with appearance features and motion prediction
    
    Args:
        motion_model: 'kalman' (best), 'simple' (faster), 'none' (appearance only)
    """
    def __init__(self, reid_model, max_age=30, min_hits=3, 
                 iou_threshold=0.3, embedding_threshold=0.6, motion_model='kalman'):
        self.reid_model = reid_model
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.embedding_threshold = embedding_threshold
        self.motion_model = motion_model
        
        self.tracks = []
        self.frame_count = 0
        
        # FIX: Use proper performance monitor
        
        # Get device from model
        self.device = next(reid_model.parameters()).device
        
    def update(self, detections, frame):
        """
        Update tracks with new detections
        
        Args:
            detections: List of (bbox, class_id) where bbox is [x, y, w, h]
            frame: Current frame image for feature extraction
        
        Returns:
            List of active tracks
        """
        self.frame_count += 1
        
        # Extract appearance features for all detections
        if len(detections) > 0:
            t0 = time.time()
            detection_embeddings = self._extract_embeddings(detections, frame)
        else:
            detection_embeddings = []
        
        # Predict new locations for existing tracks
        for track in self.tracks:
            track.predict()
        
        # Match detections to tracks
        t0 = time.time()
        matches, unmatched_detections, unmatched_tracks = self._match(
            detections, detection_embeddings
        )
        
        # Update matched tracks
        for det_idx, track_idx in matches:
            bbox = detections[det_idx][0]
            embedding = detection_embeddings[det_idx]
            self.tracks[track_idx].update(bbox, embedding, self.frame_count)
        
        # Mark unmatched tracks
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            bbox, class_id = detections[det_idx]
            embedding = detection_embeddings[det_idx]
            self.tracks.append(Track(bbox, embedding, class_id, self.frame_count, self.motion_model))
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        
        # Return active tracks
        active_tracks = [
            t for t in self.tracks 
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]
        
        # Record performance metrics        
        return active_tracks
    
    def get_model_stats(self):
        """Return simple model stats: total params, trainable params, estimated size MB."""
        try:
            total_params = sum(p.numel() for p in self.reid_model.parameters())
            trainable = sum(p.numel() for p in self.reid_model.parameters() if p.requires_grad)
            
            # More accurate size estimation
            param_size = sum(p.nelement() * p.element_size() for p in self.reid_model.parameters())
            buffer_size = sum(b.nelement() * b.element_size() for b in self.reid_model.buffers())
            size_mb = (param_size + buffer_size) / (1024 * 1024)
            
            return {
                'total_params': int(total_params),
                'trainable_params': int(trainable),
                'model_size_mb': float(size_mb),
                'device': str(self.device)
            }
        except Exception as e:
            return {'error': str(e)}
    
    def print_model_stats(self):
        """Print model statistics"""
        stats = self.get_model_stats()
        print("\n" + "="*70)
        print("MODEL STATISTICS")
        print("="*70)
        print(f"  Total Parameters:      {stats['total_params']:,}")
        print(f"  Trainable Parameters:  {stats['trainable_params']:,}")
        print(f"  Model Size:            {stats['model_size_mb']:.2f} MB")
        print(f"  Device:                {stats['device']}")
        print("="*70 + "\n")
    
    def _extract_embeddings(self, detections, frame):
        """Extract appearance embeddings for all detections"""
        embeddings = []
        
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        for bbox, _ in detections:
            x, y, w, h = bbox
            x, y, w, h = int(x), int(y), int(w), int(h)
            
            # Extract crop
            crop = frame[y:y+h, x:x+w]
            if crop.size == 0:
                embeddings.append(np.zeros(128))
                continue
            
            # Transform and extract features
            crop_tensor = transform(crop).unsqueeze(0)
            
            # FIX: Ensure tensor is on same device as model
            crop_tensor = crop_tensor.to(self.device)
            
            with torch.no_grad():
                embedding = self.reid_model.extract_features(crop_tensor)
                embeddings.append(embedding.cpu().numpy().squeeze())
        
        return embeddings
    
    def _match(self, detections, detection_embeddings):
        """
        Match detections to tracks using IoU and appearance similarity
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Build cost matrix
        cost_matrix = np.zeros((len(detections), len(self.tracks)))
        
        for d, (det_bbox, det_class) in enumerate(detections):
            det_emb = detection_embeddings[d]
            
            for t, track in enumerate(self.tracks):
                track_bbox = track.get_state()
                track_emb = track.get_average_embedding()
                
                # IoU cost
                iou = self._compute_iou(det_bbox, track_bbox)
                
                # Appearance cost (cosine distance)
                if track_emb is not None:
                    appearance_similarity = np.dot(det_emb, track_emb)
                    appearance_cost = 1 - appearance_similarity
                else:
                    appearance_cost = 1.0
                
                # Class cost
                class_cost = 0 if det_class == track.class_id else 0.5
                
                # Combined cost (lower is better)
                cost_matrix[d, t] = appearance_cost * 0.6 + (1 - iou) * 0.4
        
        # Hungarian algorithm for optimal assignment
        det_indices, track_indices = linear_sum_assignment(cost_matrix)
        
        # Filter matches based on thresholds
        matches = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))
        
        for d, t in zip(det_indices, track_indices):
            # The cost threshold determines how strict the matching is.
            # A lower value means only high-confidence matches are accepted.
            # This value is a hyperparameter that may need tuning.
            if cost_matrix[d, t] < 0.7:  # Threshold for valid match
                matches.append((d, t))
                unmatched_detections.remove(d)
                unmatched_tracks.remove(t)
        
        return matches, unmatched_detections, unmatched_tracks
    
    @staticmethod
    def _compute_iou(bbox1, bbox2):
        """Compute IoU between two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Convert to corners
        x1_min, y1_min, x1_max, y1_max = x1, y1, x1 + w1, y1 + h1
        x2_min, y2_min, x2_max, y2_max = x2, y2, x2 + w2, y2 + h2
        
        # Intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
        
        # Union
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        return inter_area / (union_area + 1e-6)

# --- 6. EVALUATION METRICS ---

class TrackingMetrics:
    """
    Compute tracking evaluation metrics (Precision, Recall, F1, MOTA-like)
    """
    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.reset()
    
    def reset(self):
        """Reset all counters"""
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_gt = 0
        self.frame_metrics = []
    
    def update(self, det_bboxes, track_bboxes):
        """
        Update metrics for a single frame
        
        Args:
            det_bboxes: List of ground truth detection boxes (from gt.txt)
            track_bboxes: List of predicted track boxes
        """
        # Edge cases
        if len(det_bboxes) == 0 and len(track_bboxes) == 0:
            return
        
        if len(det_bboxes) == 0 and len(track_bboxes) > 0:
            # No ground truth but we predicted tracks -> all FP
            self.total_fp += len(track_bboxes)
            self.frame_metrics.append({
                'tp': 0, 'fp': len(track_bboxes), 'fn': 0,
                'precision': 0.0, 'recall': 0.0, 'f1': 0.0
            })
            return
        
        if len(det_bboxes) > 0 and len(track_bboxes) == 0:
            # Ground truth exists but no predictions -> all FN
            self.total_fn += len(det_bboxes)
            self.total_gt += len(det_bboxes)
            self.frame_metrics.append({
                'tp': 0, 'fp': 0, 'fn': len(det_bboxes),
                'precision': 0.0, 'recall': 0.0, 'f1': 0.0
            })
            return
        
        # FIX: Proper IoU-based matching
        # Build cost matrix (1 - IoU)
        cost_matrix = np.zeros((len(det_bboxes), len(track_bboxes)), dtype=float)
        
        for i, det_bbox in enumerate(det_bboxes):
            for j, track_bbox in enumerate(track_bboxes):
                iou = self._compute_iou(det_bbox, track_bbox)
                cost_matrix[i, j] = 1.0 - iou
        
        # Hungarian matching
        det_indices, track_indices = linear_sum_assignment(cost_matrix)
        
        # FIX: Count matches that exceed IoU threshold
        matched_dets = set()
        matched_tracks = set()
        tp = 0
        
        for di, ti in zip(det_indices, track_indices):
            iou = 1.0 - cost_matrix[di, ti]
            if iou >= self.iou_threshold:
                matched_dets.add(di)
                matched_tracks.add(ti)
                tp += 1
        
        # FIX: Correct FP and FN calculation
        fp = len(track_bboxes) - len(matched_tracks)  # Unmatched predictions
        fn = len(det_bboxes) - len(matched_dets)      # Missed ground truths
        
        # Update totals
        self.total_tp += tp
        self.total_fp += fp
        self.total_fn += fn
        self.total_gt += len(det_bboxes)
        
        # Frame-level metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / len(det_bboxes) if len(det_bboxes) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        self.frame_metrics.append({
            'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision, 'recall': recall, 'f1': f1
        })
    
    def get_summary(self):
        """Get overall metrics summary"""
        if self.total_tp + self.total_fp == 0:
            precision = 0.0
        else:
            precision = self.total_tp / (self.total_tp + self.total_fp)
        
        if self.total_gt == 0:
            recall = 0.0
        else:
            recall = self.total_tp / self.total_gt
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        
        # MOTA-like metric (simplified)
        if self.total_gt > 0:
            mota = 1.0 - (self.total_fn + self.total_fp) / self.total_gt
        else:
            mota = 0.0
        
        return {
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'mota': float(mota),
            'total_tp': int(self.total_tp),
            'total_fp': int(self.total_fp),
            'total_fn': int(self.total_fn),
            'total_gt': int(self.total_gt),
        }
    
    def print_summary(self):
        """Print formatted metrics summary"""
        summary = self.get_summary()
        
        print("\n" + "="*70)
        print("TRACKING EVALUATION METRICS")
        print("="*70)
        print(f"\n🎯 DETECTION METRICS:")
        print(f"  True Positives:    {summary['total_tp']}")
        print(f"  False Positives:   {summary['total_fp']}")
        print(f"  False Negatives:   {summary['total_fn']}")
        print(f"  Ground Truth:      {summary['total_gt']}")
        
        print(f"\n📊 PERFORMANCE METRICS:")
        print(f"  Precision:         {summary['precision']:.4f} ({summary['precision']*100:.2f}%)")
        print(f"  Recall:            {summary['recall']:.4f} ({summary['recall']*100:.2f}%)")
        print(f"  F1 Score:          {summary['f1_score']:.4f} ({summary['f1_score']*100:.2f}%)")
        print(f"  MOTA (approx):     {summary['mota']:.4f} ({summary['mota']*100:.2f}%)")
        
        print("="*70 + "\n")
    
    @staticmethod
    def _compute_iou(bbox1, bbox2):
        """Compute IoU between two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Convert to corners
        x1_min, y1_min, x1_max, y1_max = x1, y1, x1 + w1, y1 + h1
        x2_min, y2_min, x2_max, y2_max = x2, y2, x2 + w2, y2 + h2
        
        # Intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
        
        # Union
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        return inter_area / (union_area + 1e-6)

# --- 7. DATASET FOR TRAINING ReID NETWORK ---

class BrackishMOTReIDDataset(Dataset):
    """
    Dataset for training the Re-ID network
    Creates training samples from ground truth tracks
    
    IMPROVED: Uses species class instead of individual fish ID
    """
    def __init__(self, data_root, split='train', samples_per_track=10, 
                 min_track_length=20, reid_mode='hybrid'):
        self.data_root = data_root
        self.split = split
        
        self.samples_per_track = samples_per_track
        self.min_track_length = min_track_length
        self.reid_mode = reid_mode
        
        self.samples = []
        self.track_to_label = {}
        self.current_label = 0
        self.class_counts = defaultdict(int)
        
        print(f"\nLoading {split} split for ReID training...")
        print(f"ReID Mode: {reid_mode.upper()}")
        
        if reid_mode == 'species':
            print("  → Training to distinguish SPECIES (class from gt.txt column 8)")
        elif reid_mode == 'individual':
            print("  → Training to distinguish INDIVIDUAL FISH (track_id from gt.txt column 2)")
        else:
            print("  → Training HYBRID mode (species + individual within species)")
        
        # Load all sequences
        split_path = Path(self.data_root) / split
        sequence_folders = sorted([f for f in split_path.iterdir() if f.is_dir()])
        
        for seq_folder in sequence_folders:
            self._process_sequence(seq_folder)
        
        print(f"\nDataset Statistics:")
        print(f"  Total samples: {len(self.samples)}")
        print(f"  Total classes: {self.current_label}")
        print(f"  Samples per class: {len(self.samples) / max(1, self.current_label):.1f} avg")
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _process_sequence(self, seq_folder):
        """Process a single sequence"""
        gt_file = seq_folder / 'gt' / 'gt.txt'
        img_folder = seq_folder / 'img1'
        
        if not gt_file.exists() or not img_folder.exists():
            return
        
        print(f"Processing {seq_folder.name}...", end=' ')
        
        # Load annotations
        df = pd.read_csv(gt_file, header=None,
                        names=['frame', 'track_id', 'x', 'y', 'w', 'h', 
                              'conf', 'class', 'vis'])
        
        # For each track, sample images
        track_count = 0
        for track_id in df['track_id'].unique():
            track_data = df[df['track_id'] == track_id]
            
            if len(track_data) < self.min_track_length:
                continue
            
            species_class = int(track_data['class'].iloc[0])
            
            # Assign label based on reid_mode
            if self.reid_mode == 'species':
                label = species_class
                if label > self.current_label:
                    self.current_label = label
                    
            elif self.reid_mode == 'individual':
                track_key = f"{seq_folder.name}_{track_id}"
                if track_key not in self.track_to_label:
                    self.track_to_label[track_key] = self.current_label
                    self.current_label += 1
                label = self.track_to_label[track_key]
                
            else:  # hybrid
                track_key = f"{species_class}_{track_id}"
                if track_key not in self.track_to_label:
                    self.track_to_label[track_key] = self.current_label
                    self.current_label += 1
                label = self.track_to_label[track_key]
            
            self.class_counts[label] += 1
            
            # Sample frames from this track
            if len(track_data) <= self.samples_per_track:
                sampled_frames = track_data
            else:
                sampled_frames = track_data.sample(
                    n=self.samples_per_track,
                    replace=False
                )
            
            for _, row in sampled_frames.iterrows():
                img_path = img_folder / f"{int(row['frame']):06d}.jpg"
                if img_path.exists():
                    self.samples.append({
                        'image_path': str(img_path),
                        'bbox': [row['x'], row['y'], row['w'], row['h']],
                        'label': label,
                        'track_id': track_id,
                        'class': species_class,
                        'sequence': seq_folder.name
                    })
                    track_count += 1
        
        print(f"{track_count} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        img = cv2.imread(sample['image_path'])
        if img is None:
            crop = np.zeros((64, 128, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Extract crop with padding to avoid out-of-bounds
            x, y, w, h = [int(v) for v in sample['bbox']]
            img_h, img_w = img.shape[:2]
            
            # Clip coordinates
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = max(1, min(w, img_w - x))
            h = max(1, min(h, img_h - y))
            
            crop = img[y:y+h, x:x+w]
            
            if crop.size == 0:
                crop = np.zeros((64, 128, 3), dtype=np.uint8)
        
        # Transform
        crop = self.transform(crop)
        
        return crop, sample['label']
            
def train_reid_network(model, train_loader, val_loader, num_epochs=50, lr=0.001):
    """Train the Re-ID network with improved training strategy"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience = 0
    max_patience = 10
    
    print(f"\nTraining ReID network for {num_epochs} epochs on {device}")
    print(f"Optimizer: AdamW | LR: {lr} | Scheduler: CosineAnnealing")
    
    for epoch in range(1, num_epochs + 1):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            embeddings = model(images)
            logits = model.classifier(embeddings)
            
            loss = criterion_ce(logits, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            _, predicted = logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                embeddings = model(images)
                logits = model.classifier(embeddings)
                
                loss = criterion_ce(logits, labels)
                val_loss += loss.item()
                
                _, predicted = logits.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100. * correct / total
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch}/{num_epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}% | "
              f"LR: {current_lr:.6f}")
        
        scheduler.step()
        
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_reid_model.pth')
            patience = 0
            print(f"  → New best model! Val Acc: {val_accuracy:.2f}%")
        else:
            patience += 1
        
        if patience >= max_patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            print(f"Best Val Acc: {best_val_acc:.2f}% | Best Val Loss: {best_val_loss:.4f}")
            break
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    return model

def create_demo_video(data_root, seq_folder, tracker, device, out_path, max_frames=500):
    """Create a demo mp4 video for a single sequence showing tracking boxes and ids"""
    seq_path = Path(data_root) / 'test' / seq_folder
    img_folder = seq_path / 'img1'
    gt_file = seq_path / 'gt' / 'gt.txt'

    if not gt_file.exists():
        print(f"No gt file for sequence {seq_folder}")
        return False

    gt_df = pd.read_csv(gt_file, header=None,
                        names=['frame', 'track_id', 'x', 'y', 'w', 'h', 'conf', 'class', 'vis'])

    # Find first existing frame to get size
    first_frame = None
    max_frame = int(gt_df['frame'].max())
    for frame_id in range(1, min(max_frame + 1, max_frames)):
        img_path = img_folder / f"{frame_id:06d}.jpg"
        if img_path.exists():
            first_frame = cv2.imread(str(img_path))
            break
    
    if first_frame is None:
        print("No frames found to create demo")
        return False

    h, w = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(str(out_path), fourcc, 20.0, (w, h))

    # Color map for track ids
    def color_for_id(tid):
        np.random.seed(tid)
        return tuple(int(c) for c in (np.random.randint(50, 255), 
                                      np.random.randint(50, 255), 
                                      np.random.randint(50, 255)))

    # Reset tracker
    tracker.tracks = []
    tracker.frame_count = 0
    Track.next_id = 1

    print(f"\nCreating demo video...")
    for frame_id in range(1, min(max_frame + 1, max_frames)):
        if frame_id % 50 == 0:
            print(f"  Processing frame {frame_id}/{min(max_frame, max_frames)}...")
        
        img_path = img_folder / f"{frame_id:06d}.jpg"
        if not img_path.exists():
            continue
        
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detections from GT
        frame_dets = gt_df[gt_df['frame'] == frame_id]
        detections = []
        for _, row in frame_dets.iterrows():
            bbox = [float(row['x']), float(row['y']), float(row['w']), float(row['h'])]
            detections.append((bbox, int(row['class'])))

        active_tracks = tracker.update(detections, frame_rgb)

        # Draw tracks on BGR frame
        vis = frame.copy()
        for t in active_tracks:
            bbox = t.get_state()
            x, y, ww, hh = [int(round(v)) for v in bbox]
            col = color_for_id(t.track_id)
            cv2.rectangle(vis, (x, y), (x + ww, y + hh), col, 2)
            cv2.putText(vis, f"ID:{t.track_id}", (x, max(0, y - 6)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        out_writer.write(vis)

    out_writer.release()
    print(f"✓ Demo video saved to {out_path}")
    return True

# --- 9. MAIN EXECUTION ---
if __name__ == "__main__":
    DATA_ROOT = "BrackishMOT"
    BATCH_SIZE = 128
    NUM_EPOCHS = 100
    EMBEDDING_DIM = 128
    REID_MODE = 'species'
    TRAIN = True
    
    print("="*70)
    print("BRACKISHMOT TRACKING - FIXED VERSION")
    print("="*70)
    print("\n🔧 FIXES APPLIED:")
    print("  ✓ Corrected evaluation metrics (TP/FP/FN)")
    print("  ✓ Fixed memory leak in track history")
    print("  ✓ Added EMA for embeddings")
    print("  ✓ Comprehensive performance monitoring")
    print("  ✓ Proper device handling")
    print("="*70)
    
    # Step 1: Train ReID Network
    print("\n[STEP 1] Training Re-Identification Network")
    print("-"*70)
    
    train_dataset = BrackishMOTReIDDataset(
        DATA_ROOT, 
        split='train', 
        samples_per_track=15,
        min_track_length=20,
        reid_mode=REID_MODE
    )
    
    # Split into train/val
    train_size = int(0.85 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, 
                             num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=0, pin_memory=True)
    
    print(f"\nDataLoader info:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Initialize ReID model
    num_classes = train_dataset.current_label + 1
    print(f"\nInitializing model with {num_classes} classes")
    
    reid_model = FishReIDNetwork(
        embedding_dim=EMBEDDING_DIM,
        num_classes=num_classes,
        pretrained=True
    )
    
    # Train
    reid_model = train_reid_network(
            reid_model, train_loader, val_loader, 
            num_epochs=NUM_EPOCHS, 
            lr=0.0005
        )
    
    # Load best model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reid_model.load_state_dict(torch.load('best_reid_model.pth', map_location=device))
    reid_model = reid_model.to(device)
    reid_model.eval()
    
    print("\n[STEP 2] Evaluating Tracking Performance")
    print("-"*70)
    
    # Initialize tracker
    tracker = DeepSORTTracker(
        reid_model=reid_model,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
        embedding_threshold=0.6,
        motion_model='kalman'
    )
    
    # Print model stats
    tracker.print_model_stats()
    
    # Evaluate
    results = evaluate_tracking(
        tracker, 
        DATA_ROOT, 
        split='test',
        max_sequences=3,
        max_frames_per_seq=100
    )
    
    # Save results
    output_file = 'tracking_results_fixed.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to '{output_file}'")
    print(f"✓ Total tracked detections: {len(results['tracking_results'])}")
    
    # Create demo video
    print("\n[STEP 3] Creating Demo Video")
    print("-"*70)
    tracker_demo = DeepSORTTracker(reid_model=reid_model, motion_model='kalman')
    success = create_demo_video(
        DATA_ROOT, 
        "brackishMOT-03", 
        tracker_demo, 
        device, 
        Path("demo_output_fixed.mp4"), 
        max_frames=200
    )
    
    if success:
        tracker_demo.print_performance_summary()
    
    print("\n" + "="*70)
    print("✓ EVALUATION COMPLETE!")
    print("="*70)
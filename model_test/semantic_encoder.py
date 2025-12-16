import cv2
import numpy as np
import torch
from ultralytics import YOLO
# Assumes your tracking module is available
from tracking import DeepSORTTracker, FishReIDNetwork 
from train_cfg import TrackingConfig, ModelConfig, TrainingConfig

class SemanticEncoder:
    def __init__(self, tracker, config: TrackingConfig):
        self.tracker = tracker
        self.cfg = config
        # Initialize YOLO with config path
        self.detector = YOLO(config.yolo_weights)
        
    def encode(self, frame):
        orig_h, orig_w = frame.shape[:2]
        target_w, target_h = self.cfg.model_input_size
        scale_x = target_w / orig_w
        scale_y = target_h / orig_h
        
        # Detect
        results = self.detector(frame, verbose=False, conf=self.cfg.conf_threshold)[0]
        detections = []
        if results.boxes:
            for box in results.boxes:
                cx, cy, w, h = box.xywh[0].cpu().numpy()
                detections.append(([cx - w/2, cy - h/2, w, h], int(box.cls[0])))
        
        # Track
        active_tracks = self.tracker.update(detections, frame)
        
        # Split
        frame_resized = cv2.resize(frame, self.cfg.model_input_size)
        bg_mask = np.zeros((target_h, target_w), dtype=np.uint8)
        objects_payload = []
        
        for track in active_tracks:
            tx, ty, tw, th = track.get_state()
            x_int, y_int = int(max(0, tx)), int(max(0, ty))
            w_int, h_int = int(min(tw, orig_w - x_int)), int(min(th, orig_h - y_int))
            
            if w_int <= 0 or h_int <= 0: continue
            
            patch = frame[y_int:y_int+h_int, x_int:x_int+w_int].copy()
            patch_resized = cv2.resize(patch, self.cfg.patch_size)
            
            scaled_x = int(tx * scale_x)
            scaled_y = int(ty * scale_y)
            scaled_w = int(tw * scale_x)
            scaled_h = int(th * scale_y)
            
            objects_payload.append({
                'id': track.track_id,
                'bbox_scaled': [scaled_x, scaled_y, scaled_w, scaled_h],
                'patch': patch_resized
            })
            cv2.rectangle(bg_mask, (scaled_x, scaled_y), (scaled_x+scaled_w, scaled_y+scaled_h), 255, -1)
            
        background = frame_resized.copy()
        background[bg_mask > 0] = 0
        
        return {'background': background, 'objects': objects_payload}

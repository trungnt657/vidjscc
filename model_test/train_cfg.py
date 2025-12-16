from dataclasses import dataclass

@dataclass
class TrackingConfig:
    # YOLO Detection
    yolo_weights: str = 'best.pt'
    conf_threshold: float = 0.4     # Minimum confidence to detect a fish
    
    # DeepSORT Logic
    max_age: int = 30               # Frames to keep a track alive without detection
    min_hits: int = 3               # Min detections before confirming a track
    iou_threshold: float = 0.3      # Overlap threshold for matching
    
    # Semantic Extraction
    patch_size: tuple = (64, 64)    # Size of object patches sent to network
    model_input_size: tuple = (256, 256) # Resolution of the background canvas

@dataclass
class ModelConfig:
    # Compression (JSCC)
    latent_dim: int = 64            # Size of the compressed bottleneck (Lower = less bandwidth)
    
    # Vision Transformer (Fusion)
    vit_dim: int = 192              # Internal dimension of ViT
    vit_depth: int = 8              # Number of Transformer layers
    vit_heads: int = 8              # Number of Attention heads
    
    # Adaptive Gate
    gate_threshold: float = 0.5     # Probability threshold to trigger BG transmission

@dataclass
class TrainingConfig:
    # Optimization
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 4             # Keep 1 for video clip processing
    epochs: int = 100
    clip_len: int = 16               # Number of frames per training step
    
    # Loss Weights (The Tuning Knobs)
    lambda_mse: float = 1.0         # Importance of reconstruction quality
    
    # Rates are now in actual bits, so use smaller penalties
    # High bg_rate penalty -> Model will use memory more (Gate=0)
    lambda_bg_rate: float = 0.00001     # Adjusted for actual bit count
    # Low obj_rate penalty -> Always send fish details
    lambda_obj_rate: float = 0.000005   # Adjusted for actual bit count
    lambda_gate_sparsity: float = 0.01   # Encourage binary gate decisions
    
    # Channel Simulation
    train_snr: float = 10.0         # Signal-to-Noise ratio during training
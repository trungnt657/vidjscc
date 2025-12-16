import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import glob
import os
import numpy as np

# IMPORTS FROM YOUR PREVIOUS CODE BLOCKS:
from model import AdaptiveSemanticModel
from semantic_encoder import SemanticEncoder
from tracking import FishReIDNetwork, DeepSORTTracker
from train_cfg import TrackingConfig, ModelConfig, TrainingConfig
import cv2
import torch.nn.functional as F
from pytorch_msssim import ssim, ms_ssim
import glob


device = torch.device('cuda')

def calculate_psnr(img1, img2, max_val=1.0):
    """
    Calculate PSNR between two images.
    Args:
        img1, img2: Tensors in range [0, 1]
        max_val: Maximum possible pixel value (1.0 for normalized images)
    Returns:
        PSNR in dB
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()

def calculate_ssim(img1, img2):
    """
    Calculate SSIM between two images using pytorch-msssim.
    Args:
        img1, img2: Tensors of shape (B, C, H, W) in range [0, 1]
    Returns:
        SSIM value (higher is better, max 1.0)
    """
    # Ensure batch dimension
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)
    
    ssim_val = ssim(img1, img2, data_range=1.0, size_average=True)
    return ssim_val.item()

def calculate_temporal_consistency(prev_frame, curr_frame):
    """
    Calculate temporal consistency between consecutive frames.
    Lower values indicate better temporal stability (important for video streaming).
    """
    temporal_diff = torch.mean(torch.abs(curr_frame - prev_frame))
    return temporal_diff.item()

def create_demo_video(model, val_loader, device, epoch, snr_db=15.0, output_path="demo_videos"):
    """
    Create a demo video showing original vs reconstructed frames.
    """
    os.makedirs(output_path, exist_ok=True)
    model.eval()
    
    print(f"\n🎬 Creating demo video for epoch {epoch}...")
    
    # Get first clip from validation set
    with torch.no_grad():
        gt_clip, sem_clip = next(iter(val_loader))
        gt_clip = gt_clip.to(device)
        prev_bg = torch.zeros(1, 3, 256, 256).to(device)
        
        frames_orig = []
        frames_recon = []
        
        for t in range(len(gt_clip)):
            gt_frame = gt_clip[t].unsqueeze(0)
            bg_input = sem_clip[t]['background'].unsqueeze(0).to(device)
            obj_list = [sem_clip[t]['objects']]
            
            for obj in obj_list[0]:
                obj['patch_tensor'] = obj['patch_tensor'].to(device)
            
            # Forward
            recon, new_bg, metrics = model(bg_input, obj_list, prev_bg, snr_db=snr_db)
            prev_bg = new_bg
            
            # Convert to numpy for video writing
            orig_np = (gt_frame[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            recon_np = (recon[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            
            # Convert RGB to BGR for OpenCV
            orig_np = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
            recon_np = cv2.cvtColor(recon_np, cv2.COLOR_RGB2BGR)
            
            # Add text labels
            cv2.putText(orig_np, 'Original', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(recon_np, 'Reconstructed', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Calculate metrics for display
            psnr = calculate_psnr(recon, gt_frame)
            ssim_val = calculate_ssim(recon, gt_frame)
            
            cv2.putText(recon_np, f'PSNR: {psnr:.1f}dB', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(recon_np, f'SSIM: {ssim_val:.3f}', (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            frames_orig.append(orig_np)
            frames_recon.append(recon_np)
        
        # Create side-by-side comparison video
        video_path = os.path.join(output_path, f'demo_epoch_{epoch}.mp4')
        height, width = frames_orig[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 10.0, (width * 2, height))
        
        for orig, recon in zip(frames_orig, frames_recon):
            combined = np.hstack([orig, recon])
            out.write(combined)
        
        out.release()
        print(f"✅ Demo video saved: {video_path}")

class UniversalBrackishDataset(Dataset):
    """
    Iterates through ALL sequences in a root directory (e.g., 'BrackishMOT/train').
    Creates a virtual list of clips across all found sequences.
    """
    def __init__(self, split_root, encoder, clip_len=8, img_size=(256, 256)):
        self.clip_len = clip_len
        self.encoder = encoder
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor()
        ])
        
        self.all_clips = [] # Will store tuples: (image_paths_list)
        
        # 1. Find all Sequence Folders inside the split_root
        # Expected structure: split_root/sequence_name/img1/*.jpg
        if not os.path.exists(split_root):
            raise ValueError(f"Path not found: {split_root}")
            
        subfolders = sorted([f.path for f in os.scandir(split_root) if f.is_dir()])
        
        print(f"Scanning {split_root}...")
        total_frames = 0
        
        for seq_folder in subfolders:
            # Check for 'img1' subfolder (standard MOT format)
            img_dir = os.path.join(seq_folder, 'img1')
            if not os.path.exists(img_dir):
                # Sometimes images are directly in the folder
                img_dir = seq_folder
            
            # Get all images in this sequence
            images = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
            
            if len(images) < clip_len:
                continue
                
            total_frames += len(images)
            
            # Break this sequence into clips
            # We assume non-overlapping clips for training efficiency
            num_clips = len(images) // clip_len
            for i in range(num_clips):
                start = i * clip_len
                end = start + clip_len
                clip_paths = images[start:end]
                self.all_clips.append(clip_paths)
                
        print(f"  -> Found {len(subfolders)} sequences.")
        print(f"  -> Total Frames: {total_frames}")
        print(f"  -> Total Training Clips: {len(self.all_clips)}")

    def __len__(self):
        return len(self.all_clips)

    def __getitem__(self, idx):
        # Get the specific list of file paths for this clip
        clip_paths = self.all_clips[idx]
        
        frames_gt = []
        semantic_data = []
        
        # RESET TRACKER:
        # Since we jump between different sequences randomly in the batch,
        # we must reset the tracker state for every clip.
        if hasattr(self.encoder.tracker, 'tracks'):
            self.encoder.tracker.tracks = []
            self.encoder.tracker.frame_count = 0
        
        for img_path in clip_paths:
            # 1. Load Image
            frame = cv2.imread(img_path)
            if frame is None: continue # Should not happen given glob check
                
            # 2. Semantic Encoding (CPU bottleneck)
            # Detects objects and splits frame
            data = self.encoder.encode(frame)
            
            # 3. Prepare Ground Truth
            frame_resized = cv2.resize(frame, self.img_size)
            frames_gt.append(self.transform(frame_resized))
            
            # 4. Prepare Tensors for Model
            # Convert Patches
            for obj in data['objects']:
                obj['patch_tensor'] = self.transform(obj['patch'])
                if 'patch' in obj: del obj['patch'] # Save RAM
            
            # Convert Background
            data['background'] = self.transform(data['background'])
            semantic_data.append(data)
            
        # Stack
        if not frames_gt:
            # Fallback for corrupted clip
            return self.__getitem__(0)
            
        return torch.stack(frames_gt), semantic_data

def collate_clips(batch):
    # Batch size is handled as 1 clip per step (simpler for temporal logic)
    return batch[0]

def validate(model, val_loader, device, epoch, snr_db=15.0):
    """
    Runs validation loop with comprehensive video quality metrics.
    Returns: Avg Loss, PSNR, SSIM, Gate Probability, and Temporal Consistency.
    """
    model.eval()
    total_loss = 0
    total_gate_prob = 0
    total_psnr = 0
    total_ssim = 0
    total_temporal_consistency = 0
    total_bg_rate = 0
    total_obj_rate = 0
    num_steps = 0
    num_clips = 0
    
    print(f"\n{'='*60}")
    print(f"  VALIDATION - Epoch {epoch} | SNR: {snr_db} dB")
    print(f"{'='*60}")
    
    with torch.no_grad():
        for i, (gt_clip, sem_clip) in enumerate(val_loader):
            gt_clip = gt_clip.to(device)
            prev_bg = torch.zeros(1, 3, 256, 256).to(device)
            prev_recon = None
            clip_loss = 0
            clip_psnr = 0
            clip_ssim = 0
            clip_temporal = 0
            
            # Process clip
            for t in range(len(gt_clip)):
                gt_frame = gt_clip[t].unsqueeze(0)
                bg_input = sem_clip[t]['background'].unsqueeze(0).to(device)
                obj_list = [sem_clip[t]['objects']]
                
                for obj in obj_list[0]:
                    obj['patch_tensor'] = obj['patch_tensor'].to(device)

                # Forward
                recon, new_bg, metrics = model(bg_input, obj_list, prev_bg, snr_db=snr_db)
                
                # Loss
                mse = F.mse_loss(recon, gt_frame)
                loss = mse + 0.01*metrics['bg_rate'] + 0.01*metrics['obj_rate']
                clip_loss += loss
                
                # Calculate video quality metrics
                psnr = calculate_psnr(recon, gt_frame)
                ssim_val = calculate_ssim(recon, gt_frame)
                
                clip_psnr += psnr
                clip_ssim += ssim_val
                
                # Temporal consistency (for video streaming smoothness)
                if prev_recon is not None:
                    temp_cons = calculate_temporal_consistency(prev_recon, recon)
                    clip_temporal += temp_cons
                
                # Track stats
                total_gate_prob += metrics['gate_prob'].item()
                total_bg_rate += metrics['bg_rate'].item()
                total_obj_rate += metrics['obj_rate'].item()
                num_steps += 1
                
                prev_bg = new_bg
                prev_recon = recon
            
            # Average over clip
            total_loss += clip_loss.item() / len(gt_clip)
            total_psnr += clip_psnr / len(gt_clip)
            total_ssim += clip_ssim / len(gt_clip)
            if len(gt_clip) > 1:
                total_temporal_consistency += clip_temporal / (len(gt_clip) - 1)
            num_clips += 1
            
    # Average over all clips
    avg_loss = total_loss / num_clips
    avg_psnr = total_psnr / num_clips
    avg_ssim = total_ssim / num_clips
    avg_temporal = total_temporal_consistency / num_clips
    avg_gate = total_gate_prob / num_steps
    avg_bg_rate = total_bg_rate / num_steps
    avg_obj_rate = total_obj_rate / num_steps
    
    print(f"\n📊 VIDEO QUALITY METRICS:")
    print(f"  PSNR:              {avg_psnr:.2f} dB  {'✓ Excellent' if avg_psnr > 30 else '⚠ Good' if avg_psnr > 25 else '✗ Poor'}")
    print(f"  SSIM:              {avg_ssim:.4f}    {'✓ Excellent' if avg_ssim > 0.9 else '⚠ Good' if avg_ssim > 0.8 else '✗ Poor'}")
    print(f"  Temporal Stability: {avg_temporal:.5f}  (lower is better)")
    print(f"\n📡 TRANSMISSION METRICS:")
    print(f"  Avg Loss:          {avg_loss:.4f}")
    print(f"  Gate Open:         {avg_gate*100:.1f}%")
    print(f"  BG Rate:           {avg_bg_rate:.1f} bits/frame")
    print(f"  Obj Rate:          {avg_obj_rate:.1f} bits/frame")
    print(f"  Total Rate:        {avg_bg_rate + avg_obj_rate:.1f} bits/frame")
    
    # Bandwidth estimation
    total_rate = avg_bg_rate + avg_obj_rate
    if total_rate > 0:
        kbps_30fps = (total_rate * 30) / 1024  # Assume 30 FPS
        print(f"  Est. Bandwidth:    {kbps_30fps:.2f} kbps @ 30fps")
    else:
        print(f"  ⚠️  WARNING: Zero bitrate detected!")
    print(f"{'='*60}\n")
    
    return {
        'loss': avg_loss,
        'psnr': avg_psnr,
        'ssim': avg_ssim,
        'temporal_consistency': avg_temporal,
        'gate_prob': avg_gate,
        'bg_rate': avg_bg_rate,
        'obj_rate': avg_obj_rate
    }

def train_system(data_root, track_cfg, model_cfg, train_cfg):
    print(f"Latent Dim: {model_cfg.latent_dim} | ViT Heads: {model_cfg.vit_heads}")
    print(f"Lambda BG: {train_cfg.lambda_bg_rate} | Lambda Obj: {train_cfg.lambda_obj_rate}")

    # 1. Setup Components
    # (Assumption: FishReIDNetwork and DeepSORTTracker classes exist)
    from tracking import FishReIDNetwork, DeepSORTTracker
    reid = FishReIDNetwork(pretrained=True).to(device).eval()
    
    # Pass tracking params to DeepSORT
    tracker = DeepSORTTracker(
        reid_model=reid, 
        max_age=track_cfg.max_age, 
        min_hits=track_cfg.min_hits, 
        iou_threshold=track_cfg.iou_threshold
    )
    
    encoder = SemanticEncoder(tracker, config=track_cfg)
    
    # 2. Setup Model
    model = AdaptiveSemanticModel(config=model_cfg).to(device)
    
    # 3. Data
    # (Assuming UniversalBrackishDataset is defined as in previous response)
    dataset = UniversalBrackishDataset(
        f"{data_root}/train", encoder, 
        clip_len=train_cfg.clip_len, 
        img_size=track_cfg.model_input_size
    )
    loader = DataLoader(dataset, batch_size=train_cfg.batch_size, collate_fn=lambda x: x[0])
    
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    
    # Tracking best metrics for video streaming
    best_val_loss = float('inf')
    best_psnr = 0
    best_ssim = 0
    best_quality_score = 0
    metrics_history = []
    
    def load_latest_checkpoint(model, optimizer):
        checkpoints = sorted(glob.glob('best_model*.pth'))
        if not checkpoints:
            print("No checkpoint found, starting from scratch.")
            return 0, []
        latest = checkpoints[-1]
        print(f"[Resume] Loading checkpoint: {latest}")
        checkpoint = torch.load(latest)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        metrics_history = checkpoint.get('metrics_history', [])
        return start_epoch, metrics_history

    # Resume from checkpoint if available
    start_epoch, metrics_history = load_latest_checkpoint(model, optimizer)
    for epoch in range(start_epoch, train_cfg.epochs):
        model.train()
        epoch_psnr = 0
        epoch_ssim = 0
        epoch_samples = 0
        
        for i, (gt_clip, sem_clip) in enumerate(loader):
            gt_clip = gt_clip.to(device)
            optimizer.zero_grad()
            
            prev_bg = torch.zeros(1, 3, *track_cfg.model_input_size).to(device)
            clip_loss = 0
            
            for t in range(len(gt_clip)):
                gt_frame = gt_clip[t].unsqueeze(0)
                bg_input = sem_clip[t]['background'].unsqueeze(0).to(device)
                obj_list = [sem_clip[t]['objects']]
                for obj in obj_list[0]: obj['patch_tensor'] = obj['patch_tensor'].to(device)
                
                # Forward
                recon, new_bg, metrics = model(
                    bg_input, obj_list, prev_bg, snr_db=train_cfg.train_snr
                )
                prev_bg = new_bg.detach()
                
                # Weighted Loss
                loss = (train_cfg.lambda_mse * F.mse_loss(recon, gt_frame)) + \
                       (train_cfg.lambda_bg_rate * metrics['bg_rate']) + \
                       (train_cfg.lambda_obj_rate * metrics['obj_rate']) + \
                       (train_cfg.lambda_gate_sparsity * metrics['gate_prob'])
                       
                clip_loss += loss
            
            clip_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Calculate quality metrics periodically
            with torch.no_grad():
                psnr = calculate_psnr(recon.detach(), gt_frame)
                ssim_val = calculate_ssim(recon.detach(), gt_frame)
                epoch_psnr += psnr
                epoch_ssim += ssim_val
                epoch_samples += 1
            
            if i % 50 == 0:
                # Get the raw components (detach for printing)
                mse_val = F.mse_loss(recon, gt_frame).item()
                gate_val = metrics['gate_prob'].item()
                bg_bits = metrics['bg_rate'].item()
                obj_bits = metrics['obj_rate'].item()
                num_objs = metrics.get('total_objects', 0)
                
                print(f"\n{'='*50}")
                print(f"Epoch {epoch} | Batch {i}/{len(loader)}")
                print(f"{'='*50}")
                print(f"  Total Loss:     {clip_loss.item()/len(gt_clip):.4f}")
                print(f"  MSE:            {mse_val:.5f}")
                print(f"  PSNR:           {psnr:.2f} dB")
                print(f"  SSIM:           {ssim_val:.4f}")
                print(f"  Gate Prob:      {gate_val:.3f}")
                print(f"  Objects:        {num_objs}")
                print(f"  BG Rate:        {bg_bits:.1f} bits")
                print(f"  Obj Rate:       {obj_bits:.1f} bits")
                print(f"  Total Rate:     {bg_bits + obj_bits:.1f} bits/frame")
                
                # Detailed diagnosis
                if bg_bits < 10.0:
                    print(f"  ⚠️  BG bitrate very low! Gate might be always closed (prob={gate_val:.3f})")
                if obj_bits < 10.0 and num_objs > 0:
                    print(f"  ⚠️  Object bitrate very low with {num_objs} objects detected!")
                if num_objs == 0:
                    print(f"  ℹ️  No objects detected in this frame")
                print(f"{'='*50}\n")
        
        # End of epoch summary
        avg_epoch_psnr = epoch_psnr / epoch_samples
        avg_epoch_ssim = epoch_ssim / epoch_samples
        print(f"\n🎯 EPOCH {epoch} TRAINING SUMMARY:")
        print(f"   Avg PSNR: {avg_epoch_psnr:.2f} dB")
        print(f"   Avg SSIM: {avg_epoch_ssim:.4f}")
                
        model.eval()

        # Build test dataset / loader and run validation
        test_dataset = UniversalBrackishDataset(
            f"{data_root}/test",
            encoder,
            clip_len=train_cfg.clip_len,
            img_size=track_cfg.model_input_size
        )
        val_loader = DataLoader(test_dataset, batch_size=1, collate_fn=lambda x: x[0])

        val_metrics = validate(model, val_loader, device, epoch, snr_db=train_cfg.train_snr)
        
        # Save metrics history
        metrics_history.append({
            'epoch': epoch,
            'train_psnr': avg_epoch_psnr,
            'train_ssim': avg_epoch_ssim,
            'val_psnr': val_metrics['psnr'],
            'val_ssim': val_metrics['ssim'],
            'val_loss': val_metrics['loss'],
            'temporal_consistency': val_metrics['temporal_consistency'],
            'gate_prob': val_metrics['gate_prob'],
            'bg_rate': val_metrics['bg_rate'],
            'obj_rate': val_metrics['obj_rate']
        })

        # Save only the single best model based on PSNR (quality for streaming)
        # Combine PSNR and SSIM for best quality metric
        quality_score = val_metrics['psnr'] + 100 * val_metrics['ssim']  # Weighted combination
        
        if quality_score > best_quality_score:
            best_quality_score = quality_score
            best_val_loss = val_metrics['loss']
            best_psnr = val_metrics['psnr']
            best_ssim = val_metrics['ssim']
            
            # Remove old best model if it exists
            old_models = glob.glob('best_model_*.pth')
            for old_model in old_models:
                try:
                    os.remove(old_model)
                except:
                    pass
            
            # Save new best model with detailed metrics in filename
            model_name = f"best_model_ep{epoch}_psnr{val_metrics['psnr']:.1f}_ssim{val_metrics['ssim']:.3f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_metrics,
                'metrics_history': metrics_history
            }, model_name)
            print(f"💾 Saved NEW BEST MODEL: {model_name}")
            print(f"   PSNR: {val_metrics['psnr']:.2f} dB | SSIM: {val_metrics['ssim']:.4f} | Loss: {val_metrics['loss']:.4f}")
        else:
            print(f"   Current quality score: {quality_score:.2f} (Best: {best_quality_score:.2f})")
        
        # Create demo video every 10 epochs
        if epoch % 10 == 0:
            create_demo_video(model, val_loader, device, epoch, snr_db=train_cfg.train_snr)
        
        # Cache cleaning every 5 epochs
        if (epoch + 1) % 5 == 0:
            import gc
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            print(f"[Cache] Cleaned at epoch {epoch+1}")

        # Save checkpoint every epoch
        checkpoint_name = f"checkpoint_epoch_{epoch+1}.pth"
        torch.save({
            'epoch': epoch+1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics_history': metrics_history
        }, checkpoint_name)
        print(f"[Checkpoint] Saved: {checkpoint_name}")
    
    # Save final metrics history
    import json
    with open('training_metrics.json', 'w') as f:
        json.dump(metrics_history, f, indent=2)
    print(f"\n✅ Training complete! Metrics saved to training_metrics.json")
    print(f"   Best PSNR: {best_psnr:.2f} dB")
    print(f"   Best SSIM: {best_ssim:.4f}")
    print(f"   Best Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    # --- 1. Define your Tuning Params Here ---
    my_track_cfg = TrackingConfig(
        conf_threshold=0.4,        # Lower = Detect more fish (maybe more noise)
        max_age=5,                # Higher = Keep tracks alive longer through occlusion
        patch_size=(64, 64),       # Patch resolution
        model_input_size=(256, 256)# Global resolution
    )
    
    my_model_cfg = ModelConfig(
        latent_dim=64,             # Set to 16 or 32 for extreme compression
        vit_dim=256,
        vit_depth=10,               # Increase for smarter fusion (slower)
        gate_threshold=0.5         # Lowered to 0.5 to help training start
    )
    
    my_train_cfg = TrainingConfig(
        epochs=50,
        lr=1e-4,
        clip_len=10,
        train_snr=15.0,
        
        # TUNING THE TRANSMISSION BEHAVIOR:
        # Rates are in bits (approx 260k for BG, 10k for Obj)
        # We need very small penalties to balance with MSE (~0.01)
        lambda_bg_rate=1e-7,        # Penalty for background bits
        lambda_obj_rate=1e-8,       # Lower penalty for objects (prioritize fish)
        lambda_gate_sparsity=0.01   # Encourage binary gate decisions
    )
    
    # --- 2. Run ---
    train_system("BrackishMOT", my_track_cfg, my_model_cfg, my_train_cfg)
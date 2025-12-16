"""
Training script for Video Transmission Model with RetiNet Decomposition
and Detection-Guided Fusion
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import argparse
import logging
import json
import numpy as np
from tqdm import tqdm
import cv2
from PIL import Image

from video_transmission_model import create_video_transmission_model


class VideoDataset(Dataset):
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


class MultiScalePerceptualLoss(nn.Module):
    """
    Multi-scale perceptual loss for better visual quality
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        
    def forward(self, pred, target):
        loss = 0.0
        
        # Original scale
        loss += self.mse(pred, target)
        
        # 1/2 scale
        pred_half = nn.functional.avg_pool2d(pred, 2)
        target_half = nn.functional.avg_pool2d(target, 2)
        loss += 0.5 * self.mse(pred_half, target_half)
        
        # 1/4 scale
        pred_quarter = nn.functional.avg_pool2d(pred_half, 2)
        target_quarter = nn.functional.avg_pool2d(target_half, 2)
        loss += 0.25 * self.mse(pred_quarter, target_quarter)
        
        return loss


class TrainingConfig:
    """Training configuration"""
    def __init__(self, args):
        self.img_size = (args.img_height, args.img_width)
        self.pass_channel = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.norm = True
        self.downsample = 3
        self.encoder_kwargs = {}
        self.decoder_kwargs = {}
        
        # Setup logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(args.log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)


def train_one_epoch(model, dataloader, optimizer, criterion, config, epoch):
    """
    Train for one epoch
    """
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_R_mse = 0.0
    total_L_mse = 0.0
    num_batches = len(dataloader)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, images in enumerate(pbar):
        images = images.to(config.device)
        
        # Random SNR for robustness
        snr_values = [1, 4, 7, 10, 13]
        snr = np.random.choice(snr_values)
        
        # Forward pass
        outputs = model(images, given_SNR=snr)
        
        # Compute losses
        # 1. Reconstruction loss
        recon_loss = criterion(outputs['recon_image'], images)
        
        # 2. Component-wise losses (R is more important)
        R_loss = criterion(outputs['R_recon'], outputs['R_original'])
        L_loss = criterion(outputs['L_recon'], outputs['L_original'])
        
        # 3. Weighted combination
        # R: 60%, Overall: 30%, L: 10%
        total_loss_batch = 0.6 * R_loss + 0.3 * recon_loss + 0.1 * L_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss_batch.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Accumulate metrics
        total_loss += total_loss_batch.item()
        total_mse += outputs['mse'].item()
        total_R_mse += outputs['R_mse'].item()
        total_L_mse += outputs['L_mse'].item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': total_loss_batch.item(),
            'mse': outputs['mse'].item(),
            'cbr': outputs['CBR'],
            'snr': snr
        })
    
    # Average metrics
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_R_mse = total_R_mse / num_batches
    avg_L_mse = total_L_mse / num_batches
    
    return {
        'loss': avg_loss,
        'mse': avg_mse,
        'R_mse': avg_R_mse,
        'L_mse': avg_L_mse
    }


def validate(model, dataloader, criterion, config):
    """
    Validate the model
    """
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_psnr = 0.0
    num_batches = len(dataloader)
    
    snr_metrics = {snr: {'mse': 0.0, 'psnr': 0.0, 'count': 0} for snr in [1, 4, 7, 10, 13]}
    
    with torch.no_grad():
        for images in tqdm(dataloader, desc="Validating"):
            images = images.to(config.device)
            
            # Test at different SNRs
            for snr in [1, 4, 7, 10, 13]:
                outputs = model(images, given_SNR=snr)
                
                # Compute MSE and PSNR
                mse = outputs['mse'].item()
                psnr = 10 * np.log10(255**2 / (mse + 1e-10))
                
                snr_metrics[snr]['mse'] += mse
                snr_metrics[snr]['psnr'] += psnr
                snr_metrics[snr]['count'] += 1
                
                total_mse += mse
                total_psnr += psnr
    
    # Average metrics
    avg_mse = total_mse / (num_batches * 5)  # 5 SNR values
    avg_psnr = total_psnr / (num_batches * 5)
    
    # Average per SNR
    for snr in snr_metrics:
        if snr_metrics[snr]['count'] > 0:
            snr_metrics[snr]['mse'] /= snr_metrics[snr]['count']
            snr_metrics[snr]['psnr'] /= snr_metrics[snr]['count']
    
    return {
        'mse': avg_mse,
        'psnr': avg_psnr,
        'snr_metrics': snr_metrics
    }


def save_checkpoint(model, optimizer, epoch, metrics, save_path):
    """
    Save model checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, save_path)
    print(f"✓ Checkpoint saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Video Transmission Model')
    
    # Data parameters
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Root directory for training data')
    parser.add_argument('--img_height', type=int, default=256,
                        help='Image height')
    parser.add_argument('--img_width', type=int, default=256,
                        help='Image width')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    
    # Model parameters
    parser.add_argument('--channel_type', type=str, default='awgn',
                        choices=['none', 'awgn', 'rayleigh'],
                        help='Channel type')
    parser.add_argument('--multiple_snr', type=str, default='1,4,7,10,13',
                        help='Multiple SNR values (comma-separated)')
    parser.add_argument('--C', type=str, default='192',
                        help='Channel bandwidth')
    parser.add_argument('--model', type=str, default='SwinJSCC_w/_SAandRA',
                        help='Model variant')
    
    # Logging and checkpointing
    parser.add_argument('--log_file', type=str, default='training.log',
                        help='Log file path')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--save_interval', type=int, default=5,
                        help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    # Create checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup config
    config = TrainingConfig(args)
    
    config.logger.info("="*70)
    config.logger.info("VIDEO TRANSMISSION MODEL TRAINING")
    config.logger.info("="*70)
    config.logger.info(f"Device: {config.device}")
    config.logger.info(f"Image size: {config.img_size}")
    config.logger.info(f"Batch size: {args.batch_size}")
    config.logger.info(f"Learning rate: {args.lr}")
    config.logger.info(f"Channel type: {args.channel_type}")
    config.logger.info(f"SNR values: {args.multiple_snr}")
    
    # Create datasets
    train_dataset = VideoDataset(
        data_root=args.data_root,
        split='train',
        img_size=config.img_size
    )
    
    val_dataset = VideoDataset(
        data_root=args.data_root,
        split='val',
        img_size=config.img_size
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    config.logger.info(f"Train samples: {len(train_dataset)}")
    config.logger.info(f"Val samples: {len(val_dataset)}")
    
    # Create model
    model = create_video_transmission_model(args, config)
    model = model.to(config.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    config.logger.info(f"Total parameters: {total_params:,}")
    config.logger.info(f"Trainable parameters: {trainable_params:,}")
    config.logger.info("="*70)
    
    # Setup optimizer and criterion
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=1e-6
    )
    
    criterion = MultiScalePerceptualLoss()
    
    # Training loop
    best_psnr = 0.0
    training_history = []
    
    for epoch in range(1, args.num_epochs + 1):
        config.logger.info(f"\n{'='*70}")
        config.logger.info(f"Epoch {epoch}/{args.num_epochs}")
        config.logger.info(f"{'='*70}")
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, config, epoch
        )
        
        config.logger.info(f"\nTraining Metrics:")
        config.logger.info(f"  Loss: {train_metrics['loss']:.6f}")
        config.logger.info(f"  MSE: {train_metrics['mse']:.6f}")
        config.logger.info(f"  R MSE: {train_metrics['R_mse']:.6f}")
        config.logger.info(f"  L MSE: {train_metrics['L_mse']:.6f}")
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, config)
        
        config.logger.info(f"\nValidation Metrics:")
        config.logger.info(f"  Average MSE: {val_metrics['mse']:.6f}")
        config.logger.info(f"  Average PSNR: {val_metrics['psnr']:.2f} dB")
        config.logger.info(f"\n  Per-SNR Performance:")
        for snr, metrics in val_metrics['snr_metrics'].items():
            config.logger.info(
                f"    SNR {snr:2d} dB: MSE={metrics['mse']:.6f}, "
                f"PSNR={metrics['psnr']:.2f} dB"
            )
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        config.logger.info(f"\nLearning rate: {current_lr:.6f}")
        
        # Save metrics
        epoch_metrics = {
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics,
            'lr': current_lr
        }
        training_history.append(epoch_metrics)
        
        # Save best model
        if val_metrics['psnr'] > best_psnr:
            best_psnr = val_metrics['psnr']
            save_checkpoint(
                model, optimizer, epoch, epoch_metrics,
                checkpoint_dir / 'best_model.pth'
            )
            config.logger.info(f"✓ New best model! PSNR: {best_psnr:.2f} dB")
        
        # Save periodic checkpoint
        if epoch % args.save_interval == 0:
            save_checkpoint(
                model, optimizer, epoch, epoch_metrics,
                checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
            )
        
        # Save training history
        with open(checkpoint_dir / 'training_history.json', 'w') as f:
            json.dump(training_history, f, indent=2)
    
    config.logger.info("\n" + "="*70)
    config.logger.info("TRAINING COMPLETED!")
    config.logger.info(f"Best validation PSNR: {best_psnr:.2f} dB")
    config.logger.info("="*70)


if __name__ == '__main__':
    main()

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import pandas as pd
import json
import os
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

from model import AdaptiveSemanticModel
from semantic_encoder import SemanticEncoder
from train_cfg import ModelConfig, TrainingConfig, TrackingConfig
from pytorch_msssim import ssim, ms_ssim
from scipy.optimize import linear_sum_assignment
from tracking import DeepSORTTracker, FishReIDNetwork

def calculate_psnr(img1, img2, max_val=1.0):
    """Calculate PSNR"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()

def calculate_ssim(img1, img2):
    """Calculate SSIM"""
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)
    ssim_val = ssim(img1, img2, data_range=1.0, size_average=True)
    return ssim_val.item()

def calculate_ms_ssim(img1, img2):
    """Calculate MS-SSIM"""
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)
    ms_ssim_val = ms_ssim(img1, img2, data_range=1.0, size_average=True)
    return ms_ssim_val.item()

def load_ground_truth(sequence_path):
    """Load ground truth annotations"""
    gt_file = Path(sequence_path) / 'gt' / 'gt.txt'
    if not gt_file.exists():
        return None
    
    try:
        df = pd.read_csv(gt_file, header=None)
        if df.shape[1] >= 9:
            df.columns = ['frame', 'id', 'x', 'y', 'w', 'h', 'conf', 'class', 'vis']
        elif df.shape[1] >= 7:
            df.columns = ['frame', 'id', 'x', 'y', 'w', 'h', 'conf']
        else:
            return None
        
        # Filter by confidence
        df = df[df['conf'] >= 0.3]
        return df
    except Exception as e:
        print(f"Error loading GT from {gt_file}: {e}")
        return None

def evaluate_sequence(model, encoder, sequence_path, device, snr_db=15.0, img_size=(256, 256), eval_tracking=False):
    """
    Evaluate one sequence
    
    Args:
        eval_tracking: If True, evaluate tracking metrics (slower)
    
    Returns:
        dict: Metrics including PSNR, SSIM, and optionally tracking metrics
    """
    sequence_path = Path(sequence_path)
    img_dir = sequence_path / 'img1'
    
    if not img_dir.exists():
        print(f"Image directory not found: {img_dir}")
        return None
    
    # Load ground truth
    gt_df = load_ground_truth(sequence_path)
    if gt_df is None:
        print(f"Warning: No ground truth for {sequence_path.name}")
    
    # Get images
    image_files = sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png'))
    if len(image_files) == 0:
        return None
    
    # Initialize metrics
    psnr_list = []
    ssim_list = []
    
    # Reset tracker
    if hasattr(encoder.tracker, 'tracks'):
        encoder.tracker.tracks = []
        encoder.tracker.frame_count = 0
    
    model.eval()
    prev_bg = torch.zeros(1, 3, *img_size).to(device)
    
    print(f"Evaluating sequence: {sequence_path.name} at SNR={snr_db:.1f}dB ({len(image_files)} frames)")
    
    with torch.no_grad():
        for frame_idx, img_path in enumerate(tqdm(image_files, desc="Processing")):
            frame_id = frame_idx + 1
            
            # Load image
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            
            orig_h, orig_w = frame.shape[:2]
            
            # Encode with tracking
            semantic_data = encoder.encode(frame)
            
            # Prepare GT frame
            frame_resized = cv2.resize(frame, img_size)
            gt_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
            gt_tensor = gt_tensor.unsqueeze(0).to(device)
            
            # Prepare background
            bg_input = torch.from_numpy(semantic_data['background']).permute(2, 0, 1).float() / 255.0
            bg_input = bg_input.unsqueeze(0).to(device)
            
            # Prepare objects
            obj_list = [semantic_data['objects']]
            for obj in obj_list[0]:
                patch_tensor = torch.from_numpy(obj['patch']).permute(2, 0, 1).float() / 255.0
                obj['patch_tensor'] = patch_tensor.to(device)
            
            # Forward pass with channel noise
            recon, new_bg, metrics = model(bg_input, obj_list, prev_bg, snr_db=snr_db, add_noise=True)
            prev_bg = new_bg
            
            # Calculate video quality metrics
            psnr = calculate_psnr(recon, gt_tensor)
            ssim_val = calculate_ssim(recon, gt_tensor)
            
            psnr_list.append(psnr)
            ssim_list.append(ssim_val)
    
    # Compute final metrics
    results = {
        'sequence': sequence_path.name,
        'num_frames': len(image_files),
        'snr_db': snr_db,
        
        # Video quality metrics
        'psnr_mean': float(np.mean(psnr_list)),
        'psnr_std': float(np.std(psnr_list)),
        'psnr_min': float(np.min(psnr_list)),
        'psnr_max': float(np.max(psnr_list)),
        
        'ssim_mean': float(np.mean(ssim_list)),
        'ssim_std': float(np.std(ssim_list)),
        'ssim_min': float(np.min(ssim_list)),
        'ssim_max': float(np.max(ssim_list)),
    }
    
    return results

def plot_results(all_results, output_dir='evaluation_results'):
    """Generate plots for evaluation results across SNR range"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Organize results by SNR
    snr_values = sorted(set([r['snr_db'] for r in all_results]))
    
    psnr_by_snr = defaultdict(list)
    ssim_by_snr = defaultdict(list)
    
    for result in all_results:
        snr = result['snr_db']
        psnr_by_snr[snr].append(result['psnr_mean'])
        ssim_by_snr[snr].append(result['ssim_mean'])
    
    # Calculate mean and std for each SNR
    snr_means_psnr = [np.mean(psnr_by_snr[snr]) for snr in snr_values]
    snr_stds_psnr = [np.std(psnr_by_snr[snr]) for snr in snr_values]
    
    snr_means_ssim = [np.mean(ssim_by_snr[snr]) for snr in snr_values]
    snr_stds_ssim = [np.std(ssim_by_snr[snr]) for snr in snr_values]
    
    # 1. PSNR vs SNR
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(snr_values, snr_means_psnr, yerr=snr_stds_psnr, 
                marker='o', linewidth=2, markersize=8, capsize=5, capthick=2)
    ax.set_xlabel('Channel SNR (dB)', fontsize=12)
    ax.set_ylabel('PSNR (dB)', fontsize=12)
    ax.set_title('PSNR vs Channel SNR', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(snr_values) - 1, max(snr_values) + 1)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/psnr_vs_snr.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. SSIM vs SNR
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(snr_values, snr_means_ssim, yerr=snr_stds_ssim,
                marker='s', linewidth=2, markersize=8, capsize=5, capthick=2, color='green')
    ax.set_xlabel('Channel SNR (dB)', fontsize=12)
    ax.set_ylabel('SSIM', fontsize=12)
    ax.set_title('SSIM vs Channel SNR', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(min(snr_values) - 1, max(snr_values) + 1)
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/ssim_vs_snr.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Combined plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1.errorbar(snr_values, snr_means_psnr, yerr=snr_stds_psnr,
                marker='o', linewidth=2, markersize=8, capsize=5, capthick=2)
    ax1.set_xlabel('Channel SNR (dB)', fontsize=12)
    ax1.set_ylabel('PSNR (dB)', fontsize=12)
    ax1.set_title('PSNR vs Channel SNR', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(min(snr_values) - 1, max(snr_values) + 1)
    
    ax2.errorbar(snr_values, snr_means_ssim, yerr=snr_stds_ssim,
                marker='s', linewidth=2, markersize=8, capsize=5, capthick=2, color='green')
    ax2.set_xlabel('Channel SNR (dB)', fontsize=12)
    ax2.set_ylabel('SSIM', fontsize=12)
    ax2.set_title('SSIM vs Channel SNR', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(min(snr_values) - 1, max(snr_values) + 1)
    ax2.set_ylim(0, 1.0)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/combined_metrics_vs_snr.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Plots saved to {output_dir}/")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate video quality across SNR range')
    parser.add_argument('--model', type=str, default='best_model_ep48_psnr32.7_ssim0.895.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default='BrackishMOT',
                       help='Path to dataset root')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                       help='Dataset split to evaluate')
    parser.add_argument('--snr_min', type=float, default=-5.0,
                       help='Minimum channel SNR in dB')
    parser.add_argument('--snr_max', type=float, default=25.0,
                       help='Maximum channel SNR in dB')
    parser.add_argument('--snr_step', type=float, default=5.0,
                       help='SNR step size in dB')
    parser.add_argument('--output', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--sequences', type=str, nargs='+', default=None,
                       help='Specific sequences to evaluate (default: all)')
    
    args = parser.parse_args()
    
    # Generate SNR range
    snr_values = np.arange(args.snr_min, args.snr_max + args.snr_step/2, args.snr_step)
    print(f"\n Evaluating across SNR range: {snr_values} dB")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load configuration (use same as training)
    track_cfg = TrackingConfig(
        conf_threshold=0.4,
        max_age=5,
        patch_size=(64, 64),
        model_input_size=(256, 256)
    )
    
    model_cfg = ModelConfig(
        latent_dim=64,
        vit_dim=256,
        vit_depth=10,
        gate_threshold=0.5
    )
    
    # Load model
    print(f"\n📦 Loading model from {args.model}...")
    model = AdaptiveSemanticModel(config=model_cfg).to(device)
    
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✓ Model loaded successfully")
    
    # Setup encoder
    reid = FishReIDNetwork(pretrained=True).to(device).eval()
    tracker = DeepSORTTracker(
        reid_model=reid,
        max_age=track_cfg.max_age,
        min_hits=track_cfg.min_hits,
        iou_threshold=track_cfg.iou_threshold
    )
    encoder = SemanticEncoder(tracker, config=track_cfg)
    
    # Get sequences
    split_path = Path(args.data_root) / args.split
    if args.sequences:
        sequences = [split_path / seq for seq in args.sequences]
    else:
        sequences = sorted([f for f in split_path.iterdir() if f.is_dir()])
    
    print(f"\n📋 Found {len(sequences)} sequences to evaluate")
    
    # Evaluate across SNR range
    all_results = []
    for snr_db in snr_values:
        print(f"\n{'='*60}")
        print(f"🔊 Evaluating at SNR = {snr_db:.1f} dB")
        print(f"{'='*60}")
        
        for seq_path in tqdm(sequences, desc=f'SNR={snr_db:.1f}dB'):
            results = evaluate_sequence(
                model, encoder, seq_path, device,
                snr_db=snr_db,
                img_size=track_cfg.model_input_size
            )
            
            if results:
                all_results.append(results)
    
    # Save results
    os.makedirs(args.output, exist_ok=True)
    results_path = os.path.join(args.output, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n� Saved results to {results_path}")
    
    # Generate plots
    plot_results(all_results, args.output)
    
    # Overall summary
    print(f"\n{'='*60}")
    print(f"OVERALL SUMMARY ({len(all_results)} evaluations)")
    print(f"{'='*60}")
    
    avg_psnr = np.mean([r['psnr_mean'] for r in all_results])
    avg_ssim = np.mean([r['ssim_mean'] for r in all_results])
    
    print(f"\n📹 VIDEO QUALITY (Average):")
    print(f"  PSNR: {avg_psnr:.2f} dB")
    print(f"  SSIM: {avg_ssim:.4f}")
    
    # Save summary by SNR
    summary_by_snr = {}
    for snr_db in snr_values:
        snr_results = [r for r in all_results if r['snr_db'] == snr_db]
        if snr_results:
            summary_by_snr[f'{snr_db:.1f}'] = {
                'psnr_mean': float(np.mean([r['psnr_mean'] for r in snr_results])),
                'psnr_std': float(np.mean([r['psnr_std'] for r in snr_results])),
                'ssim_mean': float(np.mean([r['ssim_mean'] for r in snr_results])),
                'ssim_std': float(np.mean([r['ssim_std'] for r in snr_results])),
                'num_sequences': len(snr_results)
            }
      
    summary_file = f"{args.output}/summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary_by_snr, f, indent=2)
    print(f"💾 Summary saved to {summary_file}")
    
    print(f"\n✅ Evaluation complete!")

if __name__ == '__main__':
    main()

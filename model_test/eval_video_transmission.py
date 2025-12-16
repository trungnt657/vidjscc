"""
Evaluation and Inference Script for Video Transmission Model
Supports:
- Single image/video frame evaluation
- Video sequence processing
- Performance benchmarking across SNR values
- Visualization of decomposition and reconstruction
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
import argparse
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from PIL import Image

from video_transmission_model import create_video_transmission_model
from train_video_transmission import TrainingConfig


def calculate_psnr(img1, img2, max_val=255.0):
    """Calculate PSNR between two images"""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_val / np.sqrt(mse))


def calculate_ssim(img1, img2):
    """Calculate SSIM between two images (simplified version)"""
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean()


def load_model(checkpoint_path, args, config):
    """Load trained model from checkpoint"""
    model = create_video_transmission_model(args, config)
    
    checkpoint = torch.load(checkpoint_path, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.device)
    model.eval()
    
    print(f"✓ Loaded model from {checkpoint_path}")
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'metrics' in checkpoint and 'val' in checkpoint['metrics']:
        val_psnr = checkpoint['metrics']['val'].get('psnr', 'N/A')
        print(f"  Validation PSNR: {val_psnr}")
    
    return model


def process_single_image(model, image_path, snr_values, config, output_dir):
    """
    Process a single image and save visualizations
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    image = image.resize(config.img_size)
    image_np = np.array(image)
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0).to(config.device)
    
    results = {}
    
    with torch.no_grad():
        for snr in snr_values:
            # Forward pass
            outputs = model(image_tensor, given_SNR=snr)
            
            # Convert outputs to numpy
            recon = outputs['recon_image'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            recon = np.clip(recon * 255, 0, 255).astype(np.uint8)
            
            R_recon = outputs['R_recon'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            R_recon = np.clip(R_recon * 255, 0, 255).astype(np.uint8)
            
            L_recon = outputs['L_recon'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            L_recon = np.clip(L_recon * 255, 0, 255).astype(np.uint8)
            
            R_orig = outputs['R_original'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            R_orig = np.clip(R_orig * 255, 0, 255).astype(np.uint8)
            
            L_orig = outputs['L_original'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
            L_orig = np.clip(L_orig * 255, 0, 255).astype(np.uint8)
            
            detection_map = outputs['detection_map'].squeeze(0).squeeze(0).cpu().numpy()
            detection_map = (detection_map * 255).astype(np.uint8)
            
            # Calculate metrics
            psnr = calculate_psnr(image_np, recon)
            ssim = calculate_ssim(cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY),
                                 cv2.cvtColor(recon, cv2.COLOR_RGB2GRAY))
            
            results[snr] = {
                'recon': recon,
                'R_recon': R_recon,
                'L_recon': L_recon,
                'R_orig': R_orig,
                'L_orig': L_orig,
                'detection_map': detection_map,
                'psnr': psnr,
                'ssim': ssim,
                'mse': outputs['mse'].item(),
                'cbr': outputs['CBR']
            }
    
    # Create visualization
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    img_name = Path(image_path).stem
    
    # Save individual SNR results
    for snr, data in results.items():
        # Create comparison figure
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle(f'Results at SNR = {snr} dB (PSNR: {data["psnr"]:.2f} dB, SSIM: {data["ssim"]:.4f})',
                     fontsize=14)
        
        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(data['recon'])
        axes[0, 1].set_title('Reconstructed')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(data['R_orig'])
        axes[0, 2].set_title('R (Original)')
        axes[0, 2].axis('off')
        
        axes[0, 3].imshow(data['R_recon'])
        axes[0, 3].set_title('R (Reconstructed)')
        axes[0, 3].axis('off')
        
        axes[1, 0].imshow(data['L_orig'], cmap='gray')
        axes[1, 0].set_title('L (Original)')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(data['L_recon'], cmap='gray')
        axes[1, 1].set_title('L (Reconstructed)')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(data['detection_map'], cmap='hot')
        axes[1, 2].set_title('Detection Map')
        axes[1, 2].axis('off')
        
        # Error map
        error_map = np.abs(image_np.astype(float) - data['recon'].astype(float)).mean(axis=2)
        axes[1, 3].imshow(error_map, cmap='jet')
        axes[1, 3].set_title('Error Map')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{img_name}_snr_{snr}_detailed.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save individual images
        cv2.imwrite(str(output_dir / f'{img_name}_snr_{snr}_recon.png'),
                   cv2.cvtColor(data['recon'], cv2.COLOR_RGB2BGR))
    
    # Create SNR comparison
    fig, axes = plt.subplots(2, len(snr_values) + 1, figsize=(4 * (len(snr_values) + 1), 8))
    
    # Original
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')
    
    # Results for each SNR
    for idx, snr in enumerate(snr_values):
        data = results[snr]
        axes[0, idx + 1].imshow(data['recon'])
        axes[0, idx + 1].set_title(f'SNR={snr}dB\nPSNR={data["psnr"]:.2f}dB')
        axes[0, idx + 1].axis('off')
        
        error_map = np.abs(image_np.astype(float) - data['recon'].astype(float)).mean(axis=2)
        axes[1, idx + 1].imshow(error_map, cmap='jet')
        axes[1, idx + 1].set_title(f'Error (MSE={data["mse"]:.2f})')
        axes[1, idx + 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{img_name}_snr_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Processed {image_path}")
    print(f"  Results saved to {output_dir}")
    
    return results


def benchmark_model(model, test_images, snr_values, config):
    """
    Benchmark model performance across multiple images and SNR values
    """
    results = {snr: [] for snr in snr_values}
    
    print("\n" + "="*70)
    print("BENCHMARKING MODEL")
    print("="*70)
    
    for img_path in tqdm(test_images, desc="Processing images"):
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = image.resize(config.img_size)
        image_np = np.array(image)
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.unsqueeze(0).to(config.device)
        
        with torch.no_grad():
            for snr in snr_values:
                outputs = model(image_tensor, given_SNR=snr)
                
                # Get reconstructed image
                recon = outputs['recon_image'].squeeze(0).cpu().numpy().transpose(1, 2, 0)
                recon = np.clip(recon * 255, 0, 255).astype(np.uint8)
                
                # Calculate metrics
                psnr = calculate_psnr(image_np, recon)
                ssim = calculate_ssim(cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY),
                                     cv2.cvtColor(recon, cv2.COLOR_RGB2GRAY))
                
                results[snr].append({
                    'image': str(img_path),
                    'psnr': psnr,
                    'ssim': ssim,
                    'mse': outputs['mse'].item(),
                    'R_mse': outputs['R_mse'].item(),
                    'L_mse': outputs['L_mse'].item(),
                    'cbr': outputs['CBR']
                })
    
    # Aggregate results
    summary = {}
    for snr in snr_values:
        psnr_list = [r['psnr'] for r in results[snr]]
        ssim_list = [r['ssim'] for r in results[snr]]
        mse_list = [r['mse'] for r in results[snr]]
        cbr_list = [r['cbr'] for r in results[snr]]
        
        summary[snr] = {
            'avg_psnr': np.mean(psnr_list),
            'std_psnr': np.std(psnr_list),
            'avg_ssim': np.mean(ssim_list),
            'std_ssim': np.std(ssim_list),
            'avg_mse': np.mean(mse_list),
            'avg_cbr': np.mean(cbr_list),
            'num_images': len(psnr_list)
        }
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK RESULTS")
    print("="*70)
    print(f"Number of test images: {len(test_images)}")
    print(f"\nSNR (dB) | PSNR (dB)      | SSIM          | MSE         | CBR")
    print("-" * 70)
    for snr in snr_values:
        s = summary[snr]
        print(f"{snr:8d} | {s['avg_psnr']:6.2f}±{s['std_psnr']:5.2f} | "
              f"{s['avg_ssim']:.4f}±{s['std_ssim']:.4f} | "
              f"{s['avg_mse']:8.2f} | {s['avg_cbr']:.4f}")
    print("="*70)
    
    return results, summary


def main():
    parser = argparse.ArgumentParser(description='Evaluate Video Transmission Model')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--img_height', type=int, default=256)
    parser.add_argument('--img_width', type=int, default=256)
    
    # Input parameters
    parser.add_argument('--input', type=str, required=True,
                        help='Input image path or directory')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Output directory for results')
    
    # Evaluation parameters
    parser.add_argument('--snr_values', type=str, default='1,4,7,10,13',
                        help='SNR values to test (comma-separated)')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run full benchmark on all images')
    
    # Model config (should match training)
    parser.add_argument('--channel_type', type=str, default='awgn')
    parser.add_argument('--multiple_snr', type=str, default='1,4,7,10,13')
    parser.add_argument('--C', type=str, default='192')
    parser.add_argument('--model', type=str, default='SwinJSCC_w/_SAandRA')
    parser.add_argument('--log_file', type=str, default='eval.log')
    
    args = parser.parse_args()
    
    # Parse SNR values
    snr_values = [int(x.strip()) for x in args.snr_values.split(',')]
    
    # Setup config
    config = TrainingConfig(args)
    
    print("="*70)
    print("VIDEO TRANSMISSION MODEL EVALUATION")
    print("="*70)
    print(f"Device: {config.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"SNR values: {snr_values}")
    
    # Load model
    model = load_model(args.checkpoint, args, config)
    
    # Get input images
    input_path = Path(args.input)
    if input_path.is_file():
        test_images = [input_path]
    elif input_path.is_dir():
        test_images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            test_images.extend(list(input_path.glob(ext)))
    else:
        raise ValueError(f"Invalid input path: {args.input}")
    
    print(f"Found {len(test_images)} image(s)")
    
    if args.benchmark:
        # Full benchmark
        results, summary = benchmark_model(model, test_images, snr_values, config)
        
        # Save results
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / 'benchmark_results.json', 'w') as f:
            json.dump({'detailed': results, 'summary': summary}, f, indent=2)
        
        print(f"\n✓ Benchmark results saved to {output_dir / 'benchmark_results.json'}")
    else:
        # Process individual images with visualization
        for img_path in test_images:
            process_single_image(model, img_path, snr_values, config, args.output_dir)


if __name__ == '__main__':
    main()

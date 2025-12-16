"""
Comprehensive Video Transmission Model with RetiNet Decomposition
and Detection-Guided Fusion

This model integrates:
1. RetiNet Decom: Decompose frames into Reflectance (R) and Illumination (L)
2. Asymmetric Compression: High-quality R encoding (8-bit quantization), 
   lossy L encoding (4-bit quantization)
3. Unified Channel Transmission: Both R and L transmitted through the SAME channel
   with the SAME SNR, but with different quantization levels
4. Detection-Guided Fusion: Use detection results to guide attention fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys

# Add paths for imports
sys.path.append(str(Path(__file__).parent))

from retinet.decom import Decom
from retinet.fusion_net import ESAFusion3
from retinet.ESA import ESALayer
from net.encoder import SwinJSCC_Encoder
from net.decoder import SwinJSCC_Decoder
from net.channel import Channel
from net.modules import *


class DetectionGuidedAttention(nn.Module):
    """
    Use detection results (bounding boxes, confidence) to generate spatial attention maps
    that guide the fusion process to focus on important regions
    """
    def __init__(self, in_channels=32, reduction=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels // reduction, 3, padding=1)
        self.conv3 = nn.Conv2d(in_channels // reduction, 1, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, features, detection_map):
        """
        Args:
            features: [B, C, H, W] - feature maps from encoder
            detection_map: [B, 1, H, W] - spatial importance map from detections
        Returns:
            attention_weights: [B, 1, H, W] - spatial attention map
        """
        x = F.relu(self.conv1(features))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        
        # Combine with detection map
        attention = self.sigmoid(x + detection_map)
        return attention


class AdaptiveRateController(nn.Module):
    """
    Dynamically adjust compression rates for R and L based on:
    - Channel conditions (SNR)
    - Content complexity
    - Detection importance
    """
    def __init__(self, embed_dim=256, num_rates=3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim + 2, 128),  # +2 for SNR and complexity
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_rates),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, features, snr, complexity):
        """
        Args:
            features: [B, C] - global feature representation
            snr: [B, 1] - channel SNR
            complexity: [B, 1] - content complexity metric
        Returns:
            rate_weights: [B, num_rates] - soft rate selection
        """
        x = torch.cat([features, snr, complexity], dim=-1)
        return self.fc(x)


class TransmissionPackager(nn.Module):
    """
    Packages R and L encoded features into a unified transmission format
    with different compression/quantization levels for the same channel
    """
    def __init__(self, R_channels=192, L_channels=32):
        super().__init__()
        self.R_channels = R_channels
        self.L_channels = L_channels
        
        # Quantization levels: R gets more precision, L gets less
        self.R_quantization_bits = 8  # 256 levels for R (high quality)
        self.L_quantization_bits = 4  # 16 levels for L (4x more compression)
        
    def quantize_features(self, features, num_bits):
        """
        Uniform quantization with specified bit depth
        Simulates actual quantization that would occur in real transmission
        """
        # Normalize to [0, 1]
        f_min = features.min()
        f_max = features.max()
        f_norm = (features - f_min) / (f_max - f_min + 1e-8)
        
        # Quantize
        num_levels = 2 ** num_bits
        f_quant = torch.round(f_norm * (num_levels - 1)) / (num_levels - 1)
        
        # Denormalize
        f_quant = f_quant * (f_max - f_min) + f_min
        
        return f_quant
    
    def package(self, encoded_R, encoded_L):
        """
        Package R and L features with asymmetric quantization
        Both will be transmitted through the SAME channel with the SAME SNR,
        but with different quantization precision
        
        Args:
            encoded_R: [B, C_R, H', W'] - R features (high quality)
            encoded_L: [B, C_L, H'', W''] - L features (lossy)
        Returns:
            packaged: dict with quantized R and L, and metadata
        """
        B = encoded_R.size(0)
        
        # Apply asymmetric quantization (straight-through estimator for training)
        R_quant = encoded_R + (self.quantize_features(encoded_R, self.R_quantization_bits) - encoded_R).detach()
        L_quant = encoded_L + (self.quantize_features(encoded_L, self.L_quantization_bits) - encoded_L).detach()
        
        # Calculate effective bitrates
        R_bits = encoded_R.numel() * self.R_quantization_bits
        L_bits = encoded_L.numel() * self.L_quantization_bits
        total_bits = R_bits + L_bits
        
        return {
            'R_features': R_quant,
            'L_features': L_quant,
            'R_bits': R_bits,
            'L_bits': L_bits,
            'total_bits': total_bits,
            'R_ratio': R_bits / total_bits,
            'L_ratio': L_bits / total_bits
        }
    
    def unpackage(self, package):
        """
        Unpackage transmitted features after channel transmission
        
        Args:
            package: dict with R and L features
        Returns:
            R_features, L_features
        """
        return package['R_features'], package['L_features']


class AdaptiveRateController(nn.Module):
    """
    High-quality encoder for Reflectance (R) component
    Preserves semantic information critical for detection
    """
    def __init__(self, img_size=(256, 256), embed_dims=[64, 128, 256], 
                 depths=[2, 2, 2], num_heads=[4, 8, 16], C=192):
        super().__init__()
        self.encoder = SwinJSCC_Encoder(
            model='SwinJSCC_w/_SAandRA',
            img_size=img_size,
            patch_size=2,
            in_chans=3,
            embed_dims=embed_dims,
            depths=depths,
            num_heads=num_heads,
            C=C,
            window_size=4,
            bottleneck_dim=embed_dims[-1]
        )
        
    def forward(self, R, snr, rate):
        return self.encoder(R, snr, rate, 'SwinJSCC_w/_SAandRA')

class IlluminationEncoder(nn.Module):
    """
    Lightweight, lossy encoder for Illumination (L) component
    L is smooth and can tolerate more compression
    Includes aggressive quantization for bandwidth reduction
    """
    def __init__(self, in_channels=1, out_channels=32, quantization_levels=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, out_channels, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.quantization_levels = quantization_levels
        
    def quantize(self, x):
        """
        Aggressive quantization for L component
        Reduces effective bitrate significantly
        """
        # Normalize to [0, 1]
        x_min = x.min()
        x_max = x.max()
        x_norm = (x - x_min) / (x_max - x_min + 1e-8)
        
        # Quantize to N levels
        x_quant = torch.round(x_norm * (self.quantization_levels - 1)) / (self.quantization_levels - 1)
        
        # Denormalize
        x_quant = x_quant * (x_max - x_min) + x_min
        
        return x_quant
        
    def forward(self, L, apply_quantization=True):
        """
        Args:
            L: [B, 1, H, W] - Illumination component
            apply_quantization: bool - whether to apply quantization
        Returns:
            encoded_L: [B, out_channels, H/8, W/8] - encoded features
        """
        encoded = self.encoder(L)
        
        if apply_quantization:
            # Apply quantization in forward pass (for training robustness)
            encoded = encoded + (self.quantize(encoded) - encoded).detach()
        
        return encoded


class JointDecoder(nn.Module):
    """
    Jointly decode R and L, then fuse them with detection guidance
    """
    def __init__(self, img_size=(256, 256), embed_dims=[256, 128, 64], 
                 depths=[2, 2, 2], num_heads=[16, 8, 4], C=192, L_channels=32):
        super().__init__()
        # R decoder
        self.R_decoder = SwinJSCC_Decoder(
            model='SwinJSCC_w/_SAandRA',
            img_size=(img_size[0] // 8, img_size[1] // 8),
            embed_dims=embed_dims,
            depths=depths,
            num_heads=num_heads,
            C=C,
            window_size=4,
            bottleneck_dim=embed_dims[0]
        )
        
        # L decoder
        self.L_decoder = nn.Sequential(
            nn.ConvTranspose2d(L_channels, 32, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, encoded_R, encoded_L, snr):
        """
        Args:
            encoded_R: [B, C, H', W'] - encoded R features
            encoded_L: [B, L_channels, H'', W''] - encoded L features
            snr: scalar - channel SNR
        Returns:
            R_recon: [B, 3, H, W] - reconstructed R
            L_recon: [B, 1, H, W] - reconstructed L
        """
        R_recon = self.R_decoder(encoded_R, snr, 'SwinJSCC_w/_SAandRA')
        L_recon = self.L_decoder(encoded_L)
        return R_recon, L_recon


class DetectionModule(nn.Module):
    """
    Simplified detection module to generate importance maps
    In practice, replace with YOLO or other detectors
    """
    def __init__(self, in_channels=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] - input image
        Returns:
            importance_map: [B, 1, H, W] - spatial importance scores
        """
        return self.conv(x)


class VideoTransmissionModel(nn.Module):
    """
    Complete Video Transmission Model with:
    1. RetiNet decomposition (R, L)
    2. Asymmetric quantization (8-bit R, 4-bit L)
    3. Unified channel transmission (same SNR, same channel for both)
    4. Detection-guided fusion for reconstruction
    
    KEY DESIGN:
    - Both R and L are packaged and transmitted through the SAME channel
    - Same SNR, same noise characteristics
    - Quality difference comes from quantization precision, not channel separation
    - More realistic for actual network transmission
    """
    def __init__(self, args, config):
        super().__init__()
        self.config = config
        self.img_size = config.img_size
        
        # 1. Decomposition
        self.decomposer = Decom()
        
        # 2. Detection module
        self.detector = DetectionModule(in_channels=3)
        
        # 3. Encoders (asymmetric)
        self.R_encoder = ReflectanceEncoder(
            img_size=self.img_size,
            embed_dims=[64, 128, 256],
            depths=[2, 2, 2],
            num_heads=[4, 8, 16],
            C=192  # High bandwidth for R
        )
        
        self.L_encoder = IlluminationEncoder(
            in_channels=1,
            out_channels=32  # Low bandwidth for L
        )
        
        # 4. Transmission Packager (unified channel transmission)
        self.packager = TransmissionPackager(R_channels=192, L_channels=32)
        
        # 5. Channel (single unified channel for both R and L)
        self.channel = Channel(args, config)
        
        # 6. Decoder
        self.decoder = JointDecoder(
            img_size=self.img_size,
            embed_dims=[256, 128, 64],
            depths=[2, 2, 2],
            num_heads=[16, 8, 4],
            C=192,
            L_channels=32
        )
        
        # 7. Detection-guided fusion
        self.fusion_net = ESAFusion3(args)
        
        # 8. Detection-guided attention
        self.detection_attention = DetectionGuidedAttention(in_channels=32)
        
        # 9. Adaptive rate controller
        self.rate_controller = AdaptiveRateController(embed_dim=256, num_rates=3)
        
        self.pass_channel = config.pass_channel
        self.multiple_snr = [int(x) for x in args.multiple_snr.split(",")]
        
    def compute_complexity(self, x):
        """
        Compute content complexity using variance
        Higher variance = more complex = needs higher bitrate
        """
        B = x.size(0)
        complexity = torch.var(x.view(B, -1), dim=1, keepdim=True)
        complexity = complexity / (complexity.max() + 1e-8)  # Normalize
        return complexity
    
    def forward(self, input_image, given_SNR=None, detection_results=None):
        """
        Args:
            input_image: [B, 3, H, W] - input video frame
            given_SNR: scalar or None - channel SNR (dB)
            detection_results: [B, 1, H, W] or None - pre-computed detection map
        Returns:
            output_dict: dictionary with reconstructed image and metrics
        """
        B, _, H, W = input_image.shape
        device = input_image.device
        
        # Select SNR
        if given_SNR is None:
            SNR = np.random.choice(self.multiple_snr)
        else:
            SNR = given_SNR
            
        # Step 1: Decompose into R and L
        R, L = self.decomposer(input_image)
        
        # Step 2: Generate detection importance map
        if detection_results is None:
            detection_map = self.detector(input_image)
        else:
            detection_map = detection_results
            
        # Step 3: Compute content complexity
        complexity = self.compute_complexity(R)
        
        # Step 4: Encode R (high quality) and L (lossy with quantization)
        encoded_R = self.R_encoder(R, SNR, rate=192)
        encoded_L = self.L_encoder(L, apply_quantization=True)
        
        # Step 5: Package with asymmetric quantization
        # This creates different compression levels for R (8-bit) and L (4-bit)
        package = self.packager.package(encoded_R, encoded_L)
        
        # Step 6: Compute compression rates (now based on actual bit allocation)
        R_bits = package['R_bits']
        L_bits = package['L_bits']
        total_bits = package['total_bits']
        input_bits = input_image.numel() * 8  # Assuming 8-bit input
        CBR = total_bits / input_bits
        
        # Step 7: Unified channel transmission (same SNR, same channel for both R and L)
        if self.pass_channel:
            # Extract quantized features
            R_quant = package['R_features']
            L_quant = package['L_features']
            
            # Transmit both through THE SAME channel with THE SAME SNR
            # The quality difference comes from the quantization, not the channel
            noisy_R = self.channel.forward(R_quant, SNR, avg_pwr=False)
            noisy_L = self.channel.forward(L_quant, SNR, avg_pwr=False)
        else:
            # No channel noise
            noisy_R = package['R_features']
            noisy_L = package['L_features']
            
        # Step 8: Decode
        R_recon, L_recon = self.decoder(noisy_R, noisy_L, SNR)
        
        # Step 9: Generate multiple enhancement versions for fusion
        # Simulate different enhancement strategies
        enhance_1 = R_recon * L_recon
        enhance_2 = R_recon * torch.clamp(L_recon * 1.2, 0, 1)
        enhance_3 = R_recon * torch.clamp(L_recon * 0.8, 0, 1)
        
        # Step 10: Detection-guided fusion
        results_list = [enhance_1, enhance_2, enhance_3]
        
        # Resize detection map to match L_recon if needed
        if detection_map.shape[-2:] != L_recon.shape[-2:]:
            detection_map_resized = F.interpolate(
                detection_map, 
                size=L_recon.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
        else:
            detection_map_resized = detection_map
            
        # Apply detection-guided attention to High_L
        High_L = L_recon * detection_map_resized
        
        # Final fusion
        recon_image, R_enhance = self.fusion_net(results_list, High_L)
        
        # Step 11: Compute losses
        mse = F.mse_loss(input_image * 255., recon_image.clamp(0., 1.) * 255.)
        
        # Perceptual loss on R (more important)
        R_mse = F.mse_loss(R * 255., R_recon.clamp(0., 1.) * 255.)
        
        # L can have higher error (less important)
        L_mse = F.mse_loss(L * 255., L_recon.clamp(0., 1.) * 255.)
        
        # Weighted loss: R is 3x more important than L
        weighted_loss = 0.75 * R_mse + 0.25 * L_mse
        
        return {
            'recon_image': recon_image,
            'R_recon': R_recon,
            'L_recon': L_recon,
            'R_original': R,
            'L_original': L,
            'detection_map': detection_map,
            'mse': mse,
            'R_mse': R_mse,
            'L_mse': L_mse,
            'weighted_loss': weighted_loss,
            'CBR': CBR,
            'SNR': SNR,
            'R_enhance': R_enhance,
            # New: Transmission statistics
            'R_bits': R_bits,
            'L_bits': L_bits,
            'total_bits': total_bits,
            'R_bit_ratio': package['R_ratio'],
            'L_bit_ratio': package['L_ratio'],
            'R_quantization': self.packager.R_quantization_bits,
            'L_quantization': self.packager.L_quantization_bits
        }
    
    def get_compression_ratio(self):
        """
        Estimate overall compression ratio
        """
        R_params = sum(p.numel() for p in self.R_encoder.parameters())
        L_params = sum(p.numel() for p in self.L_encoder.parameters())
        total_params = R_params + L_params
        
        return {
            'R_encoder_params': R_params,
            'L_encoder_params': L_params,
            'total_params': total_params,
            'R_ratio': R_params / total_params,
            'L_ratio': L_params / total_params
        }


def create_video_transmission_model(args, config):
    """
    Factory function to create the model
    """
    model = VideoTransmissionModel(args, config)
    
    if config.logger:
        config.logger.info("="*70)
        config.logger.info("VIDEO TRANSMISSION MODEL")
        config.logger.info("="*70)
        config.logger.info("Components:")
        config.logger.info("  1. RetiNet Decomposition (R + L)")
        config.logger.info("  2. Asymmetric Encoders (High-quality R, Lossy L)")
        config.logger.info("  3. JSCC Channel Transmission")
        config.logger.info("  4. Joint Decoder")
        config.logger.info("  5. Detection-Guided Fusion")
        
        stats = model.get_compression_ratio()
        config.logger.info(f"\nCompression Statistics:")
        config.logger.info(f"  R Encoder: {stats['R_encoder_params']:,} params ({stats['R_ratio']*100:.1f}%)")
        config.logger.info(f"  L Encoder: {stats['L_encoder_params']:,} params ({stats['L_ratio']*100:.1f}%)")
        config.logger.info(f"  Total: {stats['total_params']:,} params")
        config.logger.info("="*70)
    
    return model


# Example usage and testing
if __name__ == "__main__":
    import numpy as np
    
    # Mock args and config
    class Args:
        channel_type = 'awgn'
        multiple_snr = "1,4,7,10,13"
        C = "192"
        model = 'SwinJSCC_w/_SAandRA'
    
    class Config:
        img_size = (256, 256)
        pass_channel = True
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger = None
        norm = True
        downsample = 3
        encoder_kwargs = {}
        decoder_kwargs = {}
    
    args = Args()
    config = Config()
    
    # Create model
    model = create_video_transmission_model(args, config)
    model = model.to(config.device)
    model.eval()
    
    # Test forward pass
    print("\n" + "="*70)
    print("TESTING VIDEO TRANSMISSION MODEL")
    print("="*70)
    
    batch_size = 2
    test_image = torch.randn(batch_size, 3, 256, 256).to(config.device)
    
    print(f"\nInput shape: {test_image.shape}")
    
    with torch.no_grad():
        output = model(test_image, given_SNR=10)
    
    print(f"\nOutputs:")
    print(f"  Reconstructed image: {output['recon_image'].shape}")
    print(f"  R component: {output['R_recon'].shape}")
    print(f"  L component: {output['L_recon'].shape}")
    print(f"  Detection map: {output['detection_map'].shape}")
    
    print(f"\nMetrics:")
    print(f"  Overall MSE: {output['mse'].item():.4f}")
    print(f"  R MSE: {output['R_mse'].item():.4f}")
    print(f"  L MSE: {output['L_mse'].item():.4f}")
    print(f"  Weighted Loss: {output['weighted_loss'].item():.4f}")
    print(f"  Compression Ratio (CBR): {output['CBR']:.4f}")
    print(f"  Channel SNR: {output['SNR']} dB")
    
    print(f"\n🔧 Unified Transmission Statistics:")
    print(f"  Total bits: {output['total_bits']}")
    print(f"  Compression achieved through: Quantization difference, not separate channels!")
    
    print("\n" + "="*70)
    print("✓ Model test completed successfully!")
    print("="*70)

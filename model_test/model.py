import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from ultralytics import YOLO
from train_cfg import TrackingConfig, ModelConfig, TrainingConfig

class AdaptiveGatingModule(nn.Module):
    def __init__(self, channels=3, reduction=16):
        super().__init__()
        # Computes difference between Current and Previous BG
        self.comparator = nn.Sequential(
            nn.Conv2d(channels * 2, 16, kernel_size=4, stride=4), 
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=4), 
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, 1)
        )
        
        # Initialize bias to positive value to encourage gate opening at start
        # Sigmoid(2.0) ~= 0.88, so it will start open even with high threshold
        nn.init.constant_(self.comparator[-1].bias, 2.0)

    def forward(self, current_bg, prev_bg, hard_threshold=0.5):
        x = torch.cat([current_bg, prev_bg], dim=1)
        logits = self.comparator(x)
        prob = torch.sigmoid(logits).view(-1, 1, 1, 1)
        
        if self.training:
            # Straight-Through Estimator
            decision_hard = (prob > hard_threshold).float()
            decision = decision_hard - prob.detach() + prob
        else:
            decision = (prob > hard_threshold).float()
            
        return decision, prob

# --- JSCC CODEC ---
class FeatureCodec(nn.Module):
    def __init__(self, in_c=3, latent_dim=64):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_c, 16, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 64, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv2d(64, latent_dim, 3, 1, 1)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 64, 3, 1, 1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64,64, 5, 1, 2, output_padding=0), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 32, 5, 1, 2, output_padding=0), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 16, 5, 2, 2, output_padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(16, in_c, 5, 2, 2, output_padding=1), nn.Sigmoid()
        )

    def forward(self, x, snr_db, add_noise=None):
        """
        Args:
            x: Input tensor
            snr_db: Channel SNR in dB
            add_noise: If True, add channel noise. If None, add noise only during training.
        """
        z = self.encoder(x)
        # Add channel noise if training or explicitly requested
        should_add_noise = add_noise if add_noise is not None else self.training
        if should_add_noise:
            pwr = torch.mean(z ** 2)
            noise_pwr = pwr * (10 ** (-snr_db / 10))
            z = z + torch.randn_like(z) * torch.sqrt(noise_pwr)
        return self.decoder(z), z
    
# --- VIT FUSION ---
class ViTFusionLayer(nn.Module):
    def __init__(self, img_size=256, dim=256, depth=4, heads=8):
        super().__init__()
        
        # Hybrid CNN Encoder to get tokens
        self.feature_extract = nn.Sequential(
            nn.Conv2d(3, 64, 7, 1, 3), nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
            nn.Conv2d(128, dim, 4, 2, 1), nn.GELU()
        )
        
        self.flat_dim = (img_size // 4) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.flat_dim, dim))
        
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim*2, 
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        
        # Decoder
        class ResBlock(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.net = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.InstanceNorm2d(c), nn.GELU(),
                                       nn.Conv2d(c, c, 3, 1, 1), nn.InstanceNorm2d(c))
            def forward(self, x): return x + self.net(x)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 128, 4, 2, 1), nn.GELU(), ResBlock(128),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GELU(), ResBlock(64),
            nn.Conv2d(64, 3, 3, 1, 1), nn.Sigmoid()
        )

    def forward(self, x):
        B = x.shape[0]
        feat = self.feature_extract(x)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]
        refined_tokens = self.transformer(tokens)
        refined_feat = refined_tokens.transpose(1, 2).view(b, c, h, w)
        return self.decoder(refined_feat) + x

class AdaptiveSemanticModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.cfg = config
        
        self.gate = AdaptiveGatingModule()
        self.bg_codec = FeatureCodec(latent_dim=config.latent_dim)
        self.obj_codec = FeatureCodec(latent_dim=config.latent_dim)
        
        self.fusion_vit = ViTFusionLayer(
            dim=config.vit_dim, 
            depth=config.vit_depth, 
            heads=config.vit_heads
        )

    def forward(self, bg_input, object_batch_list, prev_bg, snr_db=15.0, add_noise=None):
        """
        Args:
            bg_input: Background image
            object_batch_list: List of detected objects
            prev_bg: Previous background
            snr_db: Channel SNR in dB
            add_noise: If True, add channel noise during evaluation. If None, add only during training.
        """
        device = bg_input.device
        B, C, H, W = bg_input.shape
        
        # 1. Gate
        decision, gate_prob = self.gate(bg_input, prev_bg, hard_threshold=self.cfg.gate_threshold)
        
        # 2. Background
        rec_bg_delta, bg_latent = self.bg_codec(bg_input, snr_db, add_noise=add_noise)
        # Upsample rec_bg_delta if needed
        if rec_bg_delta.shape[2:] != prev_bg.shape[2:]:
            rec_bg_delta = torch.nn.functional.interpolate(
                rec_bg_delta, size=prev_bg.shape[2:], mode='bilinear', align_corners=False)
        # Apply Gate
        current_bg = (decision * rec_bg_delta) + ((1 - decision) * prev_bg)
        # Calculate rate as number of elements in latent (bits per frame)
        latent_numel = torch.numel(bg_latent)
        bg_rate = (latent_numel * decision.mean()) / B
        
        # 3. Objects
        composite = current_bg.clone()
        obj_rate = torch.tensor(0.0, device=device)
        total_objects = 0
        
        for b in range(B):
            objs = object_batch_list[b]
            if not objs: continue
            patches = torch.stack([o['patch_tensor'] for o in objs]).to(device)
            rec_patches, latents = self.obj_codec(patches, snr_db, add_noise=add_noise)
            # Rate = number of latent elements per object
            latent_numel_obj = torch.numel(latents)
            obj_rate += latent_numel_obj
            total_objects += len(objs)
            
            # Debug: Print object info on first forward
            if not hasattr(self, '_obj_debug_printed') and total_objects > 0:
                print(f"  Obj Patches shape: {patches.shape}")
                print(f"  Obj Latent shape: {latents.shape}")
                print(f"  Obj Latent elements: {latent_numel_obj}")
                print(f"  Objects in batch: {len(objs)}")
                self._obj_debug_printed = True
            
            for i, obj in enumerate(objs):
                x, y, w, h = obj['bbox_scaled']
                x, y = max(0, x), max(0, y)
                w, h = min(w, W-x), min(h, H-y)
                if w<=0 or h<=0: continue
                
                patch_resized = F.interpolate(rec_patches[i].unsqueeze(0), size=(h, w), mode='bilinear').squeeze(0)
                # Debug: Print shapes before assignment
                if patch_resized.shape[1] != h or patch_resized.shape[2] != w:
                    print(f"Patch shape: {patch_resized.shape}, Target: ({h}, {w})")
                    patch_resized = F.interpolate(patch_resized.unsqueeze(0), size=(h, w), mode='bilinear').squeeze(0)
                if composite.shape[3] < x+w or composite.shape[2] < y+h:
                    print(f"Composite shape: {composite.shape}, x:{x}, y:{y}, w:{w}, h:{h}")
                    # Optionally, skip or crop to fit
                    w = min(w, composite.shape[3] - x)
                    h = min(h, composite.shape[2] - y)
                    patch_resized = patch_resized[:, :h, :w]
                composite[b, :, y:y+h, x:x+w] = patch_resized
                
        # Normalize rate by batch (average bits per frame)
        obj_rate = obj_rate / max(1, B)
        
        # 4. Fusion
        final_frame = self.fusion_vit(composite)
        
        return final_frame, current_bg, {
            'bg_rate': bg_rate, 
            'obj_rate': obj_rate, 
            'gate_prob': gate_prob.mean(),
            'total_objects': total_objects
        }

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from collections import defaultdict

# You should import your FishReIDNetwork definition here
from tracking import FishReIDNetwork 

def compute_identity_consistency_loss(recon_frames, object_data, reid_model, device):
    # The Re-ID model is used for feature extraction, so it should be in eval mode.
    reid_model.eval()
    
    # This dictionary will store embeddings grouped by their unique track ID
    track_embeddings = defaultdict(list)
    
    # Define the exact same transformation the Re-ID network expects
    reid_transform = transforms.Compose([
        transforms.Resize((128, 64), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Iterate through each frame in the batch
    for i in range(recon_frames.shape[0]):
        if i >= len(object_data) or not isinstance(object_data[i], dict):
            continue

        bboxes = object_data[i].get('bboxes', [])
        track_ids = object_data[i].get('track_ids', [])

        for bbox, track_id in zip(bboxes, track_ids):
            x, y, w, h = [int(v) for v in bbox]
            
            # Safety checks for bounding box dimensions
            H, W = recon_frames.shape[2:]
            x, w = max(0, x), max(1, w)
            y, h = max(0, y), max(1, h)
            if x + w > W: w = W - x
            if y + h > H: h = H - y
            if w <= 1 or h <= 1: continue

            # Crop the object from the RECONSTRUCTED frame
            crop = recon_frames[i, :, y:y+h, x:x+w].unsqueeze(0)
            
            # Apply transformations and get the embedding
            crop_transformed = reid_transform(crop)
            
            # We don't need gradients for the Re-ID model itself, only for the crops (recon_frames)
            # The reid_model is just a "critic" or a feature extractor here.
            embedding = reid_model(crop_transformed)
            
            track_embeddings[track_id].append(embedding.squeeze())

    # Calculate the variance of embeddings for each track that appeared more than once
    consistency_loss = torch.tensor(0.0, device=device)
    num_valid_tracks = 0
    
    for track_id, embeddings in track_embeddings.items():
        if len(embeddings) > 1:
            embeddings_tensor = torch.stack(embeddings)
            
            # Variance along feature dimension, averaged. Low variance means high consistency.
            variance = torch.var(embeddings_tensor, dim=0).mean()
            consistency_loss += variance
            num_valid_tracks += 1
            
    # Average the loss over the number of valid tracks to make it batch-size independent
    if num_valid_tracks > 0:
        return consistency_loss / num_valid_tracks
    
    return torch.tensor(0.0, device=device)

def tracking_centric_loss(recon_frames, gt_frames, object_data, reid_model, metrics,
                          lambda_rate=1e-3, lambda_identity=0.5):
    """
    A loss function that combines reconstruction, rate, and tracking consistency.
    """
    device = recon_frames.device
    
    # 1. Standard Reconstruction Loss (e.g., MSE)
    recon_loss = F.mse_loss(recon_frames, gt_frames)
    
    # 2. Rate Loss (from model metrics)
    rate_loss = metrics['total_rate']
    
    # 3. Identity Consistency Loss for Tracking
    identity_loss = compute_identity_consistency_loss(recon_frames, object_data, reid_model, device)

    # 4. Total Combined Loss
    total_loss = (recon_loss + 
                  lambda_rate * rate_loss + 
                  lambda_identity * identity_loss)
    
    loss_dict = {
        'total': total_loss.item(),
        'reconstruction': recon_loss.item(),
        'rate': rate_loss.item(),
        'identity_loss': identity_loss.item()
    }
    
    return total_loss, loss_dict

# Helper functions like calculate_psnr should be defined or imported
def calculate_psnr(img1, img2, max_val=1.0):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0: return float('inf')
    return 20 * torch.log10(max_val / torch.sqrt(mse))
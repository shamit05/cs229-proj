"""
Shared loss classes and metrics for affordance training.
Extracted from train_affordance.py for use across multiple scripts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WeightedBCEWithLogitsLoss(nn.Module):
    """Weighted BCE for keypoint detection with class imbalance handling."""
    
    def __init__(self, pos_weight=100.0):
        super().__init__()
        self.pos_weight = pos_weight
        
    def forward(self, inputs, targets):
        """Forward pass with custom weighting."""
        # Ensure targets are float32 for BCE loss
        targets = targets.float()
        
        # Compute BCE with logits manually to apply custom weights
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Handle case where there are no positive or negative samples
        pos_mask = targets == 1
        neg_mask = targets == 0
        
        if pos_mask.sum() > 0:
            loss_from_positive = bce_loss[pos_mask].mean()
        else:
            loss_from_positive = 0.0
            
        if neg_mask.sum() > 0:
            loss_from_negative = bce_loss[neg_mask].mean()
        else:
            loss_from_negative = 0.0
            
        return loss_from_positive + loss_from_negative


class WeightedMSELoss(nn.Module):
    """Weighted MSE that emphasizes peak regions."""
    
    def __init__(self, peak_weight=10.0):
        super().__init__()
        self.peak_weight = peak_weight
        
    def forward(self, inputs, targets):
        """Forward pass with peak region weighting."""
        # Ensure targets are float32 for MSE loss
        targets = targets.float()
        
        # Compute MSE loss
        mse_loss = F.mse_loss(inputs, targets, reduction='none')
        
        # Create weight mask: higher weight for peak regions (higher values)
        weight_mask = 1.0 + (targets * (self.peak_weight - 1.0))
        
        # Apply weight mask to loss
        weighted_loss = mse_loss * weight_mask
        return weighted_loss.mean()


def calculate_affordance_metrics(predictions, targets, keypoint_threshold=0.5):
    """Calculate regression metrics for affordance map using connected components analysis."""
    try:
        from skimage import measure
        from skimage.morphology import binary_dilation
        skimage_available = True
    except ImportError:
        print("Warning: skimage not available, falling back to simple peak distance")
        skimage_available = False
    
    # Ensure predictions and targets are valid tensors
    predictions = torch.sigmoid(predictions)
    
    # Handle NaN/Inf values in predictions
    predictions = torch.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=0.0)
    targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Ensure all values are in valid range
    predictions = torch.clamp(predictions, 0.0, 1.0)
    targets = torch.clamp(targets, 0.0, 1.0)
    
    batch_size = predictions.shape[0]
    
    if skimage_available:
        # Full metrics calculation with connected components
        mse_values = []
        mae_values = []
        centroid_distances = []
        highest_heat_distances = []
        
        for b in range(batch_size):
            pred_map = predictions[b, 0].cpu().numpy()
            target_map = targets[b, 0].cpu().numpy()
            
            # Ensure arrays are finite
            pred_map = np.nan_to_num(pred_map, nan=0.0, posinf=1.0, neginf=0.0)
            target_map = np.nan_to_num(target_map, nan=0.0, posinf=1.0, neginf=0.0)
            
            # MSE and MAE
            mse = np.mean((pred_map - target_map) ** 2)
            mae = np.mean(np.abs(pred_map - target_map))
            mse_values.append(mse)
            mae_values.append(mae)
            
            # Find keypoint in target (ground truth)
            target_binary = (target_map >= keypoint_threshold).astype(np.uint8)
            target_labels = measure.label(target_binary)
            target_regions = measure.regionprops(target_labels)
            
            if len(target_regions) > 0:
                # Get centroid of largest target region
                largest_target = max(target_regions, key=lambda r: r.area)
                target_centroid = largest_target.centroid
                target_y, target_x = target_centroid
            else:
                # Fallback to peak location
                target_flat = target_map.flatten()
                target_peak_idx = np.argmax(target_flat)
                target_y, target_x = np.unravel_index(target_peak_idx, target_map.shape)
            
            # Find keypoint in prediction
            pred_binary = (pred_map >= keypoint_threshold).astype(np.uint8)
            pred_labels = measure.label(pred_binary)
            pred_regions = measure.regionprops(pred_labels)
            
            if len(pred_regions) > 0:
                # Get centroid of largest predicted region
                largest_pred = max(pred_regions, key=lambda r: r.area)
                pred_centroid = largest_pred.centroid
                pred_y, pred_x = pred_centroid
                
                centroid_distance = np.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2)
                centroid_distances.append(centroid_distance)
            else:
                # Fallback to peak location
                pred_flat = pred_map.flatten()
                pred_peak_idx = np.argmax(pred_flat)
                pred_y, pred_x = np.unravel_index(pred_peak_idx, pred_map.shape)
                centroid_distance = np.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2)
                centroid_distances.append(centroid_distance)
            
            # Highest heat distance (peak-based distance)
            pred_flat = pred_map.flatten()
            target_flat = target_map.flatten()
            
            pred_peak_idx = np.argmax(pred_flat)
            target_peak_idx = np.argmax(target_flat)
            
            h, w = pred_map.shape
            pred_y, pred_x = pred_peak_idx // w, pred_peak_idx % w
            target_y, target_x = target_peak_idx // w, target_peak_idx % w
            
            highest_heat_distance = np.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2)
            highest_heat_distances.append(highest_heat_distance)
        
        # Calculate correlation safely
        try:
            pred_flat = predictions.flatten().cpu().numpy()
            target_flat = targets.flatten().cpu().numpy()
            correlation = np.corrcoef(pred_flat, target_flat)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
        except (np.linalg.LinAlgError, ValueError):
            correlation = 0.0
        
        return {
            'mse': float(np.mean(mse_values)),
            'mae': float(np.mean(mae_values)),
            'centroid_distance': float(np.mean(centroid_distances)),
            'highest_heat_distance': float(np.mean(highest_heat_distances)),
            'correlation': float(correlation)
        }
    
    else:
        # Fallback implementation without skimage
        predictions = predictions.cpu()
        targets = targets.cpu()
        
        # Ensure valid tensors
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=0.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=0.0)
        predictions = torch.clamp(predictions, 0.0, 1.0)
        targets = torch.clamp(targets, 0.0, 1.0)
        
        predictions = torch.sigmoid(predictions)
        batch_size = predictions.shape[0]
        peak_distances = []
        
        for b in range(batch_size):
            pred_flat = predictions[b, 0].view(-1)
            target_flat = targets[b, 0].view(-1)
            
            pred_peak_idx = torch.argmax(pred_flat).item()
            target_peak_idx = torch.argmax(target_flat).item()
            
            h, w = predictions.shape[2], predictions.shape[3]
            pred_y, pred_x = pred_peak_idx // w, pred_peak_idx % w
            target_y, target_x = target_peak_idx // w, target_peak_idx % w
            
            distance = np.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2)
            peak_distances.append(distance)
        
        avg_peak_distance = np.mean(peak_distances)
        
        # Calculate simple MSE and MAE
        mse = torch.mean((predictions - targets) ** 2).item()
        mae = torch.mean(torch.abs(predictions - targets)).item()
        
        # Ensure finite values
        mse = 0.0 if np.isnan(mse) or np.isinf(mse) else mse
        mae = 0.0 if np.isnan(mae) or np.isinf(mae) else mae
        
        # Calculate correlation
        try:
            pred_flat = predictions.flatten().cpu().numpy()
            target_flat = targets.flatten().cpu().numpy()
            correlation = np.corrcoef(pred_flat, target_flat)[0, 1]
            correlation = 0.0 if np.isnan(correlation) else correlation
        except (np.linalg.LinAlgError, ValueError):
            correlation = 0.0
        
        return {
            'mse': float(mse),
            'mae': float(mae),
            'centroid_distance': float(avg_peak_distance),
            'highest_heat_distance': float(avg_peak_distance),
            'correlation': float(correlation)
        }
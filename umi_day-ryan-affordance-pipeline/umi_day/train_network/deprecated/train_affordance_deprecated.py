#!/usr/bin/env python3
"""
Hydra-based affordance training script for keypoint prediction using U-Net.
Takes depth input (HxWx1) and outputs keypoint heatmap (HxWx1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from accelerate import Accelerator
from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation
from umi_day.train_network.common.affordance_losses import calculate_affordance_metrics, WeightedBCEWithLogitsLoss, WeightedMSELoss


class SimpleUnet(nn.Module):
    """Simple U-Net for affordance prediction from depth to keypoint heatmap."""
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # Encoder (downsampling) with better initialization
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        
        # Bottleneck to prevent positional bias with better normalization
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.2)
        )
        
        # Decoder (upsampling) with skip connections
        self.dec3 = self._up_conv(512, 256)
        self.dec2 = self._up_conv(256, 128)
        self.dec1 = self._up_conv(128, 64)
        
        # Skip connection adapters to handle channel mismatches
        self.skip_adapter3 = nn.Conv2d(256, 256, kernel_size=1)
        self.skip_adapter2 = nn.Conv2d(128, 128, kernel_size=1)
        self.skip_adapter1 = nn.Conv2d(64, 64, kernel_size=1)
        
        # Final layer with better regularization
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, out_channels, kernel_size=1)
        )
        
        # Initialize weights properly
        self._initialize_weights()
        
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(2)
        )
    
    def _up_conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU()
        )
    
    def forward(self, x):
        # Ensure input is finite
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Add small random noise to prevent positional bias during training
        if self.training:
            noise_scale = 0.001
            x = x + torch.randn_like(x) * noise_scale
        
        # Encoder
        e1 = self.enc1(x)  # 224x224 -> 112x112
        e2 = self.enc2(e1)  # 112x112 -> 56x56
        e3 = self.enc3(e2)  # 56x56 -> 28x28
        e4 = self.enc4(e3)  # 28x28 -> 14x14
        
        # Bottleneck - add dropout to prevent overfitting to positions
        bottleneck = self.bottleneck(e4)
        
        # Decoder with proper skip connections
        d3 = self.dec3(bottleneck)  # 14x14 -> 28x28
        d3 = d3 + self.skip_adapter3(e3)  # Residual connection
        
        d2 = self.dec2(d3)  # 28x28 -> 56x56
        d2 = d2 + self.skip_adapter2(e2)  # Residual connection
        
        d1 = self.dec1(d2)  # 56x56 -> 112x112
        d1 = d1 + self.skip_adapter1(e1)  # Residual connection
        
        # Upsample to original size
        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 112x112 -> 224x224
        out = self.final_conv(d1)
        
        # Ensure output is finite
        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
        
        return out




class AffordanceDataset(torch.utils.data.Dataset):
    
    def __init__(self, cfg, validation=False):
        self.cfg = cfg
        self.validation = validation
        
        # Validate input configuration
        valid_inputs = ['rgb', 'depth', 'rgb_depth']
        if cfg.input_type not in valid_inputs:
            raise ValueError(f"input_type must be one of {valid_inputs}, got {cfg.input_type}")
        
        # Handle both single dataset_path (legacy) and multiple dataset_paths (new)
        if hasattr(cfg, 'dataset_paths') and cfg.dataset_paths:
            dataset_paths = cfg.dataset_paths
        elif hasattr(cfg, 'dataset_path') and cfg.dataset_path:
            dataset_paths = [cfg.dataset_path]
        else:
            raise ValueError("Either dataset_path or dataset_paths must be specified in config")
        
        # Ensure dataset_paths is a list
        if isinstance(dataset_paths, str):
            dataset_paths = [dataset_paths]
        
        print(f"Loading {len(dataset_paths)} datasets: {dataset_paths}")
        
        # Load all datasets and concatenate them
        import zarr
        self.replay_buffers = []
        self.dataset_offsets = [0]  # Track cumulative offset for each dataset
        total_length = 0
        
        for path in dataset_paths:
            try:
                with zarr.ZipStore(path, mode='r') as zip_store:
                    replay_buffer = ReplayBuffer.copy_from_store(
                        src_store=zip_store,
                        store=zarr.MemoryStore()
                    )
                    self.replay_buffers.append(replay_buffer)
                    
                    # Get length of this dataset
                    dataset_length = len(replay_buffer['camera0_main_rgb'])
                    total_length += dataset_length
                    self.dataset_offsets.append(total_length)
                    
                    print(f"  - Loaded {path}: {dataset_length} samples")
                    
            except Exception as e:
                print(f"Warning: Failed to load dataset {path}: {e}")
                continue
        
        if not self.replay_buffers:
            raise RuntimeError("No datasets could be loaded")
        
        # Check available data (using first dataset for consistency check)
        first_buffer = self.replay_buffers[0]
        self.has_rgb = 'camera0_main_rgb' in first_buffer
        self.has_keypoint = 'camera0_main_keypoint' in first_buffer
        self.has_depth = 'camera0_main_depth' in first_buffer
        
        # Validate all datasets have required data
        for i, buffer in enumerate(self.replay_buffers):
            if 'camera0_main_rgb' not in buffer:
                raise KeyError(f"camera0_main_rgb not found in dataset {dataset_paths[i]}")
            if 'camera0_main_keypoint' not in buffer:
                raise KeyError(f"camera0_main_keypoint not found in dataset {dataset_paths[i]}")
        
        # Validate depth availability if needed
        if cfg.input_type in ['depth', 'rgb_depth']:
            for i, buffer in enumerate(self.replay_buffers):
                if 'camera0_main_depth' not in buffer:
                    raise KeyError(f"camera0_main_depth not found in dataset {dataset_paths[i]} but required for input_type='{cfg.input_type}'")
        
        # Get total data length
        self.original_length = total_length
        
        # Create validation split across all datasets
        val_ratio = cfg.get('validation_ratio', 0.2)
        indices = np.arange(self.original_length)
        
        if val_ratio > 0:
            n_val = max(1, int(self.original_length * val_ratio))
            rs = np.random.RandomState(42)
            val_indices = rs.choice(indices, size=n_val, replace=False)
            train_mask = ~np.isin(indices, val_indices)
            
            if validation:
                self.indices = val_indices
            else:
                self.indices = indices[train_mask]
        else:
            self.indices = indices
        
        # Apply repeat factor for training data
        if not validation and hasattr(cfg, 'repeat') and cfg.repeat > 1:
            self.indices = np.repeat(self.indices, cfg.repeat)
            
        self.length = len(self.indices)
        print(f"Total dataset size: {self.original_length}, {'Validation' if validation else 'Training'} size: {self.length/10 if not validation else self.length}")
        
    def _get_dataset_and_index(self, global_idx):
        """Map global index to specific dataset and local index."""
        dataset_idx = 0
        while dataset_idx < len(self.dataset_offsets) - 1 and global_idx >= self.dataset_offsets[dataset_idx + 1]:
            dataset_idx += 1
        
        local_idx = global_idx - self.dataset_offsets[dataset_idx]
        return self.replay_buffers[dataset_idx], local_idx
        
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """Returns (input_tensor, keypoint_mask) pair based on input_type."""
        
        # Determine original index
        original_idx = self.indices[idx]
        
        # Get the appropriate dataset and local index
        replay_buffer, local_idx = self._get_dataset_and_index(original_idx)
        
        # Load data from zarr using index - no casting to float32 here (preserve original dtype)
        rgb = replay_buffer['camera0_main_rgb'][local_idx]
        keypoint = replay_buffer['camera0_main_keypoint'][local_idx]
        
        # Convert to torch tensors without casting to float32
        rgb = torch.from_numpy(rgb).squeeze()
        keypoint = torch.from_numpy(keypoint).squeeze()
        
        # Ensure correct tensor format [C, H, W]
        if len(rgb.shape) == 4:  # [T, C, H, W] -> [C, H, W]
            rgb = rgb[0]
        elif len(rgb.shape) == 3 and rgb.shape[0] != 3:  # [H, W, C] -> [C, H, W]
            rgb = rgb.permute(2, 0, 1)
        elif len(rgb.shape) == 2:  # [H, W] -> [1, H, W]
            rgb = rgb.unsqueeze(0)
            
        if len(keypoint.shape) == 4:  # [T, C, H, W] -> [C, H, W]
            keypoint = keypoint[0]
        elif len(keypoint.shape) == 3 and keypoint.shape[0] != 1:  # [H, W, C] -> [C, H, W]
            keypoint = keypoint.permute(2, 0, 1)
        elif len(keypoint.shape) == 2:  # [H, W] -> [1, H, W]
            keypoint = keypoint.unsqueeze(0)
        
        # Build input tensor based on configuration
        if self.cfg.input_type == 'rgb':
            input_tensor = rgb  # (3, H, W) or (1, H, W)
        elif self.cfg.input_type == 'depth':
            depth = replay_buffer['camera0_main_depth'][local_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            # check depth shape
            # print(f"DEBUG: Sample {idx} - Depth shape: {depth.shape}, dtype: {depth.dtype}, min: {depth.min()}, max: {depth.max()}")
            input_tensor = depth  # (1, H, W)
        elif self.cfg.input_type == 'rgb_depth':
            depth = replay_buffer['camera0_main_depth'][local_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            input_tensor = torch.cat([rgb, depth], dim=0)  # (4, H, W)
        
        return input_tensor, keypoint

    def close(self):
        """Close the zarr stores to free resources."""
        # MemoryStore doesn't need explicit closing, but we'll keep the method for compatibility
        pass


def save_validation_visualizations(inputs, targets, predictions, epoch, save_dir, num_samples=4):
    """Save visualization of affordance maps with RGB overlay for validation batches."""
    
    # Create figure with subplots for inputs, targets, predictions, and overlays
    fig, axes = plt.subplots(4, num_samples, figsize=(4*num_samples, 16))
    
    for i in range(min(num_samples, len(inputs))):
        # Handle different input types
        if len(inputs.shape) == 4:  # [B, C, H, W] -> use first sample
            img_tensor = inputs[i]
        else:  # [C, H, W]
            img_tensor = inputs
            
        # Convert to CPU numpy for visualization
        img_np = img_tensor.cpu().numpy()
        
        # Extract RGB image for overlay
        if img_tensor.shape[0] == 1:  # depth only
            input_img = img_np[0]
            rgb_img = None  # No RGB for overlay
            cmap_input = 'gray'
        elif img_tensor.shape[0] == 3:  # rgb only
            input_img = img_np.transpose(1, 2, 0)
            rgb_img = input_img.copy()
            # Normalize to [0, 1] range for display
            if input_img.max() > 1.0:  # If in [0, 255] range
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1)
            cmap_input = None
        elif img_tensor.shape[0] == 4:  # rgb + depth
            input_img = img_np[:3].transpose(1, 2, 0)
            rgb_img = input_img.copy()
            # Normalize to [0, 1] range for display
            if input_img.max() > 1.0:  # If in [0, 255] range
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1)
            cmap_input = None
        else:
            input_img = img_np[0]
            rgb_img = None
            cmap_input = 'gray'
        
        # Targets should be binary (0/1), predictions are raw logits
        if len(targets.shape) == 4:
            target_img = targets[i, 0].cpu().numpy()
            pred_logits = predictions[i, 0].cpu().numpy()  # Raw logits
        else:
            target_img = targets[0].cpu().numpy()
            pred_logits = predictions[0].cpu().numpy()  # Raw logits
        
        # Apply sigmoid to convert logits to probabilities [0,1]
        pred_img = torch.sigmoid(torch.tensor(pred_logits)).numpy()
        
        # Keep target as-is (binary 0/1) for visualization
        target_img = target_img  # Already binary [0,1]

        # Count nonzero pixels
        target_nonzero = np.count_nonzero(target_img > 0.5)  # Binary targets
        pred_nonzero = np.count_nonzero(pred_img > 0.5)  # Threshold sigmoid outputs
        total_pixels = target_img.size
        
        # Plot input
        if cmap_input is None:
            axes[0, i].imshow(input_img)
        else:
            axes[0, i].imshow(input_img, cmap=cmap_input)
        axes[0, i].set_title(f'Input (Epoch {epoch+1})')
        axes[0, i].axis('off')
        
        # Plot target
        axes[1, i].imshow(target_img, cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'Target Keypoint\n{target_nonzero}/{total_pixels} pixels')
        axes[1, i].axis('off')
        
        # Plot prediction
        axes[2, i].imshow(pred_img, cmap='gray', vmin=0, vmax=1)
        axes[2, i].set_title(f'Predicted Keypoint\n{pred_nonzero}/{total_pixels} pixels')
        axes[2, i].axis('off')
        
        # Create overlay with affordance on input (depth or RGB)
        affordance_heatmap = pred_img
        
        # Create RGB heatmap
        heatmap_colored = plt.cm.jet(affordance_heatmap)[:, :, :3]  # Remove alpha channel
        
        # Normalize input image for overlay (ensure it's in [0,1] range)
        if rgb_img is not None:
            if rgb_img.max() > 1.0:
                base_img = rgb_img / 255.0
            else:
                base_img = rgb_img
        else:
            # For depth inputs, create a 3-channel representation
            depth_normalized = (input_img - input_img.min()) / (input_img.max() - input_img.min() + 1e-8)
            base_img = np.stack([depth_normalized] * 3, axis=-1)
        
        # Ensure values are in [0,1] range
        base_img = np.clip(base_img, 0, 1)
        
        # Blend input image with heatmap
        overlay_alpha = 0.5  # Transparency for overlay
        overlay = base_img * (1 - overlay_alpha) + heatmap_colored * overlay_alpha
        
        axes[3, i].imshow(overlay)
        axes[3, i].set_title('Input + Affordance Overlay')
        axes[3, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/validation_outputs/epoch_{epoch+1:03d}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Print keypoint counts to console
    target_counts = []
    pred_counts = []
    for i in range(min(num_samples, len(inputs))):
        if len(targets.shape) == 4:
            target_count = np.count_nonzero(targets[i,0].cpu().numpy() > 0.5)
            pred_logits = predictions[i,0].cpu().numpy()
            pred_prob = torch.sigmoid(torch.tensor(pred_logits)).numpy()
            pred_count = np.count_nonzero(pred_prob > 0.5)  # Threshold sigmoid outputs
        else:
            target_count = np.count_nonzero(targets[0].cpu().numpy() > 0.5)
            pred_logits = predictions[0].cpu().numpy()
            pred_prob = torch.sigmoid(torch.tensor(pred_logits)).numpy()
            pred_count = np.count_nonzero(pred_prob > 0.5)  # Threshold sigmoid outputs
        target_counts.append(target_count)
        pred_counts.append(pred_count)
    
    print(f"📊 Epoch {epoch+1} validation - Target keypoints: {target_counts}")
    print(f"📊 Epoch {epoch+1} validation - Predicted keypoints (sigmoid > 0.5): {pred_counts}")


@hydra.main(version_base=None, config_path="config", config_name="train_affordance")
def train(cfg: DictConfig):
    """Main training loop using Hydra configuration."""
    
    # Initialize accelerator for lightweight multi-GPU support
    accelerator = Accelerator(
        mixed_precision=cfg.get('mixed_precision', 'no'),
        gradient_accumulation_steps=cfg.get('gradient_accumulation_steps', 1)
    )
    
    device = accelerator.device
    print(f"Using device: {device} (accelerator)")
    print(f"Accelerator process index: {accelerator.process_index}, total processes: {accelerator.num_processes}")
    
    print(f"Input type: {cfg.input_type}")
    
    # Handle dataset path printing for both single and multiple datasets
    if hasattr(cfg, 'dataset_paths') and cfg.dataset_paths:
        print(f"Dataset paths: {cfg.dataset_paths}")
    elif hasattr(cfg, 'dataset_path') and cfg.dataset_path:
        print(f"Dataset path: {cfg.dataset_path}")
    else:
        print("No dataset paths specified in config")
    
    # Create training and validation datasets
    train_dataset = AffordanceDataset(cfg, validation=False)
    val_dataset = AffordanceDataset(cfg, validation=True)
    
    # Use accelerator's batch size (accelerator handles multi-GPU automatically)
    effective_batch_size = cfg.batch_size
    
    # Auto-optimize num_workers based on CPU cores and GPU count
    cpu_count = os.cpu_count() or 1
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    # Use 2-4 workers per GPU for optimal performance
    optimal_workers = min(
        max(2, cpu_count // max(gpu_count, 1)),
        8,  # Conservative cap for stability
        cfg.get('num_workers', 8)
    )
    
    print(f"Effective batch size per GPU: {effective_batch_size}")
    print(f"Optimal workers: {optimal_workers}")
    
    # Optimized DataLoader settings for continuous GPU utilization
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=optimal_workers,
        pin_memory=cfg.get('pin_memory', True),
        persistent_workers=cfg.get('persistent_workers', True),
        prefetch_factor=cfg.get('prefetch_factor', 4),
        drop_last=True,  # Ensure consistent batch sizes
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=optimal_workers,
        pin_memory=cfg.get('pin_memory', True),
        persistent_workers=cfg.get('persistent_workers', True),
        prefetch_factor=cfg.get('prefetch_factor', 4),
    )

    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Training dataset repeat factor: {cfg.get('repeat', 1)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Training batches: {len(train_dataloader)}")
    print(f"Validation batches: {len(val_dataloader)}")
    print(f"DataLoader prefetch factor: {cfg.get('prefetch_factor', 4)}")
    print(f"Pin memory: {cfg.get('pin_memory', True)}")
    print(f"Persistent workers: {cfg.get('persistent_workers', True)}")
    
    # Compute input channels based on input_type
    if cfg.input_type == 'rgb':
        in_channels = 3
    elif cfg.input_type == 'depth':
        in_channels = 1
    elif cfg.input_type == 'rgb_depth':
        in_channels = 4
    else:
        raise ValueError(f"Unknown input_type: {cfg.input_type}")
    
    # Create model - let accelerator handle device placement
    model = SimpleUnet(
        in_channels=in_channels,
        out_channels=cfg.model.out_channels
    )

    # Let accelerator handle model wrapping and device placement
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Calculate statistics for affordance map regression (sample-based for speed)
    print("Calculating affordance map statistics...")
    total_sum = 0
    total_count = 0
    
    sample_batches = min(10, len(train_dataloader))
    with torch.no_grad():
        for i, (_, targets) in enumerate(train_dataloader):
            if i >= sample_batches:
                break
            # targets are already on the correct device via accelerator.prepare()
            total_sum += targets.sum().item()
            total_count += targets.numel()
    
    avg_density = total_sum / total_count
    if accelerator.is_main_process:
        print(f"Average affordance density (sampled): {avg_density:.6f}")
    
    
    # Initialize augmentation module
    augmentation = SynchronizedAugmentation(cfg)
    
    
    # Loss function selection
    loss_type = cfg.get('loss_type', 'weighted_bce')
    pos_weight = cfg.get('pos_weight', 100.0)  # Configurable positive class weight
    
    if loss_type == 'weighted_bce':
        criterion = WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_type == 'weighted_mse':
        criterion = WeightedMSELoss(peak_weight=10.0)
    else:
        criterion = nn.BCEWithLogitsLoss()  # Default BCE
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=1e-4)
    
    # Simple learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # Prepare everything with accelerator
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )
    

    max_grad_norm = cfg.get('max_grad_norm', 1.0)  # Gradient clipping threshold

    # Training loop (simplified with accelerator)
    if accelerator.is_main_process:
        os.makedirs(cfg.save_dir, exist_ok=True)
        os.makedirs(f"{cfg.save_dir}/validation_outputs", exist_ok=True)

    # Initialize wandb (accelerator handles distributed logging)
    if hasattr(cfg, 'logging') and WANDB_AVAILABLE:
        wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            config=wandb_cfg,
            init_kwargs={
                "wandb": {
                    "entity": cfg.logging.entity,
                    "name": cfg.logging.name,
                    "tags": cfg.logging.tags,
                    "notes": cfg.logging.notes,
                    "mode": cfg.logging.mode,
                }
            }
        )
    
    best_train_loss = float('inf')
    best_val_loss = float('inf')
    best_centroid_distance = float('inf')
    best_highest_heat_distance = float('inf')
    max_grad_norm = cfg.get('max_grad_norm', 1.0)
    
    # Helper function for depth normalization (moved here for accelerator)
    def _normalize_depth(depth_tensor):
        """Normalize depth data from float16 to [0,1] range."""
        depth = depth_tensor.float()
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return depth / 0.75
    
    # Training loop
    for epoch in range(cfg.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        num_train_batches = 0
        
        train_pbar = tqdm(
            train_dataloader, 
            desc=f"Epoch {epoch+1}/{cfg.epochs} - Training",
            disable=not accelerator.is_main_process
        )
        
        for batch_idx, (inputs, keypoint) in enumerate(train_pbar):
            # Apply augmentation
            augmentation.train()
            inputs, keypoint = augmentation(inputs, keypoint)
            
            # Normalize inputs based on input type
            if cfg.input_type == 'rgb':
                inputs = inputs / 255.0
            elif cfg.input_type == 'depth':
                inputs = _normalize_depth(inputs)
            elif cfg.input_type == 'rgb_depth':
                rgb_channels = inputs[:, :3] / 255.0
                depth_channel = _normalize_depth(inputs[:, 3:4])
                inputs = torch.cat([rgb_channels, depth_channel], dim=1)
            
            # Forward pass
            output = model(inputs)
            loss = criterion(output, keypoint)
            
            # Backward pass
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            
            # Accumulate loss
            train_loss += loss.item()
            num_train_batches += 1
            
            if accelerator.is_main_process:
                train_pbar.set_postfix({'train_loss': loss.item()})
            
            # Log to wandb
            if hasattr(cfg, 'logging') and WANDB_AVAILABLE and batch_idx % 64 == 0:
                accelerator.log({
                    'train_loss': loss.item(),
                    'epoch': epoch,
                    'batch': batch_idx,
                    'learning_rate': optimizer.param_groups[0]['lr']
                })
            
            # Save checkpoint periodically
            if accelerator.is_main_process and batch_idx % cfg.save_every == 0:
                checkpoint = {
                    'epoch': epoch,
                    'batch_idx': batch_idx,
                    'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': loss.item(),
                }
                torch.save(checkpoint, f"{cfg.save_dir}/checkpoint_latest.pth")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        num_val_batches = 0
        
        val_pbar = tqdm(
            val_dataloader, 
            desc=f"Epoch {epoch+1}/{cfg.epochs} - Validation",
            disable=not accelerator.is_main_process
        )
        
        with torch.no_grad():
            for batch_idx, (inputs, keypoint) in enumerate(val_pbar):
                # Normalize inputs based on input type
                if cfg.input_type == 'rgb':
                    inputs = inputs / 255.0
                elif cfg.input_type == 'depth':
                    inputs = _normalize_depth(inputs)
                elif cfg.input_type == 'rgb_depth':
                    rgb_channels = inputs[:, :3] / 255.0
                    depth_channel = _normalize_depth(inputs[:, 3:4])
                    inputs = torch.cat([rgb_channels, depth_channel], dim=1)

                # No augmentation during validation
                augmentation.eval()

                # Forward pass
                output = model(inputs)
                loss = criterion(output, keypoint)
                val_loss += loss.item()
                num_val_batches += 1
                
                if accelerator.is_main_process:
                    val_pbar.set_postfix({'val_loss': loss.item()})
                
                # Save visualization based on configured frequency
                save_freq = cfg.visualization.get('save_frequency', 1)
                if accelerator.is_main_process and cfg.visualization.get('save_images', True) and (epoch + 1) % save_freq == 0 and batch_idx == 0:
                    # Gather tensors from all processes for visualization
                    inputs_gathered = accelerator.gather(inputs)[:4]  # Limit to 4 samples
                    keypoint_gathered = accelerator.gather(keypoint)[:4]
                    output_gathered = accelerator.gather(output)[:4]
                    
                    save_validation_visualizations(
                        inputs_gathered, keypoint_gathered, output_gathered, epoch, cfg.save_dir
                    )
        
        # Calculate metrics on validation set (distributed)
        model.eval()
        val_metrics = {'mse': 0, 'mae': 0, 'centroid_distance': 0, 'highest_heat_distance': 0, 'correlation': 0}
        metric_batches = 0
        
        with torch.no_grad():
            for inputs, targets in val_dataloader:
                # Normalize inputs based on input type
                if cfg.input_type == 'rgb':
                    inputs = inputs / 255.0
                elif cfg.input_type == 'depth':
                    inputs = _normalize_depth(inputs)
                elif cfg.input_type == 'rgb_depth':
                    rgb_channels = inputs[:, :3] / 255.0
                    depth_channel = _normalize_depth(inputs[:, 3:4])
                    inputs = torch.cat([rgb_channels, depth_channel], dim=1)
                
                # No augmentation during metrics calculation
                augmentation.eval()
                
                outputs = model(inputs)
                batch_metrics = calculate_affordance_metrics(outputs, targets, keypoint_threshold=0.5)
                
                for key in val_metrics:
                    val_metrics[key] += batch_metrics[key]
                metric_batches += 1
        
        # Average metrics across all processes
        for key in val_metrics:
            val_metrics[key] /= max(metric_batches, 1)
            # Sum across all processes
            val_metrics[key] = accelerator.reduce(torch.tensor(val_metrics[key]).to(accelerator.device), reduction="mean").item()
        
        # Epoch summary (only on main process)
        avg_train_loss = train_loss / max(num_train_batches, 1)
        avg_val_loss = val_loss / max(num_val_batches, 1)
        
        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
            print(f"Epoch {epoch+1}/{cfg.epochs} - Val MSE: {val_metrics['mse']:.6f}, MAE: {val_metrics['mae']:.6f}")
            print(f"Epoch {epoch+1}/{cfg.epochs} - Val Centroid Distance: {val_metrics['centroid_distance']:.2f} pixels")
            print(f"Epoch {epoch+1}/{cfg.epochs} - Val Highest Heat Distance: {val_metrics['highest_heat_distance']:.2f} pixels")
            print(f"Epoch {epoch+1}/{cfg.epochs} - Val Correlation: {val_metrics['correlation']:.4f}")
        
        # Step scheduler based on validation loss
        scheduler.step(avg_val_loss)
        
        # Log epoch metrics to wandb
        if hasattr(cfg, 'logging') and WANDB_AVAILABLE:
            accelerator.log({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_mse': val_metrics['mse'],
                'val_mae': val_metrics['mae'],
                'val_centroid_distance': val_metrics['centroid_distance'],
                'val_highest_heat_distance': val_metrics['highest_heat_distance'],
                'val_correlation': val_metrics['correlation'],
                'learning_rate': optimizer.param_groups[0]['lr'],
            })
        
        # Save best models based on centroid distance (only on main process)
        if accelerator.is_main_process:
            if val_metrics['centroid_distance'] < best_centroid_distance:
                best_centroid_distance = val_metrics['centroid_distance']
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), f"{cfg.save_dir}/model_best_centroid.pth")
                print(f"New best centroid distance model saved: {best_centroid_distance:.2f} pixels")
            
            if val_metrics['highest_heat_distance'] < best_highest_heat_distance:
                best_highest_heat_distance = val_metrics['highest_heat_distance']
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), f"{cfg.save_dir}/model_best_highest_heat.pth")
                print(f"New best highest heat distance model saved: {best_highest_heat_distance:.2f} pixels")
            
            if avg_train_loss < best_train_loss:
                best_train_loss = avg_train_loss
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), f"{cfg.save_dir}/model_best_train.pth")
                print(f"New best training model saved with loss: {best_train_loss:.6f}")
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), f"{cfg.save_dir}/model_best_val.pth")
                print(f"New best validation model saved with loss: {best_val_loss:.6f}")
    
    # Close datasets to free resources
    train_dataset.close()
    val_dataset.close()
    
    # End wandb tracking
    if hasattr(cfg, 'logging') and WANDB_AVAILABLE:
        accelerator.end_training()


if __name__ == "__main__":
    train()
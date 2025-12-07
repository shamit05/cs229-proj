#!/usr/bin/env python3
"""
Standalone affordance training script using accelerator.
Independent of UMI workspace pattern, uses pure accelerator.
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
import logging
import time
from accelerate import Accelerator
from accelerate.utils import set_seed
import wandb

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation


class SimpleUnet(nn.Module):
    """Improved U-Net for affordance prediction with better skip connections and anti-bias measures."""
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # Encoder (downsampling) - with residual connections
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        
        # Improved bottleneck with dilated convolutions to prevent positional bias
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )
        
        # Decoder (upsampling) with proper skip connections
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._decoder_block(512, 256)  # 512 from skip + 256 from up
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._decoder_block(256, 128)  # 256 from skip + 128 from up
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._decoder_block(128, 64)   # 128 from skip + 64 from up
        
        # Final layer with more regularization
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(16, out_channels, kernel_size=1)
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
    
    def _decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
    
    def _initialize_weights(self):
        """Initialize weights to prevent training issues."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)  # 224x224 -> 112x112
        e2 = self.enc2(e1)  # 112x112 -> 56x56
        e3 = self.enc3(e2)  # 56x56 -> 28x28
        e4 = self.enc4(e3)  # 28x28 -> 14x14
        
        # Bottleneck with dilated convolutions
        b = self.bottleneck(e4)  # 14x14
        
        # Decoder with proper skip connections
        d3 = self.up3(b)  # 14x14 -> 28x28
        d3 = torch.cat([d3, e3], dim=1)  # Skip connection
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)  # 28x28 -> 56x56
        d2 = torch.cat([d2, e2], dim=1)  # Skip connection
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)  # 56x56 -> 112x112
        d1 = torch.cat([d1, e1], dim=1)  # Skip connection
        d1 = self.dec1(d1)
        
        # Upsample to original size
        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 112x112 -> 224x224
        out = self.final_conv(d1)
        
        return out


class AffordanceDataset(torch.utils.data.Dataset):
    
    def __init__(self, cfg, validation=False):
        self.cfg = cfg
        self.validation = validation
        
        # Validate input configuration
        valid_inputs = ['rgb', 'depth', 'rgb_depth']
        if cfg.input_type not in valid_inputs:
            raise ValueError(f"input_type must be one of {valid_inputs}, got {cfg.input_type}")
        
        # Handle both single dataset_path and multiple dataset_paths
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
        print(f"Total dataset size: {self.original_length}, {'Validation' if validation else 'Training'} size: {self.length}")
        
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
        pass


@hydra.main(version_base=None, config_path="config", config_name="train_affordance")
def train(cfg: DictConfig):
    """Main training loop using standalone accelerator (no workspace dependency)."""
    
    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision=cfg.get('mixed_precision', 'no'),
        gradient_accumulation_steps=cfg.get('gradient_accumulation_steps', 1),
        log_with="wandb" if WANDB_AVAILABLE and hasattr(cfg, 'logging') else None
    )
    
    # Set random seed for reproducibility
    set_seed(cfg.get('seed', 42))
    
    # Setup logging
    if accelerator.is_main_process:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)
        logger.info("Starting standalone affordance training")
    
    device = accelerator.device
    if accelerator.is_main_process:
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
    gpu_count = accelerator.num_processes
    
    # Use 2-4 workers per GPU for optimal performance
    optimal_workers = min(
        max(2, cpu_count // max(gpu_count, 1)),
        8,  # Conservative cap for stability
        cfg.get('num_workers', 8)
    )
    
    if accelerator.is_main_process:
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
    
    if accelerator.is_main_process:
        print(f"Training dataset size: {len(train_dataset)}")
        print(f"Training dataset repeat factor: {cfg.get('repeat', 1)}")
        print(f"Validation dataset size: {len(val_dataset)}")
        print(f"Training batches: {len(train_dataloader)}")
        print(f"Validation batches: {len(val_dataloader)}")
    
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
    
    if accelerator.is_main_process:
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize augmentation module
    augmentation = SynchronizedAugmentation(cfg)
    
# Import shared loss classes
    from umi_day.train_network.common.affordance_losses import WeightedBCEWithLogitsLoss, WeightedMSELoss, calculate_affordance_metrics

    # Visualization helper function
    def save_validation_visualizations(inputs, targets, predictions, epoch, save_dir, num_samples=4):
        """Save visualization of affordance maps with RGB overlay for validation batches."""
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Create figure with subplots for inputs, targets, predictions, and overlays
        fig, axes = plt.subplots(4, num_samples, figsize=(4*num_samples, 16))
        
        for i in range(min(num_samples, len(inputs))):
            # Handle different input types
            if len(inputs.shape) == 4:  # [B, C, H, W] -> use first sample
                img_tensor = inputs[i]
            else:  # [C, H, W]
                img_tensor = inputs
                
            # Convert to CPU numpy for visualization with float32 dtype
            img_np = img_tensor.cpu().numpy().astype(np.float32)
            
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
                input_img = np.clip(input_img, 0, 1).astype(np.float32)
                rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1).astype(np.float32)
                cmap_input = None
            elif img_tensor.shape[0] == 4:  # rgb + depth
                input_img = img_np[:3].transpose(1, 2, 0)
                rgb_img = input_img.copy()
                # Normalize to [0, 1] range for display
                if input_img.max() > 1.0:  # If in [0, 255] range
                    input_img = input_img / 255.0
                input_img = np.clip(input_img, 0, 1).astype(np.float32)
                rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1).astype(np.float32)
                cmap_input = None
            else:
                input_img = img_np[0]
                rgb_img = None
                cmap_input = 'gray'
            
            # Targets should be binary (0/1), predictions are raw logits
            if len(targets.shape) == 4:
                target_img = targets[i, 0].detach().cpu().numpy()
                pred_logits = predictions[i, 0].cpu().numpy()  # Raw logits
            else:
                target_img = targets[0].cpu().numpy()
                pred_logits = predictions[0].cpu().numpy()  # Raw logits
            
            # Apply sigmoid to convert logits to probabilities [0,1]
            pred_img = torch.sigmoid(torch.tensor(pred_logits)).numpy().astype(np.float32)
            
            # Ensure target image is float32 for matplotlib compatibility
            target_img = target_img.astype(np.float32)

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
            
            # Plot prediction - use rainbow colormap (jet)
            axes[2, i].imshow(pred_img, cmap='jet', vmin=0, vmax=1)
            axes[2, i].set_title(f'Predicted Keypoint\n{pred_nonzero}/{total_pixels} pixels')
            axes[2, i].axis('off')
            
            # Create overlay with affordance on input (depth or RGB)
            affordance_heatmap = pred_img
            
            # Create RGB heatmap using rainbow colormap (jet)
            heatmap_colored = plt.cm.jet(affordance_heatmap)[:, :, :3].astype(np.float32)  # Remove alpha channel
            
            # Normalize input image for overlay (ensure it's in [0,1] range)
            if rgb_img is not None:
                if rgb_img.max() > 1.0:
                    base_img = rgb_img / 255.0
                else:
                    base_img = rgb_img
            else:
                # For depth inputs, create a 3-channel representation
                depth_normalized = (input_img - input_img.min()) / (input_img.max() - input_img.min() + 1e-8)
                depth_normalized = depth_normalized.astype(np.float32)
                base_img = np.stack([depth_normalized] * 3, axis=-1)
            
            # Ensure values are in [0,1] range
            base_img = np.clip(base_img, 0, 1).astype(np.float32)
            
            # Blend input image with heatmap
            overlay_alpha = 0.35  # Transparency for overlay
            overlay = base_img * (1 - overlay_alpha) + heatmap_colored * overlay_alpha
            overlay = overlay.astype(np.float32)
            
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

    # Create organized checkpoint directories based on input mode
    checkpoint_base_dir = Path(cfg.save_dir) / cfg.input_type
    checkpoint_base_dir.mkdir(parents=True, exist_ok=True)
    
    # Create validation outputs directory
    validation_dir = checkpoint_base_dir / "validation_outputs"
    validation_dir.mkdir(parents=True, exist_ok=True)
    
    if accelerator.is_main_process:
        print(f"Checkpoint directory: {checkpoint_base_dir}")

    # Loss function selection
    loss_type = cfg.get('loss_type', 'weighted_bce')
    
    if loss_type == 'weighted_bce':
        pos_weight = cfg.get('pos_weight', 100.0)
        criterion = WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_type == 'weighted_mse':
        peak_weight = cfg.get('peak_weight', 10.0)
        criterion = WeightedMSELoss(peak_weight=peak_weight)
    elif loss_type == 'mse':
        criterion = nn.MSELoss()
    else:
        criterion = WeightedBCEWithLogitsLoss(pos_weight=100.0)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=1e-4)
    
    # Simple learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=accelerator.is_main_process
    )
    
    # Initialize wandb
    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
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
    
    # Prepare everything with accelerator
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )
    
    max_grad_norm = cfg.get('max_grad_norm', 1.0)  # Gradient clipping threshold
    
    # Helper function for depth normalization
    def _normalize_depth(depth_tensor):
        """Normalize depth data from float16 to [0,1] range."""
        depth = depth_tensor.float()
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return depth / 0.75
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(cfg.epochs):
        epoch_start_time = time.time()
        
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
            
            # Ensure consistent dtype with model
            model_dtype = next(model.parameters()).dtype
            inputs = inputs.to(model_dtype)
            keypoint = keypoint.to(model_dtype)
            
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
            if WANDB_AVAILABLE and hasattr(cfg, 'logging') and batch_idx % 64 == 0:
                accelerator.log({
                    'train_loss': loss.item(),
                    'epoch': epoch,
                    'batch': batch_idx,
                    'learning_rate': optimizer.param_groups[0]['lr']
                })
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        num_val_batches = 0
        
        # Store predictions and targets for metrics calculation
        all_predictions = []
        all_targets = []
        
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

                # Ensure consistent dtype with model
                model_dtype = next(model.parameters()).dtype
                inputs = inputs.to(model_dtype)
                keypoint = keypoint.to(model_dtype)

                # No augmentation during validation
                augmentation.eval()
                
                # Forward pass
                output = model(inputs)
                loss = criterion(output, keypoint)
                val_loss += loss.item()
                num_val_batches += 1
                
                # Collect predictions and targets for metrics
                all_predictions.append(output)
                all_targets.append(keypoint)
                
                if accelerator.is_main_process:
                    val_pbar.set_postfix({'val_loss': loss.item()})
                    
                # Save visualization every validation pass (first batch only)
                if accelerator.is_main_process and batch_idx == 0:
                    # Use first 4 samples from this batch
                    sample_inputs = inputs[:4]
                    sample_targets = keypoint[:4]
                    sample_predictions = output[:4]
                    
                    # Save comprehensive visualizations
                    save_validation_visualizations(
                        sample_inputs, sample_targets, sample_predictions, epoch, str(checkpoint_base_dir)
                    )
                    
                    # Also log the validation visualization to wandb
                    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                        try:
                            viz_path = f"{checkpoint_base_dir}/validation_outputs/epoch_{epoch+1:03d}.png"
                            if os.path.exists(viz_path):
                                wandb.log({'validation_visualizations': wandb.Image(viz_path)})
                        except Exception as e:
                            print(f"Warning: Failed to log visualization to wandb: {e}")
        
        # Calculate average losses
        avg_train_loss = train_loss / max(num_train_batches, 1)
        avg_val_loss = val_loss / max(num_val_batches, 1)
        
        # Calculate affordance-specific metrics
        affordance_metrics = {}
        if len(all_predictions) > 0 and accelerator.is_main_process:
            try:
                # Concatenate all predictions and targets
                all_predictions_tensor = torch.cat(all_predictions, dim=0)
                all_targets_tensor = torch.cat(all_targets, dim=0)
                
                # Calculate affordance metrics using the imported function
                affordance_metrics = calculate_affordance_metrics(
                    all_predictions_tensor, 
                    all_targets_tensor,
                    keypoint_threshold=cfg.get('keypoint_threshold', 0.5)
                )
            except Exception as e:
                print(f"Warning: Failed to calculate affordance metrics: {e}")
                affordance_metrics = {
                    'mse': 0.0,
                    'mae': 0.0,
                    'centroid_distance': 0.0,
                    'highest_heat_distance': 0.0,
                    'correlation': 0.0
                }
        
        epoch_duration = time.time() - epoch_start_time
        
        # Get GPU memory usage
        gpu_memory = {}
        if torch.cuda.is_available() and accelerator.is_main_process:
            try:
                gpu_memory = {
                    'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
                    'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,   # GB
                    'gpu_memory_cached': torch.cuda.memory_reserved() / 1024**3,     # GB
                }
            except:
                gpu_memory = {}
        
        # Step scheduler based on validation loss
        scheduler.step(avg_val_loss)
        
        # Log epoch metrics
        if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
            log_data = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'val_mse': affordance_metrics.get('mse', 0.0),
                'val_mae': affordance_metrics.get('mae', 0.0),
                'val_centroid_distance': affordance_metrics.get('centroid_distance', 0.0),
                'val_highest_heat_distance': affordance_metrics.get('highest_heat_distance', 0.0),
                'val_correlation': affordance_metrics.get('correlation', 0.0),
                'epoch_duration': epoch_duration,
                **gpu_memory
            }
            accelerator.log(log_data)
        
        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), checkpoint_base_dir / "model_best.pth")
                print(f"New best validation model saved: {checkpoint_base_dir}/model_best.pth")
                
                # Log best model to wandb
                if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                    try:
                        # Create wandb artifact for best model
                        best_model_artifact = wandb.Artifact(
                            name="affordance-model-best",
                            type="model",
                            description=f"Best affordance model (val_loss: {best_val_loss:.6f})"
                        )
                        best_model_artifact.add_file(str(checkpoint_base_dir / "model_best.pth"))
                        wandb.log_artifact(best_model_artifact)
                        print(f"📊 Best model logged to wandb: affordance-model-best")
                    except Exception as e:
                        print(f"Warning: Failed to log best model to wandb: {e}")
        
        # Save checkpoint every N epochs
        if accelerator.is_main_process and (epoch + 1) % cfg.get('save_every_epochs', 10) == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_mse': affordance_metrics.get('mse', 0.0),
                'val_mae': affordance_metrics.get('mae', 0.0),
                'val_centroid_distance': affordance_metrics.get('centroid_distance', 0.0),
                'val_highest_heat_distance': affordance_metrics.get('highest_heat_distance', 0.0),
                'val_correlation': affordance_metrics.get('correlation', 0.0),
            }
            checkpoint_path = checkpoint_base_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, checkpoint_path)
            print(f"📁 Epoch {epoch+1} checkpoint saved: {checkpoint_path}")
            
            # Log checkpoint to wandb
            if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                try:
                    # Create wandb artifact for checkpoint
                    artifact = wandb.Artifact(
                        name=f"affordance-checkpoint-epoch-{epoch+1}",
                        type="model",
                        description=f"Affordance model checkpoint at epoch {epoch+1}"
                    )
                    artifact.add_file(checkpoint_path)
                    wandb.log_artifact(artifact)
                    print(f"📊 Checkpoint logged to wandb: affordance-checkpoint-epoch-{epoch+1}")
                except Exception as e:
                    print(f"Warning: Failed to log checkpoint to wandb: {e}")

        # Always save latest checkpoint for resuming
        if accelerator.is_main_process:
            latest_checkpoint = {
                'epoch': epoch,
                'model_state_dict': accelerator.unwrap_model(model).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_mse': affordance_metrics.get('mse', 0.0),
                'val_mae': affordance_metrics.get('mae', 0.0),
                'val_centroid_distance': affordance_metrics.get('centroid_distance', 0.0),
                'val_highest_heat_distance': affordance_metrics.get('highest_heat_distance', 0.0),
                'val_correlation': affordance_metrics.get('correlation', 0.0),
            }
            latest_checkpoint_path = checkpoint_base_dir / "checkpoint_latest.pth"
            torch.save(latest_checkpoint, latest_checkpoint_path)
            
            # Log latest checkpoint to wandb
            if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                try:
                    # Create wandb artifact for latest checkpoint
                    latest_artifact = wandb.Artifact(
                        name="affordance-checkpoint-latest",
                        type="model",
                        description="Latest affordance model checkpoint for resuming training"
                    )
                    latest_artifact.add_file(latest_checkpoint_path)
                    wandb.log_artifact(latest_artifact)
                    print(f"📊 Latest checkpoint logged to wandb: affordance-checkpoint-latest")
                except Exception as e:
                    print(f"Warning: Failed to log latest checkpoint to wandb: {e}")
    
    # Close datasets
    train_dataset.close()
    val_dataset.close()
    
    # Log final model to wandb
    if accelerator.is_main_process and WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
        try:
            # Create final model artifact
            final_model_artifact = wandb.Artifact(
                name="affordance-model-final",
                type="model",
                description="Final affordance model after training completion"
            )
            final_model_artifact.add_file(str(checkpoint_base_dir / "model_best.pth"))
            wandb.log_artifact(final_model_artifact)
            print(f"📊 Final model logged to wandb: affordance-model-final")
        except Exception as e:
            print(f"Warning: Failed to log final model to wandb: {e}")
    
    # End wandb tracking
    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
        accelerator.end_training()
    
    if accelerator.is_main_process:
        print("Training completed!")


if __name__ == "__main__":
    train()
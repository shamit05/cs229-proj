#!/usr/bin/env python3
"""
Testing script for affordance model inference and evaluation.
Uses the same metrics calculation as train_affordance.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import matplotlib.pyplot as plt
from accelerate import Accelerator
from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

from umi_day.train_network.dataset.deprecated.affordance_dataset import AffordanceDataset
from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation


class SimpleUnet(nn.Module):
    """Enhanced U-Net for affordance prediction with advanced anti-bias measures."""
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        # Encoder with residual connections and anti-bias measures
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)
        
        # Enhanced bottleneck with multi-scale dilated convolutions and attention
        self.bottleneck = nn.Sequential(
            # Multi-scale feature extraction
            nn.Conv2d(512, 512, kernel_size=1, padding=0),  # 1x1 conv for channel mixing
            nn.BatchNorm2d(512),
            nn.GELU(),
            
            # Dilated convolutions with increasing receptive field
            nn.Conv2d(512, 512, kernel_size=3, padding=1, dilation=1, groups=16),  # Depthwise separable
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2, groups=16),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=4, dilation=4, groups=16),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=8, dilation=8, groups=16),  # Larger dilation
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
        )
        
        # Attention mechanism to prevent positional bias
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 512 // 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(512 // 16, 512, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Decoder with enhanced skip connections and anti-aliasing
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.dec3 = self._decoder_block(512, 256)  # 512 from skip + 256 from up
        
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.dec2 = self._decoder_block(256, 128)  # 256 from skip + 128 from up
        
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.dec1 = self._decoder_block(128, 64)   # 128 from skip + 64 from up
        
        # Enhanced final layer with additional regularization
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=4),  # Group conv for efficiency
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Dropout2d(0.2),
            
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(16, out_channels, kernel_size=1)
        )
        
        # Initialize weights with improved initialization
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
        
        # Bottleneck with dilated convolutions and attention
        b = self.bottleneck(e4)  # 14x14
        
        # Apply attention mechanism to prevent positional bias
        attention_weights = self.attention(b)
        b = b * attention_weights  # Channel-wise attention
        
        # Decoder with enhanced skip connections
        d3 = self.up3(b)  # 14x14 -> 28x28
        d3 = torch.cat([d3, e3], dim=1)  # Skip connection with proper alignment
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)  # 28x28 -> 56x56
        d2 = torch.cat([d2, e2], dim=1)  # Skip connection
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)  # 56x56 -> 112x112
        d1 = torch.cat([d1, e1], dim=1)  # Skip connection
        d1 = self.dec1(d1)
        
        # Upsample to original size with anti-aliasing
        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 112x112 -> 224x224
        out = self.final_conv(d1)
        
        return out


def _normalize_inputs(inputs, input_type):
    """Normalize inputs based on data type and input configuration (matching workspace)."""
    if input_type == 'rgb':
        if inputs.dtype == torch.uint8:
            inputs = inputs.float() / 255.0
    elif input_type == 'depth':
        # Handle depth normalization
        inputs = inputs.float()
        inputs = torch.nan_to_num(inputs, nan=0.0, posinf=0.0, neginf=0.0)
        # Clip to reasonable depth range and normalize
        inputs = torch.clamp(inputs, 0.0, 2.0)  # Clip to 0-2 meters
        inputs = inputs / 2.0  # Normalize to [0,1]
    elif input_type == 'rgb_depth':
        # Handle RGB+depth normalization
        if len(inputs.shape) == 4:  # [B, C, H, W]
            # RGB channels (first 3)
            rgb_part = inputs[:, :3]
            if rgb_part.dtype == torch.uint8:
                rgb_part = rgb_part.float() / 255.0
            
            # Depth channel (4th channel)
            if inputs.shape[1] >= 4:
                depth_part = inputs[:, 3:4]
                depth_part = torch.nan_to_num(depth_part, nan=0.0, posinf=0.0, neginf=0.0)
                depth_part = torch.clamp(depth_part, 0.0, 2.0)
                depth_part = depth_part / 2.0
                
                inputs = torch.cat([rgb_part, depth_part], dim=1)
            else:
                inputs = rgb_part
        else:
            # Handle single sample case
            if inputs.dtype == torch.uint8:
                inputs = inputs.float()
            if len(inputs) >= 4:  # RGB-D case
                inputs[:3] = inputs[:3] / 255.0
                inputs[3:4] = torch.clamp(inputs[3:4], 0.0, 2.0) / 2.0
            elif len(inputs) == 3:  # RGB case
                inputs = inputs / 255.0
            else:  # Depth case
                inputs = torch.clamp(inputs, 0.0, 2.0) / 2.0

    return inputs

def save_test_visualizations(inputs, targets, predictions, save_dir, indices, input_type):
    """Save visualization of affordance maps for test dataset."""
    os.makedirs(save_dir, exist_ok=True)
    
    num_samples = min(10, len(inputs))
    
    for i in range(num_samples):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Handle input tensor
        if len(inputs.shape) == 4:
            img_tensor = inputs[i]
        else:
            img_tensor = inputs
            
        # Convert to CPU numpy
        img_np = img_tensor.cpu().numpy()
        
        # Extract RGB image for overlay
        if img_tensor.shape[0] == 1:  # depth only
            input_img = img_np[0]
            rgb_img = None
            cmap_input = 'gray'
        elif img_tensor.shape[0] == 3:  # rgb only
            input_img = img_np.transpose(1, 2, 0)
            rgb_img = input_img.copy()
            if input_img.max() > 1.0:
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1)
            cmap_input = None
        elif img_tensor.shape[0] == 4:  # rgb + depth
            input_img = img_np[:3].transpose(1, 2, 0)
            rgb_img = input_img.copy()
            if input_img.max() > 1.0:
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1)
            cmap_input = None
        else:
            input_img = img_np[0]
            rgb_img = None
            cmap_input = 'gray'
        
        # Get target and prediction
        if len(targets.shape) == 4:
            target_img = targets[i, 0].cpu().numpy()
            pred_logits = predictions[i, 0].cpu().numpy()
        else:
            target_img = targets[0].cpu().numpy()
            pred_logits = predictions[0].cpu().numpy()
        
        # Apply sigmoid to convert logits to probabilities
        pred_img = torch.sigmoid(torch.tensor(pred_logits)).numpy()
        
        # Create visualizations
        # 1. Input image
        if cmap_input is None:
            axes[0, 0].imshow(input_img)
        else:
            axes[0, 0].imshow(input_img, cmap=cmap_input)
        axes[0, 0].set_title(f'Input (Sample {indices[i]})')
        axes[0, 0].axis('off')
        
        # 2. Target keypoint
        axes[0, 1].imshow(target_img, cmap='gray', vmin=0, vmax=1)
        axes[0, 1].set_title('Target Keypoint')
        axes[0, 1].axis('off')
        
        # 3. Predicted keypoint
        axes[0, 2].imshow(pred_img, cmap='gray', vmin=0, vmax=1)
        axes[0, 2].set_title('Predicted Keypoint')
        axes[0, 2].axis('off')
        
        # 4. Overlay of prediction on RGB
        if rgb_img is not None:
            heatmap_colored = plt.cm.jet(pred_img)[:, :, :3]
            overlay_alpha = 0.5
            overlay = rgb_img * (1 - overlay_alpha) + heatmap_colored * overlay_alpha
            axes[1, 0].imshow(overlay)
            axes[1, 0].set_title('RGB + Prediction Overlay')
        else:
            axes[1, 0].imshow(pred_img, cmap='gray')
            axes[1, 0].set_title('Prediction (No RGB)')
        axes[1, 0].axis('off')
        
        # 5. Binary prediction (brightest point)
        pred_binary = np.zeros_like(pred_img)
        max_idx = np.unravel_index(np.argmax(pred_img), pred_img.shape)
        pred_binary[max_idx] = 1.0
        axes[1, 1].imshow(pred_binary, cmap='gray')
        axes[1, 1].set_title('Binary Prediction (Brightest Point)')
        axes[1, 1].axis('off')
        
        # 6. Target + Binary prediction overlay
        if rgb_img is not None:
            target_overlay = rgb_img.copy()
            target_overlay[..., 0] = np.clip(target_overlay[..., 0] + pred_binary * 0.5, 0, 1)
            target_overlay[..., 2] = np.clip(target_overlay[..., 2] + target_img * 0.5, 0, 1)
            axes[1, 2].imshow(target_overlay)
            axes[1, 2].set_title('Target (Blue) + Pred (Red)')
        else:
            combined = np.stack([pred_binary, target_img, np.zeros_like(target_img)], axis=-1)
            axes[1, 2].imshow(combined)
            axes[1, 2].set_title('Pred (Red) + Target (Green)')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'test_sample_{indices[i]}.png'), dpi=150, bbox_inches='tight')
        plt.close()


@hydra.main(version_base=None, config_path="config", config_name="test_affordance")
def test(cfg: DictConfig):
    """Main testing loop using Hydra configuration with accelerator."""
    
    # Initialize accelerator
    accelerator = Accelerator()
    
    # Only print from main process
    if accelerator.is_main_process:
        print(f"Using accelerator: {accelerator.device}")
        print(f"Input type: {cfg.input_type}")
    
    # Handle dataset path printing
    if hasattr(cfg, 'test_dataset_paths') and cfg.test_dataset_paths:
        if accelerator.is_main_process:
            print(f"Test dataset paths: {cfg.test_dataset_paths}")
    else:
        if accelerator.is_main_process:
            print("No test dataset paths specified in config")
        return
    
    # Create workspace-compatible test dataset
    class WorkspaceTestDataset(torch.utils.data.Dataset):
        def __init__(self, cfg, dataset_paths, input_type):
            self.cfg = cfg
            self.input_type = input_type
            
            # Handle dataset loading similar to workspace
            import zarr
            from umi_day.common.replay_buffer import ReplayBuffer
            
            self.replay_buffers = []
            self.dataset_offsets = [0]
            total_length = 0
            
            for path in dataset_paths:
                try:
                    with zarr.ZipStore(path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store,
                            store=zarr.MemoryStore()
                        )
                        self.replay_buffers.append(replay_buffer)
                        
                        dataset_length = len(replay_buffer['camera0_main_rgb'])
                        total_length += dataset_length
                        self.dataset_offsets.append(total_length)
                        
                except Exception as e:
                    print(f"Warning: Failed to load dataset {path}: {e}")
                    continue
            
            self.length = total_length
            self.indices = np.arange(self.length)
            
        def _get_dataset_and_index(self, global_idx):
            dataset_idx = 0
            while dataset_idx < len(self.dataset_offsets) - 1 and global_idx >= self.dataset_offsets[dataset_idx + 1]:
                dataset_idx += 1
            
            local_idx = global_idx - self.dataset_offsets[dataset_idx]
            return self.replay_buffers[dataset_idx], local_idx
            
        def __len__(self):
            return self.length
            
        def __getitem__(self, idx):
            original_idx = self.indices[idx]
            replay_buffer, local_idx = self._get_dataset_and_index(original_idx)
            
            # Load RGB
            rgb = replay_buffer['camera0_main_rgb'][local_idx]
            rgb = torch.from_numpy(rgb).squeeze()
            if len(rgb.shape) == 4:
                rgb = rgb[0]
            elif len(rgb.shape) == 3 and rgb.shape[0] != 3:
                rgb = rgb.permute(2, 0, 1)
            elif len(rgb.shape) == 2:
                rgb = rgb.unsqueeze(0)
            
            # Load keypoint
            keypoint = replay_buffer['camera0_main_keypoint'][local_idx]
            keypoint = torch.from_numpy(keypoint).squeeze()
            if len(keypoint.shape) == 4:
                keypoint = keypoint[0]
            elif len(keypoint.shape) == 3 and keypoint.shape[0] != 1:
                keypoint = keypoint.permute(2, 0, 1)
            elif len(keypoint.shape) == 2:
                keypoint = keypoint.unsqueeze(0)
            
            # Build input based on configuration
            if self.input_type == 'rgb':
                input_tensor = rgb
            elif self.input_type == 'depth':
                depth = replay_buffer['camera0_main_depth'][local_idx]
                depth = torch.from_numpy(depth).squeeze()
                if len(depth.shape) == 4:
                    depth = depth[0]
                elif len(depth.shape) == 2:
                    depth = depth.unsqueeze(0)
                input_tensor = depth
            elif self.input_type == 'rgb_depth':
                depth = replay_buffer['camera0_main_depth'][local_idx]
                depth = torch.from_numpy(depth).squeeze()
                if len(depth.shape) == 4:
                    depth = depth[0]
                elif len(depth.shape) == 2:
                    depth = depth.unsqueeze(0)
                input_tensor = torch.cat([rgb, depth], dim=0)
            
            return input_tensor, keypoint
    
    # Create test dataset
    test_dataset = WorkspaceTestDataset(cfg, cfg.test_dataset_paths, cfg.input_type)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=True
    )
    
    # Prepare dataloader with accelerator
    test_dataloader = accelerator.prepare(test_dataloader)
    
    if accelerator.is_main_process:
        print(f"Test dataset size: {len(test_dataset)}")
        print(f"Test batches: {len(test_dataloader)}")
    
    # Check if model exists
    model_path = cfg.model_path
    print(f"Loading model from: {model_path}")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
    
    # Compute input channels based on input_type
    if cfg.input_type == 'rgb':
        in_channels = 3
    elif cfg.input_type == 'depth':
        in_channels = 1
    elif cfg.input_type == 'rgb_depth':
        in_channels = 4
    else:
        raise ValueError(f"Unknown input_type: {cfg.input_type}")
    
    # Load model
    model = SimpleUnet(
        in_channels=in_channels,
        out_channels=cfg.model.out_channels
    )
    
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # Debug: Check if model weights contain NaN
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            print(f"WARNING: NaN detected in model parameter: {name}")
        if torch.isinf(param).any():
            print(f"WARNING: Inf detected in model parameter: {name}")
    
    # Debug: Test forward pass with dummy input
    dummy_input = torch.randn(1, in_channels, 64, 64)
    with torch.no_grad():
        dummy_output = model(dummy_input)
        if torch.isnan(dummy_output).any():
            print("WARNING: NaN detected in dummy forward pass")
        else:
            print(f"Dummy forward pass successful: output shape {dummy_output.shape}, range [{dummy_output.min():.4f}, {dummy_output.max():.4f}]")
    
    # Prepare model with accelerator
    model = accelerator.prepare(model)
    
    if accelerator.is_main_process:
        print(f"Loaded model from {model_path}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Import shared metrics functionality
    from umi_day.train_network.common.affordance_losses import calculate_affordance_metrics
    
    # Prepare for evaluation
    all_predictions = []
    all_targets = []
    all_inputs = []
    all_indices = []
    
    # Evaluation loop
    total_loss = 0.0
    num_batches = 0
    
    # Import shared loss class for evaluation
    from umi_day.train_network.common.affordance_losses import WeightedBCEWithLogitsLoss
    criterion = WeightedBCEWithLogitsLoss()
    
    with torch.no_grad():
        test_pbar = tqdm(test_dataloader, desc="Testing", disable=not accelerator.is_main_process)
        for batch_idx, (inputs, targets) in enumerate(test_pbar):
            # Normalize inputs consistently with training pipeline
            inputs = _normalize_inputs(inputs, cfg.input_type)
            
            # Ensure consistent dtype with model
            model_dtype = next(model.parameters()).dtype
            inputs = inputs.to(model_dtype)
            targets = targets.to(model_dtype)
            
            # Forward pass
            outputs = model(inputs)
            
            # Debug: Check for NaN/Inf in outputs
            if torch.isnan(outputs).any():
                print(f"Warning: NaN detected in outputs at batch {batch_idx}")
            if torch.isinf(outputs).any():
                print(f"Warning: Inf detected in outputs at batch {batch_idx}")
            
            # Debug: Print output statistics
            if batch_idx == 0:
                print(f"Output shape: {outputs.shape}")
                print(f"Output min: {outputs.min().item():.4f}, max: {outputs.max().item():.4f}")
                print(f"Output mean: {outputs.mean().item():.4f}, std: {outputs.std().item():.4f}")
                print(f"Target shape: {targets.shape}")
                print(f"Target min: {targets.min().item():.4f}, max: {targets.max().item():.4f}")
                print(f"Target mean: {targets.mean().item():.4f}, std: {targets.std().item():.4f}")
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            # Gather results from all processes
            outputs_gathered = accelerator.gather(outputs)
            targets_gathered = accelerator.gather(targets)
            inputs_gathered = accelerator.gather(inputs)
            
            # Store for metrics calculation (only on main process)
            if accelerator.is_main_process:
                all_predictions.append(outputs_gathered.cpu())
                all_targets.append(targets_gathered.cpu())
                all_inputs.append(inputs_gathered.cpu())
                
                # Track sample indices for visualization
                start_idx = batch_idx * cfg.batch_size * accelerator.num_processes
                end_idx = start_idx + len(inputs_gathered)
                all_indices.extend(range(start_idx, end_idx))
                
                total_loss += loss.item() * len(inputs_gathered)  # Weight by batch size
                num_batches += 1
                
                test_pbar.set_postfix({'test_loss': loss.item()})
    
    # Only process results on main process
    if accelerator.is_main_process:
        # Concatenate all results
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_inputs = torch.cat(all_inputs, dim=0)
        
        # Calculate metrics using the shared function from affordance_losses
        print("Calculating test metrics...")
        keypoint_threshold = cfg.evaluation.get('keypoint_threshold', 0.5)
        metrics = calculate_affordance_metrics(
            all_predictions, 
            all_targets, 
            keypoint_threshold=keypoint_threshold
        )
        
        avg_test_loss = total_loss / max(len(all_targets), 1)  # Use actual number of samples
        
        # Print results
        print("=" * 80)
        print("TEST RESULTS:")
        print("=" * 80)
        print(f"Test Loss: {avg_test_loss:.6f}")
        print(f"Test MSE: {metrics['mse']:.6f}")
        print(f"Test MAE: {metrics['mae']:.6f}")
        print(f"Test Centroid Distance: {metrics['centroid_distance']:.2f} pixels")
        print(f"Test Highest Heat Distance: {metrics['highest_heat_distance']:.2f} pixels")
        print(f"Test Correlation: {metrics['correlation']:.4f}")
        
        # Save results
        output_dir = cfg.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics to file
        results_file = os.path.join(output_dir, 'test_results.txt')
        with open(results_file, 'w') as f:
            f.write("TEST RESULTS:\n")
            f.write("=" * 40 + "\n")
            f.write(f"Test Loss: {avg_test_loss:.6f}\n")
            f.write(f"Test MSE: {metrics['mse']:.6f}\n")
            f.write(f"Test MAE: {metrics['mae']:.6f}\n")
            f.write(f"Test Centroid Distance: {metrics['centroid_distance']:.2f} pixels\n")
            f.write(f"Test Highest Heat Distance: {metrics['highest_heat_distance']:.2f} pixels\n")
            f.write(f"Test Correlation: {metrics['correlation']:.4f}\n")
            f.write(f"Test Dataset Size: {len(test_dataset)}\n")
            f.write(f"Keypoint Threshold: {keypoint_threshold}\n")
        
        # Save visualizations
        if cfg.evaluation.get('save_test_visualizations', True):
            viz_dir = os.path.join(output_dir, 'visualizations')
            os.makedirs(viz_dir, exist_ok=True)
            
            # Select random samples for visualization
            num_viz = cfg.evaluation.get('num_visualization_samples', 10)
            if len(all_inputs) > num_viz:
                viz_indices = np.random.choice(len(all_inputs), num_viz, replace=False)
            else:
                viz_indices = range(len(all_inputs))
            
            viz_inputs = all_inputs[viz_indices]
            viz_targets = all_targets[viz_indices]
            viz_predictions = all_predictions[viz_indices]
            viz_sample_indices = [all_indices[i] for i in viz_indices]
            
            save_test_visualizations(
                viz_inputs, viz_targets, viz_predictions, 
                viz_dir, viz_sample_indices, cfg.input_type
            )
            print(f"Saved visualizations to {viz_dir}")
            
            # Debug: Analyze predictions for horizontal bar artifacts
            pred_np = torch.sigmoid(viz_predictions).numpy()
            horizontal_profile = pred_np.mean(axis=(0, 2, 3))  # Average across batch and width
            vertical_profile = pred_np.mean(axis=(0, 1, 3))    # Average across batch and height
            
            print("Prediction profile analysis:")
            print(f"Horizontal profile shape: {horizontal_profile.shape}")
            print(f"Vertical profile shape: {vertical_profile.shape}")
            print(f"Max horizontal value: {horizontal_profile.max():.4f}")
            print(f"Max vertical value: {vertical_profile.max():.4f}")
            
            # Check for horizontal bar pattern
            if horizontal_profile.std() < 0.1 and horizontal_profile.mean() > 0.3:
                print("WARNING: Detected potential horizontal bar artifact!")
                print("Horizontal profile is very uniform, suggesting positional bias.")
            
            # Save profile data for further analysis
            import json
            profile_data = {
                'horizontal_profile': horizontal_profile.tolist(),
                'vertical_profile': vertical_profile.tolist(),
                'mean_prediction': float(pred_np.mean()),
                'std_prediction': float(pred_np.std())
            }
            with open(os.path.join(viz_dir, 'profile_analysis.json'), 'w') as f:
                json.dump(profile_data, f, indent=2)
        
        # Save detailed results if requested
        if cfg.evaluation.get('save_detailed_results', False):
            detailed_results = {
                'metrics': metrics,
                'test_loss': avg_test_loss,
                'test_dataset_size': len(test_dataset),
                'keypoint_threshold': keypoint_threshold,
                'config': OmegaConf.to_container(cfg, resolve=True)
            }
            
            import json
            detailed_file = os.path.join(output_dir, 'detailed_results.json')
            with open(detailed_file, 'w') as f:
                json.dump(detailed_results, f, indent=2, default=str)
        
        # Close dataset
        if hasattr(test_dataset, 'close'):
            test_dataset.close()
        
        print("=" * 80)
        print(f"Test complete! Results saved to: {output_dir}")
        print("=" * 80)
    
    # Ensure all processes wait for main process to complete
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    test()
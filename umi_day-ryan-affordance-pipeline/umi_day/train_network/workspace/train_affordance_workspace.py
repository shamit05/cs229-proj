"""
Standalone affordance training workspace, completely separate from UMI policy workspace.
Provides workspace benefits (checkpointing, logging, etc.) without UMI policy dependencies.
"""

import os
import hydra
import torch
import tqdm
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import logging
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

# Import affordance-specific components
from umi_day.train_network.train_affordance import AffordanceDataset
from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation
import accelerate
from accelerate import Accelerator
from datetime import timedelta
from accelerate import InitProcessGroupKwargs
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

class StandaloneAffordanceWorkspace:
    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self.output_dir = pathlib.Path(output_dir) if output_dir else pathlib.Path.cwd()
        self.setup_logging()
        
        # Set random seeds
        seed = cfg.training.get('seed', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # Initialize components
        self.model = self.create_model(cfg)
        self.accelerator = None
        self.train_dataset = None
        self.val_dataset = None
        self.optimizer = None
        self.scheduler = None
        
    def setup_logging(self):
        """Setup logging for the workspace."""
        self.logger = logging.getLogger('affordance_workspace')
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def create_model(self, cfg):
        """Create the affordance model based on configuration."""
        model_cfg = cfg.model
        
        if model_cfg.type == "simple_unet":
            return self._create_simple_unet(model_cfg)
        elif model_cfg.type == "diffusion_unet":
            return self._create_diffusion_unet(model_cfg)
        else:
            raise ValueError(f"Unknown model type: {model_cfg.type}")
    
    def _create_simple_unet(self, model_cfg):
        """Create improved U-Net for affordance prediction with enhanced anti-bias measures."""
        class SimpleAffordanceUNet(nn.Module):
            def __init__(self, in_channels, out_channels):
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
                        # Use smaller initialization for batch norm to prevent NaN
                        nn.init.constant_(m.weight, 0.1)  # Smaller initial scale
                        nn.init.constant_(m.bias, 0)
                    elif isinstance(m, nn.ConvTranspose2d):
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                        if m.bias is not None:
                            nn.init.constant_(m.bias, 0)
            
            def forward(self, x):
                # Ensure consistent dtype for mixed precision
                x = x.to(next(self.parameters()).dtype)
                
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
        
        return SimpleAffordanceUNet(
            in_channels=model_cfg.in_channels,
            out_channels=model_cfg.out_channels
        )
    
    def _create_diffusion_unet(self, model_cfg):
        """Create diffusion-based U-Net."""
        from umi_day.train_network.model.vision.affordance_unet import AffordanceUNetPolicy
        return AffordanceUNetPolicy(model_cfg)
    
    def setup_accelerator(self):
        """Setup accelerator for distributed training."""
        timeout = InitProcessGroupKwargs(timeout=timedelta(minutes=120))
        self.accelerator = Accelerator(
            log_with='wandb',
            kwargs_handlers=[timeout],
            mixed_precision=self.cfg.training.get('mixed_precision', 'no')
        )
        
        # Initialize wandb
        if self.accelerator.is_main_process:
            wandb_config = dict(self.cfg.get('wandb', {}))
            project_name = wandb_config.pop('project', 'affordance_training')
            self.accelerator.init_trackers(
                project_name=project_name,
                config=OmegaConf.to_container(self.cfg, resolve=True),
                init_kwargs={"wandb": wandb_config}
            )
    
    def create_datasets(self):
        """Create training and validation datasets."""
        dataset_cfg = self.cfg.dataset
        
        # Create dataset configuration object
        dataset_config = OmegaConf.create({
            'dataset_path': dataset_cfg.dataset_path,
            'dataset_paths': dataset_cfg.get('dataset_paths', None),
            'input_type': dataset_cfg.input_type,
            'val_ratio': dataset_cfg.get('val_ratio', 0.05)
        })
        
        # Create datasets using the same AffordanceDataset as train_affordance.py
        self.train_dataset = AffordanceDataset(
            dataset_config,
            validation=False
        )
        
        self.val_dataset = AffordanceDataset(
            dataset_config,
            validation=True
        )
        
        self.logger.info(f"Training dataset size: {len(self.train_dataset)}")
        self.logger.info(f"Validation dataset size: {len(self.val_dataset)}")
    
    def create_dataloaders(self):
        """Create training and validation dataloaders."""
        dataloader_cfg = self.cfg.dataloader
        
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=dataloader_cfg.batch_size,
            shuffle=True,
            num_workers=dataloader_cfg.num_workers,
            pin_memory=dataloader_cfg.pin_memory,
            persistent_workers=dataloader_cfg.persistent_workers,
            drop_last=True
        )
        
        self.val_dataloader = DataLoader(
            self.val_dataset,
            batch_size=dataloader_cfg.batch_size,
            shuffle=False,
            num_workers=dataloader_cfg.num_workers,
            pin_memory=dataloader_cfg.pin_memory,
            persistent_workers=dataloader_cfg.persistent_workers,
            drop_last=True
        )
    
    def create_optimizer(self):
        """Create optimizer and scheduler."""
        optimizer_cfg = self.cfg.optimizer
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=optimizer_cfg.lr,
            betas=optimizer_cfg.betas,
            weight_decay=optimizer_cfg.weight_decay
        )
        
        # Create scheduler
        scheduler_cfg = self.cfg.get('scheduler', {})
        if scheduler_cfg.get('type') == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.cfg.training.num_epochs
            )
        elif scheduler_cfg.get('type') == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_cfg.get('step_size', 10),
                gamma=scheduler_cfg.get('gamma', 0.5)
            )
        else:
            self.scheduler = None
    
    def compute_loss(self, predictions, targets, loss_type="weighted_bce"):
        """Compute loss for affordance training using shared loss classes."""
        from umi_day.train_network.common.affordance_losses import WeightedBCEWithLogitsLoss, WeightedMSELoss
        
        # Ensure target dtype matches prediction dtype for mixed precision
        targets = targets.to(predictions.dtype)
        
        if loss_type == "weighted_bce":
            pos_weight = self.cfg.get('pos_weight', 100.0)
            loss_fn = WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
            return loss_fn(predictions, targets)
        elif loss_type == "weighted_mse":
            peak_weight = self.cfg.get('peak_weight', 10.0)
            loss_fn = WeightedMSELoss(peak_weight=peak_weight)
            return loss_fn(predictions, targets)
        elif loss_type == "mse":
            return F.mse_loss(predictions, targets)
        else:
            return F.mse_loss(predictions, targets)
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        # Setup augmentation
        augmentation = SynchronizedAugmentation(self.cfg.get('augmentation', {}))
        
        pbar = tqdm.tqdm(
            self.train_dataloader,
            desc=f'Train Epoch {epoch}',
            disable=not self.accelerator.is_main_process
        )
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            # Normalize inputs based on data type and input configuration
            inputs = self._normalize_inputs(inputs)
            
            # Validate inputs for NaN/Inf
            if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                self.logger.warning(f"Invalid inputs detected at batch {batch_idx}, skipping batch")
                continue
            
            # Validate targets for NaN/Inf
            if torch.isnan(targets).any() or torch.isinf(targets).any():
                self.logger.warning(f"Invalid targets detected at batch {batch_idx}, skipping batch")
                continue
            
            # Apply augmentation
            inputs, targets = augmentation(inputs, targets)
            
            # Forward pass
            outputs = self.model(inputs)
            
            # Check for NaN in outputs
            if torch.isnan(outputs).any():
                self.logger.warning(f"NaN detected in model outputs at batch {batch_idx}")
                # Skip this batch to prevent NaN loss
                continue
            
            loss = self.compute_loss(outputs, targets, self.cfg.get('loss_type', 'weighted_bce'))
            
            # Check for NaN in loss
            if torch.isnan(loss):
                self.logger.warning(f"NaN loss detected at batch {batch_idx}")
                continue
            
            # Backward pass with gradient clipping
            self.accelerator.backward(loss)
            
            # Clip gradients to prevent exploding gradients
            if self.cfg.training.get('gradient_clipping', 0) > 0:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.cfg.training.gradient_clipping)
            
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            total_loss += loss.item()
            num_batches += 1
            
            if self.accelerator.is_main_process:
                # Log loss values for monitoring
                pbar.set_postfix({'loss': f'{loss.item():.6f}'})
                
                # Log to wandb with more frequent updates for debugging
                if batch_idx % 5 == 0:  # More frequent logging for NaN debugging
                    self.accelerator.log({
                        'train_loss': loss.item(),
                        'epoch': epoch,
                        'batch': batch_idx,
                        'lr': self.optimizer.param_groups[0]['lr'],
                        'loss_is_finite': torch.isfinite(loss).item()
                    })
        
        return total_loss / num_batches
    
    def _normalize_inputs(self, inputs):
        """Normalize inputs based on data type and input configuration for mixed precision."""
        input_type = self.cfg.model.get('input_type', 'rgb')
        
        # Get target dtype for mixed precision
        target_dtype = next(self.model.parameters()).dtype
        
        if input_type == 'rgb':
            if inputs.dtype == torch.uint8:
                inputs = inputs.float() / 255.0
            inputs = inputs.to(target_dtype)
        elif input_type == 'depth':
            # Handle depth normalization
            inputs = inputs.float()
            inputs = torch.nan_to_num(inputs, nan=0.0, posinf=0.0, neginf=0.0)
            # Clip to reasonable depth range and normalize
            inputs = torch.clamp(inputs, 0.0, 2.0)  # Clip to 0-2 meters
            inputs = inputs / 2.0  # Normalize to [0,1]
            inputs = inputs.to(target_dtype)
        elif input_type == 'rgb_depth':
            # Handle RGB+depth normalization
            if len(inputs.shape) == 4:  # [B, C, H, W]
                # RGB channels (first 3)
                rgb_part = inputs[:, :3]
                if rgb_part.dtype == torch.uint8:
                    rgb_part = rgb_part.float() / 255.0
                rgb_part = rgb_part.to(target_dtype)
                
                # Depth channel (4th channel)
                if inputs.shape[1] >= 4:
                    depth_part = inputs[:, 3:4]
                    depth_part = torch.nan_to_num(depth_part, nan=0.0, posinf=0.0, neginf=0.0)
                    depth_part = torch.clamp(depth_part, 0.0, 2.0)
                    depth_part = depth_part / 2.0
                    depth_part = depth_part.to(target_dtype)
                    
                    inputs = torch.cat([rgb_part, depth_part], dim=1)
                else:
                    inputs = rgb_part
            else:
                # Handle single sample case
                inputs = inputs.float()
                if len(inputs) >= 4:  # RGB-D case
                    inputs[:3] = inputs[:3] / 255.0
                    inputs[3:4] = torch.clamp(inputs[3:4], 0.0, 2.0) / 2.0
                elif len(inputs) == 3:  # RGB case
                    inputs = inputs / 255.0
                else:  # Depth case
                    inputs = torch.clamp(inputs, 0.0, 2.0) / 2.0
                inputs = inputs.to(target_dtype)
        
        return inputs

    def validate_epoch(self, epoch):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm.tqdm(
                self.val_dataloader,
                desc=f'Val Epoch {epoch}',
                disable=not self.accelerator.is_main_process
            )
            
            for inputs, targets in pbar:
                # Normalize inputs consistently with training
                inputs = self._normalize_inputs(inputs)
                
                outputs = self.model(inputs)
                loss = self.compute_loss(outputs, targets, self.cfg.get('loss_type', 'weighted_bce'))
                
                total_loss += loss.item()
                num_batches += 1
                
                if self.accelerator.is_main_process:
                    pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        
        if self.accelerator.is_main_process:
            self.accelerator.log({
                'val_loss': avg_loss,
                'epoch': epoch
            })
        
        return avg_loss
    
    def save_checkpoint(self, epoch, train_loss, val_loss):
        """Save model checkpoint."""
        if not self.accelerator.is_main_process:
            return
            
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.accelerator.unwrap_model(self.model).state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': OmegaConf.to_container(self.cfg, resolve=True)
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        checkpoint_path = checkpoint_dir / f"epoch_{epoch:04d}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Also save best model
        if val_loss < getattr(self, 'best_val_loss', float('inf')):
            self.best_val_loss = val_loss
            best_path = checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
    
    def run(self):
        """Main training loop."""
        self.setup_accelerator()
        
        # Create datasets and dataloaders
        self.create_datasets()
        self.create_dataloaders()
        
        # Create optimizer and scheduler
        self.create_optimizer()
        
        # Prepare with accelerator
        self.model, self.optimizer, self.train_dataloader, self.val_dataloader = \
            self.accelerator.prepare(
                self.model, self.optimizer, self.train_dataloader, self.val_dataloader
            )
        
        # Log mixed precision status
        if self.accelerator.is_main_process:
            self.logger.info(f"Mixed precision enabled: {self.cfg.training.mixed_precision}")
            self.logger.info(f"Accelerator device: {self.accelerator.device}")
            self.logger.info(f"Accelerator distributed type: {self.accelerator.distributed_type}")
        
        # Training loop
        num_epochs = self.cfg.training.num_epochs
        self.best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate_epoch(epoch)
            
            if self.scheduler:
                self.scheduler.step()
            
            self.logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
            )
            
            # Save checkpoint
            if epoch % self.cfg.training.checkpoint_every == 0:
                self.save_checkpoint(epoch, train_loss, val_loss)
        
        # End training
        self.accelerator.end_training()
        self.logger.info("Training completed!")

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath('config')),
    config_name="train_affordance_workspace"
)
def main(cfg: OmegaConf):
    """Main entry point for standalone affordance workspace."""
    OmegaConf.resolve(cfg)
    
    workspace = StandaloneAffordanceWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
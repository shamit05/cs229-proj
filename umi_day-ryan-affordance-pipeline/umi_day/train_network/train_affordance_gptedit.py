#!/usr/bin/env python3
"""
Standalone affordance training script using accelerate with performance optimizations:
- channels_last memory format
- AMP with fp32 loss math
- TF32 + cuDNN benchmark
- torch.compile (optional)
- Efficient DataLoader (pin_memory_device='cuda', prefetch, worker_init_fn)
- Detach-to-CPU validation metrics, less frequent visualization
- Safer DDP saving via accelerator.save
"""

import os
import time
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import hydra

from accelerate import Accelerator
from accelerate.utils import set_seed

# ---- Global perf toggles ----
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")  # PyTorch 2.0+
except Exception:
    pass

# ---- Optional W&B ----
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# ---- Dataset / Codecs / Aug ----
from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
register_codecs()

from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation
from umi_day.train_network.common.affordance_losses import (
    WeightedBCEWithLogitsLoss, WeightedMSELoss, calculate_affordance_metrics
)


# -------------------- Model --------------------
class SimpleUnet(nn.Module):
    """Improved U-Net for affordance prediction with better skip connections and anti-bias measures."""

    def __init__(self, in_channels=1, out_channels=1, use_groupnorm=False):
        super().__init__()
        self.use_groupnorm = use_groupnorm

        # Encoder (downsampling)
        self.enc1 = self._conv_block(in_channels, 64)
        self.enc2 = self._conv_block(64, 128)
        self.enc3 = self._conv_block(128, 256)
        self.enc4 = self._conv_block(256, 512)

        # Bottleneck (dilated)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, dilation=1),
            self._norm(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2),
            self._norm(512),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, 512, kernel_size=3, padding=4, dilation=4),
            self._norm(512),
            nn.GELU(),
        )

        # Decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._decoder_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._decoder_block(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._decoder_block(128, 64)

        # Final head
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            self._norm(32),
            nn.GELU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            self._norm(16),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(16, out_channels, kernel_size=1)
        )

        self._initialize_weights()

    def _norm(self, ch):
        if self.use_groupnorm:
            # 32 groups or fallback to divisors
            groups = 32 if ch % 32 == 0 else 16 if ch % 16 == 0 else 8 if ch % 8 == 0 else 1
            return nn.GroupNorm(groups, ch)
        else:
            return nn.BatchNorm2d(ch)

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            self._norm(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            self._norm(out_ch),
            nn.GELU(),
            nn.MaxPool2d(2)
        )

    def _decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            self._norm(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            self._norm(out_ch),
            nn.GELU(),
        )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        e1 = self.enc1(x)   # 224 -> 112
        e2 = self.enc2(e1)  # 112 -> 56
        e3 = self.enc3(e2)  # 56 -> 28
        e4 = self.enc4(e3)  # 28 -> 14

        b = self.bottleneck(e4)

        d3 = self.up3(b)                 # 14 -> 28
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)                # 28 -> 56
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)                # 56 -> 112
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 112 -> 224
        out = self.final_conv(d1)
        return out


# -------------------- Dataset --------------------
class AffordanceDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, validation=False):
        self.cfg = cfg
        self.validation = validation

        valid_inputs = ['rgb', 'depth', 'rgb_depth']
        if cfg.input_type not in valid_inputs:
            raise ValueError(f"input_type must be one of {valid_inputs}, got {cfg.input_type}")

        if hasattr(cfg, 'dataset_paths') and cfg.dataset_paths:
            dataset_paths = cfg.dataset_paths
        elif hasattr(cfg, 'dataset_path') and cfg.dataset_path:
            dataset_paths = [cfg.dataset_path]
        else:
            raise ValueError("Either dataset_path or dataset_paths must be specified in config")

        if isinstance(dataset_paths, str):
            dataset_paths = [dataset_paths]

        print(f"Loading {len(dataset_paths)} datasets: {dataset_paths}")

        import zarr
        self.replay_buffers = []
        self.dataset_offsets = [0]
        total_length = 0

        for path in dataset_paths:
            try:
                with zarr.ZipStore(path, mode='r') as zip_store:
                    # NOTE: If IO becomes a bottleneck, consider switching to a directory store and avoid full copies.
                    replay_buffer = ReplayBuffer.copy_from_store(
                        src_store=zip_store,
                        store=zarr.MemoryStore()
                    )
                    self.replay_buffers.append(replay_buffer)
                    dataset_length = len(replay_buffer['camera0_main_rgb'])
                    total_length += dataset_length
                    self.dataset_offsets.append(total_length)
                    print(f"  - Loaded {path}: {dataset_length} samples")
            except Exception as e:
                print(f"Warning: Failed to load dataset {path}: {e}")
                continue

        if not self.replay_buffers:
            raise RuntimeError("No datasets could be loaded")

        first_buffer = self.replay_buffers[0]
        self.has_rgb = 'camera0_main_rgb' in first_buffer
        self.has_keypoint = 'camera0_main_keypoint' in first_buffer
        self.has_depth = 'camera0_main_depth' in first_buffer

        for i, buffer in enumerate(self.replay_buffers):
            if 'camera0_main_rgb' not in buffer:
                raise KeyError(f"camera0_main_rgb not found in dataset {dataset_paths[i]}")
            if 'camera0_main_keypoint' not in buffer:
                raise KeyError(f"camera0_main_keypoint not found in dataset {dataset_paths[i]}")

        if self.cfg.input_type in ['depth', 'rgb_depth']:
            for i, buffer in enumerate(self.replay_buffers):
                if 'camera0_main_depth' not in buffer:
                    raise KeyError(f"camera0_main_depth not found in dataset {dataset_paths[i]} but required for input_type='{self.cfg.input_type}'")

        self.original_length = total_length
        val_ratio = cfg.get('validation_ratio', 0.2)
        indices = np.arange(self.original_length)

        if val_ratio > 0:
            n_val = max(1, int(self.original_length * val_ratio))
            rs = np.random.RandomState(42)
            val_indices = rs.choice(indices, size=n_val, replace=False)
            train_mask = ~np.isin(indices, val_indices)
            self.indices = val_indices if validation else indices[train_mask]
        else:
            self.indices = indices

        if not validation and hasattr(cfg, 'repeat') and cfg.repeat > 1:
            self.indices = np.repeat(self.indices, cfg.repeat)

        self.length = len(self.indices)
        print(f"Total dataset size: {self.original_length}, {'Validation' if validation else 'Training'} size: {self.length}")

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

        rgb = replay_buffer['camera0_main_rgb'][local_idx]
        keypoint = replay_buffer['camera0_main_keypoint'][local_idx]

        rgb = torch.from_numpy(rgb).squeeze()
        keypoint = torch.from_numpy(keypoint).squeeze()

        if len(rgb.shape) == 4:
            rgb = rgb[0]
        elif len(rgb.shape) == 3 and rgb.shape[0] != 3:
            rgb = rgb.permute(2, 0, 1)
        elif len(rgb.shape) == 2:
            rgb = rgb.unsqueeze(0)

        if len(keypoint.shape) == 4:
            keypoint = keypoint[0]
        elif len(keypoint.shape) == 3 and keypoint.shape[0] != 1:
            keypoint = keypoint.permute(2, 0, 1)
        elif len(keypoint.shape) == 2:
            keypoint = keypoint.unsqueeze(0)

        if self.cfg.input_type == 'rgb':
            input_tensor = rgb
        elif self.cfg.input_type == 'depth':
            depth = replay_buffer['camera0_main_depth'][local_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            input_tensor = depth
        elif self.cfg.input_type == 'rgb_depth':
            depth = replay_buffer['camera0_main_depth'][local_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            input_tensor = torch.cat([rgb, depth], dim=0)

        return input_tensor, keypoint

    def close(self):
        pass


# -------------------- Helper: viz --------------------
def save_validation_visualizations(inputs, targets, predictions, epoch, save_dir, num_samples=4):
    """Non-blocking-ish viz; call infrequently."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(4, num_samples, figsize=(4*num_samples, 16))
    for i in range(min(num_samples, len(inputs))):
        img_tensor = inputs[i] if len(inputs.shape) == 4 else inputs
        img_np = img_tensor.cpu().numpy().astype(np.float32)

        if img_tensor.shape[0] == 1:
            input_img = img_np[0]
            rgb_img = None
            cmap_input = 'gray'
        elif img_tensor.shape[0] == 3:
            input_img = img_np.transpose(1, 2, 0)
            rgb_img = input_img.copy()
            if input_img.max() > 1.0:
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1).astype(np.float32)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1).astype(np.float32)
            cmap_input = None
        elif img_tensor.shape[0] == 4:
            input_img = img_np[:3].transpose(1, 2, 0)
            rgb_img = input_img.copy()
            if input_img.max() > 1.0:
                input_img = input_img / 255.0
            input_img = np.clip(input_img, 0, 1).astype(np.float32)
            rgb_img = np.clip(rgb_img / 255.0 if rgb_img.max() > 1.0 else rgb_img, 0, 1).astype(np.float32)
            cmap_input = None
        else:
            input_img = img_np[0]
            rgb_img = None
            cmap_input = 'gray'

        if len(targets.shape) == 4:
            target_img = targets[i, 0].detach().cpu().numpy().astype(np.float32)
            pred_logits = predictions[i, 0].detach().cpu().numpy()
        else:
            target_img = targets[0].detach().cpu().numpy().astype(np.float32)
            pred_logits = predictions[0].detach().cpu().numpy()

        pred_img = torch.sigmoid(torch.tensor(pred_logits)).numpy().astype(np.float32)

        target_nonzero = (target_img > 0.5).sum()
        pred_nonzero = (pred_img > 0.5).sum()
        total_pixels = target_img.size

        if cmap_input is None:
            axes[0, i].imshow(input_img)
        else:
            axes[0, i].imshow(input_img, cmap=cmap_input)
        axes[0, i].set_title(f'Input (Epoch {epoch+1})')
        axes[0, i].axis('off')

        axes[1, i].imshow(target_img, cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'Target\n{target_nonzero}/{total_pixels}')
        axes[1, i].axis('off')

        axes[2, i].imshow(pred_img, cmap='jet', vmin=0, vmax=1)
        axes[2, i].set_title(f'Pred\n{pred_nonzero}/{total_pixels}')
        axes[2, i].axis('off')

        heatmap_colored = plt.cm.jet(pred_img)[:, :, :3].astype(np.float32)
        if rgb_img is not None:
            base_img = rgb_img if rgb_img.max() <= 1.0 else rgb_img / 255.0
        else:
            dn = (input_img - input_img.min()) / (input_img.max() - input_img.min() + 1e-8)
            base_img = np.stack([dn]*3, axis=-1).astype(np.float32)

        base_img = np.clip(base_img, 0, 1).astype(np.float32)
        overlay = base_img * 0.65 + heatmap_colored * 0.35
        axes[3, i].imshow(overlay)
        axes[3, i].set_title('Overlay')
        axes[3, i].axis('off')

    plt.tight_layout()
    out_dir = Path(save_dir) / "validation_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_dir / f"epoch_{epoch+1:03d}.png"), dpi=150, bbox_inches='tight')
    plt.close()


# -------------------- Train --------------------
@hydra.main(version_base=None, config_path="config", config_name="train_affordance")
def train(cfg: DictConfig):
    # Accelerator: keep batches on CPU until we move them ourselves
    accelerator = Accelerator(
        mixed_precision=cfg.get('mixed_precision', 'no'),
        gradient_accumulation_steps=cfg.get('gradient_accumulation_steps', 1),
        log_with="wandb" if WANDB_AVAILABLE and hasattr(cfg, 'logging') else None,
        device_placement=False,
    )

    set_seed(cfg.get('seed', 42))

    if accelerator.is_main_process:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)
        logger.info("Starting standalone affordance training")

    device = accelerator.device
    if accelerator.is_main_process:
        print(f"Using device: {device} (accelerator)")
        print(f"Accelerator process index: {accelerator.process_index}, total processes: {accelerator.num_processes}")
        print(f"Input type: {cfg.input_type}")
        if hasattr(cfg, 'dataset_paths') and cfg.dataset_paths:
            print(f"Dataset paths: {cfg.dataset_paths}")
        elif hasattr(cfg, 'dataset_path') and cfg.dataset_path:
            print(f"Dataset path: {cfg.dataset_path}")

    # Datasets
    train_dataset = AffordanceDataset(cfg, validation=False)
    val_dataset = AffordanceDataset(cfg, validation=True)

    effective_batch_size = cfg.batch_size

    cpu_count = os.cpu_count() or 1
    gpu_count = accelerator.num_processes
    optimal_workers = min(max(2, cpu_count // max(gpu_count, 1)), 8, cfg.get('num_workers', 8))

    if accelerator.is_main_process:
        print(f"Effective batch size per GPU: {effective_batch_size}")
        print(f"Optimal workers: {optimal_workers}")

    def _worker_init(_):
        torch.set_num_threads(1)
        np.random.seed()

    # DataLoaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=optimal_workers,
        pin_memory=True,
        pin_memory_device="cuda",
        persistent_workers=True,
        prefetch_factor=cfg.get('prefetch_factor', 6),
        drop_last=True,
        worker_init_fn=_worker_init,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=optimal_workers,
        pin_memory=True,
        pin_memory_device="cuda",
        persistent_workers=True,
        prefetch_factor=cfg.get('prefetch_factor', 6),
        worker_init_fn=_worker_init,
    )

    if accelerator.is_main_process:
        print(f"Training dataset size: {len(train_dataset)}")
        print(f"Training dataset repeat factor: {cfg.get('repeat', 1)}")
        print(f"Validation dataset size: {len(val_dataset)}")
        print(f"Training batches: {len(train_dataloader)}")
        print(f"Validation batches: {len(val_dataloader)}")

    # Channels / model
    in_channels = 3 if cfg.input_type == 'rgb' else 1 if cfg.input_type == 'depth' else 4
    use_groupnorm = cfg.get("use_groupnorm", False)
    model = SimpleUnet(in_channels=in_channels, out_channels=cfg.model.out_channels, use_groupnorm=use_groupnorm)
    model = model.to(memory_format=torch.channels_last)

    # If DDP + BatchNorm, switch to SyncBN (skip if using GroupNorm)
    if accelerator.num_processes > 1 and not use_groupnorm:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    # Optional compile (PyTorch 2+)
    if cfg.get("compile", True):
        compile_mode = cfg.get("compile_mode", "max-autotune")
        try:
            model = torch.compile(model, mode=compile_mode, fullgraph=False)
            if accelerator.is_main_process:
                print(f"Model compiled with mode={compile_mode}")
        except Exception as e:
            if accelerator.is_main_process:
                print(f"torch.compile unavailable or failed: {e}")

    # Augment
    augmentation = SynchronizedAugmentation(cfg)

    # Loss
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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=accelerator.is_main_process
    )

    # W&B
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

    # Prepare (DDP wrap etc.)
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )

    # Dirs
    checkpoint_base_dir = Path(cfg.save_dir) / "checkpoints" / "affordance" / cfg.input_type
    checkpoint_base_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        print(f"Checkpoint directory: {checkpoint_base_dir}")

    # Utils
    max_grad_norm = cfg.get('max_grad_norm', 1.0)
    viz_every = cfg.get("viz_every", 5)

    def _normalize_depth(depth_tensor):
        depth = depth_tensor.float()
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return depth / 0.75

    best_val_loss = float('inf')

    # ---- Training loop ----
    for epoch in range(cfg.epochs):
        epoch_start_time = time.time()

        # TRAIN
        model.train()
        train_loss = 0.0
        n_train = 0
        train_pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs} - Training", disable=not accelerator.is_main_process)

        for batch_idx, (inputs, keypoint) in enumerate(train_pbar):
            augmentation.train()
            # ---- Aug + normalization on CPU ----
            inputs, keypoint = augmentation(inputs, keypoint)

            if cfg.input_type == 'rgb':
                inputs = inputs / 255.0
            elif cfg.input_type == 'depth':
                inputs = _normalize_depth(inputs)
            elif cfg.input_type == 'rgb_depth':
                rgb_channels = inputs[:, :3] / 255.0
                depth_channel = _normalize_depth(inputs[:, 3:4])
                inputs = torch.cat([rgb_channels, depth_channel], dim=1)

            # ---- Layout + move once ----
            inputs = inputs.contiguous(memory_format=torch.channels_last).to(accelerator.device, non_blocking=True)
            keypoint = keypoint.contiguous(memory_format=torch.channels_last).to(accelerator.device, non_blocking=True)

            # ---- Forward (AMP) ----
            with accelerator.autocast():
                output = model(inputs)
                # Loss in fp32 for stability
                loss = criterion(output.float(), keypoint.float())

            accelerator.backward(loss)

            if max_grad_norm is not None and max_grad_norm > 0:
                accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item()
            n_train += 1

            if accelerator.is_main_process:
                train_pbar.set_postfix({'train_loss': loss.item()})

            if WANDB_AVAILABLE and hasattr(cfg, 'logging') and batch_idx % 64 == 0:
                accelerator.log({
                    'train_loss': loss.item(),
                    'epoch': epoch,
                    'batch': batch_idx,
                    'learning_rate': optimizer.param_groups[0]['lr']
                })

        # VAL
        model.eval()
        val_loss = 0.0
        n_val = 0

        # streaming metrics (lightweight) – keep fancy ones but on CPU/batchwise
        running = {'mse': 0.0, 'mae': 0.0, 'n': 0}

        val_pbar = tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs} - Validation", disable=not accelerator.is_main_process)

        with torch.no_grad():
            for batch_idx, (inputs, keypoint) in enumerate(val_pbar):
                # normalize on CPU
                if cfg.input_type == 'rgb':
                    inputs = inputs / 255.0
                elif cfg.input_type == 'depth':
                    inputs = _normalize_depth(inputs)
                elif cfg.input_type == 'rgb_depth':
                    rgb_channels = inputs[:, :3] / 255.0
                    depth_channel = _normalize_depth(inputs[:, 3:4])
                    inputs = torch.cat([rgb_channels, depth_channel], dim=1)

                # move once
                inputs = inputs.contiguous(memory_format=torch.channels_last).to(accelerator.device, non_blocking=True)
                keypoint = keypoint.contiguous(memory_format=torch.channels_last).to(accelerator.device, non_blocking=True)

                augmentation.eval()

                with accelerator.autocast():
                    output = model(inputs)
                    loss = criterion(output.float(), keypoint.float())

                val_loss += loss.item()
                n_val += 1

                # lightweight metrics on CPU
                preds = torch.sigmoid(output.detach().float()).cpu()
                targs = keypoint.detach().float().cpu()
                running['mse'] += F.mse_loss(preds, targs, reduction='sum').item()
                running['mae'] += F.l1_loss(preds, targs, reduction='sum').item()
                running['n'] += preds.numel()

                if accelerator.is_main_process:
                    val_pbar.set_postfix({'val_loss': loss.item()})

                # viz first batch only every viz_every epochs
                if accelerator.is_main_process and batch_idx == 0 and ((epoch + 1) % viz_every == 0):
                    save_validation_visualizations(
                        preds[:4].cpu(), targs[:4].cpu(), preds[:4].cpu(), epoch, str(checkpoint_base_dir)
                    )
                    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                        try:
                            viz_path = Path(checkpoint_base_dir) / "validation_outputs" / f"epoch_{epoch+1:03d}.png"
                            if viz_path.exists():
                                wandb.log({'validation_visualizations': wandb.Image(str(viz_path))})
                        except Exception as e:
                            print(f"Warning: Failed to log visualization to wandb: {e}")

        avg_train_loss = train_loss / max(n_train, 1)
        avg_val_loss = val_loss / max(n_val, 1)
        val_mse = running['mse'] / max(running['n'], 1)
        val_mae = running['mae'] / max(running['n'], 1)

        # Optional detailed affordance metrics (keep CPU tensors light!)
        affordance_metrics = {
            'mse': val_mse,
            'mae': val_mae,
            'centroid_distance': 0.0,
            'highest_heat_distance': 0.0,
            'correlation': 0.0
        }
        # If you want the full metrics, consider computing on a subset or downsampled maps.

        epoch_duration = time.time() - epoch_start_time

        # GPU mem snapshot (main process)
        gpu_memory = {}
        if torch.cuda.is_available() and accelerator.is_main_process:
            try:
                gpu_memory = {
                    'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,
                    'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,
                }
            except Exception:
                pass

        scheduler.step(avg_val_loss)

        # Log
        if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
            log_data = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_mse': val_mse,
                'val_mae': val_mae,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'epoch_duration': epoch_duration,
                **gpu_memory
            }
            accelerator.log(log_data)

        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

            # Best checkpoint (DDP-safe)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                state_dict = accelerator.get_state_dict(model)
                accelerator.save(state_dict, checkpoint_base_dir / "model_best.pth")
                print(f"New best validation model saved: {checkpoint_base_dir}/model_best.pth")

                if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                    try:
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

            # Periodic checkpoints
            if (epoch + 1) % cfg.get('save_every_epochs', 10) == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': accelerator.get_state_dict(model),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'val_mse': val_mse,
                    'val_mae': val_mae,
                }
                checkpoint_path = checkpoint_base_dir / f"checkpoint_epoch_{epoch+1}.pth"
                torch.save(checkpoint, checkpoint_path)
                print(f"📁 Epoch {epoch+1} checkpoint saved: {checkpoint_path}")

                if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                    try:
                        artifact = wandb.Artifact(
                            name=f"affordance-checkpoint-epoch-{epoch+1}",
                            type="model",
                            description=f"Affordance model checkpoint at epoch {epoch+1}"
                        )
                        artifact.add_file(str(checkpoint_path))
                        wandb.log_artifact(artifact)
                        print(f"📊 Checkpoint logged to wandb: affordance-checkpoint-epoch-{epoch+1}")
                    except Exception as e:
                        print(f"Warning: Failed to log checkpoint to wandb: {e}")

            # Latest checkpoint for resume
            latest_checkpoint = {
                'epoch': epoch,
                'model_state_dict': accelerator.get_state_dict(model),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_mse': val_mse,
                'val_mae': val_mae,
            }
            latest_checkpoint_path = checkpoint_base_dir / "checkpoint_latest.pth"
            torch.save(latest_checkpoint, latest_checkpoint_path)

            if WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
                try:
                    latest_artifact = wandb.Artifact(
                        name="affordance-checkpoint-latest",
                        type="model",
                        description="Latest affordance model checkpoint for resuming training"
                    )
                    latest_artifact.add_file(str(latest_checkpoint_path))
                    wandb.log_artifact(latest_artifact)
                    print(f"📊 Latest checkpoint logged to wandb: affordance-checkpoint-latest")
                except Exception as e:
                    print(f"Warning: Failed to log latest checkpoint to wandb: {e}")

    # Close ds
    train_dataset.close()
    val_dataset.close()

    # Final artifact
    if accelerator.is_main_process and WANDB_AVAILABLE and hasattr(cfg, 'logging') and cfg.logging.get('save_checkpoints_to_wandb', True):
        try:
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

    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
        accelerator.end_training()

    if accelerator.is_main_process:
        print("Training completed!")


if __name__ == "__main__":
    train()

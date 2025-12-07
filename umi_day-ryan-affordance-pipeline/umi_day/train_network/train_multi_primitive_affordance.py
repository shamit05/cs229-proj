#!/usr/bin/env python3
"""
Multi-primitive affordance training script using accelerator.
Standalone training for multiple primitives with goal-conditioned inputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import logging
import time
from io import BytesIO
from accelerate import Accelerator
from accelerate.utils import set_seed
import numpy as np
import matplotlib.pyplot as plt
import os
import pathlib

from umi_day.common import import_umi_source
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from umi_day.train_network.dataset.multi_primitive_train_dataset import MultiPrimitiveTrainDataset
from umi_day.train_network.model.vision.multi_primitive_unet import MultiPrimitiveUnet, MultiPrimitiveUnetLight
from umi_day.train_network.model.vision.simple_multi_primitive_unet import SimpleMultiPrimitiveUnet, SimpleMultiPrimitiveUnetLight
from umi_day.train_network.model.vision.improved_multi_primitive_unet import ImprovedMultiPrimitiveUnet, ImprovedMultiPrimitiveUnetLight
from umi_day.train_network.model.vision.dinov3_dense_predictor_transformer import DinoV3DensePredictorTransformer
from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation
from umi_day.train_network.common.affordance_utils import (
    get_input_channels, normalize_inputs, create_model_checkpoint
)
from umi_day.train_network.common.affordance_visualization import (
    save_validation_visualizations_extended, create_validation_visualization_grid
)


def save_validation_visualizations(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    epoch: int,
    save_dir: str,
    num_primitives: int,
    num_samples: int = 4
):
    """Save visualization of multi-primitive affordance maps with RGB overlay using shared module."""
    save_validation_visualizations_extended(
        inputs=inputs,
        targets=targets,
        predictions=predictions,
        epoch=epoch,
        save_dir=save_dir,
        num_primitives=num_primitives,
        num_samples=num_samples,
        include_overlays=True,
        overlay_alpha=0.7
    )


@hydra.main(version_base=None, config_path="config", config_name="train_multi_primitive_affordance")
def train(cfg: DictConfig):
    """Main training loop for multi-primitive affordance models."""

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
        logger.info("Starting multi-primitive affordance training")

    device = accelerator.device
    if accelerator.is_main_process:
        print(f"Using device: {device} (accelerator)")
        print(f"Accelerator process index: {accelerator.process_index}, total processes: {accelerator.num_processes}")

    # Get configuration
    dataset_path = cfg.dataset_path
    input_type = cfg.get('input_type', 'rgb')
    num_primitives = cfg.get('num_primitives', 3)  # Use config-specified number

    print(f"Dataset: {dataset_path}")
    print(f"Input type: {input_type}")
    print(f"Number of primitives (from config): {num_primitives}")

    # Create training and validation datasets
    # Use config-specified number of primitives - dataset will validate this matches data
    train_dataset = MultiPrimitiveTrainDataset(
        dataset_path=dataset_path,
        input_type=input_type,
        validation=False,
        validation_ratio=cfg.get('validation_ratio', 0.2),
        repeat=cfg.get('repeat', 1),
        seed=cfg.get('seed', 42),
        goal_sampling_strategy=cfg.get('goal_sampling_strategy', 'episode_random'),
        num_primitives=num_primitives,  # Pass expected number of primitives
        cfg=cfg  # Pass full config for augmentation (like train_affordance.py)
    )

    # Validate that dataset matches expected number of primitives
    detected_primitives = train_dataset.get_num_primitives()
    if detected_primitives != num_primitives:
        raise ValueError(f"Config specifies {num_primitives} primitives but dataset has {detected_primitives} primitive channels. "
                        f"Please update config num_primitives to {detected_primitives} to match your data.")

    val_dataset = MultiPrimitiveTrainDataset(
        dataset_path=dataset_path,
        input_type=input_type,
        validation=True,
        validation_ratio=cfg.get('validation_ratio', 0.2),
        repeat=1,
        seed=cfg.get('seed', 42),
        goal_sampling_strategy=cfg.get('goal_sampling_strategy', 'episode_random'),
        num_primitives=num_primitives,  # Pass expected number of primitives
        cfg=cfg  # Pass full config for augmentation (like train_affordance.py)
    )

    # Use accelerator's batch size (accelerator handles multi-GPU automatically)
    effective_batch_size = cfg.batch_size

    # Auto-optimize num_workers based on CPU cores and GPU count
    import os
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
        print(f"Gradient accumulation steps: {cfg.get('gradient_accumulation_steps', 1)}")
        print(f"Effective batch size (with accumulation): {effective_batch_size * cfg.get('gradient_accumulation_steps', 1)}")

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

    # Determine input channels based on input type (goal-conditioned doubles the channels)
    in_channels = get_input_channels(input_type)

    # Create multi-primitive UNet model
    model_type = cfg.get('model_type', 'simple')  # 'simple', 'original', 'improved', 'dinov3_dpt'

    if model_type == 'dinov3_dpt':
        # Use DINOv3 Dense Predictor Transformer architecture
        model = DinoV3DensePredictorTransformer(
            in_channels=in_channels,
            out_channels=num_primitives,
            dinov3_model=cfg.get('dinov3_model', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
            d_model=cfg.get('d_model', 768),
            num_heads=cfg.get('num_heads', 12),
            num_decoder_layers=cfg.get('num_decoder_layers', 6),
            dim_feedforward=cfg.get('dim_feedforward', 3072),
            dropout=cfg.get('dropout_rate', 0.1),
            input_size=cfg.get('input_size', (224, 224)),
            freeze_dinov3=cfg.get('freeze_dinov3', True),
            use_positional_encoding=cfg.get('use_positional_encoding', True),
            use_cross_attention=cfg.get('use_cross_attention', True),
            multi_scale_output=cfg.get('multi_scale_output', False),
            feature_fusion_strategy=cfg.get('feature_fusion_strategy', 'concat')
        )
    elif model_type == 'simple':
        # Use our new simple architecture
        if cfg.get('use_lightweight_model', False):
            model = SimpleMultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3)
            )
        else:
            model = SimpleMultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives
            )
    elif model_type == 'improved':
        # Use improved architecture with advanced features
        if cfg.get('use_lightweight_model', False):
            model = ImprovedMultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3),
                dropout_rate=cfg.get('dropout_rate', 0.1)
            )
        else:
            model = ImprovedMultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 64),
                depth=cfg.get('depth', 4),
                dropout_rate=cfg.get('dropout_rate', 0.1),
                use_attention=cfg.get('use_attention', True),
                use_multi_scale=cfg.get('use_multi_scale', True),
                use_dense_connections=cfg.get('use_dense_connections', True)
            )
    else:
        # Use original architecture
        if cfg.get('use_lightweight_model', False):
            model = MultiPrimitiveUnetLight(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 32),
                depth=cfg.get('depth', 3)
            )
        else:
            model = MultiPrimitiveUnet(
                in_channels=in_channels,
                out_channels=num_primitives,
                base_channels=cfg.get('base_channels', 64),
                depth=cfg.get('depth', 4),
                dropout_rate=cfg.get('dropout_rate', 0.1),
                use_attention=cfg.get('use_attention', True)
            )

    if accelerator.is_main_process:
        print(f"Using {model_type} model architecture ({'lightweight' if cfg.get('use_lightweight_model', False) else 'full'})")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Initialize augmentation module
    augmentation = SynchronizedAugmentation(cfg)

    # Validation outputs will be handled in-memory for wandb logging

    # Balanced BCE loss for lit/unlit pixels
    class BalancedBCELoss(nn.Module):
        """Balanced BCE loss that evenly weights lit and unlit pixels across all primitives."""

        def __init__(self, lit_weight=0.5, unlit_weight=0.5):
            super().__init__()
            self.lit_weight = lit_weight
            self.unlit_weight = unlit_weight

        def forward(self, predictions, targets):
            """
            Compute balanced BCE loss across all primitive channels.

            Args:
                predictions: [B, num_primitives, H, W] predicted affordance logits
                targets: [B, num_primitives, H, W] ground truth affordance maps (0-1)

            Returns:
                Balanced loss value
            """
            # Validate inputs
            if torch.isnan(predictions).any() or torch.isinf(predictions).any():
                print("⚠️ Warning: Predictions contain NaN or Inf values")
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)

            if torch.isnan(targets).any() or torch.isinf(targets).any():
                print("⚠️ Warning: Targets contain NaN or Inf values")
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)

            # Create masks for lit (1) and unlit (0) pixels
            lit_mask = (targets == 1.0).float()
            unlit_mask = (targets == 0.0).float()

            # Compute BCE loss for lit pixels
            lit_bce = F.binary_cross_entropy_with_logits(
                predictions, targets, reduction='none'
            ) * lit_mask

            # Compute BCE loss for unlit pixels
            unlit_bce = F.binary_cross_entropy_with_logits(
                predictions, targets, reduction='none'
            ) * unlit_mask

            # Sum losses for each category
            lit_loss = lit_bce.sum()
            unlit_loss = unlit_bce.sum()

            # Count pixels in each category
            lit_count = lit_mask.sum()
            unlit_count = unlit_mask.sum()

            # Handle edge cases where there are no pixels in a category
            if lit_count == 0 and unlit_count == 0:
                # No valid pixels at all - return zero loss with gradient
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)
            elif lit_count == 0:
                # Only unlit pixels - use unlit loss only
                return unlit_loss / (unlit_count + 1e-8)
            elif unlit_count == 0:
                # Only lit pixels - use lit loss only
                return lit_loss / (lit_count + 1e-8)
            else:
                # Both categories have pixels - compute balanced loss
                avg_lit_loss = lit_loss / (lit_count + 1e-8)
                avg_unlit_loss = unlit_loss / (unlit_count + 1e-8)

                # Weighted combination
                total_loss = self.lit_weight * avg_lit_loss + self.unlit_weight * avg_unlit_loss
                return total_loss

    # Initialize balanced loss with config parameters
    criterion = BalancedBCELoss(
        lit_weight=cfg.loss.get('lit_weight', 0.5),
        unlit_weight=cfg.loss.get('unlit_weight', 0.5)
    )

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
                    "tags": cfg.logging.tags + [f"primitives_{num_primitives}", f"input_{input_type}"],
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

        for batch_idx, (inputs, targets) in enumerate(train_pbar):
            # Apply augmentation
            augmentation.train()
            inputs, targets = augmentation(inputs, targets)

            # Validate tensor shapes
            if inputs.dim() != 4:
                print(f"⚠️ Warning: Unexpected input dimensions {inputs.dim()}, expected 4")
                continue
            if targets.dim() != 4:
                print(f"⚠️ Warning: Unexpected target dimensions {targets.dim()}, expected 4")
                continue

            # Validate input ranges
            if input_type == 'rgb' and inputs.max() > 300:
                print(f"⚠️ Warning: RGB input values seem unnormalized (max: {inputs.max()})")
            elif input_type == 'depth' and inputs.max() > 10:
                print(f"⚠️ Warning: Depth input values seem unnormalized (max: {inputs.max()})")

            # Normalize inputs based on input type
            inputs = normalize_inputs(inputs, input_type)

            # Ensure consistent dtype with model
            model_dtype = next(model.parameters()).dtype
            inputs = inputs.to(model_dtype)
            targets = targets.to(model_dtype)

            # Forward pass - model outputs [B, num_primitives, H, W]
            output = model(inputs)

            # Compute balanced loss directly on multi-dimensional output
            # The BalancedBCELoss handles the multi-primitive structure
            loss = criterion(output, targets)

            # Check for invalid loss values
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ Warning: Invalid loss detected (NaN/Inf) at batch {batch_idx}, epoch {epoch+1}")
                print(f"   Loss value: {loss}")
                print(f"   Output stats - min: {output.min().item():.4f}, max: {output.max().item():.4f}")
                print(f"   Target stats - min: {targets.min().item():.4f}, max: {targets.max().item():.4f}")

                # Skip this batch by using zero loss
                loss = torch.tensor(0.0, device=output.device, requires_grad=True)

            # Use gradient accumulation context manager
            with accelerator.accumulate(model):
                # Backward pass
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            # Debug: Log gradient accumulation status
            if accelerator.is_main_process and batch_idx % 64 == 0:
                is_accumulating = not accelerator.sync_gradients
                if not is_accumulating:
                    print(f"📊 Optimizer step at batch {batch_idx} (gradients synced)")
                else:
                    print(f"🔄 Gradient accumulation at batch {batch_idx} (gradients accumulating)")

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

        val_pbar = tqdm(
            val_dataloader,
            desc=f"Epoch {epoch+1}/{cfg.epochs} - Validation",
            disable=not accelerator.is_main_process
        )

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(val_pbar):
                # Validate tensor shapes
                if inputs.dim() != 4:
                    print(f"⚠️ Warning: Unexpected validation input dimensions {inputs.dim()}, expected 4")
                    loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                    val_loss += loss.item()
                    num_val_batches += 1
                    continue
                if targets.dim() != 4:
                    print(f"⚠️ Warning: Unexpected validation target dimensions {targets.dim()}, expected 4")
                    loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                    val_loss += loss.item()
                    num_val_batches += 1
                    continue

                # Normalize inputs based on input type
                inputs = normalize_inputs(inputs, input_type)

                # Ensure consistent dtype with model
                model_dtype = next(model.parameters()).dtype
                inputs = inputs.to(model_dtype)
                targets = targets.to(model_dtype)

                # No augmentation during validation
                augmentation.eval()

                # Forward pass
                output = model(inputs)

                # Compute balanced loss directly on multi-dimensional output
                loss = criterion(output, targets)

                # Check for invalid loss values
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"⚠️ Warning: Invalid validation loss detected (NaN/Inf) at batch {batch_idx}, epoch {epoch+1}")
                    print(f"   Loss value: {loss}")
                    loss = torch.tensor(0.0, device=output.device, requires_grad=True)

                val_loss += loss.item()
                num_val_batches += 1

                if accelerator.is_main_process:
                    val_pbar.set_postfix({'val_loss': loss.item()})

                # Save visualization every validation pass (first batch only)
                if accelerator.is_main_process and batch_idx == 0:
                    # Use frames from the current validation batch for visualization
                    # This ensures we don't have index out of bounds issues
                    try:
                        # Sample frames evenly distributed across the current batch
                        batch_size = len(inputs)
                        num_samples = min(4, batch_size)  # Don't try to sample more than available

                        if batch_size >= 4:
                            # Sample at 20%, 40%, 60%, 80% positions in the current batch
                            step = batch_size // (num_samples + 1)
                            viz_indices = [step * (i + 1) for i in range(num_samples)]
                        else:
                            # If batch is smaller than 4, just use available samples
                            viz_indices = list(range(batch_size))

                        # Select frames from current batch
                        sample_inputs = inputs[viz_indices]
                        sample_targets = targets[viz_indices]
                        sample_predictions = output[viz_indices]
                        print(f"📊 Validation visualization: Using {len(viz_indices)} frames from validation batch at indices {viz_indices}")

                    except Exception as e:
                        print(f"⚠️  Failed to sample frames from validation batch: {e}")
                        # Fallback to first few frames
                        num_samples = min(4, len(inputs))
                        sample_inputs = inputs[:num_samples]
                        sample_targets = targets[:num_samples]
                        sample_predictions = output[:num_samples]

                    # Create validation visualizations in-memory and log to wandb
                    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                        try:
                            # Create comprehensive visualization using shared module
                            fig = create_validation_visualization_grid(
                                inputs=sample_inputs,
                                targets=sample_targets,
                                predictions=sample_predictions,
                                epoch=epoch,
                                num_primitives=num_primitives,
                                num_samples=min(4, len(sample_inputs)),
                                include_overlays=True,
                                overlay_alpha=0.7
                            )

                            # Save to memory buffer
                            img_buffer = BytesIO()
                            fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
                            img_buffer.seek(0)

                            # Log to wandb - convert BytesIO to PIL Image
                            try:
                                from PIL import Image
                                pil_img = Image.open(img_buffer)
                                wandb.log({'validation_visualizations': wandb.Image(pil_img)})
                            except Exception as e:
                                # Fallback: save to temporary file
                                import tempfile
                                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                                    tmp_path = tmp.name
                                    fig.savefig(tmp_path, dpi=150, bbox_inches='tight')
                                wandb.log({'validation_visualizations': wandb.Image(tmp_path)})
                                os.unlink(tmp_path)  # Clean up temp file

                            plt.close(fig)

                            # Print keypoint counts to console (useful for monitoring)
                            print(f"📊 Epoch {epoch+1} validation keypoint counts:")
                            for primitive_idx in range(num_primitives):
                                target_counts = []
                                pred_counts = []
                                for i in range(min(4, len(sample_inputs))):
                                    target_count = np.count_nonzero(sample_targets[i, primitive_idx].cpu().numpy() > 0.5)
                                    pred_logits = sample_predictions[i, primitive_idx].cpu().numpy()
                                    pred_prob = torch.sigmoid(torch.tensor(pred_logits)).numpy()
                                    pred_count = np.count_nonzero(pred_prob > 0.5)
                                    target_counts.append(target_count)
                                    pred_counts.append(pred_count)
                                print(f"  Primitive {primitive_idx}: Target={target_counts}, Predicted={pred_counts}")

                        except Exception as e:
                            print(f"Warning: Failed to create validation visualization: {e}")

        # Calculate average losses
        avg_train_loss = train_loss / max(num_train_batches, 1)
        avg_val_loss = val_loss / max(num_val_batches, 1)

        epoch_duration = time.time() - epoch_start_time

        # Get GPU memory usage
        gpu_memory = {}
        if torch.cuda.is_available() and accelerator.is_main_process:
            try:
                gpu_memory = {
                    'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
                    'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,   # GB
                    'gpu_memory_cached': torch.cuda.memory_reserved() / 1024**3,     # GB
                    'gpu_memory_peak': torch.cuda.max_memory_allocated() / 1024**3,  # GB
                }

                # Reset peak memory stats for next epoch
                torch.cuda.reset_peak_memory_stats()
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
                'epoch_duration': epoch_duration,
                **gpu_memory
            }
            accelerator.log(log_data)

        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

            # Save best model to wandb only (no local saving)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                print(f"New best validation loss: {best_val_loss:.6f}")

                # Save best model locally
                if accelerator.is_main_process:
                    try:
                        unwrapped_model = accelerator.unwrap_model(model)
                        checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)

                        best_checkpoint_path = checkpoint_dir / "best_model.pt"

                        # Create comprehensive checkpoint with metadata
                        best_checkpoint = create_model_checkpoint(
                            model=unwrapped_model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            epoch=epoch,
                            train_loss=avg_train_loss,
                            val_loss=avg_val_loss,
                            num_primitives=num_primitives,
                            input_type=input_type,
                            cfg=OmegaConf.to_container(cfg, resolve=True),
                            best_val_loss=best_val_loss
                        )

                        # Save checkpoint locally
                        torch.save(best_checkpoint, best_checkpoint_path)
                        print(f"💾 Best model saved locally: {best_checkpoint_path}")

                    except Exception as e:
                        print(f"Warning: Failed to save best model locally: {e}")

        # Save checkpoint locally every N epochs
        if accelerator.is_main_process and (epoch + 1) % cfg.get('save_every_epochs', 10) == 0:
            try:
                checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"

                # Create comprehensive checkpoint with metadata
                checkpoint = create_model_checkpoint(
                    model=accelerator.unwrap_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    train_loss=avg_train_loss,
                    val_loss=avg_val_loss,
                    num_primitives=num_primitives,
                    input_type=input_type,
                    cfg=OmegaConf.to_container(cfg, resolve=True)
                )

                # Save checkpoint locally
                torch.save(checkpoint, checkpoint_path)
                print(f"💾 Checkpoint saved locally: {checkpoint_path}")

            except Exception as e:
                print(f"Warning: Failed to save checkpoint locally: {e}")

        # Save latest checkpoint locally
        if accelerator.is_main_process:
            try:
                checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                latest_checkpoint_path = checkpoint_dir / "latest_checkpoint.pt"

                # Create comprehensive latest checkpoint with metadata
                latest_checkpoint = create_model_checkpoint(
                    model=accelerator.unwrap_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    train_loss=avg_train_loss,
                    val_loss=avg_val_loss,
                    num_primitives=num_primitives,
                    input_type=input_type,
                    cfg=OmegaConf.to_container(cfg, resolve=True)
                )

                # Save latest checkpoint locally
                torch.save(latest_checkpoint, latest_checkpoint_path)
                print(f"💾 Latest checkpoint saved locally: {latest_checkpoint_path}")

            except Exception as e:
                print(f"Warning: Failed to save latest checkpoint locally: {e}")

    # Save final model locally
    if accelerator.is_main_process:
        try:
            unwrapped_model = accelerator.unwrap_model(model)
            checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            final_checkpoint_path = checkpoint_dir / "final_model.pt"

            # Create comprehensive final checkpoint with metadata
            final_checkpoint = create_model_checkpoint(
                model=unwrapped_model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_loss=avg_train_loss,
                val_loss=avg_val_loss,
                num_primitives=num_primitives,
                input_type=input_type,
                cfg=OmegaConf.to_container(cfg, resolve=True),
                best_val_loss=best_val_loss,
                is_final=True
            )

            # Save final checkpoint locally
            torch.save(final_checkpoint, final_checkpoint_path)
            print(f"💾 Final model saved locally: {final_checkpoint_path}")
        except Exception as e:
            print(f"Warning: Failed to save final model locally: {e}")

    # End wandb tracking
    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
        accelerator.end_training()

    if accelerator.is_main_process:
        print("Training completed!")


if __name__ == "__main__":
    train()
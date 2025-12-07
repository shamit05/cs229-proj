#!/usr/bin/env python3
"""
Shared visualization utilities for affordance maps.

This module provides common functions for creating visualizations of
multi-primitive affordance maps, including overlays on RGB frames and
grid layouts for multiple primitives.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import List, Tuple, Optional, Union
from pathlib import Path
from tqdm import tqdm
import torch
import wandb


def normalize_rgb_for_display(rgb_array: np.ndarray) -> np.ndarray:
    """
    Normalize RGB array for proper display in matplotlib.

    Handles various input ranges:
    - [0, 255] (typical image data) -> [0, 1]
    - [0, 1] (already normalized) -> [0, 1]
    - [-1, 1] (normalized tensor data) -> [0, 1]
    - Other ranges -> scaled to [0, 1]

    Args:
        rgb_array: RGB array of shape (H, W, 3)

    Returns:
        Normalized RGB array in range [0, 1]
    """
    rgb_array = np.array(rgb_array, dtype=np.float32)

    # Handle different input ranges
    if rgb_array.max() <= 1.0 and rgb_array.min() >= 0.0:
        # Already in [0, 1] range
        return np.clip(rgb_array, 0, 1)
    elif rgb_array.max() <= 255.0 and rgb_array.min() >= 0.0:
        # Typical image data in [0, 255] range
        return np.clip(rgb_array / 255.0, 0, 1)
    elif rgb_array.max() <= 1.0 and rgb_array.min() >= -1.0:
        # Normalized tensor data in [-1, 1] range
        return np.clip((rgb_array + 1.0) / 2.0, 0, 1)
    else:
        # Other ranges - scale to [0, 1]
        min_val, max_val = rgb_array.min(), rgb_array.max()
        if max_val - min_val > 1e-8:
            return np.clip((rgb_array - min_val) / (max_val - min_val), 0, 1)
        else:
            # All values are the same
            return np.zeros_like(rgb_array)


def create_affordance_overlay(
    rgb_frame: np.ndarray,
    affordance_map: np.ndarray,
    alpha: float = 0.7,
    colormap: str = 'jet',
    normalize: bool = True,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None
) -> np.ndarray:
    """
    Create a single affordance overlay on an RGB frame.

    Args:
        rgb_frame: RGB image as numpy array (H, W, 3) or (H, W) for grayscale
        affordance_map: Single affordance map (H, W)
        alpha: Transparency for affordance overlay (0-1)
        colormap: Matplotlib colormap for affordance visualization
        normalize: Whether to normalize the affordance map
        global_min: Global minimum for min-max normalization (if None, uses map min)
        global_max: Global maximum for min-max normalization (if None, uses map max)
        global_mean: Global mean for standardization normalization (from extraction)
        global_std: Global standard deviation for standardization normalization (from extraction)

    Returns:
        Overlay image as numpy array (H, W, 3)
    """
    # Handle different RGB frame formats
    if len(rgb_frame.shape) == 2:
        # Grayscale to RGB
        rgb_frame = np.stack([rgb_frame] * 3, axis=-1)
    elif len(rgb_frame.shape) == 3 and rgb_frame.shape[2] == 1:
        # Single channel to RGB
        rgb_frame = np.repeat(rgb_frame, 3, axis=-1)

    # Normalize RGB to [0, 1]
    if rgb_frame.dtype != np.float32:
        rgb_frame = rgb_frame.astype(np.float32)
        if rgb_frame.max() > 1.0:
            rgb_frame = rgb_frame / 255.0

    # Normalize affordance map
    if normalize:
        # Use standardization if global_mean and global_std are provided (from extraction pipeline)
        if global_mean is not None and global_std is not None:
            if global_std > 1e-8:
                standardized = (affordance_map - global_mean) / global_std
                standardized = np.clip(standardized, -4.0, 4.0)
                affordance_norm = (standardized + 4.0) / 8.0
            else:
                affordance_norm = np.zeros_like(affordance_map)
        # Fall back to min-max normalization if mean/std not provided
        else:
            if global_min is None:
                global_min = affordance_map.min()
            if global_max is None:
                global_max = affordance_map.max()

            if global_max - global_min > 1e-8:
                affordance_norm = (affordance_map - global_min) / (global_max - global_min)
            else:
                affordance_norm = np.zeros_like(affordance_map)
    else:
        affordance_norm = affordance_map

    # Create heatmap
    cmap = plt.get_cmap(colormap)
    heatmap = cmap(affordance_norm)[:, :, :3]  # Remove alpha channel

    # Create overlay
    overlay = rgb_frame * (1 - alpha) + heatmap * alpha
    overlay = np.clip(overlay, 0, 1)

    return overlay


def create_multi_primitive_grid_overlay(
    rgb_frame: np.ndarray,
    affordance_maps: np.ndarray,
    alpha: float = 0.7,
    colormap: str = 'jet',
    normalize: bool = True,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    grid_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Create a grid visualization showing affordance overlays for each primitive.

    Args:
        rgb_frame: RGB image as numpy array (H, W, 3)
        affordance_maps: Multi-primitive affordance maps (H, W, num_primitives) - channel-last format
        alpha: Transparency for affordance overlay (0-1)
        colormap: Matplotlib colormap for affordance visualization
        normalize: Whether to normalize the affordance maps
        global_min: Global minimum for min-max normalization
        global_max: Global maximum for min-max normalization
        global_mean: Global mean for standardization normalization (from extraction)
        global_std: Global standard deviation for standardization normalization (from extraction)
        grid_size: Grid layout (rows, cols). If None, auto-calculates square-ish layout

    Returns:
        Grid image as numpy array
    """
    # affordance_maps shape: (H, W, num_primitives)
    num_primitives = affordance_maps.shape[2]

    # Determine grid layout
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(num_primitives)))
        rows = int(np.ceil(num_primitives / cols))
    else:
        rows, cols = grid_size

    # Get frame dimensions
    height, width = rgb_frame.shape[:2]

    # Create grid canvas
    grid_height = rows * height
    grid_width = cols * width
    grid_image = np.zeros((grid_height, grid_width, 3), dtype=np.float32)

    # Create overlays for each primitive and place in grid
    for primitive_idx in range(num_primitives):
        row = primitive_idx // cols
        col = primitive_idx % cols

        # Extract affordance map for this primitive from channel-last format
        # affordance_maps shape: (H, W, num_primitives)
        affordance_map = affordance_maps[:, :, primitive_idx]

        # Create overlay
        overlay = create_affordance_overlay(
            rgb_frame=rgb_frame,
            affordance_map=affordance_map,
            alpha=alpha,
            colormap=colormap,
            normalize=normalize,
            global_min=global_min,
            global_max=global_max,
            global_mean=global_mean,
            global_std=global_std
        )

        # Place in grid
        start_row = row * height
        end_row = start_row + height
        start_col = col * width
        end_col = start_col + width

        grid_image[start_row:end_row, start_col:end_col] = overlay

    return grid_image


def create_multi_primitive_video_grid(
    rgb_frames: np.ndarray,
    affordance_maps: np.ndarray,
    output_path: str,
    fps: int = 30,
    alpha: float = 0.7,
    colormap: str = 'jet',
    grid_size: Optional[Tuple[int, int]] = None,
    max_frames: Optional[int] = None,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    episode_start_indices: Optional[np.ndarray] = None
) -> None:
    """
    Create a video showing affordance overlays for each primitive in a grid layout.

    Args:
        rgb_frames: RGB frames (T, H, W, 3) or (T, C, H, W)
        affordance_maps: Multi-primitive affordance maps (T, H, W, num_primitives) - channel-last format
        output_path: Output video file path
        fps: Frames per second
        alpha: Transparency for affordance overlay
        colormap: Matplotlib colormap
        grid_size: Grid layout (rows, cols). If None, auto-calculates
        max_frames: Maximum number of frames to process
        global_min: Global minimum for normalization across all data
        global_max: Global maximum for normalization across all data
        global_mean: Global mean for standardization normalization (from extraction)
        global_std: Global standard deviation for standardization normalization (from extraction)
        episode_start_indices: Start indices for episode boundaries (for info only)
    """
    # Handle different RGB frame formats
    if len(rgb_frames.shape) == 4 and rgb_frames.shape[3] == 3:
        # (T, H, W, 3) format
        num_frames, height, width, channels = rgb_frames.shape
    elif len(rgb_frames.shape) == 4 and rgb_frames.shape[1] == 3:
        # (T, C, H, W) format - convert to (T, H, W, C)
        rgb_frames = np.moveaxis(rgb_frames, 1, -1)
        num_frames, height, width, channels = rgb_frames.shape
    else:
        raise ValueError(f"Unexpected RGB frames shape: {rgb_frames.shape}")

    # Limit frames if requested
    if max_frames:
        num_frames = min(num_frames, max_frames)
        rgb_frames = rgb_frames[:num_frames]
        affordance_maps = affordance_maps[:num_frames]

    num_primitives = affordance_maps.shape[1]

    # Use provided global normalization parameters or calculate from data
    if global_min is None or global_max is None:
        global_min = affordance_maps.min()
        global_max = affordance_maps.max()
        print(f"Calculated global normalization: min={global_min:.4f}, max={global_max:.4f}")

    # Prepare video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')

    # Determine grid dimensions
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(num_primitives)))
        rows = int(np.ceil(num_primitives / cols))
    else:
        rows, cols = grid_size

    grid_height = rows * height
    grid_width = cols * width

    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (grid_width, grid_height))

    print(f"Creating multi-primitive grid video with {num_primitives} primitives...")
    print(f"Grid layout: {rows}x{cols} ({grid_width}x{grid_height} pixels)")
    print(f"Global normalization range: [{global_min:.4f}, {global_max:.4f}]")

    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        rgb_frame = rgb_frames[frame_idx]

        # Normalize RGB frame
        if rgb_frame.dtype != np.float32:
            rgb_frame = rgb_frame.astype(np.float32)
            if rgb_frame.max() > 1.0:
                rgb_frame = rgb_frame / 255.0

        # Get affordance maps for this frame
        frame_affordance_maps = affordance_maps[frame_idx]

        # Create grid overlay
        grid_overlay = create_multi_primitive_grid_overlay(
            rgb_frame=rgb_frame,
            affordance_maps=frame_affordance_maps,
            alpha=alpha,
            colormap=colormap,
            normalize=True,
            global_min=global_min,
            global_max=global_max,
            global_mean=global_mean,
            global_std=global_std,
            grid_size=grid_size
        )

        # Convert to BGR for OpenCV
        grid_bgr = (grid_overlay * 255).astype(np.uint8)
        grid_bgr = cv2.cvtColor(grid_bgr, cv2.COLOR_RGB2BGR)

        # Write frame
        video_writer.write(grid_bgr)

    video_writer.release()
    print(f"Multi-primitive grid video saved to: {output_path}")


def create_validation_visualization_grid(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    epoch: int,
    num_primitives: int,
    num_samples: int = 4,
    include_overlays: bool = True,
    overlay_alpha: float = 0.7
) -> plt.Figure:
    """
    Create a comprehensive validation visualization grid for multi-primitive affordance.

    Args:
        inputs: Input tensor (B, C, H, W) containing current and goal images
        targets: Target affordance maps (B, num_primitives, H, W)
        predictions: Predicted affordance maps (B, num_primitives, H, W)
        epoch: Current epoch number
        num_primitives: Number of primitives
        num_samples: Number of samples to visualize
        include_overlays: Whether to include RGB overlays
        overlay_alpha: Alpha for RGB overlays

    Returns:
        Matplotlib figure
    """
    import matplotlib.pyplot as plt

    num_samples = min(num_samples, len(inputs))

    # Calculate number of rows based on what to include
    base_rows = 2  # Current view, Goal view
    target_pred_rows = num_primitives * 2  # Target and prediction for each primitive
    overlay_rows = num_primitives if include_overlays else 0
    total_rows = base_rows + target_pred_rows + overlay_rows

    fig, axes = plt.subplots(total_rows, num_samples, figsize=(4*num_samples, 3*total_rows))

    if total_rows == 1:
        axes = axes.reshape(1, -1)
    if num_samples == 1:
        axes = axes.reshape(-1, 1)

    for i in range(num_samples):
        # Extract current and goal RGB images
        img_tensor = inputs[i].cpu().numpy()

        # Validate tensor shape
        if len(img_tensor.shape) != 3 or img_tensor.shape[0] < 6:
            raise ValueError(f"Expected input tensor with shape (C, H, W) where C >= 6, got {img_tensor.shape}")

        current_rgb = img_tensor[:3].transpose(1, 2, 0)
        goal_rgb = img_tensor[3:6].transpose(1, 2, 0)

        # Handle pre-normalized data from training (already in [0, 1] range)
        # Check if data needs normalization or is already properly scaled
        if current_rgb.max() <= 1.0 and current_rgb.min() >= 0.0:
            # Data is already normalized (from training pipeline)
            current_rgb = np.clip(current_rgb, 0, 1)
            goal_rgb = np.clip(goal_rgb, 0, 1)
        else:
            # Data needs normalization (raw image data)
            current_rgb = normalize_rgb_for_display(current_rgb)
            goal_rgb = normalize_rgb_for_display(goal_rgb)

        # Plot current view
        axes[0, i].imshow(current_rgb)
        axes[0, i].set_title(f'Current View (Epoch {epoch+1})')
        axes[0, i].axis('off')

        # Plot goal view
        axes[1, i].imshow(goal_rgb)
        axes[1, i].set_title('Goal View')
        axes[1, i].axis('off')

        current_row = 2

        # Plot affordance maps for each primitive
        for primitive_idx in range(num_primitives):
            # Target affordance
            target_img = targets[i, primitive_idx].cpu().numpy()
            pred_logits = predictions[i, primitive_idx].cpu().numpy()
            pred_img = torch.sigmoid(torch.tensor(pred_logits)).numpy()

            # Count nonzero pixels
            target_nonzero = np.count_nonzero(target_img > 0.5)
            pred_nonzero = np.count_nonzero(pred_img > 0.5)
            total_pixels = target_img.size

            # Plot target
            axes[current_row, i].imshow(target_img, cmap='gray', vmin=0, vmax=1)
            axes[current_row, i].set_title(f'Primitive {primitive_idx} Target\n{target_nonzero}/{total_pixels} pixels')
            axes[current_row, i].axis('off')
            current_row += 1

            # Plot prediction
            axes[current_row, i].imshow(pred_img, cmap='jet', vmin=0, vmax=1)
            axes[current_row, i].set_title(f'Primitive {primitive_idx} Predicted\n{pred_nonzero}/{total_pixels} pixels')
            axes[current_row, i].axis('off')
            current_row += 1

            # Create and plot overlay if requested
            if include_overlays:
                overlay = create_affordance_overlay(
                    rgb_frame=current_rgb,
                    affordance_map=pred_img,
                    alpha=overlay_alpha,
                    colormap='jet',
                    normalize=False  # Already normalized
                )
                axes[current_row, i].imshow(overlay)
                axes[current_row, i].set_title(f'Primitive {primitive_idx} Overlay')
                axes[current_row, i].axis('off')
                current_row += 1

    plt.tight_layout()
    return fig


def save_validation_visualizations_extended(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    epoch: int,
    save_dir: str,
    num_primitives: int,
    num_samples: int = 4,
    include_overlays: bool = True,
    overlay_alpha: float = 0.7
):
    """
    Save extended validation visualizations including overlays.

    Args:
        inputs: Input tensor (B, C, H, W)
        targets: Target affordance maps (B, num_primitives, H, W)
        predictions: Predicted affordance maps (B, num_primitives, H, W)
        epoch: Current epoch number
        save_dir: Directory to save visualizations
        num_primitives: Number of primitives
        num_samples: Number of samples to visualize
        include_overlays: Whether to include RGB overlays
        overlay_alpha: Alpha for RGB overlays
    """
    import matplotlib.pyplot as plt

    # Create comprehensive visualization
    fig = create_validation_visualization_grid(
        inputs=inputs,
        targets=targets,
        predictions=predictions,
        epoch=epoch,
        num_primitives=num_primitives,
        num_samples=num_samples,
        include_overlays=include_overlays,
        overlay_alpha=overlay_alpha
    )

    # Save figure
    save_path = Path(save_dir) / "validation_outputs" / f"epoch_{epoch+1:03d}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Print statistics
    if len(inputs) > 0:
        print(f"📊 Epoch {epoch+1} validation")
        for primitive_idx in range(num_primitives):
            target_counts = []
            pred_counts = []
            for i in range(min(num_samples, len(inputs))):
                target_count = np.count_nonzero(targets[i, primitive_idx].cpu().numpy() > 0.5)
                pred_logits = predictions[i, primitive_idx].cpu().numpy()
                pred_prob = torch.sigmoid(torch.tensor(pred_logits)).numpy()
                pred_count = np.count_nonzero(pred_prob > 0.5)
                target_counts.append(target_count)
                pred_counts.append(pred_count)
            print(f"  Primitive {primitive_idx}: Target={target_counts}, Predicted={pred_counts}")


def create_two_primitive_side_by_side_videos(
    rgb_frames: np.ndarray,
    affordance_maps: np.ndarray,
    output_paths: Tuple[str, str],
    fps: int = 30,
    alpha: float = 0.7,
    colormap: str = 'jet',
    max_frames: Optional[int] = None,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    episode_start_indices: Optional[np.ndarray] = None
) -> None:
    """
    Create two side-by-side videos showing the first two primitive affordances overlaid on RGB.

    Args:
        rgb_frames: RGB frames (T, H, W, 3) or (T, C, H, W)
        affordance_maps: Multi-primitive affordance maps (T, H, W, num_primitives) - channel-last format
        output_paths: Tuple of (first_primitive_path, second_primitive_path) for output videos
        fps: Frames per second
        alpha: Transparency for affordance overlay
        colormap: Matplotlib colormap
        max_frames: Maximum number of frames to process
        global_min: Global minimum for min-max normalization across all data
        global_max: Global maximum for min-max normalization across all data
        global_mean: Global mean for standardization normalization (from extraction)
        global_std: Global standard deviation for standardization normalization (from extraction)
        episode_start_indices: Start indices for episode boundaries (for info only)
    """
    # Handle different RGB frame formats
    if len(rgb_frames.shape) == 4 and rgb_frames.shape[3] == 3:
        # (T, H, W, 3) format
        num_frames, height, width, channels = rgb_frames.shape
    elif len(rgb_frames.shape) == 4 and rgb_frames.shape[1] == 3:
        # (T, C, H, W) format - convert to (T, H, W, C)
        rgb_frames = np.moveaxis(rgb_frames, 1, -1)
        num_frames, height, width, channels = rgb_frames.shape
    else:
        raise ValueError(f"Unexpected RGB frames shape: {rgb_frames.shape}")

    # Limit frames if requested
    if max_frames:
        num_frames = min(num_frames, max_frames)
        rgb_frames = rgb_frames[:num_frames]
        affordance_maps = affordance_maps[:num_frames]

    num_primitives = affordance_maps.shape[1]
    if num_primitives < 2:
        raise ValueError(f"Need at least 2 primitives for side-by-side visualization, got {num_primitives}")

    print(f"Creating visualization for {num_primitives} primitives, showing first 2")
    print(f"  Output paths: {output_paths[0]}, {output_paths[1]}")
    print(f"  Video settings: {fps} fps, alpha={alpha}, colormap={colormap}")
    print(f"  Processing {num_frames} frames")

    # Use provided global normalization parameters or calculate from data
    if global_min is None or global_max is None:
        global_min = affordance_maps.min()
        global_max = affordance_maps.max()
        print(f"Calculated global normalization: min={global_min:.4f}, max={global_max:.4f}")

    # Prepare video writers
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video_writer1 = cv2.VideoWriter(output_paths[0], fourcc, fps, (width, height))
    video_writer2 = cv2.VideoWriter(output_paths[1], fourcc, fps, (width, height))

    print(f"Creating two primitive side-by-side videos...")
    print(f"Processing {num_frames} frames with {num_primitives} primitives")
    print(f"Global normalization range: [{global_min:.4f}, {global_max:.4f}]")

    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        rgb_frame = rgb_frames[frame_idx]

        # Normalize RGB frame
        if rgb_frame.dtype != np.float32:
            rgb_frame = rgb_frame.astype(np.float32)
            if rgb_frame.max() > 1.0:
                rgb_frame = rgb_frame / 255.0

        # Convert RGB to BGR for OpenCV
        rgb_bgr = (rgb_frame * 255).astype(np.uint8)
        rgb_bgr = cv2.cvtColor(rgb_bgr, cv2.COLOR_RGB2BGR)

        # Get affordance maps for this frame
        frame_affordance_maps = affordance_maps[frame_idx]

        # Create overlays for first two primitives
        overlays_bgr = []
        for primitive_idx in range(2):
            # Extract affordance map for this primitive from channel-last format
            # frame_affordance_maps shape: (H, W, num_primitives)
            affordance_map = frame_affordance_maps[:, :, primitive_idx]

            # Create overlay
            overlay = create_affordance_overlay(
                rgb_frame=rgb_frame,
                affordance_map=affordance_map,
                alpha=alpha,
                colormap=colormap,
                normalize=True,
                global_min=global_min,
                global_max=global_max,
                global_mean=global_mean,
                global_std=global_std
            )

            # Convert to BGR
            overlay_bgr = (overlay * 255).astype(np.uint8)
            overlay_bgr = cv2.cvtColor(overlay_bgr, cv2.COLOR_RGB2BGR)
            overlays_bgr.append(overlay_bgr)

        # Write frames to videos
        video_writer1.write(overlays_bgr[0])  # First primitive
        video_writer2.write(overlays_bgr[1])  # Second primitive

    video_writer1.release()
    video_writer2.release()
    print(f"✓ First primitive video saved to: {output_paths[0]}")
    print(f"✓ Second primitive video saved to: {output_paths[1]}")


def log_two_primitive_videos_to_wandb(
    rgb_frames: np.ndarray,
    affordance_maps: np.ndarray,
    tag_prefix: str = "dataset_visualization",
    fps: int = 30,
    alpha: float = 0.7,
    colormap: str = 'jet',
    max_frames: Optional[int] = None,
    global_min: Optional[float] = None,
    global_max: Optional[float] = None,
    global_mean: Optional[float] = None,
    global_std: Optional[float] = None,
    episode_start_indices: Optional[np.ndarray] = None
) -> None:
    """
    Create two side-by-side videos for the first two primitives and log to wandb.

    Args:
        rgb_frames: RGB frames (T, H, W, 3) or (T, C, H, W)
        affordance_maps: Multi-primitive affordance maps (T, num_primitives, H, W)
        tag_prefix: Prefix for wandb video tags (e.g., 'dataset_visualization/primitive_0')
        fps: Frames per second
        alpha: Transparency for affordance overlay
        colormap: Matplotlib colormap
        max_frames: Maximum number of frames to process
        global_min: Global minimum for min-max normalization across all data
        global_max: Global maximum for min-max normalization across all data
        global_mean: Global mean for standardization normalization (from extraction)
        global_std: Global standard deviation for standardization normalization (from extraction)
        episode_start_indices: Start indices for episode boundaries (for info only)
    """
    import tempfile
    import os

    # Create temporary files for videos
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp1:
        temp_path1 = tmp1.name
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp2:
        temp_path2 = tmp2.name

    try:
        # Create the videos
        create_two_primitive_side_by_side_videos(
            rgb_frames=rgb_frames,
            affordance_maps=affordance_maps,
            output_paths=(temp_path1, temp_path2),
            fps=fps,
            alpha=alpha,
            colormap=colormap,
            max_frames=max_frames,
            global_min=global_min,
            global_max=global_max,
            global_mean=global_mean,
            global_std=global_std,
            episode_start_indices=episode_start_indices
        )

        # Log to wandb
        try:
            # Check if wandb is initialized
            if wandb.run is None:
                print("Warning: wandb not initialized. Cannot log videos.")
                print(f"Video 1 would have been logged to: {tag_prefix}/primitive_0")
                print(f"Video 2 would have been logged to: {tag_prefix}/primitive_1")
                return

            wandb.log({
                f"{tag_prefix}/primitive_0": wandb.Video(temp_path1, fps=fps, format="mp4"),
                f"{tag_prefix}/primitive_1": wandb.Video(temp_path2, fps=fps, format="mp4")
            })
            print(f"✓ Logged videos to wandb: {tag_prefix}/primitive_0 and {tag_prefix}/primitive_1")
        except Exception as e:
            print(f"Warning: Failed to log videos to wandb: {e}")
            # Fallback: print video paths for debugging
            print(f"  Video 1 saved at: {temp_path1}")
            print(f"  Video 2 saved at: {temp_path2}")
            print("  You can manually upload these videos to wandb if needed.")

    finally:
        # Clean up temporary files
        if os.path.exists(temp_path1):
            os.unlink(temp_path1)
        if os.path.exists(temp_path2):
            os.unlink(temp_path2)


def create_affordance_video_comparison(
    rgb_frames: np.ndarray,
    affordance_maps: np.ndarray,
    output_path: str,
    fps: int = 30,
    alpha: float = 0.7,
    colormap: str = 'jet',
    max_frames: Optional[int] = None,
    include_side_by_side: bool = True
) -> None:
    """
    Create a comparison video showing RGB, affordance maps, and overlays.

    Args:
        rgb_frames: RGB frames (T, H, W, 3) or (T, C, H, W)
        affordance_maps: Multi-primitive affordance maps (T, num_primitives, H, W)
        output_path: Output video file path
        fps: Frames per second
        alpha: Transparency for affordance overlay
        colormap: Matplotlib colormap
        max_frames: Maximum number of frames to process
        include_side_by_side: Whether to include side-by-side comparison
    """
    # Handle different RGB frame formats
    if len(rgb_frames.shape) == 4 and rgb_frames.shape[3] == 3:
        # (T, H, W, 3) format
        num_frames, height, width, channels = rgb_frames.shape
    elif len(rgb_frames.shape) == 4 and rgb_frames.shape[1] == 3:
        # (T, C, H, W) format - convert to (T, H, W, C)
        rgb_frames = np.moveaxis(rgb_frames, 1, -1)
        num_frames, height, width, channels = rgb_frames.shape
    else:
        raise ValueError(f"Unexpected RGB frames shape: {rgb_frames.shape}")

    # Limit frames if requested
    if max_frames:
        num_frames = min(num_frames, max_frames)
        rgb_frames = rgb_frames[:num_frames]
        affordance_maps = affordance_maps[:num_frames]

    num_primitives = affordance_maps.shape[1]

    # Calculate global normalization
    global_min = affordance_maps.min()
    global_max = affordance_maps.max()

    # Prepare video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')

    if include_side_by_side:
        # Side-by-side layout: RGB | Grid Overlay
        side_width = width * 2
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (side_width, height))
    else:
        # Just grid overlay
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Creating affordance comparison video...")

    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        rgb_frame = rgb_frames[frame_idx]

        # Normalize RGB frame
        if rgb_frame.dtype != np.float32:
            rgb_frame = rgb_frame.astype(np.float32)
            if rgb_frame.max() > 1.0:
                rgb_frame = rgb_frame / 255.0

        # Convert RGB to BGR for OpenCV
        rgb_bgr = (rgb_frame * 255).astype(np.uint8)
        rgb_bgr = cv2.cvtColor(rgb_bgr, cv2.COLOR_RGB2BGR)

        # Get affordance maps for this frame
        frame_affordance_maps = affordance_maps[frame_idx]

        # Create grid overlay
        grid_overlay = create_multi_primitive_grid_overlay(
            rgb_frame=rgb_frame,
            affordance_maps=frame_affordance_maps,
            alpha=alpha,
            colormap=colormap,
            normalize=True,
            global_min=global_min,
            global_max=global_max
        )

        # Convert grid overlay to BGR
        grid_bgr = (grid_overlay * 255).astype(np.uint8)
        grid_bgr = cv2.cvtColor(grid_bgr, cv2.COLOR_RGB2BGR)

        if include_side_by_side:
            # Concatenate side-by-side
            combined = np.hstack([rgb_bgr, grid_bgr])
            video_writer.write(combined)
        else:
            video_writer.write(grid_bgr)

    video_writer.release()
    print(f"Affordance comparison video saved to: {output_path}")
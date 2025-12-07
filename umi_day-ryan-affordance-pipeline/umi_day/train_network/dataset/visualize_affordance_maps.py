#!/usr/bin/env python3
"""
Script to visualize affordance maps as overlay videos on RGB frames.

This script loads extracted affordance maps from a zarr file and creates
a video with affordance maps overlaid on the original RGB frames.
Supports multi-primitive affordance maps with grid visualization.
"""

import argparse
import os
import numpy as np
import torch
import zarr
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
import cv2
from tqdm import tqdm
from typing import Optional, Tuple

from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
from umi_day.train_network.common.affordance_visualization import (
    create_affordance_overlay_video,
    create_multi_primitive_video_grid,
    create_affordance_video_comparison
)
register_codecs()

def create_affordance_overlay_video(
    affordance_maps_path: str,
    replay_buffer_path: str,
    output_path: str,
    fps: int = 30,
    overlay_alpha: float = 0.7,
    colormap: str = 'jet',
    max_frames: int = None,
    use_grid_layout: bool = True,
    grid_size: Optional[Tuple[int, int]] = None
):
    """
    Create a video with affordance maps overlaid on RGB frames.

    Args:
        affordance_maps_path: Path to zarr file containing affordance maps
        replay_buffer_path: Path to zarr file containing original replay buffer
        output_path: Path for output video file
        fps: Frames per second for output video
        overlay_alpha: Transparency for affordance overlay (0-1)
        colormap: Matplotlib colormap for affordance visualization
        max_frames: Maximum number of frames to process (None for all)
        use_grid_layout: Whether to create grid layout for multi-primitive maps
        grid_size: Grid layout (rows, cols). If None, auto-calculates
    """

    print(f"Loading affordance maps from: {affordance_maps_path}")
    print(f"Loading replay buffer from: {replay_buffer_path}")

    # Load affordance maps
    affordance_root = zarr.open(affordance_maps_path, mode='r')
    affordance_maps = affordance_root['affordance_maps'][:]

    # Load replay buffer
    replay_buffer = ReplayBuffer.copy_from_store(
        zarr.ZipStore(replay_buffer_path, mode='r'),
        zarr.MemoryStore()
    )

    # Get RGB frames
    rgb_keys = [k for k in replay_buffer.keys() if 'rgb' in k.lower() or k.endswith('_rgb')]
    if not rgb_keys:
        rgb_keys = ['camera0_main_rgb']
    rgb_key = rgb_keys[0]

    rgb_frames = replay_buffer[rgb_key][:]

    # Ensure we have matching frame counts
    num_frames = min(len(affordance_maps), len(rgb_frames))
    if max_frames:
        num_frames = min(num_frames, max_frames)

    print(f"Processing {num_frames} frames...")
    print(f"Affordance maps shape: {affordance_maps.shape}")
    print(f"RGB frames shape: {rgb_frames.shape}")

    # Check if we have multi-primitive affordance maps
    if len(affordance_maps.shape) == 4:  # (T, num_primitives, H, W)
        num_primitives = affordance_maps.shape[1]
        print(f"Detected multi-primitive affordance maps with {num_primitives} primitives")

        if use_grid_layout:
            # Use the multi-primitive grid visualization
            create_multi_primitive_video_grid(
                rgb_frames=rgb_frames[:num_frames],
                affordance_maps=affordance_maps[:num_frames],
                output_path=output_path,
                fps=fps,
                alpha=overlay_alpha,
                colormap=colormap,
                grid_size=grid_size,
                max_frames=max_frames,
                episode_based_normalization=True
            )
            return
        else:
            # For single-primitive mode, use only the first primitive
            affordance_maps = affordance_maps[:, 0]  # Take first primitive
            print("Using first primitive for single overlay mode")

    # Handle single-primitive case (original behavior)
    elif len(affordance_maps.shape) == 3:  # (T, H, W)
        print("Detected single-primitive affordance maps")
    else:
        raise ValueError(f"Unexpected affordance maps shape: {affordance_maps.shape}")

    # Original single-primitive implementation
    # Get image dimensions
    if len(rgb_frames.shape) == 4:  # (T, H, W, C)
        height, width, channels = rgb_frames.shape[1], rgb_frames.shape[2], rgb_frames.shape[3]
        rgb_frames = rgb_frames[:num_frames]
    else:  # (T, C, H, W)
        height, width, channels = rgb_frames.shape[2], rgb_frames.shape[3], rgb_frames.shape[1]
        rgb_frames = rgb_frames[:num_frames]
        rgb_frames = np.moveaxis(rgb_frames, 1, -1)  # CHW to HWC

    affordance_maps = affordance_maps[:num_frames]

    # Compute episode-level normalization across all frames
    episode_min = affordance_maps.min()
    episode_max = affordance_maps.max()
    episode_range = episode_max - episode_min + 1e-8
    print(f"Episode-level normalization: min={episode_min:.4f}, max={episode_max:.4f}")

    # Upsample affordance maps to match RGB dimensions
    rgb_height, rgb_width = height, width
    print(f"Upsampling affordance maps from {affordance_maps.shape[1:]} to {rgb_width}x{rgb_height}")

    # Resize affordance maps using upsampling
    resized_affordance_maps = []
    for frame_idx in range(num_frames):
        affordance_map = affordance_maps[frame_idx]
        resized_affordance = cv2.resize(affordance_map, (rgb_width, rgb_height), interpolation=cv2.INTER_CUBIC)
        resized_affordance_maps.append(resized_affordance)
    affordance_maps_resized = np.array(resized_affordance_maps)

    # Compute episode-level alpha mask based on global affordance distribution
    global_min = affordance_maps_resized.min()
    global_max = affordance_maps_resized.max()
    global_range = global_max - global_min

    # Create episode-level alpha mask (consistent across all frames)
    # Map values to alpha: low values = more transparent, high values = more opaque
    # Use a gentler threshold to allow RGB to show through
    alpha_threshold = 0.15  # 15% of global range as threshold
    alpha_slope = 2.0  # Gentler transition

    # Compute alpha values based on normalized affordance across entire episode
    alpha_values = np.clip((affordance_maps_resized - global_min) / (global_range + 1e-8), 0, 1)
    alpha_mask_global = np.clip((alpha_values - alpha_threshold) * alpha_slope + 0.1, 0.1, 0.5)

    # Get colormap
    cmap = plt.get_cmap(colormap)

    # Prepare video writer
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (rgb_width, rgb_height))

    print("Creating video...")

    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        # Get RGB frame
        rgb_frame = rgb_frames[frame_idx].astype(np.float32)
        if rgb_frame.max() > 1.0:
            rgb_frame = rgb_frame / 255.0

        # Get upsampled affordance map
        affordance_map = affordance_maps_resized[frame_idx]

        # Apply episode-level normalization
        affordance_norm = (affordance_map - episode_min) / episode_range

        # Create heatmap
        heatmap = cmap(affordance_norm)[:, :, :3]  # Remove alpha channel

        # Get episode-level alpha for this frame
        alpha = alpha_mask_global[frame_idx]

        # Expand alpha to match RGB channels
        alpha_expanded = np.expand_dims(alpha, axis=-1)

        # Create overlay with episode-level transparency
        overlay = rgb_frame * (1 - alpha_expanded) + heatmap * alpha_expanded
        overlay = np.clip(overlay, 0, 1)

        # Convert to BGR for OpenCV
        overlay_bgr = (overlay * 255).astype(np.uint8)
        overlay_bgr = cv2.cvtColor(overlay_bgr, cv2.COLOR_RGB2BGR)

        # Write frame to video
        video_writer.write(overlay_bgr)

    video_writer.release()
    print(f"Video saved to: {output_path}")


def create_side_by_side_video(
    affordance_maps_path: str,
    replay_buffer_path: str,
    output_path: str,
    fps: int = 30,
    max_frames: int = None
):
    """
    Create a video showing RGB, affordance map, and overlay side-by-side.
    """
    
    print(f"Creating side-by-side video...")
    
    # Load data (same as above)
    affordance_root = zarr.open(affordance_maps_path, mode='r')
    affordance_maps = affordance_root['affordance_maps'][:]
    
    replay_buffer = ReplayBuffer.copy_from_store(
        zarr.ZipStore(replay_buffer_path, mode='r'),
        zarr.MemoryStore()
    )
    
    rgb_keys = [k for k in replay_buffer.keys() if 'rgb' in k.lower() or k.endswith('_rgb')]
    if not rgb_keys:
        rgb_keys = ['camera0_main_rgb']
    rgb_key = rgb_keys[0]
    
    rgb_frames = replay_buffer[rgb_key][:]
    
    # Ensure matching frame counts
    num_frames = min(len(affordance_maps), len(rgb_frames))
    if max_frames:
        num_frames = min(num_frames, max_frames)
    
    if len(rgb_frames.shape) == 4:
        height, width, channels = rgb_frames.shape[1], rgb_frames.shape[2], rgb_frames.shape[3]
        rgb_frames = rgb_frames[:num_frames]
    else:
        height, width, channels = rgb_frames.shape[2], rgb_frames.shape[3], rgb_frames.shape[1]
        rgb_frames = rgb_frames[:num_frames]
        rgb_frames = np.moveaxis(rgb_frames, 1, -1)
    
    affordance_maps = affordance_maps[:num_frames]
    
    # Compute episode-level normalization across all frames
    episode_min = affordance_maps.min()
    episode_max = affordance_maps.max()
    episode_range = episode_max - episode_min + 1e-8
    print(f"Episode-level normalization: min={episode_min:.4f}, max={episode_max:.4f}")
    
    # Upsample affordance maps to match RGB dimensions
    rgb_height, rgb_width = height, width
    print(f"Upsampling affordance maps from {affordance_maps.shape[2:]} to {rgb_width}x{rgb_height}")
    
    # Resize affordance maps using upsampling
    resized_affordance_maps = []
    for frame_idx in range(num_frames):
        affordance_map = affordance_maps[frame_idx, 0]  # Remove channel dimension
        resized_affordance = cv2.resize(affordance_map, (rgb_width, rgb_height), interpolation=cv2.INTER_CUBIC)
        resized_affordance_maps.append(resized_affordance)
    affordance_maps_resized = np.array(resized_affordance_maps)
    
    # Compute episode-level alpha mask based on global affordance distribution
    global_min = affordance_maps_resized.min()
    global_max = affordance_maps_resized.max()
    global_range = global_max - global_min
    
    # Create episode-level alpha mask (consistent across all frames)
    # Map values to alpha: low values = more transparent, high values = more opaque
    # Use a gentler threshold to allow RGB to show through
    alpha_threshold = 0.15  # 15% of global range as threshold
    alpha_slope = 2.0  # Gentler transition
    
    # Compute alpha values based on normalized affordance across entire episode
    alpha_values = np.clip((affordance_maps_resized - global_min) / (global_range + 1e-8), 0, 1)
    alpha_mask_global = np.clip((alpha_values - alpha_threshold) * alpha_slope + 0.1, 0.1, 0.5)
    
    # Prepare video writer for side-by-side (3x width)
    side_width = rgb_width * 3
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (side_width, rgb_height))
    
    cmap = plt.get_cmap('jet')
    
    print("Creating side-by-side video...")
    
    for frame_idx in tqdm(range(num_frames), desc="Generating frames"):
        # RGB frame
        rgb_frame = rgb_frames[frame_idx].astype(np.float32)
        if rgb_frame.max() > 1.0:
            rgb_frame = rgb_frame / 255.0
        rgb_bgr = (rgb_frame * 255).astype(np.uint8)
        rgb_bgr = cv2.cvtColor(rgb_bgr, cv2.COLOR_RGB2BGR)
        
        # Affordance heatmap with episode-level normalization and transparency
        affordance_map = affordance_maps_resized[frame_idx]
        affordance_norm = (affordance_map - episode_min) / episode_range
        heatmap = cmap(affordance_norm)[:, :, :3]
        
        # Get episode-level alpha for this frame
        alpha = alpha_mask_global[frame_idx]
        
        # Expand alpha to match RGB channels
        alpha_expanded = np.expand_dims(alpha, axis=-1)
        
        # Create heatmap with transparency
        heatmap_bgr = (heatmap * 255).astype(np.uint8)
        heatmap_bgr = cv2.cvtColor(heatmap_bgr, cv2.COLOR_RGB2BGR)
        
        # Create overlay with episode-level transparency - use lower values for better RGB visibility
        overlay = rgb_frame * (1 - alpha_expanded * 0.4) + heatmap * (alpha_expanded * 0.4)
        overlay = np.clip(overlay, 0, 1)
        overlay_bgr = (overlay * 255).astype(np.uint8)
        overlay_bgr = cv2.cvtColor(overlay_bgr, cv2.COLOR_RGB2BGR)
        
        # Concatenate side-by-side
        combined = np.hstack([rgb_bgr, heatmap_bgr, overlay_bgr])
        
        # Write frame
        video_writer.write(combined)
    
    video_writer.release()
    print(f"Side-by-side video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize affordance maps as overlay videos")
    parser.add_argument("--affordance_maps", required=True,
                       help="Path to zarr file containing affordance maps")
    parser.add_argument("--replay_buffer", required=True,
                       help="Path to zarr file containing original replay buffer")
    parser.add_argument("--output", required=True,
                       help="Output video file path")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frames per second for output video")
    parser.add_argument("--alpha", type=float, default=0.35,
                       help="Overlay transparency (0-1)")
    parser.add_argument("--colormap", default='jet',
                       help="Matplotlib colormap for affordance visualization")
    parser.add_argument("--max_frames", type=int, default=None,
                       help="Maximum frames to process")
    parser.add_argument("--side_by_side", action='store_true',
                       help="Create side-by-side video instead of overlay")
    parser.add_argument("--use_grid_layout", action='store_true', default=True,
                       help="Use grid layout for multi-primitive maps (default: True)")
    parser.add_argument("--single_primitive", action='store_true',
                       help="Force single primitive mode (use first primitive only)")
    parser.add_argument("--grid_rows", type=int, default=None,
                       help="Number of rows in grid layout (auto-calculated if None)")
    parser.add_argument("--grid_cols", type=int, default=None,
                       help="Number of columns in grid layout (auto-calculated if None)")

    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine grid size
    grid_size = None
    if args.grid_rows is not None and args.grid_cols is not None:
        grid_size = (args.grid_rows, args.grid_cols)

    # Handle single primitive mode
    use_grid_layout = args.use_grid_layout and not args.single_primitive

    if args.side_by_side:
        create_side_by_side_video(
            args.affordance_maps,
            args.replay_buffer,
            str(output_path),
            fps=args.fps,
            max_frames=args.max_frames
        )
    else:
        create_affordance_overlay_video(
            args.affordance_maps,
            args.replay_buffer,
            str(output_path),
            fps=args.fps,
            overlay_alpha=args.alpha,
            colormap=args.colormap,
            max_frames=args.max_frames,
            use_grid_layout=use_grid_layout,
            grid_size=grid_size
        )


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Visualize depth frames from a replay buffer .zarr.zip file.

Usage:
    python visualize_depth.py /path/to/replay_buffer.zarr.zip --camera 0 --start 0 --end 100
"""

import argparse
import zarr
import numpy as np
import cv2
from pathlib import Path


def visualize_depth(depth_data, max_distance=0.75, colormap=cv2.COLORMAP_RAINBOW):
    """
    Convert depth data to RGB visualization.
    
    Args:
        depth_data: HxWx1 numpy array with fp16 depth values
        max_distance: Maximum depth value for normalization
        colormap: OpenCV colormap to use
    
    Returns:
        RGB image array
    """
    # Remove channel dimension if present
    if len(depth_data.shape) == 3:
        depth_2d = depth_data[..., 0]
    else:
        depth_2d = depth_data
    
    # find min and max depth values
    min_depth = np.min(depth_2d)
    max_depth = np.max(depth_2d)
    print(f"Min depth: {min_depth}, Max depth: {max_depth}")
    # Convert to float32 for processing
    depth_float = depth_2d.astype(np.float32)
    
    # Clip and normalize to [0, 1]
    depth_clipped = np.clip(depth_float, 0, max_distance)
    depth_normalized = depth_clipped / max_distance
    
    # Convert to 8-bit for colormap
    depth_8bit = (depth_normalized * 255).astype(np.uint8)
    
    # Apply colormap
    depth_colored = cv2.applyColorMap(depth_8bit, colormap)
    
    # Convert BGR to RGB
    depth_rgb = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
    
    return depth_rgb


def main():
    parser = argparse.ArgumentParser(description="Visualize depth frames from replay buffer")
    parser.add_argument("replay_buffer_path", type=str, help="Path to .zarr.zip file")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to visualize")
    parser.add_argument("--start", type=int, default=0, help="Start frame index")
    parser.add_argument("--end", type=int, default=50, help="End frame index")
    parser.add_argument("--max-distance", type=float, default=2.0, help="Maximum depth for visualization")
    parser.add_argument("--fps", type=int, default=60, help="Playback FPS for video")
    parser.add_argument("--save-video", type=str, help="Save visualization as video file")
    
    args = parser.parse_args()
    
    # Load replay buffer
    print(f"Loading replay buffer from {args.replay_buffer_path}")
    replay_buffer = zarr.open(args.replay_buffer_path, mode='r')
    
    # Check if depth data exists
    depth_key = f"camera{args.camera}_main_depth"
    if depth_key not in replay_buffer['data']:
        print(f"Error: {depth_key} not found in replay buffer")
        available_keys = list(replay_buffer['data'].keys())
        print(f"Available keys: {available_keys}")
        return
    
    # Get depth data
    depth_data = replay_buffer['data'][depth_key]
    print(f"Depth data shape: {depth_data.shape}")
    print(f"Depth data dtype: {depth_data.dtype}")
    
    # Check bounds
    total_frames = depth_data.shape[0]
    start_idx = max(0, args.start)
    end_idx = min(total_frames, args.end)
    
    print(f"Visualizing frames {start_idx} to {end_idx} of {total_frames}")
    
    # Always save video (remote-friendly)
    if not args.save_video:
        # Default video name if not specified
        args.save_video = f"depth_camera{args.camera}_{start_idx}_{end_idx}.mp4"
    
    # Save as video
    height, width = depth_data.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(args.save_video, fourcc, args.fps, (width, height))
    
    print(f"Saving depth visualization to {args.save_video}")
    
    for i in range(start_idx, end_idx):
        depth_frame = depth_data[i]
        rgb_frame = visualize_depth(depth_frame, args.max_distance)
        # Convert back to BGR for OpenCV
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        out.write(bgr_frame)
        
        if i % 10 == 0:
            print(f"Processing frame {i-start_idx+1}/{end_idx - start_idx}")
    
    out.release()
    print(f"Saved video to {args.save_video}")


if __name__ == "__main__":
    main()
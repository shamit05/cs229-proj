#!/usr/bin/env python3
"""
Script to check the value ranges of affordance maps across episodes.
Loads the replay buffer and affordance maps zarr files to analyze pixel value ranges.
"""

import numpy as np
import zarr
import argparse
from typing import Dict


def load_replay_buffer_data(replay_buffer_path: str) -> zarr.Group:
    """Load replay buffer data from zarr file."""
    if replay_buffer_path.endswith('.zarr.zip'):
        store = zarr.ZipStore(replay_buffer_path, mode='r')
    else:
        store = zarr.DirectoryStore(replay_buffer_path)
    return zarr.group(store=store)


def load_affordance_data(affordance_path: str) -> np.ndarray:
    """Load affordance maps from zarr file."""
    if affordance_path.endswith('.zarr.zip'):
        with zarr.ZipStore(affordance_path, mode='r') as store:
            root = zarr.group(store=store)
            if 'affordance_maps' in root:
                return root['affordance_maps'][:]
            else:
                raise ValueError("No affordance_maps found in file")
    else:
        root = zarr.group(zarr.DirectoryStore(affordance_path))
        return root['affordance_maps'][:]


def analyze_affordance_ranges(affordance_data: np.ndarray) -> Dict:
    """Analyze value ranges across episodes for affordance maps."""
    print(f"Affordance data shape: {affordance_data.shape}")
    
    n_episodes = 25
    episode_ranges = []
    
    overall_min = float('inf')
    overall_max = float('-inf')
    
    for episode_idx in range(n_episodes):
        episode_data = affordance_data[episode_idx]
        episode_min = np.min(episode_data)
        episode_max = np.max(episode_data)
        episode_mean = np.mean(episode_data)
        episode_std = np.std(episode_data)
        
        episode_ranges.append({
            'episode': episode_idx,
            'min': float(episode_min),
            'max': float(episode_max),
            'mean': float(episode_mean),
            'std': float(episode_std)
        })
        
        overall_min = min(overall_min, episode_min)
        overall_max = max(overall_max, episode_max)
        
        if episode_idx < 3:  # Print first few episodes
            print(f"  Episode {episode_idx}: min={episode_min:.4f}, max={episode_max:.4f}, mean={episode_mean:.4f}")
    
    return {
        'overall_min': float(overall_min),
        'overall_max': float(overall_max),
        'episode_ranges': episode_ranges,
        'shape': affordance_data.shape
    }


def analyze_rgb_ranges(replay_buffer: zarr.Group, camera_key: str = 'camera0_main_rgb') -> Dict:
    """Analyze RGB value ranges across episodes."""
    if camera_key not in replay_buffer.data:
        print(f"No {camera_key} found in replay buffer")
        return {}
    
    rgb_data = replay_buffer.data[camera_key][:]
    print(f"RGB data shape: {rgb_data.shape}")
    
    n_episodes = rgb_data.shape[0]
    episode_ranges = []
    
    overall_min = float('inf')
    overall_max = float('-inf')
    
    for episode_idx in range(n_episodes):
        episode_data = rgb_data[episode_idx]
        episode_min = np.min(episode_data)
        episode_max = np.max(episode_data)
        episode_mean = np.mean(episode_data)
        
        episode_ranges.append({
            'episode': episode_idx,
            'min': float(episode_min),
            'max': float(episode_max),
            'mean': float(episode_mean)
        })
        
        overall_min = min(overall_min, episode_min)
        overall_max = max(overall_max, episode_max)
        
        if episode_idx < 3:  # Print first few episodes
            print(f"  Episode {episode_idx}: min={episode_min:.1f}, max={episode_max:.1f}, mean={episode_mean:.1f}")
    
    return {
        'overall_min': float(overall_min),
        'overall_max': float(overall_max),
        'episode_ranges': episode_ranges,
        'shape': rgb_data.shape
    }


def analyze_depth_ranges(replay_buffer: zarr.Group, camera_key: str = 'camera0_main_depth') -> Dict:
    """Analyze depth value ranges across episodes."""
    if camera_key not in replay_buffer.data:
        print(f"No {camera_key} found in replay buffer")
        return {}
    
    depth_data = replay_buffer.data[camera_key][:]
    print(f"Depth data shape: {depth_data.shape}")
    
    n_episodes = 25
    episode_ranges = []
    
    overall_min = float('inf')
    overall_max = float('-inf')
    
    for episode_idx in range(n_episodes):
        episode_data = depth_data[episode_idx]
        # Handle NaN values
        episode_data = np.nan_to_num(episode_data, nan=0.0, posinf=0.0, neginf=0.0)
        
        episode_min = np.min(episode_data)
        episode_max = np.max(episode_data)
        episode_mean = np.mean(episode_data)
        
        episode_ranges.append({
            'episode': episode_idx,
            'min': float(episode_min),
            'max': float(episode_max),
            'mean': float(episode_mean)
        })
        
        overall_min = min(overall_min, episode_min)
        overall_max = max(overall_max, episode_max)
        
        if episode_idx < 3:  # Print first few episodes
            print(f"  Episode {episode_idx}: min={episode_min:.4f}, max={episode_max:.4f}, mean={episode_mean:.4f}")
    
    return {
        'overall_min': float(overall_min),
        'overall_max': float(overall_max),
        'episode_ranges': episode_ranges,
        'shape': depth_data.shape
    }


def main():
    parser = argparse.ArgumentParser(description="Check value ranges of affordance maps and replay buffer data")
    parser.add_argument("--replay-buffer", required=True, help="Path to replay buffer zarr file")
    parser.add_argument("--affordance", required=True, help="Path to affordance maps zarr file")
    parser.add_argument("--rgb-key", default="camera0_main_rgb", help="RGB observation key name")
    parser.add_argument("--depth-key", default="camera0_main_depth", help="Depth observation key name")
    parser.add_argument("--affordance-key", default="camera0_main_affordance", help="Affordance observation key name")
    
    args = parser.parse_args()
    
    print("=== Value Range Analysis ===")
    print()
    
    # Load and analyze affordance maps
    print("1. Analyzing Affordance Maps...")
    try:
        affordance_data = load_affordance_data(args.affordance)
        affordance_analysis = analyze_affordance_ranges(affordance_data)
        
        print(f"Overall affordance range: [{affordance_analysis['overall_min']:.4f}, {affordance_analysis['overall_max']:.4f}]")
        print()
    except Exception as e:
        print(f"Error loading affordance: {e}")
        affordance_analysis = {}
    
    # Load and analyze replay buffer data
    print("2. Analyzing Replay Buffer Data...")
    try:
        replay_buffer = load_replay_buffer_data(args.replay_buffer)
        
        # # Check RGB
        # rgb_analysis = analyze_rgb_ranges(replay_buffer, args.rgb_key)
        # if rgb_analysis:
        #     print(f"RGB range: [{rgb_analysis['overall_min']:.1f}, {rgb_analysis['overall_max']:.1f}] (0-255 scale)")
        
        # Check Depth
        depth_analysis = analyze_depth_ranges(replay_buffer, args.depth_key)
        if depth_analysis:
            print(f"Depth range: [{depth_analysis['overall_min']:.4f}, {depth_analysis['overall_max']:.4f}] (meters)")
            
        # # Check if affordance already exists in replay buffer
        # if args.affordance_key in replay_buffer.data:
        #     print(f"\n3. Checking existing affordance in replay buffer...")
        #     existing_affordance = replay_buffer.data[args.affordance_key][:]
        #     existing_analysis = analyze_affordance_ranges(existing_affordance)
        #     print(f"Existing affordance range: [{existing_analysis['overall_min']:.4f}, {existing_analysis['overall_max']:.4f}]"
        
        print()
        
    except Exception as e:
        print(f"Error loading replay buffer: {e}")


if __name__ == "__main__":
    # Example usage:
    # python check_affordance_ranges.py --replay-buffer /path/to/replay_buffer.zarr.zip --affordance /path/to/affordance_maps.zarr.zip
    main()
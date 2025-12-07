#!/usr/bin/env python3
"""
Script to inspect keypoint zarr files and verify they contain non-zero keypoint data.
"""

import argparse
import numpy as np
import zarr
import matplotlib.pyplot as plt
import os
import pickle
from pathlib import Path

from umi_day.common import import_umi_source    # noqa: F401
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()


def inspect_keypoint_zarr(zarr_path):
    """Inspect a single keypoint zarr file."""
    print(f"\n=== Inspecting keypoint zarr: {zarr_path} ===")
    
    if not os.path.exists(zarr_path):
        print(f"❌ File does not exist: {zarr_path}")
        return
    
    try:
        # Open zarr file
        keypoint_zarr = zarr.open(str(zarr_path), mode='r')
        
        # List available arrays
        print("Available arrays:", list(keypoint_zarr.keys()))
        
        # Try to load keypoint data
        if 'binary_masks' in keypoint_zarr:
            keypoint_data = keypoint_zarr['binary_masks'][:]
            print(f"📊 Shape: {keypoint_data.shape}")
            print(f"📊 Dtype: {keypoint_data.dtype}")
            print(f"📊 Min value: {keypoint_data.min()}")
            print(f"📊 Max value: {keypoint_data.max()}")
            print(f"📊 Mean value: {keypoint_data.mean():.6f}")
            print(f"📊 Non-zero count: {np.count_nonzero(keypoint_data)}")
            print(f"📊 Total pixels: {keypoint_data.size}")
            
            # Check if there are any non-zero values
            if np.count_nonzero(keypoint_data) == 0:
                print("❌ All values are zero!")
            else:
                print("✅ Found non-zero values!")
                
            return keypoint_data
        else:
            print("❌ 'binary_masks' not found in zarr file")
            print("Available keys:", list(keypoint_zarr.keys()))
            
    except Exception as e:
        print(f"❌ Error reading zarr file: {e}")

def inspect_replay_buffer_keypoints(rb_path):
    """Inspect keypoint data in replay buffer."""
    print(f"\n=== Inspecting replay buffer keypoints: {rb_path} ===")
    
    if not os.path.exists(rb_path):
        print(f"❌ File does not exist: {rb_path}")
        return
    
    try:
        import zarr
        from umi_day.common.replay_buffer import ReplayBuffer
        
        with zarr.ZipStore(rb_path, mode='r') as zip_store:
            replay_buffer = ReplayBuffer.copy_from_store(
                src_store=zip_store,
                store=zarr.MemoryStore()
            )
            
        print("Available datasets:", list(replay_buffer.data.keys()))
        
        # Check for keypoint data
        keypoint_keys = [k for k in replay_buffer.data.keys() if 'keypoint' in k]
        if not keypoint_keys:
            print("❌ No keypoint datasets found")
            return
            
        for key in keypoint_keys:
            data = replay_buffer.data[key][:]
            print(f"\n🔍 Dataset: {key}")
            print(f"   Shape: {data.shape}")
            print(f"   Dtype: {data.dtype}")
            print(f"   Min: {data.min()}")
            print(f"   Max: {data.max()}")
            print(f"   Non-zero count: {np.count_nonzero(data)}")
            print(f"   Total values: {data.size}")
            
            if np.count_nonzero(data) > 0:
                print(f"   ✅ Found {np.count_nonzero(data)} non-zero values")
                
                # Show first few frames with keypoints
                print("   First 5 frames with non-zero values:")
                for i in range(min(5, data.shape[0])):
                    non_zero_count = np.count_nonzero(data[i])
                    if non_zero_count > 0:
                        coords = np.where(data[i] > 0)
                        print(f"     Frame {i}: {non_zero_count} keypoints at {list(zip(coords[0][:3], coords[1][:3]))}...")
            else:
                print("   ❌ All values are zero")
                
        return keypoint_keys
                
    except Exception as e:
        print(f"❌ Error reading replay buffer: {e}")

def inspect_dataset_plan(plan_path):
    """Inspect dataset plan to find keypoint file paths."""
    print(f"\n=== Inspecting dataset plan: {plan_path} ===")
    
    if not os.path.exists(plan_path):
        print(f"❌ File does not exist: {plan_path}")
        return
    
    try:
        with open(plan_path, 'rb') as f:
            plan = pickle.load(f)
        
        print(f"Found {len(plan)} episodes in plan")
        
        for i, episode in enumerate(plan[:3]):  # Check first 3 episodes
            print(f"\n📁 Episode {i}: {episode.get('episode_name', 'unknown')}")
            
            if 'masks' in episode and episode['masks']:
                mask_info = episode['masks'][0]
                print(f"   Mask info:")
                for key, value in mask_info.items():
                    print(f"     {key}: {value}")
                    
                # Check if keypoint_path exists
                if 'keypoint_path' in mask_info:
                    keypoint_path = mask_info['keypoint_path']
                    print(f"   🔍 Keypoint path: {keypoint_path}")
                    
                    # Resolve full path relative to session_dir
                    session_dir = Path(plan_path).parent.parent
                    full_path = session_dir / 'demos' / keypoint_path
                    print(f"   🔍 Full keypoint path: {full_path}")
                    
                    if full_path.exists():
                        print(f"   ✅ Keypoint file exists")
                        # Inspect this keypoint file
                        inspect_keypoint_zarr(full_path)
                    else:
                        print(f"   ❌ Keypoint file does not exist")
                        
    except Exception as e:
        print(f"❌ Error reading dataset plan: {e}")

def visualize_keypoint_frames(keypoint_data, num_frames=5):
    """Visualize keypoint frames to see actual keypoint locations."""
    if keypoint_data is None:
        return
        
    print(f"\n=== Visualizing {min(num_frames, keypoint_data.shape[0])} frames ===")
    
    # Create output directory for visualizations
    os.makedirs("keypoint_inspection", exist_ok=True)
    
    for i in range(min(num_frames, keypoint_data.shape[0])):
        frame = keypoint_data[i]
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show the actual values
        im1 = ax1.imshow(frame.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax1.set_title(f'Frame {i} - Keypoint Mask')
        plt.colorbar(im1, ax=ax1)
        
        # Show highlighted keypoints
        highlighted = np.zeros_like(frame.squeeze())
        highlighted[frame.squeeze() > 0] = 1
        im2 = ax2.imshow(highlighted, cmap='hot')
        ax2.set_title(f'Frame {i} - Keypoint Locations ({np.count_nonzero(highlighted)} keypoints)')
        
        # Add coordinates of keypoints
        if np.count_nonzero(highlighted) > 0:
            coords = np.where(highlighted > 0)
            for j in range(min(5, len(coords[0]))):
                ax2.text(coords[1][j], coords[0][j], f'({coords[0][j]},{coords[1][j]})', 
                        color='white', fontsize=8, ha='center', va='center')
        
        plt.tight_layout()
        plt.savefig(f"keypoint_inspection/frame_{i:03d}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
    print(f"📸 Visualizations saved to keypoint_inspection/")

def main():
    parser = argparse.ArgumentParser(description='Inspect keypoint zarr files')
    parser.add_argument('--zarr', type=str, help='Path to keypoint zarr file')
    parser.add_argument('--replay-buffer', type=str, help='Path to replay buffer zip file')
    parser.add_argument('--plan', type=str, help='Path to dataset plan pickle file')
    parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    
    args = parser.parse_args()
    
    if args.zarr:
        keypoint_data = inspect_keypoint_zarr(args.zarr)
        if args.visualize and keypoint_data is not None:
            visualize_keypoint_frames(keypoint_data)
    
    if args.replay_buffer:
        inspect_replay_buffer_keypoints(args.replay_buffer)
    
    if args.plan:
        inspect_dataset_plan(args.plan)
    
    if not any([args.zarr, args.replay_buffer, args.plan]):
        print("Please provide at least one of: --zarr, --replay-buffer, --plan")
        print("\nExamples:")
        print("  python inspect_keypoint_zarr.py --zarr /path/to/keypoints.zarr --visualize")
        print("  python inspect_keypoint_zarr.py --replay-buffer /path/to/replay_buffer.zarr.zip")
        print("  python inspect_keypoint_zarr.py --plan /path/to/dataset_plan.pkl")

if __name__ == "__main__":
    main()
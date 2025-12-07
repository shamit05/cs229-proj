#!/usr/bin/env python3
"""
Batch processing script for demonstration videos.
Processes all demonstration folders in /store/real/datasets/huy_jack_ryan/2025-07-28
and saves results to /local/real/jgoler/processed_demonstrations
"""

import os
import sys
import glob
import shutil
from pathlib import Path

def find_demonstration_folders(base_path: str) -> list:
    """Find all folders ending with 'demonstration' in the base path."""
    demonstration_folders = []
    
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path) and item.endswith('_demonstration'):
            demonstration_folders.append(item)
    
    return sorted(demonstration_folders)

def find_right_rgb_video(demo_folder_path: str) -> str:
    """Find the right_rgb.mp4 video in the demonstration folder."""
    video_path = os.path.join(demo_folder_path, 'right_rgb.mp4')
    if os.path.exists(video_path):
        return video_path
    else:
        raise FileNotFoundError(f"right_rgb.mp4 not found in {demo_folder_path}")

def find_gripper_files(demo_folder_name: str, demo_folder_path: str) -> tuple:
    """Find gripper_closed_frames.txt and gripper_widths.pkl files."""
    # Look for gripper_closed_frames.txt in DEMONSTRATION-OUTPUTS
    gripper_closed_frames_file = f"/local/real/jgoler/DEMONSTRATION-OUTPUTS/2025-07-28/{demo_folder_name}/gripper_closed_frames.txt"
    if not os.path.exists(gripper_closed_frames_file):
        # Create an empty file if it doesn't exist
        print(f"Creating empty gripper_closed_frames.txt for {demo_folder_name}")
        os.makedirs(os.path.dirname(gripper_closed_frames_file), exist_ok=True)
        with open(gripper_closed_frames_file, 'w') as f:
            f.write("")  # Empty file
    
    # Look for gripper_widths.pkl in DEMONSTRATION-OUTPUTS
    gripper_widths_pkl = f"/local/real/jgoler/DEMONSTRATION-OUTPUTS/2025-07-28/{demo_folder_name}/gripper_widths.pkl"
    if not os.path.exists(gripper_widths_pkl):
        # Create a dummy gripper_widths.pkl with default values
        print(f"Creating dummy gripper_widths.pkl for {demo_folder_name}")
        os.makedirs(os.path.dirname(gripper_widths_pkl), exist_ok=True)
        import pickle
        import numpy as np
        # Create a dummy list of gripper widths (assuming 30fps, 10 seconds = 300 frames)
        dummy_widths = [0.08] * 300  # 8cm default width
        with open(gripper_widths_pkl, 'wb') as f:
            pickle.dump(dummy_widths, f)
    
    return gripper_closed_frames_file, gripper_widths_pkl

def process_demonstration(demo_folder_name: str, base_path: str, output_base_path: str) -> bool:
    """Process a single demonstration folder."""
    print(f"\n{'='*80}")
    print(f"Processing: {demo_folder_name}")
    print(f"{'='*80}")
    
    try:
        # Set up paths
        demo_folder_path = os.path.join(base_path, demo_folder_name)
        output_folder_path = os.path.join(output_base_path, demo_folder_name)
        
        # Create output folder
        os.makedirs(output_folder_path, exist_ok=True)
        
        # Find required files
        video_path = find_right_rgb_video(demo_folder_path)
        gripper_closed_frames_file, gripper_widths_pkl = find_gripper_files(demo_folder_name, demo_folder_path)
        
        print(f"Video: {video_path}")
        print(f"Gripper closed frames: {gripper_closed_frames_file}")
        print(f"Gripper widths: {gripper_widths_pkl}")
        print(f"Output folder: {output_folder_path}")
        
        # Process the demonstration
        print("Starting processing...")
        
        # Import and run the processing
        from inference_server import process_demonstration
        
        # Process the video
        process_demonstration(
            video_path=video_path,
            gripper_closed_frames_file=gripper_closed_frames_file,
            gripper_widths_pkl_path=gripper_widths_pkl,
            output_dir=output_folder_path
        )
        
        print(f"Processing completed successfully for {demo_folder_name}")
        return True
            
    except Exception as e:
        print(f"Error processing {demo_folder_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main batch processing function."""
    base_path = "/store/real/datasets/huy_jack_ryan/2025-07-28"
    output_base_path = "/local/real/jgoler/processed_demonstrations"
    
    print(f"Looking for demonstration folders in: {base_path}")
    print(f"Output will be saved to: {output_base_path}")
    
    # Find all demonstration folders
    demonstration_folders = find_demonstration_folders(base_path)
    print(f"Found {len(demonstration_folders)} demonstration folders")
    
    if not demonstration_folders:
        print("No demonstration folders found!")
        return
    
    # Process each demonstration
    successful = 0
    failed = 0
    
    for i, demo_folder in enumerate(demonstration_folders, 1):
        print(f"\nProgress: {i}/{len(demonstration_folders)}")
        
        if process_demonstration(demo_folder, base_path, output_base_path):
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*80}")
    print(f"Batch processing completed!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total: {len(demonstration_folders)}")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()

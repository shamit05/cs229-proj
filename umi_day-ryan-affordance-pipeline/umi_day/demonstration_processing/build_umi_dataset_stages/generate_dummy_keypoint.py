#!/usr/bin/env python3
"""
Generate a dummy keypoint mask video for testing.
Creates 465 frames of 1920x1440 binary masks with a 40x40 white square in the center.
Saves as .zarr file with chunk size of 1 frame.

Usage:
    python generate_dummy_keypoint.py
"""

import numpy as np
import zarr
from pathlib import Path

def generate_dummy_keypoint_mask(
    output_path: str = "dummy_keypoint.zarr",
    num_frames: int = 465,
    width: int = 1920,
    height: int = 1440,
    square_size: int = 40
) -> None:
    """
    Generate dummy keypoint mask video with white square in center.
    
    Args:
        output_path: Path to save the .zarr file
        num_frames: Number of frames to generate
        width: Frame width in pixels
        height: Frame height in pixels
        square_size: Size of white square in pixels
    """
    
    # Calculate center position for the square
    center_x = width // 2
    center_y = height // 2
    
    # Calculate square boundaries
    x_start = center_x - square_size // 2
    x_end = center_x + square_size // 2
    y_start = center_y - square_size // 2
    y_end = center_y + square_size // 2
    
    print(f"Generating {num_frames} frames of {width}x{height} binary masks...")
    print(f"White square: {square_size}x{square_size} at center ({center_x}, {center_y})")
    
    # Create zarr store with chunk size of 1 frame
    store = zarr.open(output_path, mode='w')
    
    # Create dataset with proper dimensions (T, H, W, 1) for keypoint format
    keypoint_data = store.create_dataset(
        'keypoint_maps',
        shape=(num_frames, height, width, 1),
        chunks=(1, height, width, 1),
        dtype=np.uint8,
        compressor=None  # No compression for testing
    )
    
    # Generate each frame
    for frame_idx in range(num_frames):
        # Create black background (all zeros)
        frame = np.zeros((height, width, 1), dtype=np.uint8)
        
        # Add white square in center
        frame[y_start:y_end, x_start:x_end, 0] = 1
        
        # Store the frame
        keypoint_data[frame_idx] = frame
        
        if frame_idx % 50 == 0:
            print(f"Generated frame {frame_idx + 1}/{num_frames}")
    
    print(f"✓ Successfully saved dummy keypoint mask to: {output_path}")
    print(f"  Shape: {keypoint_data.shape}")
    print(f"  Chunks: {keypoint_data.chunks}")
    
    # Verify the data
    print(f"  Sample frame 0 min/max: {keypoint_data[0].min()}/{keypoint_data[0].max()}")
    print(f"  Center pixel value: {keypoint_data[0, center_y, center_x, 0]}")

if __name__ == "__main__":
    output_file = "dummy_keypoint.zarr"
    
    # Generate the dummy keypoint mask
    generate_dummy_keypoint_mask(
        output_path=output_file,
        num_frames=465,
        width=1920,
        height=1440,
        square_size=40
    )
    
    # Quick verification
    print("\n" + "="*50)
    print("VERIFICATION")
    print("="*50)
    
    # Open and verify the generated file
    z = zarr.open(output_file, mode='r')
    data = z['keypoint_maps']
    
    print(f"Dataset shape: {data.shape}")
    print(f"Dataset dtype: {data.dtype}")
    print(f"First frame shape: {data[0].shape}")
    print(f"First frame unique values: {np.unique(data[0])}")
    
    # Check center pixel
    center_x, center_y = 1920//2, 1440//2
    print(f"Center pixel ({center_x}, {center_y}): {data[0, center_y, center_x, 0]}")
    
    # Check square boundaries
    half_square = 40//2
    print(f"Top-left corner: {data[0, center_y-half_square, center_x-half_square, 0]}")
    print(f"Bottom-right corner: {data[0, center_y+half_square-1, center_x+half_square-1, 0]}")
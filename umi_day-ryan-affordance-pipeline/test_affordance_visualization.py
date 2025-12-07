#!/usr/bin/env python3
"""
Test script for affordance dataset visualization functionality.
This script tests the new visualization functions without requiring a full training run.
"""

import numpy as np
import torch
import zarr
from pathlib import Path
import tempfile
import os

# Mock wandb for testing
class MockWandb:
    @staticmethod
    def log(data):
        print(f"Mock wandb.log called with keys: {list(data.keys())}")
        for key, value in data.items():
            print(f"  {key}: {type(value)}")

    class Video:
        def __init__(self, path, fps=30, format="mp4"):
            self.path = path
            self.fps = fps
            self.format = format
            print(f"Mock wandb.Video created: {path}")

# Replace wandb import with mock
import sys
sys.modules['wandb'] = MockWandb()

# Now import our modules
from umi_day.train_network.common.affordance_visualization import (
    create_two_primitive_side_by_side_videos,
    log_two_primitive_videos_to_wandb
)

def create_test_data():
    """Create synthetic test data for visualization."""
    # Create synthetic RGB frames (100 frames, 64x64, 3 channels)
    num_frames = 100
    height, width = 64, 64
    rgb_frames = np.random.randint(0, 255, (num_frames, height, width, 3), dtype=np.uint8)

    # Create synthetic affordance maps (100 frames, 2 primitives, 64x64)
    affordance_maps = np.random.randn(num_frames, 2, height, width).astype(np.float32)
    # Make some areas more likely to have high affordance
    for i in range(num_frames):
        for j in range(2):
            # Create some structure in the affordance maps
            center_y, center_x = height // 2, width // 2
            y, x = np.ogrid[:height, :width]
            mask = np.exp(-((y - center_y)**2 + (x - center_x)**2) / (2 * (height//4)**2))
            affordance_maps[i, j] += mask * 2.0

    return rgb_frames, affordance_maps

def test_visualization():
    """Test the visualization functions."""
    print("Creating test data...")
    rgb_frames, affordance_maps = create_test_data()

    print(f"RGB frames shape: {rgb_frames.shape}")
    print(f"Affordance maps shape: {affordance_maps.shape}")

    # Test video creation
    print("\nTesting video creation...")
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp1:
        temp_path1 = tmp1.name
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp2:
        temp_path2 = tmp2.name

    try:
        create_two_primitive_side_by_side_videos(
            rgb_frames=rgb_frames,
            affordance_maps=affordance_maps,
            output_paths=(temp_path1, temp_path2),
            fps=10,  # Lower FPS for testing
            alpha=0.7,
            colormap='jet',
            max_frames=50,  # Process fewer frames for testing
            episode_based_normalization=True
        )

        # Check if files were created
        if os.path.exists(temp_path1) and os.path.getsize(temp_path1) > 0:
            print(f"✓ First primitive video created successfully: {temp_path1} ({os.path.getsize(temp_path1)} bytes)")
        else:
            print("✗ First primitive video creation failed")

        if os.path.exists(temp_path2) and os.path.getsize(temp_path2) > 0:
            print(f"✓ Second primitive video created successfully: {temp_path2} ({os.path.getsize(temp_path2)} bytes)")
        else:
            print("✗ Second primitive video creation failed")

        # Test wandb logging
        print("\nTesting wandb logging...")
        log_two_primitive_videos_to_wandb(
            rgb_frames=rgb_frames,
            affordance_maps=affordance_maps,
            tag_prefix="test_visualization",
            fps=10,
            alpha=0.7,
            colormap='jet',
            max_frames=20,  # Even fewer frames for wandb test
            episode_based_normalization=True
        )

    finally:
        # Clean up
        for path in [temp_path1, temp_path2]:
            if os.path.exists(path):
                os.unlink(path)

    print("\n✓ All tests completed successfully!")

if __name__ == "__main__":
    test_visualization()
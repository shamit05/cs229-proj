#!/usr/bin/env python3
"""
Test script to verify the visualization integration works correctly.
"""

import sys
import os
sys.path.append('/home/ryanzhang/projects/umi_day')

def test_imports():
    """Test that all imports work correctly."""
    print("Testing imports...")

    try:
        from umi_day.train_network.common.affordance_visualization import (
            create_affordance_overlay,
            create_multi_primitive_grid_overlay,
            create_multi_primitive_video_grid,
            create_validation_visualization_grid,
            save_validation_visualizations_extended
        )
        print("✅ All visualization imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality with synthetic data."""
    print("\nTesting basic functionality...")

    try:
        import numpy as np
        import torch

        from umi_day.train_network.common.affordance_visualization import (
            create_affordance_overlay,
            create_multi_primitive_grid_overlay
        )

        # Create synthetic data
        height, width = 120, 160
        num_primitives = 3

        # Synthetic RGB frame
        rgb_frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

        # Synthetic affordance maps
        affordance_maps = np.zeros((num_primitives, height, width), dtype=np.float32)
        for p in range(num_primitives):
            # Create simple rectangular regions
            h_start, w_start = 20 + p*20, 20 + p*30
            h_end, w_end = h_start + 40, w_start + 60
            affordance_maps[p, h_start:h_end, w_start:w_end] = 1.0

        # Test single overlay
        overlay = create_affordance_overlay(
            rgb_frame=rgb_frame.astype(np.float32) / 255.0,
            affordance_map=affordance_maps[0],
            alpha=0.7,
            colormap='jet'
        )

        print(f"✅ Single overlay created: shape={overlay.shape}")

        # Test multi-primitive grid overlay
        grid_overlay = create_multi_primitive_grid_overlay(
            rgb_frame=rgb_frame.astype(np.float32) / 255.0,
            affordance_maps=affordance_maps,
            alpha=0.7,
            colormap='jet'
        )

        print(f"✅ Grid overlay created: shape={grid_overlay.shape}")
        return True

    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        return False

def test_integration_with_training():
    """Test integration with training visualization."""
    print("\nTesting integration with training visualization...")

    try:
        import torch
        import numpy as np

        from umi_day.train_network.common.affordance_visualization import (
            create_validation_visualization_grid
        )

        # Create synthetic training data
        batch_size = 2
        num_primitives = 3
        height, width = 120, 160

        # Synthetic input (RGB current + RGB goal)
        inputs = torch.randn(batch_size, 6, height, width)

        # Synthetic targets and predictions
        targets = torch.zeros(batch_size, num_primitives, height, width)
        predictions = torch.randn(batch_size, num_primitives, height, width)

        # Add some structure to targets
        for b in range(batch_size):
            for p in range(num_primitives):
                # Create simple rectangular regions
                h_start, w_start = 20 + p*20, 20 + p*30
                h_end, w_end = h_start + 40, w_start + 60
                targets[b, p, h_start:h_end, w_start:w_end] = 1.0

        # Create validation visualization
        fig = create_validation_visualization_grid(
            inputs=inputs,
            targets=targets,
            predictions=predictions,
            epoch=5,
            num_primitives=num_primitives,
            num_samples=batch_size,
            include_overlays=True,
            overlay_alpha=0.7
        )

        print(f"✅ Validation visualization grid created: {type(fig)}")

        # Save to test file
        output_path = "test_validation_visualization.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        import matplotlib.pyplot as plt
        plt.close(fig)

        print(f"✅ Validation visualization saved to: {output_path}")
        return True

    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=== Visualization Integration Test ===")
    print()

    success = True

    # Test 1: Imports
    success &= test_imports()

    # Test 2: Basic functionality
    success &= test_basic_functionality()

    # Test 3: Integration with training
    success &= test_integration_with_training()

    print()
    if success:
        print("✅ All tests passed! Visualization integration is working correctly.")
        print("\nThe following files should have been created:")
        print("  - test_validation_visualization.png")
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
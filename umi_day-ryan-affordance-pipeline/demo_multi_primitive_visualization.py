#!/usr/bin/env python3
"""
Demonstration script for multi-primitive affordance visualization.

This script shows how to use the new shared visualization module to create
various types of visualizations for multi-primitive affordance maps.
"""

import numpy as np
import torch
import zarr
from pathlib import Path
import matplotlib.pyplot as plt

from umi_day.train_network.common.affordance_visualization import (
    create_multi_primitive_video_grid,
    create_affordance_video_comparison,
    create_validation_visualization_grid
)


def create_demo_data():
    """Create synthetic demo data for visualization."""
    # Create synthetic RGB frames (10 frames, 240x320, 3 channels)
    num_frames = 10
    height, width = 240, 320
    num_primitives = 4

    # Synthetic RGB frames with some variation
    rgb_frames = np.random.randint(0, 255, (num_frames, height, width, 3), dtype=np.uint8)

    # Add some structure to make it look more like real video
    for t in range(num_frames):
        # Add a moving circle
        center_x = int(width * (0.2 + 0.6 * t / num_frames))
        center_y = int(height * 0.5)
        radius = 30

        y, x = np.ogrid[:height, :width]
        mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
        rgb_frames[t][mask] = [255, 100, 100]  # Red circle

    # Synthetic affordance maps - different patterns for each primitive
    affordance_maps = np.zeros((num_frames, num_primitives, height, width), dtype=np.float32)

    for primitive_idx in range(num_primitives):
        for t in range(num_frames):
            # Different spatial patterns for each primitive
            if primitive_idx == 0:  # Gaussian blob
                y, x = np.ogrid[:height, :width]
                center_x = int(width * (0.3 + 0.4 * t / num_frames))
                center_y = int(height * 0.4)
                affordance_maps[t, primitive_idx] = np.exp(-((x - center_x)**2 + (y - center_y)**2) / (2 * 40**2))

            elif primitive_idx == 1:  # Horizontal stripe
                stripe_height = height // 4
                start_y = int(height * (0.2 + 0.3 * t / num_frames))
                affordance_maps[t, primitive_idx, start_y:start_y+stripe_height, :] = 1.0

            elif primitive_idx == 2:  # Vertical stripe
                stripe_width = width // 4
                start_x = int(width * (0.2 + 0.3 * t / num_frames))
                affordance_maps[t, primitive_idx, :, start_x:start_x+stripe_width] = 1.0

            elif primitive_idx == 3:  # Corner hotspot
                corner_size = 60
                start_x = int(width * (0.7 - 0.2 * t / num_frames))
                start_y = int(height * 0.1)
                affordance_maps[t, primitive_idx, start_y:start_y+corner_size, start_x:start_x+corner_size] = 1.0

    return rgb_frames, affordance_maps


def demo_multi_primitive_grid():
    """Demonstrate multi-primitive grid visualization."""
    print("Creating demo data...")
    rgb_frames, affordance_maps = create_demo_data()

    print(f"RGB frames shape: {rgb_frames.shape}")
    print(f"Affordance maps shape: {affordance_maps.shape}")

    # Create grid visualization video
    output_path = "demo_multi_primitive_grid.mp4"
    print(f"Creating multi-primitive grid video: {output_path}")

    create_multi_primitive_video_grid(
        rgb_frames=rgb_frames,
        affordance_maps=affordance_maps,
        output_path=output_path,
        fps=5,  # Slow FPS for demo
        alpha=0.7,
        colormap='jet',
        grid_size=None,  # Auto-calculate
        episode_based_normalization=True
    )

    print(f"Grid video saved to: {output_path}")


def demo_comparison_video():
    """Demonstrate side-by-side comparison video."""
    print("Creating comparison video...")
    rgb_frames, affordance_maps = create_demo_data()

    output_path = "demo_comparison.mp4"
    print(f"Creating comparison video: {output_path}")

    create_affordance_video_comparison(
        rgb_frames=rgb_frames,
        affordance_maps=affordance_maps,
        output_path=output_path,
        fps=5,
        alpha=0.7,
        colormap='jet',
        include_side_by_side=True
    )

    print(f"Comparison video saved to: {output_path}")


def demo_validation_visualization():
    """Demonstrate validation visualization grid."""
    print("Creating validation visualization...")

    # Create synthetic validation data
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

    # Create visualization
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

    output_path = "demo_validation_visualization.png"
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"Validation visualization saved to: {output_path}")


def main():
    """Run all demonstrations."""
    print("=== Multi-Primitive Affordance Visualization Demo ===")
    print()

    try:
        # Demo 1: Multi-primitive grid video
        print("1. Multi-primitive Grid Video Demo")
        demo_multi_primitive_grid()
        print()

        # Demo 2: Comparison video
        print("2. Side-by-side Comparison Video Demo")
        demo_comparison_video()
        print()

        # Demo 3: Validation visualization
        print("3. Validation Visualization Grid Demo")
        demo_validation_visualization()
        print()

        print("=== All demos completed successfully! ===")
        print("Generated files:")
        print("  - demo_multi_primitive_grid.mp4")
        print("  - demo_comparison.mp4")
        print("  - demo_validation_visualization.png")

    except Exception as e:
        print(f"Error running demos: {e}")
        raise


if __name__ == "__main__":
    main()
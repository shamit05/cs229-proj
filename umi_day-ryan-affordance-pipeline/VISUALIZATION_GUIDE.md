# Multi-Primitive Affordance Visualization Guide

This guide explains the new visualization capabilities for multi-primitive affordance maps that have been consolidated into a shared module.

## Overview

The visualization code has been refactored to consolidate common functionality between `train_multi_primitive_affordance.py` and `visualize_affordance_maps.py`. The new shared module `affordance_visualization.py` provides:

1. **Multi-primitive grid visualization** - Shows affordance overlays for each primitive in a grid layout
2. **Side-by-side comparison videos** - RGB frames alongside grid overlays
3. **Enhanced validation visualizations** - Training visualizations with optional RGB overlays
4. **Flexible overlay creation** - Single affordance map overlays with customizable parameters

## Shared Visualization Module

The core functionality is now in `umi_day/train_network/common/affordance_visualization.py`.

### Key Functions

#### `create_multi_primitive_video_grid()`
Creates a video showing affordance overlays for each primitive arranged in a grid.

```python
create_multi_primitive_video_grid(
    rgb_frames=rgb_frames,           # (T, H, W, 3) or (T, C, H, W)
    affordance_maps=affordance_maps, # (T, num_primitives, H, W)
    output_path="output.mp4",
    fps=30,
    alpha=0.7,                       # Overlay transparency
    colormap='jet',
    grid_size=None,                  # Auto-calculate if None
    episode_based_normalization=True # Normalize per frame or globally
)
```

#### `create_validation_visualization_grid()`
Creates a comprehensive grid visualization for training validation.

```python
fig = create_validation_visualization_grid(
    inputs=inputs,                   # (B, C, H, W) - current + goal RGB
    targets=targets,                 # (B, num_primitives, H, W)
    predictions=predictions,         # (B, num_primitives, H, W)
    epoch=epoch,
    num_primitives=num_primitives,
    num_samples=4,
    include_overlays=True,           # Include RGB overlays
    overlay_alpha=0.7
)
```

#### `create_affordance_overlay()`
Creates a single affordance overlay on an RGB frame.

```python
overlay = create_affordance_overlay(
    rgb_frame=rgb_frame,             # (H, W, 3) or (H, W)
    affordance_map=affordance_map,   # (H, W)
    alpha=0.7,
    colormap='jet',
    normalize=True,
    global_min=None,                 # Optional normalization bounds
    global_max=None
)
```

## Updated Scripts

### visualize_affordance_maps.py

The visualization script now automatically detects multi-primitive affordance maps and creates grid layouts:

```bash
# Basic usage (auto-detects multi-primitive and uses grid layout)
python visualize_affordance_maps.py \
    --affordance_maps affordance_maps.zarr \
    --replay_buffer replay_buffer.zarr \
    --output visualization.mp4

# Custom grid layout
python visualize_affordance_maps.py \
    --affordance_maps affordance_maps.zarr \
    --replay_buffer replay_buffer.zarr \
    --output visualization.mp4 \
    --grid_rows 2 \
    --grid_cols 2

# Single primitive mode (use first primitive only)
python visualize_affordance_maps.py \
    --affordance_maps affordance_maps.zarr \
    --replay_buffer replay_buffer.zarr \
    --output visualization.mp4 \
    --single_primitive
```

### train_multi_primitive_affordance.py

The training script now uses the shared visualization module for validation visualizations, providing enhanced visualizations with optional RGB overlays.

## Grid Layout

For multi-primitive affordance maps, the grid layout is automatically calculated as a square-ish arrangement:

- 2 primitives: 1×2 grid
- 3 primitives: 1×3 grid
- 4 primitives: 2×2 grid
- 5-6 primitives: 2×3 grid
- 7-9 primitives: 3×3 grid

You can specify custom grid dimensions using `--grid_rows` and `--grid_cols`.

## Examples

### Creating Multi-Primitive Grid Video

```python
from umi_day.train_network.common.affordance_visualization import create_multi_primitive_video_grid

# Load your data
rgb_frames = ...  # Shape: (T, H, W, 3)
affordance_maps = ...  # Shape: (T, num_primitives, H, W)

# Create grid video
create_multi_primitive_video_grid(
    rgb_frames=rgb_frames,
    affordance_maps=affordance_maps,
    output_path="multi_primitive_grid.mp4",
    fps=30,
    alpha=0.7,
    episode_based_normalization=True
)
```

### Creating Validation Visualization

```python
from umi_day.train_network.common.affordance_visualization import create_validation_visualization_grid

# During training validation
fig = create_validation_visualization_grid(
    inputs=validation_inputs,      # (B, 6, H, W) - current + goal RGB
    targets=validation_targets,    # (B, num_primitives, H, W)
    predictions=model_predictions, # (B, num_primitives, H, W)
    epoch=current_epoch,
    num_primitives=num_primitives,
    include_overlays=True
)

# Save or display
fig.savefig("validation_epoch_10.png", dpi=150, bbox_inches='tight')
plt.close(fig)
```

## Demo Script

Run the demonstration script to see all visualization capabilities:

```bash
python demo_multi_primitive_visualization.py
```

This will create:
- `demo_multi_primitive_grid.mp4` - Grid layout video
- `demo_comparison.mp4` - Side-by-side comparison
- `demo_validation_visualization.png` - Validation grid

## Benefits

1. **Code Reuse**: Common visualization logic is now shared between scripts
2. **Consistency**: Same overlay algorithms and color mappings across all visualizations
3. **Flexibility**: Easy to create new visualization types using the shared functions
4. **Multi-Primitive Support**: Automatic grid layouts for any number of primitives
5. **Enhanced Training Visualizations**: RGB overlays in validation visualizations

## Migration Notes

- Existing single-primitive workflows continue to work unchanged
- Multi-primitive data automatically uses grid layout by default
- Use `--single_primitive` flag to force single-primitive behavior
- The shared module maintains backward compatibility with existing visualization code
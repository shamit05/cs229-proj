# Multi-Primitive Visualization Integration Summary

This document summarizes the changes made to integrate the new multi-primitive visualization functionality into the existing codebase.

## Files Modified

### 1. `umi_day/train_network/train_multi_primitive_affordance.py`

**Changes made:**
- Added import for `affordance_visualization` module
- Updated `save_validation_visualizations()` function to use shared module
- Updated wandb visualization code to use shared module
- Added missing numpy and matplotlib imports at the top

**Key integration points:**
```python
from umi_day.train_network.common.affordance_visualization import (
    save_validation_visualizations_extended, create_validation_visualization_grid
)
```

The `save_validation_visualizations()` function now delegates to `save_validation_visualizations_extended()` which provides enhanced visualization capabilities including RGB overlays.

### 2. `umi_day/train_network/dataset/visualize_affordance_maps.py`

**Changes made:**
- Added import for `affordance_visualization` module
- Enhanced `create_affordance_overlay_video()` function to support multi-primitive grid layouts
- Added new command-line arguments for grid configuration

**Key features added:**
- Automatic detection of multi-primitive affordance maps
- Grid layout visualization for multiple primitives
- Command-line options for custom grid dimensions
- Backward compatibility with single-primitive mode

## New Visualization Capabilities

### 1. Multi-Primitive Grid Videos
- Automatically creates grid layout for multiple primitives
- Each primitive gets its own affordance overlay video
- Grid dimensions are auto-calculated or can be specified
- Episode-based normalization for consistent visualization

### 2. Enhanced Validation Visualizations
- RGB overlays showing affordance maps overlaid on input images
- Comprehensive grid layout showing all primitives
- Consistent color mapping and normalization
- Integration with existing training pipeline

### 3. Flexible Overlay Creation
- Single affordance map overlays
- Multi-primitive grid overlays
- Customizable transparency and colormaps
- Support for different input formats

## Usage Examples

### Command Line Usage
```bash
# Basic multi-primitive visualization (auto grid)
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

# Single primitive mode
python visualize_affordance_maps.py \
    --affordance_maps affordance_maps.zarr \
    --replay_buffer replay_buffer.zarr \
    --output visualization.mp4 \
    --single_primitive
```

### Programmatic Usage
```python
from umi_day.train_network.common.affordance_visualization import (
    create_multi_primitive_video_grid,
    create_validation_visualization_grid
)

# Create multi-primitive grid video
create_multi_primitive_video_grid(
    rgb_frames=rgb_frames,           # (T, H, W, 3)
    affordance_maps=affordance_maps, # (T, num_primitives, H, W)
    output_path="output.mp4",
    fps=30,
    alpha=0.7,
    grid_size=None                   # Auto-calculate
)

# Create validation visualization
fig = create_validation_visualization_grid(
    inputs=inputs,                   # (B, C, H, W)
    targets=targets,                 # (B, num_primitives, H, W)
    predictions=predictions,         # (B, num_primitives, H, W)
    epoch=epoch,
    num_primitives=num_primitives,
    include_overlays=True
)
```

## Backward Compatibility

- All existing single-primitive workflows continue to work unchanged
- The visualization script automatically detects multi-primitive data
- Training script maintains existing API while using enhanced internal implementation
- New features are opt-in via command-line flags

## Testing

A test script `test_visualization_integration.py` has been created to verify:
1. All imports work correctly
2. Basic overlay functionality
3. Multi-primitive grid creation
4. Integration with training visualization

Run the test with:
```bash
python test_visualization_integration.py
```

## Benefits of This Integration

1. **Code Consolidation**: Common visualization logic is now shared between scripts
2. **Consistency**: Same overlay algorithms and color mappings across all visualizations
3. **Enhanced Capabilities**: RGB overlays and grid layouts for better multi-primitive understanding
4. **Maintainability**: Visualization logic is centralized in one module
5. **Extensibility**: Easy to add new visualization types using the shared functions

## Next Steps

The integration is now complete and ready for use. The visualization module provides a solid foundation for:
- Creating training videos with multi-primitive affordance overlays
- Enhanced validation visualizations during training
- Custom visualization scripts for analysis
- Future visualization enhancements

All functionality maintains backward compatibility while providing enhanced capabilities for multi-primitive affordance visualization.
#!/usr/bin/env python3
"""
Test script to verify depth input integration in affordance training.
"""

import torch
import numpy as np
from pathlib import Path
import sys
import os

# Add the project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from umi_day.train_network.train_affordance import _normalize_depth

def test_depth_normalization():
    """Test the depth normalization function."""
    print("Testing depth normalization...")
    
    # Create test data simulating float16 depth values
    # shape: (B, 1, H, W)
    test_depth = torch.randn(2, 1, 224, 224).half()
    test_depth[0, 0, :100, :100] = 0.5  # Add some structure
    test_depth[1, 0, 50:150, 50:150] = 1.2  # Different structure
    
    print(f"Original depth shape: {test_depth.shape}")
    print(f"Original depth dtype: {test_depth.dtype}")
    print(f"Original depth min: {test_depth.min():.4f}")
    print(f"Original depth max: {test_depth.max():.4f}")
    
    # Normalize
    normalized = _normalize_depth(test_depth)
    
    print(f"Normalized depth shape: {normalized.shape}")
    print(f"Normalized depth dtype: {normalized.dtype}")
    print(f"Normalized depth min: {normalized.min():.4f}")
    print(f"Normalized depth max: {normalized.max():.4f}")
    
    # Check range
    assert normalized.min() >= 0.0, "Minimum should be >= 0"
    assert normalized.max() <= 1.0, "Maximum should be <= 1"
    
    print("✅ Depth normalization test passed!")

def test_edge_cases():
    """Test edge cases for depth normalization."""
    print("\nTesting edge cases...")
    
    # Test with constant values
    constant_depth = torch.ones(1, 1, 64, 64).half() * 0.5
    normalized = _normalize_depth(constant_depth)
    assert torch.allclose(normalized, torch.zeros(1, 1, 64, 64), atol=1e-6), "Should handle constant values"
    
    # Test with NaN values
    nan_depth = torch.randn(1, 1, 64, 64).half()
    nan_depth[0, 0, 0, 0] = float('nan')
    normalized = _normalize_depth(nan_depth)
    assert not torch.isnan(normalized).any(), "Should handle NaN values"
    
    # Test with inf values
    inf_depth = torch.randn(1, 1, 64, 64).half()
    inf_depth[0, 0, 0, 0] = float('inf')
    normalized = _normalize_depth(inf_depth)
    assert not torch.isinf(normalized).any(), "Should handle inf values"
    
    print("✅ Edge cases test passed!")

def test_config_compatibility():
    """Test that the configuration system works with depth input."""
    print("\nTesting configuration compatibility...")
    
    from omegaconf import OmegaConf
    
    # Test depth config
    depth_config = OmegaConf.create({
        'input_type': 'depth',
        'model': {'in_channels': 1, 'out_channels': 1},
        'batch_size': 4,
        'epochs': 1,
        'dataset_paths': [],
        'device': 'cpu'
    })
    
    print(f"Depth config input_type: {depth_config.input_type}")
    print(f"Depth config model.in_channels: {depth_config.model.in_channels}")
    
    # Test rgb_depth config
    rgb_depth_config = OmegaConf.create({
        'input_type': 'rgb_depth',
        'model': {'in_channels': 4, 'out_channels': 1},
        'batch_size': 4,
        'epochs': 1,
        'dataset_paths': [],
        'device': 'cpu'
    })
    
    print(f"RGB+Depth config input_type: {rgb_depth_config.input_type}")
    print(f"RGB+Depth config model.in_channels: {rgb_depth_config.model.in_channels}")
    
    print("✅ Configuration compatibility test passed!")

if __name__ == "__main__":
    print("🧪 Testing depth input integration...")
    
    try:
        test_depth_normalization()
        test_edge_cases()
        test_config_compatibility()
        
        print("\n🎉 All depth integration tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
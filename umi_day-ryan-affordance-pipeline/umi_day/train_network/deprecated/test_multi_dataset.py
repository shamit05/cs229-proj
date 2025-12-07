#!/usr/bin/env python3
"""
Test script to verify the multi-dataset functionality works correctly.
"""

import os
import numpy as np
from omegaconf import OmegaConf

# Add the train_affordance module to the path
import sys
sys.path.append('/home/ryanzhang/projects/umi_day/umi_day/train_network')

from train_affordance import AffordanceDataset

def test_multi_dataset():
    """Test the multi-dataset functionality."""
    
    # Create a test configuration with multiple datasets
    config_dict = {
        'dataset_paths': [
            '/home/jgoler/2025-06-25/session1/replay_buffer_session1.zarr.zip',
            # Add more paths here for testing
        ],
        'input_type': 'rgb',
        'validation_ratio': 0.1,
        'repeat': 1
    }
    
    cfg = OmegaConf.create(config_dict)
    
    try:
        # Test training dataset
        print("Testing training dataset...")
        train_dataset = AffordanceDataset(cfg, validation=False)
        print(f"Training dataset size: {len(train_dataset)}")
        
        # Test validation dataset
        print("Testing validation dataset...")
        val_dataset = AffordanceDataset(cfg, validation=True)
        print(f"Validation dataset size: {len(val_dataset)}")
        
        # Test data loading
        if len(train_dataset) > 0:
            print("Testing data loading...")
            sample_input, sample_target = train_dataset[0]
            print(f"Sample input shape: {sample_input.shape}")
            print(f"Sample target shape: {sample_target.shape}")
            
        # Test legacy single dataset support
        print("Testing legacy single dataset support...")
        legacy_config = {
            'dataset_path': '/home/jgoler/2025-06-25/session1/replay_buffer_session1.zarr.zip',
            'input_type': 'rgb',
            'validation_ratio': 0.1,
            'repeat': 1
        }
        legacy_cfg = OmegaConf.create(legacy_config)
        legacy_dataset = AffordanceDataset(legacy_cfg, validation=False)
        print(f"Legacy dataset size: {len(legacy_dataset)}")
        
        print("All tests passed!")
        return True
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        return False
    finally:
        # Clean up
        if 'train_dataset' in locals():
            train_dataset.close()
        if 'val_dataset' in locals():
            val_dataset.close()
        if 'legacy_dataset' in locals():
            legacy_dataset.close()

if __name__ == "__main__":
    success = test_multi_dataset()
    sys.exit(0 if success else 1)
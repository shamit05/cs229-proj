"""
Affordance dataset for workspace integration following UMI pattern.
Handles loading and processing of affordance training data.
"""

import zarr
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from diffusion_policy.dataset.base_dataset import BaseDataset
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.normalize_util import get_image_range_normalizer
import logging


class AffordanceDataset(BaseDataset):
    """
    Dataset for affordance prediction training.
    Loads RGB/depth inputs and corresponding affordance heatmaps.
    """
    
    def __init__(self, 
                 shape_meta: dict,
                 dataset_path: str,
                 language_embedding=None,
                 val_ratio: float = 0.05,
                 use_cache: bool = True):
        super().__init__()
        
        self.shape_meta = shape_meta
        self.dataset_path = dataset_path
        self.val_ratio = val_ratio
        self.use_cache = use_cache
        
        # Load dataset
        self._load_dataset()
        
        # Setup normalization
        self._setup_normalization()
        
        # Setup validation split
        self._setup_validation_split()
        
    def _load_dataset(self):
        """Load dataset from zarr file."""
        logging.info(f"Loading dataset from {self.dataset_path}")
        
        # Load replay buffer
        with zarr.ZipStore(self.dataset_path, mode='r') as zip_store:
            self.replay_buffer = ReplayBuffer.copy_from_store(
                src_store=zip_store,
                store=zarr.MemoryStore()
            )
        
        # Get dataset length
        self.dataset_length = len(self.replay_buffer['camera0_main_rgb'])
        logging.info(f"Loaded dataset with {self.dataset_length} samples")
        
    def _setup_normalization(self):
        """Setup normalization for observations and actions."""
        # Get observation keys
        obs_keys = list(self.shape_meta['obs'].keys())
        
        # Setup normalizers for each observation type
        self.normalizers = {}
        
        for key in obs_keys:
            if key.startswith('camera'):
                # Image normalization
                if 'depth' in key:
                    # Depth normalization
                    depth_data = self.replay_buffer[key][:100]  # Sample for stats
                    depth_data = depth_data.astype(np.float32)
                    depth_data = np.nan_to_num(depth_data, nan=0.0, posinf=0.0, neginf=0.0)
                    
                    # Normalize depth to [0, 1] range
                    max_depth = np.percentile(depth_data, 99)
                    self.normalizers[key] = get_image_range_normalizer(
                        min_val=0.0, max_val=max_depth
                    )
                else:
                    # RGB normalization
                    rgb_data = self.replay_buffer[key][:100]
                    if rgb_data.dtype == np.uint8:
                        # Normalize to [0, 1]
                        self.normalizers[key] = get_image_range_normalizer(
                            min_val=0.0, max_val=255.0
                        )
                    else:
                        # Already normalized
                        self.normalizers[key] = get_image_range_normalizer(
                            min_val=0.0, max_val=1.0
                        )
            
        # Action normalization (affordance heatmaps)
        action_key = 'action'
        action_data = self.replay_buffer[action_key][:100]
        
        if action_data.dtype == np.uint8:
            # Binary masks
            self.normalizers[action_key] = get_image_range_normalizer(
                min_val=0.0, max_val=1.0
            )
        else:
            # Continuous heatmaps
            self.normalizers[action_key] = get_image_range_normalizer(
                min_val=action_data.min(), max_val=action_data.max()
            )
            
    def _setup_validation_split(self):
        """Setup training/validation split."""
        indices = np.arange(self.dataset_length)
        
        if self.val_ratio > 0:
            n_val = max(1, int(self.dataset_length * self.val_ratio))
            np.random.seed(42)  # For reproducibility
            val_indices = np.random.choice(indices, size=n_val, replace=False)
            train_mask = ~np.isin(indices, val_indices)
            
            self.train_indices = indices[train_mask]
            self.val_indices = val_indices
        else:
            self.train_indices = indices
            self.val_indices = np.array([])
            
        logging.info(f"Train samples: {len(self.train_indices)}, Val samples: {len(self.val_indices)}")
        
    def __len__(self):
        return len(self.train_indices)
        
    def __getitem__(self, idx):
        """Get a single training sample."""
        original_idx = self.train_indices[idx]
        return self._get_sample(original_idx)
        
    def _get_sample(self, idx):
        """Get sample by original index."""
        data = {}
        
        # Load observations
        obs_data = {}
        for key in self.shape_meta['obs'].keys():
            if key.startswith('camera'):
                data_array = self.replay_buffer[key][idx]
                
                # Handle shape variations
                if len(data_array.shape) == 4:  # [T, C, H, W] or [T, H, W, C]
                    data_array = data_array[0]  # Take first timestep
                
                if len(data_array.shape) == 3 and data_array.shape[-1] in [1, 3]:  # [H, W, C]
                    data_array = data_array.transpose(2, 0, 1)  # [C, H, W]
                elif len(data_array.shape) == 2:  # [H, W]
                    data_array = data_array[None]  # [1, H, W]
                
                # Convert to float32
                data_array = data_array.astype(np.float32)
                obs_data[key] = data_array
                
        data['obs'] = obs_data
        
        # Load action (affordance heatmap)
        action_key = 'action'
        action_data = self.replay_buffer[action_key][idx]
        
        # Handle action shape
        if len(action_data.shape) == 4:  # [T, C, H, W] or [T, H, W, C]
            action_data = action_data[0]
        
        if len(action_data.shape) == 3 and action_data.shape[-1] == 1:  # [H, W, 1]
            action_data = action_data.transpose(2, 0, 1)  # [1, H, W]
        elif len(action_data.shape) == 2:  # [H, W]
            action_data = action_data[None]  # [1, H, W]
        
        # Convert to float32
        action_data = action_data.astype(np.float32)
        data['action'] = action_data
        
        return data
        
    def get_validation_dataset(self):
        """Get validation dataset."""
        return AffordanceValDataset(self, self.val_indices)
        
    def get_normalizer(self):
        """Get normalizer for this dataset."""
        return self.normalizers


class AffordanceValDataset(BaseDataset):
    """Validation dataset for affordance prediction."""
    
    def __init__(self, parent_dataset, val_indices):
        super().__init__()
        self.parent_dataset = parent_dataset
        self.val_indices = val_indices
        
    def __len__(self):
        return len(self.val_indices)
        
    def __getitem__(self, idx):
        """Get validation sample."""
        original_idx = self.val_indices[idx]
        return self.parent_dataset._get_sample(original_idx)
        
    def get_normalizer(self):
        """Get normalizer from parent."""
        return self.parent_dataset.get_normalizer()
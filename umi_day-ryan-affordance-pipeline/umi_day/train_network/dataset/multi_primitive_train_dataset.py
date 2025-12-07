"""
Multi-primitive affordance training dataset for new replay buffer format.
Handles current view + goal view inputs from replay buffer episodes.
"""

import torch
import numpy as np
from pathlib import Path
import zarr
from torch.utils.data import Dataset
import logging
from typing import Dict
import random

from umi_day.common.replay_buffer import ReplayBuffer
from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation


class MultiPrimitiveTrainDataset(Dataset):
    """
    Dataset for training multi-primitive affordance models using new replay buffer format.
    
    Input: concatenated current view + goal view based on input type
    - RGB+RGB: [6, H, W] 
    - depth+depth: [2, H, W]
    Output: multi-channel affordance maps [num_primitives, H, W]
    
    Uses episode boundaries from replay buffer meta data for goal sampling.
    """
    
    def __init__(
        self,
        dataset_path: str,
        input_type: str = 'rgb',
        validation: bool = False,
        validation_ratio: float = 0.2,
        repeat: int = 1,
        seed: int = 42,
        goal_sampling_strategy: str = 'episode_random',  # 'episode_random', 'episode_future', 'random'
        num_primitives: int = None,
        cfg = None  # Full config object for augmentation
    ):
        """
        Args:
            dataset_path: Path to replay buffer .zarr file
            input_type: 'rgb' or 'depth'
            validation: Whether this is for validation
            validation_ratio: Ratio of episodes for validation
            repeat: Repeat factor for training data
            seed: Random seed
            goal_sampling_strategy: How to sample goal images within episodes
            num_primitives: Expected number of primitive channels (will validate against data)
            cfg: Full config object for augmentation (like in train_affordance.py)
        """
        self.dataset_path = Path(dataset_path)
        self.input_type = input_type
        self.validation = validation
        self.validation_ratio = validation_ratio
        self.repeat = repeat
        self.seed = seed
        self.goal_sampling_strategy = goal_sampling_strategy
        self.num_primitives = num_primitives  # Store expected number for validation
        self.cfg = cfg  # Store config for augmentation

        # Load replay buffer
        self._load_replay_buffer()
        self._discover_primitives()
        self._validate_primitive_channels()  # New validation method
        self._load_episode_boundaries()
        self._create_episode_splits()
        
    def _load_replay_buffer(self):
        """Load the replay buffer from zarr file."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")
        
        self.replay_buffer = ReplayBuffer.copy_from_store(
            zarr.ZipStore(str(self.dataset_path), mode='r'),
            zarr.MemoryStore()
        )
        
        # Discover available image keys
        self.image_keys = {}
        self.depth_keys = {}
        
        # Find RGB keys
        rgb_candidates = [k for k in self.replay_buffer.keys() if 'rgb' in k.lower()]
        if rgb_candidates:
            self.image_keys['rgb'] = rgb_candidates[0]  # Use first available RGB key
        
        # Find depth keys
        depth_candidates = [k for k in self.replay_buffer.keys() if 'depth' in k.lower()]
        if depth_candidates:
            self.image_keys['depth'] = depth_candidates[0]  # Use first available depth key
        
        if self.input_type not in self.image_keys:
            available = list(self.image_keys.keys())
            raise ValueError(f"Input type '{self.input_type}' not found. Available: {available}")
        
        self.base_key = self.image_keys[self.input_type]
        self.total_frames = len(self.replay_buffer[self.base_key])
        
    def _discover_primitives(self):
        """Discover keypoint/affordance tensor and validate channel count."""
        all_keys = list(self.replay_buffer.keys())

        # Look for keypoint-related keys
        keypoint_keys = [k for k in all_keys if 'keypoint' in k.lower() or 'affordance' in k.lower()]

        if not keypoint_keys:
            raise ValueError("No keypoint or affordance keys found in replay buffer")

        # Use the first keypoint key found (assuming single tensor with multiple channels)
        self.keypoint_key = keypoint_keys[0]

        # Validate the data shape and extract number of channels
        # Always assume T,H,W,C format with channels last
        try:
            # Test multiple indices to ensure consistency
            sample_data = self.replay_buffer[self.keypoint_key][0]  # Get first time step

            # Test a few more indices to ensure shape consistency
            if len(self.replay_buffer[self.keypoint_key]) > 1:
                sample_data_1 = self.replay_buffer[self.keypoint_key][1]
                if sample_data_1.shape != sample_data.shape:
                    logging.warning(f"Shape inconsistency detected between indices 0 and 1!")

            if len(sample_data.shape) == 4:  # [T, H, W, C] - expected format
                self.discovered_channels = sample_data.shape[-1]  # Last dimension is channels
                self.channel_format = 'last'  # [T, H, W, C]
            elif len(sample_data.shape) == 3:  # [H, W, C] - no time dimension
                self.discovered_channels = sample_data.shape[-1]  # Last dimension is channels
                self.channel_format = 'last'  # [H, W, C]
            else:
                raise ValueError(f"Unexpected keypoint data shape: {sample_data.shape}. Expected [T,H,W,C] or [H,W,C] format.")
        except Exception as e:
            raise ValueError(f"Could not validate keypoint data shape: {e}")

        # Validate against expected number of primitives if provided
        if self.num_primitives is not None:
            if self.discovered_channels != self.num_primitives:
                raise ValueError(f"Config specifies {self.num_primitives} primitives but data has {self.discovered_channels} channels. "
                               f"Keypoint key: {self.keypoint_key}, shape: {sample_data.shape}")

        # Set the actual number of primitives based on discovered channels
        self.num_primitives = self.discovered_channels


    def _validate_primitive_channels(self):
        """Additional validation to ensure channel consistency."""
        if self.num_primitives is None:
            raise ValueError("Number of primitives not set")
        
    def _load_episode_boundaries(self):
        """Load episode boundaries from replay buffer meta data."""
        # Try to access episode ends through replay buffer's episode_ends property
        try:
            episode_ends = self.replay_buffer.episode_ends[:]
            self.episode_ends = episode_ends.tolist()
        except (KeyError, AttributeError):
            # Fallback: treat as single episode
            self.episode_ends = [self.total_frames]

        # Create episode start indices
        self.episode_starts = [0]
        for end in self.episode_ends[:-1]:
            self.episode_starts.append(end)

        # Number of frames per episode (include all frames)
        self.episode_lengths = [end - start for start, end in zip(self.episode_starts, self.episode_ends)]

        # Total frames across all episodes (no exclusion)
        self.total_pairs = sum(self.episode_lengths)
        
        # Create frame index mapping (episode_idx, frame_in_episode) -> global_idx
        self.frame_indices = []
        for episode_idx, (start, length) in enumerate(zip(self.episode_starts, self.episode_lengths)):
            # Include all frames in the episode
            for frame_idx in range(length):
                global_idx = start + frame_idx
                self.frame_indices.append({
                    'global_idx': global_idx,
                    'episode_idx': episode_idx,
                    'frame_in_episode': frame_idx,
                    'episode_start': start,
                    'episode_end': start + length,
                    'episode_length': length
                })
        
    def _create_episode_splits(self):
        """Create train/validation split based on frames (simplified like train_affordance.py)."""
        # Create frame-level indices like train_affordance.py
        total_frames = len(self.frame_indices)
        indices = np.arange(total_frames)

        if self.validation_ratio > 0:
            n_val = max(1, int(total_frames * self.validation_ratio))
            rs = np.random.RandomState(self.seed)
            val_indices = rs.choice(indices, size=n_val, replace=False)
            train_mask = ~np.isin(indices, val_indices)

            if self.validation:
                self.indices = val_indices
            else:
                self.indices = indices[train_mask]
        else:
            self.indices = indices

        # Apply repeat factor for training data
        if not self.validation and self.repeat > 1:
            self.indices = np.repeat(self.indices, self.repeat)

        self.length = len(self.indices)

        # Keep episode metadata for goal sampling
        self.episode_metadata = self.frame_indices  # Store for _sample_goal method

        # Initialize augmentation (consistent with train_affordance.py - assume config is always present)
        self.augmentation = SynchronizedAugmentation(self.cfg or {})
        self.augmentation.train(not self.validation)

        # Print episode distribution for debugging
        if hasattr(self.cfg, 'debug_episodes') and self.cfg.debug_episodes:
            self.print_episode_distribution()
        
    def _sample_goal(self, frame_info: Dict) -> int:
        """Sample goal frame index based on strategy and episode boundaries."""
        episode_end = frame_info['episode_end']
        current_frame = frame_info['global_idx']

        if self.goal_sampling_strategy == 'episode_random':
            # Random goal from current frame to end of episode (inclusive)
            goal_candidates = list(range(current_frame, episode_end))
            return random.choice(goal_candidates)

        elif self.goal_sampling_strategy == 'episode_future':
            # Sample from future frames within episode (including current frame)
            future_start = current_frame
            future_end = min(current_frame + 50, episode_end)
            goal_candidates = list(range(future_start, future_end))
            return random.choice(goal_candidates)

        elif self.goal_sampling_strategy == 'random':
            # Random goal from entire dataset
            return random.randint(0, self.total_frames - 1)
        else:
            # Default: sample from current frame to end of episode
            goal_candidates = list(range(current_frame, episode_end))
            return random.choice(goal_candidates)
    
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """
        Returns:
            input_tensor: Concatenated current + goal based on input type
                - RGB: [6, H, W]
                - depth: [2, H, W]
            target_tensor: [num_primitives, H, W] multi-channel affordance maps
        """
        try:
            return self._get_item_internal(idx)
        except Exception as e:
            logging.error(f"Error in dataset __getitem__ at idx={idx}: {e}")
            logging.error(f"num_primitives={self.num_primitives}, keypoint_key={self.keypoint_key}")
            raise

    def _get_item_internal(self, idx):
        # Get the frame info using the simplified indexing
        frame_info = self.episode_metadata[self.indices[idx]]
        current_idx = frame_info['global_idx']

        # Load current frame
        current_frame = self.replay_buffer[self.base_key][current_idx]
        current_frame = torch.from_numpy(current_frame).float().squeeze()

        # Sample goal frame
        goal_idx = self._sample_goal(frame_info)
        goal_frame = self.replay_buffer[self.base_key][goal_idx]
        goal_frame = torch.from_numpy(goal_frame).float().squeeze()
        
        # Load keypoint tensor with all primitive channels (consistent with train_affordance.py)
        keypoint_data = self.replay_buffer[self.keypoint_key][current_idx]

        keypoint_tensor = torch.from_numpy(keypoint_data).float()

        # Normalize to [num_primitives, H, W] format (consistent with train_affordance.py channel-first)
        # Always assume T,H,W,C format from discovery phase

        if len(keypoint_tensor.shape) == 4:  # [T, H, W, C] - expected format
            keypoint_tensor = keypoint_tensor[0]  # Take first time step [H, W, C]
            keypoint_tensor = keypoint_tensor.permute(2, 0, 1)  # [C, H, W] - channel-first
        elif len(keypoint_tensor.shape) == 3:  # [H, W, C] - no time dimension
            keypoint_tensor = keypoint_tensor.permute(2, 0, 1)  # [C, H, W] - channel-first
        elif len(keypoint_tensor.shape) == 2:  # [H, W] - single channel, no channel dimension
            keypoint_tensor = keypoint_tensor.unsqueeze(0)  # [1, H, W]
        else:
            raise ValueError(f"Unexpected keypoint tensor shape: {keypoint_tensor.shape}. Expected [T,H,W,C], [H,W,C], or [H,W] format.")

        # Validate final shape
        if keypoint_tensor.shape[0] != self.num_primitives:
            raise ValueError(f"Expected {self.num_primitives} primitive channels but got {keypoint_tensor.shape[0]}. "
                           f"Tensor shape: {keypoint_tensor.shape}, original shape: {keypoint_data.shape}")

        target_tensor = keypoint_tensor  # [num_primitives, H, W] - channel-first format (consistent with train_affordance.py)
        
        # Process input based on type
        if self.input_type == 'rgb':
            # Ensure RGB format [3, H, W]
            if len(current_frame.shape) == 4:  # [T, C, H, W]
                current_frame = current_frame[0]
                goal_frame = goal_frame[0]
            elif len(current_frame.shape) == 3 and current_frame.shape[-1] == 3:  # [H, W, C]
                current_frame = current_frame.permute(2, 0, 1)
                goal_frame = goal_frame.permute(2, 0, 1)
            elif len(current_frame.shape) == 2:  # [H, W]
                current_frame = current_frame.unsqueeze(0).repeat(3, 1, 1)
                goal_frame = goal_frame.unsqueeze(0).repeat(3, 1, 1)
            
            # Concatenate current + goal [6, H, W]
            input_tensor = torch.cat([current_frame, goal_frame], dim=0)
            expected_channels = 6
            
        elif self.input_type == 'depth':
            # Ensure depth format [1, H, W]
            if len(current_frame.shape) == 4:  # [T, C, H, W]
                current_frame = current_frame[0]
                goal_frame = goal_frame[0]
            elif len(current_frame.shape) == 3 and current_frame.shape[0] > 1:
                current_frame = current_frame[:1]  # Take first channel
                goal_frame = goal_frame[:1]
            elif len(current_frame.shape) == 2:  # [H, W]
                current_frame = current_frame.unsqueeze(0)
                goal_frame = goal_frame.unsqueeze(0)
            
            # Concatenate current + goal [2, H, W]
            input_tensor = torch.cat([current_frame, goal_frame], dim=0)
            expected_channels = 2
        
        # Apply augmentation - use synchronized augmentation for inputs and targets
        if not self.validation:
            # Create concatenated tensor for synchronized augmentation
            # Combine input and target tensors
            combined = torch.cat([input_tensor, target_tensor], dim=0)
            
            # Apply augmentation (we need to create a dummy batch dimension)
            augmented_combined, _ = self.augmentation(
                combined.unsqueeze(0), 
                torch.zeros(1, 1, *combined.shape[-2:])
            )
            
            # Remove batch dimension and split back
            augmented_combined = augmented_combined.squeeze(0)
            
            # Split the augmented tensor
            input_channels = input_tensor.shape[0]
            input_tensor = augmented_combined[:input_channels]
            target_tensor = augmented_combined[input_channels:]
        
        # Ensure consistent spatial dimensions
        expected_h, expected_w = input_tensor.shape[-2:]
        for i in range(self.num_primitives):
            assert target_tensor[i].shape[-2:] == (expected_h, expected_w), \
                f"Keypoint map {i} shape mismatch: {target_tensor[i].shape[-2:]} vs {(expected_h, expected_w)}"

        # Final validation
        assert input_tensor.shape[0] == expected_channels, \
            f"Expected {expected_channels} input channels, got {input_tensor.shape[0]}"
        assert target_tensor.shape[0] == self.num_primitives, \
            f"Expected {self.num_primitives} target channels, got {target_tensor.shape[0]}"
        assert input_tensor.shape[-2:] == target_tensor.shape[-2:], \
            f"Spatial dimensions don't match: {input_tensor.shape[-2:]} vs {target_tensor.shape[-2:]}"

        return input_tensor, target_tensor
    
    def set_augmentation_mode(self, training: bool):
        """Set augmentation mode (training/evaluation)."""
        self.augmentation.train(training)

    def get_num_primitives(self):
        """Return number of primitives."""
        return self.num_primitives
    
    def get_episode_info(self):
        """Return episode information for debugging."""
        return {
            'num_episodes': len(self.episode_ends),
            'episode_lengths': self.episode_lengths,
            'total_pairs': self.total_pairs,
            'dataset_length': self.length
        }

    def sample_percentage_frames_from_random_episode(self, percentages: list = [0.2, 0.4, 0.6, 0.8]) -> list:
        """
        Sample frames at specific percentages through a randomly selected episode.

        Args:
            percentages: List of percentages (0.0 to 1.0) at which to sample frames

        Returns:
            List of dataset indices that can be passed directly to __getitem__
        """
        # Build a mapping of episodes to their available frames in the current dataset split
        # Key insight: self.indices contains indices that can be passed directly to __getitem__
        # and self.indices[idx] gives the global index into episode_metadata
        episode_to_frames = {}
        for local_idx in range(len(self.indices)):  # local_idx is what gets passed to __getitem__
            global_idx = self.indices[local_idx]
            frame_info = self.episode_metadata[global_idx]
            episode_idx = frame_info['episode_idx']
            if episode_idx not in episode_to_frames:
                episode_to_frames[episode_idx] = []
            episode_to_frames[episode_idx].append({
                'local_idx': local_idx,  # This is the index that can be passed to __getitem__
                'global_idx': global_idx,
                'frame_in_episode': frame_info['frame_in_episode']
            })

        # Get available episodes
        available_episodes = list(episode_to_frames.keys())
        if not available_episodes:
            raise ValueError("No episodes found in dataset split")

        # Randomly select an episode that has frames in this split
        random_episode_idx = random.choice(available_episodes)
        episode_frames = episode_to_frames[random_episode_idx]

        if len(episode_frames) < len(percentages):
            # Return all available frames from this episode
            selected_frames = episode_frames
        else:
            # Sort frames by their position in the episode to ensure proper ordering
            episode_frames.sort(key=lambda x: x['frame_in_episode'])

            # Sample frames at specified percentages
            episode_length = len(episode_frames)
            selected_frames = []
            for percentage in percentages:
                frame_idx = int(percentage * (episode_length - 1))  # -1 because we want 0-based indexing
                selected_frames.append(episode_frames[frame_idx])

        # Return the local indices that can be passed directly to __getitem__
        selected_indices = [frame['local_idx'] for frame in selected_frames]

        return selected_indices

    def print_episode_distribution(self):
        """Print detailed episode distribution analysis."""
        print(f"\n📊 EPISODE DISTRIBUTION ANALYSIS:")
        print(f"  Total episodes: {len(self.episode_ends)}")
        print(f"  Dataset type: {'Validation' if self.validation else 'Training'}")
        print(f"  Goal sampling strategy: {self.goal_sampling_strategy}")
        print(f"  Dataset length: {self.length} samples")
        print(f"  Total frames across all episodes: {self.total_pairs}")

        # Analyze episode lengths
        lengths = np.array(self.episode_lengths)
        print(f"  Episode length statistics:")
        print(f"    Min: {lengths.min()}")
        print(f"    Max: {lengths.max()}")
        print(f"    Mean: {lengths.mean():.1f}")
        print(f"    Median: {np.median(lengths):.1f}")
        print(f"    Std: {lengths.std():.1f}")

        # Show first few episodes
        print(f"  Episode boundaries (first 5):")
        for i in range(min(5, len(self.episode_starts))):
            start = self.episode_starts[i]
            end = self.episode_ends[i]
            length = end - start
            print(f"    Episode {i}: frames [{start}, {end}), length {length}")

        # Analyze train/val split
        if self.validation_ratio > 0:
            total_frames = len(self.frame_indices)
            train_frames = int(total_frames * (1 - self.validation_ratio))
            val_frames = total_frames - train_frames
            print(f"  Train/val split: {train_frames}/{val_frames} frames ({self.validation_ratio:.1%} validation)")
            print(f"  Current dataset contains: {self.length} frames")

        print()
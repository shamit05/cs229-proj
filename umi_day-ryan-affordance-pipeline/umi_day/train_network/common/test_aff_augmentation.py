#!/usr/bin/env python3
"""
Debug script for testing data augmentation in affordance training.
This script isolates the augmentation functionality for easier debugging.
"""

import torch
import numpy as np
from pathlib import Path
import hydra
from omegaconf import DictConfig, OmegaConf
import matplotlib.pyplot as plt
import os
from umi_day.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()
from umi_day.train_network.common.affordance_augmentation import SynchronizedAugmentation


class DebugDataset(torch.utils.data.Dataset):
    """Simplified dataset for debugging augmentation."""
    
    def __init__(self, cfg, num_samples=5):
        self.cfg = cfg
        
        # Validate input configuration
        valid_inputs = ['rgb', 'depth', 'rgb_depth']
        if cfg.input_type not in valid_inputs:
            raise ValueError(f"input_type must be one of {valid_inputs}, got {cfg.input_type}")
        
        # Open zarr store once and keep it open
        import zarr
        
        with zarr.ZipStore(cfg.dataset_path, mode='r') as zip_store:
            self.replay_buffer = ReplayBuffer.copy_from_store(
                src_store=zip_store,
                store=zarr.MemoryStore()
            )

        # Check available data
        self.has_rgb = 'camera0_main_rgb' in self.replay_buffer
        self.has_keypoint = 'camera0_main_keypoint' in self.replay_buffer
        self.has_depth = 'camera0_main_depth' in self.replay_buffer
        
        if not self.has_rgb:
            raise KeyError("camera0_main_rgb not found in dataset")
        if not self.has_keypoint:
            raise KeyError("camera0_main_keypoint not found in dataset")
        
        # Get data length
        self.original_length = len(self.replay_buffer['camera0_main_rgb'])
        self.num_samples = min(num_samples, self.original_length)
        self.indices = np.arange(self.num_samples)
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        """Returns (input_tensor, keypoint_mask) pair based on input_type."""
        
        original_idx = self.indices[idx]
        
        # Load data from zarr
        rgb = self.replay_buffer['camera0_main_rgb'][original_idx]
        keypoint = self.replay_buffer['camera0_main_keypoint'][original_idx]
        
        # Convert to torch tensors
        rgb = torch.from_numpy(rgb).squeeze()
        keypoint = torch.from_numpy(keypoint).squeeze()
        
        # Ensure correct tensor format [C, H, W]
        if len(rgb.shape) == 4:  # [T, C, H, W] -> [C, H, W]
            rgb = rgb[0]
        elif len(rgb.shape) == 3 and rgb.shape[0] != 3:  # [H, W, C] -> [C, H, W]
            rgb = rgb.permute(2, 0, 1)
        elif len(rgb.shape) == 2:  # [H, W] -> [1, H, W]
            rgb = rgb.unsqueeze(0)
            
        if len(keypoint.shape) == 4:  # [T, C, H, W] -> [C, H, W]
            keypoint = keypoint[0]
        elif len(keypoint.shape) == 3 and keypoint.shape[0] != 1:  # [H, W, C] -> [C, H, W]
            keypoint = keypoint.permute(2, 0, 1)
        elif len(keypoint.shape) == 2:  # [H, W] -> [1, H, W]
            keypoint = keypoint.unsqueeze(0)
        
        # Build input tensor based on configuration
        if self.cfg.input_type == 'rgb':
            input_tensor = rgb  # (3, H, W) or (1, H, W)
        elif self.cfg.input_type == 'depth':
            if not self.has_depth:
                raise RuntimeError("Depth data requested but not available")
            depth = self.replay_buffer['camera0_main_depth'][original_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            input_tensor = depth  # (1, H, W)
        elif self.cfg.input_type == 'rgb_depth':
            if not self.has_depth:
                raise RuntimeError("Depth data requested but not available")
            depth = self.replay_buffer['camera0_main_depth'][original_idx]
            depth = torch.from_numpy(depth).squeeze()
            if len(depth.shape) == 4:
                depth = depth[0]
            elif len(depth.shape) == 2:
                depth = depth.unsqueeze(0)
            input_tensor = torch.cat([rgb, depth], dim=0)  # (4, H, W)
        
        return input_tensor, keypoint


def get_transforms_applied(augmented, original):
    """Detect which transforms were applied based on differences between tensors."""
    transforms = []
    
    if torch.allclose(augmented, original, atol=1e-6):
        transforms.append("none")
        return transforms
    
    # Check for horizontal flip
    if torch.allclose(augmented, torch.flip(original, [2]), atol=1e-6):
        transforms.append("hflip")
        return transforms
    
    # Check for vertical flip
    if torch.allclose(augmented, torch.flip(original, [1]), atol=1e-6):
        transforms.append("vflip")
        return transforms
    
    # Check for 90-degree rotations (0, 90, 180, 270)
    for k in range(1, 4):
        rotated = torch.rot90(original, k=k, dims=[1, 2])
        if torch.allclose(augmented, rotated, atol=1e-6):
            transforms.append(f"rot90_{k*90}")
            return transforms
    
    # Check for continuous rotation (angles other than 90-degree multiples)
    # This is a heuristic - we'll check if the tensor has changed but not by simple flips/90rot
    if not torch.allclose(augmented, original, atol=1e-6):
        transforms.append("rotation")
    
    # Check for crop/resize (look for size changes or interpolation artifacts)
    # This is a heuristic - check if values have changed beyond simple transforms
    if len(transforms) == 0:
        transforms.append("crop_resize")
    
    return transforms


def visualize_augmentation(original_input, original_target, augmented_input, augmented_target, save_path, sample_idx=0):
    """Visualize original vs augmented data."""
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # Convert tensors to numpy for visualization
    if len(original_input.shape) == 3:
        orig_input_np = original_input.cpu().numpy()
        if orig_input_np.shape[0] == 3:  # RGB
            orig_input_img = orig_input_np.transpose(1, 2, 0)
            orig_input_img = np.clip(orig_input_img / 255.0 if orig_input_img.max() > 1.0 else orig_input_img, 0, 1)
        elif orig_input_np.shape[0] == 1:  # Single channel
            orig_input_img = orig_input_np[0]
        else:  # Multi-channel
            orig_input_img = orig_input_np[:3].transpose(1, 2, 0) if orig_input_np.shape[0] >= 3 else orig_input_np[0]
    else:
        orig_input_img = original_input.cpu().numpy()
    
    if len(augmented_input.shape) == 3:
        aug_input_np = augmented_input.cpu().numpy()
        if aug_input_np.shape[0] == 3:  # RGB
            aug_input_img = aug_input_np.transpose(1, 2, 0)
            aug_input_img = np.clip(aug_input_img / 255.0 if aug_input_img.max() > 1.0 else aug_input_img, 0, 1)
        elif aug_input_np.shape[0] == 1:  # Single channel
            aug_input_img = aug_input_np[0]
        else:  # Multi-channel
            aug_input_img = aug_input_np[:3].transpose(1, 2, 0) if aug_input_np.shape[0] >= 3 else aug_input_np[0]
    else:
        aug_input_img = augmented_input.cpu().numpy()
    
    # Handle targets
    # print shape and type of first dimension of original_target and augmented_target
    # print type of the first dimension of original_target and augmented_target
    print(f"Original target shape: {original_target.shape}, type: {original_input[0].dtype}")
    print(f"Augmented target shape: {augmented_target.shape}, type: {augmented_input[0].dtype}")

    orig_target_np = original_target.cpu().numpy()
    if len(orig_target_np.shape) == 3:
        orig_target_img = orig_target_np[0] if orig_target_np.shape[0] == 1 else orig_target_np
    else:
        orig_target_img = orig_target_np
    
    aug_target_np = augmented_target.cpu().numpy()
    if len(aug_target_np.shape) == 3:
        aug_target_img = aug_target_np[0] if aug_target_np.shape[0] == 1 else aug_target_np
    else:
        aug_target_img = aug_target_np
    
    # Plot original input
    if len(orig_input_img.shape) == 3:
        axes[0, 0].imshow(orig_input_img)
    else:
        axes[0, 0].imshow(orig_input_img, cmap='gray')
    axes[0, 0].set_title('Original Input')
    axes[0, 0].axis('off')
    
    # Plot original target
    axes[0, 1].imshow(orig_target_img, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('Original Target')
    axes[0, 1].axis('off')
    
    # Plot augmented input
    if len(aug_input_img.shape) == 3:
        axes[1, 0].imshow(aug_input_img)
    else:
        axes[1, 0].imshow(aug_input_img, cmap='gray')
    axes[1, 0].set_title('Augmented Input')
    axes[1, 0].axis('off')
    
    # Plot augmented target
    axes[1, 1].imshow(aug_target_img, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title('Augmented Target')
    axes[1, 1].axis('off')
    
    # Create overlays with red X markers for keypoints
    def add_keypoint_markers(img, target, color='red', marker='x', size=3):
        """Add red X markers at keypoint locations on image."""
        if len(img.shape) == 2:
            # Single channel to RGB
            overlay_img = np.stack([img, img, img], axis=-1)
        else:
            overlay_img = img.copy()
        
        # Find keypoint locations
        keypoints = np.where(target > 0.5)
        
        # Add red X markers
        for y, x in zip(keypoints[0], keypoints[1]):
            y, x = int(y), int(x)
            # Draw X centered on keypoint
            for dy in range(-size, size+1):
                for dx in range(-size, size+1):
                    if abs(dy) == abs(dx) and 0 <= y+dy < overlay_img.shape[0] and 0 <= x+dx < overlay_img.shape[1]:
                        if color == 'red':
                            overlay_img[y+dy, x+dx] = [1.0, 0.0, 0.0]  # Red
                        elif color == 'blue':
                            overlay_img[y+dy, x+dx] = [0.0, 0.0, 1.0]  # Blue
        return overlay_img
    
    if len(orig_input_img.shape) == 3:
        # RGB overlay with red X markers for keypoints
        orig_overlay = add_keypoint_markers(orig_input_img, orig_target_img, color='red')
        axes[0, 2].imshow(orig_overlay)
        axes[0, 2].set_title('Original + Keypoints')
        axes[0, 2].axis('off')
        
        # RGB overlay with red X markers for keypoints
        aug_overlay = add_keypoint_markers(aug_input_img, aug_target_img, color='red')
        axes[1, 2].imshow(aug_overlay)
        axes[1, 2].set_title('Augmented + Keypoints')
        axes[1, 2].axis('off')
    else:
        # For single channel inputs, create RGB overlay with red X markers
        orig_overlay = add_keypoint_markers(orig_input_img, orig_target_img, color='red')
        axes[0, 2].imshow(orig_overlay)
        axes[0, 2].set_title('Original + Keypoints')
        axes[0, 2].axis('off')
        
        aug_overlay = add_keypoint_markers(aug_input_img, aug_target_img, color='red')
        axes[1, 2].imshow(aug_overlay)
        axes[1, 2].set_title('Augmented + Keypoints')
        axes[1, 2].axis('off')
    
    # Difference visualization
    target_diff = np.abs(orig_target_img - aug_target_img)
    axes[0, 3].imshow(target_diff, cmap='hot', vmin=0, vmax=1)
    axes[0, 3].set_title('Target Difference')
    axes[0, 3].axis('off')
    
    # Keypoint locations
    orig_keypoints = np.where(orig_target_img > 0.5)
    aug_keypoints = np.where(aug_target_img > 0.5)
    
    print(f"Sample {sample_idx}:")
    print(f"  Original keypoints: {len(orig_keypoints[0])}")
    print(f"  Augmented keypoints: {len(aug_keypoints[0])}")
    print(f"  Target max values: orig={orig_target_img.max():.3f}, aug={aug_target_img.max():.3f}")
    print(f"  Transforms applied: {get_transforms_applied(augmented_input, original_input)}")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


@hydra.main(version_base=None, config_path="../config", config_name="train_affordance")
def debug_augmentation(cfg: DictConfig):
    """Debug augmentation functionality."""
    
    
    device = torch.device(cfg.device)
    print(f"Using device: {device}")
    print(f"Input type: {cfg.input_type}")
    print(f"Dataset path: {cfg.dataset_path}")
    
    # Create debug dataset
    dataset = DebugDataset(cfg, num_samples=1000)
    print(f"Debug dataset size: {len(dataset)}")
    
    # Create augmentation module
    augmentation = SynchronizedAugmentation(cfg)
    augmentation.train()  # Enable augmentation
    
    # Create output directory
    output_dir = Path("debug_augmentation")
    output_dir.mkdir(exist_ok=True)
    
    # Test augmentation on a few samples
    count_orig = 0
    count_aug = 0
    for i in range(len(dataset)):
        # print(f"\nTesting sample {i}...")
        
        # Get original data
        original_input, original_target = dataset[i]
        # convert to float tensors and normalize rgb
        original_input = original_input.float() / 255.0 if original_input.max() > 1.0 else original_input.float()
        original_target = original_target.float()
        original_input = original_input.unsqueeze(0)  # Add batch dimension
        original_target = original_target.unsqueeze(0)
        


        # if original target has at least one non-zero pixel, count it
        if original_target.sum() > 0:
            count_orig += 1
        # Apply augmentation
        augmented_input, augmented_target = augmentation(
            original_input.clone(), 
            original_target.clone()
        )
        
        # if augmented target has at least one non-zero pixel, count it
        if augmented_target.sum() > 0:
            count_aug += 1
        # Visualize results
        # save_path = output_dir / f"augmentation_sample_{i}.png"
        # visualize_augmentation(
        #     original_input[0], 
        #     original_target[0], 
        #     augmented_input[0], 
        #     augmented_target[0], 
        #     str(save_path),
        #     i
        # )
        
        # print(f"  Saved visualization to: {save_path}")

    # print count_orig and count_aug
    print(f"  Original keypoints: {count_orig}, Augmented keypoints: {count_aug}")
    
    # Test multiple augmentations on same sample
    # print("\nTesting multiple augmentations on same sample...")
    # original_input, original_target = dataset[0]
    # original_input = original_input.unsqueeze(0)
    # original_target = original_target.unsqueeze(0)
    
    # for j in range(4):
    #     # Reset random seed for reproducibility
    #     torch.manual_seed(42 + j)
        
    #     augmented_input, augmented_target = augmentation(
    #         original_input.clone(), 
    #         original_target.clone()
    #     )
        
    #     save_path = output_dir / f"multi_augment_sample_0_variant_{j}.png"
    #     visualize_augmentation(
    #         original_input[0], 
    #         original_target[0], 
    #         augmented_input[0], 
    #         augmented_target[0], 
    #         str(save_path),
    #         j
    #     )
    
    print(f"\nAll augmentation tests completed. Results saved in: {output_dir}")


if __name__ == "__main__":
    debug_augmentation()
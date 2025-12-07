"""
Data augmentation utilities for affordance training.
Contains synchronized augmentation transforms for inputs and targets.
"""

import torch
import torch.nn as nn

try:
    import torchvision.transforms.functional as TF
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


class SynchronizedAugmentation(nn.Module):
    """Synchronized data augmentation for inputs and targets."""
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # Parse augmentation config
        aug_cfg = cfg.get('augmentation', {})
        
        # Store probabilities and parameters for each augmentation
        self.rotation_prob = 0.5 if aug_cfg.get('random_rotation', False) else 0.0
        self.hflip_prob = 0.5 if aug_cfg.get('random_horizontal_flip', False) else 0.0
        self.vflip_prob = 0.5 if aug_cfg.get('random_vertical_flip', False) else 0.0
        self.crop_prob = 0.5 if aug_cfg.get('random_crop', False) else 0.0
        
        # Random crop parameters
        if aug_cfg.get('random_crop', False):
            self.crop_scale = aug_cfg.get('crop_scale', (0.8, 1.0))
            self.crop_ratio = aug_cfg.get('crop_ratio', (0.9, 1.1))
        
        # Random rotation parameters
        if aug_cfg.get('random_rotation', False):
            self.rotation_degrees = aug_cfg.get('rotation_degrees', (-15, 15))

    def forward(self, inputs, targets):
        """Apply synchronized augmentation to inputs and targets."""
        if not self.training or not TORCHVISION_AVAILABLE:
            return inputs, targets
            
        # Apply transforms to both inputs and targets
        batch_size = inputs.shape[0]
        
        for i in range(batch_size):
            # Horizontal flip
            if self.hflip_prob > 0 and torch.rand(1) < self.hflip_prob:
                inputs[i] = TF.hflip(inputs[i])
                targets[i] = TF.hflip(targets[i])
            
            # Vertical flip
            if self.vflip_prob > 0 and torch.rand(1) < self.vflip_prob:
                inputs[i] = TF.vflip(inputs[i])
                targets[i] = TF.vflip(targets[i])
            
            # Random 90-degree rotations (0, 90, 180, 270)
            if self.rotation_prob > 0 and torch.rand(1) < self.rotation_prob:
                k = torch.randint(0, 4, (1,)).item()
                inputs[i] = torch.rot90(inputs[i], k=k, dims=[1, 2])
                targets[i] = torch.rot90(targets[i], k=k, dims=[1, 2])
            
            # Random rotation (continuous angles)
            if hasattr(self, 'rotation_degrees') and self.rotation_prob > 0 and torch.rand(1) < self.rotation_prob:
                angle = torch.FloatTensor(1).uniform_(self.rotation_degrees[0], self.rotation_degrees[1]).item()
                
                # Concatenate input and target for synchronized transformation
                input_channels = inputs[i].shape[0]
                combined = torch.cat([inputs[i], targets[i]], dim=0)
                
                # blur the input target
                targets[i] = TF.gaussian_blur(targets[i], kernel_size=(5, 5), sigma=(1.0, 1.5))

                # Apply rotation with edge padding and bilinear interpolation
                rotated = TF.rotate(
                    combined,
                    angle,
                    interpolation=TF.InterpolationMode.NEAREST,
                    fill=0  # Use 0 for padding (edge behavior)
                )
                
                # Separate back into input and target
                inputs[i] = rotated[:input_channels]
                targets[i] = rotated[input_channels:]

                if targets[i].max() > 0:
                    targets[i] = targets[i] == targets[i].max()  # Ensure target is binary


            # Random crop
            if hasattr(self, 'crop_scale') and self.crop_prob > 0 and torch.rand(1) < self.crop_prob:
                # Get original dimensions
                _, orig_h, orig_w = inputs[i].shape
                
                # Generate random crop parameters
                scale = torch.FloatTensor(1).uniform_(self.crop_scale[0], self.crop_scale[1]).item()
                ratio = torch.FloatTensor(1).uniform_(self.crop_ratio[0], self.crop_ratio[1]).item()
                
                # Calculate crop dimensions
                crop_h = int(orig_h * scale)
                crop_w = int(orig_w * scale * ratio)
                
                # Ensure crop dimensions are valid
                crop_h = max(crop_h, int(orig_h * 0.7))
                crop_w = max(crop_w, int(orig_w * 0.7))
                crop_h = min(crop_h, orig_h)
                crop_w = min(crop_w, orig_w)
                
                # Generate random top-left corner
                top = torch.randint(0, max(1, orig_h - crop_h + 1), (1,)).item()
                left = torch.randint(0, max(1, orig_w - crop_w + 1), (1,)).item()
                
                # blur the input target
                targets[i] = TF.gaussian_blur(targets[i], kernel_size=(5, 5), sigma=(1.0, 1.5))

                # Concatenate input and target for synchronized transformation
                input_channels = inputs[i].shape[0]
                combined = torch.cat([inputs[i], targets[i]], dim=0)
                
                # Apply crop
                cropped = TF.crop(combined, top, left, crop_h, crop_w)
                
                # Resize back to original dimensions using nearest neighbor to preserve keypoints
                resized = TF.resize(cropped, [orig_h, orig_w], interpolation=TF.InterpolationMode.NEAREST)
                
                # Separate back into input and target
                inputs[i] = resized[:input_channels]
                targets[i] = resized[input_channels:]

                if targets[i].max() > 0:
                    # Ensure target is binary
                    targets[i] = targets[i]==targets[i].max()  # Ensure target is binary


        return inputs, targets


class AugmentationConfig:
    """Configuration class for augmentation parameters."""
    
    @staticmethod
    def default_config():
        """Return default augmentation configuration."""
        return {
            'augmentation': {
                'random_rotation': True,
                'rotation_degrees': (-15, 15),
                'random_horizontal_flip': True,
                'random_vertical_flip': False,
                'random_crop': True,
                'crop_scale': (0.8, 1.0),
                'crop_ratio': (0.9, 1.1)
            }
        }
    
    @staticmethod
    def no_augmentation_config():
        """Return configuration with all augmentations disabled."""
        return {
            'augmentation': {
                'random_rotation': False,
                'random_horizontal_flip': False,
                'random_vertical_flip': False,
                'random_crop': False
            }
        }